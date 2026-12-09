"""Collect run results into tables, with seed statistics, significance tests and a register check.

Runs are folders under runs/ written by train_mt.py. A run named "<system>_s<seed>" belongs to
<system>; its seeds are averaged (mean and sample standard deviation).

Outputs (in --out):
- results_long.csv     one row per run, test set, direction and metric
- results_summary.md   mean and SD per system for every test set and direction
- significance.md      paired bootstrap resampling (sacreBLEU, 1,000 samples) of the systems of
  significance.json    each experiment table against that table's reference system (FAMILIES), or
                       of every system against --baseline if one is given. For each system the run
                       with the median dev selection score is used, a rule fixed before looking at
                       test scores. p-values are Holm-adjusted within each table.
- register.md          share of English outputs for the modern test set that contain archaic
                       King James wording (Sidaama to English only), against the reference share.

Usage: python collect_results.py --runs runs --data data/splits/v1 --baseline NAME --out results
"""
import argparse
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import sacrebleu
from sacrebleu.significance import PairedTest

ARCHAIC = re.compile(
    r"\b(thee|thou|thy|thine|hath|hast|doth|dost|unto|shalt|saith|ye|verily|spake|brethren|"
    r"behold|thereof|wherefore|whither|thence|hither|begat)\b|\b\w{3,}eth\b", re.I)


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, line.rstrip("\n").split("\t"))) for line in f]


def holm(pvals):
    """Holm-adjusted p-values (None entries are left as None)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])
    adj, running, m = [None] * len(pvals), 0.0, len(idx)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


FAMILIES = [
    ("Main systems", "E1_nllb600",
     ["E1_scratch", "E1_nllb1.3", "E1_nllb3.3", "E7_qwen3-32b_zs", "E7_qwen3-32b_fs5", "E7_qwen3-32b_fs50"]),
    ("Language tag, full data", "E1_nllb600",
     ["E2_nllb600_new-som", "E2_nllb600_new-gaz+som", "E2_nllb600_new-random", "E2_nllb600_reuse-gaz"]),
    ("Language tag, 2,500 pairs", "E2low_nllb600_new-gaz",
     ["E2low_nllb600_new-som", "E2low_nllb600_new-gaz+som", "E2low_nllb600_new-random", "E2low_nllb600_reuse-gaz"]),
    ("Data, register and domain", "E1_nllb600",
     ["E4_nllb600_bible", "E4_nllb600_bible+dict", "E4_nllb600_bible+modern", "E5_nllb600_web", "E5_nllb600_kjv+web",
      "E6_nllb600_tags", "E6_nllb600_stage2", "E8_nllb600_waxal-bt", "E9_nllb600_english-bt", "E10_nllb600_oromo50k"]),
]

WORD = re.compile(r"[\w']+")


def error_profile(srcs, hyps, refs, tgt_vocab, src_vocab):
    """Shares (%) of outputs with each automatic error type."""
    n = max(1, len(hyps))
    copied = wrong_lang = loops = short = long_ = numbers = 0
    for s, h, r in zip(srcs, hyps, refs):
        hw, sw, rw = WORD.findall(h.lower()), WORD.findall(s.lower()), WORD.findall(r.lower())
        if hw and (h.strip().lower() == s.strip().lower() or
                   len(set(hw) & set(sw)) / max(1, len(set(hw) | set(sw))) >= 0.8):
            copied += 1
        in_t = sum(w in tgt_vocab for w in hw)
        in_s = sum(w in src_vocab and w not in tgt_vocab for w in hw)
        if hw and in_s > in_t:
            wrong_lang += 1
        grams = Counter(tuple(hw[i:i + 4]) for i in range(max(0, len(hw) - 3)))
        if grams and max(grams.values()) >= 3:
            loops += 1
        ratio = len(hw) / max(1, len(rw))
        short += ratio < 0.5
        long_ += ratio > 2.0
        if set(re.findall(r"\d+", s)) != set(re.findall(r"\d+", h)):
            numbers += 1
    return {k: round(100 * v / n, 1) for k, v in (("copied source", copied), ("wrong language", wrong_lang),
                                                     ("repetition loop", loops), ("too short", short),
                                                     ("too long", long_), ("number mismatch", numbers))}


def lines(path):
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data/splits/v1")
    ap.add_argument("--baseline", default=None, help="system name used as the reference in paired tests")
    ap.add_argument("--out", default="results")
    ap.add_argument("--samples", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for p in sorted(Path(args.runs).glob("*/scores.json")):
        name = p.parent.name
        m = re.match(r"(.+)_s(\d+)$", name)
        system, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
        runs[name] = {"system": system, "seed": seed, "dir": p.parent, "scores": json.loads(p.read_text())}

    long_rows = []
    agg = defaultdict(list)
    for name, r in runs.items():
        for part in ("dev", "test"):
            for key, v in r["scores"].get(part, {}).items():
                for metric in ("bleu", "chrf++"):
                    long_rows.append({"run": name, "system": r["system"], "seed": r["seed"], "set": key,
                                      "metric": metric, "value": v[metric]})
                    if part == "test":
                        agg[(r["system"], key, metric)].append(v[metric])
        # Neural metrics (score_neural.py), Sidaama to English test sets only: the per-metric files,
        # the older shared file, and the per-sentence files for any score missing from both.
        neural = {}
        for fname in ("neural_scores.json", "neural_metricx.json", "neural_comet.json"):
            npath = r["dir"] / fname
            if npath.exists():
                neural.update(json.loads(npath.read_text()))
        for seg in r["dir"].glob("*.sid2eng.*.seg"):
            key = seg.name[:-len(".seg")]
            if key not in neural:
                vals = [float(x) for x in seg.read_text().split()]
                neural[key] = round(sum(vals) / len(vals), 4)
        for key, v in sorted(neural.items()):
            tset, _, metric = key.rpartition(".")
            long_rows.append({"run": name, "system": r["system"], "seed": r["seed"], "set": tset,
                              "metric": metric, "value": v})
    with (out / "results_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "system", "seed", "set", "metric", "value"])
        w.writeheader()
        w.writerows(long_rows)

    systems = sorted({r["system"] for r in runs.values()})
    keys = sorted({k for (_, k, _) in agg})
    md = ["# Test results (mean and SD over seeds)", "",
          "| System | Seeds | " + " | ".join(f"{k} chrF++" for k in keys) + " | " +
          " | ".join(f"{k} BLEU" for k in keys) + " |",
          "|---|---|" + "---|" * (2 * len(keys))]
    for s in systems:
        n = len({r["seed"] for r in runs.values() if r["system"] == s})
        cells = []
        for metric in ("chrf++", "bleu"):
            for k in keys:
                vals = agg.get((s, k, metric), [])
                if not vals:
                    cells.append("")
                elif len(vals) == 1:
                    cells.append(f"{vals[0]:.1f}")
                else:
                    cells.append(f"{statistics.mean(vals):.1f} ({statistics.stdev(vals):.1f})")
        md.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
    (out / "results_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Representative run per system: median dev selection score.
    rep = {}
    for s in systems:
        rs = sorted((r for r in runs.values() if r["system"] == s),
                    key=lambda r: r["scores"].get("best_select_chrf++", 0))
        rep[s] = rs[len(rs) // 2]

    tests = {"test_bible": read_tsv(Path(args.data) / "test_bible.tsv"),
             "test_modern": read_tsv(Path(args.data) / "test_modern.tsv")}
    # Comparison families: each experiment table compares its systems with its own reference system,
    # and the Holm correction runs within the table (per test set and direction).
    families = ([("All systems", args.baseline, [x for x in systems if x != args.baseline])] if args.baseline
                else FAMILIES)
    sig = ["# Paired bootstrap resampling against the reference system of each table", "",
           "Representative run per system = median dev selection score. "
           f"{args.samples} bootstrap samples; p-values from sacreBLEU's paired test, Holm-adjusted within "
           "each table, test set and direction.", ""]
    sig_json = {}
    for fam, base, others in families:
        if base not in rep:
            continue
        for tname, rows in tests.items():
            for d in ("sid2eng", "eng2sid"):
                refs = [r["english"] if d == "sid2eng" else r["sidaama"] for r in rows]
                named = []
                for s in [base] + [x for x in others if x in rep]:
                    hp = rep[s]["dir"] / f"{tname}.{d}.hyp"
                    if hp.exists():
                        named.append((s, lines(hp)))
                if len(named) < 2:
                    continue
                metrics = {"chrF++": sacrebleu.metrics.CHRF(word_order=2), "BLEU": sacrebleu.metrics.BLEU()}
                _, res = PairedTest(named, metrics, references=[refs], test_type="bs", n_samples=args.samples)()
                # sacreBLEU keys the results by the score names ("chrF2++", "BLEU"), not by our labels.
                kc = next(k for k in res if k.lower().startswith("chrf"))
                kb = next(k for k in res if k.upper().startswith("BLEU"))
                sig += [f"## {fam}: {tname}, {d} (reference {base})", "",
                        "| System | chrF++ (95% CI) | p | p (Holm) | BLEU (95% CI) | p | p (Holm) |",
                        "|---|---|---|---|---|---|---|"]
                hc = holm([x.p_value for x in res[kc]])
                hb = holm([x.p_value for x in res[kb]])
                for i, (s, _) in enumerate(named):
                    c, b = res[kc][i], res[kb][i]
                    fmt = lambda x: f"{x.score:.1f} ({x.mean - x.ci:.1f} to {x.mean + x.ci:.1f})" if x.ci is not None else f"{x.score:.1f}"
                    pv = lambda p: "" if p is None else f"{p:.4f}"
                    sig.append(f"| {s} | {fmt(c)} | {pv(c.p_value)} | {pv(hc[i])} | {fmt(b)} | {pv(b.p_value)} | {pv(hb[i])} |")
                    sig_json.setdefault(fam, {}).setdefault(f"{tname}.{d}", {})[s] = {
                        "run": rep[s]["dir"].name, "chrf++": round(c.score, 2), "p_chrf": c.p_value, "p_chrf_holm": hc[i],
                        "bleu": round(b.score, 2), "p_bleu": b.p_value, "p_bleu_holm": hb[i]}
                sig.append("")
    (out / "significance.md").write_text("\n".join(sig) + "\n", encoding="utf-8")
    (out / "significance.json").write_text(json.dumps(sig_json, indent=1), encoding="utf-8")

    reg = ["# Archaic King James wording in English output for the modern test set", "",
           "| System | Outputs with archaic wording | Reference share |", "|---|---|---|"]
    refs = [r["english"] for r in tests["test_modern"]]
    ref_share = 100 * sum(bool(ARCHAIC.search(x)) for x in refs) / len(refs)
    reg_json = {"_reference": round(ref_share, 2)}
    for s in systems:
        shares = []
        for r in (x for x in runs.values() if x["system"] == s):
            hp = r["dir"] / "test_modern.sid2eng.hyp"
            if hp.exists():
                hyps = lines(hp)
                shares.append(100 * sum(bool(ARCHAIC.search(x)) for x in hyps) / max(1, len(hyps)))
        if shares:
            mean = statistics.mean(shares)
            sd = statistics.stdev(shares) if len(shares) > 1 else None
            reg_json[s] = {"mean": round(mean, 2), "sd": None if sd is None else round(sd, 2), "runs": len(shares)}
            reg.append(f"| {s} | {mean:.1f}%" + (f" ({sd:.1f})" if sd is not None else "") + f" | {ref_share:.1f}% |")
    (out / "register.md").write_text("\n".join(reg) + "\n", encoding="utf-8")
    (out / "register.json").write_text(json.dumps(reg_json, indent=1), encoding="utf-8")

    train = read_tsv(Path(args.data) / "train.tsv")
    vocab = {"eng": {w for r in train for w in WORD.findall(r["english"].lower())},
             "sid": {w for r in train for w in WORD.findall(r["sidaama"].lower())}}
    err = ["# Automatic error profile (representative run per system, % of outputs)", ""]
    err_json = {}
    cols = ["copied source", "wrong language", "repetition loop", "too short", "too long", "number mismatch"]
    for tname in ("test_modern", "test_bible"):
        rows = tests[tname]
        for d in ("sid2eng", "eng2sid"):
            sk, tk, tv, sv = ("sidaama", "english", "eng", "sid") if d == "sid2eng" else ("english", "sidaama", "sid", "eng")
            err += [f"## {tname}, {d}", "", "| System | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for s in systems:
                hp = rep[s]["dir"] / f"{tname}.{d}.hyp"
                if not hp.exists():
                    continue
                prof = error_profile([r[sk] for r in rows], lines(hp), [r[tk] for r in rows], vocab[tv], vocab[sv])
                err.append(f"| {s} | " + " | ".join(f"{prof[c]:.1f}" for c in cols) + " |")
                err_json.setdefault(f"{tname}.{d}", {})[s] = prof
            err.append("")
    (out / "errors.md").write_text("\n".join(err) + "\n", encoding="utf-8")
    (out / "errors.json").write_text(json.dumps(err_json, indent=1), encoding="utf-8")
    print((out / "results_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
