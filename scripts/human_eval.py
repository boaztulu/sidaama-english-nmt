"""Human evaluation kit (Error Span Annotation, ESA) and its analysis.

make:    samples 150 test segments per direction (100 modern, 50 Bible; fixed seed), puts the
         outputs of the chosen systems and the human reference in one shuffled pool, adds damaged
         control items (10%), and writes one sheet per evaluator. Every item is rated by 3 of the
         4 evaluators. The key that links items to systems stays in human_eval/key.csv.
analyse: reads the filled sheets (column "score", 0 to 100) and reports the mean score per
         system and direction, the control-item check per evaluator, and Krippendorff's alpha
         (interval metric) for agreement.

Usage:
  python human_eval.py make --data data/splits/v1 --systems SCRATCH=runs/A NLLB=runs/B LLM=runs/C --out human_eval
  python human_eval.py analyse --out human_eval
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

N_EVALUATORS = 4
RATERS_PER_ITEM = 3


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, line.rstrip("\n").split("\t"))) for line in f]


def damage(text, rng):
    """Control item: drop about a third of the words and swap two of the rest."""
    w = text.split()
    if len(w) < 4:
        return " ".join(w[::-1])
    keep = [x for x in w if rng.random() > 0.35] or w[:1]
    if len(keep) > 2:
        i, j = rng.sample(range(len(keep)), 2)
        keep[i], keep[j] = keep[j], keep[i]
    return " ".join(keep)


def make(a):
    rng = random.Random(20261125)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    systems = dict(s.split("=", 1) for s in a.systems)
    tests = {"test_modern": read_tsv(Path(a.data) / "test_modern.tsv"),
             "test_bible": read_tsv(Path(a.data) / "test_bible.tsv")}
    items = []
    for d, (sk, tk) in {"sid2eng": ("sidaama", "english"), "eng2sid": ("english", "sidaama")}.items():
        hyps = {name: {t: (Path(p) / f"{t}.{d}.hyp").read_text(encoding="utf-8").rstrip("\n").split("\n")
                       for t in tests} for name, p in systems.items()}
        for t, k in (("test_modern", 100), ("test_bible", 50)):
            for i in sorted(rng.sample(range(len(tests[t])), k)):
                row = tests[t][i]
                cands = {name: hyps[name][t][i] for name in systems}
                cands["HUMAN"] = row[tk]
                for name, text in cands.items():
                    items.append({"direction": d, "set": t, "segment": row["id"], "source": row[sk],
                                  "system": name, "translation": text})
                if rng.random() < 0.10:
                    items.append({"direction": d, "set": t, "segment": row["id"], "source": row[sk],
                                  "system": "CONTROL", "translation": damage(row[tk], rng)})
    rng.shuffle(items)
    for n, it in enumerate(items):
        it["item"] = f"i{n:05d}"
    # Each item goes to 3 of the 4 evaluators, rotating which one is left out.
    sheets = defaultdict(list)
    for n, it in enumerate(items):
        skip = n % N_EVALUATORS
        for e in range(N_EVALUATORS):
            if e != skip:
                sheets[e + 1].append(it)
    for e, rows in sheets.items():
        for d in ("sid2eng", "eng2sid"):
            path = out / f"sheet_evaluator{e}_{d}.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["item", "source", "translation", "error_spans", "score"])
                for it in rows:
                    if it["direction"] == d:
                        w.writerow([it["item"], it["source"], it["translation"], "", ""])
    with (out / "key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item", "direction", "set", "segment", "system"])
        w.writeheader()
        for it in items:
            w.writerow({k: it[k] for k in w.fieldnames})
    print(f"{len(items)} items, {len(sheets)} evaluators, sheets in {out}")


def alpha_interval(units):
    """Krippendorff's alpha, interval metric. units: list of lists of ratings (one list per item)."""
    pairable = [u for u in units if len(u) >= 2]
    n = sum(len(u) for u in pairable)
    if n < 2:
        return None
    d_o = sum(sum((a - b) ** 2 for i, a in enumerate(u) for j, b in enumerate(u) if i != j) / (len(u) - 1)
              for u in pairable) / n
    vals = [v for u in pairable for v in u]
    d_e = sum((a - b) ** 2 for i, a in enumerate(vals) for j, b in enumerate(vals) if i != j) / (n * (n - 1))
    return 1 - d_o / d_e if d_e else None


def analyse(a):
    out = Path(a.out)
    key = {r["item"]: r for r in csv.DictReader((out / "key.csv").open(encoding="utf-8"))}
    ratings = defaultdict(list)
    per_eval = defaultdict(lambda: defaultdict(list))
    for path in sorted(out.glob("sheet_evaluator*_*.csv")):
        ev = path.stem.split("_")[1]
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            if r.get("score", "").strip():
                s = float(r["score"])
                ratings[r["item"]].append(s)
                per_eval[ev][key[r["item"]]["system"] == "CONTROL"].append(s)
    table = defaultdict(list)
    for item, scores in ratings.items():
        k = key[item]
        table[(k["direction"], k["system"])].append(sum(scores) / len(scores))
    lines = ["| Direction | System | Items | Mean ESA score |", "|---|---|---|---|"]
    for (d, s), v in sorted(table.items()):
        lines.append(f"| {d} | {s} | {len(v)} | {sum(v) / len(v):.1f} |")
    lines += ["", "| Evaluator | Mean on normal items | Mean on control items |", "|---|---|---|"]
    for ev, parts in sorted(per_eval.items()):
        m = lambda x: f"{sum(x) / len(x):.1f}" if x else ""
        lines.append(f"| {ev} | {m(parts[False])} | {m(parts[True])} |")
    for d in ("sid2eng", "eng2sid"):
        units = [v for i, v in ratings.items() if key[i]["direction"] == d and key[i]["system"] != "CONTROL"]
        al = alpha_interval(units)
        lines.append(f"\nKrippendorff's alpha (interval), {d}: {al:.3f}" if al is not None else f"\nalpha {d}: n/a")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--data", default="data/splits/v1")
    m.add_argument("--systems", nargs="+", required=True)
    m.add_argument("--out", default="human_eval")
    n = sub.add_parser("analyse")
    n.add_argument("--out", default="human_eval")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else analyse(a)


if __name__ == "__main__":
    main()
