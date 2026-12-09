"""LaTeX tables of the results section, built from the files that collect_results.py writes.

Inputs (--results, default results/): results_long.csv (chrF++, BLEU and the neural metrics of
every run) and register.json (archaic wording in English output for the modern test set).
Outputs: paper/tab_main.tex, paper/tab_neural.tex, paper/tab_tag.tex and paper/tab_data.tex.
Each cell is the mean over seeds with the standard deviation in parentheses; a system with a
single run shows its value alone. No value is set in bold (the writing rules).

Usage (from the repository root): python -X utf8 scripts/paper_tables.py [--results results]
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CONDITIONS = [("test_bible", "sid2eng"), ("test_bible", "eng2sid"), ("test_modern", "sid2eng"), ("test_modern", "eng2sid")]
HEAD4 = (r" & \multicolumn{2}{c}{Bible test set} & \multicolumn{2}{c}{Modern test set} \\" "\n"
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
         r"System & Sid to Eng & Eng to Sid & Sid to Eng & Eng to Sid \\")

MAIN = [("Transformer from scratch", "E1_scratch"),
        ("NLLB-200 600M, not fine-tuned", "E1zero_nllb600_as-oromo"),
        ("NLLB-200 1.3B, not fine-tuned", "E1zero_nllb1.3_as-oromo"),
        ("NLLB-200 3.3B, not fine-tuned", "E1zero_nllb3.3_as-oromo"),
        ("NLLB-200 600M, fine-tuned", "E1_nllb600"),
        ("NLLB-200 1.3B, fine-tuned", "E1_nllb1.3"),
        ("NLLB-200 3.3B, fine-tuned", "E1_nllb3.3"),
        ("Qwen3-32B, zero-shot", "E7_qwen3-32b_zs"),
        ("Qwen3-32B, 5 examples", "E7_qwen3-32b_fs5"),
        ("Qwen3-32B, 50 examples", "E7_qwen3-32b_fs50")]
TAG = [("New tag from Oromo (default)", "gaz"), ("New tag from Somali", "som"),
       ("New tag from the mean of both", "gaz+som"), ("New tag at random", "random"),
       ("Oromo tag reused", "reuse")]
TAG_FULL = {"gaz": "E1_nllb600", "som": "E2_nllb600_new-som", "gaz+som": "E2_nllb600_new-gaz+som",
            "random": "E2_nllb600_new-random", "reuse": "E2_nllb600_reuse-gaz"}
TAG_LOW = {"gaz": "E2low_nllb600_new-gaz", "som": "E2low_nllb600_new-som", "gaz+som": "E2low_nllb600_new-gaz+som",
           "random": "E2low_nllb600_new-random", "reuse": "E2low_nllb600_reuse-gaz"}
DATA = [("All data (default)", "E1_nllb600"),
        ("Bible verses only", "E4_nllb600_bible"),
        ("Bible and dictionary", "E4_nllb600_bible+dict"),
        ("Bible and modern pool", "E4_nllb600_bible+modern"),
        ("World English Bible", "E5_nllb600_web"),
        ("Both English Bibles", "E5_nllb600_kjv+web"),
        ("Domain tags", "E6_nllb600_tags"),
        ("Second stage, modern pairs", "E6_nllb600_stage2"),
        ("Back-translated WAXAL text", "E8_nllb600_waxal-bt"),
        ("Back-translated English text", "E9_nllb600_english-bt"),
        ("English-Oromo pairs added", "E10_nllb600_oromo50k")]
PENDING = r"\textit{pending}"


def load(results):
    vals = defaultdict(list)       # (system, set, metric) -> values over runs
    by_run = defaultdict(dict)     # (system, run) -> {(set, metric): value}
    for r in csv.DictReader((results / "results_long.csv").open(encoding="utf-8")):
        if r["set"].startswith("test"):
            vals[(r["system"], r["set"], r["metric"])].append(float(r["value"]))
            by_run[(r["system"], r["run"])][(r["set"], r["metric"])] = float(r["value"])
    return vals, by_run


def cell(v, digits=1):
    if not v:
        return PENDING, None
    m = statistics.mean(v)
    if len(v) == 1:
        return f"{m:.{digits}f}", m
    return f"{m:.{digits}f} ({statistics.stdev(v):.{digits}f})", m


def table(label, caption, colspec, head, body, colsep=None):
    sep = [rf"\setlength{{\tabcolsep}}{{{colsep}}}"] if colsep else []
    return "\n".join([r"\begin{table}[t]", *sep, rf"\caption{{{caption}}}\label{{{label}}}",
                      r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}" + colspec + "}", r"\toprule", head,
                      r"\midrule", *body, r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""])


def main_table(vals):
    body = []
    for label, sys in MAIN:
        row = [cell(vals.get((sys, f"{t}.{d}", "chrf++"), []))[0] for t, d in CONDITIONS]
        body.append(f"{label} & " + " & ".join(row) + r" \\")
        if sys in ("E1_scratch", "E1zero_nllb3.3_as-oromo", "E1_nllb3.3"):
            body.append(r"\addlinespace")
    return table("tab:main", "Test chrF++ of the main systems, with the standard deviation over three seeds for "
                 "the trained systems",
                 "lcccc", HEAD4, body)


def neural_table(vals):
    head = (r" & \multicolumn{2}{c}{Bible test set} & \multicolumn{2}{c}{Modern test set} \\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"System & MetricX-24 & COMET-22 & MetricX-24 & COMET-22 \\")
    body = []
    for label, sys in MAIN:
        row = []
        for t in ("test_bible", "test_modern"):
            row.append(cell(vals.get((sys, f"{t}.sid2eng", "metricx"), []), 2)[0])
            row.append(cell([100 * x for x in vals.get((sys, f"{t}.sid2eng", "comet"), [])], 1)[0])
        body.append(f"{label} & " + " & ".join(row) + r" \\")
        if sys in ("E1_scratch", "E1zero_nllb3.3_as-oromo", "E1_nllb3.3"):
            body.append(r"\addlinespace")
    return table("tab:neural", "Neural metrics for translation into English (MetricX-24, lower is better; "
                 "COMET-22 times 100)", "lcccc", head, body)


def per_seed_average(by_run, system, tset):
    """Mean chrF++ over the two directions, one value per run of the system."""
    out = []
    for (s, _run), sc in by_run.items():
        if s == system:
            pair = [sc.get((f"{tset}.{d}", "chrf++")) for d in ("sid2eng", "eng2sid")]
            if None not in pair:
                out.append(sum(pair) / 2)
    return out


def tag_table(by_run):
    head = (r" & \multicolumn{2}{c}{Full training data} & \multicolumn{2}{c}{2,500 training pairs} \\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"Sidaama tag & Bible & Modern & Bible & Modern \\")
    body = []
    for label, key in TAG:
        row = [cell(per_seed_average(by_run, src[key], t))[0] for src in (TAG_FULL, TAG_LOW)
               for t in ("test_bible", "test_modern")]
        body.append(f"{label} & " + " & ".join(row) + r" \\")
    return table("tab:tag", "Test chrF++ for five ways of introducing Sidaama into NLLB-200 600M, "
                 "averaged over both directions", "lcccc", head, body)


def data_table(vals, register):
    head = (r" & \multicolumn{2}{c}{Bible test set} & \multicolumn{2}{c}{Modern test set} & \\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"Training condition & Sid to Eng & Eng to Sid & Sid to Eng & Eng to Sid & Archaic (\%) \\")
    body = []
    for label, sys in DATA:
        row = [cell(vals.get((sys, f"{t}.{d}", "chrf++"), []))[0] for t, d in CONDITIONS]
        reg = register.get(sys)
        row.append(PENDING if not reg else (f"{reg['mean']:.1f}" + (f" ({reg['sd']:.1f})" if reg.get("sd") is not None else "")))
        body.append(f"{label} & " + " & ".join(row) + r" \\")
    return table("tab:train", "Test chrF++ of NLLB-200 600M under different training data, and the share of "
                 "English outputs for modern text with archaic wording", "lccccc", head, body, colsep="4pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "paper"))
    a = ap.parse_args()
    results, out = Path(a.results), Path(a.out)
    vals, by_run = load(results)
    reg_path = results / "register.json"
    register = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    files = {"tab_main.tex": main_table(vals), "tab_neural.tex": neural_table(vals),
             "tab_tag.tex": tag_table(by_run), "tab_data.tex": data_table(vals, register)}
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text("% Generated by scripts/paper_tables.py. Do not edit by hand.\n" + text,
                                encoding="utf-8", newline="\n")
        print(name, text.count(PENDING), "pending cells")


if __name__ == "__main__":
    main()
