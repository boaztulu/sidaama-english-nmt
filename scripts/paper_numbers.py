"""Write paper/numbers.tex: every number the manuscript quotes, as LaTeX macros.

Data numbers come from the statistics files of the corpus pipeline; result numbers come from the
results folder written by collect_results.py (results/results_long.csv and friends). The text of
the paper uses only these macros, so each number can be traced to a file.

Usage (from the repository root): python -I -X utf8 scripts/paper_numbers.py [--results results]
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

# Letters-only aliases of the systems (LaTeX macro names cannot hold digits or punctuation).
ALIAS = {"E1_scratch": "Scratch", "E1_nllb600": "Small", "E1_nllb1.3": "Medium", "E1_nllb3.3": "Large",
         "E1zero_nllb600_as-oromo": "ZeroSmall", "E1zero_nllb1.3_as-oromo": "ZeroMedium",
         "E1zero_nllb3.3_as-oromo": "ZeroLarge",
         "E7_qwen3-32b_zs": "QwenZero", "E7_qwen3-32b_fs5": "QwenFive", "E7_qwen3-32b_fs50": "QwenFifty",
         "E2_nllb600_new-som": "TagSom", "E2_nllb600_new-gaz+som": "TagMean", "E2_nllb600_new-random": "TagRandom",
         "E2_nllb600_reuse-gaz": "TagReuse",
         "E2low_nllb600_new-gaz": "LowGaz", "E2low_nllb600_new-som": "LowSom", "E2low_nllb600_new-gaz+som": "LowMean",
         "E2low_nllb600_new-random": "LowRandom", "E2low_nllb600_reuse-gaz": "LowReuse",
         "E3_nllb600_1000": "CurveNllbOne", "E3_nllb600_5000": "CurveNllbFive", "E3_nllb600_10000": "CurveNllbTen",
         "E3_scratch_1000": "CurveScratchOne", "E3_scratch_2500": "CurveScratchTwo",
         "E3_scratch_5000": "CurveScratchFive", "E3_scratch_10000": "CurveScratchTen",
         "E4_nllb600_bible": "DataBible", "E4_nllb600_bible+dict": "DataDict", "E4_nllb600_bible+modern": "DataModern",
         "E5_nllb600_web": "RegWeb", "E5_nllb600_kjv+web": "RegBoth",
         "E6_nllb600_tags": "DomTags", "E6_nllb600_stage2": "DomStage",
         "E8_nllb600_waxal-bt": "BtWaxal", "E9_nllb600_english-bt": "BtEnglish", "E10_nllb600_oromo50k": "Oromo"}
COND = {"test_bible.sid2eng": "BibleSE", "test_bible.eng2sid": "BibleES", "test_modern.sid2eng": "ModernSE",
        "test_modern.eng2sid": "ModernES", "test_bible_web.sid2eng": "WebSE", "test_bible_web.eng2sid": "WebES"}
METRIC = {"chrf++": "", "bleu": "Bleu", "metricx": "Mx", "comet": "Comet"}
KIND = {"copied source": "Copy", "wrong language": "Lang", "repetition loop": "Loop", "too short": "Short",
        "too long": "Long", "number mismatch": "Num"}
# The five ways of introducing Sidaama (Table tab:tag), with the full data and with 2,500 pairs.
TAG_FULL = ["E1_nllb600", "E2_nllb600_new-som", "E2_nllb600_new-gaz+som", "E2_nllb600_new-random",
            "E2_nllb600_reuse-gaz"]
TAG_LOW = ["E2low_nllb600_new-gaz", "E2low_nllb600_new-som", "E2low_nllb600_new-gaz+som",
           "E2low_nllb600_new-random", "E2low_nllb600_reuse-gaz"]
# Differences quoted in the text, \r<Name> = (first system) minus (second system), from the rounded
# means that the tables show, so that the text and the tables agree to the last digit.
DIFF = {"rGainMediumBibleSE": ("Medium", "Small", "BibleSE"),
        "rGainMediumModernSE": ("Medium", "Small", "ModernSE"),
        "rGainMediumWebSE": ("Medium", "Small", "WebSE"),
        "rGainMediumBibleES": ("Medium", "Small", "BibleES"),
        "rGainMediumModernES": ("Medium", "Small", "ModernES"),
        "rGainDomTagsModernSE": ("DomTags", "Small", "ModernSE"),
        "rGainBtEnglishModernSE": ("BtEnglish", "Small", "ModernSE"),
        "rGainDataModernModernSE": ("DataModern", "DataBible", "ModernSE"),
        "rGainDataModernModernES": ("DataModern", "DataBible", "ModernES"),
        "rGapSmallSE": ("Small", "Small", ("BibleSE", "ModernSE")),
        "rGapMediumSE": ("Medium", "Medium", ("BibleSE", "ModernSE")),
        "rGapScratchSE": ("Scratch", "Scratch", ("BibleSE", "ModernSE")),
        # Losses against the default, \r<Name> = default minus condition (Fig. fig:train).
        "rLossDataBibleModernSE": ("Small", "DataBible", "ModernSE"),
        "rLossDataDictModernES": ("Small", "DataDict", "ModernES"),
        "rLossRegWebBibleSE": ("Small", "RegWeb", "BibleSE"),
        "rLossRegBothBibleSE": ("Small", "RegBoth", "BibleSE"),
        "rLossOromoBibleSE": ("Small", "Oromo", "BibleSE")}
# Parts of the corpus in results/text_stats.json (Fig. fig:corpus) and their macro names.
LEN_PARTS = {"bible": "Bible", "dictionary": "Dict", "modern:news_encyclopaedic": "News",
             "modern:dialogue": "Dialogue", "modern:health": "Health"}


def fmt_int(n):
    return f"{n:,}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "paper" / "numbers.tex"))
    a = ap.parse_args()
    m = {}
    master = json.loads((HERE / "data/master/master_stats.json").read_text(encoding="utf-8"))
    splits = json.loads((HERE / "data/splits/v1/splits_stats.json").read_text(encoding="utf-8"))
    waxal = json.loads((HERE / "data/mono/waxal_sid_stats.json").read_text(encoding="utf-8"))
    n = master["unique_pairs"]
    dom = master["domains"]
    meth = master["match_methods"]
    m.update({
        "nRows": fmt_int(master["raw_rows_kept"]), "nDup": fmt_int(master["exact_duplicates_removed"]),
        "nPairs": fmt_int(n), "nBible": fmt_int(dom["bible"]), "pBible": f"{100 * dom['bible'] / n:.1f}",
        "nDict": fmt_int(dom["dictionary"]), "pDict": f"{100 * dom['dictionary'] / n:.1f}",
        "nModern": fmt_int(dom["modern"]), "pModern": f"{100 * dom['modern'] / n:.1f}",
        "nExact": fmt_int(meth["exact"]), "nNearExact": fmt_int(meth["near_exact"]),
        "nPartVerse": fmt_int(meth["part_of_verse"]),
    })
    c, t = splits["counts"], splits["totals"]
    modern_train = sum(v for k, v in c["train"].items() if k.startswith("modern"))
    modern_dev = sum(v for k, v in c["dev"].items() if k.startswith("modern"))
    m.update({
        "nTrain": fmt_int(t["train"]), "nTrainBible": fmt_int(c["train"]["bible"]),
        "nTrainDict": fmt_int(c["train"]["dictionary"]), "nTrainModern": fmt_int(modern_train),
        "nDev": fmt_int(t["dev"]), "nDevBible": fmt_int(c["dev"]["bible"]), "nDevModern": fmt_int(modern_dev),
        "nTestBible": fmt_int(t["test_bible"]), "nTestModern": fmt_int(t["test_modern"]),
        "nTestDialogue": fmt_int(c["test_modern"].get("modern:dialogue", 0)),
        "nTestHealth": fmt_int(c["test_modern"].get("modern:health", 0)),
        "nTestNews": fmt_int(c["test_modern"].get("modern:news_encyclopaedic", 0)),
        "nLeakMoved": fmt_int(sum(splits["moved_to_train_for_leakage"].values())),
        "nWaxalUtt": fmt_int(waxal["transcripts"]), "nWaxal": fmt_int(waxal["kept"]),
        "nWaxalWords": fmt_int(waxal["words_kept"]),
    })

    dm = json.loads((HERE / "data/master/dictionaria_match.json").read_text(encoding="utf-8"))
    m.update({"nDictionaria": fmt_int(dm["dictionaria_entries"]), "pDictHead": f"{dm['pct_headword_match']:.1f}",
              "pDictFull": f"{dm['pct_full_match']:.1f}", "pSidApos": f"{dm['pct_sidaama_with_apostrophe']:.1f}"})

    om = json.loads((HERE / "data/extra/oromo_en_stats.json").read_text(encoding="utf-8"))
    m.update({"nOromoPairs": fmt_int(om["oromo_pairs_written"]), "nOromoTico": fmt_int(om["tico19_in_oromo"]),
              "nEnglishMono": fmt_int(om["english_sentences_written"]),
              "nOromoPool": fmt_int(om["nllb"]["kept_after_filters"]), "nOromoMined": fmt_int(om["nllb"]["pairs"])})

    # Sentence length and unseen vocabulary (scripts/text_stats.py): \nLen<Part><Side> is the median number
    # of words per sentence, \pUnseen<Side><TestSet> the percentage of test-set word tokens whose word never
    # occurs in the training split (...BibleOnly: in its Bible verses).
    ts = Path(a.results) / "text_stats.json"
    if ts.exists():
        st = json.loads(ts.read_text(encoding="utf-8"))
        for key, alias in LEN_PARTS.items():
            for side, sname in (("sidaama", "Sid"), ("english", "Eng")):
                m[f"nLen{alias}{sname}"] = f"{st['words_per_sentence'][key][side]['p50']:.0f}"
        for test, tname in (("test_bible", "Bible"), ("test_modern", "Modern")):
            for side, sname in (("sidaama", "Sid"), ("english", "Eng")):
                u = st["unseen_word_tokens"][f"{test}.{side}"]
                m[f"pUnseen{sname}{tname}"] = f"{u['pct_unseen_all_training']:.1f}"
                m[f"pUnseen{sname}{tname}BibleOnly"] = f"{u['pct_unseen_bible_training']:.1f}"

    # Result macros: \r<System><Condition><Metric>, e.g. \rSmallModernSE is the mean test chrF++ of
    # fine-tuned NLLB-200 600M on the modern test set from Sidaama to English (\rSmallModernSESd its SD).
    res = Path(a.results) / "results_long.csv"
    if res.exists():
        vals = defaultdict(list)
        for r in csv.DictReader(res.open(encoding="utf-8")):
            if r["set"].startswith("test") and r["system"] in ALIAS and r["set"] in COND:
                vals[(r["system"], r["set"], r["metric"])].append(float(r["value"]))
        for (system, s, metric), v in vals.items():
            if metric not in METRIC:
                continue
            scale, digits = (100, 1) if metric == "comet" else (1, 2 if metric == "metricx" else 1)
            base = f"r{ALIAS[system]}{COND[s]}{METRIC[metric]}"
            m[base] = f"{scale * statistics.mean(v):.{digits}f}"
            if len(v) > 1:
                m[f"{base}Sd"] = f"{scale * statistics.stdev(v):.{digits}f}"
    if res.exists():
        # Tag options: spread of the option means (each averaged over both directions, as in
        # Table tab:tag) and the largest standard deviation over seeds of a single option.
        by_run = defaultdict(dict)
        for r in csv.DictReader(res.open(encoding="utf-8")):
            if r["metric"] == "chrf++" and r["set"].startswith("test"):
                by_run[(r["system"], r["run"])][r["set"]] = float(r["value"])
        for label, options in (("Full", TAG_FULL), ("Low", TAG_LOW)):
            sds = []
            for tset, tname in (("test_bible", "Bible"), ("test_modern", "Modern")):
                means = []
                for system in options:
                    per_seed = [(sc[f"{tset}.sid2eng"] + sc[f"{tset}.eng2sid"]) / 2
                                for (s, _), sc in by_run.items() if s == system]
                    means.append(round(statistics.mean(per_seed), 1))
                    sds.append(statistics.stdev(per_seed))
                m[f"rTagSpread{label}{tname}"] = f"{max(means) - min(means):.1f}"
            m[f"rTagSdMax{label}"] = f"{max(sds):.1f}"
        # Systems of Fig. fig:gap trained on the corpus: every system outside the hyperparameter search
        # (E1lr_, E1sweep_) except NLLB-200 without fine-tuning and the prompted Qwen3-32B.
        systems = {s for s, _ in by_run}
        m["nSystemsTrained"] = str(sum(1 for s in systems
                                       if not s.startswith(("E1lr_", "E1sweep_", "E1zero", "E7_qwen"))))
        for name, (sa, sb, cond) in DIFF.items():
            ca, cb = cond if isinstance(cond, tuple) else (cond, cond)
            m[name] = f"{float(m[f'r{sa}{ca}']) - float(m[f'r{sb}{cb}']):.1f}"
    reg = Path(a.results) / "register.json"
    if reg.exists():
        rj = json.loads(reg.read_text(encoding="utf-8"))
        m["rArchRef"] = f"{rj['_reference']:.1f}"
        for system, alias in ALIAS.items():
            if system in rj:
                m[f"rArch{alias}"] = f"{rj[system]['mean']:.1f}"
    # Automatic error profile of the representative run: \rErr<System><Condition><Kind>, percent.
    err = Path(a.results) / "errors.json"
    if err.exists():
        for cond, systems in json.loads(err.read_text(encoding="utf-8")).items():
            for system, kinds in systems.items():
                if cond in COND and system in ALIAS:
                    for kind, v in kinds.items():
                        m[f"rErr{ALIAS[system]}{COND[cond]}{KIND[kind]}"] = f"{v:.1f}"

    lines = ["% Generated by scripts/paper_numbers.py. Do not edit by hand."]
    for k in sorted(m):
        lines.append(f"\\newcommand{{\\{k}}}{{{m[k]}\\xspace}}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")  # LF line endings
    print(f"{len(m)} macros -> {out}")


if __name__ == "__main__":
    main()
