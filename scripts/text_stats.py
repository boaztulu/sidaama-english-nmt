"""Sentence length and test-set vocabulary coverage of the corpus, for Figs. 1 and 2 of the paper.

Reads the split files of split v1 (data/splits/v1: train, dev, test_bible and test_modern, which
together hold every pair of the corpus once) and writes numbers only, no text, to
results/text_stats.json:

- pairs and words per sentence (whitespace tokens) by part of the corpus, with the modern
  sentences in their three groups: the 5th, 25th, 50th, 75th and 95th percentiles and the mean;
- the share of word tokens of each test set, on each side, whose word never occurs in the
  training split (all of it, or its Bible verses alone). Words are lower-cased runs of letters;
  in Sidaama the apostrophe (the glottal stop) counts as a letter.

Usage (from the repository root): python -I -X utf8 scripts/text_stats.py
"""
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SPLIT = HERE / "data" / "splits" / "v1"
PARTS = ["bible", "dictionary", "modern:news_encyclopaedic", "modern:dialogue", "modern:health"]
WORD = {"sidaama": re.compile(r"'*[a-z]+(?:'+[a-z]*)*"), "english": re.compile(r"[a-z]+(?:'[a-z]+)?")}


def read(name):
    csv.field_size_limit(10 ** 9)
    with (SPLIT / f"{name}.tsv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def part(row):
    return f"modern:{row['mtype']}" if row["domain"] == "modern" else row["domain"]


def words(text, side):
    return WORD[side].findall(text.lower())


def summary(values):
    q = statistics.quantiles(values, n=20, method="inclusive")
    return {"n": len(values), "p5": q[0], "p25": q[4], "p50": q[9], "p75": q[14], "p95": q[18],
            "mean": round(statistics.mean(values), 2), "max": max(values)}


def main():
    splits = {name: read(name) for name in ("train", "dev", "test_bible", "test_modern")}
    rows = [r for rs in splits.values() for r in rs]
    lengths = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for side in ("sidaama", "english"):
            lengths[part(r)][side].append(len(r[side].split()))
    out = {"pairs": {p: len(lengths[p]["sidaama"]) for p in PARTS},
           "words_per_sentence": {p: {s: summary(v) for s, v in lengths[p].items()} for p in PARTS}}
    assert sum(out["pairs"].values()) == len(rows), "a pair falls outside the five parts"

    unseen = {}
    for side in ("sidaama", "english"):
        vocab_all, vocab_bible = set(), set()
        for r in splits["train"]:
            w = words(r[side], side)
            vocab_all.update(w)
            if r["domain"] == "bible":
                vocab_bible.update(w)
        for test in ("test_bible", "test_modern"):
            tokens = [w for r in splits[test] for w in words(r[side], side)]
            # Four decimals, so that the one-decimal values of the paper are rounded only once.
            unseen[f"{test}.{side}"] = {
                "tokens": len(tokens),
                "pct_unseen_all_training": round(100 * sum(w not in vocab_all for w in tokens) / len(tokens), 4),
                "pct_unseen_bible_training": round(100 * sum(w not in vocab_bible for w in tokens) / len(tokens), 4)}
    out["unseen_word_tokens"] = unseen
    out["pairs_total"] = len(rows)
    path = HERE / "results" / "text_stats.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} pairs -> {path}")
    for k, v in unseen.items():
        print(k, v)


if __name__ == "__main__":
    main()
