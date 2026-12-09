"""Sidaama monolingual text from the WAXAL speech corpus (google/WaxalNLP, CC BY-SA 4.0).

Only the transcript column of the labelled Sidaama ASR files (train and test parquet shards) is
read, through HTTP range requests, so the audio is never downloaded. Transcripts are normalised
like the corpus, de-duplicated, and every transcript that is identical or near-identical
(character 5-gram Jaccard >= 0.7) to a Sidaama sentence in our dev or test sets is removed, so
that back-translation cannot leak test material into training. WAXAL prompts may overlap with the
modern part of our corpus; the overlap is reported.

Output: data/mono/waxal_sid.txt and data/mono/waxal_sid_stats.json
Usage (from the project root): python scripts/fetch_waxal_text.py --data data/splits/v1
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_splits import NearIndex, key  # noqa: E402
from prepare_corpus import normalise  # noqa: E402

REPO = "datasets/google/WaxalNLP"


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, l.rstrip("\n").split("\t"))) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/splits/v1")
    ap.add_argument("--out", default="data/mono")
    a = ap.parse_args()
    fs = HfFileSystem()
    files = sorted(f for f in fs.glob(f"{REPO}/data/ASR/sid/*.parquet") if "unlabeled" not in f)
    print(len(files), "labelled shards", flush=True)
    schema = pq.ParquetFile(fs.open(files[0])).schema_arrow
    print("schema:", schema, flush=True)
    text_cols = [n for n in schema.names if re.search(r"transcri|text|sentence", n, re.I)]
    col = text_cols[0]
    print("text column:", col, flush=True)
    raw = []
    for f in files:
        with fs.open(f) as fh:
            t = pq.read_table(fh, columns=[col])
        vals = [v for v in t.column(col).to_pylist() if v]
        raw.extend(vals)
        print(f, len(vals), flush=True)

    texts, seen = [], set()
    for v in raw:
        n = normalise(v)
        if n and len(n.split()) >= 3 and key(n) not in seen:
            seen.add(key(n))
            texts.append(n)

    eval_sd, eval_rows = NearIndex(), []
    for name in ("dev.tsv", "test_bible.tsv", "test_modern.tsv"):
        for r in read_tsv(Path(a.data) / name):
            eval_sd.add(r["sidaama"])
            eval_rows.append(r)
    train_sd = NearIndex()
    for r in read_tsv(Path(a.data) / "train.tsv"):
        train_sd.add(r["sidaama"])
    kept, dropped_eval, in_train = [], 0, 0
    for t in texts:
        if eval_sd.hit(t):
            dropped_eval += 1
            continue
        if train_sd.hit(t):
            in_train += 1
        kept.append(t)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "waxal_sid.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
    stats = {"shards": len(files), "transcripts": len(raw), "unique_normalised_3plus_words": len(texts),
             "removed_overlapping_dev_or_test": dropped_eval, "overlapping_train_kept": in_train,
             "kept": len(kept), "words_kept": sum(len(t.split()) for t in kept), "column": col}
    (out / "waxal_sid_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
