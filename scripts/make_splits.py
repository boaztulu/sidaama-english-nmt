"""Phase 1, step 2: one fixed, leakage-controlled split of the master corpus (split v1).

Design
- Bible verses are split by whole books, so that no passage, chapter or neighbouring verse of a
  test book is seen in training. Test and development books cover narrative, wisdom, poetry,
  gospel and epistle, and avoid books with long parallels (Kings and Chronicles, the synoptic
  gospels).
- Modern sentences (about 1,100) are split at random, stratified by a rough type (dialogue,
  health, news and encyclopaedic): 50% test, 20% development, 30% training pool. The pool lets
  us measure what a few hundred in-domain pairs add.
- Dictionary glosses go to training only. They are a lexicon, not sentence-level test material.
- Leakage control: a development or test pair moves to training when its Sidaama or English side
  is identical (after lower-casing and removing punctuation) to a training pair, or when either
  side has a character 5-gram Jaccard similarity of at least 0.7 with a training pair. Test is
  checked against training and development.

Output: data/splits/v1/{train,dev,test_bible,test_modern}.tsv and splits_stats.json
Usage (from the repository root): python -I -X utf8 scripts/make_splits.py
"""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MASTER = HERE / "data" / "master" / "master.tsv"
OUT = HERE / "data" / "splits" / "v1"
SEED = 20261125

TEST_BOOKS = {"Ruth", "Ecclesiastes", "John", "Hebrews", "James"}
DEV_BOOKS = {"Ezra", "Song of Solomon", "Galatians", "1 Peter", "1 John"}
MODERN_SHARE = {"test": 0.5, "dev": 0.2, "train": 0.3}
JACCARD = 0.7

HEALTH = re.compile(r"\b(ANC|health|healthcare|pregnan\w*|neonat\w*|mother|blood|disease|medical|"
                    r"hospital|clinic|anemia|delivery|obstetric\w*|virus|vaccin\w*|patient\w*|"
                    r"provider\w*|ingestion|dose|serum|baby|infant|birth)\b", re.I)
DIALOGUE = re.compile(r"\b(I|I'm|you|your|we|my|me|let's)\b", re.I)


def modern_type(en: str) -> str:
    if HEALTH.search(en):
        return "health"
    if en.rstrip().endswith(("?", "!")) or (DIALOGUE.search(en) and len(en.split()) <= 14):
        return "dialogue"
    return "news_encyclopaedic"


def key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w']+", " ", text.lower())).strip()


def grams(text: str, n: int = 5) -> set:
    t = f" {key(text)} "
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


class NearIndex:
    """Exact keys plus a word index to find near-duplicate candidates quickly."""

    def __init__(self):
        self.exact = set()
        self.word = defaultdict(list)
        self.items = []

    def add(self, text: str):
        k = key(text)
        self.exact.add(k)
        i = len(self.items)
        self.items.append(grams(text))
        for w in set(k.split()):
            self.word[w].append(i)

    def hit(self, text: str) -> bool:
        k = key(text)
        if k in self.exact:
            return True
        words = sorted(set(k.split()), key=lambda w: len(self.word.get(w, ())))
        rare = [w for w in words if self.word.get(w)][:3]
        cand = Counter(i for w in rare for i in self.word[w])
        g = grams(text)
        return any(jaccard(g, self.items[i]) >= JACCARD for i, _ in cand.most_common(200))


def main():
    csv.field_size_limit(10 ** 7)
    rows = list(csv.DictReader(MASTER.open(encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    rng = random.Random(SEED)

    split = {}
    for r in rows:
        if r["domain"] == "bible":
            books = {x.rsplit(" ", 1)[0] for x in r["refs"].split(";") if x}
            if books <= TEST_BOOKS:
                split[r["id"]] = "test_bible"
            elif books <= DEV_BOOKS:
                split[r["id"]] = "dev"
            else:
                split[r["id"]] = "train"
        elif r["domain"] == "dictionary":
            split[r["id"]] = "train"

    modern = [r for r in rows if r["domain"] == "modern"]
    by_type = defaultdict(list)
    for r in modern:
        r["mtype"] = modern_type(r["english"])
        by_type[r["mtype"]].append(r)
    for t, items in sorted(by_type.items()):
        rng.shuffle(items)
        n = len(items)
        n_test, n_dev = round(n * MODERN_SHARE["test"]), round(n * MODERN_SHARE["dev"])
        for j, r in enumerate(items):
            split[r["id"]] = "test_modern" if j < n_test else ("dev" if j < n_test + n_dev else "train")

    # Leakage control.
    train_sd, train_en = NearIndex(), NearIndex()
    for r in rows:
        if split[r["id"]] == "train":
            train_sd.add(r["sidaama"])
            train_en.add(r["english"])
    moved = Counter()
    dev_sd, dev_en = NearIndex(), NearIndex()
    for part in ("dev", "test_bible", "test_modern"):
        for r in rows:
            if split[r["id"]] != part:
                continue
            leak = train_sd.hit(r["sidaama"]) or train_en.hit(r["english"])
            if not leak and part != "dev":
                leak = dev_sd.hit(r["sidaama"]) or dev_en.hit(r["english"])
            if leak:
                split[r["id"]] = "train"
                moved[part] += 1
                train_sd.add(r["sidaama"])
                train_en.add(r["english"])
            elif part == "dev":
                dev_sd.add(r["sidaama"])
                dev_en.add(r["english"])

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "domain", "mtype", "book", "refs", "sidaama", "english"]
    counts = defaultdict(Counter)
    for part in ("train", "dev", "test_bible", "test_modern"):
        with (OUT / f"{part}.tsv").open("w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                if split[r["id"]] == part:
                    r.setdefault("mtype", "")
                    f.write("\t".join(r[c] for c in cols) + "\n")
                    counts[part][r["domain"] + (":" + r["mtype"] if r["mtype"] else "")] += 1
    stats = {
        "seed": SEED, "test_books": sorted(TEST_BOOKS), "dev_books": sorted(DEV_BOOKS),
        "modern_share": MODERN_SHARE, "near_duplicate_jaccard": JACCARD,
        "moved_to_train_for_leakage": dict(moved),
        "counts": {p: dict(sorted(c.items())) for p, c in counts.items()},
        "totals": {p: sum(c.values()) for p, c in counts.items()},
    }
    (OUT / "splits_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
