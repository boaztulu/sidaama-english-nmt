"""English-register variants of split v1, using the public-domain World English Bible (WEB).

The English side of the Bible pairs is King James English (1769 Cambridge text). The Sidaama
Bible is a modern translation, and the modern test set is modern English. This script re-pairs
every matched Sidaama verse with the same verse in the WEB, which is written in modern English:

- data/splits/v1/test_bible_web.tsv  the Bible test set with WEB English. Used by every run:
                                     Sidaama to English is scored against modern references, and
                                     English to Sidaama starts from modern English input.
- data/splits/v1_web/                training and dev Bible pairs use WEB English.
- data/splits/v1_both/               training holds both the KJV and the WEB pair for each verse.

Pairs matched to part of a verse (mostly Psalm headings), or to more than one verse, keep their
KJV English, because the WEB verse would not match the Sidaama text. The WEB text has typographic
quotes and apostrophes; they are normalised the same way as the corpus.

Usage (from the repository root): python -I -X utf8 scripts/make_web_variant.py
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "scripts"))
from prepare_corpus import normalise  # noqa: E402

V1 = HERE / "data" / "splits" / "v1"
WEB = HERE / "external" / "web_openbible" / "web.txt"


def load_web():
    verses = {}
    for line in WEB.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"^(.+? \d+:\d+)\t(.*)$", line.strip("\r"))
        if m:
            verses[m.group(1)] = normalise(m.group(2))
    return verses


def read(path):
    with path.open(encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return header, [dict(zip(header, l.rstrip("\n").split("\t"))) for l in f]


def write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(r[c] for c in header) + "\n")


def to_web(row, web, master_match):
    """Return the WEB English for a Bible row, or None when it should keep its KJV English."""
    refs = [x for x in row["refs"].split(";") if x]
    if row["domain"] != "bible" or len(refs) != 1:
        return None
    if master_match.get(row["id"]) not in ("exact", "near_exact"):
        return None
    return web.get(refs[0])


def main():
    web = load_web()
    _, master = read(HERE / "data" / "master" / "master.tsv")
    match = {r["id"]: r["match"] for r in master}
    stats = {}

    header, test = read(V1 / "test_bible.tsv")
    rows = []
    for r in test:
        w = to_web(r, web, match)
        if w:
            rows.append({**r, "english": w})
    write(V1 / "test_bible_web.tsv", header, rows)
    stats["test_bible_web"] = f"{len(rows)} of {len(test)} test verses"

    for variant in ("v1_web", "v1_both"):
        out = HERE / "data" / "splits" / variant
        out.mkdir(parents=True, exist_ok=True)
        for name in ("test_bible.tsv", "test_bible_web.tsv", "test_modern.tsv"):
            shutil.copyfile(V1 / name, out / name)
        for part in ("train", "dev"):
            header, rows = read(V1 / f"{part}.tsv")
            new, replaced = [], 0
            for r in rows:
                w = to_web(r, web, match)
                if w is None:
                    new.append(r)
                elif variant == "v1_web":
                    new.append({**r, "english": w})
                    replaced += 1
                else:
                    new.append(r)
                    new.append({**r, "id": r["id"] + "w", "english": w})
                    replaced += 1
            write(out / f"{part}.tsv", header, new)
            stats[f"{variant}/{part}"] = f"{len(new)} rows, {replaced} Bible verses with WEB English"
    for k, v in stats.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
