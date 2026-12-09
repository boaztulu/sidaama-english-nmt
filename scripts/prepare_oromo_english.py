"""English-Oromo pairs (E10) and modern English sentences (E9) from OPUS.

Sources (downloaded by this script into data/external/opus/, CPU job):
- OPUS NLLB v1 en-om (3,232,513 mined web pairs; ODC-BY metadata, bound by the source sites'
  terms), https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/en-om.txt.zip
- OPUS tico-19 v2020-10-28 en-om (3,071 COVID-19 health pairs, CC0),
  https://object.pouta.csc.fi/OPUS-tico-19/v2020-10-28/moses/en-om.txt.zip

Filters, applied to every pair: both sides 4 to 50 words; word-length ratio at most 2; no URL,
e-mail or long digit run; at least 80% letters among non-space characters; the English side is
ASCII-dominant and contains a common English function word; the Oromo side does not equal the
English side. English sentences identical to any English sentence in our dev or test sets are
removed. Duplicates (by English side) are removed.

Output, with a fixed seed:
- data/extra/oromo_en.tsv      50,000 pairs (domain "oromo"; all filtered tico-19 pairs first)
- data/mono/english_modern.txt 44,000 English sentences from pairs not used above
- data/extra/oromo_en_stats.json
Usage (from the project root): python scripts/prepare_oromo_english.py --data data/splits/v1
"""
import argparse
import io
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "tico19": "https://object.pouta.csc.fi/OPUS-tico-19/v2020-10-28/moses/en-om.txt.zip",
    "nllb": "https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/en-om.txt.zip",
}
FUNC = re.compile(r"\b(the|and|of|to|is|are|was|in|for|with|that|this|you|we|it)\b", re.I)
BAD = re.compile(r"https?://|www\.|@|\d{5,}")


def fetch(name, url, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.en-om.zip"
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "literature-check/1.0"})
        with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    z = zipfile.ZipFile(path)
    en = [n for n in z.namelist() if n.endswith(".en")][0]
    om = [n for n in z.namelist() if n.endswith(".om")][0]
    with z.open(en) as fe, z.open(om) as fo:
        for e, o in zip(io.TextIOWrapper(fe, encoding="utf-8"), io.TextIOWrapper(fo, encoding="utf-8")):
            yield e.strip(), o.strip()


def ok(e, o):
    we, wo = len(e.split()), len(o.split())
    if not (4 <= we <= 50 and 4 <= wo <= 50) or max(we, wo) > 2 * min(we, wo):
        return False
    if BAD.search(e) or BAD.search(o) or e.lower() == o.lower():
        return False
    for t in (e, o):
        chars = [c for c in t if not c.isspace()]
        if not chars or sum(c.isalpha() for c in chars) / len(chars) < 0.8:
            return False
    if sum(ord(c) < 128 for c in e) / len(e) < 0.97 or not FUNC.search(e):
        return False
    return True


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, l.rstrip("\n").split("\t"))) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/splits/v1")
    ap.add_argument("--n-oromo", type=int, default=50000)
    ap.add_argument("--n-english", type=int, default=44000)
    a = ap.parse_args()
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    eval_en = {norm(r["english"]) for n in ("dev.tsv", "test_bible.tsv", "test_bible_web.tsv", "test_modern.tsv")
               for r in read_tsv(Path(a.data) / n)}
    rng = random.Random(20261125)
    stats, kept = {}, {}
    seen = set()
    for name, url in SOURCES.items():
        total = good = 0
        pairs = []
        for e, o in fetch(name, url, Path("data/external/opus")):
            total += 1
            k = norm(e)
            if k in seen or k in eval_en or not ok(e, o):
                continue
            seen.add(k)
            pairs.append((e, o))
            good += 1
        kept[name] = pairs
        stats[name] = {"pairs": total, "kept_after_filters": good}
    tico = kept["tico19"]
    nllb = kept["nllb"]
    rng.shuffle(nllb)
    oromo = tico + nllb[: max(0, a.n_oromo - len(tico))]
    english = [e for e, _ in nllb[a.n_oromo - len(tico): a.n_oromo - len(tico) + a.n_english]]
    Path("data/extra").mkdir(parents=True, exist_ok=True)
    Path("data/mono").mkdir(parents=True, exist_ok=True)
    with open("data/extra/oromo_en.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tdomain\tmtype\tbook\trefs\tsidaama\tenglish\n")
        for i, (e, o) in enumerate(oromo):
            f.write(f"om{i:06d}\toromo\t\t\t\t{o}\t{e}\n")
    Path("data/mono/english_modern.txt").write_text("\n".join(english) + "\n", encoding="utf-8")
    stats.update({"oromo_pairs_written": len(oromo), "tico19_in_oromo": len(tico),
                  "english_sentences_written": len(english)})
    Path("data/extra/oromo_en_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
