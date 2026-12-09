"""Phase 1, step 1: build the master corpus with normalised text and domain labels.

Input:  original_2026-11-08/10-90/{train.txt,test10-full.txt}  (Sidaama TAB English, UTF-8)
        external/kjv_openbible/kjv.txt                         (KJV, Pure Cambridge Edition)
Output: data/master/master.tsv   one row per unique normalised pair, with labels
        data/master/master_stats.json

Normalisation (stored text):
- Unicode NFC; non-breaking and zero-width spaces removed or turned into spaces;
- every apostrophe variant (U+2019, U+2018, U+00B4, U+0060, U+02BC, U+2032) becomes the ASCII
  apostrophe, which is kept, because in Sidaama it is a letter (the glottal stop);
- guillemets and curly double quotes become the ASCII double quote; the ellipsis becomes "...";
  en and em dashes become a hyphen; repeated spaces are collapsed.
Nothing is lower-cased or stripped of letters.

Domain labels:
- bible: the English side matches a KJV verse (exact after light normalisation, a near-exact match,
  a part of one verse, or two or more consecutive verses). The verse references are stored.
- dictionary: short gloss-like entries (see is_dictionary).
- modern: everything else that shows no archaic King James wording.
- bible_unmatched: archaic wording but no verse match (kept apart for checking).

Usage (from the repository root): python -I -X utf8 scripts/prepare_corpus.py
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "original_2026-11-08" / "10-90"
KJV = HERE / "external" / "kjv_openbible" / "kjv.txt"
OUT = HERE / "data" / "master"

APOS = dict.fromkeys(map(ord, "’‘´`ʼ′"), "'")
QUOTES = dict.fromkeys(map(ord, "«»‹›“”„"), '"')
DASHES = dict.fromkeys(map(ord, "–—−"), "-")
SPACES = dict.fromkeys(map(ord, "    "), " ")
ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"), None)


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = t.translate(ZERO_WIDTH).translate(SPACES).translate(APOS).translate(QUOTES).translate(DASHES)
    t = t.replace("…", "...")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def match_key(text: str) -> str:
    """Key for verse matching: brackets dropped, lower case, letters and digits only."""
    t = text.replace("[", "").replace("]", "")
    t = re.sub(r"[^0-9a-z]+", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def is_dictionary(sd: str, en: str) -> bool:
    """Gloss-like entries from a Sidaama-English dictionary (rules checked by hand on samples)."""
    e = en.rstrip()
    en_words = re.findall(r"[A-Za-z']+", e)
    no_final = not re.search(r"[.?!\"]$", e)
    if re.search(r"\((tr|intr|q\.v\.)\)|\bname of (a )?(man|woman|place|clan)|\bsame as\b", e):
        return True
    if (";" in e or " / " in e) and no_final and len(en_words) <= 15:
        return True
    if len(en_words) <= 3 and len(sd.split()) <= 3 and not e.endswith(("?", "!")):
        return True
    if no_final and e[:1].islower() and len(en_words) <= 8 and not re.search(r"\d", e):
        return True
    return False


# Strong King James markers only (no "-est" rule: it catches "largest", "interest").
ARCHAIC = re.compile(
    r"\b(LORD|thee|thou|thy|thine|hath|hast|doth|dost|unto|shalt|saith|ye|begat|thereof|"
    r"wherefore|whereof|verily|spake|brethren|thence|hither|thither|wherewith|whither|smote|slew)\b")


def load_kjv():
    verses = []  # (book, chapter, verse, text)
    for line in KJV.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"^(.+?) (\d+):(\d+)\t(.*)$", line.strip("\r"))
        if m:
            verses.append((m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)))
    return verses


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = []
    for name in ("train.txt", "test10-full.txt"):
        for ln, line in enumerate((SRC / name).read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            sd, en = normalise(parts[0]), normalise(parts[1])
            if sd and en:
                raw.append((sd, en, f"10-90/{name}:{ln}"))

    pairs, first_src, n_dup = [], {}, 0
    for sd, en, src in raw:
        key = (sd, en)
        if key in first_src:
            n_dup += 1
            continue
        first_src[key] = src
        pairs.append((sd, en, src))

    verses = load_kjv()
    vkeys = [match_key(v[3]) for v in verses]
    exact = defaultdict(list)
    for i, k in enumerate(vkeys):
        exact[k].append(i)
    df = Counter()
    inv = defaultdict(set)
    for i, k in enumerate(vkeys):
        for w in set(k.split()):
            df[w] += 1
            inv[w].add(i)

    def ref(i):
        b, c, v, _ = verses[i]
        return f"{b} {c}:{v}"

    def candidates(key):
        words = sorted(set(key.split()), key=lambda w: df.get(w, 0))
        rare = [w for w in words if df.get(w, 0) > 0][:4]
        cand = Counter()
        for w in rare:
            for i in inv[w]:
                cand[i] += 1
        need = 2 if len(rare) >= 2 else 1
        return [i for i, k in cand.most_common(60) if k >= need]

    rows, how = [], Counter()
    for idx, (sd, en, src) in enumerate(pairs):
        key = match_key(en)
        refs, method = [], ""
        if key in exact:
            refs, method = [ref(i) for i in exact[key]], "exact"
        elif len(key) >= 20:
            best, best_r = None, 0.0
            for i in candidates(key):
                vk = vkeys[i]
                if len(key) >= 30 and key in vk:
                    best, best_r, method = i, 1.0, "part_of_verse"
                    break
                r = SequenceMatcher(None, key, vk, autojunk=False).ratio()
                if r > best_r:
                    best, best_r = i, r
            if method == "part_of_verse":
                refs = [ref(best)]
            elif best is not None and best_r >= 0.90:
                refs, method = [ref(best)], "near_exact"
            elif best is not None:
                # Two or more consecutive verses joined into one corpus line.
                for i in candidates(key):
                    if key.startswith(vkeys[i]) and i + 1 < len(verses):
                        joined, j = vkeys[i], i
                        while j + 1 < len(verses) and len(joined) < len(key) + 5:
                            j += 1
                            joined = joined + " " + vkeys[j]
                            if SequenceMatcher(None, key, joined, autojunk=False).ratio() >= 0.95:
                                refs, method = [ref(k) for k in range(i, j + 1)], "joined_verses"
                                break
                    if refs:
                        break
        if refs:
            domain = "bible"
        elif is_dictionary(sd, en):
            domain, method = "dictionary", "rule"
        elif ARCHAIC.search(en):
            domain, method = "bible_unmatched", "archaic_rule"
        else:
            domain, method = "modern", "rule"
        how[method] += 1
        book = refs[0].rsplit(" ", 1)[0] if refs else ""
        rows.append({"id": f"p{idx:05d}", "sidaama": sd, "english": en, "domain": domain,
                     "match": method, "book": book, "refs": ";".join(refs), "source": src})

    with (OUT / "master.tsv").open("w", encoding="utf-8", newline="\n") as f:
        cols = ["id", "domain", "match", "book", "refs", "source", "sidaama", "english"]
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(r[c].replace("\t", " ") for c in cols) + "\n")

    dom = Counter(r["domain"] for r in rows)
    books = Counter(r["book"] for r in rows if r["domain"] == "bible")
    kjv_books = Counter(v[0] for v in verses)
    stats = {
        "raw_rows_kept": len(raw), "exact_duplicates_removed": n_dup, "unique_pairs": len(rows),
        "domains": dict(dom), "match_methods": dict(how),
        "bible_books": {b: {"pairs": books[b], "kjv_verses": kjv_books[b]} for b in kjv_books},
        "distinct_bible_refs": len({x for r in rows for x in r["refs"].split(";") if x}),
    }
    (OUT / "master_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "bible_books"}, indent=1))
    print("books (pairs / KJV verses):")
    for b in kjv_books:
        print(f"  {b:18s} {books[b]:5d} / {kjv_books[b]:5d}")


if __name__ == "__main__":
    main()
