"""How the NLLB-200 tokenizer segments Sidaama, compared with Oromo and English.

Fertility is the number of subword tokens per whitespace word. Also reports the share of unknown
tokens and, for Sidaama, the fertility of words that contain the apostrophe letter. Inputs: the
training split (Sidaama and English sides), the Oromo side of the OPUS sample (E10) and the WAXAL
Sidaama transcripts. Output: results/tokenizer_fertility.json
Usage (from the project root): python scripts/tokenizer_fertility.py
"""
import json
from pathlib import Path

from transformers import AutoTokenizer


def read_tsv(path, col):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        i = header.index(col)
        return [l.rstrip("\n").split("\t")[i] for l in f]


def stats(tok, texts, apostrophe=False):
    words = tokens = unk = 0
    apo_words = apo_tokens = 0
    unk_id = tok.unk_token_id
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        words += len(t.split())
        tokens += len(ids)
        unk += sum(i == unk_id for i in ids)
        if apostrophe:
            for w in t.split():
                if "'" in w:
                    apo_words += 1
                    apo_tokens += len(tok(w, add_special_tokens=False)["input_ids"])
    out = {"sentences": len(texts), "words": words, "tokens_per_word": round(tokens / max(1, words), 3),
           "unknown_token_share": round(unk / max(1, tokens), 5)}
    if apostrophe:
        out["words_with_apostrophe"] = apo_words
        out["tokens_per_apostrophe_word"] = round(apo_tokens / max(1, apo_words), 3)
    return out


def main():
    tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    res = {
        "sidaama_train": stats(tok, read_tsv("data/splits/v1/train.tsv", "sidaama"), apostrophe=True),
        "english_train": stats(tok, read_tsv("data/splits/v1/train.tsv", "english")),
        "oromo_opus": stats(tok, read_tsv("data/extra/oromo_en.tsv", "sidaama")),
        "english_opus": stats(tok, read_tsv("data/extra/oromo_en.tsv", "english")),
        "sidaama_waxal": stats(tok, [l for l in Path("data/mono/waxal_sid.txt").read_text(encoding="utf-8").split("\n") if l],
                               apostrophe=True),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/tokenizer_fertility.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
