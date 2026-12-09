"""Prompted open LLM baseline (no fine-tuning), for comparison with the trained systems.

The model is asked to translate each test sentence, either with no examples (zero-shot) or with
the k most similar training pairs as examples (few-shot; similarity is BM25 over the source side
of the training split, so test data never enters a prompt). Decoding is greedy. Outputs and
scores are written in the same layout as train_mt.py, so collect_results.py reads them as well.

Usage: python llm_translate.py --model Qwen/Qwen3-32B --shots 5 --data data/splits/v1 --out runs/E7_qwen3-32b_fs5_s1
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from prepare_corpus import normalise
from train_mt import read_tsv, score

NAMES = {"sid": "Sidaama (Sidaamu Afoo, a Cushitic language of Ethiopia)", "eng": "English"}
SHORT = {"sid": "Sidaama", "eng": "English"}


def tokens(text):
    return re.findall(r"[\w']+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tokens(d) for d in docs]
        self.avg = sum(map(len, self.docs)) / max(1, len(self.docs))
        self.k1, self.b = k1, b
        self.inv = defaultdict(list)
        for i, d in enumerate(self.docs):
            for w, c in Counter(d).items():
                self.inv[w].append((i, c))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.inv.items()}

    def top(self, query, k):
        sc = defaultdict(float)
        for w in set(tokens(query)):
            for i, c in self.inv.get(w, ()):
                dl = len(self.docs[i])
                sc[i] += self.idf[w] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]


def build_messages(src_text, src, tgt, examples):
    instr = (f"Translate the {NAMES[src]} text into {NAMES[tgt]}. "
             f"Reply with the {SHORT[tgt]} translation only, on one line, without notes.")
    parts = [instr, ""]
    for ex_src, ex_tgt in examples:
        parts += [f"{SHORT[src]}: {ex_src}", f"{SHORT[tgt]}: {ex_tgt}", ""]
    parts += [f"{SHORT[src]}: {src_text}", f"{SHORT[tgt]}:"]
    return [{"role": "user", "content": "\n".join(parts)}]


def clean(text, tgt):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = text.split("\n")[0].strip()
    text = re.sub(rf"^{SHORT[tgt]}\s*:\s*", "", text).strip().strip('"').strip()
    return normalise(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--data", default="data/splits/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    train = read_tsv(Path(a.data) / "train.tsv")
    index = {"sid": BM25([r["sidaama"] for r in train]), "eng": BM25([r["english"] for r in train])}
    tests = {p.stem: read_tsv(p) for p in sorted(Path(a.data).glob("test_*.tsv"))}
    info = {"model": a.model, "shots": a.shots, "gpu": torch.cuda.get_device_name(0), "decoding": "greedy"}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    final = {"test": {}}
    cache = {}
    for tname, rows in tests.items():
        for d, (src, tgt, sk, tk) in {"sid2eng": ("sid", "eng", "sidaama", "english"),
                                      "eng2sid": ("eng", "sid", "english", "sidaama")}.items():
            prompts = []
            for r in rows:
                ex = [(train[i][sk], train[i][tk]) for i in index[src].top(r[sk], a.shots)] if a.shots else []
                msgs = build_messages(r[sk], src, tgt, ex[::-1])  # most similar example closest to the query
                try:
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p)
            # Identical prompts are translated once (greedy decoding gives the same output); the
            # Sidaama sources of the two Bible test sets are the same sentences.
            todo = sorted({p for p in prompts if p not in cache}, key=len)
            for b in range(0, len(todo), a.batch_size):
                batch = todo[b:b + a.batch_size]
                enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for p, t in zip(batch, texts):
                    cache[p] = clean(t, tgt)
            hyps = [cache[p] for p in prompts]
            (out / f"{tname}.{d}.hyp").write_text("\n".join(hyps) + "\n", encoding="utf-8")
            final["test"][f"{tname}.{d}"] = score(hyps, [r[tk] for r in rows])
            print(tname, d, final["test"][f"{tname}.{d}"]["chrf++"], flush=True)
    (out / "scores.json").write_text(json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
