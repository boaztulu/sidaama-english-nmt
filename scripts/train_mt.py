"""Train and evaluate one Sidaama-English translation system (both directions in one model).

Two architectures share this script, so that data handling, decoding and scoring are identical:
- nllb:    fine-tune a pretrained NLLB-200 checkpoint. Sidaama is not one of its languages, so the
           Sidaama tag is either a new token whose embedding is copied from another language
           (--sid-tag new --init-from gaz_Latn) or an existing tag reused as is (--sid-tag reuse).
- scratch: a Transformer encoder-decoder of the same family (M2M100 code), randomly initialised,
           with a joint SentencePiece vocabulary trained on our training split.

Sequences follow the NLLB convention: source = [src_tag] text </s>, target = [tgt_tag] text </s>,
the decoder starts with </s> and the target tag is forced as the first generated token.

The best checkpoint is chosen on the development set by the mean chrF++ over the two directions
and the two dev domains (Bible and modern), with greedy decoding. Test sets are decoded once at the
end with beam search. Scores are computed with sacreBLEU (BLEU and chrF++) and written with their
signatures. Model weights are only written when --save-model is given.

Example:
  python train_mt.py --arch nllb --model facebook/nllb-200-distilled-600M --sid-tag new \
      --init-from gaz_Latn --data data/splits/v1 --out runs/nllb600m_new-gaz_s1 --seed 1
"""
import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import sacrebleu
import torch

from prepare_corpus import normalise  # same normalisation as the corpus (apostrophes, quotes, spaces)

ENG = "eng_Latn"


# --------------------------------------------------------------------------- data
def read_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == len(header):
                rows.append(dict(zip(header, parts)))
    return rows


def select_train(rows, domains, size, subset_seed):
    rows = [r for r in rows if r["domain"] in domains]
    if size and size < len(rows):
        rng = random.Random(subset_seed)
        by_dom = defaultdict(list)
        for r in rows:
            by_dom[r["domain"]].append(r)
        out = []
        for d, items in sorted(by_dom.items()):  # keep the domain proportions
            k = round(size * len(items) / len(rows))
            out.extend(rng.sample(items, min(k, len(items))))
        rows = out
    return rows


# --------------------------------------------------------------------------- tokenisation
DOMAIN_TAGS = {"bible": "__bible__", "dictionary": "__dict__", "modern": "__modern__", "bt": "__bt__"}


def set_domain(name):
    """Domain of an evaluation set, from its name (dev_bible, test_bible_web, test_modern, ...)."""
    return "modern" if "modern" in name else "bible"


class NllbCodec:
    def __init__(self, tokenizer, sid_tag_id, eng_tag_id):
        self.tok, self.sid, self.eng = tokenizer, sid_tag_id, eng_tag_id
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id
        self.oro = tokenizer.convert_tokens_to_ids("gaz_Latn")
        self.domain = {d: tokenizer.convert_tokens_to_ids(t) for d, t in DOMAIN_TAGS.items()}

    def encode(self, texts):
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def decode(self, ids):
        return [t.strip() for t in self.tok.batch_decode(ids, skip_special_tokens=True)]


class SpmCodec:
    def __init__(self, spm_path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        self.pad, self.eos = self.sp.pad_id(), self.sp.eos_id()
        self.sid, self.eng = self.sp.piece_to_id("__sid__"), self.sp.piece_to_id("__eng__")
        self.domain = {d: self.sp.piece_to_id(t) for d, t in DOMAIN_TAGS.items()}
        self.special = {self.pad, self.eos, self.sp.bos_id(), self.sid, self.eng, *self.domain.values()}

    def encode(self, texts):
        return self.sp.encode(texts)

    def decode(self, ids):
        out = []
        for seq in ids:
            seq = [i for i in seq if i not in self.special and i >= 0]
            out.append(self.sp.decode(seq).strip())
        return out


def train_spm(rows, prefix, vocab_size, seed):
    import sentencepiece as spm
    text_path = Path(str(prefix) + ".train.txt")
    with text_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(r["sidaama"] + "\n" + r["english"] + "\n")
    spm.SentencePieceTrainer.train(
        input=str(text_path), model_prefix=str(prefix), vocab_size=vocab_size, model_type="unigram",
        character_coverage=1.0, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols=["__sid__", "__eng__", *DOMAIN_TAGS.values()], input_sentence_size=0,
        hard_vocab_limit=False,  # very small subsets (1,000 pairs) cannot form 8,000 units
        num_threads=4, minloglevel=2)  # all sentences are used, so training is deterministic
    text_path.unlink()
    return Path(str(prefix) + ".model")


# --------------------------------------------------------------------------- model
def load_model(args, out_dir, train_rows):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, M2M100Config, M2M100ForConditionalGeneration
    info = {}
    if args.arch == "nllb":
        source = args.init_model or args.model
        tok = AutoTokenizer.from_pretrained(source)
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(source, dtype=torch.float32)
        except TypeError:
            model = AutoModelForSeq2SeqLM.from_pretrained(source, torch_dtype=torch.float32)
        eng_id = tok.convert_tokens_to_ids(ENG)
        if args.init_model:
            # Second stage: keep the tag set-up of the first stage exactly as trained.
            sid_id = tok.convert_tokens_to_ids("sid_Latn")
            if sid_id == tok.unk_token_id:
                sid_id = tok.convert_tokens_to_ids(args.init_from)
            info["sid_tag"] = f"kept from {args.init_model} (id {sid_id})"
        elif args.sid_tag == "reuse":
            sid_id = tok.convert_tokens_to_ids(args.init_from)
            assert sid_id != tok.unk_token_id, f"unknown language tag {args.init_from}"
            info["sid_tag"] = f"reused {args.init_from} (id {sid_id})"
        else:
            tok.add_tokens(["sid_Latn"], special_tokens=True)
            sid_id = tok.convert_tokens_to_ids("sid_Latn")
            emb = model.get_input_embeddings()
            if sid_id >= emb.num_embeddings:
                model.resize_token_embeddings(sid_id + 1, pad_to_multiple_of=8)
                emb = model.get_input_embeddings()
            with torch.no_grad():
                if args.init_from == "random":
                    emb.weight[sid_id].normal_(0.0, float(emb.weight.std()))
                elif args.init_from == "mean":
                    ids = [tok.convert_tokens_to_ids(t) for t in tok.additional_special_tokens
                           if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", t) and t != "sid_Latn"]
                    emb.weight[sid_id] = emb.weight[ids].mean(0)
                else:
                    # One language tag, or several joined by "+" (their embeddings are averaged).
                    srcs = [tok.convert_tokens_to_ids(t) for t in args.init_from.split("+")]
                    assert tok.unk_token_id not in srcs, f"unknown language tag in {args.init_from}"
                    emb.weight[sid_id] = emb.weight[srcs].mean(0)
                out_emb = model.get_output_embeddings()
                if out_emb is not None and out_emb.weight.data_ptr() != emb.weight.data_ptr():
                    out_emb.weight[sid_id] = emb.weight[sid_id]
            info["sid_tag"] = f"new token sid_Latn (id {sid_id}) initialised from {args.init_from}"
        if (args.domain_tags or args.extra_train) and not args.init_model:
            tok.add_tokens(list(DOMAIN_TAGS.values()), special_tokens=True)
            new_ids = [tok.convert_tokens_to_ids(t) for t in DOMAIN_TAGS.values()]
            emb = model.get_input_embeddings()
            if max(new_ids) >= emb.num_embeddings:
                model.resize_token_embeddings(max(new_ids) + 1, pad_to_multiple_of=8)
                emb = model.get_input_embeddings()
            with torch.no_grad():
                for i in new_ids:
                    emb.weight[i].normal_(0.0, float(emb.weight.std()))
            info["domain_tags"] = dict(zip(DOMAIN_TAGS.values(), new_ids))
        codec = NllbCodec(tok, sid_id, eng_id)
        model.config.dropout = args.dropout if args.dropout is not None else model.config.dropout
    else:
        spm_path = Path(args.spm) if args.spm else train_spm(train_rows, out_dir / "spm", args.vocab, args.seed)
        codec = SpmCodec(spm_path)
        cfg = M2M100Config(
            vocab_size=codec.sp.get_piece_size(), d_model=args.d_model, encoder_layers=args.layers,
            decoder_layers=args.layers, encoder_attention_heads=args.heads, decoder_attention_heads=args.heads,
            encoder_ffn_dim=args.ffn, decoder_ffn_dim=args.ffn,
            dropout=args.dropout if args.dropout is not None else 0.3,
            attention_dropout=0.1, activation_dropout=0.1, activation_function="relu",
            max_position_embeddings=512, scale_embedding=True, pad_token_id=codec.pad, bos_token_id=2,
            eos_token_id=codec.eos, decoder_start_token_id=codec.eos, forced_bos_token_id=None,
            encoder_layerdrop=0.0, decoder_layerdrop=0.0, tie_word_embeddings=True)
        model = M2M100ForConditionalGeneration(cfg)
        info["spm"] = str(spm_path)
    info["parameters"] = sum(p.numel() for p in model.parameters())
    return model, codec, info


# --------------------------------------------------------------------------- batching
def make_examples(rows, codec, directions, max_len, domain_tags=False):
    sd = codec.encode([r["sidaama"] for r in rows])
    en = codec.encode([r["english"] for r in rows])
    ex = []
    for i in range(len(rows)):
        s = sd[i][: max_len - 3]
        e = en[i][: max_len - 3]
        dom = rows[i]["domain"]
        tag = [codec.domain[dom]] if domain_tags and dom in codec.domain else []
        if dom == "oromo":
            # Related-language pair (E10): the "sidaama" column holds Oromo, tagged gaz_Latn.
            if "sid2eng" in directions:
                ex.append(([codec.oro] + s + [codec.eos], [codec.eng] + e + [codec.eos]))
            if "eng2sid" in directions:
                ex.append(([codec.eng] + e + [codec.eos], [codec.oro] + s + [codec.eos]))
            continue
        if dom == "bten":
            # English back-translation (E9): real modern English target, synthetic Sidaama source,
            # used only for Sidaama to English, with a tag that marks the synthetic source.
            if "sid2eng" in directions:
                ex.append(([codec.sid, codec.domain["bt"]] + s + [codec.eos], [codec.eng] + e + [codec.eos]))
            continue
        if dom == "bt":
            # Back-translated pair: the English side is synthetic. English to Sidaama sees a tagged
            # synthetic source (tagged back-translation); Sidaama to English learns from a real
            # source and a synthetic target (self-training), without a tag.
            if "eng2sid" in directions:
                ex.append(([codec.eng, codec.domain["bt"]] + e + [codec.eos], [codec.sid] + s + [codec.eos]))
            if "sid2eng" in directions:
                ex.append(([codec.sid] + s + [codec.eos], [codec.eng] + e + [codec.eos]))
            continue
        if "sid2eng" in directions:
            ex.append(([codec.sid] + tag + s + [codec.eos], [codec.eng] + e + [codec.eos]))
        if "eng2sid" in directions:
            ex.append(([codec.eng] + tag + e + [codec.eos], [codec.sid] + s + [codec.eos]))
    return ex


def batches(examples, batch_size, rng):
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    chunk = batch_size * 50
    out = []
    for c in range(0, len(idx), chunk):
        part = sorted(idx[c:c + chunk], key=lambda i: len(examples[i][0]))
        out.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
    rng.shuffle(out)
    return out


def collate(examples, ids, pad, device):
    src = [examples[i][0] for i in ids]
    tgt = [examples[i][1] for i in ids]
    ls, lt = max(map(len, src)), max(map(len, tgt))
    x = torch.full((len(ids), ls), pad, dtype=torch.long)
    y = torch.full((len(ids), lt), -100, dtype=torch.long)
    for k, (s, t) in enumerate(zip(src, tgt)):
        x[k, :len(s)] = torch.tensor(s)
        y[k, :len(t)] = torch.tensor(t)
    return x.to(device), (x != pad).long().to(device), y.to(device)


# --------------------------------------------------------------------------- decoding and scoring
@torch.no_grad()
def translate(model, codec, texts, src_tag, tgt_tag, device, beams, batch_size=64, max_len=256, prefix=()):
    model.eval()
    enc = codec.encode(texts)
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    hyps = [None] * len(texts)
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        seqs = [[src_tag, *prefix] + enc[i][: max_len - 3] + [codec.eos] for i in ids]
        L = max(map(len, seqs))
        x = torch.full((len(ids), L), codec.pad, dtype=torch.long)
        for k, s in enumerate(seqs):
            x[k, :len(s)] = torch.tensor(s)
        x = x.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model.generate(input_ids=x, attention_mask=(x != codec.pad).long(), forced_bos_token_id=tgt_tag,
                                 num_beams=beams, max_new_tokens=min(max_len, int(L * 1.8) + 10),
                                 early_stopping=True if beams > 1 else False)
        for k, h in zip(ids, codec.decode(out.tolist())):
            hyps[k] = normalise(h)  # every apostrophe variant becomes the ASCII apostrophe before scoring
    return hyps


def score(hyps, refs):
    bleu, chrf = sacrebleu.metrics.BLEU(), sacrebleu.metrics.CHRF(word_order=2)
    b, c = bleu.corpus_score(hyps, [refs]), chrf.corpus_score(hyps, [refs])
    return {"bleu": round(b.score, 2), "chrf++": round(c.score, 2), "n": len(refs),
            "bleu_sig": str(bleu.get_signature()), "chrf_sig": str(chrf.get_signature())}


def evaluate(model, codec, sets, directions, device, beams, out_dir=None, tag="", domain_tags=False):
    res = {}
    for name, rows in sets.items():
        prefix = (codec.domain[set_domain(name)],) if domain_tags else ()
        for d in directions:
            src_key, ref_key = ("sidaama", "english") if d == "sid2eng" else ("english", "sidaama")
            src_tag, tgt_tag = (codec.sid, codec.eng) if d == "sid2eng" else (codec.eng, codec.sid)
            hyps = translate(model, codec, [r[src_key] for r in rows], src_tag, tgt_tag, device, beams,
                             prefix=prefix)
            res[f"{name}.{d}"] = score(hyps, [r[ref_key] for r in rows])
            if out_dir is not None:
                (out_dir / f"{name}.{d}{tag}.hyp").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    return res


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["nllb", "scratch"], required=True)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--sid-tag", choices=["new", "reuse"], default="new")
    ap.add_argument("--init-from", default="gaz_Latn",
                    help="language tag, tags joined by '+', 'mean' or 'random'")
    ap.add_argument("--init-model", default=None, help="saved model folder to continue from (second stage)")
    ap.add_argument("--domain-tags", action="store_true", help="add a domain tag after the source language tag")
    ap.add_argument("--extra-train", default=None,
                    help="comma-separated TSVs added to training; their domain column decides the use: "
                         "bt (WAXAL back-translation), bten (English back-translation), oromo (related language)")
    ap.add_argument("--extra-size", type=int, default=0, help="use only the first N pairs of each extra file")
    ap.add_argument("--upsample", type=int, default=1, help="repeat the Sidaama training pairs K times")
    ap.add_argument("--spm", default=None)
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-domains", default="bible,dictionary,modern")
    ap.add_argument("--train-size", type=int, default=0, help="subsample the training pairs (learning curve)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--directions", default="sid2eng,eng2sid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--schedule", choices=["linear", "inverse_sqrt"], default="linear")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=0, help="steps between dev evaluations; 0 = once per epoch, "
                                                                "at most every 1000 steps")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute activations in the backward pass (NLLB-3.3B on a 96 GB GPU)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    data = Path(args.data)
    train_rows = select_train(read_tsv(data / "train.tsv"), set(args.train_domains.split(",")),
                              args.train_size, args.subset_seed)
    if args.upsample > 1:
        train_rows = train_rows * args.upsample
    for path in (args.extra_train or "").split(","):
        if path:
            extra = [dict(r, domain=r.get("domain") or "bt") for r in read_tsv(path)]
            train_rows = train_rows + (extra[:args.extra_size] if args.extra_size else extra)
    dev_rows = read_tsv(data / "dev.tsv")
    dev_sets = {"dev_bible": [r for r in dev_rows if r["domain"] == "bible"],
                "dev_modern": [r for r in dev_rows if r["domain"] == "modern"]}
    test_sets = {p.stem: read_tsv(p) for p in sorted(data.glob("test_*.tsv"))}
    directions = args.directions.split(",")

    model, codec, info = load_model(args, out, train_rows)
    model.to(device)
    if args.grad_checkpoint:
        # Only active in training mode; decoding in eval mode keeps its key-value cache.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    examples = make_examples(train_rows, codec, directions, args.max_len, args.domain_tags)
    run_info = {"args": vars(args), "gpu": gpu, "torch": torch.__version__, "train_pairs": len(train_rows),
                "train_examples": len(examples), **info}
    try:
        import transformers
        run_info["transformers"] = transformers.__version__
    except Exception:
        pass
    (out / "run_info.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")
    print(json.dumps(run_info, indent=1), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.98), eps=1e-8)
    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    total = steps_per_epoch * args.max_epochs
    eval_every = args.eval_every or min(1000, steps_per_epoch)
    run_info["eval_every"] = eval_every
    (out / "run_info.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        if args.schedule == "inverse_sqrt":
            return math.sqrt(args.warmup / (step + 1))
        return max(0.0, (total - step) / max(1, total - args.warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=args.label_smoothing)
    rng = random.Random(args.seed)
    best, best_state, bad, step, t0 = -1.0, None, 0, 0, time.time()
    log = (out / "dev_log.jsonl").open("w", encoding="utf-8")
    stop = False
    for epoch in range(1, args.max_epochs + 1):
        for ids in batches(examples, args.batch_size, rng):
            model.train()
            x, m, y = collate(examples, ids, codec.pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=x, attention_mask=m, labels=y).logits
            loss = loss_fn(logits.float().view(-1, logits.size(-1)), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / step:.3f}s/step", flush=True)
            if step % eval_every == 0:
                res = evaluate(model, codec, dev_sets, directions, device, beams=1, domain_tags=args.domain_tags)
                sel = float(np.mean([v["chrf++"] for v in res.values()]))
                rec = {"step": step, "epoch": epoch, "select_chrf++": round(sel, 2), "minutes": round((time.time() - t0) / 60, 1),
                       **{k: v["chrf++"] for k, v in res.items()}}
                print("DEV", json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                if sel > best:
                    best, bad = sel, 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= args.patience:
                        stop = True
                        break
        if stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final = {"best_select_chrf++": round(best, 2), "steps": step, "minutes": round((time.time() - t0) / 60, 1)}
    final["dev"] = evaluate(model, codec, dev_sets, directions, device, beams=args.beams, out_dir=out,
                            domain_tags=args.domain_tags)
    final["test"] = evaluate(model, codec, test_sets, directions, device, beams=args.beams, out_dir=out,
                             domain_tags=args.domain_tags)
    (out / "scores.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    print("FINAL", json.dumps(final), flush=True)
    if args.save_model:
        model.save_pretrained(out / "model")
        if args.arch == "nllb":
            codec.tok.save_pretrained(out / "model")


if __name__ == "__main__":
    main()
