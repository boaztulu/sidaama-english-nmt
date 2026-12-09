"""Neural metrics for Sidaama to English outputs (English side only).

No neural metric encoder covers Sidaama, so the metrics never read the Sidaama source:
- MetricX-24 hybrid (large), reference-based, with an empty source field. Input format and
  scoring follow google-research/metricx (metricx24/predict.py and models.py): the text
  "source: <src> candidate: <hyp> reference: <ref>" without the final </s>, one decoder step from
  token 0, the score is the logit of token 250089 clipped to [0, 25]. Lower is better.
- COMET-22 (Unbabel/wmt22-comet-da), reported as a secondary metric only. It reads the source
  with an XLM-R encoder that has not seen Sidaama, so the scores carry that caveat. Needs the
  separate evaluation environment (unbabel-comet).

Writes runs/<NAME>/neural_<METRIC>.json and the per-sentence scores <TEST>.sid2eng.<METRIC>.seg.
Older runs may hold both metrics in neural_scores.json; collect_results.py reads all of these.
Usage: python score_neural.py --metric metricx --runs runs --data data/splits/v1
"""
import argparse
import json
from pathlib import Path

import torch


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        return [dict(zip(header, line.rstrip("\n").split("\t"))) for line in f]


def lines(path):
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


class MetricX:
    def __init__(self, model="google/metricx-24-hybrid-large-v2p6", tokenizer="google/mt5-large", max_len=1536):
        from transformers import AutoTokenizer, MT5ForConditionalGeneration
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        try:
            self.model = MT5ForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16)
        except TypeError:
            self.model = MT5ForConditionalGeneration.from_pretrained(model, torch_dtype=torch.bfloat16)
        self.model.to("cuda").eval()
        self.max_len = max_len

    @torch.no_grad()
    def score(self, hyps, refs, batch_size=32):
        texts = [f"source:  candidate: {h} reference: {r}" for h, r in zip(hyps, refs)]
        out = []
        for b in range(0, len(texts), batch_size):
            enc = self.tok(texts[b:b + batch_size], max_length=self.max_len, truncation=True)
            ids = [x[:-1] for x in enc["input_ids"]]  # remove </s>, as in metricx24/predict.py
            L = max(map(len, ids))
            x = torch.full((len(ids), L), self.tok.pad_token_id, dtype=torch.long)
            for k, s in enumerate(ids):
                x[k, :len(s)] = torch.tensor(s)
            x = x.cuda()
            dec = torch.zeros((len(ids), 1), dtype=torch.long, device="cuda")
            logits = self.model(input_ids=x, attention_mask=(x != self.tok.pad_token_id).long(),
                                decoder_input_ids=dec).logits
            out.extend(torch.clamp(logits[:, 0, 250089].float(), 0, 25).tolist())
        return out


class Comet:
    def __init__(self, model="Unbabel/wmt22-comet-da"):
        from comet import download_model, load_from_checkpoint
        self.model = load_from_checkpoint(download_model(model))

    def score(self, hyps, refs, srcs, batch_size=64):
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
        return list(self.model.predict(data, batch_size=batch_size, gpus=1, progress_bar=False).scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["metricx", "comet"], required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data/splits/v1")
    ap.add_argument("--only", default="", help="comma-separated run names (default: all runs)")
    a = ap.parse_args()
    tests = {p.stem: read_tsv(p) for p in sorted(Path(a.data).glob("test_*.tsv"))}
    scorer = MetricX() if a.metric == "metricx" else Comet()
    names = set(a.only.split(",")) if a.only else None
    for run in sorted(Path(a.runs).iterdir()):
        if not run.is_dir() or (names and run.name not in names):
            continue
        # One file per metric: the MetricX and COMET jobs run at the same time, and a shared file
        # lost the MetricX scores of two runs on 26 Nov 2026 (each job rewrote what it had read).
        res_path = run / f"neural_{a.metric}.json"
        res = json.loads(res_path.read_text()) if res_path.exists() else {}
        legacy = run / "neural_scores.json"
        done = json.loads(legacy.read_text()) if legacy.exists() else {}
        changed = False
        for tname, rows in tests.items():
            hp = run / f"{tname}.sid2eng.hyp"
            key = f"{tname}.sid2eng.{a.metric}"
            if not hp.exists() or key in res or key in done:
                continue
            hyps, refs = lines(hp), [r["english"] for r in rows]
            if len(hyps) != len(refs):
                print(f"skip {run.name}/{tname}: {len(hyps)} hyps vs {len(refs)} refs", flush=True)
                continue
            seg = scorer.score(hyps, refs) if a.metric == "metricx" else \
                scorer.score(hyps, refs, [r["sidaama"] for r in rows])
            res[key] = round(sum(seg) / len(seg), 4)
            (run / f"{tname}.sid2eng.{a.metric}.seg").write_text("\n".join(f"{v:.4f}" for v in seg) + "\n")
            changed = True
            print(run.name, key, res[key], flush=True)
        if changed:
            res_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
