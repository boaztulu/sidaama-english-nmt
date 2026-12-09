"""Back-translation with a saved NLLB model.

sid2eng (E8): Sidaama monolingual text (WAXAL transcripts) is translated into English; the output
          TSV has domain "bt" (tagged back-translation into Sidaama, self-training into English).
eng2sid (E9): modern English text is translated into Sidaama; the output TSV has domain "bten"
          and is used only for Sidaama to English, with a tag on the synthetic Sidaama source.
Decoding is beam search (beam 4), which suits back-translation when parallel data are scarce
better than sampling.

Usage: python back_translate.py --model runs/E1_nllb600_s1/model --direction sid2eng \
           --input data/mono/waxal_sid.txt --out data/mono/waxal_bt.tsv
"""
import argparse
from pathlib import Path

import torch

from train_mt import ENG, NllbCodec, translate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--direction", choices=["sid2eng", "eng2sid"], default="sid2eng")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=4)
    a = ap.parse_args()
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to("cuda")
    codec = NllbCodec(tok, tok.convert_tokens_to_ids("sid_Latn"), tok.convert_tokens_to_ids(ENG))
    texts = [t for t in Path(a.input).read_text(encoding="utf-8").split("\n") if t.strip()]
    if a.direction == "sid2eng":
        hyps = translate(model, codec, texts, codec.sid, codec.eng, torch.device("cuda"), a.beams, batch_size=96)
        pairs, domain = list(zip(texts, hyps)), "bt"
    else:
        hyps = translate(model, codec, texts, codec.eng, codec.sid, torch.device("cuda"), a.beams, batch_size=96)
        pairs, domain = list(zip(hyps, texts)), "bten"
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tdomain\tmtype\tbook\trefs\tsidaama\tenglish\n")
        for i, (s, e) in enumerate(pairs):
            if s and e:
                f.write(f"{domain}{i:06d}\t{domain}\t\t\t\t{s}\t{e}\n")
    print(f"{len(texts)} sentences translated ({a.direction}) -> {a.out}")


if __name__ == "__main__":
    main()
