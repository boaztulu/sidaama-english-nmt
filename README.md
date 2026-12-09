# Sidaama-English neural machine translation: domain shift and adaptation

Code for the article "Multilingual Neural Machine Translation for Low-Resource Languages: An Empirical
Investigation of Domain Shift and Adaptation in Sidaama–English Translation" (submitted for publication).

The study audits the largest Sidaama-English parallel corpus, which is 83.4 percent Bible verses, and
builds a benchmark that keeps whole Bible books and a separate set of modern sentences apart for testing.
On this benchmark it compares a Transformer trained from scratch, NLLB-200 (600M, 1.3B and 3.3B)
fine-tuned for Sidaama and a prompted Qwen3-32B model. Further experiments vary:

- the Sidaama language tag;
- the composition and English register of the training data;
- domain tags and a second fine-tuning stage;
- back-translation;
- English-Oromo data.

Every trained setting was run with three seeds, 109 runs in all.

## Contents

| Folder | Contents |
|---|---|
| `scripts/` | Corpus preparation, the benchmark split, training and decoding, back-translation, prompting, scoring, and the tables, numbers and figures of the article |
| `hpg/` | Slurm job scripts as run on the HiPerGator cluster, and an example of the site settings |
| `results/` | Scores of every run and the summaries behind the tables and figures (numbers only, no text) |

## Data

Data will be available upon request. The parallel corpus and the test sets are not part of this
repository. The scripts expect the corpus in `original_2026-11-08/10-90/` as `train.txt` and
`test10-full.txt`, one pair per line (Sidaama, a tab, English).

Public resources used by the scripts:

- **Bible texts.** The King James Version (Pure Cambridge Edition) and the World English Bible, both in
  the public domain. They are read from `external/kjv_openbible/kjv.txt` and
  `external/web_openbible/web.txt`: two header lines, then one verse per line as
  `Book chapter:verse<TAB>text`.
- **WAXAL.** The Sidaama transcripts of the WAXAL speech corpus (google/WaxalNLP, CC BY-SA 4.0), read
  by `scripts/fetch_waxal_text.py`.
- **OPUS.** English-Oromo pairs from OPUS (NLLB v1 and TICO-19), downloaded by
  `scripts/prepare_oromo_english.py`.

## Requirements

Python 3.11 with the packages in `requirements.txt`:

- PyTorch 2.11 with CUDA 12.8;
- Transformers 5.19.0;
- SentencePiece 0.2.3;
- sacreBLEU 2.6.0.

COMET-22 is scored in a separate environment (`requirements-eval.txt`), because `unbabel-comet` pins
its own package versions. MetricX-24 follows google-research/metricx and runs in the main environment.

## Running the study

Run every command from the repository root.

### 1. Prepare the corpus, the benchmark split and the extra data

```
python scripts/prepare_corpus.py
python scripts/make_splits.py
python scripts/make_web_variant.py
python scripts/fetch_waxal_text.py --data data/splits/v1
python scripts/prepare_oromo_english.py --data data/splits/v1
```

### 2. Set up the cluster

1. Copy `hpg/site.env.example` to `hpg/site.env` and set its paths.
2. Replace `YOUR_ACCOUNT` and `YOUR_QOS` in `hpg/*.slurm`.
3. Adapt the partition name (`hpg-rtx6000`) in `hpg/*.slurm` and `scripts/grid.py`.
4. Create the two environments and download the pretrained models:

```
sbatch hpg/setup_env.slurm
sbatch hpg/setup_eval_env.slurm
sbatch hpg/download_models.slurm facebook/nllb-200-distilled-600M facebook/nllb-200-distilled-1.3B facebook/nllb-200-3.3B
```

`hpg/download_models.slurm` takes any further Hugging Face model the jobs need:

- Qwen/Qwen3-32B;
- google/metricx-24-hybrid-large-v2p6;
- google/mt5-large;
- Unbabel/wmt22-comet-da.

### 3. Submit the whole grid

```
python scripts/grid.py --wave all --submit
```

This queues every job with Slurm dependencies between them. The last jobs score every run with
MetricX-24 and COMET-22 (`scripts/score_neural.py`), then write the files in `results/`
(`scripts/collect_results.py`).

### 4. Make the tables, numbers and figures of the article

They are written to `paper/`:

```
python scripts/text_stats.py
python scripts/paper_tables.py
python scripts/paper_numbers.py
python scripts/make_figures.py
```

### Other scripts

- `scripts/tokenizer_fertility.py` measures how the NLLB-200 tokenizer segments Sidaama.
- `scripts/human_eval.py` builds and analyses the sheets of a human evaluation.

## Citation

Citation details will be added when the article is published.

## Licence

MIT, see `LICENSE`.
