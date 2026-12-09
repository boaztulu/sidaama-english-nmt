"""The experiment grid: every job of the study, grouped in waves, with Slurm dependencies.

Prints (or with --submit, submits) one sbatch command per job that is not finished and not already
queued (job names from squeue). A job that needs the output of another job is submitted with a
dependency on that job, so that every phase can be queued at once:
    python scripts/grid.py --wave all --submit
Run on HiPerGator from the project root. Several waves can be given, e.g. --wave 5,final.

Waves:
  1      wave-1 checks: scratch sweep, NLLB-600M learning rates, NLLB without fine-tuning
  2      E1 to E6 with three seeds, and the learning-rate checks of NLLB 1.3B and 3.3B
  3      E6 second stage on the modern pool (needs the saved E1_nllb600 model of the same seed)
  4      E8 tagged back-translation of WAXAL (needs data/mono/waxal_bt.tsv from job bt_waxal)
  5      seeds 2 and 3 of NLLB 1.3B and 3.3B at the learning rate their seed-1 runs chose
  6      E10 related-language data, and E9 English back-translation (needs job bt_english)
  bt     the two back-translation jobs (need the saved model E1_nllb600_s<BT_SEED>)
  llm    E7, Qwen3-32B prompted zero-shot and with 5 or 50 retrieved examples
  final  neural metrics and result tables, after every other job of the grid
  all    all of the above; while a larger model still lacks its learning rate, a small CPU job
         waits for its two learning-rate runs and then submits wave 5 and the final jobs

Experiments (names start with the experiment id):
  E1  main systems: tuned from-scratch Transformer, NLLB-200 600M / 1.3B / 3.3B fine-tuned,
      and NLLB used without fine-tuning (Sidaama input tagged as Oromo)
  E2  the Sidaama language tag in NLLB-200 600M: new tag initialised from Oromo, Somali, their
      average or at random, or the Oromo tag reused; at full data and at 2,500 pairs
  E3  learning curve: scratch and NLLB-600M at 1k, 2.5k, 5k and 10k training pairs
  E4  training-data composition: Bible only, Bible + dictionary, Bible + modern pool
  E5  English side of the Bible pairs: King James (default), World English Bible, or both
  E6  domain tags, and a second fine-tuning stage on the modern training pool
  E7  Qwen3-32B prompted (scripts/llm_translate.py)
  E8  tagged back-translation of the 44,169 WAXAL Sidaama transcripts
  E9  back-translation of 44,000 modern English sentences (Sidaama to English only)
  E10 50,000 English-Oromo pairs from OPUS added to the training data

All GPU jobs run on the RTX PRO 6000 partition only: on the B200 nodes these runs kept the GPU
nearly idle (CPU-bound, 0.8 to 8 s per step against 0.11 s) and UFRC's idle-GPU policy cancelled
one of them (2026-11-25). Time limits follow the measured run times with a margin, which also
lets the scheduler backfill the jobs.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

M600 = "facebook/nllb-200-distilled-600M"
M13 = "facebook/nllb-200-distilled-1.3B"
M33 = "facebook/nllb-200-3.3B"
# NLLB runs need the 96 GB RTX PRO 6000: they do not fit on a 22 GB L4, and on the B200 nodes the GPU
# sat nearly idle (CPU-bound, 0.8 to 8 s per step) until the idle-GPU policy cancelled a run.
BIG = "--partition=hpg-rtx6000"
FULL_PAIRS = 25358
SEEDS = (1, 2, 3)

# Settings fixed after the wave-1 checks (see EXPERIMENT_PLAN.md, section 9): NLLB-600M dev mean
# chrF++ 35.24 at 2e-4, 34.53 at 1e-4, 32.91 at 5e-5; scratch 6 layers and 8k units (dev 23.53).
NLLB_LR = "2e-4"
SCRATCH = {"layers": 6, "vocab": 8000}
# Learning rates of the larger models are chosen from 1e-4 and 2e-4 by the development score of
# their seed-1 runs (E1lr_nllb<size>_lr<lr>_s1), read by chosen_lr() once both runs have finished.
BIG_LRS = ("1e-4", "2e-4")
# Full fine-tuning of the 3.3B model ran out of memory on the 96 GB GPU at step 1,800 (a long batch),
# so its runs recompute activations in the backward pass.
GC = {"1.3": "", "3.3": " --grad-checkpoint"}
HOURS = {"1.3": 4, "3.3": 6}
# Back-translation uses the saved default model of seed 2, the first one to finish (seed 1 was still
# queued). The choice does not depend on any test score.
BT_SEED = 2


def job(name, script, args, opts="", needs=(), dep="afterok", env=None, done=None):
    """needs: (job name, path that exists once that job's output is ready, or None) pairs."""
    return {"name": name, "script": script, "args": args, "opts": opts, "needs": list(needs), "dep": dep,
            "env": env or {}, "done": done if done is not None else f"runs/{name}/scores.json"}


def nllb(name, model=M600, seed=1, data="data/splits/v1", size=0, extra="", lr=None, save=False, hours=2,
         needs=()):
    pairs = size or FULL_PAIRS
    steps_epoch = math.ceil(2 * pairs / 32)
    epochs = min(60, max(8, round(8 * FULL_PAIRS / pairs)))
    total = steps_epoch * epochs
    every = min(1000, max(steps_epoch, math.ceil(total / 40)))
    args = (f"--arch nllb --model {model} --data {data} --seed {seed} --lr {lr or NLLB_LR} --batch-size 32 "
            f"--max-epochs {epochs} --warmup {min(500, max(50, total // 10))} --eval-every {every} --patience 4 "
            f"--beams 4 {extra}")
    if size:
        args += f" --train-size {size} --subset-seed {seed}"
    if save:
        args += " --save-model"
    return job(name, "hpg/train.slurm", " ".join(args.split()) + f" --out runs/{name}",
               f"{BIG} --time={hours:02d}:00:00", needs)


def scratch(name, seed=1, layers=None, vocab=None, size=0, data="data/splits/v1"):
    layers, vocab = layers or SCRATCH["layers"], vocab or SCRATCH["vocab"]
    pairs = size or FULL_PAIRS
    steps_epoch = math.ceil(2 * pairs / 64)
    epochs = min(300, max(60, round(60 * FULL_PAIRS / pairs)))
    total = steps_epoch * epochs
    every = max(steps_epoch, math.ceil(total / 40))
    args = (f"--arch scratch --data {data} --seed {seed} --layers {layers} --vocab {vocab} --d-model 512 "
            f"--heads 8 --ffn 2048 --dropout 0.3 --label-smoothing 0.1 --lr 5e-4 --schedule inverse_sqrt "
            f"--warmup {min(4000, max(100, total // 10))} --batch-size 64 --max-epochs {epochs} "
            f"--eval-every {every} --patience 6 --beams 4")
    if size:
        args += f" --train-size {size} --subset-seed {seed}"
    return job(name, "hpg/train.slurm", args + f" --out runs/{name}", f"{BIG} --time=03:00:00")


def wave1():
    runs = []
    for layers in (3, 6):
        for vocab in (4000, 8000, 16000):
            runs.append(scratch(f"E1sweep_scratch_L{layers}_V{vocab}_s1", layers=layers, vocab=vocab))
    for lr in ("5e-5", "1e-4", "2e-4"):
        runs.append(nllb(f"E1lr_nllb600_lr{lr}_s1", lr=lr))
    for tag, model in (("600", M600), ("1.3", M13), ("3.3", M33)):
        runs.append(nllb(f"E1zero_nllb{tag}_as-oromo_s1", model=model, extra="--sid-tag reuse --init-from gaz_Latn "
                         "--max-epochs 0"))
    return runs


def wave2():
    runs = []
    for tag, model in (("1.3", M13), ("3.3", M33)):
        for lr in BIG_LRS:
            runs.append(nllb(f"E1lr_nllb{tag}_lr{lr}_s1", model=model, lr=lr, hours=HOURS[tag],
                             extra="--sid-tag new --init-from gaz_Latn" + GC[tag]))
    for s in SEEDS:
        runs.append(scratch(f"E1_scratch_s{s}", seed=s))
        runs.append(nllb(f"E1_nllb600_s{s}", seed=s, extra="--sid-tag new --init-from gaz_Latn", save=True))
        # E2: language tag (the new tag from Oromo at full data is E1_nllb600).
        for label, extra in (("new-som", "--sid-tag new --init-from som_Latn"),
                             ("new-gaz+som", "--sid-tag new --init-from gaz_Latn+som_Latn"),
                             ("new-random", "--sid-tag new --init-from random"),
                             ("reuse-gaz", "--sid-tag reuse --init-from gaz_Latn")):
            runs.append(nllb(f"E2_nllb600_{label}_s{s}", seed=s, extra=extra))
        for label, extra in (("new-gaz", "--sid-tag new --init-from gaz_Latn"),
                             ("new-som", "--sid-tag new --init-from som_Latn"),
                             ("new-gaz+som", "--sid-tag new --init-from gaz_Latn+som_Latn"),
                             ("new-random", "--sid-tag new --init-from random"),
                             ("reuse-gaz", "--sid-tag reuse --init-from gaz_Latn")):
            runs.append(nllb(f"E2low_nllb600_{label}_s{s}", seed=s, size=2500, extra=extra))
        # E3: learning curve (2,500 pairs for NLLB is E2low new-gaz).
        for size in (1000, 2500, 5000, 10000):
            runs.append(scratch(f"E3_scratch_{size}_s{s}", seed=s, size=size))
            if size != 2500:
                runs.append(nllb(f"E3_nllb600_{size}_s{s}", seed=s, size=size, extra="--sid-tag new --init-from gaz_Latn"))
        # E4: training-data composition.
        for label, doms in (("bible", "bible"), ("bible+dict", "bible,dictionary"), ("bible+modern", "bible,modern")):
            runs.append(nllb(f"E4_nllb600_{label}_s{s}", seed=s,
                             extra=f"--sid-tag new --init-from gaz_Latn --train-domains {doms}"))
        # E5: English side of the Bible pairs.
        for label, data in (("web", "data/splits/v1_web"), ("kjv+web", "data/splits/v1_both")):
            runs.append(nllb(f"E5_nllb600_{label}_s{s}", seed=s, data=data, extra="--sid-tag new --init-from gaz_Latn"))
        # E6: domain tags.
        runs.append(nllb(f"E6_nllb600_tags_s{s}", seed=s, extra="--sid-tag new --init-from gaz_Latn --domain-tags"))
    return runs


def wave3():
    runs = []
    for s in SEEDS:
        # E6: second stage on the 350 modern training pairs, starting from E1_nllb600 (saved model).
        j = nllb(f"E6_nllb600_stage2_s{s}", seed=s, lr="2e-5",
                 extra=f"--init-model runs/E1_nllb600_s{s}/model --train-domains modern",
                 needs=[(f"E1_nllb600_s{s}", f"runs/E1_nllb600_s{s}/model/config.json")])
        # 22 steps per epoch (700 examples, batch 32) for 20 epochs: 440 steps, 10 % of them warm-up.
        j["args"] = (j["args"].replace("--max-epochs 8", "--max-epochs 20").replace("--eval-every 1000", "--eval-every 22")
                     .replace("--warmup 500", "--warmup 44"))
        runs.append(j)
    return runs


def wave4():
    """E8: tagged back-translation of the WAXAL Sidaama transcripts (data/mono/waxal_bt.tsv)."""
    return [nllb(f"E8_nllb600_waxal-bt_s{s}", seed=s, hours=4,
                 extra="--sid-tag new --init-from gaz_Latn --extra-train data/mono/waxal_bt.tsv",
                 needs=[("bt_waxal", "data/mono/waxal_bt.tsv")])
            for s in SEEDS]


def chosen_lr(tag):
    """The learning rate whose seed-1 run of this model size has the higher development score, once
    both runs have finished; the chosen run is linked as runs/E1_nllb<size>_s1."""
    best = None
    for lr in BIG_LRS:
        p = Path(f"runs/E1lr_nllb{tag}_lr{lr}_s1/scores.json")
        if not p.exists():
            return None
        score = json.loads(p.read_text(encoding="utf-8"))["best_select_chrf++"]
        if best is None or score > best[1]:
            best = (lr, score)
    link = Path(f"runs/E1_nllb{tag}_s1")
    if not link.exists() and not link.is_symlink():
        link.symlink_to(f"E1lr_nllb{tag}_lr{best[0]}_s1")
    return best[0]


def wave5():
    """Seeds 2 and 3 of the 1.3B and 3.3B models at the learning rate their seed-1 runs chose."""
    runs = []
    for tag, model in (("1.3", M13), ("3.3", M33)):
        lr = chosen_lr(tag)
        if lr is None:
            continue
        for s in (2, 3):
            runs.append(nllb(f"E1_nllb{tag}_s{s}", model=model, seed=s, lr=lr, hours=HOURS[tag],
                             extra="--sid-tag new --init-from gaz_Latn" + GC[tag]))
    return runs


def wave6():
    """E10: NLLB-600M fine-tuned on the Sidaama training pairs (repeated twice) plus 50,000 filtered
    English-Oromo pairs from OPUS (NLLB mined text and TICO-19), with the new sid_Latn tag; Oromo keeps
    its own gaz_Latn tag. E9: English back-translation (data/mono/english_bt.tsv from job bt_english)."""
    runs = []
    for s in SEEDS:
        runs.append(nllb(f"E10_nllb600_oromo50k_s{s}", seed=s, hours=4,
                         extra="--sid-tag new --init-from gaz_Latn --upsample 2 --extra-train data/extra/oromo_en.tsv"))
    for s in SEEDS:
        runs.append(nllb(f"E9_nllb600_english-bt_s{s}", seed=s, hours=4,
                         extra="--sid-tag new --init-from gaz_Latn --extra-train data/mono/english_bt.tsv",
                         needs=[("bt_english", "data/mono/english_bt.tsv")]))
    return runs


def wave_bt():
    model = f"runs/E1_nllb600_s{BT_SEED}/model"
    need = [(f"E1_nllb600_s{BT_SEED}", f"{model}/config.json")]
    return [job("bt_waxal", "hpg/gpu_task.slurm", f"scripts/back_translate.py --model {model} --direction sid2eng "
                "--input data/mono/waxal_sid.txt --out data/mono/waxal_bt.tsv", "--time=03:00:00", need,
                done="data/mono/waxal_bt.tsv"),
            job("bt_english", "hpg/gpu_task.slurm", f"scripts/back_translate.py --model {model} --direction eng2sid "
                "--input data/mono/english_modern.txt --out data/mono/english_bt.tsv", "--time=03:00:00", need,
                done="data/mono/english_bt.tsv")]


def wave_llm():
    runs = []
    # Batch size 6 keeps the 50-shot prompts (about 8k tokens) within the 96 GB GPU.
    for shots, batch, hours in ((0, 24, 3), (5, 24, 4), (50, 6, 12)):
        name = f"E7_qwen3-32b_{'zs' if shots == 0 else f'fs{shots}'}_s1"
        runs.append(job(name, "hpg/gpu_task.slurm", f"scripts/llm_translate.py --model Qwen/Qwen3-32B --shots {shots} "
                        f"--batch-size {batch} --data data/splits/v1 --out runs/{name}", f"--time={hours:02d}:00:00"))
    return runs


def grid_names():
    names = set()
    for w in (wave1, wave2, wave3, wave4, wave6, wave_bt, wave_llm):
        names |= {j["name"] for j in w()}
    names |= {f"E1_nllb{tag}_s{s}" for tag in ("1.3", "3.3") for s in (2, 3)}
    return names | {"select_lr"}


def wave_final():
    """Neural metrics over every run, then the result tables; they wait for all queued grid jobs
    (afterany, so that one failed run does not block them)."""
    after_all = [(n, None) for n in sorted(grid_names())]
    metricx = job("score_metricx", "hpg/gpu_task.slurm", "scripts/score_neural.py --metric metricx --runs runs "
                  "--data data/splits/v1", "--time=06:00:00", after_all, dep="afterany", done="")
    comet = job("score_comet", "hpg/gpu_task.slurm", "scripts/score_neural.py --metric comet --runs runs "
                "--data data/splits/v1", "--time=06:00:00", after_all, dep="afterany", env={"EVAL_ENV": "1"},
                done="")
    collect = job("collect_results", "hpg/cpu_task.slurm", "scripts/collect_results.py --runs runs "
                  "--data data/splits/v1 --out results", "--time=02:00:00",
                  [("score_metricx", None), ("score_comet", None)], dep="afterany", done="")
    return [metricx, comet, collect]


def queued_jobs():
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%i %j"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return {}
    jobs = {}
    for line in out.split("\n"):
        if line.strip():
            jid, name = line.split(maxsplit=1)
            name = name.strip()
            if name not in jobs or int(jid) > int(jobs[name]):
                jobs[name] = jid
    return jobs


def clean_env(extra):
    """Environment for sbatch without the variables of an enclosing job (when a job submits jobs)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))}
    env.update(extra)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, help="1-6, bt, llm, final or all; several separated by commas")
    ap.add_argument("--list", action="store_true", help="print job names only")
    ap.add_argument("--submit", action="store_true", help="run sbatch instead of printing the commands")
    a = ap.parse_args()
    waves = {"1": wave1, "2": wave2, "3": wave3, "4": wave4, "5": wave5, "6": wave6, "bt": wave_bt,
             "llm": wave_llm, "final": wave_final}
    order = ["bt", "2", "3", "6", "4", "llm", "5"] if a.wave == "all" else a.wave.split(",")
    queued = queued_jobs()
    jobs = [j for w in order for j in waves[w]()]
    if a.wave == "all":
        missing = [(f"E1lr_nllb{tag}_lr{lr}_s1", None) for tag in ("1.3", "3.3") if chosen_lr(tag) is None
                   for lr in BIG_LRS]
        if missing:
            jobs.append(job("select_lr", "hpg/cpu_task.slurm", "scripts/grid.py --wave 5,final --submit",
                            "--time=00:30:00", missing, dep="afterany", done=""))
        else:
            jobs += wave_final()
    for j in jobs:
        name = j["name"]
        if name in queued or (j["done"] and Path(j["done"]).exists()):
            continue
        ids, blocked = [], []
        for need, ready in j["needs"]:
            if need in queued:
                ids.append(queued[need])
            elif ready is not None and not Path(ready).exists():
                blocked.append(need)
        if blocked:
            print(f"# skipped {name}: needs {', '.join(blocked)} (not finished and not queued)", file=sys.stderr)
            continue
        if a.list:
            print(name)
            continue
        cmd = ["sbatch", "--parsable", f"--job-name={name}", *j["opts"].split()]
        if ids:
            cmd.append(f"--dependency={j['dep']}:{':'.join(ids)}")
        cmd += [j["script"], *j["args"].split()]
        if not a.submit:
            print(" ".join(f"{k}={v}" for k, v in j["env"].items()) + (" " if j["env"] else "") + " ".join(cmd))
            continue
        res = subprocess.run(cmd, capture_output=True, text=True, env=clean_env(j["env"]))
        if res.returncode != 0:
            print(f"# sbatch failed for {name}: {res.stderr.strip()}", file=sys.stderr)
            continue
        queued[name] = res.stdout.strip().split(";")[0]
        print(f"{queued[name]} {name}" + (f" after {len(ids)} job(s)" if ids else ""))


if __name__ == "__main__":
    main()
