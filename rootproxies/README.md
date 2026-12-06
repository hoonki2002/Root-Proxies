# Pipeline and settings

This page describes the pipeline in [`rootproxies/`](.), the external data it needs, and the experiment groups of the paper. The settings are those of the paper (Section 5.1 and Appendices A-C).

## External dependencies

1. **R-DSProbe**: the official DSProbe/R-DSProbe implementation, https://github.com/hoonki2002/DSProbe. Clone it and install its requirements, then apply our patch, which relaxes the check that every Model-J label set has exactly 50 classes:
   ```bash
   git clone https://github.com/hoonki2002/DSProbe.git && cd DSProbe
   patch -p1 < /path/to/root-proxies/patches/rdsprobe_modelj_data.patch
   export RDSPROBE_DIR=$PWD
   ```
   Probes are always trained with the official code and its default Model-J membership hyperparameters; this repository only changes what they are trained on.
2. **Model-J**: the Hugging Face dataset `ProbeX/Model-J` (discriminative SupViT, MAE, DINO and ResNet trees). Download the probed layers with `python -m dsprobe.download_layers --preset main --data-root data --allow-download` and the roots with `python -m dsprobe.download --references --reference-root references --allow-download` (inside the R-DSProbe checkout), so that the layer data sit in `$RDSPROBE_DIR/data/<TREE>/{train,val,test}` (HF cache layout) and the root checkpoints in `$RDSPROBE_DIR/references/` (`SupViT.safetensors`, `MAE.safetensors`, `DINO.bin`, `ResNet.bin`). If the ResNet layer-98 data are kept elsewhere, set `MJ_DATA_RESNET`.
3. **CIFAR-100**: saved with Hugging Face `datasets`:
   ```python
   from datasets import load_dataset
   load_dataset("uoft-cs/cifar100").save_to_disk("data/cifar100")   # columns img, fine_label, coarse_label
   ```
4. Only for the LLM extension: Qwen2-1.5B (`QWEN_DIR`), 20 Newsgroups as `train.jsonl` with fields `text`, `label`, `label_text` (`NG20_DIR`), and ARC (`ARC_DIR`, parquet files). Only for one robustness row of Table 38: SD-Turbo (`SD_TURBO`, default `stabilityai/sd-turbo`, needs `diffusers`).

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `RP_WORK` | work root: `displacements/` (trained models), `banks/` (probe training sets), `probes/` (probe states), `analysis/`, `logs/` | `./work` |
| `RP_DATA` | data root containing `cifar100/` | `./data` |
| `RDSPROBE_DIR` | patched R-DSProbe checkout (code, Model-J data, roots) | required |
| `MJ_DATA_RESNET` | Model-J data root for the ResNet tree | `$RDSPROBE_DIR/data` |
| `DEVICE`, `PY`, `SEEDS` | torch device, python interpreter, probe seeds of multi-seed rows (scripts only) | `cuda:0`, `python`, `1 2 3` |

## Pipeline

All steps are wrapped by `python -m experiments <group>` (which runs `scripts/*.sh`); the commands below show one example per step (SupViT, main pool). Every model is identified by its tree, its label-set list position and a seed derived from that position, so chunks can be trained in any order and on any number of GPUs.

**1. Train evaluation leaves** (`scripts/01_eval_sets.sh`). Evaluation leaves are full-length fine-tunes of the Model-J roots, trained by the same module as the proxies, e.g. `k-shift` (40 leaves for each k in {10,30,50,70,90}, one fixed Model-J recipe):
```bash
python -m rootproxies.train_models --tree SupViT --steps 666 --cosine --k-list 10,30,50,70,90 \
    --list-seed 8800 --seed-base 880000 --new 0:200 --tag SupViT_evalk0000-0199
```
`k-shift-MJ` uses `--mj-random`, `frac` uses `--frac`, `imbalance` uses `--imbalance`, superclass sets use `--superclass`, the joint shift combines them (`configs/eval_sets.json`).

**2. Train proxy pools** (`scripts/02_main_pools.sh` and others). A proxy attaches a fresh head to the root and fine-tunes briefly with the tree's Model-J learning rate and weight decay at a constant learning rate; `--head-steps 200` adds an LP-FT head phase. Each pool is a generation prefix in `configs/proxy_pools.json`:
```bash
python -m rootproxies.train_models --tree SupViT --steps 200 --new 0:1600 --tag SupViT_plain500000-1599                       # matched (k=50)
python -m rootproxies.train_models --tree SupViT --steps 400 --k-mix 10:90 --new 0:400 --tag SupViT_plainkmixL0000-0399      # mixed-k
python -m rootproxies.train_models --tree SupViT --steps 200 --k-mix 10:90 --frac-mix 0.02:1 --new 0:400 --tag SupViT_pfrmix0000-0399  # mixed-fraction
python -m rootproxies.combine_pools SupViT_qC2400 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_pfrmix:200:400
```

**3. Build training sets with calibration** (`rootproxies/build_training_set.py`). Labelled Model-J training leaves plus proxies placed at `W_0 + mu_R + s (P - mu_P)` (label-free calibration, Appendix D; `CAL=none|mean|scale` for the ablation). Validation and test splits stay the Model-J ones.
```bash
python -m rootproxies.build_training_set cuda:0 SupViT 2400 all SupViT_qC2400 200      # -> $RP_WORK/banks/SupViT/realall+proxy2400_SupViT_qC2400
```

**4. Train and evaluate probes** (`rootproxies/probe.py`). R-DSProbe with the official recipe (500 epochs, checkpoint selection on Model-J validation), then evaluation on generated leaves; per class count it reports accuracy, predicted positives and oracle-k accuracy.
```bash
PROBE_MODE=train PROBE_TREE=SupViT PROBE_SEED=1 python -m rootproxies.probe cuda:0 real realall+proxy2400_SupViT_qC2400
PROBE_MODE=eval  PROBE_TREE=SupViT PROBE_SEED=1 PROBE_EVALGLOB='SupViT_evalk[0-9]*.pt' \
    python -m rootproxies.probe cuda:0 real realall+proxy2400_SupViT_qC2400       # prints RESULT lines
```
`PROBE_METHOD=mvprobe|probex` trains the other probe families of the official code.

**5. Analyses** (`analysis/`, called from `scripts/07`–`10`): post-hoc decision rules, extra metrics and the joint shift, transductive self-training, a separate count estimator, weight-space augmentation, b-direction augmentation, diagnostic proxies, first-order theory measurements, retrieval, trajectories and the weight-space view.

**6. Figures** (`figures/`): `python -m figures` reads `results/` and writes PDF/PNG to `figures/out/` (or `$FIG_OUT`). It reproduces the paper figures exactly.

## Experiment groups

| Command | Script | Content |
|---|---|---|
| `python -m experiments eval_sets` | `scripts/01_eval_sets.sh` | all evaluation leaves (k-shift, k-shift-MJ, k-extreme, frac, imbalance, superclass, joint shift) |
| `python -m experiments main` | `scripts/02_main_pools.sh` | main and larger pools of every tree, probes on seeds 1–3 |
| `python -m experiments equal_compute` | `scripts/03_equal_compute.sh` | full-length leaves at the same compute, fixed-compute DINO, random-recipe leaves and proxies, learning-rate terciles |
| `python -m experiments coverage` | `scripts/04_coverage_shortcut.sh` | SupViT coverage pools, data-fraction and imbalance shifts on all trees, superclass sets, joint shift |
| `python -m experiments ablations` | `scripts/05_budget_length_ablations.sh` | fixed budget, proxy length, recipe selection, calibration, class-count range, recipe imitation, learning rate, pool scaling |
| `python -m experiments low_n` | `scripts/06_low_n.sh` | fewer labelled leaves, with and without proxies |
| `python -m experiments diagnostics` | `scripts/07_diagnostics.sh` | diagnostic proxies and their correlation with shifted leaves |
| `python -m experiments theory` | `scripts/08_theory.sh` | first-step, step-budget and stability proxies, theory measurements, retrieval, trajectories, weight-space view, self-consistency |
| `python -m experiments baug` | `scripts/09_bdirection_aug.sh` | shifting proxies along the measured data-fraction direction |
| `python -m experiments alternatives` | `scripts/10_alternatives.sh` | post-hoc rules, metrics, transductive self-training, two-stage counting, weight-space augmentation, robustness, regenerated pools, other probes, proxies only, wall clock |
| `python -m experiments llm` | `scripts/11_llm.sh` | Qwen2-1.5B LoRA trees (rank 4 and 16) and the ARC source tree |

The scripts run sequentially and skip outputs that already exist; copies can run in parallel with different `DEVICE` values. Generation commands, combined pools and every training-set name are listed in `configs/` (`trees.json`, `proxy_pools.json`, `eval_sets.json`, `training_sets.json`); `results/README.md` explains the code names (e.g. `qC2400` = SupViT main pool, `evalk` = k-shift, `mjk` = k-shift-MJ).

The scripts run sequentially and skip outputs that already exist; copies can run in parallel with different `DEVICE` values. Generation commands, combined pools and every training-set name are listed in [`configs/`](../configs/) (`trees.json`, `proxy_pools.json`, `eval_sets.json`, `training_sets.json`); [`results/README.md`](../results/README.md) explains the code names (for example `qC2400` = SupViT main pool, `evalk` = k-shift, `mjk` = k-shift-MJ).

## Compute

Proxies and evaluation leaves were trained on NVIDIA A100 80GB GPUs (and one RTX 5070 Ti). Measured on an idle A100 (Table 5): a full-length leaf takes 58–286 s, a proxy 10–51 s; the main pools take 8.4 / 13.5 / 7.7 / 7.2 GPU-hours (ResNet / SupViT / MAE / DINO). One R-DSProbe training takes about 5 minutes without proxies and 20–25 minutes with a main pool (500 epochs). Reproducing everything in the paper trains about 44,000 vision models (`configs/proxy_pools.json`, `configs/eval_sets.json`), several thousand LoRA adapters and several hundred probes, i.e. several hundred GPU-hours, and the displacements and banks take about 300 GB of disk; `scripts/02_main_pools.sh` plus `01_eval_sets.sh` (k-shift and k-shift-MJ only) is enough for Table 1. Only the probed layer of every trained model is kept (fp16).

## Notes on reproducibility

* `rootproxies/` is the final version of the code used for all experiments. Options were added over the course of the project without changing the behaviour of earlier settings (for example, the image subset for `--frac` uses its own generator, so full-data runs are unchanged), so every pool and evaluation set in `configs/` is reproduced by the current code with the listed arguments.
* `--mj-random` and `--mj-short` draw the per-model recipe from one list of Model-J hyperparameters (learning rate, weight decay, epochs, scheduler, crop, flip) for all trees, as in our runs.
* Results depend on the R-DSProbe version only through the probe; our labelled-only runs match the reported Model-J test accuracies (97.26 / 96.30 / 85.45 / 79.06% on ResNet / SupViT / MAE / DINO, mean of probe seeds 1–3).
* `scripts/helpers/diagnostic_correlation.py` reconstructs an interactive analysis; it reproduces the stored numbers of Tables 24 and 25 from `results/raw/diagnostics/exp98`.

## Licenses of external code and data

The R-DSProbe code, Model-J, CIFAR-100, Qwen2-1.5B, 20 Newsgroups and ARC are subject to their own licenses.
