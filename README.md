# Root Proxies: Short Fine-Tunes as Supervision for Weight-Space Probes [Preprint]

Official PyTorch implementation of **Root Proxies**.

[Paper (coming soon)]

> **Note on collaboration.** This codebase was developed jointly by
> [Hoonki Lee](https://github.com/hoonki2002) and [Haechan Shin](https://github.com/hcvir).
> Please see the paper for the full author list and contributions.

<p align="center">
  <img src="assets/teaser.png" width="800">
</p>

*Model-J test accuracy of R-DSProbe against the number of labelled training leaves, without proxies (grey) and with root proxies
(red). Dotted: no proxies, all labelled leaves (about 700). With proxies, 100 (SupViT, DINO) to 400 (ResNet, MAE) labelled leaves
outperform all of them.*

**"A short fine-tune of the root, on a label set we choose, is better probe supervision than another labelled model❗"**

Weight-space probes read what a model was trained on from its weights, but they are themselves trained on models whose training
data is known, and they learn only what that metadata varies. *Root proxies* are labelled models that we create: short fine-tunes
of a model tree's root (5-60% of a leaf's length, one fixed recipe) on label sets that we design. Added to the labelled leaves, they
match or beat full-length leaves at equal compute on three of four trees and repair the class-count collapse of current probes. The
probe itself (the official R-DSProbe code) is unchanged.

## Installation

Requires Python 3.10 and PyTorch 2.5 or newer.

```
git clone https://github.com/hoonki2002/Root-Proxies.git
cd Root-Proxies
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
```

Probes are trained with the official [R-DSProbe](https://github.com/hoonki2002/DSProbe) code, with a two-line patch that
allows labelled models with other than 50 classes. Model-J layers and roots are downloaded with its utilities:

```
git clone https://github.com/hoonki2002/DSProbe.git
cd DSProbe
git apply ../Root-Proxies/patches/rdsprobe_modelj_data.patch
python -m pip install -r requirements.txt
python -m pip install '.[download]'
python -m dsprobe.download_layers --preset main --data-root data --allow-download
python -m dsprobe.download --references --reference-root references --allow-download
export RDSPROBE_DIR=$PWD
cd ../Root-Proxies
python -c "from datasets import load_dataset; load_dataset('uoft-cs/cifar100').save_to_disk('data/cifar100')"
```

Details of the data, environment variables, pipeline and compute: [rootproxies/README.md](rootproxies/README.md).

## Training Root Proxies

```
python -m rootproxies.train_models --tree SupViT --steps 200 --new 0:1600 --tag SupViT_plain500000-1599
```

Attaches a fresh head to the root and fine-tunes it for 200 steps on the images of each label set, with the tree's Model-J
learning rate and weight decay at a constant learning rate; only the probed layer is kept, as a displacement from the root
(`$RP_WORK/displacements/`). Every model is identified by its list position, so chunks can be trained in any order and on any number of GPUs.

`--tree`: `ResNet`, `SupViT`, `MAE`, `DINO`

`--k-mix 10:90` draws the class count of each label set (mixed-k), `--frac-mix 0.02:1` the fraction of images per class
(mixed-fraction), `--head-steps 200` adds an LP-FT head phase. The pools of the paper are combinations of such runs:
[configs/proxy_pools.json](configs/proxy_pools.json).

## Training a Probe with Proxies

```
python -m rootproxies.combine_pools SupViT_qC2400 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_pfrmix:200:400
python -m rootproxies.build_training_set cuda:0 SupViT 2400 all SupViT_qC2400 200
PROBE_MODE=train PROBE_TREE=SupViT PROBE_SEED=1 python -m rootproxies.probe cuda:0 real realall+proxy2400_SupViT_qC2400
```

Combines the SupViT main pool, adds it to all labelled Model-J training leaves with label-free calibration, and trains R-DSProbe
with its official recipe (validation and test leaves stay the Model-J ones). `PROBE_MODE=eval` with
`PROBE_EVALGLOB='SupViT_evalk[0-9]*.pt'` evaluates the probe on generated leaves (here k-shift): per class count, accuracy, predicted
positives and oracle-k accuracy. `PROBE_METHOD=mvprobe|probex` trains the other probe families of the official code.

## Paper Experiments

```
python -m experiments eval_sets && python -m experiments main
python -m experiments coverage
python -m experiments diagnostics
python -m figures
```

`experiments`: one command per experiment group (`eval_sets`, `main`, `equal_compute`, `coverage`, `ablations`, `low_n`, `diagnostics`,
`theory`, `baug`, `alternatives`, `llm`); `eval_sets` and `main` are enough for Table 1. Each runs a script in [scripts/](scripts/)
that lists the tables it produces.
`figures`: Figures 1-6 from the measurements in [results/](results/), without a GPU.

## Results

All numbers and outputs reported in the paper are in [results/](results/), one folder per appendix.

    results/0.Main_Text/                                       Figures 1-4 and Tables 1-2 of the main text
    results/C.Proxy_Recipes_Pools_and_Cost/                    proxy recipes, pools, wall clock, recipe selection, shadow-model practice, proxy length, fixed compute
    results/D.Ablations/                                       calibration
    results/E.Class-Count_Collapse_and_Post-hoc_Baselines/     count collapse per k, post-hoc decision rules, transductive self-training, other metrics
    results/F.Fewer_Labelled_Leaves_and_Semantic_Label_Sets/   accuracy vs. labelled leaves, with and without proxies; superclass label sets
    results/G.First-Order_Theory/                              recipe and label components, shortcut direction in weight space
    results/H.What_a_Short_Fine-Tune_Carries/                  proxies vs. full-length leaves along the trajectory, weight-space view
    results/I.Linear_Shortcut_Model/                           shifting proxies along the measured data-fraction direction
    results/J.Random-Recipe_Leaves/                            random recipes at equal compute, learning-rate terciles
    results/K.Diagnostic_Proxies/                              diagnostic proxies and their correlation with shifted leaves
    results/L.Per-Tree_Results/                                k-shift, data fraction, fixed compute, pool size and class imbalance on every tree
    results/M.Seed_Variability/                                probe seeds and regenerated pools
    results/N.Separate_Count_Estimator/                        two-stage count estimator
    results/O.Weight-Space_Augmentation/                       weight-space augmentation of the labelled leaves
    results/P.Several_Axes_Shifting_at_Once/                   joint shift
    results/Q.Other_Probe_Families/                            ProbeX and MVProbe with proxies
    results/R.Language-Model_Trees/                            Qwen2-1.5B LoRA trees
    results/S.ARC_Source_Tree/                                 negative result on the ARC data-source tree
    results/T.Requirements_and_Recipe_Check/                   what proxies need, label-free self-consistency check, proxy learning rate
    results/raw/                                               measured outputs of every experiment (log extracts and JSON)

Each folder lists, per table and figure, the CSV with the numbers as printed, the command that produces it, and its raw sources.

## Citation

```bibtex
@misc{lee2026rootproxies,
  title         = {Root Proxies: Short Fine-Tunes as Supervision for Weight-Space Probes},
  author        = {Hoonki Lee and Haechan Shin and Yeonwoo Choi and Sangyeob Kim},
  year          = {2026}
}
```
