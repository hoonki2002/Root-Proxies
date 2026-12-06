# Measured results

All numbers and outputs reported in the paper, one folder per appendix (and one for the main text). No model weights, displacements or proxy banks are included.

    results/0.Main_Text/                                       Figures 1-4, Tables 1-2
    results/C.Proxy_Recipes_Pools_and_Cost/                    Tables 3-8, Figure 5 (proxy recipes, pools, wall clock, recipe selection, shadow-model practice, proxy length, fixed compute)
    results/D.Ablations/                                       Table 9 (calibration)
    results/E.Class-Count_Collapse_and_Post-hoc_Baselines/     Tables 10-13 (count collapse per k, post-hoc rules, transductive self-training, other metrics)
    results/F.Fewer_Labelled_Leaves_and_Semantic_Label_Sets/   Tables 14-16
    results/G.First-Order_Theory/                              Tables 17-18 (recipe and label components, shortcut direction)
    results/H.What_a_Short_Fine-Tune_Carries/                  Table 19, Figure 6 (trajectories, weight-space view, retrieval of Model-J leaves)
    results/I.Linear_Shortcut_Model/                           Table 20 (shifting proxies along the measured direction)
    results/J.Random-Recipe_Leaves/                            Tables 21-22 (random recipes at equal compute, learning-rate terciles)
    results/K.Diagnostic_Proxies/                              Tables 23-25
    results/L.Per-Tree_Results/                                Tables 26-30
    results/M.Seed_Variability/                                Tables 31-32 (probe seeds, regenerated pools)
    results/N.Separate_Count_Estimator/                        Table 33
    results/O.Weight-Space_Augmentation/                       Table 34
    results/P.Several_Axes_Shifting_at_Once/                   Table 35
    results/Q.Other_Probe_Families/                            Table 36
    results/R.Language-Model_Trees/                            Table 37 (Qwen2-1.5B LoRA trees)
    results/S.ARC_Source_Tree/                                 negative result (text only)
    results/T.Requirements_and_Recipe_Check/                   Tables 38-40 (what proxies need, self-consistency, proxy learning rate)
    results/raw/                                               measured outputs of every experiment (log extracts and JSON), shared by the folders above

Appendices A (setup details) and B (evaluation sets) report no measurements; their settings are in [`../configs/`](../configs/).

Each folder has a `README.md` that lists, for every table and figure, the CSV with the numbers as printed (`tab_<label>.csv`, matching `\label{tab:<label>}` in the paper source) or the plotted data (`fig<N>_<name>/`), the script that produces it and its raw sources in `raw/`. In the CSVs, header rows are merged column-wise as `group / column`, and LaTeX markup is removed (`\MJ{}` becomes `Model-J`, `$^\dagger$` becomes `^+`, `$^\ast$` becomes `^*`). Cells that held several numbers keep them as printed (for example `84.6 (68.8)`). `python extract_tables_from_tex.py path/to/main.tex` regenerates the CSVs in place.

## raw/

Each experiment of the project has a code name `expNN`. Two kinds of file are kept:

* `raw/<group>/expNN_log_extract.txt`: the measured lines of all log files of that experiment. Each section starts with `### <original log file>`. Training curves, per-model generation lines of worker logs and progress messages are removed, and paths are replaced by `$RP_WORK` / `$RDSPROBE_DIR`. Each probe training log is reduced to one line, `VALIDATION best_val_acc=... at_epoch=...`, which gives the Model-J validation accuracy at the selected checkpoint (used in `tab:selection`).
* `raw/<group>/expNN/`: JSON / text outputs written by the analysis and evaluation scripts. These are small files from the result folders. No `.pt` files are included.

### Line formats

* Probe evaluation (`rootproxies/probe.py`):
  `RESULT <bank>[_seedS] {"modelj_test": <Model-J test acc %>, "n_train": .., "n_eval": .., "k<K>": {"acc": .., "pred_pos": .., "oracle_k_acc": ..}, ...}`.
  The aggregated `results.log` files prefix this with `EVAL <TREE> <SET> s<SEED>`. `acc` is membership accuracy over the 100 decisions, `pred_pos` is the mean number of predicted positives, and `oracle_k_acc` is the accuracy of marking the top-k_i scores as positive. For sets with k = 50 only (frac, imbalance), `k50` holds the whole set.
* Probe training: `SAVED <bank> modelj_test <acc>`.
* Extra metrics and joint shift (`analysis` exp111 / exp112):
  `RESULT <TREE> <SET> s<SEED> <bank> {"auc": .., "default": {"acc", "bal", "f1", "cnt_err"}, "kmeans2": {...}, "oracle_k": {...}}`. Here `default` is the threshold 0, `kmeans2` the per-model 2-means split and `cnt_err` the mean |predicted positives - k|.
* Diagnostic proxies (exp89 / exp93 / exp94): `<bank> {"acc", "pp_err", "slope_pp_err_per_log", "bins": [...]}`. Here `pp_err` = predicted minus true positives, and the bins are terciles along the axis. The last bin is the "most extreme third".
* Retrieval (exp91 / exp119): `<TREE> <prefix> <step> {"n", "top1", "top5", "chance", "own_cos", "other_cos", ...}`.

### Naming conventions

**Banks (training sets)** are named after `rootproxies/build_training_set.py` outputs:

| Name | Meaning |
|---|---|
| `real` | Model-J labelled training leaves only (about 700) |
| `realall+proxyN_<POOL>[_s<STEP>][_cal<mode>]` | all labelled leaves + the first N calibrated models of pool `<POOL>`, taken at checkpoint `<STEP>`. `_cal{none,mean,scale}` gives the calibration ablation; the default is full calibration (eq. calib). |
| `realall+proxyN` (no pool name) | the default pool of the tree (DINO: `DINO_new`, the matched plain 100-step proxies) |
| `realN`, `realNrsR` | N random labelled leaves (subset seed 0, or R = 1, 2 for independently drawn subsets) |
| `realN+proxyM_<POOL>` | N labelled leaves + a pool. The calibration statistics also come from the N leaves. |
| `proxyonlyN_<POOL>` | proxies only. The labelled leaves give only the label-free mean. |
| `realall+pseudo<SET><SEED>` | transductive self-training: the audited leaves with 2-means pseudo-labels (exp114) |

**Pools of the paper** (each a combination of the generation prefixes in `configs/`):

| Code | Meaning |
|---|---|
| SupViT `qC2400` | **main pool**: matched `SupViT_plain50`@200 ×1600 + mixed-k `SupViT_plainkmixL`@400 ×400 + mixed-fraction `SupViT_pfrmix`@200 ×400 |
| SupViT `qA1600`, `qB2000` | matched only, and matched + mixed-k |
| SupViT `qD2400` | count control: `qB2000` + 400 full-data mixed-k proxies (`plainkmix`@200) on the label sets of `pfrmix` |
| SupViT `qE2800` | `qC2400` + 400 proxies with a varied class imbalance (`pimmix`) |
| SupViT `plainkmixL_s400`, `pfrmix` | 400 mixed-k (plain, 400 steps) and 400 mixed-fraction proxies |
| SupViT `eqc840` | same compute: 840 full-length fixed-recipe leaves |
| SupViT `qE{baug,brand,maug,naug,raug,saug}*2400` | exp120: the mixed-fraction part replaced by b-direction / random / shrink variants (`tab:baug`) |
| SupViT `lpft15kmix`, `lpft15new`, `lpftkmixS`, `plainkmix_s{50,100,200}` | earlier LP-FT / plain recipes and lengths (`tab:selection`, `fig:length`) |
| SupViT `bA`, `bB`, `bC` | fixed-budget allocations (`tab:budget`) |
| SupViT `mj50`, `mjkmix` | proxies with Model-J-style random recipes (recipe imitation) |
| ResNet `rcombo800` | **main pool**: `ResNet_lpft5new`@117 ×400 (matched, LP-FT) + `ResNet_lfkmix`@350 ×400 (mixed-k, LP-FT) |
| ResNet `skB1600` (`skA1200`) | larger pool: 1200 (800) mixed-k |
| ResNet `eqh101` / `eqc80` | same compute with / without charging LP-FT head steps |
| MAE `mcombo1200` | **main pool**: `MAE_lpftnew`@100 ×800 (matched, LP-FT) + `MAE_lfkmix`@400 ×400 (mixed-k, LP-FT) |
| MAE `skC4000` (`skA`, `skB`) | larger pool: matched 800 + plain mixed-k `MAE_plkmix`@300 ×3200 (800, 1600) |
| MAE `eqh468` / `eqc360` | same compute with / without head steps |
| MAE `pcombo`, `frcombo` | matched + plain mixed-k, and that + mixed-fraction |
| DINO `dcombo2000` | **main pool**: `DINO_new`@100 ×1600 (matched, plain) + `DINO_pkmixL`@300 ×400 (mixed-k) |
| DINO `skC4800` (`skA`, `skB`) | larger pool: matched 1600 + mixed-k ×3200 (800, 1600) |
| DINO `eqc140` | same compute: 140 full-length leaves |
| DINO `fcombo`, `gcombo`, `hctl` | + mixed-fraction, + low-fraction, count control (`tab:frac_trees`) |
| DINO `mjfull50`, `mjfullkm` | full-length leaves with Model-J random recipes (`tab:mjeqc`) |
| DINO `stSkmix`, `stMkmix`, `corkmix`, `lnkmix`, `synkmix` | proxies started from the SupViT / MAE root, on corrupted images, with 30% label noise, and on generated images (`tab:robust`) |
| `*_r1*`, `*_r2*` | regenerated pools with new label sets and seeds (`tab:regen`) |

**Evaluation sets** (generated leaves, `<TREE>_<SET>`):

| Code | Paper name |
|---|---|
| `evalk` | k-shift (k ∈ {10,30,50,70,90}, one fixed Model-J recipe) |
| `mjk` | k-shift-MJ (random Model-J recipes) |
| `extk` | k-extreme (SupViT, k = 5 / 95) |
| `evfrA`, `evfrB`, `evfrC`, `evfrD`, `evfrE` | frac with f = 2%, 5%, 10%, 25%, 100% |
| `evimbA`, `evimbB` | imbalance with class-size ratio R = 10, 100 |
| `evsc` | superclass label sets (`tab:sc`) |
| `jointA` | joint shift (`tab:joint`) |
| `dgfr`, `dgimb` | diagnostic proxies varying the data fraction or the class imbalance. `_ref` = reference calibration. |
| `pvalk`, `pvalf` | held-out proxy validation sets (`tab:selection` text) |

**Probe seeds** are written `s1/s2/s3` in prefixes, `_seed2`/`_seed3` as a bank suffix (seed 1 has no suffix) and `_s1.._s3` in JSON names. **Probe families** carry the suffixes `_mvprobe` and `_probex`.

## Numbers without a released raw log

Values that are not in any released log:

* the proxies-alone numbers of `tab:shadow` for MAE and DINO (development runs exp8 / exp23);
* the proxy-loss column of `tab:lr`;
* `tab:e5`, which was printed to the console and is transcribed in `exp100_self_consistency_E5.txt`.

The leaf-equivalent columns of `tab:pools` follow from the design (`configs/`).

## Experiment index (raw/)

| Group | Experiments | Content |
|---|---|---|
| `count_collapse/` | exp44, 46, 51, 56, 67, 69, 86, 105, 106 | k-shift / k-shift-MJ / k-extreme leaves on all trees, labelled-only probes and first pools; exp67: seeds and MAE/DINO k-shift; exp69: ResNet; exp86: k-shift-MJ on DINO/MAE; exp105/106: per-k evaluation for Fig. 1 |
| `labelled_leaf_scaling/` | exp104, 107, 109, 113 | N labelled leaves with and without the main pool (Fig. 1a, Fig. 2, `tab:ncurve`, `tab:lown`) |
| `proxy_recipes_supvit/` | exp47, 49, 50, 57-65, 99 | SupViT recipe study: proxy-only probes, controls, combo, Model-J-style recipes, k range, calibration and LP-FT ablations, plain recipe and its length, matched pool size, LP-FT long, fixed budget, proxy learning rate |
| `coverage_and_shortcut/` | exp66, 66b, 70, 72, 73, 110 | data-fraction shift and mixed-fraction proxies (SupViT, DINO, MAE); exp110: `tab:coverage` with seeds 1-3 |
| `other_trees_scaling/` | exp68, 71, 74, 80, 85 | MAE full-length / plain mixed-k, mixed-k count scaling on DINO/MAE/ResNet, larger pools and their seeds |
| `equal_compute_and_cost/` | exp82, 88, 103 | DINO compute-matched and imbalance sets, same-compute full-length leaves, wall clock, regenerated pools, independent labelled subsets |
| `diagnostics/` | exp89, 93, 94, 98, 112 | diagnostic proxies (SupViT, DINO, MAE), 23-probe analysis, held-out proxy validation |
| `posthoc_metrics_joint/` | exp48, 108, 111, 114 | label-free post-hoc rules, balanced accuracy / F1 / AUC, joint shift, transductive self-training |
| `alternatives_and_robustness/` | exp75, 76, 87, 87b, 92, 95, 100, 101 | other probe families, weight-space augmentation, two-stage count estimator, random-recipe proxies; exp95: low-N, random-recipe full-length leaves, superclass sets; exp100/101: same compute with head steps, root/data requirements, lr terciles, self-consistency, DINO calibration |
| `theory_and_geometry/` | exp52-55, 90, 91, 115, 116, 119, 120 | task accuracy and trajectories, weight-space view, retrieval of leaves, first-order theory measurements, b-direction augmentation |
| `llm/` | exp40, 77, 78, 79, 81, 84, 102 | Qwen2-1.5B LoRA trees: ARC source tree (negative result), 20 Newsgroups class-subset trees at rank 4 and 16, per-matrix scan |
| `development/` | exp1-45 (subset) | early development runs (generators, matched proxies, retrieval, recipe search, pool sizes) before the final protocol; kept for completeness and for a few numbers in `tab:selection` / `tab:shadow` |
