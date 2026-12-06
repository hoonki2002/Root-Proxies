# Appendix L: Per-Tree Results

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 26: k-shift per k, other trees | [`tab_trees.csv`](tab_trees.csv) | `scripts/02_main_pools.sh`, `scripts/05_budget_length_ablations.sh` | `../raw/count_collapse/exp67`, `exp69`, `../raw/other_trees_scaling/exp71`, `exp74`, `exp80` |
| Table 27: data fraction, DINO and MAE | [`tab_frac_trees.csv`](tab_frac_trees.csv) | `scripts/04_coverage_shortcut.sh` | `../raw/coverage_and_shortcut/exp70`, `exp72`, `exp73` |
| Table 28: fixed compute, DINO | [`tab_budget_dino.csv`](tab_budget_dino.csv) | `scripts/03_equal_compute.sh` | `../raw/equal_compute_and_cost/exp82` (`DINO_fullkmix` banks), `../raw/other_trees_scaling/exp74` |
| Table 29: number of mixed-k proxies | [`tab_scaling.csv`](tab_scaling.csv) | `scripts/05_budget_length_ablations.sh` | `../raw/other_trees_scaling/exp74`, `exp80` |
| Table 30: class imbalance | [`tab_imb.csv`](tab_imb.csv) | `scripts/04_coverage_shortcut.sh` | `../raw/equal_compute_and_cost/exp82` (`evimbA`/`evimbB`), `../raw/diagnostics/exp89` (`qE2800`) |
