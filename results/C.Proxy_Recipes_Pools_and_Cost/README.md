# Appendix C: Proxy Recipes, Pools and Cost

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 3: proxy recipes | [`tab_recipes.csv`](tab_recipes.csv) | `scripts/02_main_pools.sh`; `configs/` | design choices (see `configs/`); leaf-equivalent arithmetic only |
| Table 4: pools and cost | [`tab_pools.csv`](tab_pools.csv) | `scripts/02_main_pools.sh`; `configs/` | design choices (see `configs/`); leaf-equivalent arithmetic only |
| Table 5: wall clock | [`tab_walltime.csv`](tab_walltime.csv) | `scripts/10_alternatives.sh` (`RUN_BENCH=1`) | `../raw/equal_compute_and_cost/exp103_log_extract.txt` (sections `bench.log`, `bench_results.log`) |
| Table 6: recipe selection without test data | [`tab_selection.csv`](tab_selection.csv) | `scripts/05_budget_length_ablations.sh` (validation accuracy in the training logs; held-out proxy validation via `analysis/extra_metrics.py`) | `VALIDATION` / `SAVED` lines in `../raw/proxy_recipes_supvit/exp60`, `exp61`, `exp62`, `exp63`, `exp64`, `../raw/other_trees_scaling/exp71`, `exp74`, `../raw/count_collapse/exp67`, `exp69`, and `../raw/development/exp15`, `exp18`, `exp29`, `exp30` (early pool sizes); held-out proxy validation in `../raw/diagnostics/exp112_log_extract.txt` |
| Table 7: standard shadow-model practice | [`tab_shadow.csv`](tab_shadow.csv) | `scripts/10_alternatives.sh` (proxies only); other rows from `tab:main`, `tab:budget`, `tab:mjeqc` | proxies-alone row: `../raw/proxy_recipes_supvit/exp47` (proxy-only probes) and `../raw/development/exp8`, `exp23` (values from the experiment notebook; the official runner kept test accuracies outside the logs) |
| Figure 5: proxy length | [`fig5_length/`](fig5_length/) | `scripts/05_budget_length_ablations.sh`; `figures/fig5_length.py` | `fig5_length/`; `../raw/proxy_recipes_supvit/exp49`, `exp60`, `exp61` |
| Table 8: fixed compute, SupViT | [`tab_budget.csv`](tab_budget.csv) | `scripts/05_budget_length_ablations.sh` | `../raw/proxy_recipes_supvit/exp65_log_extract.txt` |
