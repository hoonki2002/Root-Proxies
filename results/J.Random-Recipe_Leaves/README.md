# Appendix J: Random-Recipe Leaves and the Learning-Rate Residual

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 21: random recipes at equal compute | [`tab_mjeqc.csv`](tab_mjeqc.csv) | `scripts/03_equal_compute.sh` | `../raw/alternatives_and_robustness/exp95` (`mjfull50`/`mjfullkm` banks), `../raw/alternatives_and_robustness/exp92` (`mjkmix`), `../raw/equal_compute_and_cost/exp88` (fixed-recipe rows) |
| Table 22: learning-rate terciles | [`tab_e4.csv`](tab_e4.csv) | `scripts/03_equal_compute.sh` (`analysis/lr_tercile.py`) | `../raw/alternatives_and_robustness/exp100/e4_{DINO,MAE,MAE_main,DINO_mjeqc,MAE_mjeqc}.json` |
