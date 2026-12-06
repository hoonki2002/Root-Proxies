# Appendix T: Requirements and a Label-Free Recipe Check

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 38: what proxies need | [`tab_robust.csv`](tab_robust.csv) | `scripts/10_alternatives.sh` (`analysis/generate_class_name_images.py` for generated images) | `../raw/alternatives_and_robustness/exp100` (seed 1), `exp101_log_extract.txt` (seeds 2-3) |
| Table 39: label-free self-consistency check | [`tab_e5.csv`](tab_e5.csv) | `scripts/08_theory.sh` (`analysis/self_consistency.py`) | `../raw/alternatives_and_robustness/exp100_self_consistency_E5.txt` (console output, transcribed) |
| Table 40: proxy learning rate | [`tab_lr.csv`](tab_lr.csv) | `scripts/05_budget_length_ablations.sh` (`scripts/helpers/proxy_final_loss.py`) | `../raw/proxy_recipes_supvit/exp99/`, `exp99_log_extract.txt` (probe columns). The proxy-loss column is the mean final training loss stored in the model records, which are not released. |
