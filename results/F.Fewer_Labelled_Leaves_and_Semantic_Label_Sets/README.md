# Appendix F: Fewer Labelled Leaves and Semantic Label Sets

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 14: accuracy vs. number of labelled leaves | [`tab_ncurve.csv`](tab_ncurve.csv) | `scripts/06_low_n.sh` | `../raw/labelled_leaf_scaling/exp104/`, `exp113/` (+ training logs), `../0.Main_Text/fig1_limits/` |
| Table 15: fewer labelled leaves plus the main pool | [`tab_lown.csv`](tab_lown.csv) | `scripts/06_low_n.sh` | `../raw/labelled_leaf_scaling/exp107/`, `exp109/` (`exp109_summary.txt`/`.json`, `exp109_lowN_eval.log`); further subsets: `../raw/equal_compute_and_cost/exp103` |
| Table 16: semantic (superclass) label sets | [`tab_sc.csv`](tab_sc.csv) | `scripts/04_coverage_shortcut.sh` | `../raw/alternatives_and_robustness/exp95` (`evsc` lines) |
