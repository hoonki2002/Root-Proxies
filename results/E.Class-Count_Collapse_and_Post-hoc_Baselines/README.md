# Appendix E: Class-Count Collapse and Post-hoc Baselines

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 10: count collapse per k | [`tab_collapse.csv`](tab_collapse.csv) | `scripts/01_eval_sets.sh` + labelled-only probes of `scripts/02_main_pools.sh` | `../raw/count_collapse/exp105/` (`exp105_realeval.json`, `.log`); ResNet k-shift-MJ: `../raw/count_collapse/exp106` |
| Table 11: post-hoc decision rules | [`tab_posthoc.csv`](tab_posthoc.csv) | `scripts/10_alternatives.sh` (`analysis/posthoc_thresholds.py`) | `../raw/posthoc_metrics_joint/exp108/` (summary + per tree/set/seed JSON) |
| Table 12: transductive self-training | [`tab_transductive.csv`](tab_transductive.csv) | `scripts/10_alternatives.sh` (`analysis/transductive_pseudo_labels.py`, `extra_metrics.py`) | `../raw/posthoc_metrics_joint/exp114/`, `exp114_log_extract.txt`, `exp111/*_pseudo.json` |
| Table 13: other metrics | [`tab_metrics.csv`](tab_metrics.csv) | `scripts/10_alternatives.sh` (`analysis/extra_metrics.py`) | `../raw/posthoc_metrics_joint/exp111/<TREE>_{evalk,mjk}_s{1,2,3}.json`, `exp111/exp111_results.log` |
