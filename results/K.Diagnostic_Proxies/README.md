# Appendix K: Diagnostic Proxies for Unseen Axes

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 23: diagnostic proxies | [`tab_diag.csv`](tab_diag.csv) | `scripts/07_diagnostics.sh` (`analysis/diagnostic_bias.py`) | `../raw/diagnostics/exp89/`, `exp89_log_extract.txt` (SupViT), `exp93_log_extract.txt` (DINO), `exp94_log_extract.txt` (MAE): `diag_*` sections = diagnostic bias, `eval_evfrA` / `eval_evimbB` = shifted leaves |
| Table 24: 23 SupViT probes | [`tab_diag23.csv`](tab_diag23.csv) | `scripts/07_diagnostics.sh` (`scripts/helpers/diagnostic_correlation.py`) | `../raw/diagnostics/exp98/` (`SupViT_SupViT_{dgfr,dgimb}[_ref].json`, `within_cluster_stats.json`) |
| Table 25: within probe groups | [`tab_diagwithin.csv`](tab_diagwithin.csv) | `scripts/07_diagnostics.sh` (`scripts/helpers/diagnostic_correlation.py`) | `../raw/diagnostics/exp98/` (`SupViT_SupViT_{dgfr,dgimb}[_ref].json`, `within_cluster_stats.json`) |
