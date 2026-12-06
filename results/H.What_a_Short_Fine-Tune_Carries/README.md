# Appendix H: What a Short Fine-Tune Carries

Numbers as printed in the paper (CSV) or the data plotted (figure folders), the command that produces them, and the measured outputs in [`../raw/`](../raw/).

| Paper item | Numbers | Produced by | Raw source |
|---|---|---|---|
| Table 19: proxies vs. full-length leaves along the trajectory | [`tab_traj.csv`](tab_traj.csv) | `scripts/08_theory.sh` (`analysis/trajectory.py`) | `../raw/theory_and_geometry/exp52_log_extract.txt`, `exp55_log_extract.txt` (task accuracy per model), `exp54/traj*.json` |
| Figure 6: weight-space view | [`fig6_wspace/`](fig6_wspace/) | `scripts/08_theory.sh` (`analysis/weightspace_view.py`); `figures/fig6_wspace.py` | `fig6_wspace/`, `../raw/theory_and_geometry/exp53/` |
| Retrieval of Model-J leaves (text) | text only |  | `../raw/theory_and_geometry/exp90/realret_*.json`, `exp91_log_extract.txt` |
