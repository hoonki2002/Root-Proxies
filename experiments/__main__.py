"""Paper experiments, one command per experiment group. Each command runs the matching shell script in scripts/ (sequential; outputs
that already exist are skipped, so a command can be re-run after an interruption). Set RDSPROBE_DIR first (see README); RP_WORK, RP_DATA,
DEVICE and SEEDS are optional (scripts/common.sh).

  python -m experiments eval_sets      evaluation leaves: k-shift, k-shift-MJ, k-extreme, frac, imbalance, superclass, joint shift (Appendix B)
  python -m experiments main           main and larger proxy pools of every tree, probes on seeds 1-3 (Table 1, Figure 3, Appendix L)
  python -m experiments equal_compute  full-length leaves at the same compute, random-recipe leaves, learning-rate terciles (Table 1, Appendix J)
  python -m experiments coverage       coverage pools, data-fraction and imbalance shifts, superclass sets, joint shift (Figure 4, Table 2)
  python -m experiments ablations      fixed budget, proxy length, recipe selection, calibration, k range, proxy learning rate (Appendices C, D, T)
  python -m experiments low_n          fewer labelled leaves with and without proxies (Figures 1 and 3, Appendix F)
  python -m experiments diagnostics    diagnostic proxies and their correlation with shifted leaves (Section 5.4, Appendix K)
  python -m experiments theory         first-step, step-budget and stability proxies, theory measurements, trajectories (Figure 2, Appendices G, H)
  python -m experiments baug           shifting proxies along the measured data-fraction direction (Appendix I)
  python -m experiments alternatives   post-hoc rules, metrics, self-training, count estimator, augmentation, robustness, other probes (Section 5.5)
  python -m experiments llm            Qwen2-1.5B LoRA trees and the ARC source tree (Section 5.6, Appendices R, S)

Table 1 needs only `eval_sets` (k-shift and k-shift-MJ) and `main`."""
import os, subprocess, sys
from pathlib import Path

SCRIPTS = {"eval_sets": "01_eval_sets.sh", "main": "02_main_pools.sh", "equal_compute": "03_equal_compute.sh", "coverage": "04_coverage_shortcut.sh",
           "ablations": "05_budget_length_ablations.sh", "low_n": "06_low_n.sh", "diagnostics": "07_diagnostics.sh", "theory": "08_theory.sh",
           "baug": "09_bdirection_aug.sh", "alternatives": "10_alternatives.sh", "llm": "11_llm.sh"}

if len(sys.argv) != 2 or sys.argv[1] not in SCRIPTS:
    print(__doc__); sys.exit(0 if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help") else 1)
script = Path(__file__).resolve().parents[1] / "scripts" / SCRIPTS[sys.argv[1]]
sys.exit(subprocess.call(["bash", str(script)], env=os.environ.copy()))
