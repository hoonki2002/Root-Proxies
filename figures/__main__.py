"""Draw every figure of the paper from the released measurements in results/ (no GPU, no model weights).

  python -m figures            all six figures
  python -m figures 2 4        only Figures 2 and 4

PDF and PNG go to figures/out/ (or $FIG_OUT); the data are read from results/ (or $RP_RESULTS)."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = {1: "fig1_limits.py", 2: "fig2_theory.py", 3: "fig3_ncurve.py", 4: "fig4_coverage.py", 5: "fig5_length.py", 6: "fig6_wspace.py"}
if any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(__doc__); sys.exit(0)
for n in [int(a) for a in sys.argv[1:]] or FIGS:
    print(f"Figure {n}: {FIGS[n]}", flush=True)
    subprocess.run([sys.executable, str(HERE / FIGS[n])], check=True)
