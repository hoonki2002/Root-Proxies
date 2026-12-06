"""Figure 2 (Sec. 4.2): measured predictions of Proposition 4.1 (first-step retrieval, step budget and the DINO
stability runs; results/0.Main_Text/fig2_theory/fig_theory_data.json, results/raw/theory_and_geometry). Same style as the other figures (figstyle.py)."""
import matplotlib.pyplot as plt
import numpy as np
from figstyle import TREE, REF, REFT, GREY, CARD, finish
MK = {t: TREE[t]["marker"] for t in TREE}

STEPS = [1, 2, 5, 10, 20]
ALIGNED = {"SupViT": [12.8, 27.8, 57.3, 81.8, 94.0], "MAE": [8.0, 16.3, 32.5, 52.8, 67.8],
           "DINO": [2.0, 3.0, 15.0, 39.0, 64.8], "ResNet": [51.3, 66.3, 81.8, 87.5, 92.8]}
RANDOM = {"SupViT": [0.5, 0.0, 0.5, 1.3, 6.8], "MAE": [0.8, 0.8, 1.5, 1.3, 1.5],
          "DINO": [0.8, 0.8, 0.3, 0.5, 1.3], "ResNet": [0.3, 0.5, 1.0, 2.3, 9.0]}
# (b) equal step budget tau, rate as a multiple of the base rate
EQ = [("SupViT", 50, [0.5, 1, 2, 4], [84, 73, 50, 25]), ("SupViT", 100, [0.5, 1, 2, 4], [100, 99, 96, 83]),
      ("MAE", 100, [0.5, 1, 2, 4], [79, 79, 78, 67]), ("DINO", 50, [0.5, 1, 2], [74, 60, 0])]
# (c) best retrieval over the budgets run at each rate
BEST = {"SupViT": ([0.5, 1, 2, 4, 8, 16], [100, 100, 100, 100, 99, 1]),
        "MAE": ([0.5, 1, 2, 4, 8], [79, 79, 78, 83, 71]),
        "DINO": ([0.5, 1, 1.25, 1.5, 2, 4, 8], [76, 74, 68, 48, 0, 0, 2])}

fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 1.95))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.86, wspace=0.3)
# (a) mean over the four trees, band: range over trees
for D, col, ls, lab in ((ALIGNED, CARD, "-", "head aligned"), (RANDOM, GREY, (0, (3, 2)), "random head")):
    M = np.array([D[t] for t in TREE]); a.fill_between(STEPS, M.min(0), M.max(0), color=col, alpha=0.12, lw=0, zorder=1)
    a.plot(STEPS, M.mean(0), color=col, ls=ls, marker="o", ms=3.0, lw=1.1, mfc=col if ls == "-" else "white", zorder=3)
a.text(1.05, 64, "head aligned", fontsize=5.8, color=CARD); a.text(20, 13, "random head", fontsize=5.8, color=GREY, ha="right")
a.axhline(0.5, color=REF, lw=0.6, ls=":", zorder=1)
a.set_xscale("log"); a.set_xticks(STEPS); a.set_xticklabels([str(s) for s in STEPS]); a.minorticks_off()
a.set_ylim(-3, 100); a.set_xlabel("AdamW steps on the root"); a.set_ylabel("top-1 retrieval (%)")
a.set_title("(a) label component from the first steps", fontsize=7.5, loc="left")
# (b) equal budget: one colour, tree by marker and direct label
for t, tau, xs, ys in EQ:
    b.plot(xs, ys, color=CARD, marker=MK[t], ms=3.0, lw=1.0, ls=(0, (3, 2)) if (t == "SupViT" and tau == 50) else "-", mfc="white" if (t == "SupViT" and tau == 50) else CARD)
    b.text(xs[-1] * 1.12, ys[-1], f"{t}, $\\tau$={tau}", fontsize=5.6, color=REFT, va="center")
b.set_xscale("log", base=2); b.set_xticks([0.5, 1, 2, 4]); b.set_xticklabels(["0.5", "1", "2", "4"]); b.minorticks_off()
b.set_xlim(0.42, 9); b.set_ylim(-3, 105); b.set_xlabel("learning rate (multiple of base rate)"); b.set_ylabel("top-1 retrieval (%)")
b.set_title("(b) equal budget: smaller rates are better", fontsize=7.5, loc="left")
# (c) stability limit per tree
LAB = {"SupViT": (2.8, 90, "SupViT", "center"), "MAE": (8, 62, "MAE", "center"), "DINO": (2, 10, "DINO", "left")}
for t, (xs, ys) in BEST.items():
    c.plot(xs, ys, color=CARD, marker=MK[t], ms=3.0, lw=1.0)
    x, y, lab, ha = LAB[t]; c.text(x * (0.9 if ha == "right" else 1.08 if ha == "left" else 1), y, lab, fontsize=5.6, color=REFT, ha=ha)
c.set_xscale("log", base=2); c.set_xticks([0.5, 1, 2, 4, 8, 16]); c.set_xticklabels(["0.5", "1", "2", "4", "8", "16"]); c.minorticks_off()
c.set_ylim(-3, 105); c.set_xlabel("learning rate (multiple of base rate)"); c.set_ylabel("best retrieval over budgets (%)")
c.set_title("(c) stability limit", fontsize=7.5, loc="left")
finish((a, b, c))
import os
from pathlib import Path
RES = Path(os.environ.get("RP_RESULTS", Path(__file__).resolve().parents[1] / "results"))  # released measured results
OUTDIR = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out")); OUTDIR.mkdir(parents=True, exist_ok=True)
out = str(OUTDIR / "fig2_theory")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250); print("saved", out)
