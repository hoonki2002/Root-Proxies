"""Figure 3 (Sec. 5.2): labelled-leaf scaling with and without the main proxy pool of tab:main.
Model-J test accuracy vs number of labelled training leaves, R-DSProbe, mean of probe seeds 1-3, one panel per tree.
real only: results/0.Main_Text/fig3_ncurve/ncurve_labelled_only.json (= Figure 1(a)); + proxies: results/0.Main_Text/fig3_ncurve/ncurve_with_main_pool.json ('all' = tab:main row).
Dotted line: real-only probe trained on all labelled leaves.
Style = fig1_limits.py (Any-Rate): real-only in the tree-neutral grey, proxy-augmented (ours) in cardinal red #8C1515.
Usage: python fig_ncurve.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
from pathlib import Path
RES = Path(os.environ.get("RP_RESULTS", Path(__file__).resolve().parents[1] / "results"))  # released measured results
OUTDIR = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out")); OUTDIR.mkdir(parents=True, exist_ok=True)
R = json.load(open(RES / "0.Main_Text/fig3_ncurve/ncurve_labelled_only.json"))
P = json.load(open(RES / "0.Main_Text/fig3_ncurve/ncurve_with_main_pool.json"))
NS, XALL, TREES = ["100", "200", "400", "all"], [100, 200, 400, 700], ["ResNet", "SupViT", "MAE", "DINO"]

plt.rcParams.update({"font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                     "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.unicode_minus": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
GREY, BLUE, REF, REFT, GRID = "#4D4D4D", "#8C1515", "0.55", "0.35", "#E6E8EA"

fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.75))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.86, wspace=0.3)
for i, (ax, T) in enumerate(zip(axs, TREES)):
    r = [np.mean(R[T][n]["seeds"]) for n in NS]
    p = [np.mean(P[T][n]["seeds"]) for n in NS]
    ax.axhline(r[-1], color=REF, lw=0.7, ls=":", zorder=1, label="no proxies, all leaves")
    ax.plot(XALL, r, color=GREY, lw=1.0, marker="s", ms=3.4, zorder=3, label="no proxies")
    ax.plot(XALL, p, color=BLUE, lw=1.0, marker="o", ms=3.4, zorder=3, label="+ proxies")
    lo = 10 * np.floor(min(r) / 10 - 0.25)
    ax.set_ylim(lo, 100); ax.set_yticks(np.arange(lo, 101, 10))
    ax.set_xscale("log"); ax.set_xticks(XALL); ax.set_xticklabels(NS); ax.minorticks_off(); ax.set_xlim(88, 790)
    ax.set_title(f"({'abcd'[i]}) {T}", fontsize=7.5, loc="left")
    ax.set_xlabel("labelled training leaves")
    [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.grid(True, axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
axs[0].set_ylabel("Model-J test accuracy (%)")
axs[0].legend(loc="lower right", fontsize=5.8, frameon=False, handlelength=2.0)
out = str(OUTDIR / "fig3_ncurve")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
print("saved", out + ".pdf")
