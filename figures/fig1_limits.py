"""Figure 1 (Sec. 3): a probe inherits the amount and the distribution of its zoo's metadata. SupViT, R-DSProbe trained on real labelled
leaves only, mean of probe seeds 1-3 (all four trees: Figure 3 grey curves and tab:collapse).
(a) Model-J test accuracy vs number of labelled training leaves: N = 100/200/400/all from results/0.Main_Text/fig1_limits/ncurve_labelled_only.json and
    N = 50/150/300/550 from results/0.Main_Text/fig1_limits/ncurve_labelled_only_dense.json (nested seed-0 subsets, same protocol).
(b) Membership accuracy vs true class count k (k-shift-MJ, results/0.Main_Text/fig1_limits/kshift_labelled_only_per_k.json) with the trivial predictor max(k,100-k)
    and oracle-k accuracy (top-k_i scores positive = ranking only).
(c) Predicted positives vs true k; dashed = ideal.
Style: STIX serif 6.5pt, thin axes (Any-Rate). Real-only probe in neutral grey; 'ours' (proxies) is cardinal red #8C1515 elsewhere.
Usage: python figures/fig1_limits.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
from pathlib import Path
RES = Path(os.environ.get("RP_RESULTS", Path(__file__).resolve().parents[1] / "results"))  # released measured results
OUTDIR = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out")); OUTDIR.mkdir(parents=True, exist_ok=True)
T = "SupViT"; NALL = 694
NC = json.load(open(RES / "0.Main_Text/fig1_limits/ncurve_labelled_only.json")); ND = json.load(open(RES / "0.Main_Text/fig1_limits/ncurve_labelled_only_dense.json"))
KS = json.load(open(RES / "0.Main_Text/fig1_limits/kshift_labelled_only_per_k.json")); K = [10, 30, 50, 70, 90]
pts = {int(n): np.mean(NC[T][n]["seeds"]) for n in ("100", "200", "400")} | {int(n): np.mean(v["seeds"]) for n, v in ND[T].items()}
pts[NALL] = np.mean(NC[T]["all"]["seeds"]); XN = sorted(pts)

plt.rcParams.update({"font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                     "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.unicode_minus": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
C, REF, REFT, GRID, BAND = "#4D4D4D", "0.55", "0.35", "#E6E8EA", "#F1F2F3"
m = lambda k, f: np.mean(KS[T]["mjk"][f"k{k}"][f])

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 1.75))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.87, wspace=0.3)

a1.plot(XN, [pts[n] for n in XN], color=C, lw=1.0, marker="s", ms=3.2, zorder=3)
a1.set_xscale("log"); a1.set_xticks([50, 100, 200, 400, NALL]); a1.set_xticklabels(["50", "100", "200", "400", "all"]); a1.minorticks_off()
a1.set_xlim(44, 760); a1.set_ylim(50, 100)
a1.set_xlabel("labelled training leaves"); a1.set_ylabel("Model-J test accuracy (%)")
a1.set_title("(a) amount of metadata", fontsize=7.5, loc="left")

a2.axvspan(46, 54, color=BAND, lw=0, zorder=0)
a2.plot(K, [max(k, 100 - k) for k in K], color=REF, lw=0.7, ls="--", zorder=2)
a2.text(61, 52.5, "trivial", fontsize=5.8, ha="left", color=REFT)
a2.plot(K, [m(k, "acc") for k in K], color=C, lw=1.0, marker="s", ms=3.4, zorder=3, label="probe")
a2.plot(K, [m(k, "oracle_k_acc") for k in K], color=C, lw=0.8, ls=":", marker="o", ms=2.6, mfc="white", zorder=3, label="oracle-$k$")
a2.set_xticks(K); a2.set_xlim(5, 95); a2.set_ylim(50, 100)
a2.set_xlabel("true class count $k$"); a2.set_ylabel("membership accuracy (%)")
a2.set_title("(b) accuracy on k-shift-MJ", fontsize=7.5, loc="left")
a2.legend(loc="lower left", fontsize=5.6, frameon=False, handlelength=2.0, borderaxespad=0.3)

a3.axvspan(46, 54, color=BAND, lw=0, zorder=0)
a3.plot([5, 95], [5, 95], color=REF, lw=0.7, ls="--", zorder=2)
a3.text(84, 86, "ideal", fontsize=5.8, ha="right", va="bottom", color=REFT)
a3.text(50, 7, "Model-J", fontsize=5.8, ha="center", va="bottom", color=REFT)
a3.plot(K, [m(k, "pred_pos") for k in K], color=C, lw=1.0, marker="s", ms=3.4, zorder=3)
a3.set_xticks(K); a3.set_yticks(K); a3.set_xlim(5, 95); a3.set_ylim(5, 95)
a3.set_xlabel("true class count $k$"); a3.set_ylabel("predicted positives")
a3.set_title("(c) predicted positives on k-shift-MJ", fontsize=7.5, loc="left")

for a in (a1, a2, a3):
    [a.spines[s].set_visible(False) for s in ("top", "right")]
    a.grid(True, axis="y", color=GRID, lw=0.4); a.set_axisbelow(True)
out = str(OUTDIR / "fig1_limits")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
print("saved", out + ".pdf", {n: round(pts[n], 2) for n in XN})
