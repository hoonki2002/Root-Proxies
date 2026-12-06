"""Figure 6 (Appendix H): weight-space view of SupViT L53 (data: results/H.What_a_Short_Fine-Tune_Carries/fig6_wspace/wspace_supvit.json, written by analysis/weightspace_view.py).
(a) direction PCA of Model-J leaves, coloured by learning rate (PC1 = learning rate).
(b) k-shift-MJ leaves by class count in the same PCA.
(c) class-count axis (direction only) fitted on half of the k-shift-MJ leaves; the other half by k, mixed-k proxies, Model-J slice.
Same style as the other figures (figstyle.py). Usage: python figures/fig6_wspace.py [wspace json]"""
import json, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from figstyle import GREY, CARD, POPPY, REF, REFT, LIGHT, BAND, finish

import os
from pathlib import Path
RES = Path(os.environ.get("RP_RESULTS", Path(__file__).resolve().parents[1] / "results"))  # released measured results
OUTDIR = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out")); OUTDIR.mkdir(parents=True, exist_ok=True)
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else RES / "H.What_a_Short_Fine-Tune_Carries/fig6_wspace/wspace_supvit.json"))
KS = [10, 30, 50, 70, 90]
KCOL = dict(zip(KS, ["#D9B8B8", "#C08080", "#A64545", "#8C1515", "#4F0B0B"]))       # sequential Cardinal, light -> dark in k
LRS = [3e-5, 5e-5, 7e-5, 9e-5, 1e-4, 3e-4, 5e-4]
LRC = ["#E5E6E8", "#CDD0D3", "#B3B7BB", "#999EA3", "#7E848A", "#5E6469", "#3B3F43"]  # sequential grey, light -> dark in lr
D = d["dir"]; ev = D["explained"]
MJ = np.array(D["modelj_train"] + D["modelj_test"]); lr = np.array([m["lr"] for m in d["meta_train"] + d["meta_test"]])
E = np.array(D["mjk"]); kE = np.array(d["mjk_k"])
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.0))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.78, wspace=0.32)
a, b, c = ax
for v, col in zip(LRS, LRC):
    m = np.isclose(lr, v); a.scatter(*MJ[m].T, s=3, color=col, lw=0, zorder=2)
a.set_title("(a) Model-J leaves by learning rate", fontsize=7.5, loc="left")
b.scatter(*MJ.T, s=2.5, color=LIGHT, lw=0, zorder=1)
for k in KS:
    m = kE == k; b.scatter(*E[m].T, s=4, color=KCOL[k], lw=0, zorder=3)
b.set_title("(b) k-shift-MJ leaves by class count", fontsize=7.5, loc="left")
for a_ in (a, b):
    a_.set_xlabel(f"PC1 ({100 * ev[0]:.1f}%), learning rate"); a_.set_ylabel(f"PC2 ({100 * ev[1]:.1f}%)")
A = d["axis_dir"]
mj = np.array(A["modelj_train"]); h = np.array(A["mjk_hold"]); hk = np.array(A["mjk_hold_k"])
px = np.array(A["proxy"]); pk = np.array(A["proxy_k"])
c.scatter(pk, px, s=2.5, color=POPPY, alpha=0.5, lw=0, zorder=2)
rng = np.random.default_rng(0)
for k in KS:
    v = h[hk == k]; c.scatter(k + rng.uniform(-2.2, 2.2, len(v)), v, s=4, color=KCOL[k], lw=0, zorder=3)
    c.plot([k - 4, k + 4], [v.mean()] * 2, color=GREY, lw=1.1, zorder=4)
q = np.percentile(mj, [5, 50, 95])
c.fill_between([46, 54], q[0], q[2], color=BAND, lw=0, zorder=1); c.plot([46, 54], [q[1]] * 2, color=REF, lw=1.0, zorder=1)
c.text(50, q[0] - 0.008, "Model-J", fontsize=5.8, color=REFT, va="top", ha="center")
r_e = np.corrcoef(h, hk)[0, 1]; r_p = np.corrcoef(px, pk)[0, 1]
c.text(0.02, 0.97, f"other half: $r={r_e:.2f}$\nproxies: $r={r_p:.2f}$", transform=c.transAxes, va="top", fontsize=5.8, color=REFT)
c.set_xticks(KS); c.set_xlim(0, 100); c.set_xlabel("true class count $k$"); c.set_ylabel("projection on class-count axis")
c.set_title("(c) class-count axis", fontsize=7.5, loc="left")
H = [plt.Line2D([], [], ls="", marker="o", ms=3, color=LRC[1], label="Model-J, lr $3\\cdot10^{-5}$"),
     plt.Line2D([], [], ls="", marker="o", ms=3, color=LRC[-1], label="Model-J, lr $5\\cdot10^{-4}$")] + \
    [plt.Line2D([], [], ls="", marker="o", ms=3, color=KCOL[k], label=f"$k={k}$") for k in KS] + \
    [plt.Line2D([], [], ls="", marker="o", ms=3, color=POPPY, label="mixed-$k$ proxies")]
fig.legend(handles=H, loc="upper center", ncol=8, fontsize=6, frameon=False, handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
finish(ax, ygrid=False)
out = str(OUTDIR / "fig6_wspace")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250); print("saved", out)
