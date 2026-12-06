"""Figure 5 (Appendix C): proxy length and recipe vs probe accuracy (SupViT, seed 1, all labelled leaves + 400 mixed-k proxies).
Numbers hard-coded from results/C.Proxy_Recipes_Pools_and_Cost/fig5_length/fig_length_data.json (RESULT lines in results/raw/proxy_recipes_supvit/). x = backbone update steps per proxy (Model-J leaf = 666); LP-FT adds
200 head-only steps. Same style as Figures 1-3 (figstyle.py)."""
import matplotlib.pyplot as plt
from figstyle import GREY, CARD, POPPY, REF, REFT, finish

LP = {"x": [25, 50, 100], "evalk": [93.18, 94.88, 96.24], "mjk": [91.99, 93.67, 95.46], "mj": [95.43, 95.88, 96.67]}
PL = {"x": [50, 100, 200, 300, 400], "evalk": [71.40, 96.35, 97.41, 97.45, 97.71], "mjk": [75.25, 94.78, 96.94, 97.30, 97.75],
      "mj": [95.53, 96.61, 97.47, 97.83, 98.02]}
FULL = {"x": 666, "evalk": 97.6, "mjk": 97.55, "mj": 97.81}
REAL = {"evalk": 82.2, "mjk": 84.45, "mj": 96.18}
COMBO = {"x": 200, "evalk": 98.48, "mjk": 97.49, "mj": 98.46}
STY = {"pl": dict(color=CARD, marker="o", ms=3.2, lw=1.1, label="plain mixed-$k$ proxies"),
       "lp": dict(color=POPPY, marker="D", ms=2.8, lw=1.0, label="LP-FT mixed-$k$ proxies (+200 head steps)"),
       "full": dict(color=GREY, marker="s", ms=3.6, lw=0, label="full-length mixed-$k$ leaves (666 steps)"),
       "combo": dict(color=CARD, marker="*", ms=6, lw=0, mfc="white", label="plain matched + mixed-$k$ (800)")}
panels = [("evalk", "(a) k-shift (one recipe)", "mean accuracy over $k$ (%)", (90, 99.5)),
          ("mjk", "(b) k-shift-MJ", "mean accuracy over $k$ (%)", (90, 99.5)),
          ("mj", "(c) Model-J test", "membership accuracy (%)", (95, 99))]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.9))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.80, wspace=0.3)
for a, (key, title, ylab, (lo, hi)) in zip(ax, panels):
    a.plot(LP["x"], LP[key], zorder=3, **STY["lp"])
    px = [x for x, y in zip(PL["x"], PL[key]) if y >= lo]; py = [y for y in PL[key] if y >= lo]
    a.plot(px, py, zorder=3, **STY["pl"])
    for x, y in zip(PL["x"], PL[key]):
        if y < lo:
            a.annotate(f"plain 50: {y:.1f}", (x, lo), xytext=(x + 25, lo + 0.9), fontsize=5.8, color=REFT,
                       arrowprops=dict(arrowstyle="-|>", color=REFT, lw=0.5, mutation_scale=5))
    a.plot([FULL["x"]], [FULL[key]], zorder=4, **STY["full"])
    a.plot([COMBO["x"]], [COMBO[key]], zorder=5, **STY["combo"])
    if REAL[key] >= lo:
        a.axhline(REAL[key], color=REF, lw=0.7, ls="--", zorder=2)
        a.text(660, REAL[key] + 0.08, f"no proxies {REAL[key]:.1f}", ha="right", va="bottom", fontsize=5.8, color=REFT)
    else:
        a.text(660, lo + 0.2, f"no proxies: {REAL[key]:.1f} (below)", ha="right", va="bottom", fontsize=5.8, color=REFT)
    a.set_xlim(0, 700); a.set_ylim(lo, hi); a.set_xticks([0, 100, 200, 300, 400, 666])
    a.set_xlabel("backbone steps per labelled model"); a.set_ylabel(ylab); a.set_title(title, fontsize=7.5, loc="left")
H = [plt.Line2D([], [], **STY[c]) for c in ("pl", "lp", "full", "combo")]
fig.legend(handles=H, loc="upper center", ncol=4, fontsize=6, frameon=False, handlelength=2.4, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
finish(ax)
import os
from pathlib import Path
RES = Path(os.environ.get("RP_RESULTS", Path(__file__).resolve().parents[1] / "results"))  # released measured results
OUTDIR = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out")); OUTDIR.mkdir(parents=True, exist_ok=True)
out = str(OUTDIR / "fig5_length")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250); print("saved", out)
