"""Figure 4 (Sec. 5.3): designing the label distribution fixes the count and can break another axis. SupViT, R-DSProbe, mean of probe seeds 1-3
(results/0.Main_Text/fig4_coverage/coverage_supvit_seeds123_results.txt). Mirrors Figure 1(b,c): real-only probe in grey; probes with proxies in cardinal red #8C1515.
(a) k-shift-MJ accuracy vs true k: real only / + matched proxies (k=50 only) / + main pool (matched + mixed-k + mixed-fraction).
(b) predicted positives vs true k, same probes.
(c) data-size shortcut: predicted positives on k=50 leaves trained on 2-100% of the images (true count 50): real only /
    + matched & mixed-k (count covered, data amount not) / + mixed-fraction (both covered).
Usage: python figures/fig4_coverage.py"""
import json, re, collections, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
from pathlib import Path
RES = Path(os.environ.get("RP_RESULTS", Path(__file__).resolve().parents[1] / "results"))  # released measured results
OUTDIR = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out")); OUTDIR.mkdir(parents=True, exist_ok=True)
D = collections.defaultdict(list)
for l in open(RES / "0.Main_Text/fig4_coverage/coverage_supvit_seeds123_results.txt"):
    m = re.match(r"EVAL SupViT (\S+) s(\d) RESULT (\S+) (\{.*)", l)
    if m: D[(m.group(1), re.sub(r"_seed\d$", "", m.group(3)))].append(json.loads(m.group(4)))
REAL, MAT, MK, MAIN = "real", "realall+proxy1600_SupViT_qA1600", "realall+proxy2000_SupViT_qB2000", "realall+proxy2400_SupViT_qC2400"
K = [10, 30, 50, 70, 90]; FR = [("evfrA", 2), ("evfrB", 5), ("evfrC", 10), ("evfrD", 25), ("evfrE", 100)]
kv = lambda c, k, f: st.mean(r[f"k{k}"][f] for r in D[("mjk", c)])
fv = lambda c, S, f: st.mean(st.mean(v[f] for v in r.values() if isinstance(v, dict) and f in v) for r in D[(S, c)])

plt.rcParams.update({"font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                     "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.unicode_minus": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
GREY, CARD, POPPY, REF, REFT, GRID, BAND = "#4D4D4D", "#8C1515", "#E98300", "0.55", "0.35", "#E6E8EA", "#F1F2F3"
STY = {REAL: dict(color=GREY, marker="s", ms=3.2, lw=1.0, label="no proxies"),
       MAT: dict(color=CARD, marker="o", ms=2.8, lw=0.9, ls=(0, (3, 2)), mfc="white", label="+ matched proxies"),
       MK: dict(color=POPPY, marker="D", ms=2.8, lw=1.0, label="+ matched + mixed-$k$"),
       MAIN: dict(color=CARD, marker="o", ms=3.2, lw=1.1, label="+ main pool")}

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 1.9))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.80, wspace=0.3)

a1.axvspan(46, 54, color=BAND, lw=0, zorder=0)
for c in (REAL, MAT, MAIN): a1.plot(K, [kv(c, k, "acc") for k in K], zorder=3, **STY[c])
a1.set_xticks(K); a1.set_xlim(5, 95); a1.set_ylim(60, 100)
a1.set_xlabel("true class count $k$"); a1.set_ylabel("membership accuracy (%)")
a1.set_title("(a) accuracy on k-shift-MJ", fontsize=7.5, loc="left")

a2.axvspan(46, 54, color=BAND, lw=0, zorder=0); a2.plot([5, 95], [5, 95], color=REF, lw=0.7, ls="--", zorder=2)
a2.text(76, 85, "ideal", fontsize=5.8, ha="right", color=REFT)
for c in (REAL, MAT, MAIN): a2.plot(K, [kv(c, k, "pred_pos") for k in K], zorder=3, **STY[c])
a2.set_xticks(K); a2.set_yticks(K); a2.set_xlim(5, 95); a2.set_ylim(5, 95)
a2.set_xlabel("true class count $k$"); a2.set_ylabel("predicted positives")
a2.set_title("(b) predicted positives on k-shift-MJ", fontsize=7.5, loc="left")

X = [f for _, f in FR]
a3.axhline(50, color=REF, lw=0.7, ls="--", zorder=2); a3.text(118, 52.5, "true count", fontsize=5.8, color=REFT, va="bottom", ha="right")
for c in (REAL, MK, MAIN): a3.plot(X, [fv(c, S, "pred_pos") for S, _ in FR], zorder=3, **STY[c])
a3.set_xscale("log"); a3.set_xticks(X); a3.set_xticklabels(["2", "5", "10", "25", "100"]); a3.minorticks_off()
a3.set_xlim(1.7, 120); a3.set_ylim(-2, 60); a3.set_yticks([0, 10, 20, 30, 40, 50])
a3.set_xlabel("data fraction $f$ (%), $k=50$"); a3.set_ylabel("predicted positives")
a3.set_title("(c) shortcut on the data fraction", fontsize=7.5, loc="left")
H = [plt.Line2D([], [], **{k: v for k, v in STY[c].items()}) for c in (REAL, MAT, MK, MAIN)]
fig.legend(handles=H, loc="upper center", ncol=4, fontsize=6, frameon=False, handlelength=2.4, columnspacing=2.0, bbox_to_anchor=(0.5, 1.0))

for a in (a1, a2, a3):
    [a.spines[s].set_visible(False) for s in ("top", "right")]
    a.grid(True, axis="y", color=GRID, lw=0.4); a.set_axisbelow(True)
out = str(OUTDIR / "fig4_coverage")
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250); print("saved", out)
