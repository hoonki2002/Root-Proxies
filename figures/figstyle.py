"""Shared style for all paper figures (Figures 1-6)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
                     "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.unicode_minus": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
GREY, CARD, POPPY, REF, REFT, GRID, BAND = "#4D4D4D", "#8C1515", "#E98300", "0.55", "0.35", "#E6E8EA", "#F1F2F3"
LIGHT = "#C9CBCE"


def finish(axes, ygrid=True):
    for a in axes:
        [a.spines[s].set_visible(False) for s in ("top", "right")]
        if ygrid: a.grid(True, axis="y", color=GRID, lw=0.4)
        a.set_axisbelow(True)

# one colour and one marker per tree (marker = secondary encoding, so identity is never colour alone)
BLUE = "#2D6A9F"
TREE = {"SupViT": dict(color="#8C1515", marker="o"), "MAE": dict(color="#E98300", marker="D"),
        "DINO": dict(color=BLUE, marker="^"), "ResNet": dict(color="#4D4D4D", marker="s")}
