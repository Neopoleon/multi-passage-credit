"""Paper figure of the two training-set sizes: balanced accuracy and omission rate of the three models trained on
counterfactual labels, at 12,000 and 37,740 training questions (same test set). It uses the colors of plots.py and the paper's
typeface (TeX Gyre Termes). Poster mode (argument `poster`): one panel (balanced accuracy), sans-serif typeface (Liberation Sans),
sized like the poster figures of plots.py.
Usage: python scripts/figures/size_figure.py <results dir 12k> <results dir 38k> <out dir> [poster]"""

import csv
import glob
import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

A, B, OUT = sys.argv[1:4]
POSTER = sys.argv[4:] == ["poster"]
MAIN, LIGHT, ACCENT, INK, MUTED, GRID = "#2f7a78", "#9db4d6", "#dfa94a", "#24262b", "#6c7078", "#ededeb"  # palette of plots.py
for f in [
    g
    for d in os.environ.get("TEXMF_FONTS", "/usr/share/texmf/fonts:/usr/share/texlive/texmf-dist/fonts").split(":")
    for g in glob.glob(d + "/opentype/public/tex-gyre/texgyretermes-*.otf")
]:
    font_manager.fontManager.addfont(f)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # a missing face falls back to DejaVu, once and quietly
plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"] if POSTER else ["TeX Gyre Termes", "DejaVu Serif"],
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.labelweight": "bold",
        "axes.linewidth": 0.9,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.labelsize": 8,
        "pdf.fonttype": 42 if POSTER else 3,
        "figure.dpi": 300,
    }
)
load = lambda d: {r["condition"]: r for r in csv.DictReader(open(os.path.join(d, "main_table.csv")))}
T = [load(A), load(B)]
v = lambda i, c, k: 100 * float(T[i][c][k])
sd = lambda i, c, k: 100 * float(T[i][c][k + "_std"]) if T[i][c].get(k + "_std") else 0
MODELS = [("C5", "Single-passage", LIGHT), ("C6", "Ours" if POSTER else "Single + pair (ours)", MAIN), ("C7", "Observer", ACCENT)]
PANELS = [("balanced_accuracy", "Balanced accuracy (%)", "a"), ("omission_rate", "Omission rate (%)", "b")][: 1 if POSTER else 2]
fig, axes = plt.subplots(
    1, len(PANELS), figsize=(2.2, 1.42) if POSTER else (2.65, 1.9), layout="constrained", gridspec_kw=dict(wspace=0.1), squeeze=False
)
axes = axes[0]
for ax, (key, name, letter) in zip(axes, PANELS):
    for c, label, col in MODELS:
        y = [v(0, c, key), v(1, c, key)]
        ax.errorbar(
            [0, 1],
            y,
            yerr=[sd(0, c, key), sd(1, c, key)] if c == "C6" else None,
            color=col,
            lw=2.0 if c == "C6" else 1.4,
            marker="o",
            ms=4.2 if c == "C6" else 3.4,
            mec="white",
            mew=0.5,
            ecolor=INK,
            elinewidth=0.9,
            capsize=1.8,
            capthick=0.9,
            zorder=4 if c == "C6" else 3,
            label=label if ax is axes[0] else None,
        )
        for i, ha, dx in ((0, "right", -5), (1, "left", 5)):  # the value next to each point
            ax.annotate(
                f"{y[i]:.1f}",
                (i, y[i]),
                xytext=(dx, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=7,
                fontweight="bold" if c == "C6" else "normal",
            )
    ax.set_xlim(*((-0.42, 1.42) if POSTER else (-0.7, 1.3)))
    ax.set_xticks([0, 1], ["12k", "38k"] if POSTER else ["12,000", "37,740"])
    ax.set_xlabel("Training questions")
    ax.set_ylabel(name.replace(" ", "\n", 1) if POSTER else name)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, width=0.9)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if not POSTER:
        ax.set_title(letter, loc="left", fontsize=9, fontweight="bold", pad=3)
fig.legend(
    loc="outside upper center",
    ncol=3,
    frameon=False,
    fontsize=7 if POSTER else 7.5,
    handlelength=1.0,
    columnspacing=0.9,
    handletextpad=0.4,
)
os.makedirs(OUT, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig7_training_size.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
print("wrote", os.path.join(OUT, "fig7_training_size.png"))
