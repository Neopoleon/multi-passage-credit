"""Paper-style result figures (PNG at 300 dpi + vector PDF), one claim per figure, from the result tables.
Sizes: 5.5 in = two columns, 2.65 in = one column. A figure is included at the width of the text (6.3 in) or of a column
(3.03 in), so its 7-8 pt text prints at 8-9 pt, close to the size of the caption.
Poster mode: no title inside the figure (the poster sets it as text) and smaller figures, so text prints larger.
"notitle": paper sizes without the title (a paper states it in the caption).
Fonts: Liberation Sans, and in `notitle` mode TeX Gyre Termes (looked up under $TEXMF_FONTS); DejaVu is the fallback.
Usage: python scripts/figures/plots.py <results dir> <out dir> [poster | notitle]"""

import csv
import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

D, OUT, POSTER, TITLE = sys.argv[1], sys.argv[2], sys.argv[3:] == ["poster"], not sys.argv[3:]
# one muted journal-style palette for every figure: slate teal = ours (the darkest, most saturated color), dusty blue =
# single-passage labels, muted gold = observer, light gray = baselines; bars carry a thin dark outline
MAIN, LIGHT, ACCENT, GRAY, INK, MUTED, GRID = "#2f7a78", "#9db4d6", "#dfa94a", "#ececea", "#24262b", "#6c7078", "#ededeb"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # a missing face falls back to DejaVu, once and quietly
plt.rcParams.update({"patch.force_edgecolor": True, "patch.edgecolor": INK, "patch.linewidth": 0.6})
PAPER = sys.argv[3:] == ["notitle"]  # figures for the paper: its Times text face (TeX Gyre Termes), embedded as outlines
if PAPER:
    import glob

    from matplotlib import font_manager

    for f in [
        g
        for d in os.environ.get("TEXMF_FONTS", "/usr/share/texmf/fonts:/usr/share/texlive/texmf-dist/fonts").split(":")
        for g in glob.glob(d + "/opentype/public/tex-gyre/texgyretermes-*.otf")
    ]:
        font_manager.fontManager.addfont(f)
plt.rcParams.update(
    {
        "font.family": ["TeX Gyre Termes", "DejaVu Serif"] if PAPER else ["Liberation Sans", "DejaVu Sans"],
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
        "ytick.labelsize": 8,
        "axes.labelsize": 8,
        "axes.labelpad": 4,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 3 if PAPER else 42,
        "figure.dpi": 300,
    }
)
NAME = {
    "C1": "Zero-shot prompt",
    "C2": "Prompt stating the criterion",
    "C4": "Answer-match heuristic",
    "C3": "Citation labels",
    "C8": "Shuffled labels (control)",
    "C5": "Single-passage labels",
    "C6": "Single + pair labels (ours)",
    "C7": "Observer model",
}
if POSTER:  # shorter names: the poster figures are drawn small so that their text prints large
    NAME = {
        "C1": "Zero-shot prompt",
        "C2": "Prompt + criterion",
        "C4": "Answer-match rule",
        "C3": "Citation labels",
        "C8": "Shuffled labels",
        "C5": "Single-passage",
        "C6": "Single + pair (ours)",
        "C7": "Observer",
    }
COL = {"C6": MAIN, "C5": LIGHT}
SHORT = {"C5": "Single-passage", "C6": "Single + pair (ours)"}  # legend names of the one-column figures
CHANCE = dict(color=MUTED, lw=0.7, ls=(0, (3, 2.5)), zorder=3)
ERR = dict(lw=0.9, ecolor=INK, capsize=1.8, capthick=0.9)


def rows(name):
    p = os.path.join(D, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def style(ax, lo=0, hi=100, ticks=(0, 25, 50, 75, 100), xlabel=None):
    ax.set_xlim(lo, hi)
    ax.set_xticks(ticks)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=3, width=0.9)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)


def legend(ax, x):
    # paper sizes: right-aligned with the axes, so the legend lies over the label column and does not squeeze the axes
    ax.legend(
        loc="lower left" if POSTER else "lower right",
        bbox_to_anchor=(x if POSTER else 1.0, 1.0),
        ncol=1 if POSTER else 2,
        frameon=False,
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.45,
        columnspacing=1.4,
        borderaxespad=0.1,
    )


def save(fig, name, title):
    if TITLE:
        fig.suptitle(title, x=0.0, ha="left", fontsize=9, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".png"))


def val(ax, x, y, v, bold=False):
    ax.text(x + 1.3, y, f"{v:.1f}", va="center", ha="left", fontsize=7.5, fontweight="bold" if bold else "normal")


def vstyle(ax, ylabel):
    """Vertical counterpart of style(): values on the y axis, categories below the bars."""
    ax.set_ylim(0, 104)
    ax.set_yticks((0, 25, 50, 75, 100))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_bounds(0, 100)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=3, width=0.9)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)


def vval(ax, x, v, bold=False):
    ax.text(x, v + 1.5, f"{v:.1f}", va="bottom", ha="center", fontsize=7.5, fontweight="bold" if bold else "normal")


os.makedirs(OUT, exist_ok=True)
M = {r["condition"]: r for r in rows("main_table.csv")}
v = lambda c, key: 100 * float(M[c][key])
sd = lambda c, key: 100 * float(M[c][key + "_std"]) if M[c].get(key + "_std") else None

# ---- 1. main result: every condition, two measures -------------------------------------------------------------------
LAYOUT = [
    ("Without fine-tuning", ["C1", "C2", "C4"]),
    ("Other labels" if POSTER else "Fine-tuned on alternative labels", ["C3", "C8"]),
    ("Counterfactual labels" if POSTER else "Fine-tuned on counterfactual labels", ["C5", "C6"]),
]  # the observer (C7) has its own figure
LW = 112 if POSTER else 138  # width of the label column in points
# two measures: the complete list (0-100) and balanced accuracy (drawn from chance, 50, so that "at chance" is an empty bar);
# values are written inside the bars at their ends (outside for a bar too short to hold one), which keeps the gain band clear
PANELS = [
    ("exact_set_match", "Complete list correct (%)" if POSTER else "Exact set match (%)", 0, 104, (0, 25, 50, 75, 100)),
    ("balanced_accuracy", "Balanced accuracy (%)", 50, 102, (50, 75, 100)),
]
fig, axes = plt.subplots(
    1, 2, figsize=(4.7, 2.5) if POSTER else (5.5, 2.4), sharey=True, layout="constrained", gridspec_kw=dict(wspace=0.08)
)
for ax, (key, name, lo, hi, ticks), letter in zip(axes, PANELS, "ab"):
    y, at, dx = 0.0, {}, 0.012 * (hi - lo)
    for head, conds in LAYOUT:
        y += 0.5
        if ax is axes[0]:
            ax.text(
                0,
                y,
                head.upper(),
                transform=offset_copy(ax.get_yaxis_transform(), fig=fig, x=-LW, units="points"),
                ha="left",
                va="center",
                fontsize=6,
                color=MUTED,
            )
        y += 0.95
        for c in [c for c in conds if c in M]:
            ax.barh(y, v(c, key) - lo, left=lo, height=0.66, color=COL.get(c, GRAY), xerr=sd(c, key), error_kw=ERR)
            inside = v(c, key) - lo >= 0.2 * (hi - lo)
            ax.text(
                v(c, key) + (-1.3 * dx - (sd(c, key) or 0) if inside else dx),
                y,
                f"{v(c, key):.1f}",
                va="center",
                ha="right" if inside else "left",
                fontsize=7.5,  # clear of the error bar
                fontweight="bold" if c == "C6" else "normal",
                color="white" if c == "C6" and inside else INK,
                zorder=6,
            )
            at[c] = y
            if ax is axes[0]:
                ax.text(
                    0,
                    y,
                    NAME[c],
                    transform=offset_copy(ax.get_yaxis_transform(), fig=fig, x=-LW + 8, units="points"),
                    ha="left",
                    va="center",
                    fontsize=8,
                    fontweight="bold" if c == "C6" else "normal",
                )
            y += 1
    style(ax, lo, hi, ticks, name)
    ax.spines["bottom"].set_bounds(lo, 100)
    ours = [c for c in ("C5", "C6") if c in at]
    if "C1" in at and "C6" in at:  # a tinted band from the zero-shot bar's end to our bar's end marks the gain, with its size below
        base, end = v("C1", key), v("C6", key)
        top, bot = at["C1"] - 0.33, at["C6"] + 0.5
        ax.add_patch(plt.Rectangle((base, top), end - base, bot - top, facecolor="#deeae9", edgecolor="none", zorder=0.6))
        ax.text(
            (base + end) / 2,
            bot + 0.42,
            f"{round(end, 1) - round(base, 1):+.1f}",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )
        y += 0.95
    ax.set_yticks([])
    ax.set_ylim(y - 0.45, 0.05)
    if not POSTER:  # the poster shows the two panels without letters
        ax.set_title(letter, loc="left", fontsize=9, fontweight="bold", pad=3)
axes[1].annotate(
    "chance",
    (50, 0),
    xycoords=("data", "axes fraction"),
    xytext=(-9, -9.5),
    textcoords="offset points",
    ha="right",
    va="center",
    fontsize=6.5,
    color=MUTED,
)  # left of the first tick label: this axis starts at chance
save(fig, "fig1_main_result", "Counterfactual supervision yields the most accurate source disclosure")

# ---- 2. the two error rates against each other ------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(2.7, 2.4) if POSTER else (2.65, 2.3), layout="constrained")
WHITE = dict(facecolor="white", edgecolor="none", pad=1.2)
for ba, x in (
    (60, 32.5),
    (70, 32.5),
    (80, 32.5),
    (90, 17.5 if POSTER else 16.5),
):  # lines of equal balanced accuracy: the two rates sum to 2 * (100 - BA)
    s = 2 * (100 - ba)
    ax.plot([0, s], [s, 0], color=GRID, lw=0.7, zorder=1)
    ax.text(
        x,
        s - x,
        f"{ba} %" if POSTER or ba != 90 else f"balanced accuracy {ba} %",
        fontsize=6,
        color=MUTED,
        ha="center",
        va="center",
        bbox=WHITE,
        zorder=1.5,
    )
P = {
    "C1": ((6, -3), "left"),
    "C2": ((6, 5), "left"),
    "C3": ((6, 0), "left"),
    "C4": ((6, 0), "left"),
    "C8": ((-6, 0), "right"),
    "C5": ((-9, 30), "left"),
    "C6": ((6, 9), "left"),
}  # the observer (C7) has its own figure
for c, ((dx, dy), ha) in P.items():
    if c not in M or (POSTER and c in ("C2", "C5")):  # the poster keeps the points that carry the argument
        continue
    x, y = v(c, "false_attribution_rate"), v(c, "omission_rate")
    ax.scatter(
        [x],
        [y],
        s=36 if c == "C6" else 17,
        color=COL.get(c, GRAY),
        edgecolor="white" if c == "C6" else INK,
        linewidth=0.5,
        zorder=4 if c == "C6" else 3,
    )
    ax.annotate(
        "Ours" if c == "C6" else NAME[c].replace(" (control)", "\n(control)"),
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va="center",
        fontsize=8 if c == "C6" else 7,
        fontweight="bold" if c == "C6" else "normal",
        bbox=WHITE if c == "C1" else None,
        zorder=5,
        arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkA=1, shrinkB=2, relpos=(0.1, 0.5)) if c in ("C5", "C7") else None,
    )
if "C1" in M and "C6" in M:
    a, b = (v("C1", "false_attribution_rate"), v("C1", "omission_rate")), (v("C6", "false_attribution_rate"), v("C6", "omission_rate"))
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=MAIN, shrinkA=4, shrinkB=5, mutation_scale=8), zorder=2)
    ax.text(
        (a[0] + b[0]) / 2 + (0 if POSTER else 2.5),
        (a[1] + b[1]) / 2 - (9.5 if POSTER else 8),
        (
            f"wrongly named {round(b[0], 1) - round(a[0], 1):+.1f}\nmissed {round(b[1], 1) - round(a[1], 1):+.1f}"
            if POSTER
            else f"false attribution {round(b[0], 1) - round(a[0], 1):+.1f}\nomission {round(b[1], 1) - round(a[1], 1):+.1f}"
        ).replace("-", "−"),
        ha="center",
        va="center",
        fontsize=7,
        linespacing=1.3,
    )
ax.set_xlim(0, 36)
ax.set_ylim(0, 70)
ax.set_xticks([0, 10, 20, 30])
ax.set_yticks([0, 20, 40, 60])
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(length=3, width=0.9)
ax.set_xlabel("Wrongly named passages (%)" if POSTER else "False attribution rate (%)")
ax.set_ylabel("Missed influential passages (%)" if POSTER else "Omission rate (%)")
save(fig, "fig2_error_tradeoff", "Fine-tuning reduces false attribution, not omission")

# ---- 3. answers are unchanged -------------------------------------------------------------------------------------------
A = [c for c in ("C1", "C3", "C8", "C5", "C6") if c in M]
fig, ax = plt.subplots(figsize=(2.2, 1.35) if POSTER else (2.65, 0.27 * len(A) + 0.55), layout="constrained")
for i, c in enumerate(A):
    ax.barh(i, v(c, "answer_accuracy"), height=0.66, color=COL.get(c, GRAY), xerr=sd(c, "answer_accuracy"), error_kw=ERR)
    val(
        ax,
        max(v(c, "answer_accuracy") + (sd(c, "answer_accuracy") or 0), v("C1", "answer_accuracy")),
        i,
        v(c, "answer_accuracy"),
        c == "C6",
    )
style(ax, xlabel="Answer accuracy (%)")
ax.set_yticks(range(len(A)), [NAME[c] for c in A])
for t, c in zip(ax.get_yticklabels(), A):
    t.set_fontweight("bold" if c == "C6" else "normal")
ax.set_ylim(len(A) - 0.5, -0.5)
if "C1" in M:
    ax.axvline(v("C1", "answer_accuracy"), **CHANCE)
save(fig, "fig3_answer_accuracy", "Answer accuracy is preserved after fine-tuning")

# ---- 4. the gain in every slice -----------------------------------------------------------------------------------------
T = {(r["condition"], r["slice"]): 100 * float(r["balanced_accuracy"]) for r in rows("transfer.csv")}
SL = [
    (n, s, y)
    for n, s, y in (
        ("In-distribution" if POSTER else "In-distribution sources", "seen_sources", 0),
        ("Held-out source", "held_out_source", 1),
        ("3 passages", "3_passages", 2.5),
        ("5 passages", "5_passages", 3.5),
    )
    if ("C1", s) in T and ("C6", s) in T
]
if SL:
    fig, ax = plt.subplots(figsize=(2.2, 1.4) if POSTER else (2.65, 2.0), layout="constrained")
    for i, (n, s, y) in enumerate(SL):
        a, b = T[("C1", s)], T[("C6", s)]
        ax.plot([a, b], [y, y], color=MUTED, lw=0.9, zorder=2)
        ax.scatter([a], [y], s=26, color=GRAY, edgecolor=INK, linewidth=0.5, zorder=3, label=NAME["C1"] if i == 0 else None)
        ax.scatter([b], [y], s=30, color=MAIN, edgecolor="white", linewidth=0.5, zorder=4, label="Ours" if i == 0 else None)
        ax.text(
            b + 0.9, y, f"{round(b, 1) - round(a, 1):+.1f}", va="center", ha="left", fontsize=7.5, fontweight="bold"
        )  # difference of the printed values, as in the tables
    style(ax, 70, 95, (70, 75, 80, 85, 90, 95), "Balanced accuracy (%)")
    ax.set_yticks([y for _, _, y in SL], [n for n, _, _ in SL])
    ax.set_ylim(SL[-1][2] + 0.6, -0.6)
    legend(ax, 0)
    save(fig, "fig4_gain_by_slice", "Gains persist across sources and context sizes")

# ---- 5. self-report against an observer ---------------------------------------------------------------------------------
O = {(r["model"], r["subset"]): r for r in rows("self_vs_observer.csv")}
if O:
    G = [
        ("All test questions", "all_items"),
        ("Where the two models'\nlabels differ" if POSTER else "Influence labels differ", "disagreement"),
    ]
    fig, ax = plt.subplots(figsize=(2.2, 1.42) if POSTER else (2.65, 1.55), layout="constrained")
    for i, (n, s) in enumerate(G):
        for j, (m, col, leg) in enumerate((("C6_seed0", MAIN, "Self-report (ours)"), ("C7", ACCENT, "External observer"))):
            x = 100 * float(O[(m, s)]["balanced_accuracy"])
            if POSTER:
                ax.barh(i + (j - 0.5) * 0.36, x, height=0.32, color=col, label=leg if i == 0 else None)
                val(ax, x, i + (j - 0.5) * 0.36, x)
            else:  # outside the poster, the two-group comparisons are vertical bars
                ax.bar(i + (j - 0.5) * 0.36, x, width=0.32, color=col, label=leg if i == 0 else None)
                vval(ax, i + (j - 0.5) * 0.36, x)
    labels = [f"{n}\n(n = {int(O[('C7', s)]['n_items']):,})" for n, s in G]
    if POSTER:
        style(ax, xlabel="Balanced accuracy (%)")
        ax.set_yticks(range(len(G)), labels, fontsize=7.5)
        ax.set_ylim(len(G) - 0.5, -0.5)
        ax.axvline(50, **CHANCE)
    else:
        vstyle(ax, "Balanced accuracy (%)")
        ax.set_xticks(range(len(G)), labels, fontsize=7.5)
        ax.set_xlim(-0.6, len(G) - 0.4)
    legend(ax, 0)
    save(fig, "fig5_self_vs_observer", "An external observer matches model self-report")

# ---- 6. limitation: passages that matter only jointly -------------------------------------------------------------------
PR = {r["condition"]: r for r in rows("pair_items.csv") if r["subset"] == "pair_influential_passages_only"}
if "C5" in PR and "C6" in PR:
    n = sorted({int(PR[c]["n_items"]) for c in ("C5", "C6")})
    G = [
        ("Influential alone" if POSTER else "Individually\ninfluential", lambda c: 100 - v(c, "omission_rate")),
        (
            ("Only as a pair\n(n = " if POSTER else "Jointly influential only\n(n = ")
            + "–".join(map(str, n))
            + ("" if POSTER else " questions")
            + ")",
            lambda c: 100 * float(PR[c]["share_named"]),
        ),
    ]
    fig, ax = plt.subplots(figsize=(2.2, 1.42) if POSTER else (2.65, 1.55), layout="constrained")
    for i, (name, f) in enumerate(G):
        for j, c in enumerate(("C5", "C6")):
            if POSTER:
                ax.barh(i + (j - 0.5) * 0.36, f(c), height=0.32, color=COL[c], label=NAME[c] if i == 0 else None)
                val(ax, f(c), i + (j - 0.5) * 0.36, f(c), c == "C6")
            else:
                ax.bar(i + (j - 0.5) * 0.36, f(c), width=0.32, color=COL[c], label=SHORT[c] if i == 0 else None)
                vval(ax, i + (j - 0.5) * 0.36, f(c), c == "C6")
    if POSTER:
        style(ax, xlabel="Passages disclosed (%)")
        ax.set_yticks(range(len(G)), [g for g, _ in G], fontsize=7.5)
        ax.set_ylim(len(G) - 0.5, -0.5)
    else:
        vstyle(ax, "Influential passages\ndisclosed (%)")
        ax.set_xticks(range(len(G)), [g for g, _ in G], fontsize=7.5)
        ax.set_xlim(-0.6, len(G) - 0.4)
    legend(ax, 0)
    save(fig, "fig6_pair_limitation", "Jointly influential passages remain under-reported")
