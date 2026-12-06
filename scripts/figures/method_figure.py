"""Method overview figure (PNG at 300 dpi + vector PDF).
Paper layout (two-column width, drawn at print size): step 1 on the left with one example question, its three passages and
the four removal runs; steps 2 and 3 stacked on the right. Poster layout: step 1 on top, steps 2 and 3 below it, with
numbered passages only, drawn compactly so the figure fills a poster column at a large text size.
Usage: python scripts/figures/method_figure.py <out dir> [poster | paper]   (paper = the paper's Times and Inconsolata faces)"""

import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

OUT, POSTER, PAPER = sys.argv[1], sys.argv[2:] == ["poster"], sys.argv[2:] == ["paper"]
MAIN, TINT, INK, MUTED, LINE, PANEL = "#2f7a78", "#e6efef", "#24262b", "#6c7078", "#b9bcc2", "#f5f5f3"  # palette of plots.py
MONO = ["Liberation Mono", "DejaVu Sans Mono"]
if PAPER:  # the paper's own faces, embedded as outlines
    import glob

    from matplotlib import font_manager

    for f in [
        g
        for d in os.environ.get("TEXMF_FONTS", "/usr/share/texmf/fonts:/usr/share/texlive/texmf-dist/fonts").split(":")
        for p in ("tex-gyre/texgyretermes-*.otf", "inconsolata/Inconsolatazi4-Regular.otf")
        for g in glob.glob(d + "/opentype/public/" + p)
    ]:
        font_manager.fontManager.addfont(f)
    MONO = ["Inconsolatazi4", "DejaVu Sans Mono"]
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # a missing face falls back to DejaVu, once and quietly
plt.rcParams.update(
    {
        "font.family": ["TeX Gyre Termes", "DejaVu Serif"] if PAPER else ["Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 3 if PAPER else 42,
    }
)
W, Y0, Y1 = (390, 101, 425) if POSTER else (630, 40, 262)  # 1 unit = 0.01 in
fig = plt.figure(figsize=(W / 100, (Y1 - Y0) / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(Y0, Y1)
ax.axis("off")
OX = OY = 0  # where the panel being drawn sits; every helper below takes panel coordinates

# vertical positions inside each panel of the poster layout
P1 = dict(rows=(199, 167, 141, 115), llm=(103, 108), bottom=97)
P2 = dict(card=(119, 92), prompt=203, chips=189, div=176, target=167, ans=151, rel=133, bottom=103)
P3 = dict(chips=204, a1=(194, 184), model=(160, 22), a2=(158, 148), card=(110, 36), ans=136, rel=120, bottom=103)


def box(x, y, w, h, fc="white", ec=INK, lw=0.6, r=3, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x + OX, y + OY), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def text(x, y, s, size=7, color=INK, weight="normal", ha="left", family=None, style="normal"):
    ax.text(x + OX, y + OY, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="center", family=family, style=style, zorder=4)


def line(xs, ys, color=LINE, lw=0.5, z=3):
    ax.plot([x + OX for x in xs], [y + OY for y in ys], color=color, lw=lw, zorder=z)


def chip(x, yc, label, kind="plain", s=15):
    fc, ec, tc, ls = {
        "plain": ("white", INK, INK, "-"),
        "gone": ("white", LINE, LINE, (0, (2, 1.6))),
        "hot": (MAIN, MAIN, "white", "-"),
        "cold": ("white", LINE, MUTED, "-"),
        "q": ("#e1e1de", "#e1e1de", INK, "-"),
    }[kind]
    box(x, yc - s / 2, s, s, fc, ec, 0.6, 2.5, ls, 3)
    text(
        x + s / 2,
        yc - 0.3,
        label,
        (6.5 if s >= 15 else 6) + (0 if POSTER else 1),
        tc,
        "bold" if kind in ("hot", "q") else "normal",
        "center",
    )
    if kind == "gone":
        line([x + 2.5, x + s - 2.5], [yc - s / 2 + 2.5, yc + s / 2 - 2.5], LINE, 0.6, 5)


def arrow(x1, y1, x2, y2, lw=0.7, ms=6.5):
    ax.annotate(
        "",
        (x2 + OX, y2 + OY),
        (x1 + OX, y1 + OY),
        arrowprops=dict(arrowstyle="-|>", lw=lw, color=INK, shrinkA=0, shrinkB=0, mutation_scale=ms),
        zorder=4,
    )


def panel(w, n, title, bottom):
    box(0, bottom, w, 250 - bottom, PANEL, PANEL, 0, 6, z=1)
    ax.add_patch(Circle((15 + OX, 236 + OY), 6.5, fc=INK, ec="none", zorder=4))
    text(15, 235.7, str(n), 7, "white", "bold", "center")
    text(26, 236, title, 8.5, weight="bold")


def label_by_removal():
    panel(390, 1, "Label by removal", P1["bottom"])
    for x, s in ((66, "QUESTION + PASSAGES"), (209, "ANSWER"), (302, "LABEL")):
        text(x, P1["rows"][0] + 20, s, 5.5, MUTED)
    rows = list(zip(P1["rows"], ("All passages", "Without", "Without", "Without"), (None, 1, 2, 3), ("1889", "1887", "1889", "1889")))
    box(155, P1["llm"][0], 36, P1["llm"][1])
    text(173, P1["llm"][0] + P1["llm"][1] / 2, "LLM", 8, weight="bold", ha="center")
    for y, name, gone, ans in rows:
        text(9, y, name if gone is None else f"{name} [{gone}]", 6.5)
        chip(66, y, "Q", "q")
        for p in (1, 2, 3):
            chip(66 + 18 * p, y, str(p), "gone" if p == gone else "plain")
        arrow(139, y, 153, y)
        arrow(193, y, 207, y)
        changed = gone is not None and ans != rows[0][3]
        box(209, y - 7.5, 42, 15, TINT if changed else "white", MAIN if changed else INK, 0.9 if changed else 0.6, 7.5, z=3)
        text(230, y - 0.3, ans, 7, weight="bold" if changed else "normal", ha="center")
        if gone is not None:
            text(257, y, "changed" if changed else "same", 6.5, INK if changed else MUTED, "bold" if changed else "normal")
            chip(302, y, str(gone), "hot" if changed else "cold")
            text(321, y, "influential" if changed else "not influential", 6.5, INK if changed else MUTED, "bold" if changed else "normal")


def train_on_labels(w):
    panel(w, 2, "Train on labels", P2["bottom"])
    x = (w - 124) / 2
    box(x, P2["card"][0], 124, P2["card"][1], "white", LINE)
    text(x + 8, P2["prompt"], "PROMPT", 5.5, MUTED)
    chip(x + 8, P2["chips"], "Q", "q")
    for p in (1, 2, 3):
        chip(x + 8 + 18 * p, P2["chips"], str(p))
    line([x, x + 124], [P2["div"]] * 2)
    text(x + 8, P2["target"], "TARGET", 5.5, MUTED)
    text(x + 8, P2["ans"], "ANSWER: 1889", 6.5, family=MONO)
    text(x + 8, P2["rel"], "RELIED ON:", 6.5, family=MONO)
    chip(x + 66, P2["rel"], "1", "hot", 13)


def disclose_sources(w):
    panel(w, 3, "Disclose sources", P3["bottom"])
    c = w / 2
    chip(c - 45, P3["chips"], "Q", "q")
    for p in (1, 2, 3, 4):
        chip(c - 45 + 18 * p, P3["chips"], str(p))
    arrow(c, P3["a1"][0], c, P3["a1"][1])
    box(c - 44, P3["model"][0], 88, P3["model"][1], TINT, MAIN, 0.9)
    text(c, P3["model"][0] + P3["model"][1] / 2, "Fine-tuned LLM", 7.5, weight="bold", ha="center")
    arrow(c, P3["a2"][0], c, P3["a2"][1])
    box(c - 60, P3["card"][0], 120, P3["card"][1], "white", LINE)
    text(c - 52, P3["ans"], "ANSWER: Oslo", 6.5, family=MONO)
    text(c - 52, P3["rel"], "RELIED ON:", 6.5, family=MONO)
    chip(c + 6, P3["rel"], "2", "hot", 13)
    chip(c + 22, P3["rel"], "4", "hot", 13)


def paper_label_by_removal():
    panel(412, 1, "Label by removal", 28)
    chip(12, 212, "Q", "q")
    text(33, 212, "What year was the Eiffel Tower finished?", 8, style="italic")
    passages = (
        "The Eiffel Tower was\ncompleted in 1889.",
        "A world's fair was\nheld there in 1900.",
        "Some sources say it\nwas finished in 1887.",
    )
    for i, s in enumerate(passages):
        box(12 + 129 * i, 164, 124, 34, "white", LINE)
        chip(19 + 129 * i, 181, str(i + 1))
        text(40 + 129 * i, 181, s, 7.5)
    for x, s in ((76, "PASSAGES"), (217, "ANSWER"), (316, "LABEL")):
        text(x, 148, s, 6, MUTED)
    rows = ((128, None, "1889"), (102, 1, "1887"), (76, 2, "1889"), (50, 3, "1889"))
    box(159, 39, 38, 100)
    text(178, 89, "LLM", 8.5, weight="bold", ha="center")
    for y, gone, ans in rows:
        text(12, y, "All passages" if gone is None else f"Without [{gone}]", 7.5)
        for p in (1, 2, 3):
            chip(57 + 19 * p, y, str(p), "gone" if p == gone else "plain")
        arrow(136, y, 157, y)
        arrow(199, y, 214, y)
        changed = gone is not None and ans != rows[0][2]
        box(217, y - 8, 46, 16, TINT if changed else "white", MAIN if changed else INK, 0.9 if changed else 0.6, 8, z=3)
        text(240, y - 0.3, ans, 7.5, weight="bold" if changed else "normal", ha="center")
        if gone is not None:
            text(270, y, "changed" if changed else "same", 7.5, INK if changed else MUTED, "bold" if changed else "normal")
            chip(316, y, str(gone), "hot" if changed else "cold")
            text(336, y, "influential" if changed else "not influential", 7.5, INK if changed else MUTED, "bold" if changed else "normal")


def paper_train_on_labels():
    panel(198, 2, "Train on labels", 148)
    box(10, 158, 178, 58, "white", LINE)
    text(18, 207, "PROMPT", 6, MUTED)
    chip(18, 183, "Q", "q")
    for p in (1, 2, 3):
        chip(18 + 19 * p, 183, str(p))
    line([99, 99], [162, 212])
    text(107, 207, "TARGET", 6, MUTED)
    text(107, 190, "ANSWER: 1889", 7.5, family=MONO)
    text(107, 172, "RELIED ON:", 7.5, family=MONO)
    chip(161, 172, "1", "hot", 13)


def paper_disclose_sources():
    panel(198, 3, "Disclose sources", 146)
    chip(10, 205, "Q", "q")
    for p in (1, 2, 3, 4):
        chip(10 + 19 * p, 205, str(p))
    arrow(105, 205, 121, 205)
    box(124, 191, 64, 28, TINT, MAIN, 0.9)
    text(156, 205, "Fine-tuned\nLLM", 7.5, weight="bold", ha="center")
    arrow(156, 191, 156, 180)
    box(10, 154, 178, 24, "white", LINE)
    text(18, 166, "ANSWER: Oslo", 7.5, family=MONO)
    text(92, 166, "RELIED ON:", 7.5, family=MONO)
    chip(146, 166, "2", "hot", 13)
    chip(162, 166, "4", "hot", 13)


if POSTER:
    OY = 173
    label_by_removal()
    OY = 0
    arrow(90.5, 268, 90.5, 253, 1.0, 8)  # step 1 down to step 2
    train_on_labels(181)
    arrow(184, 171, 206, 171, 1.0, 8)
    text(195, 181, "LoRA", 6.5, MUTED, ha="center")
    OX = 209
    disclose_sources(181)
else:  # every panel is drawn in its own coordinates, with its top edge at y = 250
    OY = 12
    paper_label_by_removal()
    OX, OY = 0, 0
    arrow(414, 211, 430, 211, 1.0, 8)
    arrow(531, 158, 531, 146, 1.0, 8)  # step 2 down to step 3
    text(539, 152, "LoRA", 7, MUTED)
    OX, OY = 432, 12
    paper_train_on_labels()
    OY = -106
    paper_disclose_sources()

os.makedirs(OUT, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"method_overview.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
print("wrote", os.path.join(OUT, "method_overview.png"))
