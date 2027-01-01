"""Draw the full paperback wrap cover for Amazon KDP.

    python tools/make_kdp_cover.py <page_count> [out.pdf]

Back cover + spine + front cover in one PDF at exactly the size KDP asks for:
width  = 0.125 bleed + trim + spine + trim + 0.125 bleed
height = trim height + 0.25 bleed
Spine width = pages x 0.002252 in (white paper). Everything is drawn in code,
in the book's own colours; nothing is copied from anywhere.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_art import OCEAN, CORAL, SAGE, PLUM, INK, PAPER, PALETTE, MOTIF, layout, draw_graph, bit_grid  # noqa: E402

TRIM_W, TRIM_H = 7.5, 9.25
BLEED = 0.125
SPINE_PER_PAGE = 0.002252  # white paper

BLURB = [
    "Chemistry now runs on two kinds of knowledge: what a molecule is, and what a model "
    "can learn from it. This book joins them. It starts where every cheminformatics "
    "project starts \u2014 a column of SMILES strings that nobody has checked \u2014 and "
    "ends with generative models, uncertainty and the discipline a result needs before "
    "anyone acts on it.",
    "Twenty-six chapters move from molecular representation and RDKit, through "
    "descriptors, fingerprints and chemical space, to QSAR, graph neural networks, "
    "rigorous validation, virtual screening and research frontiers. Every idea is "
    "explained in plain language, shown in a basic example, then pushed to a realistic "
    "one, on real, openly licensed data. Over a hundred original diagrams make the "
    "arguments visible.",
]
BULLETS = [
    "Runnable code for every example, in Python with RDKit and scikit-learn",
    "Real data, honest validation, and what each number actually means",
    "156 exercises, all answered in full",
    "Free online edition with live notebooks: bahadursk.github.io/ChemML",
]


def wrap(ax, x, y, text, width, *, size, colour=INK, leading=None, weight="normal",
         style="normal", ha="left"):
    """Very small word-wrapper: returns the y of the line below the block."""
    import textwrap
    chars = int(width / (size * 0.0068))
    leading = leading or size * 0.0165
    for line in textwrap.wrap(text, chars):
        ax.text(x, y, line, fontsize=size, color=colour, ha=ha, va="top",
                fontweight=weight, style=style)
        y -= leading
    return y


def main() -> None:
    pages = int(sys.argv[1]) if len(sys.argv) > 1 else 368
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/kdp/cover.pdf")
    if pages % 2:
        pages += 1
    spine = pages * SPINE_PER_PAGE
    W = 2 * BLEED + 2 * TRIM_W + spine
    H = TRIM_H + 2 * BLEED

    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H), aspect="equal")
    ax.set_axis_off()
    fig.patch.set_facecolor(PAPER)

    back_x0, back_x1 = 0.0, BLEED + TRIM_W
    spine_x0, spine_x1 = back_x1, back_x1 + spine
    front_x0 = spine_x1

    # ---------- background ----------
    ax.add_patch(Rectangle((0, 0), W, H, facecolor=PAPER, edgecolor="none", zorder=0))
    # front: ocean banner across the top, running into the bleed
    ax.add_patch(Rectangle((front_x0, H - 3.05), W - front_x0, 3.05,
                           facecolor=OCEAN, edgecolor="none", zorder=1))
    # spine in the same ocean
    ax.add_patch(Rectangle((spine_x0, 0), spine, H, facecolor=OCEAN, edgecolor="none", zorder=1))
    # back: a narrow ocean strip at the top so the wrap reads as one object
    ax.add_patch(Rectangle((0, H - 3.05), back_x1, 3.05, facecolor=OCEAN,
                           edgecolor="none", zorder=1))

    # ---------- front ----------
    fx = front_x0 + TRIM_W / 2 + BLEED / 2
    ax.text(fx, H - 1.15, "MOLECULES", color=PAPER, fontsize=46, fontweight="bold",
            ha="center", va="center", zorder=4)
    ax.text(fx, H - 1.95, "INTO MODELS", color="#ffd9c9", fontsize=46, fontweight="bold",
            ha="center", va="center", zorder=4)
    ax.plot([fx - 2.5, fx + 2.5], [H - 2.38, H - 2.38], color=CORAL, lw=3, zorder=4)
    ax.text(fx, H - 2.70, "Cheminformatics and Machine Learning for Molecular Discovery",
            color=PAPER, fontsize=11.2, ha="center", va="center", zorder=4)

    mol, xy = layout(MOTIF)
    scale = 3.1 / (np.ptp(xy[:, 0]) or 1)
    draw_graph(ax, mol, xy * scale + np.array([fx - 1.45, H - 4.55]),
               fade_from=0.55, lw=2.6, node=0.10)
    bit_grid(ax, fx + 0.75, H - 5.45, 1.8, 1.9, rows=9, cols=7)
    ax.annotate("", xy=(fx + 0.65, H - 4.55), xytext=(fx + 0.18, H - 4.55),
                arrowprops=dict(arrowstyle="-|>", color=PLUM, lw=2.0, shrinkA=0, shrinkB=0),
                zorder=4)

    x = np.linspace(0, 1, 200)
    x0, span = front_x0 + 0.6, TRIM_W - 1.2
    for k, (c, amp) in enumerate(zip([OCEAN, CORAL, SAGE], [1.0, 0.82, 0.64])):
        ax.plot(x0 + span * x, 2.30 + 0.95 * amp * (1 - np.exp(-3.4 * x)) - 0.07 * k,
                color=c, lw=2.6, alpha=0.9, solid_capstyle="round", zorder=3)
    ax.plot([x0, x0 + span], [3.55, 3.55], color="#c9d4da", lw=1.2, zorder=3)
    ax.text(x0, 3.72, "represent \u00b7 model \u00b7 validate \u00b7 decide", color=PLUM,
            fontsize=12, style="italic", ha="left", va="bottom", zorder=4)

    ax.text(fx, 1.35, "DR. BAHADUR SK", color=INK, fontsize=18, fontweight="bold",
            ha="center", va="center", zorder=4)
    ax.text(fx, 0.95, "every chapter runnable \u00b7 every answer worked", color=PLUM,
            fontsize=10.5, style="italic", ha="center", va="center", zorder=4)

    # ---------- spine ----------
    sx = spine_x0 + spine / 2
    ax.text(sx, H / 2 + 0.6, "MOLECULES INTO MODELS", color=PAPER,
            fontsize=15 if spine > 0.6 else 11, fontweight="bold",
            rotation=-90, ha="center", va="center", zorder=4)
    ax.text(sx, H / 2 - 2.6, "BAHADUR SK", color="#ffd9c9",
            fontsize=13 if spine > 0.6 else 10,
            rotation=-90, ha="center", va="center", zorder=4)

    # ---------- back ----------
    left = BLEED + 0.55
    width = TRIM_W - 1.25
    ax.text(left, H - 1.35, "A complete, runnable course in", color="#bfe0f0",
            fontsize=12, ha="left", va="center", zorder=4)
    ax.text(left, H - 1.95, "cheminformatics and molecular ML", color=PAPER,
            fontsize=17, fontweight="bold", ha="left", va="center", zorder=4)
    ax.plot([left, left + 2.6], [H - 2.38, H - 2.38], color=CORAL, lw=2.6, zorder=4)

    y = H - 3.45
    for para in BLURB:
        y = wrap(ax, left, y, para, width, size=10.2) - 0.14
    y -= 0.12
    for item in BULLETS:
        ax.text(left, y, "\u25aa", color=CORAL, fontsize=10, ha="left", va="top", zorder=4)
        y = wrap(ax, left + 0.18, y, item, width - 0.18, size=10.0) - 0.06
    y -= 0.18
    ax.plot([left, left + width], [y, y], color="#c9d4da", lw=1.0, zorder=3)
    y -= 0.22
    y = wrap(ax, left, y, "Dr. Bahadur Sk teaches and researches at the Koneru Lakshmaiah "
                          "Education Foundation (KL Deemed to be University), Andhra Pradesh, "
                          "India, where he works on chemistry, data and machine learning.",
             width, size=9.4, colour="#3d4f59", style="italic")

    for k, label in enumerate(["SMILES", "descriptors", "QSAR", "validation"]):
        bx = left + k * (width / 4)
        ax.add_patch(FancyBboxPatch((bx, 2.05), width / 4 - 0.12, 0.34,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=PALETTE[k], edgecolor="none",
                                    alpha=0.92, zorder=3))
        ax.text(bx + (width / 4 - 0.12) / 2, 2.22, label, color=PAPER, fontsize=8.6,
                ha="center", va="center", fontweight="bold", zorder=4)

    ax.text(left, 1.70, "bahadursk.github.io/ChemML", color=OCEAN, fontsize=10.5,
            fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(left, 1.42, "Free online edition \u00b7 open data \u00b7 CC BY 4.0 text, MIT code",
            color="#3d4f59", fontsize=8.8, ha="left", va="center", zorder=4)

    # barcode clear area: KDP prints the barcode here, so keep it white and empty
    bw, bh = 2.0, 1.2
    bx = back_x1 - 0.25 - bw
    ax.add_patch(Rectangle((bx, 0.375), bw, bh, facecolor="white",
                           edgecolor="none", zorder=5))

    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print(f"wrote {out}  {W:.3f} x {H:.3f} in  (spine {spine:.4f} in for {pages} pages)")


if __name__ == "__main__":
    main()
