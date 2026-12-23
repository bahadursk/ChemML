"""Draw the book's own artwork from scratch: logo, cover and social card.

    python tools/make_art.py

Everything here is original vector drawing with Matplotlib, using RDKit only to
lay out molecular graphs. No external image is used anywhere.

The motif is the book's argument in one picture: a molecular graph on the left
dissolving, atom by atom, into the grid of numbers a model actually sees.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from rdkit import Chem
from rdkit.Chem import AllChem

OUT = Path(__file__).resolve().parents[1] / "book" / "_static"
OUT.mkdir(parents=True, exist_ok=True)

OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
INK, PAPER = "#10212b", "#fcfaf6"
PALETTE = [OCEAN, CORAL, SAGE, PLUM]

# A molecule with rings, a branch and heteroatoms: it reads well as a graph.
MOTIF = "CC(=O)Nc1ccc(Oc2ccncc2)cc1"


def layout(smiles: str) -> tuple[Chem.Mol, np.ndarray]:
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    xy = mol.GetConformer().GetPositions()[:, :2]
    return mol, xy - xy.mean(0)


def draw_graph(ax, mol, xy, *, fade_from=None, lw=2.4, node=0.17):
    """Draw a molecule as a node-and-edge graph, optionally fading to the right."""
    span = np.ptp(xy[:, 0]) or 1.0

    def alpha(x):
        if fade_from is None:
            return 1.0
        t = (x - (xy[:, 0].min() + fade_from * span)) / (span * (1 - fade_from) + 1e-9)
        return float(np.clip(1.0 - t, 0.06, 1.0))

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        (x1, y1), (x2, y2) = xy[i], xy[j]
        a = alpha((x1 + x2) / 2)
        offs = [0.0]
        if bond.GetBondTypeAsDouble() >= 2 and not bond.GetIsAromatic():
            offs = [-0.07 * span / 3, 0.07 * span / 3]
        for off in offs:
            dx, dy = y2 - y1, x1 - x2
            n = np.hypot(dx, dy) or 1.0
            ax.plot([x1 + off * dx / n, x2 + off * dx / n],
                    [y1 + off * dy / n, y2 + off * dy / n],
                    color=INK, lw=lw, alpha=a, solid_capstyle="round", zorder=2)
    colours = {"N": PLUM, "O": CORAL, "S": SAGE, "Cl": SAGE, "F": SAGE}
    for atom, (x, y) in zip(mol.GetAtoms(), xy):
        c = colours.get(atom.GetSymbol(), OCEAN)
        ax.add_patch(Circle((x, y), node, color=c, alpha=alpha(x), zorder=3, lw=0))


def bit_grid(ax, x0, y0, w, h, rows=9, cols=7, seed=11):
    """A fingerprint-like grid of cells: the numbers a model consumes."""
    rng = np.random.default_rng(seed)
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            on = rng.random() < 0.42
            colour = PALETTE[(r + 2 * c) % 4] if on else "#dfe5e8"
            ax.add_patch(FancyBboxPatch(
                (x0 + c * cw + cw * 0.12, y0 + r * ch + ch * 0.12),
                cw * 0.76, ch * 0.76,
                boxstyle="round,pad=0,rounding_size=0.02",
                facecolor=colour, edgecolor="none",
                alpha=0.95 if on else 0.55, zorder=3))


def canvas(figsize, dpi):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.set_axis_off()
    return fig, ax


def make_logo():
    """Square mark: one ring of the motif turning into four bits."""
    fig, ax = canvas((2.4, 2.4), 200)
    mol, xy = layout("c1ccncc1")
    xy = xy * 0.9 - np.array([1.1, 0.0])
    draw_graph(ax, mol, xy, lw=4.0, node=0.22)
    for k in range(4):
        ax.add_patch(FancyBboxPatch((0.6 + (k % 2) * 0.75, -0.75 + (k // 2) * 0.75), 0.6, 0.6,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=PALETTE[k], edgecolor="none", zorder=3))
    ax.set(xlim=(-2.4, 2.4), ylim=(-2.4, 2.4), aspect="equal")
    fig.savefig(OUT / "logo.png", bbox_inches="tight", facecolor=PAPER, transparent=False)
    plt.close(fig)


def make_logo_title():
    """Wide mark with the short title, used in the website sidebar."""
    fig, ax = canvas((7.2, 1.7), 200)
    mol, xy = layout("c1ccccc1O")
    draw_graph(ax, mol, xy * 0.55 - np.array([4.6, 0.0]), lw=3.0, node=0.14)
    ax.text(-3.2, 0.18, "Molecules into Models", color=OCEAN, fontsize=25,
            fontweight="bold", va="center", ha="left")
    ax.text(-3.15, -0.52, "cheminformatics · machine learning · molecules",
            color=PLUM, fontsize=10.5, va="center", ha="left", style="italic")
    ax.set(xlim=(-5.4, 5.4), ylim=(-1.1, 1.1), aspect="equal")
    fig.savefig(OUT / "logo_title.png", bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def make_cover(name="cover.png", figsize=(6.4, 9.6), with_strap=True):
    fig, ax = canvas(figsize, 200)
    ax.set(xlim=(0, 10), ylim=(0, 15), aspect="equal")

    # banner
    ax.add_patch(FancyBboxPatch((0.0, 11.2), 10, 3.8, boxstyle="square,pad=0",
                                facecolor=OCEAN, edgecolor="none", zorder=1))
    ax.text(5, 13.55, "MOLECULES", color=PAPER, fontsize=37, fontweight="bold",
            ha="center", va="center", zorder=4)
    ax.text(5, 12.55, "INTO MODELS", color="#ffd9c9", fontsize=37, fontweight="bold",
            ha="center", va="center", zorder=4)
    ax.plot([2.2, 7.8], [11.95, 11.95], color=CORAL, lw=3, zorder=4)
    ax.text(5, 11.55, "Cheminformatics and Machine Learning for Molecular Discovery",
            color=PAPER, fontsize=9.6, ha="center", va="center", zorder=4)

    # the motif: graph dissolving into a grid
    mol, xy = layout(MOTIF)
    scale = 5.2 / (np.ptp(xy[:, 0]) or 1)
    draw_graph(ax, mol, xy * scale + np.array([3.5, 7.9]), fade_from=0.55, lw=2.6, node=0.16)
    bit_grid(ax, 6.9, 6.1, 2.8, 3.6, rows=9, cols=7)
    ax.annotate("", xy=(6.75, 7.9), xytext=(5.95, 7.9),
                arrowprops=dict(arrowstyle="-|>", color=PLUM, lw=2.2, shrinkA=0, shrinkB=0))

    # a learning curve, drawn from a smooth function so it is honest about being decorative
    x = np.linspace(0, 1, 200)
    for k, (c, amp) in enumerate(zip([OCEAN, CORAL, SAGE], [1.0, 0.82, 0.64])):
        ax.plot(0.9 + 8.2 * x, 2.6 + 1.9 * amp * (1 - np.exp(-3.4 * x)) - 0.12 * k,
                color=c, lw=2.6, alpha=0.9, solid_capstyle="round")
    ax.text(0.9, 4.95, "predict · validate · decide", color=PLUM, fontsize=11.5,
            style="italic", ha="left")
    ax.plot([0.9, 9.1], [4.6, 4.6], color="#c9d4da", lw=1.2)

    ax.text(5, 1.55, "DR. BAHADUR SK", color=INK, fontsize=15, fontweight="bold",
            ha="center", va="center")
    if with_strap:
        ax.text(5, 0.95, "a free, runnable Jupyter Book", color=PLUM, fontsize=10,
                ha="center", va="center", style="italic")
    fig.savefig(OUT / name, bbox_inches="tight", facecolor=PAPER, pad_inches=0)
    plt.close(fig)


def make_social_card():
    fig, ax = canvas((12.0, 6.3), 100)
    ax.set(xlim=(0, 24), ylim=(0, 12.6), aspect="equal")
    ax.add_patch(FancyBboxPatch((0, 0), 24, 12.6, boxstyle="square,pad=0",
                                facecolor=PAPER, edgecolor="none"))
    ax.add_patch(FancyBboxPatch((0, 10.4), 24, 2.2, boxstyle="square,pad=0",
                                facecolor=OCEAN, edgecolor="none"))
    ax.text(1.0, 11.5, "Molecules into Models", color=PAPER, fontsize=26,
            fontweight="bold", va="center")
    ax.text(1.0, 8.9, "Cheminformatics and Machine Learning for Molecular Discovery",
            color=PLUM, fontsize=15, va="center")
    ax.text(1.0, 7.8, "Dr. Bahadur Sk  ·  free, open, every chapter runnable",
            color=INK, fontsize=11, va="center")
    mol, xy = layout(MOTIF)
    scale = 12.0 / (np.ptp(xy[:, 0]) or 1)
    draw_graph(ax, mol, xy * scale + np.array([7.2, 4.0]), fade_from=0.45, lw=2.2, node=0.15)
    bit_grid(ax, 14.6, 1.6, 4.4, 4.8, rows=8, cols=6, seed=5)
    for k, label in enumerate(["SMILES", "descriptors", "QSAR", "validation"]):
        ax.add_patch(FancyBboxPatch((1.0 + k * 3.1, 1.9), 2.7, 0.9,
                                    boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor=PALETTE[k], edgecolor="none", alpha=0.92))
        ax.text(2.35 + k * 3.1, 2.35, label, color=PAPER, fontsize=9.5,
                ha="center", va="center", fontweight="bold")
    fig.savefig(OUT / "social_card.png", bbox_inches="tight", facecolor=PAPER, pad_inches=0.1)
    plt.close(fig)


if __name__ == "__main__":
    make_logo()
    make_logo_title()
    make_cover()
    make_social_card()
    for f in ("logo.png", "logo_title.png", "cover.png", "social_card.png"):
        print("wrote book/_static/" + f)
