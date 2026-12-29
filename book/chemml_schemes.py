"""Hand-built illustration helpers for the figures and cartoon structures in this book.

Every drawing in *Molecules into Models* is original and is produced by this module
plus Matplotlib and RDKit — no external image, clip art or template is used anywhere.

Two kinds of picture live here.

**Schemes** are diagrams: boxes, arrows, brackets and callouts that show how a
process fits together. Build one with :func:`scheme` to get a blank canvas, then
place parts on it with :func:`box`, :func:`arrow`, :func:`note` and friends. The
canvas is a plain Matplotlib axes with the frame removed and coordinates running
0–100 in both directions, so positions are easy to reason about: ``x=50`` is the
middle, ``y=90`` is near the top.

**Cartoon structures** are chemical drawings in a deliberately soft, chunky,
hand-drawn style: thick bonds, generous white space, friendly atom colours. They
are produced by :func:`cartoon` and :func:`cartoon_row`, which wrap RDKit's SVG
drawer. The style is there to make a structure readable at a glance in a figure,
beside a scheme — for precise work, the ordinary RDKit drawing is still better.

Import it from a notebook in ``book/`` with::

    import sys; sys.path.insert(0, str(next(p for p in [Path.cwd(), *Path.cwd().parents]
                                            if (p / "chemml_schemes.py").exists())))
    from chemml_schemes import scheme, box, arrow, cartoon

or simply ``from chemml_schemes import ...`` when the notebook runs in ``book/``.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

__all__ = ["OCEAN", "CORAL", "SAGE", "PLUM", "INK", "PAPER", "PALETTE", "TINT",
           "scheme", "box", "arrow", "note", "bracket", "band", "chip", "caption",
           "detail", "finish", "cartoon", "cartoon_row", "find_file"]

OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
INK, PAPER = "#10212b", "#fcfaf6"
PALETTE = [OCEAN, CORAL, SAGE, PLUM]

#: Pale version of each accent colour, for box fills behind dark text.
TINT = {OCEAN: "#dceaf4", CORAL: "#fde3db", SAGE: "#e0efe5", PLUM: "#eee0ea",
        INK: "#e6eaec"}

#: Friendly atom colours for cartoon structures: softer than RDKit's defaults,
#: and distinguishable in greyscale print.
CARTOON_ATOMS = {6: (0.10, 0.16, 0.20),     # carbon: near-black ink
                 7: (0.05, 0.36, 0.55),     # nitrogen: ocean
                 8: (0.85, 0.33, 0.22),     # oxygen: coral
                 16: (0.78, 0.60, 0.13),    # sulfur: amber
                 15: (0.48, 0.23, 0.43),    # phosphorus: plum
                 9: (0.35, 0.62, 0.44), 17: (0.35, 0.62, 0.44),
                 35: (0.35, 0.62, 0.44), 53: (0.35, 0.62, 0.44)}


def find_file(name: str, start: Path | None = None) -> Path:
    """Find ``name`` in this directory or any directory above it."""
    start = start or Path.cwd()
    for base in [start, *start.parents]:
        if (base / name).exists():
            return base / name
    raise FileNotFoundError(f"{name} not found at or above {start}")


# --------------------------------------------------------------------------- schemes

def scheme(width: float = 9.0, height: float = 4.2, title: str | None = None):
    """A blank canvas for a diagram, with coordinates 0–100 on both axes.

    Returns ``(fig, ax)``. The axes has no frame and no ticks, so anything drawn
    on it reads as an illustration rather than as a plot.
    """
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax._used_y = [100 if title else 92]
    if title:
        ax.text(50, 97, title, ha="center", va="top", fontsize=13,
                fontweight="bold", color=INK)
    return fig, ax


def _wrap(text, width):
    """Wrap text to ``width``, keeping any line breaks the caller wrote."""
    return "\n".join("\n".join(textwrap.wrap(line, width)) if line.strip() else line
                     for line in str(text).split("\n"))


def _used(ax, *values):
    """Record the vertical extent of something drawn, so :func:`finish` can crop."""
    getattr(ax, "_used_y", []).extend(values)


def box(ax, x, y, text, *, w=22, h=14, colour=OCEAN, fill=None, fontsize=9.5,
        bold=False, wrap=18, text_colour=None, radius=2.2, zorder=2):
    """Draw a rounded box centred on ``(x, y)`` with wrapped text inside it.

    Returns ``(x, y, w, h)`` so that arrows can be attached to its edges.
    """
    fill = TINT.get(colour, "#eceff1") if fill is None else fill
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={radius}",
                                linewidth=1.8, edgecolor=colour, facecolor=fill,
                                zorder=zorder))
    ax.text(x, y, _wrap(text, wrap), ha="center", va="center",
            fontsize=fontsize, color=text_colour or INK,
            fontweight="bold" if bold else "normal", zorder=zorder + 1)
    _used(ax, y - h / 2, y + h / 2)
    return x, y, w, h


def chip(ax, x, y, text, *, colour=CORAL, fontsize=8.5, zorder=4):
    """A small pill-shaped tag, for labelling one part of a scheme."""
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color="white", fontweight="bold", zorder=zorder + 1,
            bbox=dict(boxstyle="round,pad=0.42", facecolor=colour,
                      edgecolor="none"))
    _used(ax, y - 4, y + 4)


def arrow(ax, start, end, *, colour=INK, label=None, style="-|>", width=2.0,
          curve=0.0, label_offset=3.0, fontsize=8.5, dashed=False, zorder=3):
    """An arrow from ``start`` to ``end``, both ``(x, y)`` pairs."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style,
                                 mutation_scale=16, linewidth=width,
                                 linestyle="--" if dashed else "-",
                                 color=colour, zorder=zorder,
                                 connectionstyle=f"arc3,rad={curve}"))
    _used(ax, start[1], end[1])
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + label_offset, label, ha="center", va="bottom",
                fontsize=fontsize, color=colour, zorder=zorder + 1)


def note(ax, text, xy, xytext, *, colour=CORAL, fontsize=8.5, wrap=26,
         align="left", zorder=5):
    """A callout: a short explanation tethered to a point in the drawing."""
    ax.annotate(_wrap(text, wrap), xy=xy, xytext=xytext,
                ha=align, va="center", fontsize=fontsize, color=colour,
                zorder=zorder,
                arrowprops=dict(arrowstyle="-", color=colour, linewidth=1.2,
                                connectionstyle="arc3,rad=0.18"))
    lines = len(textwrap.wrap(text, wrap))
    _used(ax, xy[1], xytext[1] - 2.6 * lines, xytext[1] + 2.6 * lines)


def band(ax, y, text, *, colour=OCEAN, height=9, x=50, w=96, fontsize=10):
    """A full-width heading strip, for naming a stage of a multi-row scheme."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - height / 2), w, height,
                                boxstyle="round,pad=0,rounding_size=2",
                                linewidth=0, facecolor=TINT.get(colour, "#eceff1"),
                                zorder=1))
    ax.text(x - w / 2 + 2, y, text, ha="left", va="center", fontsize=fontsize,
            fontweight="bold", color=colour, zorder=2)
    _used(ax, y - height / 2, y + height / 2)


def bracket(ax, x, y0, y1, text, *, colour=PLUM, side="right", fontsize=9,
            wrap=20):
    """A curly-ish bracket spanning ``y0``–``y1``, with a label beside it."""
    tip = 2.2 if side == "right" else -2.2
    ax.plot([x, x + tip, x + tip, x], [y0, y0, y1, y1], color=colour,
            linewidth=1.6, solid_capstyle="round", zorder=3)
    ax.text(x + tip * 1.8, (y0 + y1) / 2, _wrap(text, wrap),
            ha="left" if side == "right" else "right", va="center",
            fontsize=fontsize, color=colour, zorder=3)
    _used(ax, y0, y1)


def detail(ax, x, y, text, *, colour=INK, fontsize=8.2, align="center", wrap=24):
    """Small explanatory text under a box, in the box's own colour."""
    body = _wrap(text, wrap)
    ax.text(x, y, body, ha=align, va="top", fontsize=fontsize, color=colour)
    _used(ax, y, y - 2.9 * (body.count("\n") + 1))


def finish(fig, ax, text=None, *, fontsize=8.5, colour="#4a5a63", pad=5.0):
    """Crop the canvas to what was actually drawn and add the caption under it.

    Call this last. It stops a half-empty figure from appearing when the drawing
    uses only part of the 0–100 canvas.
    """
    used = [v for v in getattr(ax, "_used_y", []) if v is not None]
    low = max(0.0, min(used) - pad) if used else 0.0
    high = min(100.0, max(used + [100.0]) + 1.0)
    if text:
        ax.text(50, low + 1.5, text, ha="center", va="bottom", fontsize=fontsize,
                color=colour, style="italic")
        low -= 4.0
    ax.set_ylim(low, high)
    fig.tight_layout()
    return fig


def caption(fig, text, *, fontsize=8.5, colour="#4a5a63"):
    """A one-line caption under the drawing, in the book's quiet grey."""
    fig.text(0.5, 0.005, text, ha="center", va="bottom", fontsize=fontsize,
             color=colour, style="italic", wrap=True)


# ------------------------------------------------------------- cartoon structures

def _cartoon_options(drawer, *, label_size, bond_width, comic):
    options = drawer.drawOptions()
    options.comicMode = comic
    options.bondLineWidth = bond_width
    options.scaleBondWidth = False
    options.minFontSize = label_size
    options.maxFontSize = label_size + 4
    options.additionalAtomLabelPadding = 0.12
    options.padding = 0.12
    options.setBackgroundColour((1, 1, 1, 0))
    options.setAtomPalette(CARTOON_ATOMS)
    options.highlightBondWidthMultiplier = 20
    return options


def cartoon(smiles_or_mol, *, size=(320, 250), highlight=None,
            highlight_colour=CORAL, label_size=16, bond_width=4, comic=True,
            legend=""):
    """One structure, drawn in the book's soft cartoon style.

    ``highlight`` may be a SMARTS pattern; every atom and bond it matches is
    washed in a pale version of ``highlight_colour``. Returns an SVG string,
    which a notebook displays when wrapped in ``IPython.display.SVG``.
    """
    mol = (Chem.MolFromSmiles(smiles_or_mol) if isinstance(smiles_or_mol, str)
           else smiles_or_mol)
    if mol is None:
        raise ValueError(f"could not parse {smiles_or_mol!r}")
    mol = Chem.Mol(mol)
    if not mol.GetNumConformers():
        AllChem.Compute2DCoords(mol)
    atoms, bonds = [], []
    if highlight:
        pattern = Chem.MolFromSmarts(highlight)
        if pattern is None:
            raise ValueError(f"could not parse SMARTS {highlight!r}")
        for match in mol.GetSubstructMatches(pattern):
            atoms.extend(match)
            for bond in mol.GetBonds():
                if bond.GetBeginAtomIdx() in match and bond.GetEndAtomIdx() in match:
                    bonds.append(bond.GetIdx())
    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    _cartoon_options(drawer, label_size=label_size, bond_width=bond_width,
                     comic=comic)
    tint = TINT.get(highlight_colour, "#fde3db").lstrip("#")
    rgb = tuple(int(tint[i:i + 2], 16) / 255 for i in (0, 2, 4))
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol, legend=legend,
        highlightAtoms=sorted(set(atoms)) or None,
        highlightBonds=sorted(set(bonds)) or None,
        highlightAtomColors={a: rgb for a in set(atoms)} or None,
        highlightBondColors={b: rgb for b in set(bonds)} or None)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def cartoon_row(items, *, size=(250, 210), per_row=4, highlight=None, **kwargs):
    """A row of cartoon structures with captions underneath.

    ``items`` is a mapping of caption to SMILES, or a list of ``(caption, smiles)``
    pairs. Returns one SVG string holding the whole row, so it can be displayed
    as a single figure.
    """
    pairs = list(items.items()) if isinstance(items, dict) else list(items)
    width, height = size
    rows = (len(pairs) + per_row - 1) // per_row
    columns = min(len(pairs), per_row)
    parts = []
    for index, (legend, smiles) in enumerate(pairs):
        svg = cartoon(smiles, size=size, highlight=highlight, legend="", **kwargs)
        body = svg.split(">", 1)[1] if svg.startswith("<?xml") else svg
        body = body[body.index("<svg"):] if "<svg" in body else body
        inner = body.split(">", 1)[1].rsplit("</svg>", 1)[0]
        x, y = (index % per_row) * width, (index // per_row) * (height + 26)
        parts.append(
            f'<g transform="translate({x},{y})">{inner}'
            f'<text x="{width / 2}" y="{height + 16}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13" fill="{INK}">{legend}</text></g>')
    total_w, total_h = columns * width, rows * (height + 26)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" '
            f'height="{total_h}" viewBox="0 0 {total_w} {total_h}">'
            + "".join(parts) + "</svg>")
