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
           "detail", "finish", "cartoon", "cartoon_row", "find_file",
           "molecule", "icon", "tip"]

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
    low = min(used) - pad if used else 0.0
    high = max(used + [100.0]) + 1.0   # the title lives just above 100
    if text:
        ax.text(50, low - 1.5, text, ha="center", va="bottom", fontsize=fontsize,
                color=colour, style="italic")
        low -= 5.5
    ax.set_ylim(low, high)
    fig.tight_layout()
    fig.canvas.draw()
    for draw in getattr(ax, "_deferred", []):   # molecules and icons need the final scale
        draw()
    # returns nothing on purpose: a returned figure would be displayed twice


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


# ---------------------------------------------------------------- molecules and icons
def _defer(ax, draw):
    if not hasattr(ax, "_deferred"):
        ax._deferred = []
    ax._deferred.append(draw)


def _points_per_unit(ax):
    """How many printer's points one canvas unit spans, across and up."""
    window = ax.get_window_extent()
    scale = 72.0 / ax.figure.dpi
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return window.width * scale / (x1 - x0), window.height * scale / (y1 - y0)


def molecule(ax, x, y, smiles, *, w=22, h=26, highlight=None, highlight_colour=CORAL,
             label=None, colour=INK, labels=True, fontsize=8.5, max_bond=26, zorder=5):
    """A ball-and-stick cartoon molecule centred on (x, y) inside a scheme.

    Carbon atoms are small dark balls; every other element is a larger coloured
    ball carrying its symbol. Atoms matching the ``highlight`` SMARTS get a halo.
    """
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else Chem.Mol(smiles)
    if mol is None:
        raise ValueError(f"cannot draw {smiles!r}")
    rdDepictor.Compute2DCoords(mol)
    rdDepictor.StraightenDepiction(mol)
    Chem.Kekulize(mol, clearAromaticFlags=False)
    xyz = mol.GetConformer().GetPositions()[:, :2]
    marked = set()
    if highlight:
        for match in mol.GetSubstructMatches(Chem.MolFromSmarts(highlight)):
            marked.update(match)
    _used(ax, y - h / 2 - (5 if label else 0), y + h / 2)
    if label:
        ax.text(x, y - h / 2 - 1, _wrap(label, 30), ha="center", va="top",
                fontsize=fontsize, color=colour, zorder=zorder + 5)
        _used(ax, y - h / 2 - 1 - 3.6 * (_wrap(label, 30).count("\n") + 1))

    def draw():
        px, py = _points_per_unit(ax)
        low, high = xyz.min(0), xyz.max(0)
        span = high - low
        pts = min((w * px) / (span[0] + 1.0), (h * py) / (span[1] + 1.0), max_bond / 1.5)
        mid = (low + high) / 2
        at = [(x + (cx - mid[0]) * pts / px, y + (cy - mid[1]) * pts / py) for cx, cy in xyz]
        ring = mol.GetRingInfo()
        width = max(1.4, pts * 0.13)
        for i in marked:
            ax.scatter(*at[i], s=(pts * 1.25) ** 2, color=TINT.get(highlight_colour, "#fde3db"),
                       zorder=zorder, linewidths=0)
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            order = int(bond.GetBondTypeAsDouble())
            dx, dy = xyz[j] - xyz[i]
            length = (dx * dx + dy * dy) ** 0.5 or 1.0
            nx, ny = -dy / length, dx / length
            offsets = {1: [0.0], 2: [-0.13, 0.13], 3: [-0.2, 0.0, 0.2]}.get(order, [0.0])
            tone = highlight_colour if i in marked and j in marked else "#5d6d76"
            for off in offsets:
                sx, sy = nx * off * pts / px, ny * off * pts / py
                ax.plot([at[i][0] + sx, at[j][0] + sx], [at[i][1] + sy, at[j][1] + sy],
                        color=tone, lw=width * (0.75 if order > 1 else 1.0),
                        solid_capstyle="round", zorder=zorder + 1)
        for atom in mol.GetAtoms():
            i, z = atom.GetIdx(), atom.GetAtomicNum()
            carbon = z == 6 and not atom.GetFormalCharge()
            size = pts * (0.38 if carbon else 0.74)
            tone = CARTOON_ATOMS.get(z, (0.45, 0.45, 0.5))
            ax.scatter(*at[i], s=size ** 2, color=[tone], edgecolors="white",
                       linewidths=max(0.5, pts * 0.025), zorder=zorder + 2)
            edge, glint = (0.2, 0.24) if carbon or not labels else (0.29, 0.13)
            ax.scatter(at[i][0] - size * edge / px, at[i][1] + size * edge / py,
                       s=(size * glint) ** 2, color="white", alpha=0.55, linewidths=0,
                       zorder=zorder + 3)
            if labels and not carbon:
                hs = atom.GetTotalNumHs()
                sign = {1: "+", -1: "–"}.get(atom.GetFormalCharge(), "")
                text = atom.GetSymbol() + ("" if not hs else "H" if hs == 1 else f"H$_{hs}$")
                text += f"$^{{{sign}}}$" if sign else ""
                ax.text(*at[i], text, ha="center", va="center_baseline", color="white",
                        fontweight="bold", zorder=zorder + 4,
                        fontsize=max(3.5, size * (0.62 if not hs and not sign else 0.40)))

    _defer(ax, draw)


def tip(ax, x, y, text, *, w=80, colour=CORAL, fontsize=9, wrap=90, h=None):
    """The take-home sentence of a figure, on a tinted strip."""
    body = _wrap(text, wrap)
    height = h or 3.0 + 4.0 * (body.count("\n") + 1)
    box(ax, x, y, body, w=w, h=height, colour=TINT.get(colour, "#fde3db"),
        fill=TINT.get(colour, "#fde3db"), fontsize=fontsize, wrap=wrap, text_colour=INK)


def icon(ax, x, y, name, *, size=11, colour=OCEAN, label=None, fontsize=8.5, zorder=6):
    """A small flat pictogram. ``size`` is its width in canvas units."""
    from matplotlib import patches as mp
    from matplotlib.path import Path as MplPath
    from matplotlib.transforms import Affine2D

    tint = TINT.get(colour, "#e6eaec")
    half = size * 1.05
    _used(ax, y - half, y + half)
    if label:
        body = _wrap(label, 24)
        ax.text(x, y - half - 1, body, ha="center", va="top", fontsize=fontsize, color=colour)
        _used(ax, y - half - 1 - 3.6 * (body.count("\n") + 1))

    def draw():
        px, py = _points_per_unit(ax)
        tf = Affine2D().scale(size, size * px / py).translate(x, y) + ax.transData
        lw = 1.8

        def add(patch, z=0):
            patch.set_transform(tf)
            patch.set_zorder(zorder + z)
            patch.set_clip_on(False)
            ax.add_patch(patch)

        def poly(points, fill=tint, z=0, edge=colour, closed=True):
            add(mp.Polygon(points, closed=closed, facecolor=fill, edgecolor=edge, lw=lw,
                           joinstyle="round", fill=fill != "none"), z)

        def line(points, z=1, edge=colour, width=lw):
            add(mp.PathPatch(MplPath(points), facecolor="none", edgecolor=edge, lw=width,
                             capstyle="round", joinstyle="round"), z)

        def disc(cx, cy, r, fill=tint, z=1, edge=colour):
            add(mp.Circle((cx, cy), r, facecolor=fill, edgecolor=edge, lw=lw), z)

        if name == "flask":
            poly([(-.12, .5), (-.12, .15), (-.42, -.42), (.42, -.42), (.12, .15), (.12, .5)], "white")
            poly([(-.27, -.13), (-.42, -.42), (.42, -.42), (.27, -.13)], colour, 1)
            line([(-.2, .5), (.2, .5)], 2)
            disc(-.08, -.28, .05, "white", 3, "white"); disc(.12, -.22, .035, "white", 3, "white")
        elif name == "database":
            add(mp.Rectangle((-.38, -.36), .76, .72, facecolor=tint, edgecolor="none"))
            line([(-.38, .36), (-.38, -.36)]); line([(.38, .36), (.38, -.36)])
            for cy in (-.36, -.12, .12):
                add(mp.Arc((0, cy), .76, .24, theta1=180, theta2=360, edgecolor=colour, lw=lw), 1)
            add(mp.Ellipse((0, .36), .76, .24, facecolor="white", edgecolor=colour, lw=lw), 2)
        elif name == "document":
            poly([(-.34, .48), (.14, .48), (.34, .28), (.34, -.48), (-.34, -.48)], "white")
            poly([(.14, .48), (.14, .28), (.34, .28)], tint, 1)
            for cy, end in ((.12, .2), (-.04, .2), (-.2, .2), (-.34, .02)):
                line([(-.2, cy), (end, cy)])
        elif name == "magnifier":
            line([(.14, -.14), (.44, -.44)], 0, width=5); disc(-.1, .1, .33, "white")
            line([(-.28, .14), (-.2, .26)], 2)
        elif name == "network":
            layers = [(-.4, (.3, 0, -.3)), (0, (.4, .13, -.13, -.4)), (.4, (.18, -.18))]
            for (xa, ya), (xb, yb) in zip(layers, layers[1:]):
                for a in ya:
                    for b in yb:
                        line([(xa, a), (xb, b)], 0, width=0.7)
            for (cx, ys), fill in zip(layers, ("white", colour, "white")):
                for cy in ys:
                    disc(cx, cy, .09, fill, 2)
        elif name == "tree":
            for a, b in (((0, .4), (-.26, 0)), ((0, .4), (.26, 0)), ((-.26, 0), (-.42, -.4)),
                         ((-.26, 0), (-.12, -.4)), ((.26, 0), (.12, -.4)), ((.26, 0), (.42, -.4))):
                line([a, b], 0)
            for cx, cy, fill in ((0, .4, colour), (-.26, 0, tint), (.26, 0, tint), (-.42, -.4, "white"),
                                 (-.12, -.4, "white"), (.12, -.4, "white"), (.42, -.4, "white")):
                disc(cx, cy, .1, fill, 2)
        elif name == "chart":
            line([(-.44, .46), (-.44, -.42), (.46, -.42)])
            for cx, top in ((-.26, -.1), (0, .14), (.26, .38)):
                add(mp.Rectangle((cx - .09, -.42), .18, top + .42, facecolor=tint,
                                 edgecolor=colour, lw=lw))
        elif name == "laptop":
            poly([(-.36, .34), (.36, .34), (.36, -.16), (-.36, -.16)], "white")
            poly([(-.5, -.34), (.5, -.34), (.38, -.16), (-.38, -.16)], tint)
            line([(-.22, .18), (-.1, .08), (-.22, -.02)]); line([(0, -.02), (.18, -.02)])
        elif name == "person":
            add(mp.Wedge((0, -.44), .4, 0, 180, facecolor=tint, edgecolor=colour, lw=lw))
            disc(0, .2, .22, "white")
        elif name == "warning":
            poly([(0, .44), (.48, -.4), (-.48, -.4)])
            line([(0, .16), (0, -.12)], 2, width=3); disc(0, -.27, .025, colour, 2)
        elif name in ("tick", "cross"):
            disc(0, 0, .42, colour, 0)
            if name == "tick":
                line([(-.2, 0), (-.05, -.16), (.22, .18)], 2, "white", 3)
            else:
                line([(-.16, .16), (.16, -.16)], 2, "white", 3)
                line([(-.16, -.16), (.16, .16)], 2, "white", 3)
        elif name == "target":
            for r, fill in ((.46, tint), (.3, "white"), (.14, colour)):
                disc(0, 0, r, fill)
        elif name == "lock":
            add(mp.Arc((0, .08), .42, .66, theta1=0, theta2=180, edgecolor=colour, lw=3))
            poly([(-.34, .1), (.34, .1), (.34, -.44), (-.34, -.44)], tint, 1)
            disc(0, -.13, .06, colour, 2); line([(0, -.16), (0, -.28)], 2, width=2.5)
        elif name == "funnel":
            poly([(-.46, .42), (.46, .42), (.1, -.04), (.1, -.44), (-.1, -.3), (-.1, -.04)])
        elif name == "gear":
            from math import cos, pi, sin
            pts = []
            for k in range(8):
                for da, r in ((-.24, .33), (-.15, .46), (.15, .46), (.24, .33)):
                    ang = k * pi / 4 + da
                    pts.append((r * cos(ang), r * sin(ang)))
            poly(pts); disc(0, 0, .14, "white")
        elif name == "clock":
            disc(0, 0, .44, "white"); line([(0, .26), (0, 0), (.18, -.1)], 2, width=2.4)
        elif name == "protein":
            poly([(-.45, .1), (-.35, .4), (-.12, .46), (-.1, .16), (.1, .1), (.16, .44), (.4, .36),
                  (.47, 0), (.32, -.38), (0, -.46), (-.34, -.36)], tint)
            line([(-.28, -.12), (-.14, -.24), (0, -.12), (.14, -.24), (.28, -.12)])
        elif name == "pill":
            add(mp.FancyBboxPatch((-.26, -.02), .52, .04, boxstyle="round,pad=.18",
                                  facecolor="white", edgecolor=colour, lw=lw))
            add(mp.FancyBboxPatch((-.26, -.02), .24, .04, boxstyle="round,pad=.18",
                                  facecolor=colour, edgecolor=colour, lw=lw), 1)
        else:
            raise ValueError(f"no icon called {name!r}")

    _defer(ax, draw)
