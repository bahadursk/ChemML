"""Turn `src/*.md` into the notebooks of the book, and write `book/_toc.yml`.

    python tools/build_book.py            # all chapters
    python tools/build_book.py 01 11      # only chapters whose name starts with these

A chapter is written once, as a Jupytext MyST file in `src/`. This script
numbers its headings, appends a Further Reading list built from the libraries
the chapter actually imports, and writes `book/<module>/<name>.ipynb`.
Chapters with no source yet get a placeholder, so the site always builds.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import hashlib

import jupytext
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from chapters import APPENDICES, PARTS, TRACK_BADGE  # noqa: E402

BOOK, SRC = ROOT / "book", ROOT / "src"
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}

# Official documentation for every library the book imports.
DOCS = {
    "rdkit": ("RDKit: Getting Started in Python", "https://www.rdkit.org/docs/GettingStartedInPython.html"),
    "numpy": ("NumPy documentation", "https://numpy.org/doc/stable/"),
    "pandas": ("pandas user guide", "https://pandas.pydata.org/docs/user_guide/"),
    "matplotlib": ("Matplotlib tutorials", "https://matplotlib.org/stable/tutorials/index.html"),
    "seaborn": ("seaborn tutorial", "https://seaborn.pydata.org/tutorial.html"),
    "plotly": ("Plotly for Python", "https://plotly.com/python/"),
    "sklearn": ("scikit-learn user guide", "https://scikit-learn.org/stable/user_guide.html"),
    "scipy": ("SciPy user guide", "https://docs.scipy.org/doc/scipy/tutorial/"),
    "shap": ("SHAP documentation", "https://shap.readthedocs.io/"),
    "umap": ("UMAP documentation", "https://umap-learn.readthedocs.io/"),
    "py3Dmol": ("py3Dmol on PyPI", "https://pypi.org/project/py3Dmol/"),
    "torch": ("PyTorch tutorials", "https://pytorch.org/tutorials/"),
    "chembl_webresource_client": ("ChEMBL web services",
                                  "https://chembl.gitbook.io/chembl-interface-documentation/web-services"),
    "pubchempy": ("PubChemPy documentation", "https://pubchempy.readthedocs.io/"),
}
PLAIN = {"summary", "exercises", "further reading", "what you will learn"}


def imported_modules(nb) -> list[str]:
    """Top-level libraries the notebook imports, in order of first appearance."""
    found: list[str] = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for m in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z_][\w]*)", cell.source, re.M):
            name = m.group(1)
            if name in DOCS and name not in found:
                found.append(name)
    return found


def number_headings(nb, number: int):
    """`# Title` -> `# Chapter N: Title`; `## Section` -> `## N.k Section`."""
    section, fenced = 0, False
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        out = []
        for line in cell.source.split("\n"):
            if line.lstrip().startswith(("```", ":::")):
                fenced = not fenced
                out.append(line)
                continue
            head = None if fenced else re.match(r"^(#{1,2}) (\S.*)$", line)
            if head:
                hashes, text = head.groups()
                if hashes == "#" and not text.startswith("Chapter "):
                    line = f"# Chapter {number}: {text}"
                elif hashes == "##" and text.strip().lower() not in PLAIN:
                    section += 1
                    line = f"## {number}.{section} {text}"
            out.append(line)
        cell.source = "\n".join(out)
        fenced = False
    return nb


def add_further_reading(nb):
    """Insert a Further Reading cell just before the exercises."""
    mods = imported_modules(nb)
    if not mods:
        return nb
    lines = ["## Further Reading", ""]
    lines += [f"- [{DOCS[m][0]}]({DOCS[m][1]})" for m in mods]
    lines.append("- Every work cited in this chapter is listed in full in the "
                 "[References](../appendices/A5_references.md).")
    cell = nbformat.v4.new_markdown_cell("\n".join(lines))
    for i, c in enumerate(nb.cells):
        if c.cell_type == "markdown" and re.match(r"^## (\d+\.\d+ )?Exercises", c.source):
            nb.cells.insert(i, cell)
            return nb
    nb.cells.append(cell)
    return nb


def stable_cell_ids(nb, name):
    """Give every cell an id derived from its content, so that rebuilding a
    chapter that has not changed produces a byte-identical notebook."""
    for index, cell in enumerate(nb.cells):
        digest = hashlib.sha1(f"{name}:{index}:{cell.source}".encode()).hexdigest()
        cell["id"] = digest[:8]
    return nb

def placeholder(title: str, track: int, topics: list[str]):
    body = "\n".join(f"- {t}" for t in topics)
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(
        f"# {title}\n\n"
        f"```{{admonition}} {TRACK_BADGE[track]}\n:class: track-{track}\n"
        "This chapter is in preparation. Its planned sections are listed below.\n```\n\n"
        f"## What you will learn\n\n{body}\n")]
    nb.metadata["kernelspec"] = KERNEL
    return nb


def build(only: list[str] | None = None) -> None:
    toc = ["format: jb-book", "root: intro", "parts:",
           "  - caption: Start Here", "    chapters:",
           "      - file: front/preface",
           "      - file: front/how_to_use",
           "      - file: front/setup"]
    for part in PARTS:
        toc += [f'  - caption: "{part["caption"]}"', "    chapters:"]
        (BOOK / part["dir"]).mkdir(parents=True, exist_ok=True)
        for name, title, track, topics in part["chapters"]:
            out = BOOK / part["dir"] / f"{name}.ipynb"
            src = SRC / f"{name}.md"
            wanted = only is None or any(name.startswith(p) for p in only)
            if src.exists() and wanted:
                nb = jupytext.read(src, fmt="md:myst")
                nb = add_further_reading(number_headings(nb, int(name.split("_")[0])))
                nb.metadata["kernelspec"] = KERNEL
                nb.metadata.pop("jupytext", None)
                nbformat.write(stable_cell_ids(nb, name), out)
                print("built     ", out.relative_to(ROOT))
            elif not out.exists():
                nbformat.write(placeholder(title, track, topics), out)
                print("placeholder", out.relative_to(ROOT))
            toc.append(f"      - file: {part['dir']}/{name}")
    toc += ["  - caption: Appendices", "    chapters:"]
    (BOOK / "appendices").mkdir(exist_ok=True)
    for name, title in APPENDICES:
        path = BOOK / "appendices" / f"{name}.md"
        if not path.exists():
            path.write_text(f"# {title}\n\n*In preparation.*\n")
        toc.append(f"      - file: appendices/{name}")
    (BOOK / "_toc.yml").write_text("\n".join(toc) + "\n")
    print("wrote      book/_toc.yml")


if __name__ == "__main__":
    build(sys.argv[1:] or None)
