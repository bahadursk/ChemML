"""Execute chapter sources and report any error, so nothing ships unrun.

    python tools/run_chapter.py 01_molecules_as_text
    python tools/run_chapter.py --all

Warnings printed by the code are shown too: a chapter is only finished when it
runs clean. With SAVE_DIR set, the executed notebook is written there.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run(name: str) -> bool:
    path = SRC / f"{name}.md"
    nb = jupytext.read(path, fmt="md:myst")
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT / "book")}})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            client.execute()
    except Exception as exc:  # noqa: BLE001 - we want the message, whatever it is
        print(f"FAIL  {name}\n{str(exc)[-2000:]}\n")
        return False
    noisy = [out.text for cell in nb.cells for out in cell.get("outputs", [])
             if out.get("output_type") == "stream" and out.get("name") == "stderr"]
    if noisy:
        print(f"WARN  {name}: stderr output\n" + "".join(noisy)[-1500:])
    print(f"OK    {name}  ({sum(c.cell_type == 'code' for c in nb.cells)} code cells)")
    if os.environ.get("SAVE_DIR"):
        out = Path(os.environ["SAVE_DIR"]) / f"{name}.ipynb"
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
        print(f"      saved {out}")
    return not noisy


if __name__ == "__main__":
    names = ([p.stem for p in sorted(SRC.glob("*.md"))]
             if sys.argv[1:2] == ["--all"] else sys.argv[1:])
    sys.exit(0 if all([run(n) for n in names]) else 1)
