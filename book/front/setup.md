# Setting Up

## The quickest route: no installation

Open any chapter and press 🚀 **Colab** or 🚀 **Binder** at the top of the page. Both run the notebook on a free server. Colab asks you to install RDKit the first time; one cell does it:

```text
!pip install -q rdkit
```

Binder reads the book's own environment file and arrives with everything already installed, but can take a few minutes to start.

## On your own machine

Install [Miniforge](https://conda-forge.org/download/) or Anaconda, then, from the folder you cloned the book into:

```bash
conda env create -f environment.yml
conda activate chemml
jupyter lab
```

That gives you Python 3.12 with RDKit, scikit-learn, pandas, NumPy, Matplotlib, seaborn, Plotly, UMAP, SHAP and py3Dmol — everything the book imports. If you prefer pip and already have Python 3.10 or newer:

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Checking that it works

Run this. If you see a structure and a number, you are ready for Chapter 1.

```python
from rdkit import Chem
from rdkit.Chem import Descriptors
m = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
print(Chem.rdBase.rdkitVersion, round(Descriptors.MolWt(m), 2))
m
```

## Building the book yourself

```bash
python tools/make_art.py          # cover, logo and social card
python tools/build_book.py        # src/*.md -> book/*.ipynb and book/_toc.yml
python tools/run_chapter.py --all # execute every chapter and report errors
jupyter-book build book           # the website, in book/_build/html
```

## If something breaks

RDKit occasionally changes a function name between releases; the version this book was built against is printed in the first cell of Chapter 1. If a cell fails, check that version first, then open an issue on the [book's GitHub repository](https://github.com/bahadursk/ChemML/issues) with the chapter, the cell and the error message.
