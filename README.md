# Molecules into Models

### Cheminformatics and Machine Learning for Molecular Discovery

[![Read the book](https://img.shields.io/badge/%F0%9F%93%96%20READ%20THE%20BOOK%20ONLINE-Click%20here-0b5d8a?style=for-the-badge)](https://bahadursk.github.io/ChemML/)
[![License: CC BY 4.0](https://img.shields.io/badge/Text-CC%20BY%204.0-5a9e6f.svg)](https://creativecommons.org/licenses/by/4.0/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-ef6a4c.svg)](LICENSE)

By **Dr. Bahadur Sk** ([ORCID 0000-0002-7098-5429](https://orcid.org/0000-0002-7098-5429)), Koneru Lakshmaiah Education Foundation.

A free, interactive Jupyter Book that takes you from a SMILES string to a model you would be willing to defend. Twenty-six runnable chapters in seven modules, for chemists and data scientists who can already write basic Python.

- **Module 1** Molecular representation and chemical data — SMILES, InChI, SMARTS, connection tables, databases, standardisation
- **Module 2** Cheminformatics toolkits and featurisation — RDKit in depth, descriptors, conformers, reactions, pipelines
- **Module 3** Descriptors, fingerprints and chemical space — ECFP, Tanimoto, clustering, diversity, PCA/t-SNE/UMAP
- **Module 4** QSAR and QSPR modelling — baselines, regularisation, ensembles, validation, applicability domain
- **Module 5** Modern ML and validation for molecules — graph models, scaffold splits, leakage, metrics, SHAP
- **Module 6** Applied cheminformatics, reliability and ethics — virtual screening, ADMET, reproducibility, provenance, bias
- **Module 7** Research frontiers — foundation models, generative design, benchmarks and open science

Every chapter runs in the browser with one click (Colab or Binder), and every number and figure in the book was produced by the code printed beside it.

## Build it yourself

```bash
conda env create -f environment.yml && conda activate chemml
python tools/make_art.py            # cover, logo and social card
python tools/build_book.py          # src/*.md -> book/*.ipynb and book/_toc.yml
python tools/run_chapter.py --all   # execute every chapter, report errors and warnings
jupyter-book build book             # website in book/_build/html
```

## How it is put together

Chapters are written once, as Jupytext MyST files in `src/`, and converted to the notebooks readers open. The outline lives in `tools/chapters.py`; `tools/build_book.py` numbers the headings, adds a Further Reading list built from the libraries each chapter actually imports, and writes the table of contents. `tools/run_chapter.py` executes a chapter and fails on errors *and* on stray warnings, so nothing ships unrun. `tools/make_art.py` draws the cover and logo from scratch.

## Licence

Code: MIT ([LICENSE](LICENSE)). Text, figures and cover art: CC BY 4.0 ([LICENSE-TEXT](LICENSE-TEXT)).

## How to cite

> Sk, B. (2026). *Molecules into Models: Cheminformatics and Machine Learning for Molecular Discovery*. Zenodo.

See [`CITATION.cff`](CITATION.cff), or the "Cite this repository" button on GitHub. Each GitHub release is archived on Zenodo, which mints the DOI.

## A note on the models in this book

Every prediction here is a teaching example. None of these models should be used to decide whether a compound is safe, effective or fit for any purpose in medicine, industry or the laboratory.
