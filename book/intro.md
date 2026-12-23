# Molecules into Models

```{image} _static/social_card.png
:alt: "Molecules into Models: a molecular graph dissolving into the grid of numbers a model sees, with the four stages SMILES, descriptors, QSAR and validation"
:width: 100%
```

## Cheminformatics and machine learning for molecular discovery

*Molecules into Models* is a free, interactive course in cheminformatics and molecular machine learning. It starts with a SMILES string and finishes at the research frontier, and it insists on the part that is usually left out: deciding whether the model you built is any good, and saying where it should not be used.

Every chapter is a Jupyter notebook. Read it here, or press 🚀 at the top of any chapter to run it in **Google Colab** or **Binder** with nothing installed. Every table, number and figure in the book was produced by running the code printed beside it.

## Who it is for

Chemists, materials scientists, pharmacologists and data scientists who work with molecules and who can already write basic Python. No prior cheminformatics or machine learning is assumed. The reading paths in [How to Use This Book](front/how_to_use.md) suggest where to start if you are new, if you already use RDKit, if you need a model this week, or if you are reviewing someone else's.

## What makes it different

- **Representation taken seriously.** A quarter of the book is about what a molecule *is* in a computer, because that is where most silent errors begin.
- **Validation as a subject, not a footnote.** Scaffold splits, leakage, y-randomisation, calibration and the applicability domain each get the room they need.
- **Honest comparisons.** Deep models are introduced beside the descriptor baselines they have to beat, with the published evidence for when each one wins.
- **Reliability and ethics in the workflow.** Provenance, bias, reproducibility and regulatory expectations appear where the decisions are made, not in an afterword.
- **Everything original and open.** All text, code and figures are original and openly licensed. Datasets are synthetic and labelled as such, or openly licensed and credited.

## The chapters

| Ch. | Title | Track | What it covers |
|---|---|:-:|---|
| | **Module 1 · Molecular Representation and Chemical Data** | | |
| 1 | [Molecules as Text: SMILES and the Molecular Graph](m1_representation/01_molecules_as_text.ipynb) | 🔵 | How a SMILES string encodes a graph; Reading and writing SMILES with RDKit; Canonical SMILES and de-duplicating a compound list |
| 2 | [Identifiers and Patterns: InChI, InChIKey and SMARTS](m1_representation/02_identifiers_smarts.ipynb) | 🔵 | InChI layers and what each one records; InChIKey as a database key, and its collisions; Choosing between canonical SMILES and InChIKey |
| 3 | [Connection Tables and Files: MOL, SDF and Friends](m1_representation/03_file_formats.ipynb) | 🔵 | The V2000 connection table, block by block; Reading and writing SDF with properties; Coordinates, hydrogens and bond blocks |
| 4 | [Chemical Databases and Standardising What They Give You](m1_representation/04_databases_standardisation.ipynb) | 🟠 | PubChem, ChEMBL and ZINC: what each is for; Querying records and respecting the terms of use; Salts, solvates and the parent structure |
| | **Module 2 · Cheminformatics Toolkits and Molecular Featurisation** | | |
| 5 | [RDKit Fundamentals: Reading, Sanitising, Manipulating](m2_toolkits/05_rdkit_fundamentals.ipynb) | 🔵 | What sanitisation actually does; Partial sanitisation and salvaging broken records; Editing molecules: RWMol, fragments and attachment points |
| 6 | [From Structure to Numbers: 2D and 3D Descriptors](m2_toolkits/06_descriptors_conformers.ipynb) | 🟠 | Computing descriptor sets in bulk; What a 3D descriptor needs that a 2D one does not; Conformer generation with ETKDG |
| 7 | [Substructure Search and Reactions in Code](m2_toolkits/07_substructure_reactions.ipynb) | 🟠 | Exact, substructure and fragment matching; Ring and aromaticity traps in queries; Reaction SMARTS and running transformations |
| 8 | [Building Featurisation Pipelines That Hold Up](m2_toolkits/08_featurisation_pipelines.ipynb) | 🟠 | Featurisers as scikit-learn transformers; Caching, parallel featurisation and failures; Keeping the molecule identity beside the features |
| | **Module 3 · Descriptors, Fingerprints and Chemical Space** | | |
| 9 | [Physicochemical, Topological and Constitutional Descriptors](m3_chemical_space/09_descriptor_families.ipynb) | 🟠 | What each descriptor family measures; Correlation structure and redundancy; Scaling, skew and transformation |
| 10 | [Drug-likeness and ADMET-style Filters](m3_chemical_space/10_druglikeness_filters.ipynb) | 🟠 | Lipinski's rule of five and its descendants; Lead-likeness, fragment rules and beyond-rule-of-five space; Structural alerts: PAINS and reactive groups |
| 11 | [Fingerprints and Similarity: ECFP, MACCS and Tanimoto](m3_chemical_space/11_fingerprints_similarity.ipynb) | 🟠 | Hashed circular fingerprints, bit by bit; MACCS keys and other substructure fingerprints; Tanimoto, Dice and the similarity-distribution trap |
| 12 | [Clustering, Diversity Selection and Maps of Chemical Space](m3_chemical_space/12_clustering_maps.ipynb) | 🟠 | Butina clustering on fingerprints; k-means and hierarchical clustering on descriptors; MaxMin diversity picking |
| | **Module 4 · QSAR and QSPR Modelling** | | |
| 13 | [Your First QSAR Model, End to End](m4_qsar/13_first_qsar.ipynb) | 🟠 | Framing a property as a learning problem; A baseline you must beat; Fitting, predicting and reading the residuals |
| 14 | [Feature Selection and Linear Models](m4_qsar/14_feature_selection_linear.ipynb) | 🟠 | Collinearity and why coefficients lie; Ridge, LASSO and elastic net; Filter, wrapper and embedded selection |
| 15 | [Nonlinear Models and Tree Ensembles](m4_qsar/15_nonlinear_ensembles.ipynb) | 🟠 | Random forests and gradient boosting on descriptors; Support-vector and kernel regression; Hyperparameter search without fooling yourself |
| 16 | [Validation Discipline and the Applicability Domain](m4_qsar/16_validation_domain.ipynb) | 🟣 | Train, validation and test as three separate jobs; Nested cross-validation; Defining an applicability domain (leverage, distance, density) |
| | **Module 5 · Modern ML and Validation for Molecules** | | |
| 17 | [Learning on Molecular Graphs: Concepts and Mechanics](m5_modern_ml/17_graph_models.ipynb) | 🟣 | Message passing in plain terms; Atom and bond features a graph model consumes; A message-passing step written out in NumPy |
| 18 | [When Deep Models Help, and When They Do Not](m5_modern_ml/18_when_deep_helps.ipynb) | 🟣 | Dataset size, label noise and the crossover point; Descriptor baselines that still win; Published comparisons and what they measured |
| 19 | [Rigorous Validation: Splits, Leakage and Randomisation](m5_modern_ml/19_rigorous_validation.ipynb) | 🟣 | Random splits flatter models; Scaffold, cluster and time splits; Leakage: duplicates, analogues and preprocessing |
| 20 | [Metrics and Interpretability](m5_modern_ml/20_metrics_interpretability.ipynb) | 🟣 | Regression metrics and what each hides; Classification under class imbalance; thresholds and curves; Calibration and probability that means something |
| | **Module 6 · Applied Cheminformatics, Reliability and Ethics** | | |
| 21 | [Virtual Screening and Hit Triage](m6_applied/21_virtual_screening.ipynb) | 🟣 | Designing a cascade: cheap filters first; Similarity and pharmacophore-style searching at scale; Enrichment, hit rates and decoy bias |
| 22 | [ADMET Prediction in Practice and Model Reliability](m6_applied/22_admet_reliability.ipynb) | 🟣 | What ADMET endpoints really measure; Prediction intervals and conformal prediction; Out-of-distribution detection |
| 23 | [Reproducibility, Regulation and the Ethics of In-Silico Decisions](m6_applied/23_reproducibility_ethics.ipynb) | 🟣 | Environments, seeds and data snapshots; Regulatory expectations for in-silico predictions (OECD, ICH M7); Data provenance and licensing |
| | **Module 7 · Research Frontiers** | | |
| 24 | [Foundation Models and Molecular Representation Learning](m7_frontiers/24_foundation_models.ipynb) | 🟣 | Self-supervised pretraining on unlabelled molecules; Fingerprints, embeddings and probing experiments; Few-shot and low-data learning |
| 25 | [Generative Design and Closed-Loop Discovery](m7_frontiers/25_generative_active_learning.ipynb) | 🟣 | Generating molecules: strings, graphs and diffusion; Scoring, constraints and synthesisability; Bayesian optimisation and active learning |
| 26 | [Benchmarks, Reporting Standards and Open Science](m7_frontiers/26_open_science.ipynb) | 🟣 | What makes a benchmark useful; Reporting checklists for molecular ML; Sharing data, code and models (FAIR in practice) |

| | **Appendices** | | |
| A1 | [Answers to the Exercises](appendices/A1_solutions.md) | | Worked answers to every exercise in the book |
| A2 | [Datasets Used in This Book](appendices/A2_datasets.md) | | Every dataset, its source, licence and limits |
| A3 | [RDKit and scikit-learn Cheat Sheets](appendices/A3_cheatsheets.md) | | The calls you will reach for most often |
| A4 | [Glossary](appendices/A4_glossary.md) | | Terms from cheminformatics and machine learning |
| A5 | [References](appendices/A5_references.md) | | Every work cited, with DOIs |

## Citing the book

> Sk, B. (2026). *Molecules into Models: Cheminformatics and Machine Learning for Molecular Discovery*. Zenodo.

The DOI and a `CITATION.cff` file are in the [GitHub repository](https://github.com/bahadursk/ChemML).

```{admonition} These models are teaching examples
:class: warning
Nothing predicted in this book should be used to decide whether a compound is safe, effective or fit for any purpose in medicine, industry or the laboratory.
```
