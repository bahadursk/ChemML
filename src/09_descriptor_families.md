---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Physicochemical, Topological and Constitutional Descriptors

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 6 and 8. The question here is what the numbers mean, not how to compute them.
```

Chapter 6 produced two hundred descriptors in a single line and left the obvious question hanging: what are they? They are not two hundred independent facts about a molecule. They fall into a small number of families, each answering a different kind of question — what is this molecule made of, how is it put together, and how will it behave in a solvent — and within each family most of the members are variations on one idea. Knowing which family a descriptor belongs to tells you what it can possibly explain, which is the difference between a model you can defend and a correlation you cannot.

This chapter takes the families in turn, measures how much they repeat one another, deals with the awkward distributions they have, and then confronts something that Chapter 4 set up: several descriptors change when the standardisation choices change, which means the "properties" of a compound in your table are partly properties of your pipeline.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, GraphDescriptors, rdMolDescriptors
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
```

## The three families

```{code-cell} ipython3
probe = {
    "benzene": "c1ccccc1",
    "phenol": "Oc1ccccc1",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "decane": "CCCCCCCCCC",
    "cyclodecane": "C1CCCCCCCCC1",
    "naphthalene": "c1ccc2ccccc2c1",
}
mols = {n: Chem.MolFromSmiles(s) for n, s in probe.items()}

families = {
    # constitutional: counts of things
    "heavy atoms": lambda m: Descriptors.HeavyAtomCount(m),
    "rings": lambda m: rdMolDescriptors.CalcNumRings(m),
    "rotatable": lambda m: rdMolDescriptors.CalcNumRotatableBonds(m),
    "HBD": lambda m: rdMolDescriptors.CalcNumHBD(m),
    # topological: numbers derived from the graph's connectivity
    "Chi1v": lambda m: GraphDescriptors.Chi1v(m),
    "Kappa2": lambda m: GraphDescriptors.Kappa2(m),
    "Balaban J": lambda m: GraphDescriptors.BalabanJ(m),
    "BertzCT": lambda m: GraphDescriptors.BertzCT(m),
    # physicochemical: estimates of behaviour in a solvent
    "cLogP": lambda m: Descriptors.MolLogP(m),
    "TPSA": lambda m: rdMolDescriptors.CalcTPSA(m),
    "MolMR": lambda m: Descriptors.MolMR(m),
}
table = pd.DataFrame({n: {k: f(m) for k, f in families.items()} for n, m in mols.items()}).T
table.round(2)
```

**Constitutional descriptors** count things: atoms, rings, rotatable bonds, donors. They are the easiest to interpret and the coarsest — decane and cyclodecane have the same ten carbons, and only the ring count and the rotatable-bond count distinguish them.

**Topological descriptors** are computed from the graph's connectivity, usually from the adjacency or distance matrix of Chapter 1. The **chi** (connectivity) indices sum terms over bonded pairs weighted by how many neighbours each atom has, so they grow with size and branching. The **kappa** shape indices compare the molecule's graph with the most linear and most branched graphs of the same size. **Balaban's J** is a distance-based index designed to be nearly independent of size, so it separates shapes rather than weights. **Bertz CT** is a complexity measure built from the distribution of bonds and atom types. These numbers are genuinely informative and genuinely hard to interpret one at a time: nobody has an intuition for a Chi1v of 4.2, and their value is in separating molecules, not in explaining them.

**Physicochemical descriptors** estimate behaviour. `cLogP` predicts octanol–water partitioning by summing atomic contributions fitted to measured values; `TPSA` sums tabulated surface contributions of polar atoms; `MolMR` is molar refractivity, which tracks polarisability and volume. These are the ones a chemist can argue with, because each makes a claim about the physical world.

```{code-cell} ipython3
comparison = table.loc[["decane", "cyclodecane", "naphthalene", "benzene"]]
comparison[["heavy atoms", "rings", "rotatable", "Chi1v", "Kappa2", "Balaban J",
            "cLogP", "TPSA"]].round(2)
```

Decane and cyclodecane again: identical heavy-atom counts, nearly identical cLogP, and clearly different Kappa2 and Balaban J, because one is a chain and the other a ring. Benzene and naphthalene differ in everything that scales with size. If your model needs to distinguish chain from ring it needs a topological descriptor; if it needs to distinguish oily from polar it needs a physicochemical one. Choosing the family is the first modelling decision, and it is made long before any algorithm is chosen.

```{admonition} ⚗️ Chemistry note
:class: chem-note
cLogP is a *prediction*, not a measurement, and it is a prediction made by a simple additive model fitted decades ago to a set of mostly small, neutral compounds. For molecules unlike those — zwitterions, large macrocycles, highly fluorinated compounds — it can be wrong by two log units. Treating a predicted descriptor as ground truth is how a model inherits somebody else's error.
```

## How much do the columns repeat each other?

With a larger set the redundancy becomes measurable. The library below is enumerated from building blocks, so it is synthetic by construction and reproducible from the code.

```{code-cell} ipython3
# Synthetic library: amides enumerated from building blocks, written for this example.
acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)C1CC1",
         "OC(=O)c1cccnc1", "OC(=O)CCc1ccccc1", "OC(=O)C1CCCCC1", "OC(=O)CC(C)C",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1cc(C)ccc1O"]
amines = ["NCc1ccccc1", "C1COCCN1", "NC1CCCCC1", "Nc1ccccc1", "CN", "NCCO",
          "NCCc1ccccc1", "C1CCNCC1", "NCC(F)(F)F", "NCCN1CCOCC1"]
coupling = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")

library = []
for a in acids:
    for n in amines:
        for product_set in coupling.RunReactants((Chem.MolFromSmiles(a), Chem.MolFromSmiles(n))):
            p = product_set[0]
            if not Chem.SanitizeMol(p, catchErrors=True):
                library.append(Chem.MolToSmiles(p))
library = sorted(set(library))
print(f"{len(library)} distinct synthetic amides")

lib_mols = [Chem.MolFromSmiles(s) for s in library]
X = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in lib_mols], index=library)
X = X.loc[:, X.std() > 0].select_dtypes("number")          # drop constant columns
print(f"descriptor matrix: {X.shape[0]} molecules x {X.shape[1]} informative descriptors")
```

```{code-cell} ipython3
scaled = StandardScaler().fit_transform(X)
pca = PCA().fit(scaled)
cum = np.cumsum(pca.explained_variance_ratio_)
n90 = int(np.searchsorted(cum, 0.90)) + 1

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
axes[0].plot(range(1, 21), cum[:20], marker="o", ms=4, color=OCEAN)
axes[0].axhline(0.9, color=CORAL, ls="--", lw=1.2)
axes[0].set(xlabel="principal components", ylabel="cumulative variance explained",
            title=f"{n90} components carry 90% of {X.shape[1]} descriptors", ylim=(0, 1.02))
corr = X.corr().abs().values
upper = corr[np.triu_indices_from(corr, 1)]
axes[1].hist(upper, bins=40, color=PLUM, alpha=0.85)
axes[1].axvline(0.9, color=CORAL, ls="--", lw=1.2)
axes[1].set(xlabel="|Pearson r| between descriptor pairs", ylabel="pairs",
            title=f"{(upper > 0.9).mean():.0%} of pairs correlate above 0.9")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

The result is typical of descriptor matrices and worth internalising: a few components account for most of the variance, and a large fraction of all descriptor pairs are correlated above 0.9. Two hundred columns are perhaps ten to twenty independent directions. That has three consequences, taken up later in the book. Linear models become unstable, because the coefficients can be traded between correlated columns (Chapter 14). Feature importances become unreadable, because importance is shared arbitrarily among a redundant group (Chapter 20). And adding more descriptors stops helping long before you run out of descriptors.

```{code-cell} ipython3
corr_df = X.corr().abs()
pairs = (corr_df.where(np.triu(np.ones(corr_df.shape), 1).astype(bool))
         .stack().sort_values(ascending=False))
print("the five most redundant pairs in this library:")
print(pairs.head(5).round(3).to_string())
print("\nand five that are nearly independent:")
print(pairs.iloc[(pairs - 0.02).abs().argsort()[:5]].round(3).to_string())
```

## Distributions, skew and what to do about them

Descriptors are not normally distributed, and several are counts that pile up at zero. A model that assumes otherwise — or a scaler applied to a long tail — will behave oddly.

```{code-cell} ipython3
show = ["MolWt", "MolLogP", "TPSA", "NumRotatableBonds", "BertzCT", "NumAromaticRings"]
fig, axes = plt.subplots(2, 3, figsize=(11, 5.4))
for ax, col in zip(axes.ravel(), show):
    values = X[col]
    ax.hist(values, bins=20, color=OCEAN, alpha=0.85)
    ax.set_title(f"{col}\nskew {values.skew():.2f}", fontsize=10)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Descriptor distributions across the synthetic library",
             fontsize=12, fontweight="bold", color=PLUM)
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
skew_before = X[show].skew()
logged = np.log1p(X[show].clip(lower=0))
summary = pd.DataFrame({"skew": skew_before, "skew after log1p": logged.skew(),
                        "min": X[show].min(), "max": X[show].max(),
                        "zeros %": (X[show] == 0).mean().mul(100)})
summary.round(2)
```

Read the table rather than applying a rule. A log transform helps a quantity that is positive and spans orders of magnitude, and does nothing useful for a count that only runs from zero to four, where the skew is a fact about the chemistry rather than a distortion to be fixed. The honest default is: standardise everything (so that no descriptor dominates by its units), transform only what the distribution argues for, and never transform a column without looking at it first.

## Descriptors depend on decisions you made earlier

This is the part that catches people. Several descriptors are properties of the *record* rather than of the substance, because they change with the salt form, the charge state and the tautomer — the three things Chapter 4 standardised.

```{code-cell} ipython3
variants = {
    "aspirin (neutral)": "CC(=O)Oc1ccccc1C(=O)O",
    "aspirin (carboxylate)": "CC(=O)Oc1ccccc1C(=O)[O-]",
    "aspirin sodium salt": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]",
    "2-hydroxypyridine": "Oc1ccccn1",
    "2-pyridone (tautomer)": "O=c1cccc[nH]1",
}
rows = {}
for name, smi in variants.items():
    m = Chem.MolFromSmiles(smi)
    rows[name] = {"MolWt": Descriptors.MolWt(m), "cLogP": Descriptors.MolLogP(m),
                  "TPSA": rdMolDescriptors.CalcTPSA(m),
                  "HBD": rdMolDescriptors.CalcNumHBD(m),
                  "HBA": rdMolDescriptors.CalcNumHBA(m)}
pd.DataFrame(rows).T.round(2)
```

The sodium salt weighs 22 more than the acid and has a cLogP the acid does not. The carboxylate has lost a donor. The two tautomers keep the same donor count but differ in acceptors, in TPSA and in cLogP — exactly the descriptors a hydrogen-bonding or permeability model would lean on. None of these differences is wrong; each is a correct description of a different thing. The error would be to have half your dataset standardised and half not, so that the model learns a pattern that is really a record-keeping artefact.

```{admonition} ⚠️ Standardise first, then featurise, always in that order
:class: warning
If a model's most important feature turns out to be molecular weight, check whether some of your compounds still have counter-ions attached. This happens more often than anyone admits.
```

A reassuring counterpart: within one standardised form, graph descriptors do *not* depend on how the structure was written.

```{code-cell} ipython3
aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
spellings = [Chem.MolToSmiles(aspirin, doRandom=True, canonical=False) for _ in range(5)]
values = pd.DataFrame([{k: f(Chem.MolFromSmiles(s)) for k, f in families.items()}
                       for s in spellings], index=[f"spelling {i+1}" for i in range(5)])
print("exactly identical:", bool((values.nunique() == 1).all()))
print("identical to floating-point tolerance:",
      bool(np.allclose(values.values, values.values[0], rtol=1e-12, atol=1e-12)))
print("largest spread across spellings:", float(np.ptp(values.values, axis=0).max()))
values.round(3).head(3)
```

Five random traversals of the same molecule give the same descriptors — but notice the first line. They are not *bit-identical*: a few values differ in the sixteenth decimal place, because the atoms are summed in a different order and floating-point addition is not associative. That is why the invariance test in Chapter 8 used `np.allclose` rather than `==`, and why any check of this kind needs a tolerance. Within that tolerance, graph descriptors are safe to compute on data from mixed sources — as long as the *chemistry* was standardised first.

## Reading a descriptor table like a chemist

The last skill is the least technical. Given a table, say what kind of molecule each row is.

```{code-cell} ipython3
mystery = pd.DataFrame({
    "A": {"MolWt": 180.2, "cLogP": -3.2, "TPSA": 110.4, "HBD": 5, "rings": 1, "fsp3": 1.00},
    "B": {"MolWt": 386.7, "cLogP": 7.4, "TPSA": 20.2, "HBD": 1, "rings": 4, "fsp3": 0.96},
    "C": {"MolWt": 194.2, "cLogP": -1.0, "TPSA": 61.8, "HBD": 0, "rings": 2, "fsp3": 0.38},
    "D": {"MolWt": 206.3, "cLogP": 3.1, "TPSA": 37.3, "HBD": 1, "rings": 1, "fsp3": 0.46},
}).T
mystery
```

Row A is small, extremely polar, five donors, one ring and entirely sp³ — a sugar. Row B is heavy, very greasy, four rings and almost no polarity — a steroid or a lipid. Row C is modest in size, slightly polar, no donors at all but two rings and several acceptors — an N-methylated heteroaromatic, which is to say something like caffeine. Row D is the classic oral drug profile: around 200 daltons, cLogP 3, one ring, one donor. They are glucose, cholesterol, caffeine and ibuprofen, which you can confirm against the first table in this chapter.

That exercise is worth repeating on your own data, because the ability to look at a row and say "that cannot be right" is what catches a broken pipeline before a model is trained on it.

```{admonition} Summary
:class: tip
- Constitutional descriptors count; topological descriptors are computed from the connectivity graph; physicochemical descriptors predict behaviour in a solvent.
- Topological indices separate molecules well and explain them poorly; physicochemical ones can be argued with chemically, and are predictions rather than measurements.
- Descriptor matrices are highly redundant: a large share of pairs correlate above 0.9, and a few components carry most of the variance.
- Look at distributions before transforming. Standardise everything; log-transform only what the distribution argues for.
- Molecular weight, cLogP, TPSA and the donor/acceptor counts all change with salt form, charge and tautomer, so standardise before featurising, consistently, across the whole dataset.
- Graph descriptors are invariant to how the SMILES was written — a useful check that your pipeline is doing what you think.
```

## Exercises

**★ 1.** Compute the eleven descriptors of this chapter's first table for pentane, cyclopentane, pentan-1-ol and pentanoic acid. Which descriptors separate the chain from the ring, and which separate the polar from the non-polar?

**★ 2.** Find two molecules in the synthetic library with nearly identical molecular weight but cLogP differing by more than two units. Draw them and explain the difference chemically.

**★★ 3.** Reproduce the redundancy analysis on a descriptor set restricted to the twelve descriptors of Chapter 8. How many components carry 90% of the variance now, and what does that say about choosing a small descriptor set deliberately?

**★★ 4.** For each of the six descriptors plotted in this chapter, decide whether a log transform is justified, and defend each decision in one sentence using the skew, the range and the fraction of zeros.

**★★★ 5.** Build a table of five compounds in four forms each — neutral, ionised, as a sodium or chloride salt, and as a different tautomer where one exists — and quantify how much each of MolWt, cLogP, TPSA, HBD and HBA moves. Which descriptor is most sensitive to record-keeping, and what would that do to a model trained on a half-standardised dataset?

**★★★ 6.** Take twenty molecules whose class you know (sugars, steroids, peptides, aromatics, halogenated solvents). Compute a descriptor table, hide the names, and ask a colleague to assign the classes from the numbers alone. Report which descriptors they used and which rows were misread.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Chapter 10 turns these descriptors into the filters that decide what gets screened; Chapter 14 deals with the collinearity measured here; and Chapter 20 explains why a feature importance computed on a redundant matrix is not the chemistry lesson it appears to be.
```
