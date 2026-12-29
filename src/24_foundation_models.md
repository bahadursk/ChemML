---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Foundation Models and Molecular Representation Learning

```{admonition} 🟣 Research level · opens Module 7
:class: track-3
We pretrain a small molecular representation from scratch, with no labels, and then test what it learned — the same experiments the literature runs on models a hundred thousand times larger.
```

The idea behind a chemical foundation model fits in one sentence. There are hundreds of millions of known structures and only a few thousand measurements of any given property, so **learn what a molecule *is* from the structures, then learn what it *does* from the handful of labels.**

Pretraining is unsupervised and expensive. Fine-tuning is supervised and cheap. If the bet pays off, a property model that would have needed ten thousand measurements needs two hundred.

```{code-cell} ipython3
:tags: [remove-input]
# Loads the book's drawing helpers; fetched from GitHub when run outside the repository.
import sys
import urllib.request
from pathlib import Path

_home = next((base for base in [Path.cwd(), *Path.cwd().parents]
              if (base / "chemml_schemes.py").exists()), None)
if _home is None:
    _home = Path.cwd()
    urllib.request.urlretrieve("https://raw.githubusercontent.com/bahadursk/ChemML/main/"
                               "book/chemml_schemes.py", _home / "chemml_schemes.py")
sys.path.insert(0, str(_home))
import chemml_schemes as cs
```

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'The bet a foundation model makes')
cs.box(ax, 27, 80, "hundreds of millions of structures", w=44, h=12, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.box(ax, 75, 80, "a few hundred measurements", w=44, h=12, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.detail(ax, 27, 66, "free, and no labels needed", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 66, "expensive, and specific to one endpoint", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.arrow(ax, (27, 58), (40, 50), colour=cs.OCEAN)
cs.arrow(ax, (75, 58), (62, 50), colour=cs.CORAL)
cs.box(ax, 51, 42, "pretrain on the structures, then fine-tune on the labels", w=62, h=13, colour=cs.PLUM, wrap=56, fontsize=10, bold=True)
cs.tip(ax, 50, 16, "Whether the bet pays off in chemistry is genuinely contested. This chapter measures it.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 24.1  Learn the chemistry for free; spend the labels on the property.')
```


Whether the bet pays off in chemistry is genuinely contested, and this chapter is built so that you can see both the mechanism and the evidence. We cannot download a pretrained transformer here — this book's environment has no access to a model hub and no GPU — so instead we pretrain our own representation from scratch, on structures alone, using nothing but sparse linear algebra. It is small enough to run in seconds and complete enough to carry every concept that matters: an objective with no labels, an embedding, probing, few-shot transfer, and the data-leakage trap that makes many published gains hard to interpret.

```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import IPythonConsole
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import sparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(24)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
print(f"{len(compounds)} structures available")
```

## Pretraining without labels

Every self-supervised objective in chemistry has the same shape: hide part of a molecule and ask the model to recover it from the rest. A masked-atom model hides atoms and predicts their element; a chemical language model hides SMILES tokens; a contrastive model asks which two augmented views came from the same molecule. What they share is that the supervision comes from the structure itself, so the corpus can be as large as the structure databases allow — FG-BERT, for instance, was pretrained on about 1.45 million drug-like molecules with a functional-group masking objective {cite:p}`li2023`.

Our objective is the oldest member of the family: **co-occurrence**.

Treat each molecule as a document and each Morgan substructure as a word. Substructures that keep appearing in the same molecules are chemically related. A low-rank factorisation of the molecule-by-substructure matrix turns that statistical fact into a dense vector space. No labels anywhere.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'A molecule as a document, a substructure as a word')
cs.molecule(ax, 16, 70, "CC(=O)Nc1ccc(O)cc1", w=26, h=24, label="one molecule")
cs.arrow(ax, (31, 70), (39, 70), colour="#9aa7ad")
for k, (name, colour) in enumerate([("aromatic C", cs.OCEAN), ("amide N", cs.SAGE), ("phenol OH", cs.CORAL), ("methyl", cs.PLUM)]):
    cs.chip(ax, 50 + k * 13, 70, name, colour=colour)
cs.box(ax, 50, 46, "1,117 molecules \u00d7 4,610 distinct substructures, 0.47 % of it non-zero", w=84, h=13, colour=cs.PLUM, wrap=74, fontsize=10, bold=True)
cs.arrow(ax, (50, 39), (50, 32), colour="#9aa7ad")
cs.box(ax, 50, 25, "a low-rank factorisation: 64 dense numbers per molecule", w=70, h=12, colour=cs.OCEAN, wrap=62, fontsize=10, bold=True)
cs.tip(ax, 50, 8, "Substructures that keep company are chemically related. That is the whole supervision.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 24.2  Co-occurrence turns a sparse count matrix into a dense representation.')
```


```{code-cell} ipython3
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

def substructure_counts(mols):
    """Molecule-by-substructure sparse count matrix (the 'bag of substructures')."""
    rows, cols, vals = [], [], []
    for i, m in enumerate(mols):
        counts = gen.GetSparseCountFingerprint(m).GetNonzeroElements()
        for identifier, n in counts.items():
            rows.append(i); cols.append(identifier); vals.append(n)
    vocabulary = {identifier: j for j, identifier in enumerate(sorted(set(cols)))}
    cols = [vocabulary[c] for c in cols]
    matrix = sparse.csr_matrix((vals, (rows, cols)),
                               shape=(len(mols), len(vocabulary)), dtype=np.float64)
    return matrix, vocabulary

counts, vocab = substructure_counts(list(compounds.mol))
print(f"corpus: {counts.shape[0]} molecules x {len(vocab)} distinct substructures")
print(f"sparsity: {counts.nnz / np.prod(counts.shape):.3%} of entries non-zero")
print(f"substructures per molecule: median "
      f"{np.median(np.diff(counts.indptr)):.0f}, max {np.diff(counts.indptr).max()}")
occurrences = np.asarray((counts > 0).sum(axis=0)).ravel()
print(f"substructures appearing in only one molecule: "
      f"{(occurrences == 1).mean():.0%}")
```

Three quarters of the vocabulary appears in only a handful of molecules, which is the central difficulty of chemical representation learning stated as a number. Most substructures are nearly unique, so a model that memorises them learns nothing transferable; the signal lives in the minority of environments that recur.

The obvious move, borrowed from text, is TF-IDF weighting followed by length normalisation — it is what you would do to a corpus of documents without thinking. On molecules it is the wrong instinct, and the cost is measurable.

```{code-cell} ipython3
def embed(matrix, weighting, normalise, n_components=64, seed=0):
    if weighting == "tf-idf":
        matrix = TfidfTransformer(sublinear_tf=True).fit_transform(matrix)
    z = TruncatedSVD(n_components=n_components, random_state=seed).fit_transform(matrix)
    if normalise:
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
    return z

y = compounds.logS.to_numpy()
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)

def quick_rmse(features, n_labels, repeats=8):
    scores = []
    for repeat in range(repeats):
        subset = np.random.default_rng(100 + repeat).permutation(idx_train)[:n_labels]
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
        model.fit(features[subset], y[subset])
        scores.append(root_mean_squared_error(y[idx_test], model.predict(features[idx_test])))
    return float(np.mean(scores))

choices = []
for weighting in ("tf-idf", "raw counts"):
    for normalise in (True, False):
        z = embed(counts, weighting, normalise)
        choices.append({"weighting": weighting, "length-normalised": normalise,
                        "RMSE @100 labels": quick_rmse(z, 100),
                        "RMSE @800 labels": quick_rmse(z, 800)})
print(pd.DataFrame(choices).to_string(index=False, float_format="{:.3f}".format))
```

Both text-inspired steps hurt, and together they cost a third of the model's accuracy: 1.459 against 0.958 at 800 labels.

The reason is chemical rather than statistical.

**Length normalisation** throws away the magnitude of the vector, which is largely a measure of molecular size — and size is one of the two things aqueous solubility depends on.

**TF-IDF** compounds the error by down-weighting exactly the common environments, the methylenes and aromatic carbons, whose counts carry that size information.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Why a text recipe is the wrong recipe for molecules')
cs.box(ax, 27, 86, "in a document", w=42, h=11, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 86, "in a molecule", w=42, h=11, colour=cs.CORAL, fontsize=10.5, bold=True)
cs.detail(ax, 27, 70, "\u201cthe\u201d appears everywhere and means nothing: down-weight it", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 70, "a methylene appears everywhere and counts the size: keep it", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.molecule(ax, 75, 44, "CCCCCCCCCCCC", w=30, h=18, label="twelve of the same \u201cword\u201d, and that is the message")
cs.box(ax, 27, 44, "normalising the length discards exactly what solubility depends on", w=42, h=16, colour=cs.PLUM, wrap=38, fontsize=9.5, bold=True)
cs.tip(ax, 50, 18, "In chemistry the boring, frequent words are the ones that matter.", w=90, wrap=82)
cs.finish(fig, ax, 'Figure 24.3  Preprocessing borrowed from text costs a third of the accuracy here.')
```


This is worth dwelling on, because it is the kind of decision that disappears into a pretraining pipeline and is never revisited. We found it by measuring; nothing in the method announced it.

```{code-cell} ipython3
svd = TruncatedSVD(n_components=64, random_state=0)
embedding = svd.fit_transform(counts)
print(f"embedding: {embedding.shape[0]} molecules x {embedding.shape[1]} dimensions")
print(f"variance of the count matrix retained: "
      f"{svd.explained_variance_ratio_.sum():.1%}")
print(f"first five components explain: "
      f"{', '.join(f'{v:.1%}' for v in svd.explained_variance_ratio_[:5])}")
```

Sixty-four numbers per molecule, learned from structures alone, carrying 84 % of the variance of a 4,610-column sparse matrix — and the first component alone carries 21 %, which is almost certainly molecular size. That is a pretrained representation. It is thousands of times smaller than a real one and the objective is far cruder, but everything we do with it next is what the literature does with the large ones.

## Probing: what did it actually learn?

A representation is not interpretable by inspection. Sixty-four numbers mean nothing to a reader.

The standard way to interrogate one is a **probe**. Fit the simplest possible model — a linear one — from the frozen embedding to a property you can compute exactly, and see how much of it comes back.

If a linear probe reads molecular weight off the embedding, molecular weight is encoded linearly in it. If it cannot, either the information is absent, or it is encoded in a way a linear map cannot reach.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'How to interrogate a frozen representation')
cs.box(ax, 20, 80, "the frozen embedding", w=28, h=12, colour=cs.OCEAN, wrap=26, fontsize=10, bold=True)
cs.arrow(ax, (34, 80), (40, 80), colour="#9aa7ad")
cs.box(ax, 52, 80, "a linear probe, nothing more", w=28, h=12, colour=cs.SAGE, wrap=26, fontsize=10, bold=True)
cs.arrow(ax, (66, 80), (72, 80), colour="#9aa7ad")
cs.box(ax, 84, 80, "a property you can compute exactly", w=28, h=12, colour=cs.CORAL, wrap=26, fontsize=10, bold=True)
cs.box(ax, 50, 52, "64 learned dimensions read logP at R\u00b2 0.968; 4,096 fingerprint bits manage 0.703", w=84, h=14, colour=cs.PLUM, wrap=76, fontsize=10, bold=True)
cs.tip(ax, 50, 24, "Pretraining adds no information. It rearranges it so a small model can use it.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 24.4  A probe asks what the representation knows, not how well it predicts.')
```


Crucially, the probe targets here are *computed*, not measured. We are asking what the representation knows about chemistry, not how well it predicts an endpoint.

```{code-cell} ipython3
probe_targets = {
    "molecular weight":   [Descriptors.MolWt(m) for m in compounds.mol],
    "logP (calculated)":  [Descriptors.MolLogP(m) for m in compounds.mol],
    "ring count":         [rdMolDescriptors.CalcNumRings(m) for m in compounds.mol],
    "H-bond donors":      [rdMolDescriptors.CalcNumHBD(m) for m in compounds.mol],
    "rotatable bonds":    [rdMolDescriptors.CalcNumRotatableBonds(m) for m in compounds.mol],
    "aromatic atoms":     [sum(a.GetIsAromatic() for a in m.GetAtoms())
                           for m in compounds.mol],
    "halogen atoms":      [sum(a.GetSymbol() in ("F", "Cl", "Br", "I")
                               for a in m.GetAtoms()) for m in compounds.mol],
    "fraction sp3":       [Descriptors.FractionCSP3(m) for m in compounds.mol],
}

morgan_bits = np.array([gen.GetFingerprintAsNumPy(m) for m in compounds.mol],
                       dtype=np.float64)
folds = KFold(5, shuffle=True, random_state=0)
from sklearn.model_selection import cross_val_predict

def probe(features, target):
    model = make_pipeline(StandardScaler(with_mean=False),
                          RidgeCV(alphas=np.logspace(-3, 4, 25)))
    predicted = cross_val_predict(model, features, target, cv=folds)
    return r2_score(target, predicted)

table = pd.DataFrame({
    "property": list(probe_targets),
    "from embedding (64d)": [probe(embedding, np.asarray(v)) for v in probe_targets.values()],
    "from Morgan bits (4096d)": [probe(morgan_bits, np.asarray(v))
                                 for v in probe_targets.values()]})
print(table.to_string(index=False, float_format="{:.3f}".format))
```

This table is the chapter's first real result, and the surprise is in the comparison. The embedding has 64 columns and the fingerprint has 4,096, a sixty-four-fold compression — and the embedding wins on seven of the eight properties, several of them by a wide margin: logP 0.968 against 0.703, rotatable bonds 0.974 against 0.708, molecular weight 0.955 against 0.778.

That looks paradoxical until you see what the compression did. The fingerprint is a binary presence/absence vector, so a linear model reading it has to assemble "molecular weight" from four thousand independent yes/no switches, with 893 training rows to do it in. The embedding was built from *counts* and the factorisation has already pooled thousands of correlated environments into a handful of smooth, roughly additive axes. Linear probes reward exactly that. The one property the fingerprint wins on, fraction of sp3 carbon, is a ratio rather than a sum — and ratios are the thing a linear read-out of pooled counts handles worst.

The general lesson survives the toy setting: pretraining is useful not because it adds information that was not in the structure, but because it rearranges the information into a form that a small downstream model can use.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8, 3.6))
ypos = np.arange(len(table))
ax.barh(ypos + 0.2, table["from Morgan bits (4096d)"], height=0.38,
        color=OCEAN, label="Morgan bits (4096d)")
ax.barh(ypos - 0.2, table["from embedding (64d)"], height=0.38,
        color=PLUM, label="pretrained embedding (64d)")
ax.set_yticks(ypos, table.property)
ax.set(xlabel="probe $R^2$ (5-fold cross-validated)", xlim=(0, 1),
       title="What a linear probe can read out of each representation")
ax.legend(fontsize=9, loc="lower right")
ax.invert_yaxis()
fig.tight_layout()
```

## Does it help on the property we care about?

Probing says the representation is chemically meaningful. The separate question is whether it is *useful*, and that comparison has to be run against the baselines you would otherwise have used — which, in this book, means the 199 RDKit descriptors of Chapter 14 and the raw Morgan fingerprint of Chapter 11.

```{code-cell} ipython3
names = [n for n, _ in Descriptors.descList]
desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                     for m in compounds.mol], columns=names)
desc = desc.loc[:, np.isfinite(desc.to_numpy()).all(axis=0) & (desc.std() > 0).to_numpy()]
huge = desc.columns[desc.abs().max() > 1e6]
desc[huge] = np.log1p(desc[huge].clip(lower=0))
desc = desc.to_numpy()

representations = {"descriptors (199)": desc,
                   "Morgan bits (4096)": morgan_bits,
                   "pretrained embedding (64)": embedding,
                   "embedding + descriptors": np.hstack([embedding, desc])}

rows = []
for label, features in representations.items():
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
    model.fit(features[idx_train], y[idx_train])
    rows.append({"representation": label, "columns": features.shape[1],
                 "test RMSE": root_mean_squared_error(y[idx_test],
                                                      model.predict(features[idx_test]))})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
```

With the full 893-compound training set the ordering is: descriptors 0.680, embedding 0.939, fingerprint 1.340 — and the concatenation of embedding and descriptors, at 0.650, beats everything.

Two things in that line are worth separating. The embedding comfortably beats the fingerprint it was built from, with one sixty-fourth of the columns, which is the compression argument paying off. But it does not beat 199 hand-built descriptors, and that is not an accident of our toy objective: it is what careful benchmark studies keep reproducing on datasets of this size, where well-chosen descriptors with a tuned model match or beat learned representations {cite:p}`jiang2021`. Solubility is close to lipophilicity plus size, and `MolLogP` is a forty-year-old expert model of lipophilicity. A representation learned from 1,117 structures is not going to out-reason that.

The small gain from concatenation, 0.680 to 0.650, is the honest version of what pretraining offers here: the embedding knows a little that the descriptors do not. "A little" is the correct magnitude — it is smaller than the seed-to-seed spread Chapter 23 measured, so on this evidence it is suggestive rather than established.

But "with the full training set" is doing a lot of work in all of this. The argument for pretraining is about what happens when you do not have 893 measurements.

## The low-data regime, measured

```{code-cell} ipython3
sizes = [25, 50, 100, 200, 400, 800]
repeats = 12
curve = {label: {n: [] for n in sizes} for label in representations}
for repeat in range(repeats):
    order = np.random.default_rng(100 + repeat).permutation(idx_train)
    for n in sizes:
        subset = order[:n]
        for label, features in representations.items():
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
            model.fit(features[subset], y[subset])
            curve[label][n].append(
                root_mean_squared_error(y[idx_test], model.predict(features[idx_test])))

summary = pd.DataFrame({label: [np.mean(curve[label][n]) for n in sizes]
                        for label in representations}, index=sizes)
summary.index.name = "training compounds"
print(summary.to_string(float_format="{:.3f}".format))
print("\nspread across the 12 repeats (standard deviation):")
print(pd.DataFrame({label: [np.std(curve[label][n]) for n in sizes]
                    for label in representations},
                   index=sizes).to_string(float_format="{:.3f}".format))
```

This is the result the whole chapter was built to produce, and it is more interesting than a clean win would have been.

Against the fingerprint, pretraining does what the story says: the embedding is level at 25 and 50 labels and pulls steadily ahead after that, reaching 0.960 against 1.352 at 800 — better accuracy from 64 columns than from 4,096.

Against the descriptors it loses at every budget, and loses *worst* where the pretraining story predicts it should win. At 25 labels the embedding is the weakest of the four representations, at 2.165 against the descriptors' 1.112, and look at the spread column: 0.172, more than double the descriptors' 0.108. With 25 labels and 64 dimensions the model is fitting noise, and which noise depends on which 25 compounds it drew.

That is not a refutation of the pretraining idea. It is a capacity problem, and it has a fix.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
colours = {"descriptors (199)": OCEAN, "Morgan bits (4096)": SAGE,
           "pretrained embedding (64)": PLUM, "embedding + descriptors": CORAL}
for label in representations:
    means = np.array([np.mean(curve[label][n]) for n in sizes])
    sds = np.array([np.std(curve[label][n]) for n in sizes])
    axes[0].plot(sizes, means, "o-", color=colours[label], label=label)
    axes[0].fill_between(sizes, means - sds, means + sds, color=colours[label], alpha=0.12)
axes[0].set(xscale="log", xlabel="training compounds", ylabel="test RMSE / log units",
            title="learning curves by representation")
axes[0].set_xticks(sizes, [str(n) for n in sizes])
axes[0].minorticks_off()
axes[0].legend(fontsize=8)

emb = np.array([np.mean(curve["pretrained embedding (64)"][n]) for n in sizes])
versus = {"vs descriptors": np.array([np.mean(curve["descriptors (199)"][n])
                                      for n in sizes]) - emb,
          "vs Morgan bits": np.array([np.mean(curve["Morgan bits (4096)"][n])
                                      for n in sizes]) - emb}
offset = np.arange(len(sizes))
for (label, values), shift, colour in zip(versus.items(), (-0.2, 0.2), (OCEAN, SAGE)):
    axes[1].bar(offset + shift, values, width=0.38, color=colour, label=label)
axes[1].axhline(0, color="0.3", lw=1)
axes[1].set_xticks(offset, [str(n) for n in sizes])
axes[1].set(xlabel="training compounds",
            ylabel="other RMSE − embedding RMSE",
            title="the embedding wins above the line, loses below")
axes[1].legend(fontsize=9)
fig.tight_layout()
```

The right panel is the honest summary at this scale: the engineered descriptors are ahead at every label budget, by about 0.3 log units at 800 and by a full log unit at 25. A learned representation built from a thousand structures does not replace a century of physical organic chemistry. What it does is beat the raw fingerprint decisively while being sixty-four times smaller — and that is the result to carry forward.

```{admonition} ⚠️ What this experiment is and is not
:class: warning
This is a demonstration of the *method*, on 1,117 molecules with a co-occurrence objective, and it is not evidence about GPT-scale chemical models. A real foundation model sees six orders of magnitude more structures, learns a richer objective, and is fine-tuned rather than frozen. What transfers from this experiment is the shape of the question and the design of the comparison — not the numbers.
```

## Capacity has to match the label budget

A pretrained representation arrives with a dial that the model-selection literature mostly ignores: how many of its dimensions you actually use. Sixty-four was an arbitrary choice. The right number is not a property of the representation at all — it depends on how many labels you have.

```{code-cell} ipython3
dims = [16, 32, 64, 128]
sweep = pd.DataFrame(
    {d: [quick_rmse(embed(counts, "raw counts", False, n_components=d), n, repeats=10)
         for n in sizes] for d in dims}, index=sizes)
sweep.index.name = "training compounds"
sweep.columns.name = "SVD components"
print(sweep.to_string(float_format="{:.3f}".format))
print("\nbest dimension at each budget: " +
      ", ".join(f"n={n}: {sweep.loc[n].idxmin()}d" for n in sizes))
```

The pattern is clean and it is the bias–variance trade-off wearing a new hat. With 25 labels the 16-dimensional embedding is best and 128 dimensions is a disaster; with 800 labels the ordering has completely reversed. A sixteen-dimensional summary cannot express much chemistry, but it can be fitted from almost nothing; a 128-dimensional one carries far more, and needs hundreds of examples before that becomes an advantage rather than a liability.

This matters for reading the literature, because "we used the pretrained embeddings" is an incomplete description. A paper that fine-tunes a large model's full representation on fifty measurements and reports a poor result may have demonstrated nothing except that it used too many dimensions.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for d, colour in zip(dims, [PLUM, OCEAN, SAGE, CORAL]):
    ax.plot(sizes, sweep[d], "o-", color=colour, label=f"{d} components")
ax.set(xscale="log", xlabel="training compounds", ylabel="test RMSE / log units",
       title="the best embedding size depends on how many labels you have")
ax.set_xticks(sizes, [str(n) for n in sizes])
ax.minorticks_off()
ax.legend(fontsize=9)
fig.tight_layout()
```

## Pretraining on your own test set

There is one failure mode specific to foundation models, and it is subtle enough that it reaches print regularly.

Pretraining corpora are assembled from public structure databases. Benchmark datasets are drawn from the same databases. So the molecules a model is evaluated on have very often been **in its pretraining corpus** — not with their labels, but with their structures.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The overlap almost no paper states')
cs.box(ax, 26, 84, "pretraining corpus: millions of public structures", w=44, h=14, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.box(ax, 76, 84, "benchmark set: drawn from the same databases", w=44, h=14, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.arrow(ax, (26, 75), (44, 60), colour=cs.OCEAN)
cs.arrow(ax, (76, 75), (58, 60), colour=cs.CORAL)
cs.box(ax, 51, 52, "the test molecules were already seen \u2014 their structures, not their labels", w=72, h=14, colour=cs.PLUM, wrap=64, fontsize=10, bold=True)
cs.tip(ax, 50, 26, "Whether that is leakage is arguable. One extra pretraining run turns the argument into a measurement.", w=92, wrap=88)
cs.finish(fig, ax, 'Figure 24.5  State whether your benchmark molecules were in your corpus, and show the ablation.')
```


Is that leakage? The answer is not obvious, which is exactly why it needs measuring rather than arguing about. Here the question is clean, because we control the corpus: pretrain once with the test molecules included and once with them removed, and compare downstream performance. The function below also folds in what the last two sections taught — raw counts, no normalisation, 32 components — and handles the one practical wrinkle, which is that a molecule encoded against a corpus it was not part of will contain substructures the vocabulary has never seen.

```{code-cell} ipython3
def pretrain(mols, n_components=32):
    matrix, vocabulary = substructure_counts(mols)
    decomposition = TruncatedSVD(n_components=n_components, random_state=0).fit(matrix)
    def encode(query_mols):
        rows, cols, vals = [], [], []
        for i, m in enumerate(query_mols):
            for identifier, n in gen.GetSparseCountFingerprint(m).GetNonzeroElements().items():
                if identifier in vocabulary:          # unseen substructures are dropped
                    rows.append(i); cols.append(vocabulary[identifier]); vals.append(n)
        q = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(len(query_mols), len(vocabulary)), dtype=np.float64)
        return decomposition.transform(q)
    return encode

mols = list(compounds.mol)
encoders = {
    "corpus includes test molecules": pretrain(mols),
    "corpus excludes test molecules": pretrain([mols[i] for i in idx_train]),
}
rows = []
for label, encode in encoders.items():
    z = encode(mols)
    for n in (25, 100, 800):
        scores = []
        for repeat in range(12):
            subset = np.random.default_rng(100 + repeat).permutation(idx_train)[:n]
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
            model.fit(z[subset], y[subset])
            scores.append(root_mean_squared_error(y[idx_test], model.predict(z[idx_test])))
        rows.append({"pretraining corpus": label, "labels used": n,
                     "test RMSE": np.mean(scores)})
print(pd.DataFrame(rows).pivot(index="labels used", columns="pretraining corpus",
                               values="test RMSE").to_string(float_format="{:.3f}".format))
```

The answer here is: no measurable effect, and not even a consistent sign. Including the test structures helps at 25 labels (2.119 against 2.277) and hurts slightly at 100 and 800 (1.353 against 1.282, 1.030 against 1.014). All three gaps are smaller than the repeat-to-repeat spread in the learning-curve table, so the correct conclusion is that this corpus is too small and this objective too weak to detect a leakage effect, not that no such effect exists.

Reporting that negative result is the point. The experiment is cheap — one extra pretraining run — and it converts an argument into a measurement. Two readings of structural overlap are defensible in general: the generous one is that the corpus supplies structures, not labels, and that a deployed model would see a corpus containing the new structures too, since public databases update; the strict one is that gains of 0.03 log units are exactly the size that papers are published for, so a benchmark whose molecules sat in the pretraining corpus cannot cleanly answer the question it claims to.

The resolution is procedural rather than philosophical. State whether your benchmark molecules were in your pretraining corpus, and show the ablation. Almost no paper does either.

## Reading a foundation-model paper

The claims in this area are made and contested with an unusual amount of heat, and most of the disagreements come down to five checkable things.

1. **Was the baseline given the same effort?** A tuned gradient-boosting model on good descriptors is a strong baseline, and it takes a day to build properly. A paper that compares a heavily tuned transformer against an untuned random forest has measured tuning effort.
2. **Which split?** Random splits flatter every representation and flatter learned ones most, because near-duplicates leak. Scaffold or cluster splits are the minimum for a transfer claim (Chapter 19).
3. **How many labels?** The pretraining advantage is a low-data claim. A table at a single large training-set size cannot support or refute it; a learning curve can.
4. **Was the pretraining corpus disjoint from the benchmark?** Usually unstated, as above.
5. **How many seeds?** Chapter 23 measured a 0.17 log unit spread across splits on this dataset. Differences smaller than that, reported once, are not differences.

Applied honestly, these questions do not say that chemical foundation models fail — careful work shows real gains in genuinely low-data settings, and the ability to hand a project a usable model from two hundred measurements is a significant practical thing {cite:p}`li2023,heid2024`. They say that the gains are specific, and that the field's headline comparisons are frequently measured under conditions that cannot distinguish a better representation from a friendlier split.

```{admonition} Summary
:class: tip
- Self-supervised pretraining learns from structures alone, so the corpus can be enormous; every objective hides part of a molecule and asks the model to recover the rest.
- Preprocessing borrowed from text can be wrong for chemistry. TF-IDF and length normalisation cost a third of this model's accuracy, because they discard the substructure counts that encode molecular size.
- A probe — a linear model from the frozen representation to a computed property — is how you find out what an embedding encodes. Ours read logP, size, rings and rotatable bonds out of 64 dimensions *better* than out of 4,096 fingerprint bits, because the factorisation pools correlated environments into smooth axes.
- The payoff is rearrangement, not new information: the embedding beat the fingerprint it was built from at 800 labels, 0.960 against 1.352.
- It did not beat 199 engineered descriptors at any label budget, and was worst of all in the low-data regime the pretraining story promises. On a property that is largely lipophilicity plus size, an expert descriptor is hard to beat with a thousand structures.
- Capacity must match the label budget: 16 dimensions was best at 25–100 labels, 128 at 800. "We used the pretrained embeddings" is an incomplete method description.
- Judge a pretraining claim on five questions: baseline effort, split type, label budget, pretraining-corpus overlap, and number of seeds.
```

## Exercises

**★ 1.** Rerun the probe table with 16, 32, 128 and 256 SVD components. Which properties degrade first as the embedding shrinks, and what does that ordering tell you about how the information is distributed?

**★ 2.** The weighting table was computed at two label budgets. Extend it to the full set of budgets and plot it. Does the penalty for length normalisation grow or shrink as labels become plentiful, and why?

**★★ 3.** Build the embedding from radius-1 substructures only, then from radius-3, and compare probe scores and downstream curves. Explain the result in terms of what each radius can see.

**★★ 4.** Replace the random split with the scaffold split of Chapter 19 and redraw the learning curves. Does the embedding keep its low-data advantage when the test compounds are structurally distinct?

**★★★ 5.** Enlarge the pretraining corpus with the 1,290 synthetic compounds enumerated in Chapter 21, so that the corpus is twice the size and the labelled set is unchanged. Does downstream performance improve, and at which label budgets? This is a miniature version of the scaling question the whole field is asking.

**★★★ 6.** Implement a masked-substructure objective: for each molecule, hold out one substructure identifier and train a model to predict it from the remaining ones. Compare the resulting embedding against the co-occurrence one on the probe table, and write a paragraph on why the objectives differ in what they capture.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
A representation that can predict is one half of the loop. Chapter 25 closes it: generating candidate molecules, scoring and constraining them, choosing what to make next with active learning, and the hard question of how to evaluate a set of molecules that nobody has ever synthesised.
```
