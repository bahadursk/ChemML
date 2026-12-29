---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Building Featurisation Pipelines That Hold Up

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 1–7 and introduces the scikit-learn interface that Module 4 relies on.
```

Everything so far has been done to a handful of molecules in a notebook cell. Real work is done to tens of thousands of them, repeatedly, by more than one person, over months.

What decides whether such a project produces a result anyone can reproduce? Rarely the model. Usually three humbler things: whether the step between structures and numbers gives the same numbers when run again, whether a molecule that failed is noticed, and whether you can still say in six months which row of the matrix was which compound.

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
fig, ax = cs.scheme(9.6, 4.6, 'The three ways a feature matrix goes wrong')
for y, picture, head, says, colour in [(80, "clock", "it changes", "run it again next month and the numbers differ", cs.CORAL),
                                       (50, "warning", "it fails quietly", "a molecule that could not be featurised became a row of zeros", cs.CORAL),
                                       (20, "person", "it loses its labels", "nobody can say which row was which compound", cs.CORAL)]:
    cs.icon(ax, 11, y, picture, size=7, colour=colour)
    cs.box(ax, 38, y, head, w=26, h=14, colour=colour, bold=True, fontsize=11)
    ax.text(54, y, cs._wrap(says, 36), va="center", fontsize=9.5, color=cs.INK)
cs.finish(fig, ax, 'Figure 8.1  None of these raises an error. All three invalidate everything downstream.')
```

This chapter builds the step properly. The featuriser becomes a scikit-learn transformer, so it can sit inside a pipeline and be fitted and applied with the same discipline as any other preprocessing. (Chapter 19 shows why that discipline is what keeps the test set from leaking into the training set.) Failures are handled on purpose, identity travels beside the features, results are cached, and the settings are hashed so that a number can be traced back to the code that produced it.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit import RDLogger
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(20261223)
```

## A featuriser that is a transformer

scikit-learn has one convention, and it is simple: a class with a `fit` method and a `transform` method.

`fit` looks at data and remembers something. `transform` uses what was remembered to convert data. Writing your featuriser this way costs a few extra lines and buys pipelines, cross-validation and grid search for nothing.

```{code-cell} ipython3
DESCRIPTORS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
               "NumRotatableBonds", "RingCount", "FractionCSP3", "NumAromaticRings",
               "HeavyAtomCount", "NHOHCount", "NOCount"]

class DescriptorFeaturiser(BaseEstimator, TransformerMixin):
    """Turn SMILES into a fixed set of RDKit descriptors."""

    def __init__(self, names=tuple(DESCRIPTORS), on_error="nan"):
        self.names = names
        self.on_error = on_error          # "nan" keeps the row, "raise" stops the run

    def fit(self, X, y=None):
        self.functions_ = {n: getattr(Descriptors, n) for n in self.names}
        self.feature_names_in_ = list(self.names)
        self.n_features_out_ = len(self.names)
        return self

    def _one(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            if self.on_error == "raise":
                raise ValueError(f"could not parse {smiles!r}")
            return [np.nan] * self.n_features_out_
        row = []
        for name, fn in self.functions_.items():
            try:
                row.append(float(fn(mol)))
            except Exception:
                row.append(np.nan)
            del name
        return row

    def transform(self, X):
        return np.asarray([self._one(s) for s in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names, dtype=object)

smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "not a molecule",
          "Cn1cnc2c1c(=O)n(C)c(=O)n2C"]
feat = DescriptorFeaturiser().fit(smiles)
X = feat.transform(smiles)
pd.DataFrame(X, columns=feat.get_feature_names_out(),
             index=["aspirin", "paracetamol", "broken", "caffeine"]).round(2)
```

Look at the broken row. It is all `NaN`, not an exception, which is the right default when you are looping over a public file where a few records are always unparseable.

But `NaN` is not an answer; it is a deferred question. You have three choices: drop the row, fill in a value, or stop and look at the molecule. Make the choice in code so that it is visible, which is what putting an imputer in the pipeline does.

```{code-cell} ipython3
pipeline = Pipeline([
    ("featurise", DescriptorFeaturiser()),
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
Xp = pipeline.fit_transform(smiles)
print("shape:", Xp.shape, " any NaN left:", bool(np.isnan(Xp).any()))
print("column means after scaling:", np.round(Xp.mean(axis=0), 3)[:6], "...")
```

The important property of this pipeline is not that it is tidy. It is that `fit` and `transform` are separate.

The imputer's medians and the scaler's means and standard deviations are learned during `fit`, from the training data alone. They are then *applied*, unchanged, to anything you transform later.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Why fit and transform are separate')
cs.icon(ax, 11, 78, "tick", size=4.4, colour=cs.SAGE)
cs.box(ax, 36, 78, "fit on the training rows", w=28, h=13, colour=cs.SAGE, bold=True, wrap=28)
cs.arrow(ax, (50, 78), (60, 78), colour=cs.SAGE, label="learns the means", label_offset=5)
cs.box(ax, 80, 78, "transform both sets with them", w=28, h=13, colour=cs.SAGE, wrap=28)
cs.icon(ax, 11, 40, "cross", size=4.4, colour=cs.CORAL)
cs.box(ax, 36, 40, "scale everything, then split", w=28, h=13, colour=cs.CORAL, bold=True, wrap=28)
cs.arrow(ax, (50, 40), (60, 40), colour=cs.CORAL, label="the mean knew the test set", label_offset=-6)
cs.box(ax, 80, 40, "a score that is too good to be true", w=28, h=13, colour=cs.CORAL, wrap=28)
cs.tip(ax, 50, 14, "This is leakage, and it is the most common form of it. Chapter 19 measures the damage.", w=86)
cs.finish(fig, ax, 'Figure 8.2  The whole point of a pipeline: nothing learned from data the model should not have seen.')
```

A script that scales the whole dataset and splits afterwards has already let the test set influence the training set. The score goes up and means less.

### A fingerprint featuriser

The same shape works for fingerprints, which Chapter 11 covers properly.

```{code-cell} ipython3
class MorganFeaturiser(BaseEstimator, TransformerMixin):
    """Hashed circular fingerprints as a dense binary matrix."""

    def __init__(self, radius=2, n_bits=1024, counts=False):
        self.radius = radius
        self.n_bits = n_bits
        self.counts = counts

    def fit(self, X, y=None):
        self.generator_ = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits)
        return self

    def _one(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return np.zeros(self.n_bits, dtype=np.int8), False
        fp = (self.generator_.GetCountFingerprintAsNumPy(mol) if self.counts
              else self.generator_.GetFingerprintAsNumPy(mol))
        return fp.astype(np.int8), True

    def transform(self, X):
        rows, ok = zip(*[self._one(s) for s in X])
        self.valid_ = np.array(ok)
        return np.vstack(rows)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"bit_{i}" for i in range(self.n_bits)], dtype=object)

fp_feat = MorganFeaturiser(n_bits=256).fit(smiles)
F = fp_feat.transform(smiles)
print("matrix:", F.shape, " bits set per molecule:", F.sum(axis=1), " valid:", fp_feat.valid_)
```

Look carefully at the failed molecule. It became a row of zeros, not a row of `NaN`, because a fingerprint matrix holds integers.

That is a far more dangerous kind of failure. A row of `NaN` stops a model from training and demands attention. A row of zeros is a perfectly valid-looking fingerprint that happens to mean nothing, and a model will train on it without complaint, learning that this compound resembles nothing else in the set. So the `valid_` flag is not decoration. Carry it and use it.

```{admonition} ⚠️ Silent failure has a shape
:class: warning
Descriptor failures look like `NaN` and are hard to miss. Fingerprint failures look like a molecule with no features, and are very easy to miss. Any featuriser that cannot fail loudly must return a validity mask, and the code that uses it must check the mask.
```

## Keeping identity beside the features

A feature matrix is an anonymous block of numbers. Nothing in it says which row was which compound.

That is fine until the first time you drop a row. Drop one from the features and not from the labels, and every row below the gap is now paired with the wrong answer. The model trains, the score looks ordinary, and the result is noise. Nothing in the output will tell you.

The cure is to keep the identifiers attached to the matrix, so that pandas lines the rows up for you and refuses when it cannot.

```{code-cell} ipython3
# Synthetic data: 12 compounds with one deliberate failure, written for this example.
catalogue = pd.DataFrame({
    "compound_id": [f"MIM-{i:03d}" for i in range(1, 13)],
    "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
               "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1CCC[C@H]1c1cccnc1", "OC(=O)c1ccccc1O",
               "c1ccccc1(", "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O", "NCCc1ccc(O)cc1",
               "CC(=O)Nc1ccc(OC)cc1", "OCC1OC(O)C(O)C(O)C1O", "CN(C)C(=N)NC(=N)N"],
})

def featurise_frame(frame, featuriser, smiles_col="smiles", id_col="compound_id"):
    """Featurise a DataFrame, keeping identity and reporting what was dropped."""
    featuriser = featuriser.fit(frame[smiles_col])
    matrix = featuriser.transform(frame[smiles_col])
    good = ~np.isnan(matrix).any(axis=1) if matrix.dtype.kind == "f" else np.ones(len(frame), bool)
    features = pd.DataFrame(matrix[good], columns=featuriser.get_feature_names_out(),
                            index=frame.loc[good, id_col])
    dropped = frame.loc[~good, [id_col, smiles_col]]
    return features, dropped

features, dropped = featurise_frame(catalogue, DescriptorFeaturiser())
print(f"{len(catalogue)} in -> {len(features)} featurised, {len(dropped)} dropped")
print(dropped.to_string(index=False))
features.head(3).round(2)
```

The matrix is indexed by compound ID, and the dropped record is reported rather than silently missing.

From here on, every operation can be traced back to a compound: merging labels, splitting, predicting, pointing at an outlier in a plot and asking what it is. A join on the index lines rows up by name instead of by position, and fails loudly when it cannot. This one habit prevents a class of error that is otherwise nearly undetectable.

## Caching, and how long things take

Descriptors are cheap; conformers and 3D descriptors are not (Chapter 6). A cache keyed on the structure and the featuriser's settings means you pay once.

```{code-cell} ipython3
class CachedFeaturiser(BaseEstimator, TransformerMixin):
    """Wrap any featuriser with a dictionary cache keyed on canonical SMILES."""

    def __init__(self, inner):
        self.inner = inner
        self.cache_ = {}
        self.hits_ = self.misses_ = 0

    def fit(self, X, y=None):
        self.inner = self.inner.fit(X)
        return self

    def _key(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        return Chem.MolToSmiles(mol) if mol else f"__bad__{smiles}"

    def transform(self, X):
        rows = []
        for s in X:
            key = self._key(s)
            if key in self.cache_:
                self.hits_ += 1
            else:
                self.misses_ += 1
                self.cache_[key] = self.inner.transform([s])[0]
            rows.append(self.cache_[key])
        return np.vstack(rows)

    def get_feature_names_out(self, input_features=None):
        return self.inner.get_feature_names_out()

# A list with the duplicate spellings of Chapter 1 in it
messy = list(catalogue.smiles) + ["O=C(O)c1ccccc1OC(C)=O", "OCC", "CCO"]
cached = CachedFeaturiser(DescriptorFeaturiser()).fit(messy)
t0 = time.perf_counter()
cached.transform(messy)
first = time.perf_counter() - t0
t0 = time.perf_counter()
cached.transform(messy)
second = time.perf_counter() - t0
print(f"first pass {1000 * first:.0f} ms ({cached.misses_} computed, {cached.hits_} cached)")
print(f"second pass {1000 * second:.0f} ms — {first / second:.0f}x faster")
```

Two things to notice.

The key is the *canonical* SMILES, so the two spellings of aspirin and the two of ethanol landed on the same entry even on the first pass: 13 computed, 17 served from cache. That is Chapter 1's canonicalisation paying for itself in compute time.

And the second pass was five times faster. For descriptors, which cost milliseconds, that is a convenience. Put Chapter 6's conformer generator inside the same wrapper, where cholesterol alone took nearly eight seconds, and the same few lines turn a repeated cross-validation from impractical into routine.

For a real project the cache lives on disk rather than in memory. The pattern is the same: canonical SMILES plus a hash of the featuriser's settings as the key, so that changing the fingerprint radius does not silently return the old numbers.

```{code-cell} ipython3
def featuriser_fingerprint(featuriser):
    """A short, stable hash of a featuriser's settings — the cache key's other half."""
    settings = {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in featuriser.get_params().items()
                if not hasattr(v, "get_params")}
    blob = json.dumps({"class": type(featuriser).__name__, "settings": settings},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]

for f in [DescriptorFeaturiser(), DescriptorFeaturiser(names=("MolWt", "TPSA")),
          MorganFeaturiser(), MorganFeaturiser(radius=3), MorganFeaturiser(n_bits=2048)]:
    print(f"{featuriser_fingerprint(f)}  {f}")
```

Five configurations, five different keys. Change the fingerprint radius and the key changes, so the cache cannot hand back the old numbers under the new settings.

Write that hash into the file name of any cached matrix, and into the metadata of any model you train. Then the question "which features was this model trained on?" has an answer instead of a guess. Chapter 23 builds this into a full record of a run.

## Testing a pipeline before you trust it

A featurisation pipeline deserves the same tests as any other code, and three of them catch almost everything.

```{code-cell} ipython3
def test_pipeline(featuriser, probe="CC(=O)Oc1ccccc1C(=O)O"):
    results = {}
    # 1. deterministic: the same input twice gives the same output
    f = featuriser.fit([probe])
    results["deterministic"] = np.array_equal(f.transform([probe]), f.transform([probe]))
    # 2. invariant to how the SMILES was written
    other = Chem.MolToSmiles(Chem.MolFromSmiles(probe), doRandom=True, canonical=False)
    results["spelling-invariant"] = np.allclose(f.transform([probe]), f.transform([other]),
                                                equal_nan=True)
    # 3. order-independent: featurising a batch equals featurising one by one
    batch = [probe, "CCO", "c1ccccc1"]
    one_by_one = np.vstack([f.transform([s]) for s in batch])
    results["batch == single"] = np.allclose(f.transform(batch), one_by_one, equal_nan=True)
    return results

for name, f in [("descriptors", DescriptorFeaturiser()), ("Morgan", MorganFeaturiser())]:
    print(f"{name:<12} {test_pipeline(f)}")
```

All pass, and each would have caught a real bug. **Determinism** fails when a featuriser embeds conformers without a fixed seed, which is the most common non-reproducible step in molecular machine learning. **Spelling invariance** fails when a descriptor depends on atom order — a genuine hazard for anything computed from a traversal rather than from the graph. **Batch equality** fails when a transformer accidentally fits something on the batch it is transforming, which is leakage wearing a disguise.

```{code-cell} ipython3
features, _ = featurise_frame(catalogue, DescriptorFeaturiser())
corr = features.corr().abs()
fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(corr, cmap="BuPu", vmin=0, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
ax.set_title("How much the descriptor columns repeat each other", color=PLUM, fontweight="bold")
plt.colorbar(im, ax=ax, shrink=0.8, label="|Pearson r|")
plt.tight_layout()
plt.show()
pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
         .stack().sort_values(ascending=False).head(4))
print("most redundant pairs:")
print(pairs.round(2).to_string())
```

Twelve columns, and several of them are nearly the same column. Heavy-atom count and molecular weight correlate at 0.99, because both count atoms; the donor count and `NHOHCount` at 0.98, because both count N–H and O–H; and cLogP runs against the polar counts at 0.85, because polarity is most of what makes a molecule less oily. That redundancy is not a bug — it is what descriptor sets look like — but it changes how a linear model behaves (Chapter 14) and makes feature importances hard to read (Chapter 20). Looking at this matrix before modelling takes thirty seconds and prevents a lot of confusion later.

```{admonition} Summary
:class: tip
- Write featurisers as scikit-learn transformers (`fit`, `transform`, `get_feature_names_out`); pipelines, cross-validation and grid search then work without extra code.
- Keep `fit` and `transform` separate so that scaling and imputation learn only from training data — this is the commonest leak in molecular ML.
- Descriptor failures look like `NaN`; fingerprint failures look like an all-zero row. Return and check a validity mask.
- Index the feature matrix by compound ID so that rows and labels cannot drift apart.
- Cache on canonical SMILES plus a hash of the featuriser's settings; record that hash with the model.
- Test a featuriser for determinism, spelling invariance and batch equality before using it.
- Look at the correlation matrix of your descriptors before modelling, not after the results surprise you.
```

## Exercises

**★ 1.** Add three descriptors of your choice to `DescriptorFeaturiser` and confirm that `get_feature_names_out` and the matrix stay in step.

**★ 2.** Build a pipeline of featuriser, imputer and scaler, fit it on eight molecules and transform three others. Show that the scaler's means come from the eight, not the three.

**★★ 3.** Write a featuriser that returns the SMARTS functional-group counts of Chapter 2. Give it the same transformer interface, test it with `test_pipeline`, and apply it to twenty molecules.

**★★ 4.** Extend `CachedFeaturiser` so that the cache persists to disk, keyed on canonical SMILES and `featuriser_fingerprint`. Show that a fresh Python process reuses the cache, and that changing a setting correctly misses it.

**★★★ 5.** Build a deliberately broken featuriser that depends on the order of the input (for example, by standardising within `transform`). Show that `test_pipeline` catches it, and explain which of the three tests fails and why.

**★★★ 6.** Featurise 200 molecules of your choice with descriptors, with 1024-bit Morgan fingerprints and with both concatenated. Report the matrix shapes, the memory each uses, the time each takes, and the fraction of columns in each that are constant across your set. Which representation would you take into Chapter 13, and why?

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Every model in Modules 4 and 5 is fitted to the output of a pipeline like this one. When a published result cannot be reproduced, the featurisation step — an unseeded conformer generator, an unrecorded fingerprint radius, a scaler fitted before the split — is a more likely culprit than the model.
```
