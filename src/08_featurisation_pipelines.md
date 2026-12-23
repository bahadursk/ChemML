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

Everything so far has been done to a handful of molecules in a notebook cell. Real work is done to tens of thousands, repeatedly, by more than one person, over months — and the thing that decides whether such a project produces a reproducible result is rarely the model. It is whether the step between structures and numbers can be run again and give the same numbers, whether a molecule that fails featurisation is noticed, and whether you can still say, six months later, which row of the feature matrix was which compound.

This chapter builds that step properly. A featuriser becomes a scikit-learn transformer, so it can go inside a pipeline and be fitted and applied with the same discipline as any other preprocessing — which, as Chapter 14 will show, is what keeps information from the test set leaking into the training set. Failures are handled explicitly, identity is carried alongside the features, results are cached, and the whole thing is versioned so that a number can be traced to the code that produced it.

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

scikit-learn's convention is simple: a class with `fit` and `transform`. Writing a featuriser this way costs a few lines and buys cross-validation, pipelines and grid search for free.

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

The broken row is all `NaN` rather than a crash, which is the right default for a loop over a public file. What you do with it is a decision, not an accident: drop the row, impute, or stop and look. An imputer in the pipeline makes the choice explicit.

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

The important property of this pipeline is not convenience. It is that `fit` and `transform` are separate: the imputer's medians and the scaler's means come from the data you fit on, and are then *applied* to anything you transform later. A script that scales the whole dataset before splitting has already let the test set influence the training set, which is the leakage of Chapter 19 in its most common form.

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

Note that a failed molecule here becomes an all-zero row, not a `NaN` row, because a fingerprint matrix is integer. An all-zero fingerprint is a *valid-looking* row that means nothing, and a model will happily train on it — so the `valid_` flag is not decoration. Carry it and use it.

```{admonition} ⚠️ Silent failure has a shape
:class: warning
Descriptor failures look like `NaN` and are hard to miss. Fingerprint failures look like a molecule with no features, and are very easy to miss. Any featuriser that cannot fail loudly must return a validity mask, and the code that uses it must check the mask.
```

## Keeping identity beside the features

A feature matrix is an anonymous block of numbers. The moment you filter, sort or drop rows, the link to the compounds is at risk, and a model trained on mismatched rows and labels produces a plausible-looking result that is pure noise.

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

The feature matrix is indexed by compound ID. Every later operation — merging labels, splitting, predicting, plotting an outlier — can be traced back to a compound, and a join on the index will refuse to line up the wrong rows instead of silently doing so. This single habit prevents a whole class of error that is otherwise almost undetectable.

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

Two things to notice. The cache key is the *canonical* SMILES, so the two spellings of aspirin and the two of ethanol hit the same entry even on the first pass — the de-duplication of Chapter 1 paying for itself in compute. And the second pass is several times faster. For descriptors, which cost milliseconds, that saving is a convenience; put a conformer generator inside the same wrapper, where one molecule costs seconds, and the same few lines turn a repeated cross-validation from impractical into routine.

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

Five configurations, five different keys. Write that hash into the file name of any cached matrix and into the metadata of any model you train, and the question "which features was this trained on?" has an answer rather than a guess.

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
