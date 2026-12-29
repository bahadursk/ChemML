---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Rigorous Validation: Splits, Leakage and Randomisation

```{admonition} 🟣 Research level · builds on Chapters 13–18
:class: track-3
The chapter that makes every earlier number worse. That is the point: a model that looks worse under an honest test has not got worse, it has stopped lying.
```

Every score in this book so far came from a random split. A random split asks one question: *given a sample of this collection, how well do we predict the rest of the same collection?*

That is almost never the question a project needs answered. The real question is about compounds that have not been made yet, from series that may not exist yet, measured next year.

A random split flatters a model's ability to answer that, because the test compounds have close analogues sitting in the training set.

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
fig, ax = cs.scheme(9.6, 4.4, 'Two questions that give very different numbers')
cs.box(ax, 27, 81, "the question a random split asks", w=44, h=11, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.box(ax, 75, 81, "the question a project asks", w=44, h=11, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.detail(ax, 27, 74, "fill in the gaps in a collection I already have", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 74, "predict chemistry I have not made yet", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.molecule(ax, 14, 50, "CC(=O)Nc1ccc(O)cc1", w=22, h=20, label="in training")
cs.molecule(ax, 40, 50, "CCOc1ccc(NC(C)=O)cc1", w=24, h=20, label="in test: a close relative")
cs.molecule(ax, 64, 50, "CC(=O)Nc1ccc(O)cc1", w=22, h=20, label="in training")
cs.molecule(ax, 90, 50, "C1CC2CCC1(CC2)C(=O)NC1CC1", w=26, h=20, label="in test: a new scaffold")
cs.tip(ax, 50, 16, "The model did not change between these two pictures. Only the question did.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 19.1  A random split tests interpolation; a project needs extrapolation.')
```

This chapter replaces the random split with splits that mimic the real task, hunts for the leakage that quietly inflates published results, and introduces the one experiment that detects a model fitted to noise: y-randomisation. It ends with the short piece of a methods section that lets someone else reproduce your split exactly.

```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(19)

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
compounds["scaffold"] = [Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
                         for m in compounds.mol]

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]              # Chapter 14's tame() step
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fingerprints = [generator.GetFingerprint(m) for m in compounds.mol]
print(f"{len(compounds)} compounds, {compounds.scaffold.nunique()} Bemis–Murcko scaffolds")
```

## Three ways to split, and what each one asks

The three rules below differ in one way: what they refuse to let the model see.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Three splitting rules')
for x, name, body, colour in [(20, "random", "shuffle the rows and cut", cs.OCEAN),
                              (50, "scaffold", "whole Bemis\u2013Murcko scaffolds go to one side", cs.SAGE),
                              (80, "cluster", "whole similarity clusters go to one side", cs.CORAL)]:
    cs.box(ax, x, 84, name, w=26, h=11, colour=colour, fontsize=10.5, bold=True)
    cs.detail(ax, x, 68, body, colour=colour, wrap=28, fontsize=9.5)
    cs.chip(ax, x, 50, ["easy", "harder", "hardest"][[20, 50, 80].index(x)], colour=colour)
cs.box(ax, 50, 32, "median similarity of a test compound to its nearest training compound: 0.53, 0.36, 0.32", w=86, h=13, colour=cs.PLUM, wrap=76, fontsize=9.5, bold=True)
cs.tip(ax, 50, 12, "That one number says how hard your test set really was. Publish it.", w=90, wrap=80)
cs.finish(fig, ax, 'Figure 19.2  The rule decides how much help the model gets.')
```


```{code-cell} ipython3
def random_split(fraction=0.2, seed=42):
    order = np.random.default_rng(seed).permutation(len(compounds))
    cut = int(len(order) * fraction)
    return order[cut:], order[:cut]

def group_split(groups, fraction=0.2):
    """Fill the training set with the largest groups; the rarest groups become the test set."""
    ordered = sorted(groups, key=len, reverse=True)
    target = len(compounds) * (1 - fraction)
    train, test = [], []
    for group in ordered:
        (train if len(train) + len(group) <= target else test).extend(group)
    return np.array(train), np.array(test)

def scaffold_split(fraction=0.2):
    """Whole Bemis-Murcko scaffold groups go to one side; rare scaffolds are the test set."""
    return group_split(list(compounds.groupby("scaffold").indices.values()), fraction)

def cluster_split(fraction=0.2, cutoff=0.6):
    """Butina clusters (Chapter 12) go to one side as a whole."""
    distances = []
    for i in range(1, len(fingerprints)):
        distances.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(
            fingerprints[i], fingerprints[:i])))
    clusters = Butina.ClusterData(distances, len(fingerprints), cutoff, isDistData=True)
    return group_split([list(c) for c in clusters], fraction)

splits = {"random": random_split(), "scaffold": scaffold_split(), "cluster": cluster_split()}
for label, (train, test) in splits.items():
    similarity = [max(DataStructs.BulkTanimotoSimilarity(fingerprints[i],
                                                         [fingerprints[j] for j in train]))
                  for i in test]
    print(f"{label:<9} train {len(train):>4}, test {len(test):>3}; "
          f"median similarity of a test compound to its nearest training compound "
          f"{np.median(similarity):.2f}")
```

That last number is the whole chapter in one line.

Under a random split, a typical test compound has a relative at Tanimoto 0.53 in the training set. Under a scaffold split, 0.36. Under a cluster split, 0.32.

The model is being asked a harder — and far more realistic — question.

```{code-cell} ipython3
model = HistGradientBoostingRegressor(random_state=0, max_iter=400)
rows = []
for label, (train, test) in splits.items():
    model.fit(X.iloc[train], y[train])
    prediction = model.predict(X.iloc[test])
    rows.append({"split": label, "test compounds": len(test),
                 "RMSE": root_mean_squared_error(y[test], prediction),
                 "R2": r2_score(y[test], prediction),
                 "within 1 log unit": np.mean(np.abs(prediction - y[test]) < 1)})
print(pd.DataFrame(rows).set_index("split").round(3).to_string())
```

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
for ax, (label, (train, test)) in zip(axes, splits.items()):
    model.fit(X.iloc[train], y[train])
    prediction = model.predict(X.iloc[test])
    ax.scatter(y[test], prediction, s=18, alpha=0.6, color=OCEAN, edgecolor="white", lw=0.3)
    limits = (-12, 3)
    ax.plot(limits, limits, color=PLUM, lw=1.2)
    ax.set(xlim=limits, ylim=limits, xlabel="measured log S",
           title=f"{label} split (RMSE {root_mean_squared_error(y[test], prediction):.2f})")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("predicted log S")
fig.suptitle("The same model, three ways of asking the question", fontweight="bold", color=PLUM)
plt.tight_layout()
plt.show()
```

The same model, the same data, three numbers: RMSE 0.69 under the random split, 0.95 under the scaffold split, 0.91 under the cluster split. The fraction of predictions within one log unit falls from 85% to 73%.

Nothing about the model changed. The question did.

Which number belongs in a paper depends on the claim being made.

- "This model interpolates within a known collection" — the random split is evidence for that, and for nothing more.
- "This model predicts new chemistry" — only the scaffold or cluster number is evidence for that.

```{admonition} ⚗️ Chemistry note
:class: chem-note
A scaffold split is a proxy, not a definition of novelty. Bemis–Murcko scaffolds ignore side chains, so two compounds with the same scaffold and very different substituents land on the same side, while a ring expansion that a chemist would call a small change puts them on opposite sides. For a project with real series, split by series. For a project with a time axis, split by date — it is the only split that cannot be gamed.
```

## Time splits, where you have dates

If your records carry a measurement date, use it. A time split reproduces exactly what will happen in deployment: the model trained on everything known up to a point, tested on what came afterwards, including whatever chemistry the project moved to in the meantime.

```{code-cell} ipython3
# This dataset has no dates, so we simulate the structure a time split exposes:
# later compounds are systematically larger, as medicinal-chemistry series tend to grow.
order = np.argsort(compounds.mol.map(lambda m: m.GetNumHeavyAtoms()).to_numpy()
                   + rng.normal(scale=2.0, size=len(compounds)))
cut = int(0.8 * len(order))
early, late = order[:cut], order[cut:]
model.fit(X.iloc[early], y[early])
prediction = model.predict(X.iloc[late])
print(f"'earlier' compounds: mean {compounds.mol[early].map(lambda m: m.GetNumHeavyAtoms()).mean():.1f} heavy atoms")
print(f"'later' compounds:   mean {compounds.mol[late].map(lambda m: m.GetNumHeavyAtoms()).mean():.1f} heavy atoms")
print(f"RMSE on the later compounds: {root_mean_squared_error(y[late], prediction):.3f}")
print(f"mean prediction error (bias): {np.mean(prediction - y[late]):+.3f} log units")
```

Notice the bias, not just the error. When the test compounds differ systematically from the training ones, a model does not merely become less accurate — it becomes *wrong in a direction*, because it extrapolates from a trend it learned on a narrower range. A bias term of this size would quietly misrank an entire library.

## Leakage

Leakage is information crossing from the test set into training that would not be available in reality. It has three common forms in cheminformatics, and all three inflate scores without producing a single error message.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three ways information crosses the line')
cs.box(ax, 50, 80, "leakage: the test set answers a question it should not know", w=80, h=11, colour=cs.PLUM, wrap=66, fontsize=10.5, bold=True)
for x, name, body, colour, ic in [(20, "duplicates", "the same compound under two names, one each side", cs.CORAL, "cross"),
                                  (50, "analogues", "not identical, but close enough that the answer is known", cs.OCEAN, "network"),
                                  (80, "preprocessing", "a scaler or selector fitted on all the data", cs.SAGE, "gear")]:
    cs.box(ax, x, 66, name, w=26, h=11, colour=colour, fontsize=10, bold=True)
    cs.icon(ax, x, 50, ic, size=8, colour=colour)
    cs.detail(ax, x, 36, body, colour=colour, wrap=28, fontsize=9)
cs.tip(ax, 50, 14, "The fixes: de-duplicate by InChIKey, report similarity bands, and put every fitted step in a Pipeline.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 19.3  Leakage is silent: nothing fails, the score just improves.')
```


```{code-cell} ipython3
# 1. Duplicates. The same compound under two names, one in each side of the split.
with_duplicates = raw.reset_index(drop=True)      # the original file, before merging by InChIKey
X_dup = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                      for m in with_duplicates.mol], columns=names)[X.columns]
y_dup = with_duplicates.logS.to_numpy()
duplicate_mask = with_duplicates.duplicated("inchikey", keep=False).to_numpy()

train_idx = np.array([i for i in range(len(with_duplicates)) if i % 5 != 0])
test_idx = np.array([i for i in range(len(with_duplicates)) if i % 5 == 0])
model.fit(X_dup.iloc[train_idx], y_dup[train_idx])
prediction = model.predict(X_dup.iloc[test_idx])

leaked = np.array([with_duplicates.inchikey[i] in set(with_duplicates.inchikey[train_idx])
                   for i in test_idx])
print(f"{int(leaked.sum())} of {len(test_idx)} test records have their twin in the training set")
if leaked.sum() > 2:
    print(f"  RMSE on those records      : {root_mean_squared_error(y_dup[test_idx][leaked], prediction[leaked]):.3f}")
    print(f"  RMSE on the rest           : {root_mean_squared_error(y_dup[test_idx][~leaked], prediction[~leaked]):.3f}")
```

Only five records in this file are affected, because Chapter 13 already merged the duplicates. But look at their error: **0.11, against 0.60 for everything else.**

A record whose twin sits in the training set is not being predicted. It is being recalled.

In a dataset assembled from several sources — where the same compound appears under a trade name, a code number and a salt form — those records can be a tenth of the test set, and they will carry your reported score.

```{code-cell} ipython3
# 2. Analogues. Not identical, but close enough that the answer is effectively known.
train, test = splits["random"]
nearest = np.array([max(DataStructs.BulkTanimotoSimilarity(
    fingerprints[i], [fingerprints[j] for j in train])) for i in test])
model.fit(X.iloc[train], y[train])
prediction = model.predict(X.iloc[test])
error = np.abs(prediction - y[test])
bands = pd.cut(nearest, [0, 0.4, 0.6, 0.8, 1.0])
print(pd.DataFrame({"nearest training similarity": bands, "absolute error": error,
                    "n": 1}).groupby("nearest training similarity", observed=True)
      .agg(compounds=("n", "sum"), mean_error=("absolute error", "mean")).round(3).to_string())
```

Accuracy depends strongly on how close the nearest training compound is. That is not a flaw in the model — it is how similarity-based prediction works — but it means a test set stuffed with analogues reports a number that will not survive contact with new chemistry. Always publish this table alongside your score.

```{code-cell} ipython3
# 3. Preprocessing leakage, measured rather than asserted (see also Chapter 14).
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline

train, test = splits["scaffold"]
leaky_scaler = StandardScaler().fit(X)                      # fitted on EVERYTHING
leaky = make_pipeline(RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(
    leaky_scaler.transform(X.iloc[train]), y[train])
leaky_rmse = root_mean_squared_error(y[test], leaky.predict(leaky_scaler.transform(X.iloc[test])))

honest = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(
    X.iloc[train], y[train])
honest_rmse = root_mean_squared_error(y[test], honest.predict(X.iloc[test]))
print(f"scaler fitted on all data (leaky): RMSE {leaky_rmse:.3f}")
print(f"scaler fitted on training only   : RMSE {honest_rmse:.3f}")
```

Scaling leakage is small here — and note that the leaky version came out slightly *worse*, because a scaler fitted on all the data is not guaranteed to help the model, only to invalidate the test. That unpredictability is why this one survives in so many codebases: it rarely produces an obviously suspicious number. Treat it as a hygiene rule rather than a judgement call: anything fitted — a scaler, an imputer, a feature selector, a target transformation — is fitted on training folds only, and `Pipeline` exists precisely so you cannot forget.

## y-randomisation

The oldest and best sanity check in QSAR, and it takes one line.

Shuffle the labels, destroying any real relationship between structure and property, then run the **entire** modelling procedure again — selection, tuning, cross-validation, all of it.

A trustworthy procedure now produces nothing. If it still produces a decent score, that score was coming from the procedure, not from the chemistry.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'What a shuffled run should look like')
cs.box(ax, 26, 84, "shuffle the labels", w=38, h=11, colour=cs.PLUM, wrap=34, fontsize=10, bold=True)
cs.arrow(ax, (46, 84), (56, 84), colour="#9aa7ad")
cs.box(ax, 76, 84, "re-run the whole procedure", w=38, h=11, colour=cs.PLUM, wrap=34, fontsize=10, bold=True)
cs.box(ax, 26, 56, "healthy: no better than predicting the mean", w=38, h=14, colour=cs.SAGE, wrap=34, fontsize=10, bold=True)
cs.box(ax, 76, 56, "alarming: still a respectable score", w=38, h=14, colour=cs.CORAL, wrap=34, fontsize=10, bold=True)
cs.detail(ax, 26, 40, "here: 2.37 against 2.10 for the mean, and the real model at 0.64", colour=cs.SAGE, wrap=40, fontsize=9.5)
cs.detail(ax, 76, 40, "the pipeline is fitting noise; find out which step", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.tip(ax, 50, 16, "With fifty compounds and two hundred descriptors this test is not optional.", w=90, wrap=80)
cs.finish(fig, ax, 'Figure 19.4  Shuffle the labels and the model should collapse.')
```


```{code-cell} ipython3
folds = KFold(5, shuffle=True, random_state=0)
real = -cross_val_score(model, X, y, cv=folds, scoring="neg_root_mean_squared_error").mean()

shuffled_scores = []
for repeat in range(10):
    shuffled = np.random.default_rng(repeat).permutation(y)
    shuffled_scores.append(-cross_val_score(model, X, shuffled, cv=folds,
                                            scoring="neg_root_mean_squared_error").mean())
shuffled_scores = np.array(shuffled_scores)
print(f"real labels          : RMSE {real:.3f}")
print(f"shuffled labels      : RMSE {shuffled_scores.mean():.3f} ± {shuffled_scores.std():.3f} "
      f"over {len(shuffled_scores)} shuffles")
print(f"standard deviation of y (predicting the mean): {y.std():.3f}")
print(f"z-score of the real model against the shuffled distribution: "
      f"{(shuffled_scores.mean() - real) / shuffled_scores.std():.1f}")
```

Three things to check in that output. The shuffled models should be no better than predicting the mean — here they are slightly worse, which is correct, because a flexible model fitted to noise is worse than useless. The real model should sit many standard deviations away from the shuffled distribution. And if your dataset is small, this experiment is not optional: with fifty compounds and two hundred descriptors, impressive-looking models appear from shuffled labels routinely.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(shuffled_scores, bins=8, color="#9aa7ad", alpha=0.9, label="shuffled labels")
ax.axvline(real, color=CORAL, lw=2.5, label="real labels")
ax.axvline(y.std(), color=OCEAN, lw=1.5, ls="--", label="predicting the mean")
ax.set(xlabel="cross-validated RMSE (log units)", ylabel="runs", title="y-randomisation")
ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

## Reporting a split so that others can repeat it

A methods section that says "the data was split 80:20" is not reproducible. Somebody else running the same words will get a different split, and a different number.

What makes it reproducible is small, and fits in one JSON block: the rule, the seed, the resulting sizes, and a hash of the actual membership.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'What a reproducible split record contains')
for x, name, body, colour in [(16, "the rule", "scaffold, cluster, random, by date", cs.OCEAN),
                              (38, "the seed", "the exact number you used", cs.SAGE),
                              (62, "the sizes", "how many each side holds", cs.CORAL),
                              (86, "a hash of the members", "so a reader can check they rebuilt it", cs.PLUM)]:
    cs.box(ax, x, 80, name, w=21, h=12, colour=colour, wrap=20, fontsize=9.5, bold=True)
    cs.detail(ax, x, 62, body, colour=colour, wrap=22, fontsize=9)
cs.tip(ax, 50, 32, "Add the median nearest-neighbour similarity and the count of unseen scaffolds, and the split can be compared with anyone else's.", w=92, wrap=88)
cs.finish(fig, ax, 'Figure 19.5  Four lines that remove a whole class of irreproducible comparison.')
```


```{code-cell} ipython3
def describe_split(label, train, test, rule):
    def fingerprint_of(indices):
        keys = sorted(compounds.inchikey[i] for i in indices)
        return hashlib.sha256("".join(keys).encode()).hexdigest()[:16]
    nearest = [max(DataStructs.BulkTanimotoSimilarity(fingerprints[i],
                                                      [fingerprints[j] for j in train]))
               for i in test]
    return {"split": label, "rule": rule, "n_train": len(train), "n_test": len(test),
            "train_hash": fingerprint_of(train), "test_hash": fingerprint_of(test),
            "median_nearest_similarity": round(float(np.median(nearest)), 3),
            "test_scaffolds_unseen": int(sum(
                compounds.scaffold[i] not in set(compounds.scaffold[train]) for i in test))}

record = [describe_split("random", *splits["random"], "seed 42, uniform permutation"),
          describe_split("scaffold", *splits["scaffold"], "Bemis–Murcko, largest groups train"),
          describe_split("cluster", *splits["cluster"], "Butina ECFP4, distance cut-off 0.6")]
print(json.dumps(record, indent=2))
```

Save that next to the model. The hashes let a reader verify they reconstructed the same split; the unseen-scaffold count tells them how hard the test actually was; and the median similarity lets them compare your "hard" split with somebody else's. Three numbers, and a whole class of irreproducible comparison disappears.

```{admonition} Summary
:class: tip
- A random split measures interpolation within a collection. Scaffold, cluster and time splits measure what projects actually need, and all three give worse numbers.
- Report the median similarity between test compounds and their nearest training neighbour: it says how hard the test was.
- Under a realistic split the error grows *and* acquires a bias; extrapolation is directional.
- Leakage comes from duplicates, from analogues, and from preprocessing fitted on all the data. Use InChIKey de-duplication, similarity bands and `Pipeline` respectively.
- Shuffle the labels and re-run the whole procedure: a trustworthy pipeline then performs no better than predicting the mean.
- Publish the split rule, the seed, the sizes and a hash of the membership.
```

## Exercises

**★ 1.** Repeat the three-split comparison with ridge instead of boosting. Does the gap between random and scaffold splits depend on the model?

**★ 2.** Plot the test error against nearest-training-set similarity for the scaffold split, and compare the shape with the random split's.

**★★ 3.** Implement a split that puts every compound containing a nitro group in the test set. Report the error and the bias, and say what question that split answers.

**★★ 4.** Run y-randomisation on a 60-compound subset with all 199 descriptors and a flexible model. Report how often a shuffled model beats predicting the mean, and what that implies for small published QSAR studies.

**★★★ 5.** Construct a leakage demonstration of your own: take the full dataset *before* InChIKey merging, split randomly, and quantify the inflation caused by duplicate records alone. Express the result as a percentage of the honest RMSE.

**★★★ 6.** Take a QSAR paper from the open literature that reports a random-split result, and write a paragraph stating exactly what claim its number supports — and what evidence would be needed for the claim the paper actually makes.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
With a defensible split in hand, the remaining question is what to report from it. Chapter 20 takes the metrics apart — what each one hides, why a calibrated probability is worth more than an accurate label, and how to explain a single prediction to the chemist who has to act on it.
```
