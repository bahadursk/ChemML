---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Validation Discipline and the Applicability Domain

```{admonition} 🟣 Research level · builds on Chapters 13–15
:class: track-3
The chapter that decides whether anyone should believe your model. Longer than the others in this module, deliberately.
```

A model produces a number for every molecule you give it, including molecules it has no business being asked about. Hand a solubility model a protein fragment, an inorganic salt or a dye unlike anything it was trained on, and it will answer with the same four decimal places it uses for aspirin. It cannot refuse, and it does not flinch.

Everything in this chapter exists to put that honesty back in by hand. Two ideas do the work.

**Validation discipline** is the separation of three jobs — fitting parameters, choosing between models, estimating performance — so thoroughly that nothing leaks from the last into the first two.

**The applicability domain** is the region of chemical space where that estimate applies. A model without a stated domain is a model whose error bar is a fiction, and regulators, reviewers and colleagues are all entitled to ask for one {cite:p}`sahigara2012`.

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
fig, ax = cs.scheme(9.6, 4.4, 'The two questions this chapter answers')
cs.box(ax, 27, 82, "Is the reported error honest?", w=44, h=12, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 82, "Does it apply to THIS compound?", w=44, h=12, colour=cs.CORAL, fontsize=10.5, bold=True)
cs.detail(ax, 27, 64, "keep fitting, choosing and estimating apart", colour=cs.OCEAN, wrap=34, fontsize=9.5)
cs.detail(ax, 75, 64, "state where the model was taught, and where it was not", colour=cs.CORAL, wrap=34, fontsize=9.5)
cs.molecule(ax, 22, 40, "CC(=O)Oc1ccccc1C(=O)O", w=26, h=20, label="inside: many relatives in training")
cs.molecule(ax, 70, 40, "CCCCCCCCCCCCCCCCCCCC(=O)O", w=34, h=18, label="outside: the model guesses")
cs.tip(ax, 50, 12, "A model that cannot say \u201cI do not know\u201d will say something wrong instead.", w=90)
cs.finish(fig, ax, 'Figure 16.1  Validation makes the number honest; the domain says when to use it.')
```


```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_curve, roc_auc_score,
                             roc_curve, root_mean_squared_error)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(3)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

# Delaney (2004), prepared as in Chapters 13-15; see data/README.md.
raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]          # Chapter 14's tame() step
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()
X_train, X_test, y_train, y_test, train_rows, test_rows = train_test_split(
    X, y, compounds.index, test_size=0.2, random_state=42)
folds = KFold(5, shuffle=True, random_state=0)
print(f"{X.shape[1]} descriptors, train {len(X_train)}, test {len(X_test)}")
```

## Train, validation and test are three separate jobs

Three sets, three jobs, and they do not share.

1. **Training set** — fits the parameters. Coefficients, splits, leaf values.
2. **Validation set**, or the inner folds of a cross-validation — chooses between options. Which model, which features, which settings, which threshold.
3. **Test set** — does one thing, once. It estimates how well the chosen model will do on data nobody has seen.

The moment a test score influences a choice, it has become a validation set, and you are left with nothing to estimate performance with.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Three jobs that must not share data')
for x, title, body, colour in [(20, "TRAIN", "fit the parameters", cs.OCEAN),
                               (50, "VALIDATE", "choose between options", cs.SAGE),
                               (80, "TEST", "estimate performance, once", cs.CORAL)]:
    cs.box(ax, x, 74, title, w=24, h=12, colour=colour, fontsize=11, bold=True)
    cs.detail(ax, x, 60, body, colour=colour, wrap=26, fontsize=9.5)
cs.arrow(ax, (33, 74), (37, 74), colour="#9aa7ad")
cs.arrow(ax, (63, 74), (67, 74), colour="#9aa7ad")
cs.arrow(ax, (80, 48), (50, 48), colour=cs.CORAL, dashed=True)
cs.detail(ax, 65, 40, "any arrow this way turns the test set into a validation set", colour=cs.CORAL, wrap=52, fontsize=9.5)
cs.tip(ax, 50, 20, "You get one honest number per clean test set. Spend it last.", w=78)
cs.finish(fig, ax, 'Figure 16.2  Information is allowed to flow one way only.')
```

The cost is easy to measure. Below, thirty perfectly reasonable settings are each scored on the *test* set and the best is picked — the procedure everybody knows is wrong and many papers contain.

```{code-cell} ipython3
settings = [{"learning_rate": lr, "max_depth": d, "min_samples_leaf": leaf}
            for lr in (0.03, 0.06, 0.1, 0.2, 0.4)
            for d in (3, 5, 8)
            for leaf in (10, 30)]
validation_scores, test_scores = [], []
for setting in settings:
    estimator = HistGradientBoostingRegressor(random_state=0, max_iter=200, **setting)
    validation_scores.append(-cross_val_score(estimator, X_train, y_train, cv=folds,
                                              scoring="neg_root_mean_squared_error").mean())
    test_scores.append(root_mean_squared_error(y_test,
                                               estimator.fit(X_train, y_train).predict(X_test)))

chosen_by_validation = int(np.argmin(validation_scores))
chosen_by_test = int(np.argmin(test_scores))
print(f"{len(settings)} settings scored on both")
print(f"chosen by cross-validation : CV {validation_scores[chosen_by_validation]:.3f}, "
      f"test {test_scores[chosen_by_validation]:.3f}")
print(f"chosen by the test set     : CV {validation_scores[chosen_by_test]:.3f}, "
      f"test {test_scores[chosen_by_test]:.3f}  <- not an estimate of anything")
print(f"average test score across all settings: {np.mean(test_scores):.3f}")
```

Read the three numbers in order.

The **second line** is the honest one: a setting chosen without looking at the test set, scoring 0.574 on it.

The **third line** is what shopping buys: 0.537, a number lower than the model deserves, paid for with the only clean data you had.

The **fourth** gives the scale — the average over all thirty settings is 0.573, so almost the whole "improvement" is the minimum of a noisy sample, not a better model.

The gap is small here because the test set holds 224 compounds and the settings are similar. On a 40-compound test set with a hundred candidate models, the same procedure can manufacture half a log unit out of nothing.

## Nested cross-validation

When the dataset is too small to spare a test set, **nested cross-validation** does both jobs with the same data. An inner loop chooses the settings. An outer loop then scores the result on folds the choosing never saw.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Nested cross-validation in one picture')
cs.box(ax, 50, 79, "outer fold 1 of 5: these compounds are set aside", w=80, h=12, colour=cs.CORAL, wrap=60, fontsize=10, bold=True)
cs.box(ax, 50, 61, "everything else goes to the inner loop, which tries every setting and picks a winner", w=78, h=13, colour=cs.OCEAN, wrap=70, fontsize=10)
cs.arrow(ax, (50, 72.5), (50, 68.5), colour="#9aa7ad")
cs.arrow(ax, (50, 54), (50, 48), colour="#9aa7ad")
cs.box(ax, 50, 41, "the winner is scored once on the fold that was set aside", w=78, h=11, colour=cs.SAGE, wrap=70, fontsize=10)
cs.tip(ax, 50, 18, "Repeat for all five outer folds. The average is an estimate of the whole procedure, tuning included.", w=90, wrap=84)
cs.finish(fig, ax, 'Figure 16.3  The inner loop chooses; the outer loop measures what choosing costs.')
```


```{code-cell} ipython3
grid = {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [3, 5, None]}
inner = KFold(3, shuffle=True, random_state=1)
outer = KFold(5, shuffle=True, random_state=2)
tuner = GridSearchCV(HistGradientBoostingRegressor(random_state=0, max_iter=200),
                     grid, cv=inner, scoring="neg_root_mean_squared_error", n_jobs=1)

nested = -cross_val_score(tuner, X_train, y_train, cv=outer,
                          scoring="neg_root_mean_squared_error")
tuner.fit(X_train, y_train)
flat = -tuner.best_score_
print(f"non-nested (the score the search reports) : {flat:.3f}")
print(f"nested (an honest estimate)               : {nested.mean():.3f} "
      f"± {nested.std():.3f} across outer folds")
print(f"optimism introduced by tuning             : {nested.mean() - flat:+.3f} log units")
```

The number a hyperparameter search prints is the score of the winner of a competition it ran on the validation folds — the minimum of many noisy numbers, and therefore optimistic. Here the optimism is 0.005 log units, which is nothing, and that is worth saying plainly: with nine candidate settings and nearly nine hundred compounds, a grid search barely cheats. The bias grows with the number of settings tried and shrinks with the size of the dataset, so the regime to worry about is the common one — a few hundred compounds and a search over hundreds of configurations. Nested cross-validation measures the whole procedure, tuning included, which is what you will actually run on new data. Report the nested number; report the chosen settings separately.

```{admonition} ⚠️ Nested CV estimates a procedure, not a model
:class: warning
Each outer fold may choose different settings, so there is no single "the model" inside a nested cross-validation. That is not a flaw: you are measuring how well *your way of building models* performs. Fit the final model on all the data afterwards, with the settings chosen on all the data, and quote the nested score as its expected performance.
```

## Defining an applicability domain

Three measures of "is this compound like the training set?" are worth knowing, and they disagree in informative ways.

- **Leverage** is the classical QSAR measure. It asks how far the compound's descriptor vector sits from the centre of the training cloud, measured in the geometry of that cloud.
- **Nearest-neighbour similarity** asks a chemical question instead: how like the closest training compound is this one, by fingerprint?
- **Ensemble disagreement** is the modern answer. Fit many models on resampled training sets and see how much they argue about this compound.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, 'Three ways to ask whether a compound is familiar')
for x, name, body, colour in [(20, "leverage", "far from the centre of the descriptor cloud?", cs.OCEAN),
                              (50, "similarity", "unlike every training structure?", cs.SAGE),
                              (80, "disagreement", "do resampled models argue about it?", cs.CORAL)]:
    cs.box(ax, x, 86, name, w=26, h=11, colour=colour, fontsize=10.5, bold=True)
    cs.detail(ax, x, 73, body, colour=colour, wrap=28, fontsize=9.5)
import numpy as np
pts = np.array([[16, 52], [22, 56], [19, 46], [25, 50], [13, 48], [21, 61], [26, 44]])
ax.scatter(pts[:, 0], pts[:, 1], s=26, color=cs.OCEAN, alpha=0.5)
ax.scatter([31], [38], s=70, color=cs.PLUM, marker="X")
cs.molecule(ax, 50, 52, "c1ccccc1O", w=18, h=16)
cs.molecule(ax, 80, 54, "CCCCCCCCCCCC", w=22, h=14)
cs.detail(ax, 20, 30, "geometric: cheap, and blind to chemistry", colour=cs.OCEAN, wrap=28, fontsize=9)
cs.detail(ax, 50, 30, "structural: chemical, and useless on a diverse set", colour=cs.SAGE, wrap=28, fontsize=9)
cs.detail(ax, 80, 30, "model-based: the best of the three here", colour=cs.CORAL, wrap=28, fontsize=9)
cs.tip(ax, 50, 12, "Compute all three, then check on your own data which one actually ranks the errors.", w=90, wrap=84)
cs.finish(fig, ax, 'Figure 16.4  Familiarity has a geometric, a chemical and a statistical meaning.')
```


```{code-cell} ipython3
keep = ["MolLogP", "MolWt", "TPSA", "NumRotatableBonds", "NumHDonors",
        "NumHAcceptors", "RingCount", "FractionCSP3"]
scaler = StandardScaler().fit(X_train[keep])
Z_train, Z_test = scaler.transform(X_train[keep]), scaler.transform(X_test[keep])

# Leverage: the diagonal of the hat matrix, computed for new compounds against the training set.
gram_inverse = np.linalg.pinv(Z_train.T @ Z_train)
leverage_test = np.einsum("ij,jk,ik->i", Z_test, gram_inverse, Z_test)
warning_level = 3 * Z_train.shape[1] / Z_train.shape[0]      # the classical 3p/n threshold
print(f"leverage warning level 3p/n = {warning_level:.3f}; "
      f"{(leverage_test > warning_level).sum()} of {len(Z_test)} test compounds exceed it")

# Similarity to the nearest training compound.
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
train_fps = [generator.GetFingerprint(compounds.mol[i]) for i in train_rows]
test_fps = [generator.GetFingerprint(compounds.mol[i]) for i in test_rows]
nearest = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)) for fp in test_fps])
print(f"nearest-neighbour Tanimoto: median {np.median(nearest):.2f}, "
      f"{int((nearest < 0.3).sum())} test compounds below 0.3")

# Ensemble disagreement: ten boosting models on bootstrap samples of the training set.
ensemble = []
for seed in range(10):
    take = rng.choice(len(X_train), len(X_train), replace=True)
    ensemble.append(HistGradientBoostingRegressor(random_state=seed, max_iter=200)
                    .fit(X_train.iloc[take], y_train[take]).predict(X_test))
ensemble = np.vstack(ensemble)
disagreement = ensemble.std(axis=0)
prediction = ensemble.mean(axis=0)
absolute_error = np.abs(prediction - y_test)
print(f"ensemble disagreement: median {np.median(disagreement):.2f} log units")
```

```{code-cell} ipython3
domain = pd.DataFrame({"leverage": leverage_test, "nearest Tanimoto": nearest,
                       "ensemble sd": disagreement, "absolute error": absolute_error})
print("Spearman correlation with the model's actual error:")
print(domain.corr(method="spearman")["absolute error"].drop("absolute error").round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (column, colour) in zip(axes, [("leverage", OCEAN), ("nearest Tanimoto", SAGE),
                                       ("ensemble sd", CORAL)]):
    ax.scatter(domain[column], domain["absolute error"], s=20, alpha=0.6, color=colour,
               edgecolor="white", lw=0.4)
    ax.set(xlabel=column, ylabel="absolute error (log units)")
    if column == "leverage":
        ax.set_xscale("log")
        ax.axvline(warning_level, color=PLUM, ls="--", lw=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Do domain measures predict where the model fails?", fontweight="bold", color=PLUM)
plt.tight_layout()
plt.show()
```

The correlations are the point, and they are modest: 0.24 for ensemble disagreement, 0.16 for leverage, and −0.11 for similarity, which has the wrong sign.

That is not a failure of the measures. It is what they are. A domain measure does not predict the error of one compound; it describes the average error of a *group*.

So use it as a group measure. Sort the predictions by it, keep only the most confident fraction, and ask whether the error actually falls — compared with a random subset of the same size, which is the only fair baseline.

```{code-cell} ipython3
coverage_rows = []
for fraction in [0.25, 0.5, 0.75, 0.9, 1.0]:
    cut = int(len(y_test) * fraction)
    row = {"coverage": f"{fraction:.0%}"}
    for label, measure, ascending in [("by leverage", leverage_test, True),
                                      ("by similarity", -nearest, True),
                                      ("by ensemble sd", disagreement, True)]:
        order = np.argsort(measure if ascending else -measure)[:cut]
        row[label] = root_mean_squared_error(y_test[order], prediction[order])
    row["random subset"] = root_mean_squared_error(
        *(lambda idx: (y_test[idx], prediction[idx]))(rng.choice(len(y_test), cut, replace=False)))
    coverage_rows.append(row)
print(pd.DataFrame(coverage_rows).set_index("coverage").round(3).to_string())
```

Read down each column against the last one. Ensemble disagreement is the best of the three: the quarter of compounds it is most confident about are predicted with an RMSE of 0.36 against 0.61 for a random quarter. Leverage works too, at 0.42. Nearest-neighbour similarity does not work at all here — its most confident quarter scores 0.613, which is no better than picking at random — and that is exactly the kind of result a paper should print rather than bury. A domain measure that does not separate good predictions from bad ones on your data is decoration, and publishing it anyway gives a false sense of safety.

Why does the structural measure fail on this dataset? Because these 1117 compounds are a broad, shallow sample of small organic chemistry rather than a series: almost every compound is structurally lonely, so Tanimoto similarity to the nearest neighbour varies for reasons that have little to do with whether the descriptors are in range. On a congeneric series the ranking would very likely reverse. Measure, do not assume.

```{admonition} ⚗️ Chemistry note
:class: chem-note
A descriptor-space domain can declare a compound "inside" when a chemist would not. Replace a benzene ring with a pyridine and the descriptors barely move, but if no training compound contained a basic nitrogen in that position, the model has never seen the chemistry that matters. Compute a structural measure — nearest-neighbour similarity, or a scaffold check — alongside the geometric one, check on your own data whether it ranks errors (on this dataset it does not), and either way look at the compound before you trust the number.
```

## A worked solubility model, with its domain

```{code-cell} ipython3
final_model = HistGradientBoostingRegressor(random_state=0, max_iter=600, learning_rate=0.06,
                                            max_depth=5, min_samples_leaf=40)
final_model.fit(X_train, y_train)

def assess(smiles_list):
    """Predict logS and report whether each compound is inside the model's domain."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    features = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                             for m in mols], columns=names)[X.columns]
    z = scaler.transform(features[keep])
    lev = np.einsum("ij,jk,ik->i", z, gram_inverse, z)
    sim = [max(DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(m), train_fps))
           for m in mols]
    spread = []
    for seed in range(5):
        take = rng.choice(len(X_train), len(X_train), replace=True)
        spread.append(HistGradientBoostingRegressor(random_state=seed, max_iter=200)
                      .fit(X_train.iloc[take], y_train[take]).predict(features))
    spread = np.vstack(spread).std(axis=0)
    verdict = ["inside" if (l < warning_level and s > 0.3) else "OUTSIDE"
               for l, s in zip(lev, sim)]
    return pd.DataFrame({"SMILES": smiles_list, "predicted logS": final_model.predict(features),
                         "leverage": lev, "nearest Tanimoto": sim,
                         "ensemble sd": spread, "domain": verdict})

queries = [
    "CC(=O)Oc1ccccc1C(=O)O",                                  # aspirin: small, familiar
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                             # ibuprofen
    "c1ccc2c(c1)ccc1ccccc12",                                 # chrysene-like polyaromatic
    "CCCCCCCCCCCCCCCCCCCC(=O)O",                              # a long-chain fatty acid
    "C[C@H]1CC[C@@]2(CC[C@@]3(C)[C@H](CC[C@@H]4[C@@]3(C)CC[C@H]3C(C)(C)[C@@H](O)CC[C@]34C)C2)C1",
]
print(assess(queries).round(3).to_string(index=False))
```

That table is what a model should hand over: a number, and the evidence for whether to use it. The long-chain fatty acid and the steroid-like polycyclic alcohol are flagged OUTSIDE — high leverage, low similarity, and ensemble disagreement three times the median — and a sensible workflow would send them for measurement rather than acting on the −7.3 and −7.4 it printed for them. Aspirin and ibuprofen are ordinary small molecules with many relatives in the training set.

The third row deserves a second look: its nearest-neighbour similarity is exactly 1.00, which means the training set already contains that compound. Phenanthrene is in Delaney's table at −5.26 and the model "predicts" −5.52. That is not a prediction, it is a lookup, and the same check applied to a vendor catalogue is the cheapest leakage detector you will ever write — run it before you report how well your model scored on a new library.

## A worked classification model

Not every question is a number. "Will this compound be poorly soluble enough to cause trouble in formulation?" is a yes-or-no decision, and turning the same data into a classifier exposes a different set of traps: imbalance, thresholds, and metrics that flatter.

```{code-cell} ipython3
# A real development question, from the same measurements: logS below -4 is a formulation risk.
labels = (y < -4).astype(int)
train_labels, test_labels = labels[train_rows], labels[test_rows]
print(f"poorly soluble (logS < -4): {labels.mean():.1%} of compounds "
      f"({labels.sum()} of {len(labels)})")

classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300)
stratified = StratifiedKFold(5, shuffle=True, random_state=0)
cv_probability = cross_val_predict(classifier, X_train, train_labels, cv=stratified,
                                   method="predict_proba")[:, 1]
classifier.fit(X_train, train_labels)
test_probability = classifier.predict_proba(X_test)[:, 1]

print(f"cross-validated ROC AUC   {roc_auc_score(train_labels, cv_probability):.3f}")
print(f"cross-validated PR  AUC   {average_precision_score(train_labels, cv_probability):.3f} "
      f"(a random classifier scores {train_labels.mean():.3f})")
print(f"held-out   ROC AUC        {roc_auc_score(test_labels, test_probability):.3f}")
print(f"held-out   PR  AUC        {average_precision_score(test_labels, test_probability):.3f}")
```

```{code-cell} ipython3
fpr, tpr, _ = roc_curve(test_labels, test_probability)
precision, recall, thresholds = precision_recall_curve(test_labels, test_probability)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
axes[0].plot(fpr, tpr, color=OCEAN, lw=2)
axes[0].plot([0, 1], [0, 1], color="#9aa7ad", ls="--", lw=1)
axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
axes[1].plot(recall, precision, color=CORAL, lw=2)
axes[1].axhline(test_labels.mean(), color="#9aa7ad", ls="--", lw=1)
axes[1].set(xlabel="recall", ylabel="precision", title="Precision–recall")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
rows = []
for threshold in (0.2, 0.3, 0.5, 0.7):
    predicted = (test_probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_labels, predicted).ravel()
    rows.append({"threshold": threshold, "flagged": int(predicted.sum()),
                 "true positives": int(tp), "false positives": int(fp),
                 "missed": int(fn), "recall": tp / (tp + fn),
                 "precision": tp / max(tp + fp, 1),
                 "balanced accuracy": balanced_accuracy_score(test_labels, predicted)})
print(pd.DataFrame(rows).set_index("threshold").round(3).to_string())
```

The default threshold of 0.5 is a convention, not a decision.

Which row of that table you want depends on what each error costs. Missing a poorly soluble compound that then fails in formulation is expensive. Wrongly flagging a soluble one costs one unnecessary measurement. At 0.3 the model catches 57 of the 63 risky compounds with 6 false alarms; at 0.7 it catches 54 with 5. Those are different answers to a business question, not different amounts of correctness.

Pick the threshold from the costs, state it, and report the confusion matrix at that threshold rather than a single accuracy figure — which, with 30% positives, a model that says "soluble" to everything would already score 70%.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'The threshold is a business decision')
cs.box(ax, 50, 79, "the model gives a probability, not a verdict", w=80, h=12, colour=cs.PLUM, wrap=60, fontsize=10.5, bold=True)
cs.box(ax, 24, 62, "low threshold: flag more", w=38, h=11, colour=cs.CORAL, wrap=34, fontsize=10, bold=True)
cs.box(ax, 76, 62, "high threshold: flag fewer", w=38, h=11, colour=cs.OCEAN, wrap=34, fontsize=10, bold=True)
cs.detail(ax, 24, 48, "catches almost every risky compound; pays in wasted measurements", colour=cs.CORAL, wrap=36, fontsize=9.5)
cs.detail(ax, 76, 48, "wastes almost nothing; lets some risky compounds through", colour=cs.OCEAN, wrap=36, fontsize=9.5)
cs.tip(ax, 50, 22, "Decide which mistake costs more, then set the number. Never leave it at 0.5 by accident.", w=90, wrap=84)
cs.finish(fig, ax, 'Figure 16.5  There is no correct threshold, only a threshold matched to the costs.')
```


```{code-cell} ipython3
in_domain = (leverage_test < warning_level) & (nearest > 0.3)
for label, mask in [("inside the domain", in_domain), ("outside", ~in_domain)]:
    if mask.sum() > 5:
        print(f"{label:<18} n={int(mask.sum()):>3}  "
              f"regression RMSE {root_mean_squared_error(y_test[mask], prediction[mask]):.3f}  "
              f"classification ROC AUC {roc_auc_score(test_labels[mask], test_probability[mask]):.3f}")
```

The domain applies to the classifier as much as to the regressor, and both deserve the same caveat in the same model card. A classifier that reports a confident probability for a compound unlike anything in its training set is not being confident; it is being uninformative with a decimal point.

```{admonition} Summary
:class: tip
- Fitting, choosing and estimating are three jobs. Any choice made using the test set converts it into a validation set and leaves you with no estimate.
- A hyperparameter search's own best score is biased upward; nested cross-validation estimates the whole procedure honestly.
- An applicability domain can be geometric (leverage), structural (nearest-neighbour similarity) or model-based (ensemble disagreement); use at least one of each kind.
- Domain measures predict group error, not individual error. Judge one by whether restricting to the most confident fraction actually lowers the error relative to a random subset of the same size.
- For classification, report ROC and precision–recall together, choose the threshold from the costs of the two errors, and show the confusion matrix at that threshold.
- Everything in this chapter still assumes a random split. Chapter 19 removes that assumption.
```

## Exercises

**★ 1.** Rerun the "choose by test score" demonstration with a test set of 40 compounds instead of 224. How much larger is the optimism, and why?

**★ 2.** Compute the leverage of every *training* compound and list the five with the highest values. Look at their structures and say what makes them unusual.

**★★ 3.** Add a fourth domain measure: the distance to the training-set mean in the space of the first five principal components. Compare it with leverage on the coverage–accuracy table.

**★★ 4.** Repeat the nested cross-validation with inner `cv=5` and with `cv=10`. Does the optimism estimate change, and what does that cost in running time?

**★★★ 5.** Choose the classification threshold by an explicit cost model: say a missed poorly soluble compound costs ten times a false alarm, write the expected cost as a function of threshold, and plot it. Report the optimal threshold and how sharply the cost rises on either side.

**★★★ 6.** Build an applicability domain for the classifier from the predicted probability itself (compounds with probabilities near 0.5 are "uncertain"), and compare it with the structural domain on the test set. Which identifies the misclassified compounds better, and what does that tell you about the difference between uncertainty and unfamiliarity?

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Module 4 is now complete: you can build a QSAR model, tune it honestly, estimate its performance without fooling yourself and say where it applies. Module 5 asks what changes when the model learns the representation as well — graph neural networks and molecular language models — and whether, for datasets this size, any of it helps.
```
