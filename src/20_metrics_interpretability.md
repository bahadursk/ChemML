---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Metrics and Interpretability

```{admonition} 🟣 Research level · builds on Chapters 13–19
:class: track-3
The last chapter of Module 5, and the one that decides whether anyone acts on your model.
```

A model's output reaches a person as two things: a number, and a reason to believe it. This chapter is about both.

The first half takes the standard metrics apart and shows what each one conceals. A model can have an excellent R² and be useless for ranking, or a flawless accuracy and never find the compounds you care about.

The second half is interpretability: permutation importance, SHAP values, and the plain explanation a chemist can act on — which usually turns out to be a list of similar compounds with their measured values.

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
fig, ax = cs.scheme(9.6, 4.2, 'What has to reach the person who acts')
cs.box(ax, 50, 80, "a prediction nobody acts on was not worth making", w=70, h=11, colour=cs.PLUM, wrap=64, fontsize=10.5, bold=True)
cs.box(ax, 27, 64, "the number", w=40, h=12, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 64, "the reason to believe it", w=40, h=12, colour=cs.CORAL, wrap=36, fontsize=10.5, bold=True)
cs.detail(ax, 27, 46, "chosen metric, honest split, stated error", colour=cs.OCEAN, wrap=38, fontsize=9.5)
cs.detail(ax, 75, 46, "what moved it, and which measured compounds look like this one", colour=cs.CORAL, wrap=38, fontsize=9.5)
cs.icon(ax, 27, 28, "chart", size=8, colour=cs.OCEAN)
cs.icon(ax, 75, 28, "person", size=8, colour=cs.CORAL)
cs.tip(ax, 50, 12, "A chemist decides with both. Give them one and they fall back on their own judgement.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 20.1  Two halves of a usable prediction.')
```


```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import IPythonConsole
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             balanced_accuracy_score, matthews_corrcoef,
                             mean_absolute_error, precision_recall_curve, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split
from scipy.stats import kendalltau, spearmanr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(20)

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

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]              # Chapter 14's tame() step
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()
X_train, X_test, y_train, y_test, rows_train, rows_test = train_test_split(
    X, y, compounds.index, test_size=0.2, random_state=42)

model = HistGradientBoostingRegressor(random_state=0, max_iter=400).fit(X_train, y_train)
prediction = model.predict(X_test)
print(f"model trained; held-out RMSE {root_mean_squared_error(y_test, prediction):.3f}")
```

## Regression metrics and what each one hides

```{code-cell} ipython3
def metrics(y_true, y_pred):
    return {"RMSE": root_mean_squared_error(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "Spearman": spearmanr(y_true, y_pred).statistic,
            "Kendall": kendalltau(y_true, y_pred).statistic,
            "max error": np.max(np.abs(y_true - y_pred))}

variants = {
    "the model": prediction,
    "+0.8 shifted": prediction + 0.8,                       # a systematic bias
    "1.3x stretched": prediction.mean() + 1.3 * (prediction - prediction.mean()),
    "one bad outlier": prediction.copy(),
}
variants["one bad outlier"][0] -= 6.0
print(pd.DataFrame({k: metrics(y_test, v) for k, v in variants.items()}).T.round(3).to_string())
```

Four sets of predictions that differ in ways a chemist would describe completely differently, and the metrics respond selectively.

**A constant bias of 0.8 log units** leaves the rank correlations untouched at 0.961 — the compounds are still in the right order — while RMSE goes from 0.543 to 0.954 and R² from 0.938 to 0.808.

**Stretching the predictions** by 1.3 does the same thing: ranks unchanged, errors worse.

**One badly wrong compound** moves RMSE from 0.543 to 0.671 while MAE barely shifts, 0.400 to 0.426, because RMSE squares errors before averaging.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three failures, and which metric notices')
cs.box(ax, 20, 86, "a constant bias", w=28, h=11, colour=cs.OCEAN, wrap=26, fontsize=10, bold=True)
cs.box(ax, 50, 86, "a stretched scale", w=28, h=11, colour=cs.SAGE, wrap=26, fontsize=10, bold=True)
cs.box(ax, 80, 86, "one bad outlier", w=28, h=11, colour=cs.CORAL, wrap=26, fontsize=10, bold=True)
cs.detail(ax, 20, 70, "every prediction 0.8 too low", colour=cs.OCEAN, wrap=28, fontsize=9.5)
cs.detail(ax, 50, 70, "the spread exaggerated", colour=cs.SAGE, wrap=28, fontsize=9.5)
cs.detail(ax, 80, 70, "one compound out by six", colour=cs.CORAL, wrap=28, fontsize=9.5)
cs.chip(ax, 20, 54, "ranks unharmed", colour=cs.OCEAN)
cs.chip(ax, 50, 54, "ranks unharmed", colour=cs.SAGE)
cs.chip(ax, 80, 54, "RMSE punishes it", colour=cs.CORAL)
cs.box(ax, 50, 34, "a model can be perfect for ranking and wrong for every absolute number", w=80, h=12, colour=cs.PLUM, wrap=72, fontsize=10, bold=True)
cs.tip(ax, 50, 14, "Report several metrics; let the use decide which one is allowed to make the decision.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 20.2  No single number describes how a model is wrong.')
```

Which metric *decides* depends on the use:

- **Ranking a library for synthesis**: Spearman or Kendall. The absolute values are irrelevant; the order is everything.
- **Deciding whether a compound passes a threshold**: accuracy near the threshold, not overall error.
- **Feeding a number into a downstream calculation**: RMSE, and check for bias separately.
- **Risk of a catastrophic miss**: maximum error and the shape of the tail.

```{code-cell} ipython3
error = prediction - y_test
print(f"mean error (bias): {error.mean():+.3f};  "
      f"95% of errors within ±{np.percentile(np.abs(error), 95):.2f} log units")
for threshold in (-6, -4, -2):
    above_true, above_pred = y_test > threshold, prediction > threshold
    print(f"decision at logS > {threshold}: agreement {np.mean(above_true == above_pred):.1%} "
          f"({int((above_true != above_pred).sum())} compounds on the wrong side)")
```

Reporting a single RMSE for a model used to make threshold decisions wastes information the user needs: the error near the threshold is what determines how many compounds end up on the wrong side of it, and that is the number to publish.

## Classification under imbalance

```{code-cell} ipython3
labels = (y < -6).astype(int)          # "very poorly soluble": a genuinely rare class here
train_labels, test_labels = labels[rows_train], labels[rows_test]
print(f"positives: {labels.mean():.1%} of all compounds, "
      f"{int(test_labels.sum())} of {len(test_labels)} in the test set")

classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
    X_train, train_labels)
probability = classifier.predict_proba(X_test)[:, 1]
predicted = (probability >= 0.5).astype(int)

always_negative = np.zeros_like(test_labels)
print(pd.DataFrame({
    "the model": {"accuracy": accuracy_score(test_labels, predicted),
                  "balanced accuracy": balanced_accuracy_score(test_labels, predicted),
                  "Matthews phi": matthews_corrcoef(test_labels, predicted),
                  "ROC AUC": roc_auc_score(test_labels, probability),
                  "PR AUC": average_precision_score(test_labels, probability)},
    "'nothing is positive'": {"accuracy": accuracy_score(test_labels, always_negative),
                              "balanced accuracy": balanced_accuracy_score(test_labels, always_negative),
                              "Matthews phi": matthews_corrcoef(test_labels, always_negative),
                              "ROC AUC": 0.5, "PR AUC": test_labels.mean()},
}).round(3).to_string())
```

The model that predicts "not poorly soluble" for every compound achieves an accuracy a casual reader would call good. Accuracy is almost meaningless under imbalance, and so is any paper that reports only accuracy for a rare-class problem. Balanced accuracy, Matthews correlation and the area under the precision–recall curve all collapse to their null values for the useless model, which is what a metric should do.

```{code-cell} ipython3
# Enrichment: the metric virtual screening actually uses (Chapter 21).
order = np.argsort(-probability)
for fraction in (0.01, 0.05, 0.10, 0.20):
    top = order[:max(1, int(len(order) * fraction))]
    hits = test_labels[top].sum()
    enrichment = (hits / len(top)) / test_labels.mean()
    print(f"top {fraction:>4.0%}: {int(hits)} of {int(test_labels.sum())} positives found, "
          f"{enrichment:.1f}x enrichment over picking at random")
```

Enrichment answers the question a screening chemist asks: if I test the top 5% that the model likes, how many more hits do I get than by picking at random? It is the only metric in this chapter that is phrased in terms of an action.

## Calibration: probabilities that mean something

A probability of 0.8 should mean that about 80% of compounds given 0.8 turn out positive. That is the whole definition, and it is not what a model gives you by default.

An uncalibrated probability can still rank compounds correctly. It just cannot be put into a cost calculation, because the number is not a frequency.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Two different things a model can get right')
cs.box(ax, 27, 86, "discrimination", w=42, h=11, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 86, "calibration", w=42, h=11, colour=cs.CORAL, fontsize=10.5, bold=True)
cs.detail(ax, 27, 70, "does it put positives above negatives? measured by ROC AUC", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 70, "does 0.8 mean 80%? measured by the Brier score and the calibration curve", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.box(ax, 50, 46, "a model can rank perfectly and still claim 0.9 for compounds that are positive half the time", w=82, h=14, colour=cs.PLUM, wrap=74, fontsize=10, bold=True)
cs.detail(ax, 27, 28, "good enough for triage", colour=cs.OCEAN, wrap=38, fontsize=9.5)
cs.detail(ax, 75, 28, "required for any decision about costs", colour=cs.CORAL, wrap=38, fontsize=9.5)
cs.finish(fig, ax, 'Figure 20.3  Ranking well and being honest are separate achievements.')
```


```{code-cell} ipython3
# Calibration needs enough positives to fill the bins, so use the commoner class of
# Chapter 16 (logS < -4, about 30% of compounds) rather than the 9% class above.
common = (y < -4).astype(int)
common_train, common_test = common[rows_train], common[rows_test]

plain = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(X_train, common_train)
plain_probability = plain.predict_proba(X_test)[:, 1]
calibrated = CalibratedClassifierCV(
    HistGradientBoostingClassifier(random_state=0, max_iter=300),
    method="isotonic", cv=5).fit(X_train, common_train)
calibrated_probability = calibrated.predict_proba(X_test)[:, 1]

print(f"positives in this task: {common_test.mean():.0%} of the test set")
print(f"Brier score, raw        : {brier_score_loss(common_test, plain_probability):.4f}")
print(f"Brier score, calibrated : {brier_score_loss(common_test, calibrated_probability):.4f}")
print(f"ROC AUC, raw            : {roc_auc_score(common_test, plain_probability):.3f}")
print(f"ROC AUC, calibrated     : {roc_auc_score(common_test, calibrated_probability):.3f}")
print(f"\nfor the rare 9% class above, isotonic calibration gives Brier "
      f"{brier_score_loss(test_labels, CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=0, max_iter=300), method='isotonic', cv=5).fit(X_train, train_labels).predict_proba(X_test)[:, 1]):.4f} "
      f"against {brier_score_loss(test_labels, probability):.4f} raw")

fig, ax = plt.subplots(figsize=(5.6, 4.4))
for label, probabilities, colour in [("raw", plain_probability, OCEAN),
                                     ("isotonic", calibrated_probability, CORAL)]:
    observed, expected = calibration_curve(common_test, probabilities, n_bins=8,
                                           strategy="quantile")
    ax.plot(expected, observed, marker="o", color=colour, lw=2, label=label)
ax.plot([0, 1], [0, 1], color="#9aa7ad", ls="--", lw=1, label="perfect")
ax.set(xlabel="predicted probability", ylabel="observed fraction positive",
       title="Calibration, 30% positive class (quantile bins)")
ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

Two results worth separating. On the commoner class, calibration works: the raw model is over-confident at the low end — compounds it gives 0.19 are positive 32% of the time — and isotonic regression pulls the curve onto the diagonal, improving the Brier score from 0.053 to 0.044 while leaving ROC AUC essentially unchanged. That is the signature of a pure calibration fix: the ranking does not move, the probabilities become honest.

On the rare class, calibration makes the Brier score slightly *worse*, 0.0228 against 0.0217. With 23 positives in the test set and about ninety in training there is not enough data for isotonic regression to learn a mapping, and almost every compound is given a probability near zero, so there is little to calibrate. Calibration is a data-hungry correction, and the rare-class case where you most want honest probabilities is the case where it is hardest to get them.

Calibration and discrimination are different properties. ROC AUC measures whether the model ranks positives above negatives; the Brier score and the calibration curve measure whether its stated probabilities are honest. A model can rank perfectly and still claim 0.9 for compounds that are positive half the time — fine for triage, dangerous for any decision involving expected costs.

```{admonition} ⚠️ Calibrate on data the model did not see
:class: warning
`CalibratedClassifierCV` fits the calibration on cross-validation folds for exactly this reason. Calibrating on the training set produces a confident, beautifully calibrated model that is wrong about new compounds — and the calibration curve will not reveal it.
```

## Permutation importance and SHAP

```{code-cell} ipython3
importance = permutation_importance(model, X_test, y_test, n_repeats=10,
                                    random_state=0, scoring="neg_root_mean_squared_error")
top = pd.DataFrame({"descriptor": X.columns,
                    "importance": importance.importances_mean,
                    "sd": importance.importances_std}).sort_values("importance",
                                                                   ascending=False).head(10)
print(top.round(3).to_string(index=False))
```

Permutation importance shuffles one descriptor and measures how much worse the model gets. `MolLogP` costs 1.70 log units of RMSE when scrambled; the next descriptor costs 0.125.

It is honest about the model as fitted, with one large caveat. With correlated descriptors it **understates** importance: shuffling `MolWt` leaves `HeavyAtomMolWt` intact, the model quietly uses the other one, and both look unimportant.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Why two useful descriptors can both look useless')
cs.box(ax, 50, 79, "shuffle MolWt alone", w=56, h=11, colour=cs.OCEAN, wrap=52, fontsize=10.5, bold=True)
cs.arrow(ax, (50, 73), (50, 70), colour="#9aa7ad")
cs.box(ax, 26, 62, "the model switches to HeavyAtomMolWt", w=42, h=13, colour=cs.SAGE, wrap=38, fontsize=10, bold=True)
cs.box(ax, 74, 62, "the score barely moves", w=42, h=13, colour=cs.CORAL, wrap=38, fontsize=10, bold=True)
cs.box(ax, 50, 38, "conclusion drawn: \u201cmolecular weight does not matter\u201d \u2014 which is false", w=80, h=13, colour=cs.PLUM, wrap=72, fontsize=10, bold=True)
cs.tip(ax, 50, 14, "Shuffle correlated descriptors as a group, or read the importance beside the correlation map of Chapter 14.", w=92, wrap=88)
cs.finish(fig, ax, 'Figure 20.4  Permutation importance measures the model, not the chemistry.')
```


```{code-cell} ipython3
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
baseline = float(np.ravel(explainer.expected_value)[0])    # the dataset's average prediction
mean_absolute_shap = pd.Series(np.abs(shap_values).mean(axis=0),
                               index=X.columns).sort_values(ascending=False)
print("largest mean |SHAP| contributions (log units):")
print(mean_absolute_shap.head(10).round(3).to_string())

fig, ax = plt.subplots(figsize=(7.5, 4.2))
best = mean_absolute_shap.head(8).index[::-1]
ax.barh(best, mean_absolute_shap[best], color=OCEAN)
ax.set(xlabel="mean |SHAP| (log units of solubility)",
       title="How much each descriptor moves a prediction, on average")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

SHAP values decompose a single prediction into additive contributions from each feature, with a guarantee that the contributions sum to the difference between the prediction and the dataset's average {cite:p}`lundberg2020`. That additivity is what makes them usable per compound, where permutation importance only speaks about the model as a whole.

```{code-cell} ipython3
position = 7
compound = compounds.loc[rows_test[position]]
contributions = pd.Series(shap_values[position], index=X.columns)
largest = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(6)

print(f"{compound['name']}  ({compound.smiles})")
print(f"measured  {y_test[position]:+.2f}   predicted {prediction[position]:+.2f}   "
      f"dataset average {baseline:+.2f}")
print("\nwhat moved the prediction away from the average:")
for descriptor, value in largest.items():
    print(f"  {descriptor:<22} {value:+.3f}   (this compound: {X_test.iloc[position][descriptor]:.2f})")
print(f"\nsum of all contributions {contributions.sum():+.3f} "
      f"+ average {baseline:+.3f} = {contributions.sum() + baseline:+.3f}")
```

## Explaining a prediction to a chemist

SHAP contributions are an explanation of the *model*. A chemist usually wants an explanation of the *chemistry*, and the most convincing one is not a feature attribution at all: it is the nearest measured compounds.

```{code-cell} ipython3
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
train_fps = [generator.GetFingerprint(compounds.mol[i]) for i in rows_train]

def explain(position, n_neighbours=3):
    compound = compounds.loc[rows_test[position]]
    query_fp = generator.GetFingerprint(compound.mol)
    similarity = np.array(DataStructs.BulkTanimotoSimilarity(query_fp, train_fps))
    nearest = np.argsort(-similarity)[:n_neighbours]
    contributions = pd.Series(shap_values[position], index=X.columns)
    largest = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(3)

    lines = [f"{compound['name']}: predicted log S {prediction[position]:+.2f} "
             f"(measured {y_test[position]:+.2f})",
             "  driven by: " + ", ".join(f"{d} {v:+.2f}" for d, v in largest.items()),
             f"  closest measured compounds (Tanimoto, measured log S):"]
    for j in nearest:
        row = compounds.loc[rows_train[j]]
        lines.append(f"    {row['name'][:38]:<38} {similarity[j]:.2f}   {row.logS:+.2f}")
    return "\n".join(lines), [compound.mol] + [compounds.mol[rows_train[j]] for j in nearest], \
           [compound['name']] + [f"{compounds.name[rows_train[j]]}: {compounds.logS[rows_train[j]]:+.2f}"
                                 for j in nearest]

text, mols, legends = explain(position)
print(text)
```

```{code-cell} ipython3
Draw.MolsToGridImage(mols, legends=legends, molsPerRow=4, subImgSize=(230, 190))
```

Put that in front of a chemist and the conversation becomes productive immediately. They can see whether the analogues really are analogues, whether the measured values make sense, and whether the compound sits in familiar territory.

The SHAP line adds the model's own reasoning. The neighbour table adds the evidence. A model that cannot produce the second is hard to trust, however elegant its attributions.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'What to put in front of a chemist')
cs.box(ax, 50, 80, "predicted log S \u22123.24 for this compound", w=68, h=11, colour=cs.PLUM, wrap=62, fontsize=10.5, bold=True)
cs.molecule(ax, 16, 62, "CCN(CC)C(=S)SCC(Cl)=C", w=26, h=22, label="the query")
cs.arrow(ax, (31, 62), (39, 62), colour="#9aa7ad")
cs.molecule(ax, 50, 62, "CCN(CC)C(=S)SSC(=S)N(CC)CC", w=28, h=22, label="Tanimoto 0.48, measured \u22124.86")
cs.molecule(ax, 84, 62, "CCCN(CCC)C(=O)SCC", w=26, h=22, label="Tanimoto 0.26, measured \u22123.53")
cs.box(ax, 27, 30, "the model's reasoning: MolLogP \u22120.42, BertzCT +0.11", w=44, h=12, colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.box(ax, 75, 30, "the evidence: measured relatives and how close they are", w=44, h=12, colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.tip(ax, 50, 12, "An attribution explains the model. Neighbours with measured values explain the chemistry.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 20.5  The most persuasive explanation is usually a table of measured analogues.')
```


```{admonition} ⚗️ Chemistry note
:class: chem-note
Beware of reading causation into attributions. "TPSA contributed −0.4" means the model moved its prediction by that much given this compound's TPSA and everything else it knows — not that increasing polar surface area by one unit would change solubility by a predictable amount. If a chemist is about to synthesise something based on an attribution, the honest answer is to predict the proposed compound explicitly and check whether it is in the applicability domain.
```

```{admonition} Summary
:class: tip
- Report several regression metrics: rank correlations survive bias and scaling, MAE resists outliers, RMSE punishes them, and maximum error describes the tail.
- Choose the deciding metric from the use: ranking, thresholding, downstream calculation or worst case.
- Accuracy is meaningless under class imbalance; use balanced accuracy, Matthews correlation, precision–recall area, and enrichment for screening.
- Discrimination and calibration are separate; calibrate on held-out folds and check with a calibration curve and the Brier score.
- Permutation importance understates correlated descriptors; SHAP decomposes individual predictions additively.
- The most persuasive explanation for a chemist is usually the nearest measured compounds and their values, with attributions as support.
```

## Exercises

**★ 1.** Add a variant to the metrics table whose predictions are the true values plus noise of the same RMSE as the model's. Compare its rank correlations with the model's and explain the difference.

**★ 2.** Compute enrichment at the top 1% for a random ranking, repeated 100 times, and report the distribution. Use it to say whether the model's enrichment is impressive.

**★★ 3.** Calibrate with `method="sigmoid"` instead of isotonic and compare Brier scores and curves. Which would you prefer with 200 compounds, and why?

**★★ 4.** Produce SHAP explanations for the five test compounds with the largest errors. Do their attributions have anything in common, and does that suggest a missing descriptor?

**★★★ 5.** Build a "trust report" function that, for any SMILES, returns the prediction, the applicability-domain verdict from Chapter 16, the three nearest measured analogues and the top three SHAP contributions — and refuses to return a prediction at all when the compound is outside the domain.

**★★★ 6.** Take a model whose descriptors are heavily correlated and compare permutation importance with grouped permutation importance (shuffling correlated descriptors together). Report how the picture changes and what you would publish.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Module 5 is complete: you can build a model that learns its own representation, judge whether it is worth the trouble, validate it honestly and explain it. Module 6 puts all of it to work — virtual screening, hit triage, ADMET in practice — and then asks the questions that decide whether the work is any good: is it reproducible, is it fair, and what happens when it is wrong?
```
