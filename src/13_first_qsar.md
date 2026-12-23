---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Your First QSAR Model, End to End

```{admonition} 🟠 Working chemist · builds on Modules 1–3
:class: track-2
The first chapter with real measured data. Everything from here on is a model of something a laboratory actually measured.
```

Up to this point the numbers have come from structures: a descriptor is computed, a fingerprint is derived, a cluster is found. Nothing has been predicted. A quantitative structure–activity or structure–property relationship — QSAR or QSPR — is the step where a measured quantity enters the picture, and a model learns to map structure onto it. The idea is almost a century old and the machinery has changed completely, but the question has not: given what a molecule looks like, what can we say about what it will do?

This chapter builds one model all the way through on real data: aqueous solubility, measured for 1128 compounds and published by Delaney in 2004 {cite:p}`delaney2004`. We will frame the problem, build a baseline that the model must beat, fit a model, read its residuals properly, work out where the remaining error comes from, and write down a model card that says what the thing is and is not good for. The chapters after this improve each step. None of them replaces this one, because a model you cannot describe in a page is a model you cannot defend.

```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors
from rdkit.Chem.Draw import IPythonConsole
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    """Locate a file in the book's data/ folder, wherever the notebook is run from."""
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")
```

## Framing a property as a learning problem

Before any model, three questions: what exactly is the measured quantity, what will the model see, and what will count as success. Solubility makes all three concrete. The measurement is the base-10 logarithm of the solubility in mol/L at 25 °C — a log scale, because solubilities span eleven orders of magnitude in this set alone. The model will see only a structure. Success means predicting within the uncertainty that matters for a decision, which for solubility is usually better than one log unit.

```{code-cell} ipython3
# Measured solubilities from Delaney (2004), via the DeepChem copy; see data/README.md.
raw = pd.read_csv(find_data("esol_delaney.csv"))
data = raw.rename(columns={"measured log solubility in mols per litre": "logS",
                           "ESOL predicted log solubility in mols per litre": "esol_published",
                           "Compound ID": "name"})[["name", "smiles", "logS", "esol_published"]]
data["mol"] = [Chem.MolFromSmiles(s) for s in data.smiles]
print(f"{len(data)} records, {data.mol.notna().sum()} parse, "
      f"logS from {data.logS.min():.2f} to {data.logS.max():.2f}")
data[["name", "smiles", "logS", "esol_published"]].head(3)
```

```{code-cell} ipython3
data["inchikey"] = [Chem.MolToInchiKey(m) for m in data.mol]
repeats = data[data.duplicated("inchikey", keep=False)].sort_values("inchikey")
spread = repeats.groupby("inchikey").logS.agg(["count", "min", "max"])
spread["range"] = spread["max"] - spread["min"]
print(f"{len(repeats)} records share an InChIKey with another "
      f"({spread.shape[0]} compounds measured more than once)")
print(spread.sort_values("range", ascending=False).head(5).round(2).to_string())
```

Eleven compounds in this set were measured twice, and the repeats mostly agree to within a couple of tenths of a log unit — except one, which differs by 1.03. That is the first honest number in this chapter, and it is not about any model: whatever the disagreement between repeat measurements is for your data, no model can be expected to predict better than it. Eleven repeats is too few to estimate the noise floor properly, which is itself worth knowing, because it means the floor here has to be taken from the literature on solubility measurement rather than from the file. Chapter 4's rule applies either way — merge the repeats, keep the median, and remember the spread.

```{code-cell} ipython3
merged = (data.groupby("inchikey")
              .agg(name=("name", "first"), smiles=("smiles", "first"),
                   logS=("logS", "median"), esol_published=("esol_published", "median"),
                   n_measurements=("logS", "size"))
              .reset_index())
merged["mol"] = [Chem.MolFromSmiles(s) for s in merged.smiles]
print(f"{len(merged)} unique compounds after merging")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(merged.logS, bins=40, color=OCEAN, alpha=0.9)
ax.set(xlabel="measured log S (mol/L)", ylabel="compounds",
       title=f"Aqueous solubility of {len(merged)} compounds (Delaney 2004)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
DESCRIPTORS = {
    "MolLogP": Descriptors.MolLogP,          # lipophilicity: the dominant term for solubility
    "MolWt": Descriptors.MolWt,
    "TPSA": Descriptors.TPSA,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "RingCount": Descriptors.RingCount,
    "FractionCSP3": Descriptors.FractionCSP3,
    "AromaticProportion": lambda m: (sum(a.GetIsAromatic() for a in m.GetAtoms())
                                     / max(m.GetNumHeavyAtoms(), 1)),
}
X = pd.DataFrame([{k: f(m) for k, f in DESCRIPTORS.items()} for m in merged.mol])
y = merged.logS.to_numpy()
print(X.shape, "descriptors; missing values:", int(X.isna().sum().sum()))
X.describe().loc[["mean", "std", "min", "max"]].round(2)
```

Nine descriptors, chosen because each one has a physical reason to matter for dissolution: how greasy the molecule is, how big, how polar, how flexible, how aromatic. That reasoning is the part of QSAR that cannot be automated, and it is worth more than the model choice.

```{code-cell} ipython3
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, merged.index, test_size=0.2, random_state=42)
print(f"train {len(X_train)}  test {len(X_test)}")
print(f"train logS mean {y_train.mean():.2f} (sd {y_train.std():.2f}), "
      f"test logS mean {y_test.mean():.2f} (sd {y_test.std():.2f})")
```

```{admonition} ⚠️ A random split is the easy case
:class: warning
Splitting at random assumes the compounds you will meet later resemble the ones you have. They rarely do. Chapter 19 replaces this split with scaffold, cluster and time splits, and the numbers get worse — which is the point. Treat every result in this chapter as the optimistic end of the range.
```

## A baseline you must beat

A model's score means nothing on its own. It means something compared with the simplest thing that could have been done instead. Two baselines are worth computing every time: predicting the mean, and predicting from the single most obvious descriptor.

```{code-cell} ipython3
def report(name, y_true, y_pred):
    return {"model": name,
            "RMSE": root_mean_squared_error(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)}

rows = [report("predict the mean", y_test,
               DummyRegressor(strategy="mean").fit(X_train, y_train).predict(X_test))]

logp_only = LinearRegression().fit(X_train[["MolLogP"]], y_train)
rows.append(report("logP alone", y_test, logp_only.predict(X_test[["MolLogP"]])))
print(f"logS = {logp_only.coef_[0]:.2f} x logP {logp_only.intercept_:+.2f}")
pd.DataFrame(rows).set_index("model").round(3)
```

One descriptor and a straight line already explain most of the variance, because solubility is, to a first approximation, lipophilicity with the sign flipped. Any model that does not clearly beat this line is not earning its complexity. This is also why published QSAR papers that report only R² against the mean are hard to read: the comparison that matters is against the obvious alternative.

## Fitting, predicting and reading the residuals

```{code-cell} ipython3
model = make_pipeline(StandardScaler(), LinearRegression())
model.fit(X_train, y_train)
pred_test = model.predict(X_test)
rows.append(report("linear, 9 descriptors", y_test, pred_test))

cv = cross_val_score(model, X_train, y_train, cv=KFold(5, shuffle=True, random_state=0),
                     scoring="neg_root_mean_squared_error")
print(f"5-fold CV on the training set: RMSE {-cv.mean():.3f} (sd {cv.std():.3f})")

rows.append(report("Delaney's published ESOL", y_test,
                   merged.loc[idx_test, "esol_published"].to_numpy()))
pd.DataFrame(rows).set_index("model").round(3)
```

Four numbers, and the comparison tells the story. Nine descriptors beat one. Cross-validation on the training set agrees with the held-out test set, which means the split was not lucky. And Delaney's own published model, fitted on a larger training set with a carefully chosen aromatic-proportion term, scores 0.96 against our 1.00 — a useful reminder that the first competent model gets most of the way and the rest is hard. Read that comparison with care, though: Delaney's model was fitted on 2874 solubilities that may well include the compounds in our test set, so its number is not a held-out score at all. Comparing your model against a published prediction column is only fair when you know what that model was trained on.

```{code-cell} ipython3
coefficients = pd.Series(model[-1].coef_, index=X.columns).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].barh(coefficients.index, coefficients.values,
             color=[CORAL if v < 0 else OCEAN for v in coefficients.values])
axes[0].set(xlabel="coefficient (per standard deviation of the descriptor)",
            title="What the model learned")
axes[0].axvline(0, color="#10212b", lw=0.8)

lims = (min(y_test.min(), pred_test.min()) - 0.5, max(y_test.max(), pred_test.max()) + 0.5)
axes[1].scatter(y_test, pred_test, s=22, alpha=0.6, color=OCEAN, edgecolor="white", lw=0.4)
axes[1].plot(lims, lims, color=PLUM, lw=1.2)
axes[1].plot(lims, [l + 1 for l in lims], color=PLUM, lw=0.8, ls="--")
axes[1].plot(lims, [l - 1 for l in lims], color=PLUM, lw=0.8, ls="--")
axes[1].set(xlim=lims, ylim=lims, xlabel="measured log S", ylabel="predicted log S",
            title="Held-out test set (dashed: ±1 log unit)")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()

within_one = np.mean(np.abs(pred_test - y_test) < 1)
print(f"{within_one:.0%} of test compounds predicted within 1 log unit")
```

The coefficients are in units of standard deviations, so they are comparable: logP dominates, and it is negative, which is the chemistry we expected. The parity plot is the single most informative picture in QSAR, and the number under it — the fraction of predictions inside the tolerance the decision actually needs — is more useful than R² for anyone who has to act on the model.

```{code-cell} ipython3
residual = pred_test - y_test
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].scatter(pred_test, residual, s=20, alpha=0.6, color=SAGE, edgecolor="white", lw=0.4)
axes[0].axhline(0, color="#10212b", lw=0.9)
axes[0].set(xlabel="predicted log S", ylabel="residual (predicted − measured)",
            title="Residuals against prediction")
axes[1].hist(residual, bins=30, color=SAGE, alpha=0.9)
axes[1].set(xlabel="residual", ylabel="compounds", title="Residual distribution")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
print(f"residual mean {residual.mean():+.3f}, sd {residual.std():.3f}, "
      f"skew {pd.Series(residual).skew():.2f}")
```

Residuals are read for *shape*, not size. A horizontal band of constant width means the model's error does not depend on what it predicted. A funnel means it does. A tilt means the model systematically over-predicts at one end and under-predicts at the other, which here would show up as regression towards the mean — the classic signature of a model that is too simple for its data.

## Where the error comes from

When a model is wrong, the error has three possible homes: the data, the features, or the model. Separating them is what turns a disappointing R² into a plan.

```{code-cell} ipython3
worst = pd.DataFrame({"name": merged.loc[idx_test, "name"].values,
                      "smiles": merged.loc[idx_test, "smiles"].values,
                      "measured": y_test, "predicted": pred_test,
                      "residual": residual})
worst["absolute error"] = worst.residual.abs()
worst = worst.sort_values("absolute error", ascending=False).head(6)
print(worst[["name", "measured", "predicted", "residual"]].round(2).to_string(index=False))
```

```{code-cell} ipython3
mols = [Chem.MolFromSmiles(s) for s in worst.smiles]
Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(260, 200),
                     legends=[f"{n}\nmeasured {m:.1f}, predicted {p:.1f}"
                              for n, m, p in zip(worst.name, worst.measured, worst.predicted)])
```

Look at them rather than at the table, and notice that they fail in two different directions. Naphthacene is predicted almost three log units too soluble: it is a flat, rigid polyaromatic whose dissolution is dominated by a crystal lattice that must be broken first, and lipophilicity says nothing about how much a molecule likes its own solid. Alloxantin fails the same way, more spectacularly. In the other direction, 2-hydroxypyridine and 2,6-dimethylpyridine are predicted far too insoluble: small polar heterocycles whose hydrogen bonding, basicity and tautomerism are poorly captured by a calculated logP. Both groups are *feature* problems, not model problems, and no amount of boosting will supply a descriptor for lattice energy.

```{code-cell} ipython3
diagnosis = []
folds = KFold(5, shuffle=True, random_state=0)

# 1. Data: would more of the same data help? Fit on a quarter, a half and all of it.
sizes = []
for fraction in (0.25, 0.5, 1.0):
    subset = X_train.sample(frac=fraction, random_state=1)
    score = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()),
                            subset, y_train[subset.index.map(X_train.index.get_loc)],
                            cv=folds, scoring="neg_root_mean_squared_error")
    sizes.append(f"{len(subset)}: {-score.mean():.3f}")
diagnosis.append({"question": "more data (CV RMSE by training size)",
                  "finding": "  ".join(sizes)})

# 2. Features: does adding a crude crystal-packing proxy help?
extra = X.copy()
extra["AromaticRings"] = [rdMolDescriptors.CalcNumAromaticRings(m) for m in merged.mol]
extra["HeavyAtoms"] = [m.GetNumHeavyAtoms() for m in merged.mol]
extra_cv = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()),
                           extra.loc[idx_train], y_train, cv=folds,
                           scoring="neg_root_mean_squared_error")
diagnosis.append({"question": "two more descriptors",
                  "finding": f"CV RMSE {-cv.mean():.3f} -> {-extra_cv.mean():.3f}"})

# 3. Model: does a nonlinear model on the same features do better?
from sklearn.ensemble import RandomForestRegressor
forest_cv = cross_val_score(RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1),
                            X_train, y_train, cv=folds,
                            scoring="neg_root_mean_squared_error")
diagnosis.append({"question": "nonlinear model, same features",
                  "finding": f"CV RMSE {-cv.mean():.3f} -> {-forest_cv.mean():.3f}"})
print(pd.DataFrame(diagnosis).to_string(index=False))
```

Three experiments, each aimed at one suspect, each cheap, and here they give a clear verdict. More data of the same kind helps a little and is flattening out. Two extra descriptors change the cross-validated error by less than one hundredth of a log unit. A random forest on exactly the same nine descriptors drops it from 0.98 to 0.71, which is a large improvement — solubility is simply not a linear function of these descriptors, and the straight line has been leaving signal on the table. That is the honest answer for this dataset, and it is not the answer you get every time: run the three experiments rather than assuming, because on another dataset the same three lines will tell you to go back to the laboratory or to the featuriser instead. Chapter 15 takes the nonlinear result seriously and does it properly.

## Writing down a model card

A model that lives in a notebook is a result. A model that other people use is a product, and it needs a label. A model card is half a page that says what the model predicts, on what data it was trained, how well it does, and — the part everyone omits — where it should not be used. The practice comes from machine learning more broadly, where such cards accompany released models, and it transfers to QSAR almost unchanged.

```{code-cell} ipython3
card = {
    "name": "ESOL-linear-9d",
    "predicts": "log10 aqueous solubility (mol/L) at 25 °C",
    "training data": f"{len(X_train)} compounds from Delaney (2004), "
                     "duplicates merged by InChIKey (median)",
    "features": ", ".join(X.columns),
    "model": "standardised descriptors + ordinary least squares",
    "held-out RMSE": round(root_mean_squared_error(y_test, pred_test), 2),
    "held-out MAE": round(mean_absolute_error(y_test, pred_test), 2),
    "fraction within 1 log unit": round(float(within_one), 2),
    "baseline to beat": f"logP alone, RMSE {rows[1]['RMSE']:.2f}",
    "descriptor ranges seen in training":
        {c: (round(float(X_train[c].min()), 1), round(float(X_train[c].max()), 1))
         for c in ["MolLogP", "MolWt", "TPSA"]},
    "known failure modes": "salts and multi-component records; strongly crystalline, "
                           "planar polyaromatics; ionisable compounds away from pH 7; "
                           "anything outside the descriptor ranges above",
    "split": "random 80/20, seed 42 — optimistic; see Chapter 19",
}
for key, value in card.items():
    print(f"{key:>35}: {value}")
```

Write this before anyone else uses the model, not after they complain. The failure-modes line is the one that makes a model trustworthy, because it is the only line that tells a reader when to ignore it. Chapter 16 turns the last two entries — ranges and split — into a formal applicability domain.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Solubility measurements are hard. Reported values depend on the solid form (polymorph, hydrate, amorphous), on whether equilibrium was reached, on pH and buffer, and on how the undissolved material was separated. A compilation such as this one gathers measurements made in different laboratories over decades, so a spread of half a log unit between repeats is normal rather than suspicious. When your model's error approaches the measurement's own, stop improving the model.
```

```{admonition} Summary
:class: tip
- Frame the problem before modelling: what was measured, under what conditions, and what accuracy the decision needs.
- Merge duplicate measurements and look at how far they disagree — that is the noise floor your model cannot beat.
- Always compute two baselines: predicting the mean, and predicting from the one descriptor a chemist would guess.
- Report RMSE, MAE and the fraction of predictions inside a useful tolerance; R² alone hides too much.
- Read residuals for shape, and look at the structures of the worst predictions — they usually name the missing feature.
- Attribute error deliberately to data, features or model with three cheap experiments before deciding what to fix.
- Ship a model card with every model, including the ranges it saw and the cases where it should not be trusted.
```

## Exercises

**★ 1.** Refit the nine-descriptor model after dropping `MolLogP`. How much worse does it get, and which descriptor takes over the largest coefficient?

**★ 2.** Change the random seed of the train/test split to five different values and record the test RMSE each time. Report the spread, and say what that spread implies about single-number comparisons between published models.

**★★ 3.** Plot the published ESOL prediction against the measured value for the same test set, on the same axes as our model. Which compounds does each get wrong, and do they overlap?

**★★ 4.** Add a descriptor you think should matter for solubility (melting-point proxies, aromatic ring count, number of halogens are all reasonable). Judge it by cross-validated RMSE on the training set only, then confirm once on the test set.

**★★★ 5.** Build the same model for a subset: only compounds with a measured logS above −4 (the ones that dissolve well enough to be useful). Does the model get better, and is that a real improvement or an artefact of a narrower range? Justify your answer with a baseline.

**★★★ 6.** Write a model card for a model you have built before, or for a published QSAR model you can find in an open-access paper. Identify what the paper does not tell you, and say what you would need to ask the authors before using it.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
This chapter deliberately used one model, one split and one feature set. Chapter 14 asks which descriptors to keep and how to select them without cheating; Chapter 15 tries nonlinear models properly; Chapter 16 turns the model card's "known failure modes" into a computed applicability domain. The data stays the same throughout, so every improvement is measured against what you have just built.
```
