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

Everything so far has gone one way: from a structure to a number. A descriptor is computed, a fingerprint derived, a cluster found. Nothing has been predicted, because nothing measured has entered the room.

Now something does. A **quantitative structure–activity relationship** — QSAR, or QSPR when the target is a physical property — is a model that learns to map structure onto something a laboratory measured. The idea is nearly a century old and the machinery has changed completely, but the question has not: given what a molecule looks like, what can we say about what it will do?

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
fig, ax = cs.scheme(9.6, 4.6, 'One model, built in six steps')
steps = [("frame the question", "what was measured, and how close is close enough?", cs.OCEAN),
         ("build a baseline", "what does the obvious guess score?", cs.OCEAN),
         ("fit the model", "the shortest step in the chapter", cs.SAGE),
         ("read the residuals", "for shape, not size", cs.PLUM),
         ("find where the error lives", "data, features or model?", cs.PLUM),
         ("write the model card", "what it is, and when not to trust it", cs.CORAL)]
for k, (name, says, colour) in enumerate(steps):
    y = 84 - 15 * k
    cs.box(ax, 22, y, f"{k + 1}  {name}", w=34, h=11.5, colour=colour, bold=True, fontsize=10, wrap=32)
    ax.text(42, y, says, va="center", fontsize=9.5, color=colour)
cs.finish(fig, ax, 'Figure 13.1  Fitting is one line. The other five steps are the chapter.')
```

The data are real: aqueous solubility measured for 1128 compounds and published by Delaney in 2004 {cite:p}`delaney2004`. Every later chapter improves one of these steps. None of them replaces this one, because a model you cannot describe in a page is a model you cannot defend.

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

Before any model, answer three questions.

**What exactly was measured?** Here, the base-10 logarithm of the solubility in mol/L at 25 °C. The logarithm matters: solubilities in this set span eleven orders of magnitude, from −11.6 to +1.6, and a model fitted to the raw numbers would care only about the most soluble compounds.

**What will the model see?** Only a structure. Not the solid form, not the temperature, not the buffer.

**What counts as success?** Something a decision depends on. For solubility, predictions good to about one log unit are usually enough to sort a compound into "fine", "needs formulation" or "hopeless". A model with an error of three log units cannot do even that.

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

Eleven compounds were measured twice. Most repeats agree to within a couple of tenths of a log unit. One pair differs by 1.03.

That number is the first honest one in this chapter, and it has nothing to do with any model.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The noise floor')
ax.plot([10, 90], [62, 62], color="#b7c0c5", lw=2.5, solid_capstyle="round")
for x, label, colour in [(34, "measurement 1", cs.OCEAN), (62, "measurement 2", cs.OCEAN)]:
    ax.scatter([x], [62], s=150, color=colour, edgecolors="white", zorder=4)
    ax.text(x, 55, label, ha="center", fontsize=9, color=colour)
ax.annotate("", xy=(34, 72), xytext=(62, 72), arrowprops=dict(arrowstyle="<|-|>", color=cs.CORAL, lw=2))
ax.text(48, 76, "1.03 log units, same compound", ha="center", fontsize=10, color=cs.CORAL, fontweight="bold")
cs.tip(ax, 50, 36, "No model can be expected to predict more precisely than the experiment repeats itself.", w=88)
cs._used(ax, 30, 84)
cs.finish(fig, ax, 'Figure 13.2  How far two measurements of one compound disagree sets the target you are aiming at.')
```

Eleven repeats are far too few to pin the noise floor down properly, and knowing that is itself useful: it means the floor has to come from the literature on solubility measurement rather than from this file. Either way, Chapter 4's rule applies. Merge the repeats, keep the median, and remember the spread.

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

Nine descriptors, and each one was chosen because there is a physical reason it should matter when a solid dissolves in water.

How greasy is it? A molecule that prefers oil to water dissolves badly, so `MolLogP` should carry a large negative weight. How big is it? A bigger molecule has to push more water aside. How polar, how flexible, how aromatic? Polar groups hydrogen-bond to water and help; flat aromatic systems stack in the crystal and hinder.

That reasoning is the part of QSAR that cannot be automated, and it is worth more than the choice of algorithm.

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

A model's score means nothing on its own. An RMSE of 1.0 is excellent for one problem and useless for another.

A score means something only next to the simplest thing you could have done instead. Two baselines are worth computing every time: predict the average for everything, and predict from the one descriptor a chemist would have guessed.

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

Look at what one line achieved. `logS = −0.94 × logP − 0.76` reaches an R² of 0.68, against 0.00 for predicting the mean. One descriptor and a straight line explain two-thirds of the variance, because to a first approximation solubility is lipophilicity with the sign flipped.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.9, 'What the model has to beat')
for x, name, rmse, colour in [(20, "predict the mean", "RMSE 2.18", "#7b8a94"), (50, "logP alone", "RMSE 1.23", cs.OCEAN), (80, "your model", "?", cs.CORAL)]:
    cs.box(ax, x, 70, name, w=24, h=13, colour=colour, bold=True, fontsize=10)
    ax.text(x, 58, rmse, ha="center", fontsize=11, color=colour, fontweight="bold")
for x in (34, 64):
    cs.arrow(ax, (x, 70), (x + 4, 70), width=1.6)
cs.tip(ax, 50, 34, "A model that does not clearly beat the second box has not earned its complexity.", w=84)
cs.finish(fig, ax, 'Figure 13.3  Two baselines, computed before the model, and reported beside it.')
```

This is also why a QSAR paper that reports only R² against the mean is hard to read. Against that baseline almost anything looks good. The comparison that matters is against the obvious alternative.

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

Four numbers, and the comparison tells the story.

Nine descriptors beat one: RMSE falls from 1.23 to 1.00. Cross-validation on the training set gives 0.98, which agrees with the held-out 1.00, so the split was not a lucky one.

Delaney's own published model scores 0.96 against our 1.00. The first competent model gets most of the way, and the rest is hard.

But read that last comparison carefully. Delaney's model was fitted on 2874 solubilities, which may well include the very compounds in our test set. Its number is not a held-out score at all, and comparing your model with a published prediction column is only fair when you know what that model was trained on.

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

Because the descriptors were standardised first, the coefficients are in the same units and can be compared directly. logP dominates and its coefficient is negative, which is exactly the chemistry we expected: greasier means less soluble.

The right-hand panel is a **parity plot**, the single most informative picture in QSAR. Measured on one axis, predicted on the other; a perfect model puts every point on the diagonal. The dashed lines mark one log unit either side, and 71 % of the test compounds fall between them.

That percentage is more useful than R² to anyone who has to act on the model, because it answers their actual question: if I trust this prediction, how often will I be out by more than I can afford?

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

Residuals are read for *shape*, not size.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three residual plots, three different diagnoses')
import numpy as np
rngx = np.random.default_rng(13)
xs = np.linspace(12, 88, 60)
panels = [(0, "a flat band", "the error does not depend on the prediction: good", cs.SAGE, rngx.normal(0, 7, 60)),
          (0, "a funnel", "the error grows with the prediction: the scale is wrong", cs.CORAL, rngx.normal(0, 1, 60) * (xs - 8) * .42),
          (0, "a tilt", "over-predicts low, under-predicts high: the model is too simple", cs.CORAL, (50 - xs) * .55 + rngx.normal(0, 3, 60))]
for k, (_, name, says, colour, resid) in enumerate(panels):
    y0 = 82 - 30 * k
    ax.plot([10, 90], [y0, y0], color="#b7c0c5", lw=1.2)
    ax.scatter(xs, y0 + resid * .32, s=10, color=colour, alpha=.8, zorder=3)
    ax.text(5, y0, name, ha="left", va="center", fontsize=10, color=colour, fontweight="bold", rotation=90)
    cs.detail(ax, 50, y0 - 11, says, colour=colour, wrap=60, fontsize=9)
cs._used(ax, 16, 92)
cs.finish(fig, ax, 'Figure 13.4  Residuals against prediction. The pattern names the problem.')
```

A horizontal band of even width means the model's error does not depend on what it predicted, which is what you want. A funnel means it does. A tilt means the model over-predicts at one end and under-predicts at the other: the classic signature of a model too simple for its data.

Here the mean residual is −0.05, the spread 1.00, and the skew 0.22. Close to a flat band, with a slight lean.

## Where the error comes from

When a model is wrong, the error lives in one of three places, and each has a different cure.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three homes for the error, three different fixes')
for k, (name, symptom, fix, colour, picture) in enumerate([("the data", "the measurements disagree with each other", "better experiments, or accept the floor", cs.CORAL, "flask"),
                                                           ("the features", "the model cannot see what matters", "a descriptor for the missing physics", cs.PLUM, "magnifier"),
                                                           ("the model", "the relationship is not the shape you assumed", "a different algorithm", cs.OCEAN, "gear")]):
    y = 80 - 27 * k
    cs.icon(ax, 10, y, picture, size=7, colour=colour)
    cs.box(ax, 32, y, name, w=20, h=14, colour=colour, bold=True, fontsize=11)
    ax.text(44, y + 3, symptom, va="center", fontsize=9.5, color=cs.INK)
    ax.text(44, y - 3.5, f"fix: {fix}", va="center", fontsize=9.5, color=colour)
cs.finish(fig, ax, 'Figure 13.5  Diagnose before you treat. Each cause has its own cheap experiment.')
```

Separating them is what turns a disappointing R² into a plan. Three cheap experiments below, one per suspect.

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

Three experiments, each aimed at one suspect, and here the verdict is clear.

**More data?** Quadrupling the training set from 223 to 893 compounds improved the error from 1.07 to 0.98. Real, but flattening out: another thousand compounds of the same kind would buy very little.

**More features?** Two extra descriptors changed the cross-validated error by less than one hundredth of a log unit.

**A different model?** A random forest on exactly the same nine descriptors dropped the error from 0.98 to 0.71. That is a large improvement, and it says something definite: solubility is not a linear function of these descriptors, and the straight line has been leaving signal on the table.

That is the answer for this dataset, not for every dataset. Run the three experiments rather than assuming, because on other data the same three lines will send you back to the laboratory or to the featuriser instead. Chapter 15 takes the nonlinear result seriously.

## Writing down a model card

A model that lives in a notebook is a result. A model other people use is a product, and a product needs a label.

A **model card** is half a page that says what the model predicts, what it was trained on, how well it does, and — the part everyone omits — where it should not be used. The practice comes from machine learning more broadly, and it transfers to QSAR almost unchanged.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'What belongs on a model card')
left = [("what it predicts", cs.OCEAN), ("what it was trained on", cs.OCEAN), ("how it was split", cs.OCEAN)]
right = [("how well it does, against a baseline", cs.SAGE), ("the ranges it has actually seen", cs.PLUM), ("where it should not be used", cs.CORAL)]
for k, (text, colour) in enumerate(left):
    cs.box(ax, 26, 80 - 22 * k, text, w=36, h=15, colour=colour, wrap=34, fontsize=10)
for k, (text, colour) in enumerate(right):
    cs.box(ax, 72, 80 - 22 * k, text, w=36, h=15, colour=colour, wrap=34, fontsize=10)
cs.icon(ax, 92, 36, "warning", size=6, colour=cs.CORAL)
cs.finish(fig, ax, 'Figure 13.6  The last box is the one that makes a model trustworthy.')
```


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
