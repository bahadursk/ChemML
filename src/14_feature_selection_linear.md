---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Feature Selection and Linear Models

```{admonition} 🟠 Working chemist · builds on Chapter 13
:class: track-2
Same data, same split, many more descriptors. This chapter is about what happens when you have more columns than sense.
```

Chapter 13 used nine descriptors chosen by hand. RDKit computes more than two hundred in a second, and the temptation is obvious: throw them all in and let the model sort it out.

The model will sort it out, but not in the way people assume. When several descriptors measure nearly the same thing, a linear model cannot tell which of them deserves the credit. The coefficients become unstable, swing to absurd sizes, cancel each other out, and change between runs — while the predictions stay perfectly sensible.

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
fig, ax = cs.scheme(9.6, 4.4, 'The thing that breaks, and the thing that does not')
cs.box(ax, 22, 72, "three columns that all measure size:\nMolWt, ExactMolWt, HeavyAtomMolWt", w=38, h=18, colour=cs.INK, wrap=38, fontsize=9.5, bold=True)
cs.arrow(ax, (42, 68), (54, 52), colour=cs.CORAL, curve=.1)
cs.arrow(ax, (42, 76), (54, 84), colour=cs.SAGE, curve=-.1)
cs.box(ax, 76, 84, "predictions: unchanged (RMSE 1.020 vs 1.022)", w=42, h=14, colour=cs.SAGE, wrap=42, fontsize=9.5)
cs.icon(ax, 36, 84, "tick", size=3.4, colour=cs.SAGE)
cs.box(ax, 76, 48, "coefficients: +21.2 and −18.1, both unstable", w=42, h=14, colour=cs.CORAL, wrap=42, fontsize=9.5)
cs.icon(ax, 36, 48, "cross", size=3.4, colour=cs.CORAL)
cs.tip(ax, 50, 22, "Collinearity destroys interpretation, not prediction. The moment you write a sentence about a coefficient, it matters.", w=92, wrap=74)
cs.finish(fig, ax, 'Figure 14.1  The same fit, two very different verdicts.')
```

That is the single most misunderstood fact in QSAR: the coefficients lie and the forecast holds.

This chapter makes the failure visible, then fixes it two ways: by charging the model for large coefficients (ridge, LASSO, elastic net), and by selecting a subset of descriptors. It ends with the rule that matters more than any method here — selection happens *inside* the validation loop, or the number you report is not a score at all.

```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import (ElasticNetCV, LassoCV, LinearRegression,
                                  Ridge, RidgeCV, lasso_path)
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

# Same dataset and the same preparation as Chapter 13: Delaney (2004), see data/README.md.
raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
merged = (raw.groupby("inchikey")
             .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
             .reset_index())
merged["mol"] = [Chem.MolFromSmiles(s) for s in merged.smiles]
print(f"{len(merged)} unique compounds")
```

## Every descriptor RDKit will give you

```{code-cell} ipython3
names = [n for n, _ in Descriptors.descList]
all_desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                         for m in merged.mol], columns=names)
problem = all_desc.columns[~np.isfinite(all_desc.to_numpy()).all(axis=0)]
all_desc = all_desc.drop(columns=problem)
constant = all_desc.columns[all_desc.std() == 0]
all_desc = all_desc.drop(columns=constant)
print(f"{len(names)} descriptors computed; dropped {len(problem)} with "
      f"non-finite values and {len(constant)} constant; {all_desc.shape[1]} remain")
print("\nthe five largest descriptor values in the set:")
print(all_desc.abs().max().sort_values(ascending=False).head(5).to_string())
```

One of those numbers is not like the others.

`Ipc` is an information-content index, and its value grows exponentially with molecular size. In this set it reaches 1.46 × 10¹², which is nine orders of magnitude above the next descriptor on the list.

Standardise a column like that and almost every compound sits at a z-score near zero while one molecule sits at 20. A linear model will then spend most of its capacity accommodating that single compound. Without the fix below, a ridge regression on these data produces errors in the *hundreds* of log units; with it, the same model behaves. One column does that.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'One column on a different planet')
for k, (name, value, colour) in enumerate([("Ipc", "1 464 000 000 000", cs.CORAL), ("BertzCT", "1 552", "#7b8a94"),
                                           ("MolWt", "781", "#7b8a94"), ("TPSA", "269", "#7b8a94")]):
    y = 78 - 15 * k
    cs.box(ax, 20, y, name, w=22, h=11, colour=colour, bold=True, fontsize=10)
    ax.text(34, y, value, va="center", fontsize=11, color=colour, fontweight="bold" if k == 0 else "normal")
cs.icon(ax, 82, 60, "warning", size=7, colour=cs.CORAL, label="log-transform it, or it eats the model")
cs.finish(fig, ax, 'Figure 14.2  The largest value of each descriptor across the dataset.')
```

The fix is not to delete the column, because the quantity is meaningful. It is to put it on a scale where it behaves, and to state the rule rather than special-casing one name.

```{code-cell} ipython3
def tame(frame, limit=1e6):
    """Log-transform descriptors whose magnitudes are astronomically large."""
    frame = frame.copy()
    huge = frame.columns[frame.abs().max() > limit]
    frame[huge] = np.log1p(frame[huge].clip(lower=0))
    return frame, list(huge)

all_desc, transformed = tame(all_desc)
print(f"log-transformed: {transformed}")
print(f"largest descriptor value now: {all_desc.abs().max().max():.1f}")
```

The rule is "anything above a million gets a log", which catches `Ipc` here and will catch whatever plays the same trick on your own data. Every later chapter that computes the full descriptor set repeats this step.

```{code-cell} ipython3
y = merged.logS.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(all_desc, y, test_size=0.2, random_state=42)
folds = KFold(5, shuffle=True, random_state=0)
print(f"train {X_train.shape}, test {X_test.shape}")
```

The split and the seed are the same as Chapter 13, so every number in this chapter is comparable with the ones there. Keeping that fixed while you change one thing at a time is the whole discipline of model development.

## Collinearity, and why coefficients lie

```{code-cell} ipython3
correlation = X_train.corr().abs()
upper = correlation.where(np.triu(np.ones(correlation.shape), 1).astype(bool))
pairs = (upper.stack().sort_values(ascending=False)
              .rename("correlation").reset_index()
              .rename(columns={"level_0": "descriptor A", "level_1": "descriptor B"}))
print(f"{(pairs.correlation > 0.95).sum()} descriptor pairs correlate above 0.95 "
      f"out of {len(pairs)} pairs")
print(pairs.head(6).round(3).to_string(index=False))
```

Eighty-one pairs correlate above 0.95, and six of them correlate at exactly 1.00. These are not accidents of this dataset. `fr_phenol` and `fr_phenol_noOrthoHbond` count the same thing whenever no phenol has an ortho hydrogen bond. `MaxEStateIndex` and `MaxAbsEStateIndex` differ only when the maximum is negative. The `Chi` indices are all built from the same connectivity.

When two columns carry the same information, a least-squares fit has no way to divide the credit between them. Any split that adds up correctly fits equally well, so the arithmetic picks one — and a slightly different sample picks a different one.

```{code-cell} ipython3
subset = ["MolLogP", "MolWt", "HeavyAtomMolWt", "ExactMolWt", "TPSA",
          "NumRotatableBonds", "RingCount", "NumHDonors"]
rng = np.random.default_rng(0)
bootstrap = []
for _ in range(200):
    take = rng.choice(len(X_train), len(X_train), replace=True)
    fit = make_pipeline(StandardScaler(), LinearRegression()).fit(
        X_train[subset].iloc[take], y_train[take])
    bootstrap.append(fit[-1].coef_)
boot = pd.DataFrame(bootstrap, columns=subset)
summary = pd.DataFrame({"mean coefficient": boot.mean(), "sd": boot.std(),
                        "sign flips (%)": 100 * boot.apply(
                            lambda c: min((c > 0).mean(), (c < 0).mean()))})
print(summary.round(2).to_string())
```

Three columns in that list are molecular weight under different names, and look what the fit did with them.

`MolWt` received +21.2. `ExactMolWt` received −18.1. Those are coefficients ten times larger than any other in the model, pointing in opposite directions, and almost exactly cancelling. Both carry a standard deviation near 10 across resamplings of the *same* training set.

That pattern — huge, opposed, unstable — is the fingerprint of collinearity.

The sign-flip column adds a second lesson. Those two weight terms flip sign in only a few per cent of resamplings, because their magnitudes are so large. `TPSA`, whose true coefficient is close to zero once the size terms are present, flips in a quarter of them: with nothing to pin it down, its sign is nearly a coin toss.

A paper reporting "molecular weight increases solubility by 21 units per standard deviation" from this fit would be reporting an artefact of matrix arithmetic, not chemistry.

```{code-cell} ipython3
model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train[subset], y_train)
full = make_pipeline(StandardScaler(), LinearRegression()).fit(
    X_train[[c for c in subset if c not in ("HeavyAtomMolWt", "ExactMolWt")]], y_train)
print("with the three weight columns:   RMSE "
      f"{root_mean_squared_error(y_test, model.predict(X_test[subset])):.3f}")
print("with one weight column:          RMSE "
      f"{root_mean_squared_error(y_test, full.predict(X_test[[c for c in subset if c not in ('HeavyAtomMolWt', 'ExactMolWt')]])):.3f}")
```

And there is the part that surprises people: the predictions barely change. Collinearity destroys *interpretation*, not *prediction*. If all you need is a number, you can ignore it; the moment you say a sentence about a coefficient, you cannot.

```{admonition} ⚠️ Two different questions
:class: warning
"What will this compound's solubility be?" and "which molecular properties drive solubility?" are different questions, and a single model rarely answers both well. Decide which one you are asking before you choose a method, and say which one you answered when you report.
```

## Ridge, LASSO and elastic net

If the problem is coefficients growing huge and cancelling, the fix is to charge the model for large coefficients. **Penalised regression** adds exactly such a charge to what the fit is trying to minimise, and the three standard versions differ only in how they charge.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three ways to charge for a large coefficient')
for k, (name, charge, effect, colour) in enumerate([("ridge", "the sum of the squares", "shrinks correlated coefficients towards each other; keeps every column", cs.OCEAN),
                                                    ("LASSO", "the sum of the sizes", "drives some coefficients exactly to zero, so it also selects", cs.PLUM),
                                                    ("elastic net", "a mixture of both", "the sensible default when columns are many and correlated", cs.SAGE)]):
    y = 80 - 26 * k
    cs.box(ax, 16, y, name, w=22, h=15, colour=colour, bold=True, fontsize=11)
    ax.text(29, y + 3.5, f"charges {charge}", va="center", fontsize=9.5, color=colour)
    ax.text(29, y - 3.5, effect, va="center", fontsize=9.5, color=cs.INK)
cs.finish(fig, ax, 'Figure 14.3  All three trade a little bias for a lot of stability.')
```


```{code-cell} ipython3
scaled = StandardScaler().fit(X_train)
Z_train, Z_test = scaled.transform(X_train), scaled.transform(X_test)

alphas = np.logspace(-3, 1, 60)
_, coefficient_paths, _ = lasso_path(Z_train, y_train, alphas=alphas, max_iter=200000)
kept = (np.abs(coefficient_paths) > 1e-8).sum(axis=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for row in coefficient_paths:
    if np.abs(row).max() > 0.05:
        axes[0].plot(alphas, row, lw=1, alpha=0.7, color=OCEAN)
axes[0].set(xscale="log", xlabel="penalty strength α", ylabel="coefficient",
            title="LASSO path: coefficients shrink to zero")
axes[0].axhline(0, color="#10212b", lw=0.8)
axes[1].plot(alphas, kept, color=CORAL, lw=2)
axes[1].set(xscale="log", xlabel="penalty strength α", ylabel="descriptors kept",
            title="How many descriptors survive")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
candidates = {
    "OLS, all descriptors": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge (α by CV)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 60))),
    "LASSO (α by CV)": make_pipeline(StandardScaler(), LassoCV(cv=folds, random_state=0,
                                                               max_iter=20000)),
    "Elastic net (CV)": make_pipeline(StandardScaler(),
                                      ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 0.99], cv=folds,
                                                   random_state=0, max_iter=20000)),
}
results = []
for label, estimator in candidates.items():
    cv_rmse = -cross_val_score(estimator, X_train, y_train, cv=folds,
                               scoring="neg_root_mean_squared_error")
    estimator.fit(X_train, y_train)
    coefficients = estimator[-1].coef_
    results.append({"model": label, "CV RMSE": cv_rmse.mean(), "CV sd": cv_rmse.std(),
                    "test RMSE": root_mean_squared_error(y_test, estimator.predict(X_test)),
                    "non-zero coefficients": int((np.abs(coefficients) > 1e-8).sum())})
print(pd.DataFrame(results).set_index("model").round(3).to_string())
```

Read the whole table, not just the error column.

Ordinary least squares scores 0.844 in cross-validation, with a standard deviation of 0.143 across folds. Every penalised model beats it on both counts: ridge reaches 0.707 with a standard deviation of 0.061. The penalty bought accuracy *and* consistency.

LASSO kept 107 of the 199 descriptors and matched ridge's test error with half the columns. But treat that list of 107 as one plausible subset among many, not as the descriptors that matter: resample the training set and LASSO will keep a somewhat different list, for the same reason the coefficients wobbled earlier.

```{code-cell} ipython3
lasso = candidates["LASSO (α by CV)"]
chosen = pd.Series(lasso[-1].coef_, index=X_train.columns)
chosen = chosen[chosen.abs() > 1e-8].sort_values(key=np.abs, ascending=False)
print(f"LASSO kept {len(chosen)} descriptors; the ten with the largest coefficients:")
print(chosen.head(10).round(3).to_string())
```

## Filter, wrapper and embedded selection

There are three families of selection method, in increasing order of cost and of danger.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three families of feature selection')
for k, (name, how, cost, warn, colour) in enumerate([("filter", "score each descriptor against the target on its own", "cheap", "blind to interactions; keeps ten copies of one idea", cs.OCEAN),
                                                     ("wrapper", "fit the model on many candidate subsets", "expensive", "very easy to overfit the search itself", cs.CORAL),
                                                     ("embedded", "the model selects while it fits, as LASSO does", "moderate", "usually the best value for money", cs.SAGE)]):
    y = 80 - 26 * k
    cs.box(ax, 15, y, f"{name}\n({cost})", w=22, h=16, colour=colour, bold=True, fontsize=10, wrap=20)
    ax.text(28, y + 4, how, va="center", fontsize=9.5, color=cs.INK)
    ax.text(28, y - 4, warn, va="center", fontsize=9.5, color=colour)
cs.finish(fig, ax, 'Figure 14.4  Filters are fast and crude; wrappers are thorough and dangerous; embedded sits in between.')
```


```{code-cell} ipython3
sizes = [5, 10, 20, 40, 80, X_train.shape[1]]
filter_scores = []
for k in sizes:
    pipeline = Pipeline([("scale", StandardScaler()),
                         ("select", SelectKBest(f_regression, k=min(k, X_train.shape[1]))),
                         ("fit", LinearRegression())])
    score = -cross_val_score(pipeline, X_train, y_train, cv=folds,
                             scoring="neg_root_mean_squared_error")
    filter_scores.append({"descriptors kept": min(k, X_train.shape[1]),
                          "CV RMSE": score.mean(), "sd": score.std()})
print(pd.DataFrame(filter_scores).set_index("descriptors kept").round(3).to_string())
```

The curve has a minimum, and it is not at the right-hand end. Eighty descriptors score 0.751; all 199 score 0.844, and the spread across folds nearly triples. The last hundred columns add variance faster than they add signal.

Where the minimum falls depends on the dataset. Here it is 80; on another set it may be 8. Plot this curve for your own data rather than adopting a number from a paper.

One more comparison is worth making. Ridge on all 199 descriptors reached 0.707, better than any subset here. Shrinking coefficients and discarding columns are two ways of spending the same statistical budget, and on this dataset shrinking spends it better.

## Selection inside the cross-validation loop

Here is the mistake, and it is everywhere in the literature.

You select descriptors using all your data. Then you cross-validate a model built on those descriptors, using the same data. It feels careful, because there is a cross-validation in it.

But the selection has already looked at every row, including the ones each fold is about to hold out. The fold is no longer naive, and the score it produces is optimistic.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, 'Why selecting first inflates the score')
for y, head, colour, picture in [(72, "WRONG: select once, using every row, then validate", cs.CORAL, "cross"), (30, "RIGHT: select again inside each fold", cs.SAGE, "tick")]:
    cs.icon(ax, 9, y, picture, size=4.2, colour=colour)
    cs.box(ax, 44, y + 9, head, w=52, h=13, colour=colour, bold=True, wrap=50, fontsize=10)
    for k in range(5):
        x = 24 + k * 13
        held = (k == 2)
        cs.box(ax, x, y - 4, "", w=11, h=11, colour=colour if held else "#c9d4da",
               fill=cs.TINT.get(colour, "#eee") if held else "white", radius=1)
    ax.text(50, y - 15, "the shaded fold is held out" if y == 30 else "the shaded fold was already used to choose the columns",
            ha="center", fontsize=9, color=colour)
cs.finish(fig, ax, 'Figure 14.5  Any step that looks at the target belongs inside the loop.')
```

The next two cells do it both ways.

```{code-cell} ipython3
k = 20
# WRONG: choose the descriptors once, using every row, then "validate".
leaky_selector = SelectKBest(f_regression, k=k).fit(StandardScaler().fit_transform(X_train), y_train)
leaked = X_train.loc[:, leaky_selector.get_support()]
leaky_cv = -cross_val_score(make_pipeline(StandardScaler(), LinearRegression()),
                            leaked, y_train, cv=folds, scoring="neg_root_mean_squared_error")

# RIGHT: selection is a step of the pipeline, so it is refitted inside every fold.
honest_pipeline = Pipeline([("scale", StandardScaler()),
                            ("select", SelectKBest(f_regression, k=k)),
                            ("fit", LinearRegression())])
honest_cv = -cross_val_score(honest_pipeline, X_train, y_train, cv=folds,
                             scoring="neg_root_mean_squared_error")

honest_pipeline.fit(X_train, y_train)
print(f"selection outside the loop : CV RMSE {leaky_cv.mean():.3f}")
print(f"selection inside the loop  : CV RMSE {honest_cv.mean():.3f}")
print(f"honest test-set RMSE       : "
      f"{root_mean_squared_error(y_test, honest_pipeline.predict(X_test)):.3f}")
```

Both procedures gave 0.895. With 199 descriptors, 893 compounds and a strong signal, the leak is invisible.

Do not take that as permission. The leak grows with the number of candidate descriptors, shrinks with the number of compounds, and explodes when the signal is weak — which is exactly the situation in which people reach for feature selection.

The next cell puts all three conditions together: a hundred compounds, five hundred random descriptors, and a target that has been shuffled so that no relationship exists at all.

```{code-cell} ipython3
small = 100                            # a realistically small QSAR set
noise = pd.DataFrame(rng.normal(size=(small, 500)),
                     columns=[f"noise_{i}" for i in range(500)])
shuffled_y = rng.permutation(y_train)[:small]   # no relationship whatsoever

leaky_selector = SelectKBest(f_regression, k=20).fit(noise, shuffled_y)
leaky_noise = -cross_val_score(make_pipeline(StandardScaler(), LinearRegression()),
                               noise.loc[:, leaky_selector.get_support()], shuffled_y,
                               cv=folds, scoring="neg_root_mean_squared_error")
honest_noise = -cross_val_score(
    Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_regression, k=20)),
              ("fit", LinearRegression())]), noise, shuffled_y, cv=folds,
    scoring="neg_root_mean_squared_error")
print(f"{small} compounds, 500 random descriptors, shuffled target "
      f"(predicting the mean gives RMSE {shuffled_y.std():.2f}):")
print(f"  selection outside the loop : CV RMSE {leaky_noise.mean():.3f}")
print(f"  selection inside the loop  : CV RMSE {honest_noise.mean():.3f}")
```

Look at those two numbers against the baseline. Predicting the mean gives an RMSE of 2.01.

Selecting twenty columns before validating gives 1.52 — apparently a quarter better than the mean, built entirely out of random numbers and a shuffled target. The twenty columns were chosen because they happened to correlate with the noise, and the folds then rewarded them for it.

Done correctly, the same procedure gives 2.45, worse than the mean. That is the truth: there is nothing here to learn.

The rule follows. Any step that looks at the target — selection, scaling to it, imputing from it, balancing classes, choosing a transformation — belongs inside the pipeline, never before it.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Chemists often select descriptors for a reason that has nothing to do with statistics: the model must be interpretable to a synthetic chemist, so only descriptors they can act on are allowed. Removing a column because nobody can change it in the laboratory is a perfectly good criterion, and it should be stated as such rather than dressed up as a statistical result.
```

## Interpreting a linear QSAR equation honestly

```{code-cell} ipython3
final = Pipeline([("scale", StandardScaler()),
                  ("select", SelectKBest(f_regression, k=12)),
                  ("fit", Ridge(alpha=1.0))]).fit(X_train, y_train)
selected = X_train.columns[final.named_steps["select"].get_support()]
equation = pd.Series(final.named_steps["fit"].coef_, index=selected).sort_values(key=np.abs,
                                                                                ascending=False)
print(f"test RMSE {root_mean_squared_error(y_test, final.predict(X_test)):.3f}\n")
print("logS = " + f"{final.named_steps['fit'].intercept_:.2f}")
for name, value in equation.items():
    print(f"       {value:+.3f} x z({name})")
```

That is a publishable QSAR equation — and it costs accuracy: twelve descriptors and a ridge penalty give a test RMSE of 0.95 against 0.68 for ridge on everything. Interpretability is bought, not free. Here is how to report it without overclaiming. Say that coefficients are on standardised descriptors, so they are comparable to one another but not in chemical units. Say which descriptors were offered and how the twelve were chosen. Give the bootstrap stability of the signs, not just the values. State the training ranges. And resist the sentence that begins "therefore, increasing X will increase solubility" — a regression on observational data describes the set you fitted; it does not promise what happens when a chemist changes one group on one molecule.

```{code-cell} ipython3
stability = []
for _ in range(100):
    take = rng.choice(len(X_train), len(X_train), replace=True)
    fit = Pipeline([("scale", StandardScaler()),
                    ("select", SelectKBest(f_regression, k=12)),
                    ("fit", Ridge(alpha=1.0))]).fit(X_train.iloc[take], y_train[take])
    stability.append(set(X_train.columns[fit.named_steps["select"].get_support()]))
counts = pd.Series([d for s in stability for d in s]).value_counts()
print(f"{len(counts)} different descriptors appeared in 100 bootstrap selections of 12")
print("chosen in at least half the resamplings:")
print(counts[counts >= 50].to_string())
```

This is the table to publish beside the equation. A descriptor chosen in 100 of 100 resamplings is a stable choice; one chosen in 40 is a coin toss that happened to land in your favour. But notice what stability does *not* mean here: `MolMR`, `LabuteASA`, `MolWt`, `HeavyAtomMolWt`, `ExactMolWt`, `Chi0v` and `Chi1v` are chosen in at least 99 of 100 resamplings because they all measure molecular size, and a univariate filter has no way to notice that it has picked the same quantity seven times over. The selection is perfectly reproducible and still redundant. Report the frequencies, and then look at what was selected with a chemist's eye.

```{admonition} Summary
:class: tip
- Correlated descriptors make linear coefficients unstable and meaningless while leaving predictions almost unchanged; interpretation and prediction are different goals.
- Check instability directly: bootstrap the fit and count sign flips.
- Ridge shrinks correlated coefficients together, LASSO zeroes some of them, elastic net mixes the two and is a good default for many correlated columns.
- Cross-validated error against the number of descriptors has a minimum well short of "all of them".
- Any step that looks at the target — selection, imputation, scaling to y, class balancing — must sit inside the cross-validation loop; otherwise the score is inflated, catastrophically so when the signal is weak.
- Publish selection frequencies from bootstrapped fits, not a single chosen subset, and never claim causation from a regression coefficient.
```

## Exercises

**★ 1.** Add a fourth molecular-weight synonym to the collinearity demonstration and repeat the bootstrap. Does the instability get worse in a predictable way?

**★ 2.** Fit ridge with ten values of α and plot both the cross-validated RMSE and the sum of the absolute coefficients against α. Explain the shape of each curve.

**★★ 3.** Replace `SelectKBest` with `RFECV` (recursive feature elimination with cross-validation) and compare the number of descriptors chosen, the cross-validated error and the running time.

**★★ 4.** Repeat the shuffled-target experiment with 50, 200 and 2000 noise columns, keeping 20. Plot the apparent RMSE from the leaky procedure against the number of candidates, and explain the trend to a colleague in two sentences.

**★★★ 5.** Build a model using only descriptors a medicinal chemist can act on (logP, counts of donors, acceptors, rings, rotatable bonds, halogens). Compare its error with the unrestricted model, and argue whether the loss in accuracy is worth the gain in actionability for a solubility-driven design decision.

**★★★ 6.** Take a published QSAR equation from an open-access paper, recompute its descriptors for its reported compounds where you can, and check whether the reported coefficient signs survive a bootstrap. Report what you find, including the case where the data in the paper is not sufficient to try.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Chapter 13's diagnosis said a nonlinear model would help this dataset more than better linear algebra would. Chapter 15 takes that seriously — random forests, gradient boosting and kernel methods — and brings the same discipline: a baseline to beat, honest cross-validation, and error bars on every comparison.
```
