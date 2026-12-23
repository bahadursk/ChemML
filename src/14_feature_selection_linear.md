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

Chapter 13 used nine descriptors chosen by hand. RDKit will compute more than two hundred in a second, and the temptation is obvious: throw them all in and let the model decide. The model will indeed decide, but what it decides is not what people assume. With descriptors that measure nearly the same thing, a linear model's coefficients become unstable, change sign between runs, and stop meaning what their names suggest — while the predictions stay perfectly reasonable. The coefficients lie and the forecast holds, which is the single most misunderstood fact in QSAR.

This chapter makes that failure visible, then fixes it two ways: by penalising coefficients (ridge, LASSO, elastic net) and by selecting features. It ends with the rule that matters more than any method here — selection happens *inside* the validation loop, or the score you report is not a score at all.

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

One of those numbers is not like the others. `Ipc` is an information-content index whose value grows exponentially with molecular size, and in this set it reaches 1.5 x 10^12 — nine orders of magnitude above every other descriptor. Standardise a column like that and one compound gets a z-score near 20 while everything else sits close to zero, and any linear model will spend its capacity on that single molecule. RDKit's own documentation warns about it, and it is the most common unnoticed landmine in a "just compute all the descriptors" pipeline.

The fix is not to delete the column — the quantity is meaningful — but to put it on a scale where it behaves, and to state the rule rather than special-casing one name.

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

Every later chapter that computes the full descriptor set repeats this step. It matters more than it looks: without it, a ridge regression fitted to a couple of hundred of these compounds produces errors in the *hundreds* of log units, and with it the same model behaves — a difference caused entirely by one column.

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

These are not accidents. `MolWt` and `HeavyAtomMolWt` measure the same thing twice; `Chi` indices of different orders are built from the same connectivity; the `fr_` fragment counts overlap by construction. An ordinary least-squares fit on such columns has no way to divide credit between them, and the arithmetic that distributes it is numerically unstable.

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

Three columns in that list are molecular weight under three names, and look what the fit does with them: `MolWt` gets +21.2, `ExactMolWt` gets −18.1, and both carry a standard deviation of about 10 across resamplings of the *same* training set. Coefficients ten times larger than any other, cancelling each other out, and unstable — that is the fingerprint of collinearity. The signs flip outright in only a few per cent of resamplings for those two, but `TPSA`, whose coefficient is genuinely near zero once the size terms are present, flips in a quarter of them. A paper reporting "molecular weight increases solubility by 21 units per standard deviation" from this fit would be reporting an artefact of matrix arithmetic.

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

Penalised regression adds a term to the fitting objective that charges the model for large coefficients. Ridge charges the sum of squares, which shrinks correlated coefficients towards each other instead of letting them explode. LASSO charges the sum of absolute values, which drives some coefficients exactly to zero and so performs selection. Elastic net charges a mixture, and is the sensible default when columns are both numerous and correlated.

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

Read the last column alongside the first. Ordinary least squares uses every descriptor; the penalised models use a fraction of them and predict at least as well. The LASSO's selection is also unstable in the same way the coefficients were — change the resampling and it will keep a slightly different set — so treat "the descriptors LASSO kept" as one plausible subset among many, never as the identified causes.

```{code-cell} ipython3
lasso = candidates["LASSO (α by CV)"]
chosen = pd.Series(lasso[-1].coef_, index=X_train.columns)
chosen = chosen[chosen.abs() > 1e-8].sort_values(key=np.abs, ascending=False)
print(f"LASSO kept {len(chosen)} descriptors; the ten with the largest coefficients:")
print(chosen.head(10).round(3).to_string())
```

## Filter, wrapper and embedded selection

Three families, in increasing order of cost and of danger. A **filter** scores each descriptor against the target on its own and keeps the best — fast, blind to interactions, and prone to keeping ten versions of the same thing. A **wrapper** searches subsets by actually fitting the model (forward selection, backward elimination, recursive elimination) — expensive and very easy to overfit. **Embedded** selection is what LASSO does: the model selects while it fits, which is usually the best value for money.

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

The curve has a minimum, and it is not at the right-hand end: 80 descriptors score 0.751 while all 199 score 0.844, and the standard deviation across folds nearly triples when every column is used. The last columns add variance faster than signal. Where the minimum falls depends on the dataset — here it is 80, elsewhere it may be 8 — so plot this curve for your own data instead of adopting someone else's number. Note also that ridge on all 199 descriptors reached 0.707, better than any of these subsets: shrinking coefficients and discarding columns are alternative ways of spending the same statistical budget.

## Selection inside the cross-validation loop

Here is the mistake, and it is everywhere in the literature. Select descriptors using *all* the data, then cross-validate the model on the same data. The selection has already seen the validation folds, so the score it produces is optimistic — sometimes dramatically.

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

With 199 descriptors, 893 compounds and a strong signal, the leak here is invisible: both procedures give 0.895. Do not take that as permission. The size of the leak grows with the number of candidate descriptors, shrinks with the number of compounds, and explodes when the signal is weak — which is exactly the regime where people reach for feature selection in the first place. The next cell puts those conditions together: a hundred compounds, five hundred descriptors, and no signal at all.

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

There is no signal in that data at all — the target was shuffled, and the columns are random numbers. Selecting twenty columns out of five hundred before validating produces a model that beats predicting the mean, from nothing. Done correctly, the same procedure scores worse than the mean, which is the truth. Any preprocessing step that uses the target — selection, scaling to the target, imputing from it, balancing classes, choosing a transformation — belongs inside the pipeline, not before it.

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
