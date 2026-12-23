---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Nonlinear Models and Tree Ensembles

```{admonition} 🟠 Working chemist · builds on Chapters 13–14
:class: track-2
The same solubility data and the same split, now with models that can bend.
```

Chapter 13 ended with an uncomfortable result: a random forest on exactly the same nine descriptors cut the cross-validated error by a quarter. Chapter 14 then showed that no amount of care with linear algebra closes that gap. The reason is chemical rather than statistical. Solubility depends on terms that multiply rather than add — a large molecule that is also greasy is far worse than either property suggests on its own — and a straight line cannot represent a product.

This chapter fits models that can: random forests, gradient boosting and kernel methods. It also deals with the thing that makes them dangerous. A flexible model has knobs, and knobs can be turned until the validation score looks good, at which point the validation score has become a training score in disguise. The second half of the chapter is about doing that search honestly, knowing when more data would help more than more tuning, and putting error bars on a comparison so that two models can actually be told apart.

```{code-cell} ipython3
from pathlib import Path
from time import perf_counter
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV,
                                     cross_val_score, cross_validate, learning_curve,
                                     train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.stats import loguniform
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

# Delaney (2004) again, prepared exactly as in Chapters 13 and 14; see data/README.md.
raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
merged = (raw.groupby("inchikey")
             .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
             .reset_index())
merged["mol"] = [Chem.MolFromSmiles(s) for s in merged.smiles]

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in merged.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]          # Chapter 14's tame() step: Ipc and its relatives
X[huge] = np.log1p(X[huge].clip(lower=0))
y = merged.logS.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
folds = KFold(5, shuffle=True, random_state=0)
print(f"{X.shape[1]} descriptors, train {len(X_train)}, test {len(X_test)}")
```

## Trees, forests and boosting

A regression tree splits the data on one descriptor at a time: *is logP above 2.8?* Each split carves the descriptor space into boxes and predicts the mean of each box. One tree is a poor model — it is jagged, and it memorises. The useful thing is what happens when you combine many of them.

A **random forest** grows hundreds of deep trees, each on a bootstrap sample of the compounds and each considering a random subset of descriptors at every split, then averages them. The averaging cancels the individual trees' noise and leaves the structure they agree on. **Gradient boosting** does the opposite: it grows small trees in sequence, each one fitted to the error the previous ones left behind.

```{code-cell} ipython3
models = {
    "Ridge (Chapter 14)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 60))),
    "k-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    "Random forest": RandomForestRegressor(n_estimators=400, random_state=0, n_jobs=1),
    "Gradient boosting": HistGradientBoostingRegressor(random_state=0),
    "SVR (RBF kernel)": make_pipeline(StandardScaler(), SVR(C=10, gamma="scale", epsilon=0.1)),
    "Kernel ridge (RBF)": make_pipeline(StandardScaler(), KernelRidge(alpha=1.0, kernel="rbf",
                                                                     gamma=0.005)),
}
rows = []
for label, estimator in models.items():
    start = perf_counter()
    scores = cross_validate(estimator, X_train, y_train, cv=folds,
                            scoring="neg_root_mean_squared_error", return_train_score=True)
    estimator.fit(X_train, y_train)
    rows.append({"model": label,
                 "CV RMSE": -scores["test_score"].mean(),
                 "CV sd": scores["test_score"].std(),
                 "train RMSE": -scores["train_score"].mean(),
                 "test RMSE": root_mean_squared_error(y_test, estimator.predict(X_test)),
                 "seconds": perf_counter() - start})
comparison = pd.DataFrame(rows).set_index("model").round(3)
print(comparison.to_string())
```

Three things in that table deserve more attention than the ranking.

The gap between the train and CV columns is the model's appetite for memorising. A random forest fits its training data almost perfectly — that is normal and not, by itself, a problem, because the out-of-fold score is what counts. But a model whose train error is near zero and whose CV error is poor is telling you it has learned the compounds rather than the chemistry.

The CV standard deviation is as important as the mean. Boosting, the random forest, ridge and the SVR are separated by 0.04 log units while each varies by 0.04 to 0.08 between folds, so that ranking is not stable, and reporting "model A beat model B" without that number is reporting noise. Kernel ridge is the exception: at 1.09 it is clearly worse than everything else, which says nothing against the method and everything about the `gamma` I guessed for it. Kernel methods are unusable without tuning, and the next section is about doing that honestly.

And the seconds column is a real engineering constraint, not a footnote. A model that takes ten times as long to fit is ten times as expensive to validate properly, and validation is where the time actually goes.

```{admonition} ⚠️ The test column is for reading last
:class: warning
It is printed here because this chapter is about comparing methods, and the comparison is more honest when you can see both. In real work, choose on the cross-validated column, touch the test set once at the end, and report both numbers. Every glance at the test set that influences a choice spends a little of its value.
```

## Hyperparameter search without fooling yourself

Every model above has settings that were guessed. Searching them properly means fitting many models, each evaluated by cross-validation, and never letting the test set near the search.

```{code-cell} ipython3
search = RandomizedSearchCV(
    HistGradientBoostingRegressor(random_state=0),
    {"max_depth": [None, 3, 5, 8],
     "learning_rate": loguniform(0.01, 0.4),
     "max_iter": [150, 300, 600],
     "min_samples_leaf": [5, 10, 20, 40],
     "l2_regularization": loguniform(1e-4, 1.0)},
    n_iter=30, cv=folds, scoring="neg_root_mean_squared_error",
    random_state=0, n_jobs=1)
start = perf_counter()
search.fit(X_train, y_train)
print(f"{len(search.cv_results_['params'])} settings tried in {perf_counter() - start:.0f} s")
print("best settings:", {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in search.best_params_.items()})
print(f"best CV RMSE {-search.best_score_:.3f}  "
      f"(default settings gave {comparison.loc['Gradient boosting', 'CV RMSE']:.3f})")
print(f"test RMSE after tuning {root_mean_squared_error(y_test, search.predict(X_test)):.3f}")
```

```{code-cell} ipython3
tried = pd.DataFrame(search.cv_results_["params"])
tried["CV RMSE"] = -search.cv_results_["mean_test_score"]
tried["fold sd"] = search.cv_results_["std_test_score"]
tried = tried.sort_values("CV RMSE")
print(tried.head(5).round(3).to_string(index=False))
print(f"\nspread across the 30 settings: best {tried['CV RMSE'].min():.3f}, "
      f"worst {tried['CV RMSE'].max():.3f}, median {tried['CV RMSE'].median():.3f}")
print(f"typical fold-to-fold sd for the best setting: {tried['fold sd'].iloc[0]:.3f}")
```

Compare those numbers before you celebrate. Thirty settings span 0.622 to 0.789, the median is 0.653, and the fold-to-fold standard deviation of the winner is 0.039. So the gain from tuning — median to best, about 0.03 — is smaller than the noise in the score being optimised. The winner is a real improvement over the worst settings, which differ by far more than the noise, but the choice *among the top few* is a coin toss, and the second-best setting on this table would be just as defensible. Reporting the search — how many settings, over what ranges, chosen by what score — is part of reporting the model, and it is almost always missing from papers.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Tuning rarely moves a QSAR model as much as the chemistry does. Going from nine hand-picked descriptors to two hundred, or from random splits to scaffold splits, changes the error far more than any learning rate. Spend the effort where the leverage is: the data, the representation, and the split.
```

## Learning curves: more data, or better features?

A learning curve answers a question that no single score can: would another hundred compounds help, or has the model extracted what the features contain?

```{code-cell} ipython3
fractions = np.linspace(0.15, 1.0, 7)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
curves = {}
for label, colour in [("Ridge (Chapter 14)", OCEAN), ("Random forest", CORAL),
                      ("Gradient boosting", SAGE)]:
    sizes, train_scores, validation_scores = learning_curve(
        models[label], X_train, y_train, train_sizes=fractions, cv=folds,
        scoring="neg_root_mean_squared_error", n_jobs=1, random_state=0)
    curves[label] = (sizes, -validation_scores.mean(axis=1), -validation_scores.std(axis=1))
    ax.plot(sizes, -validation_scores.mean(axis=1), color=colour, lw=2, marker="o", label=label)
    ax.fill_between(sizes, -validation_scores.mean(axis=1) - validation_scores.std(axis=1),
                    -validation_scores.mean(axis=1) + validation_scores.std(axis=1),
                    color=colour, alpha=0.15)
ax.set(xlabel="training compounds", ylabel="cross-validated RMSE (log units)",
       title="Learning curves on the solubility data")
ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()

table = pd.DataFrame({label: mean for label, (_, mean, _) in curves.items()},
                     index=[int(n) for n in next(iter(curves.values()))[0]])
table.index.name = "training compounds"
print(table.round(3).to_string())
```

Read the curves from left to right. At 107 compounds the *least* flexible model wins — ridge at 0.855 against 0.896 for the forest and 0.937 for boosting — because there is not yet enough data to support the ensembles' capacity. The lines cross between 300 and 400 compounds, and from there the ensembles pull ahead and stay ahead. That crossing point is a property of this dataset and these features, and Chapter 18 measures it deliberately.

Then read the right-hand end, which is what the curve is usually drawn for. A curve still falling steeply says more compounds would help, and the cheapest improvement is measurement. A curve that has flattened says the features, not the data, are the limit — go back to Module 2 and compute something the model cannot currently see. Here all three are still drifting down over the last two hundred compounds, the ensembles from about 0.70 to 0.65, so more data would help a little; the flattening slope suggests better features would help more.

```{admonition} ⚠️ One descriptor can ruin this plot
:class: warning
Before Chapter 14's `tame` step was applied, the ridge curve on this data read 357, 348, 3.7, 3.0, 4.7, 0.72, 0.71 — the small-sample points were wrong by three orders of magnitude, entirely because of the untransformed `Ipc` column. If a learning curve looks absurd at its left-hand end, suspect your feature matrix before your model.
```

## Comparing models with error bars

```{code-cell} ipython3
repeated = KFold(10, shuffle=True, random_state=1)
head_to_head = {}
for label in ["Ridge (Chapter 14)", "Random forest", "Gradient boosting", "SVR (RBF kernel)"]:
    head_to_head[label] = -cross_val_score(models[label], X_train, y_train, cv=repeated,
                                           scoring="neg_root_mean_squared_error")
scores = pd.DataFrame(head_to_head)
summary = pd.DataFrame({"mean": scores.mean(), "sd across folds": scores.std(),
                        "best fold": scores.min(), "worst fold": scores.max()})
print(summary.round(3).to_string())

difference = scores["Ridge (Chapter 14)"] - scores["Gradient boosting"]
print(f"\nper-fold advantage of boosting over ridge: mean {difference.mean():.3f} log units, "
      f"sd {difference.std():.3f}, positive in {int((difference > 0).sum())}/10 folds")
```

Compare the two models *within* each fold rather than comparing their averages. Paired differences remove the part of the variation that comes from the fold being easy or hard, which is usually larger than the difference between the models — look at the spread of the fold scores, 0.55 to 0.92 for ridge, against the 0.04 that separates the two models' means.

And then read the result honestly. Untuned boosting beats ridge by 0.038 log units on average, with a per-fold standard deviation of 0.074, and it wins in seven folds out of ten. That is a hint, not a finding. The sentence to write is "gradient boosting was slightly better on average, but the difference was within fold-to-fold variation", and then, if the difference matters to you, to tune both models properly and look again — which the next cell does for boosting alone and finds a clearer gap on the test set.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].boxplot([scores[c] for c in scores.columns], tick_labels=[c.split(" (")[0]
                                                                  for c in scores.columns],
                patch_artist=True,
                boxprops=dict(facecolor="#e8eef2", color=PLUM), medianprops=dict(color=CORAL))
axes[0].set(ylabel="RMSE per fold", title="Ten folds, four models")
axes[0].tick_params(axis="x", rotation=20)
axes[1].bar(range(1, 11), difference, color=[SAGE if d > 0 else CORAL for d in difference])
axes[1].axhline(0, color="#10212b", lw=0.9)
axes[1].set(xlabel="fold", ylabel="ridge RMSE − boosting RMSE",
            title="Paired per-fold difference")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
best = HistGradientBoostingRegressor(random_state=0, **search.best_params_).fit(X_train, y_train)
prediction = best.predict(X_test)
error = np.abs(prediction - y_test)
print(f"tuned gradient boosting on the held-out test set:")
print(f"  RMSE {root_mean_squared_error(y_test, prediction):.3f} log units")
print(f"  within 0.5 log units: {np.mean(error < 0.5):.0%};  "
      f"within 1.0: {np.mean(error < 1.0):.0%};  worst miss {error.max():.2f}")
print(f"  Chapter 13's nine-descriptor linear model managed 71% within 1.0 log unit")
```

That is the honest end point of Module 4's modelling: a well-tuned ensemble on two hundred descriptors, measured once on data it has never seen. Chapter 16 asks the question that matters more than any of these numbers — for *which* compounds should anyone believe it?

```{admonition} Summary
:class: tip
- Trees split descriptor space into boxes; forests average many deep trees, boosting adds many shallow ones in sequence. Both capture interactions a linear model cannot.
- Report train, cross-validated and test error together; the train–CV gap shows memorisation, and the CV standard deviation shows whether a ranking means anything.
- Search hyperparameters by cross-validation only, and compare the spread across settings with the fold-to-fold noise before believing the winner.
- Report the search itself: ranges, number of settings, selection score.
- Use learning curves to decide between more data and better features — a flat curve means the features are the limit.
- Compare models by paired per-fold differences, not by their average scores.
```

## Exercises

**★ 1.** Fit a single decision tree with no depth limit and report its train and cross-validated error. Explain the gap in one sentence, then show how `max_depth=4` changes both numbers.

**★ 2.** Re-run the model comparison using only Chapter 13's nine descriptors. Which models lose most, and what does that tell you about where their advantage comes from?

**★★ 3.** Plot the random forest's out-of-bag error against the number of trees from 10 to 1000. Where does it stop improving, and how does that compare with the fitting time?

**★★ 4.** Run the hyperparameter search twice with different `random_state` values for the search itself. How much do the chosen settings and the best score differ? Draw the obvious conclusion about reporting a single best setting.

**★★★ 5.** Build a model that predicts the *absolute error* of the tuned boosting model from the same descriptors. If that model works at all, you have found structure the first model missed; describe what it is and whether it can be fixed by a feature.

**★★★ 6.** Take the paired-difference analysis and repeat it with five different outer `random_state` values for the ten-fold split. Report how often boosting beats ridge, and write the sentence you would put in a paper about which model is better.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Everything in this chapter was validated with random splits, which assume future compounds resemble past ones. Chapter 16 adds an applicability domain so that a model can say "I don't know", and Chapter 19 replaces the random split entirely. Both will make these numbers worse and the model more useful.
```
