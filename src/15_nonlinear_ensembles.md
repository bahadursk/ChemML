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

Chapter 13 ended with an uncomfortable result: a random forest on exactly the same nine descriptors cut the cross-validated error by a quarter. Chapter 14 then showed that no amount of care with linear algebra closes that gap.

The reason is chemical, not statistical. A linear model adds its terms up. It can say "greasier is less soluble" and "bigger is less soluble", but it cannot say "a molecule that is both at once is worse than either effect suggests". That is a *product*, and a sum of terms cannot represent one.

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
fig, ax = cs.scheme(9.6, 4.4, 'What a straight line cannot say')
cs.box(ax, 24, 84, "a linear model adds:\neffect of size  +  effect of greasiness", w=42, h=16, colour=cs.OCEAN, wrap=42, fontsize=9.5, bold=True)
cs.box(ax, 74, 84, "chemistry multiplies:\nbig AND greasy is far worse than either alone", w=42, h=16, colour=cs.CORAL, wrap=42, fontsize=9.5, bold=True)
cs.molecule(ax, 16, 48, "CCO", w=16, h=18, label="small, polar: dissolves")
cs.molecule(ax, 46, 48, "CCCCCCCCCCCC", w=22, h=18, label="big, greasy: badly")
cs.molecule(ax, 82, 48, "CC(C)CCCCCCCCCCCCCCCCc1ccc(cc1)c1ccccc1", w=30, h=20, label="big and greasy: hopeless")
cs.tip(ax, 50, 18, "A tree can split on one descriptor and then on another, which is how it represents a product.", w=90)
cs.finish(fig, ax, 'Figure 15.1  Interactions are why a flexible model wins here.')
```

This chapter fits models that can bend: random forests, gradient boosting and kernel methods. It also deals with what makes them dangerous. A flexible model has knobs, and knobs can be turned until the validation score looks good — at which point the validation score has quietly become a training score. The second half of the chapter is about searching honestly, knowing when more data would help more than more tuning, and putting error bars on a comparison so that two models can actually be told apart.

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

A **regression tree** asks one question at a time. *Is logP above 2.8?* If yes, go right and ask another question; if no, go left. Each question cuts the descriptor space in two, and after a few questions you are in a small box containing a handful of compounds. The tree predicts their average.

One tree is a poor model. It is jagged, it changes completely if you remove a few compounds, and with enough questions it simply memorises the training set. The useful thing is what happens when you combine many trees, and there are two opposite ways to do it.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.8, 'Two ways to combine trees')
cs.box(ax, 50, 83, "random forest: many deep trees, grown independently, then averaged", w=76, h=12, colour=cs.OCEAN, wrap=72, fontsize=10, bold=True)
for k in range(5):
    cs.icon(ax, 18 + k * 16, 68, "tree", size=8, colour=cs.OCEAN)
cs.detail(ax, 50, 56, "each sees a different sample and different descriptors; the average cancels their noise", colour=cs.OCEAN, wrap=90, fontsize=9.5)
cs.box(ax, 50, 42, "gradient boosting: many small trees, each fixing what the last ones got wrong", w=76, h=12, colour=cs.CORAL, wrap=72, fontsize=10, bold=True)
for k in range(5):
    cs.icon(ax, 18 + k * 16, 24, "tree", size=5.5 - k * 0.5, colour=cs.CORAL)
    if k < 4:
        cs.arrow(ax, (24 + k * 16, 24), (29 + k * 16, 24), colour=cs.CORAL, width=1.5)
cs.detail(ax, 50, 12, "the sequence matters: each tree is fitted to the error the others left behind", colour=cs.CORAL, wrap=90, fontsize=9.5)
cs.finish(fig, ax, 'Figure 15.2  Forests average away noise; boosting chases what is left.')
```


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

Three columns in that table deserve more attention than the ranking does.

**The train-to-CV gap** measures appetite for memorising. Gradient boosting fits its training data to 0.142 and its held-out folds to 0.651; the random forest, 0.252 against 0.673. Those gaps are normal for an ensemble and not in themselves a problem, because only the out-of-fold number counts. But a model with near-zero training error and poor CV error is telling you it learned the compounds rather than the chemistry.

**The CV standard deviation** matters as much as the mean. Boosting, the forest, ridge and the SVR lie within 0.06 log units of each other, while each varies by 0.04 to 0.09 between folds. That ranking is not stable, and reporting "model A beat model B" without the spread is reporting noise.

Kernel ridge is the exception at 1.088, clearly worse than everything else. That says nothing against the method and everything about the `gamma` value guessed for it. Kernel methods are unusable without tuning.

**The seconds column** is an engineering constraint, not a footnote. The random forest took 60 seconds where boosting took 4. Multiply by every fold of every search, and the slow model is the one you will end up validating less carefully.

```{admonition} ⚠️ The test column is for reading last
:class: warning
It is printed here because this chapter is about comparing methods, and the comparison is more honest when you can see both. In real work, choose on the cross-validated column, touch the test set once at the end, and report both numbers. Every glance at the test set that influences a choice spends a little of its value.
```

## Hyperparameter search without fooling yourself

Every model above had settings that were guessed, and kernel ridge showed what a bad guess costs. Searching properly means fitting many models, each scored by cross-validation, and keeping the test set out of it entirely.

A **random search** samples settings at random from ranges you specify. That sounds lazier than trying every combination, and it is usually better: most settings do not matter much, and a random search spends its budget sampling many values of the ones that do.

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

Compare the numbers before celebrating.

Thirty settings spanned 0.622 to 0.789. The median was 0.653. The fold-to-fold standard deviation of the winner was 0.039.

So the gain from tuning — median to best, about 0.03 — is *smaller than the noise in the score being optimised*. The winner is genuinely better than the worst settings, which differ by far more than the noise. But the choice among the top few is a coin toss: the second entry in that table scored 0.622 as well, with completely different settings.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Tuning: a real gain, and a gain that is noise')
ax.plot([12, 88], [62, 62], color="#b7c0c5", lw=2.5, solid_capstyle="round")
for x, label, colour in [(14, "worst\n0.789", cs.CORAL), (52, "median\n0.653", "#7b8a94"), (84, "best\n0.622", cs.SAGE)]:
    ax.scatter([x], [62], s=130, color=colour, edgecolors="white", zorder=4)
    ax.text(x, 52, label, ha="center", va="top", fontsize=9.5, color=colour)
ax.annotate("", xy=(76, 74), xytext=(88, 74), arrowprops=dict(arrowstyle="<|-|>", color=cs.INK, lw=1.8))
ax.text(82, 78, "fold-to-fold noise", ha="center", fontsize=9, color=cs.INK)
cs.tip(ax, 50, 30, "The distance from median to best is about the size of the noise. The distance from worst to median is not.", w=92, wrap=76)
cs._used(ax, 24, 84)
cs.finish(fig, ax, 'Figure 15.3  Tuning rescues bad settings. It does not reliably separate good ones.')
```

Reporting the search — how many settings, over what ranges, scored how — is part of reporting the model, and it is almost always missing from papers.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Tuning rarely moves a QSAR model as much as the chemistry does. Going from nine hand-picked descriptors to two hundred, or from random splits to scaffold splits, changes the error far more than any learning rate. Spend the effort where the leverage is: the data, the representation, and the split.
```

## Learning curves: more data, or better features?

A single score tells you how good the model is. A **learning curve** tells you what to do next, which is more useful.

You fit the same model on increasing fractions of the training data and plot the cross-validated error against the number of compounds. The shape of the right-hand end answers a question money depends on.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'How to read the end of a learning curve')
import numpy as np
xs = np.linspace(14, 86, 60)
for ys, name, verdict, colour, dy in [(70 - 22 * (xs - 14) / 72, "still falling", "more compounds will help: go and measure", cs.SAGE, 0),
                                      (58 - 14 * (1 - np.exp(-(xs - 14) / 16)), "flattened", "the features are the limit: go back to Module 2", cs.CORAL, 0)]:
    ax.plot(xs, ys + dy, color=colour, lw=2.5)
    ax.text(88, ys[-1] + dy, name, va="center", fontsize=10, color=colour, fontweight="bold")
    cs.detail(ax, 50, 30 + (8 if colour == cs.SAGE else 0), verdict, colour=colour, wrap=60, fontsize=9.5)
ax.annotate("", xy=(12, 78), xytext=(12, 36), arrowprops=dict(arrowstyle="-", color="#b7c0c5", lw=1.4))
ax.text(9, 58, "error", rotation=90, va="center", fontsize=9, color="#7b8a94")
ax.text(50, 20, "training compounds", ha="center", fontsize=9, color="#7b8a94")
cs._used(ax, 14, 84)
cs.finish(fig, ax, 'Figure 15.4  The slope at the right-hand end says whether to buy data or build features.')
```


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

Read these curves from left to right, because the ordering changes.

At 107 compounds the *least* flexible model wins: ridge at 0.855, against 0.896 for the forest and 0.937 for boosting. With so few compounds there is not enough information to support an ensemble's capacity, and the simple model's rigidity is an advantage.

The lines cross between 300 and 400 compounds. From there the ensembles pull ahead and stay ahead, ending at 0.652 for boosting against 0.707 for ridge.

That crossing point is a property of this dataset and these features, not a law. Chapter 18 measures a similar crossing deliberately, for deep models.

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

Compare two models *within* each fold rather than comparing their averages.

The reason is in the table. Ridge scores between 0.55 and 0.93 depending on which fold it is being tested on: a spread of 0.37. The gap between ridge and boosting is 0.04. If you compare averages from separate runs, the fold-to-fold variation swamps the thing you are trying to measure.

Pairing removes it. Both models face the same fold, so the part of the difficulty that comes from the fold itself cancels, and what remains is the difference between the models.

Now read the result honestly.

Untuned boosting beats ridge by 0.038 log units on average. The per-fold standard deviation of that difference is 0.074, twice the difference itself. Boosting wins in seven folds out of ten, loses in three.

That is a hint, not a finding. The sentence to write is: *gradient boosting was slightly better on average, but the difference was within fold-to-fold variation.* If the difference matters to your decision, tune both models properly and look again.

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
