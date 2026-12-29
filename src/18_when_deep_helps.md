---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# When Deep Models Help, and When They Do Not

```{admonition} 🟣 Research level · builds on Chapters 15 and 17
:class: track-3
A chapter of measurements and published evidence rather than architectures. The question is not what deep models can do; it is when they are the right thing to reach for.
```

Reading the literature quickly, it is easy to conclude that molecular property prediction was solved by graph neural networks some time around 2019. Reading it carefully — the datasets, the splits, the baselines — gives a more useful picture.

Flexible models win when there is enough data to feed them and enough signal to extract. On a few hundred noisy measurements, which is what most projects have, a gradient-boosted model on descriptors is frequently as good, trains in seconds, and can be explained to a chemist.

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
fig, ax = cs.scheme(9.6, 4.4, 'What actually decides the choice')
cs.box(ax, 50, 80, "how much labelled data, and how noisy?", w=72, h=11, colour=cs.PLUM, wrap=60, fontsize=10.5, bold=True)
cs.arrow(ax, (34, 74), (24, 70), colour=cs.OCEAN)
cs.arrow(ax, (66, 74), (76, 70), colour=cs.CORAL)
cs.box(ax, 22, 62, "a few hundred noisy measurements", w=38, h=13, colour=cs.OCEAN, wrap=34, fontsize=10, bold=True)
cs.box(ax, 78, 62, "tens of thousands of clean ones", w=38, h=13, colour=cs.CORAL, wrap=34, fontsize=10, bold=True)
cs.icon(ax, 12, 42, "chart", size=9, colour=cs.OCEAN, label="boosting on descriptors")
cs.icon(ax, 34, 42, "clock", size=9, colour=cs.OCEAN, label="seconds to fit")
cs.icon(ax, 68, 42, "network", size=9, colour=cs.CORAL, label="graph or pretrained model")
cs.icon(ax, 90, 42, "laptop", size=9, colour=cs.CORAL, label="a GPU and a framework")
cs.tip(ax, 50, 16, "Capacity is not free. It is paid for in data, and the price is set by the noise.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 18.1  The decision is about your data, not about the architecture.')
```

This chapter measures the trade-off directly: how performance depends on dataset size, what label noise does to the comparison, how fingerprints and descriptors fare against each other, and what the published benchmarks actually report. It ends with a checklist that turns all of this into a decision.

```{code-cell} ipython3
from pathlib import Path
from time import perf_counter
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(5)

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
                .agg(smiles=("smiles", "first"), logS=("logS", "median")).reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]

names = [n for n, _ in Descriptors.descList]
descriptors = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                            for m in compounds.mol], columns=names)
descriptors = descriptors.loc[:, np.isfinite(descriptors.to_numpy()).all(axis=0)
                              & (descriptors.std() > 0).to_numpy()]
huge = descriptors.columns[descriptors.abs().max() > 1e6]    # Chapter 14's tame() step
descriptors[huge] = np.log1p(descriptors[huge].clip(lower=0))
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fingerprints = pd.DataFrame(
    np.array([np.array(generator.GetFingerprint(m)) for m in compounds.mol], dtype=float),
    columns=[f"bit_{i}" for i in range(2048)])
y = compounds.logS.to_numpy()
folds = KFold(5, shuffle=True, random_state=0)
print(f"{len(compounds)} compounds, {descriptors.shape[1]} descriptors, "
      f"{fingerprints.shape[1]} fingerprint bits")
```

## Dataset size and the crossover point

A flexible model has more parameters to determine, so it needs more examples before it earns its flexibility.

Below a crossover point, the constrained model wins. Above it, the flexible one does. That crossover is a property of *your* dataset, not a general fact, and it can be measured in a minute: fit both models on increasing subsets and see where the lines swap.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Where the crossover sits, and who is on each side')
import numpy as np
xs = np.linspace(14, 86, 60)
rigid = 74 - 16 * (xs - 14) / 72
flexible = 90 - 48 * (1 - np.exp(-(xs - 14) / 34))
ax.plot(xs, rigid, color=cs.OCEAN, lw=2.5)
ax.plot(xs, flexible, color=cs.CORAL, lw=2.5)
ax.text(88, rigid[-1], "constrained", va="center", fontsize=9.5, color=cs.OCEAN, fontweight="bold")
ax.text(88, flexible[-1], "flexible", va="center", fontsize=9.5, color=cs.CORAL, fontweight="bold")
cross = int(np.argmin(np.abs(rigid - flexible)))
ax.scatter([xs[cross]], [rigid[cross]], s=120, color=cs.PLUM, zorder=5, edgecolors="white")
ax.annotate("", xy=(xs[cross], rigid[cross] - 2), xytext=(xs[cross], 40),
            arrowprops=dict(arrowstyle="-", color=cs.PLUM, lw=1.2, ls="--"))
cs.detail(ax, xs[cross], 36, "the crossover: measure it, do not guess it", colour=cs.PLUM, wrap=60, fontsize=9.5)
ax.text(50, 24, "compounds available  \u2192", ha="center", fontsize=9, color="#7b8a94")
cs._used(ax, 24, 90)
cs.finish(fig, ax, 'Figure 18.2  Capacity is a liability on the left of this point and an asset on the right.')
```


```{code-cell} ipython3
def capacity_curve(X, y, sizes, repeats=4):
    """Cross-validated RMSE for a low-capacity and a high-capacity model at several sizes."""
    rows = []
    for size in sizes:
        for repeat in range(repeats):
            take = np.random.default_rng(repeat).choice(len(y), size, replace=False)
            inner = KFold(4, shuffle=True, random_state=repeat)
            for label, estimator in [
                    ("ridge on descriptors",
                     make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))),
                    ("boosting on descriptors",
                     HistGradientBoostingRegressor(random_state=0, max_iter=300)),
                    ("3-nearest neighbours",
                     make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3)))]:
                score = -cross_val_score(estimator, X.iloc[take], y[take], cv=inner,
                                         scoring="neg_root_mean_squared_error").mean()
                rows.append({"size": size, "model": label, "RMSE": score})
    return pd.DataFrame(rows).groupby(["size", "model"]).RMSE.mean().unstack()

sizes = [60, 120, 250, 500, 1000]
curve = capacity_curve(descriptors, y, sizes)
print(curve.round(3).to_string())
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for column, colour in zip(curve.columns, [OCEAN, CORAL, SAGE]):
    ax.plot(curve.index, curve[column], marker="o", lw=2, color=colour, label=column)
ax.set(xscale="log", xlabel="compounds available", ylabel="cross-validated RMSE (log units)",
       title="Capacity pays off only when there is data to pay for it")
ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

Read where the lines cross.

At 60 compounds, ridge wins clearly: 0.943 against 1.166 for boosting. At 250 they are close, 0.776 against 0.804. By 500 boosting has taken the lead, 0.704 against 0.736, and it keeps pulling away.

Nearest neighbours is worst at every size, even though it is in one sense the most flexible model here: it fits the training data exactly. Flexibility without any structure is not an advantage.

Graph networks sit even further along the capacity axis than boosting: more parameters, no built-in chemical features, more to learn from the data. Everything the crossover says about boosting versus ridge applies to graph networks versus boosting, shifted to the right. That is the single most useful thing to know when deciding whether to reach for one.

## What label noise does to the comparison

Dataset size is only half of it. A flexible model can only exploit structure that is really there, and measurement noise is structure that is not.

The experiment below adds known amounts of noise to the labels and refits both models, so the effect can be read directly instead of argued about.

```{code-cell} ipython3
noise_rows = []
for noise_level in [0.0, 0.25, 0.5, 1.0, 1.5]:
    noisy = y + rng.normal(scale=noise_level, size=len(y))
    for label, estimator in [
            ("ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))),
            ("boosting", HistGradientBoostingRegressor(random_state=0, max_iter=300))]:
        score = -cross_val_score(estimator, descriptors, noisy, cv=folds,
                                 scoring="neg_root_mean_squared_error").mean()
        noise_rows.append({"label noise (sd)": noise_level, "model": label, "RMSE": score})
noise_table = pd.DataFrame(noise_rows).pivot(index="label noise (sd)", columns="model",
                                             values="RMSE")
noise_table["boosting advantage"] = noise_table["ridge"] - noise_table["boosting"]
print(noise_table.round(3).to_string())
```

The advantage shrinks as the labels get noisier, and then it reverses.

At no added noise, boosting leads by 0.050 log units. At 0.25, by 0.040. At 0.50 they are level. At 1.5 the constrained model is 0.21 log units *better*.

The reason is simple: the flexible model has less real structure left to find and more noise available to fit.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'Noise eats the advantage of a flexible model')
for x, level, body, colour in [(20, "clean labels", "real structure to find; capacity pays", cs.SAGE),
                               (50, "half a log unit", "the two models are level", cs.OCEAN),
                               (80, "a log unit or more", "the flexible model fits the noise and loses", cs.CORAL)]:
    cs.box(ax, x, 80, level, w=26, h=12, colour=colour, wrap=24, fontsize=10, bold=True)
    cs.detail(ax, x, 62, body, colour=colour, wrap=28, fontsize=9.5)
cs.tip(ax, 50, 32, "Solubility data gathered across decades carries about half a log unit of disagreement. Assay data is usually worse.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 18.3  Estimate your label noise before paying for model capacity.')
```

Before investing in capacity, estimate the noise in your own labels from repeated measurements. It sets the ceiling that all this machinery is competing for.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Label noise in chemistry is rarely random. It is structured: one laboratory's assay reads systematically high, a compound series was measured under different conditions, a supplier's purity was poor. Structured noise can be learned, which is worse than random noise — the model becomes excellent at predicting which laboratory produced a measurement. Record data provenance as a column and check whether your model is using it.
```

## Descriptor baselines that still win

```{code-cell} ipython3
representations = {
    "descriptors (199)": descriptors,
    "Morgan bits (2048)": fingerprints,
    "both": pd.concat([descriptors, fingerprints], axis=1),
}
rows = []
for label, matrix in representations.items():
    start = perf_counter()
    score = -cross_val_score(HistGradientBoostingRegressor(random_state=0, max_iter=300),
                             matrix, y, cv=folds, scoring="neg_root_mean_squared_error")
    rows.append({"representation": label, "columns": matrix.shape[1],
                 "CV RMSE": score.mean(), "sd": score.std(),
                 "seconds for 5 folds": perf_counter() - start})
print(pd.DataFrame(rows).set_index("representation").round(3).to_string())
```

Descriptors win here, and not narrowly: 0.640 against 1.129 for Morgan bits. Combining the two gives 0.630, a gain of 0.010 for seven times the computing time.

That ordering is chemistry, not statistics. Solubility depends on bulk physical properties — size, polarity, hydrogen bonding — and descriptors measure those directly, while a fingerprint has to reconstruct them from substructure counts.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Match the representation to the property')
cs.box(ax, 27, 86, "bulk physical property", w=44, h=11, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.box(ax, 75, 86, "specific binding interaction", w=44, h=11, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.detail(ax, 27, 72, "solubility, melting point, logP", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 72, "affinity for one protein pocket", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.molecule(ax, 27, 48, "CC(C)Cc1ccc(cc1)C(C)C(=O)O", w=34, h=22)
cs.molecule(ax, 75, 48, "Cc1ccc(cc1)S(=O)(=O)N", w=30, h=22)
cs.box(ax, 27, 26, "descriptors measure it directly", w=40, h=11, colour=cs.OCEAN, wrap=36, fontsize=9.5)
cs.box(ax, 75, 26, "substructure bits often win", w=40, h=11, colour=cs.CORAL, wrap=36, fontsize=9.5)
cs.finish(fig, ax, 'Figure 18.4  Which representation wins is a chemical question, settled by a two-minute test.')
```

For a property driven by one binding interaction, the ordering often reverses. Try both; it takes two minutes.

## What the published comparisons actually measured

Three papers are worth reading in full rather than citing from the abstract.

**MoleculeNet** {cite:p}`wu2018` assembled the benchmark suites that most later papers use, and its own conclusion was carefully hedged: learned representations performed best overall, but struggled under data scarcity and severe class imbalance, and for quantum-mechanical and biophysical datasets the featurisation mattered more than the learning algorithm.

**A direct comparison across eleven datasets** {cite:p}`jiang2021` pitted four descriptor-based models against four graph-based ones. On average, the descriptor-based models were more accurate as well as far cheaper, with graph models ahead on some larger or multi-task datasets. The paper's conclusion — that off-the-shelf descriptor models remain a reasonable default, with better interpretability — is the opposite of the field's informal consensus at the time, which is exactly why it is worth reading.

**Chemprop** {cite:p}`heid2024` is the other side: a well-engineered directed message-passing implementation reporting state-of-the-art results on partition coefficients, reaction barriers, partial charges and spectra. Note what those tasks have in common — large datasets, often computed rather than measured, and properties that depend on local electronic structure, which is where a learned atom-level representation should excel.

Taken together they support a boring but defensible position: the representation should match the property, the model should match the amount of data, and the comparison should be run on your own data rather than inherited from a leaderboard.

```{admonition} ⚠️ Benchmark scores do not transfer
:class: warning
A published RMSE on a benchmark says what a method achieved on that dataset, with that split, tuned by that author. It does not predict what it will do on yours. Reproducing a baseline on your own data is a day's work and replaces a great deal of speculation.
```

## Cost, reproducibility and maintenance

```{code-cell} ipython3
X_train, X_test, y_train, y_test = train_test_split(descriptors, y, test_size=0.2,
                                                    random_state=42)
practical = []
for label, estimator in [
        ("ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))),
        ("boosting", HistGradientBoostingRegressor(random_state=0, max_iter=300))]:
    start = perf_counter()
    estimator.fit(X_train, y_train)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    estimator.predict(X_test)
    practical.append({"model": label, "fit (s)": fit_seconds,
                      "predict 224 compounds (ms)": 1000 * (perf_counter() - start),
                      "test RMSE": root_mean_squared_error(y_test, estimator.predict(X_test))})
print(pd.DataFrame(practical).set_index("model").round(3).to_string())
print("\nA graph network on this dataset would typically need minutes on a CPU for training,")
print("plus a deep-learning framework, a pinned CUDA version and a model file to archive.")
```

The numbers above are small because the models are small: ridge fits in 0.06 seconds, boosting in 1.9.

The costs that actually decide projects are not in that table.

- The day spent installing and pinning a deep-learning stack.
- A trained network that is a binary blob whose behaviour depends on library versions.
- The awkward conversation in two years, when somebody asks why the model predicts what it predicts and nobody who built it still works there.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The costs that are not in the timing table')
cs.box(ax, 50, 86, "accuracy is one column of the comparison", w=66, h=11, colour=cs.PLUM, wrap=60, fontsize=10.5, bold=True)
for x, name, colour in [(16, "install and pin the stack", cs.OCEAN), (38, "archive a binary model", cs.SAGE),
                        (62, "explain a prediction", cs.CORAL), (86, "refit it in two years", cs.PLUM)]:
    cs.icon(ax, x, 62, ["gear", "lock", "person", "clock"][[16, 38, 62, 86].index(x)], size=9, colour=colour, label=name)
cs.tip(ax, 50, 30, "A model a colleague can refit from a CSV and twenty lines of code has an advantage that compounds quietly.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 18.5  Count the dependencies, not only the seconds per fit.')
```


```{code-cell} ipython3
def recommend(n_compounds, label_noise_sd, needs_interpretation, has_gpu,
              property_is_local_electronic=False):
    """A deliberately simple heuristic. Treat it as a conversation starter, not an oracle."""
    reasons = []
    score = 0
    if n_compounds < 500:
        score -= 2; reasons.append("fewer than 500 compounds: not enough to fit a flexible model")
    elif n_compounds > 5000:
        score += 2; reasons.append("more than 5000 compounds: enough to pay for capacity")
    if label_noise_sd > 0.75:
        score -= 1; reasons.append("noisy labels limit what any model can extract")
    if needs_interpretation:
        score -= 1; reasons.append("interpretation required: descriptors explain themselves")
    if property_is_local_electronic:
        score += 1; reasons.append("property depends on local electronic structure")
    if not has_gpu:
        score -= 1; reasons.append("no GPU: training and retraining will be slow")
    verdict = ("start with a graph or pretrained model" if score >= 2 else
               "start with boosting on descriptors and fingerprints" if score >= -1 else
               "start with a regularised linear or boosted descriptor model")
    return verdict, reasons

for situation in [
        dict(n_compounds=180, label_noise_sd=0.9, needs_interpretation=True, has_gpu=False),
        dict(n_compounds=1200, label_noise_sd=0.4, needs_interpretation=False, has_gpu=False),
        dict(n_compounds=40000, label_noise_sd=0.2, needs_interpretation=False, has_gpu=True,
             property_is_local_electronic=True)]:
    verdict, reasons = recommend(**situation)
    print(f"{situation['n_compounds']:>6} compounds -> {verdict}")
    for reason in reasons:
        print(f"         - {reason}")
```

```{admonition} The decision checklist
:class: tip
Before choosing a deep model, answer these in writing:

1. **How many labelled compounds do I have?** Under a few hundred, capacity is a liability.
2. **How noisy are the labels?** Estimate it from repeats; it bounds every model's accuracy.
3. **What does the property depend on?** Bulk physical behaviour favours descriptors; local electronic structure favours learned atom representations; a specific binding mode favours substructure features.
4. **Will the split be random or realistic?** A method's advantage on random splits often disappears on scaffold splits (Chapter 19).
5. **Does anyone need to understand a prediction?** If a chemist must act on it, interpretability is a requirement, not a nicety.
6. **Who maintains this in two years?** Count the dependencies, not just the accuracy.
7. **Have I run the baseline?** Boosting on descriptors, honestly validated, is one afternoon. Do it first, always.
```

```{admonition} Summary
:class: tip
- Model capacity pays off only above a crossover in dataset size that you can measure for your own data in minutes.
- Label noise shrinks the advantage of flexible models; estimate it before investing in capacity.
- Descriptors beat fingerprints for bulk physical properties and often lose for binding-driven ones; combining them is usually not worth the cost.
- The published benchmarks are more equivocal than their reputation: MoleculeNet hedged on data scarcity, a direct eleven-dataset comparison favoured descriptor models on average, and the strongest graph results come from large datasets and electronic-structure-like properties.
- Costs that decide projects are installation, reproducibility and maintenance, not seconds per fit.
- Run the descriptor baseline first. Always.
```

## Exercises

**★ 1.** Reproduce the capacity curve with Morgan fingerprints instead of descriptors. Does the crossover move, and in which direction?

**★ 2.** Estimate the label noise of a dataset you work with by finding repeated measurements. If there are none, say what that implies about the error bars anyone quotes on it.

**★★ 3.** Add a fourth model to the capacity curve — a small multilayer perceptron from `sklearn.neural_network` — and report where it crosses the others. Comment on how its curve compares with boosting's.

**★★ 4.** Take the noise experiment and make the noise structured instead of random: add +0.5 to every compound containing a nitro group. Report how the two models' errors change, and whether either model has "learned" the artefact.

**★★★ 5.** Read the methods section of one of the three cited papers and list every choice that would change the comparison: split type, tuning budget, metric, dataset preprocessing. Write a paragraph on which of those your own comparison would have to match for its conclusion to transfer.

**★★★ 6.** Extend `recommend` into an honest decision tool: have it ask for a measured baseline score and a measured noise estimate, and refuse to recommend anything if those are missing. Argue in three sentences why refusing is the right behaviour.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Every comparison in this chapter used a random split, which is the most flattering possible test for every model in it. Chapter 19 replaces random splits with scaffold, cluster and time splits, hunts for leakage, and shows what honest validation does to the numbers you have been collecting since Chapter 13.
```
