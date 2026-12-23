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

Reading the literature, it is easy to conclude that molecular property prediction was solved by graph neural networks some time around 2019. Reading carefully — the datasets, the splits, the baselines — gives a more useful picture. Flexible models win when there is enough data to feed them and enough signal to extract. On a few hundred noisy measurements, which is what most projects have, a gradient-boosted model on descriptors is frequently as good, trains in seconds and can be explained to a chemist.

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

A flexible model has more parameters to determine, so it needs more examples before it earns its flexibility. Below the crossover, a constrained model wins; above it, the flexible one does. The crossover is a property of your dataset, and it can be measured in a minute.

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

Read where the lines cross. Ridge is the better choice on the smallest sets; boosting overtakes it once there are a few hundred compounds and keeps pulling away. Nearest neighbours, the most flexible model of all in the sense that it fits the data exactly, is the worst at every size here — flexibility without any structure is not an advantage.

Graph networks sit even further along the capacity axis than boosting: more parameters, no built-in chemical features, more to learn from the data. Everything the crossover says about boosting versus ridge applies to graph networks versus boosting, shifted to the right. That is the single most useful thing to know when deciding whether to reach for one.

## What label noise does to the comparison

Dataset size is only half of it. A flexible model can only exploit structure that is really there, and measurement noise is structure that is not.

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

The advantage shrinks as the labels get noisier, and past half a log unit of noise it reverses: at a noise level of 1.5 the constrained model is 0.21 log units *better*. The flexible model has less real structure left to find and more noise available to fit. Solubility measurements collected across decades and laboratories carry something like half a log unit of disagreement, and biological assay data is usually worse. Before investing in model capacity, estimate the noise in your labels; it sets the ceiling that all this machinery is competing for.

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

Descriptors beat fingerprints for this property, and combining them adds little over descriptors alone while costing ten times the computation. That ordering is chemistry, not statistics: solubility depends on bulk physical properties, and descriptors measure those directly, while a fingerprint has to reconstruct them from substructure counts. For a property driven by a specific binding interaction, the ordering often reverses. Try both; it takes two minutes.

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

The numbers above are small because the models are small. The costs that actually decide projects are not in that table: the time to install and pin a deep-learning stack, the fact that a trained network is a binary blob whose behaviour depends on library versions, and the awkward conversation in two years when somebody asks why the model predicts what it predicts. A model that a colleague can refit from a CSV file and twenty lines of code has a maintenance advantage that compounds quietly.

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
