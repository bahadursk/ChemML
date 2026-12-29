---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# ADMET Prediction in Practice and Model Reliability

```{admonition} 🟣 Research level · builds on Chapters 13–16 and 19
:class: track-3
How to attach an honest error bar to a single prediction, and what to do when the compounds arriving stop looking like the ones you trained on.
```

Every chapter so far has reported one number for a whole test set. A project does not consume numbers that way. A chemist asks about *this* compound, on a Tuesday, with a synthesis slot to fill, and an RMSE of 0.55 log units does not answer the question, because the error on any individual prediction may be 0.05 or 2.5 and the summary cannot tell you which. ADMET work — absorption, distribution, metabolism, excretion and toxicity — is where that gap hurts most, because the predictions feed decisions that cost real money and sometimes real safety margin.

This chapter is about reliability per compound. It builds a prediction interval that is calibrated by construction, shows the exact circumstances under which that guarantee evaporates, detects those circumstances without needing new measurements, and ends with the plain-language report a decision maker should actually receive.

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
fig, ax = cs.scheme(9.6, 4.2, 'What a chemist asks, and what a test-set RMSE answers')
cs.box(ax, 27, 80, "what the model reports", w=44, h=11, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.box(ax, 75, 80, "what the chemist needs", w=44, h=11, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.detail(ax, 27, 66, "RMSE 0.55 log units across 224 test compounds", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 66, "how wrong might THIS compound be, today?", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.molecule(ax, 75, 46, "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", w=34, h=22, label="a \u03b2-lactam the model has never seen")
cs.box(ax, 27, 46, "the error on one prediction may be 0.05 or 2.5, and the average cannot say which", w=42, h=16, colour=cs.PLUM, wrap=38, fontsize=9.5, bold=True)
cs.tip(ax, 50, 16, "An average is a property of the test set. A decision is about one compound.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 22.1  Reliability has to be reported per compound, not per test set.')
```

The solubility data from Chapter 13 stands in for an ADMET endpoint throughout: it is measured, openly licensed, and behaves in every relevant way like a real absorption-related property.

```{code-cell} ipython3
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import IPythonConsole
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(22)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

# Delaney (2004); see data/README.md. Prepared exactly as in Chapters 13-16.
raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
print(f"{len(raw)} records, {len(compounds)} unique compounds")
```

## What an ADMET endpoint really measures

Before asking how well a model predicts an endpoint, ask how well the endpoint predicts itself.

Aqueous solubility, metabolic stability, permeability and plasma protein binding are all measured by assays with their own spread. Two laboratories measuring the same compound do not return the same value.

A model that reproduces one laboratory's number to within less than that spread has not learned chemistry. It has learned that laboratory's noise.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The floor nobody can go below')
cs.box(ax, 50, 80, "the same compound, measured twice", w=62, h=11, colour=cs.PLUM, wrap=56, fontsize=10.5, bold=True)
cs.molecule(ax, 24, 62, "CC(=O)Oc1ccccc1C(=O)O", w=26, h=22, label="laboratory A")
cs.molecule(ax, 60, 62, "CC(=O)Oc1ccccc1C(=O)O", w=26, h=22, label="laboratory B")
cs.chip(ax, 88, 62, "typically 0.5 apart", colour=cs.CORAL)
cs.box(ax, 50, 34, "a model reporting RMSE below that spread is reporting an artefact", w=78, h=13, colour=cs.CORAL, wrap=70, fontsize=10, bold=True)
cs.tip(ax, 50, 14, "Write the assay's reproducibility in the model card, next to the RMSE.", w=90, wrap=82)
cs.finish(fig, ax, 'Figure 22.2  Measure the endpoint against itself before measuring the model.')
```


The size of the effect is not small. A careful audit of independent $K_i$ measurements in ChEMBL — after removing the 90 % of apparent duplicate pairs that turn out to be the same measurement cited twice — put the mean absolute difference between independent determinations at 0.44 log units, with a standard deviation of 0.54, and concluded that the highest $R^2$ achievable on a large, heterogeneous activity set is about 0.81 {cite:p}`kramer2012`. Any model reporting more than that on such data is reporting an artefact.

Our own dataset carries a smaller version of the same evidence, because eleven compounds were measured twice before we merged them.

```{code-cell} ipython3
dups = (raw.groupby("inchikey").logS.agg(["count", "min", "max", "std"])
           .query("count > 1").assign(spread=lambda d: d["max"] - d["min"]))
print(f"{len(dups)} compounds measured more than once "
      f"({len(raw) - len(compounds)} redundant records)")
print(f"spread between repeats: median {dups.spread.median():.2f}, "
      f"mean {dups.spread.mean():.2f}, max {dups.spread.max():.2f} log units")

sigma = float(dups.spread.mean() / 1.128)      # mean |difference| of two draws = 1.128 sigma
var_y = float(compounds.logS.var())
print(f"\nvariance of the property itself: {var_y:.2f} (log units squared)")
print(f"implied single-measurement sd {sigma:.2f} log units")
print(f"ceiling on R2 from this estimate: {1 - sigma**2 / var_y:.3f}")
print(f"floor on RMSE from this estimate: {sigma:.2f} log units")
```

Take that arithmetic as a demonstration of the method rather than as an answer. Eleven pairs cannot pin a standard deviation down, nine of the eleven agree to within 0.1 log units, and — more important — these repeats come from a single curated compilation, so two records of the same compound are often two citations of one experiment rather than two independent determinations. What this calculation really measures is the compilation's internal consistency, and 0.13 log units is accordingly a floor on the floor. The published cross-laboratory estimate of 0.54 log units is the number to put in a model card for an endpoint like this {cite:p}`kramer2012`, and with a property variance of 4.39 it implies a ceiling on $R^2$ of about 0.93 and a floor on RMSE of about 0.54.

That is a sobering comparison, because our tuned model in Chapter 15 reached 0.55. On this endpoint, with this much data, the model is already at the noise floor of what heterogeneous literature data can support — and a paper reporting 0.25 on a comparable solubility set is reporting either an unusually clean single-laboratory dataset or a leak.

```{admonition} Ask this first
:class: note
For every endpoint you model, find or estimate the assay's reproducibility and write it in the model card next to the RMSE. It tells your reader which part of the remaining error is yours to fix and which part belongs to the laboratory.
```

## A prediction interval that is calibrated by construction

The ordinary way to attach an error bar is to quote the test RMSE and multiply by two. That is a statement about the average compound, not about yours, and it is right on average only if the errors happen to be normally distributed with constant variance, which chemical data never are.

Split conformal prediction does something narrower and far more dependable.

1. Hold out a **calibration** set that the model never sees during fitting.
2. Record the absolute error the model makes on every calibration compound.
3. For a new compound, take the 90th percentile of those errors and add and subtract it from the prediction.

Under one assumption — that the new compound is **exchangeable** with the calibration compounds, meaning drawn from the same pool — the interval contains the true value at least 90 % of the time. No distributional assumption, no asymptotics, and it wraps around any model you like {cite:p}`cortesciriano2019`.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Split conformal prediction in three steps')
for x, step, body, colour in [(18, "1. fit", "the model learns from one slice", cs.OCEAN),
                              (50, "2. calibrate", "record the errors on a slice it never saw", cs.SAGE),
                              (82, "3. predict", "add the 90th percentile error as the interval", cs.CORAL)]:
    cs.box(ax, x, 80, step, w=26, h=11, colour=colour, fontsize=10.5, bold=True)
    cs.detail(ax, x, 62, body, colour=colour, wrap=28, fontsize=9.5)
cs.arrow(ax, (33, 80), (37, 80), colour="#9aa7ad")
cs.arrow(ax, (65, 80), (69, 80), colour="#9aa7ad")
cs.box(ax, 50, 40, "the coverage is guaranteed by construction, even if the model is poor \u2014 the interval just gets wider", w=84, h=14, colour=cs.PLUM, wrap=76, fontsize=10, bold=True)
cs.tip(ax, 50, 14, "On this model a 90 % interval costs \u00b11.19 log units: the honest price of the accuracy we have.", w=92, wrap=86)
cs.finish(fig, ax, 'Figure 22.3  Three steps, one assumption, and a guarantee that does not depend on the model.')
```


```{code-cell} ipython3
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]          # Chapter 14's tame() step
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()

X_pool, X_test, y_pool, y_test, pool_rows, test_rows = train_test_split(
    X, y, compounds.index, test_size=0.2, random_state=42)        # same split as Ch 13-16
X_fit, X_cal, y_fit, y_cal = train_test_split(X_pool, y_pool, test_size=0.25, random_state=7)

model = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                      min_samples_leaf=10, random_state=0)
model.fit(X_fit, y_fit)
res_cal = np.abs(y_cal - model.predict(X_cal))
print(f"fit {len(X_fit)}, calibrate {len(X_cal)}, test {len(X_test)}")
print(f"test RMSE {root_mean_squared_error(y_test, model.predict(X_test)):.3f} log units")
```

The quantile has to be taken with a small correction. With $n$ calibration points the interval uses the $\lceil (n+1)(1-\alpha) \rceil$-th smallest residual rather than the plain empirical quantile; the extra point accounts for the new compound itself, and without it the coverage comes out slightly low.

```{code-cell} ipython3
def conformal_q(residuals, alpha):
    n = len(residuals)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(residuals)[k - 1])

pred_test = model.predict(X_test)
rows = []
for alpha in (0.50, 0.20, 0.10, 0.05):
    q = conformal_q(res_cal, alpha)
    inside = np.abs(y_test - pred_test) <= q
    rows.append({"nominal": f"{1 - alpha:.0%}", "half-width": q,
                 "width": 2 * q, "empirical coverage": inside.mean()})
print(pd.DataFrame(rows).to_string(index=False,
      formatters={"half-width": "{:.2f}".format, "width": "{:.2f}".format,
                  "empirical coverage": "{:.1%}".format}))
```

Read the middle columns before the last one. A 90 % interval on this model is ±1.19 log units — nearly two and a half log units wide. That is the honest price of the accuracy we have, and it is the number a chemist needs, not the 0.61 RMSE, because a compound predicted at −4.0 could plausibly be anywhere from −5.2 to −2.8, which spans "formulate it" and "forget it".

The empirical coverage lands at or slightly above the nominal level at every setting — 54.9 % against 50 %, 92.9 % against 90 %. That direction is expected and is part of the construction: the guarantee is a lower bound, because the corrected quantile deliberately rounds up. It is not approximately true, it is true by construction, and it would still be true if the model were terrible — the intervals would simply be wider.

## Intervals that vary with the compound

One interval width for every compound wastes information. The model is far more certain about an easy aliphatic alcohol than about a polyhalogenated aromatic that resembles nothing in the training set, and a fixed width is too wide for the first and too narrow for the second. Normalised conformal prediction fixes this by scaling the nonconformity score by a per-compound difficulty estimate $\sigma_i$:

$$ s_i = \frac{|y_i - \hat{y}_i|}{\sigma_i + \beta} $$

and the interval becomes $\hat{y} \pm q(\sigma + \beta)$. Any difficulty estimate works, and the guarantee survives whatever you choose — a bad $\sigma$ costs efficiency, not validity. The disagreement among the trees of a random forest is a convenient one, and it needs no extra model.

```{code-cell} ipython3
forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                               random_state=0, n_jobs=1).fit(X_fit, y_fit)

def spread(est, Xq):
    per_tree = np.stack([t.predict(np.asarray(Xq)) for t in est.estimators_])
    return per_tree.mean(axis=0), per_tree.std(axis=0)

pred_cal_f, sd_cal = spread(forest, X_cal)
pred_test_f, sd_test = spread(forest, X_test)
beta = float(np.median(sd_cal))                       # keeps the scores finite and stable
s_cal = np.abs(y_cal - pred_cal_f) / (sd_cal + beta)

alpha = 0.10
q_norm = conformal_q(s_cal, alpha)
half_norm = q_norm * (sd_test + beta)
q_plain = conformal_q(np.abs(y_cal - pred_cal_f), alpha)

print(f"forest test RMSE {root_mean_squared_error(y_test, pred_test_f):.3f}")
print(f"fixed-width 90% interval:      +/- {q_plain:.2f}, coverage "
      f"{(np.abs(y_test - pred_test_f) <= q_plain).mean():.1%}")
print(f"normalised 90% interval: median +/- {np.median(half_norm):.2f} "
      f"(range {half_norm.min():.2f}-{half_norm.max():.2f}), coverage "
      f"{(np.abs(y_test - pred_test_f) <= half_norm).mean():.1%}")
```

Both intervals cover at or above the advertised rate. The normalised one has a median half-width of 1.14 against the fixed 1.19, but it ranges from 0.78 to 1.69 — a factor of two between the compounds it trusts and the ones it does not. Whether that redistribution is an improvement depends on something the overall coverage cannot show: whether the widths went to the right compounds. The test for that is *conditional* coverage — split the test set by predicted difficulty and check each group separately.

```{code-cell} ipython3
bands = pd.qcut(sd_test, 4, labels=["easiest", "easy", "hard", "hardest"])
err = np.abs(y_test - pred_test_f)
table = pd.DataFrame({"band": bands, "err": err, "half_norm": half_norm}).groupby(
    "band", observed=True).apply(lambda g: pd.Series({
        "n": len(g),
        "mean |error|": g.err.mean(),
        "fixed coverage": (g.err <= q_plain).mean(),
        "normalised coverage": (g.err <= g.half_norm).mean(),
        "normalised half-width": g.half_norm.mean()}), include_groups=False)
print(table.to_string(formatters={"n": "{:.0f}".format, "mean |error|": "{:.2f}".format,
      "fixed coverage": "{:.0%}".format, "normalised coverage": "{:.0%}".format,
      "normalised half-width": "{:.2f}".format}))
```

This is the result that justifies the extra work, though more modestly than the textbook promise. The fixed-width interval covers 100 % of the easiest quartile and 84 % of the hardest: it is systematically too generous where the model is good and too confident exactly where it is not, which is the failure mode that costs a project money. The normalised interval delivers 98 %, 98 %, 96 % and 91 % — still sloping, because no finite-sample method guarantees conditional coverage, but the hardest quartile has gained seven points, and it has gained them by taking half-widths of 1.39 where the easiest quartile gets 0.94. The forest's tree-to-tree disagreement is clearly tracking something real: mean absolute error doubles from 0.31 to 0.63 across the quartiles it defines, and it ordered them without ever seeing a measurement.

```{code-cell} ipython3
order = np.argsort(pred_test_f)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (half, label, colour) in zip(axes, [
        (np.full_like(pred_test_f, q_plain), "fixed width", OCEAN),
        (half_norm, "normalised width", PLUM)]):
    ax.fill_between(pred_test_f[order], (pred_test_f - half)[order],
                    (pred_test_f + half)[order], color=colour, alpha=0.18,
                    label="90% interval")
    covered = err <= half
    ax.scatter(pred_test_f[covered], y_test[covered], s=14, color=colour, alpha=0.7,
               label="covered")
    ax.scatter(pred_test_f[~covered], y_test[~covered], s=26, color=CORAL,
               marker="x", label=f"missed ({(~covered).sum()})")
    ax.plot([-11, 2], [-11, 2], color="0.4", lw=0.8, zorder=0)
    ax.set(xlabel="predicted log S", title=label)
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("measured log S")
fig.suptitle("90% conformal intervals, fixed against normalised", y=0.99)
fig.tight_layout()
```

The left panel's band is a constant ribbon; the right panel's pinches and flares, and misses nine compounds where the fixed-width band misses thirteen. Notice that the flaring is jagged rather than smooth: the width is a property of the individual compound, not of the predicted value, so two compounds predicted at −4 can receive quite different intervals. That is the behaviour you want, and it is exactly what a single RMSE cannot express.

## When the guarantee stops holding

Exchangeability is one assumption, but it is a strong one, and in drug discovery it is routinely false.

A project moves into a new series. A vendor library arrives with a different size distribution. A medicinal chemistry campaign grows molecular weight by fifty daltons a month.

The conformal guarantee says nothing at all about compounds drawn from a different pool, and it is worth watching the failure rather than taking it on trust.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'What a size shift does to a guaranteed interval')
cs.box(ax, 27, 80, "the pool it was calibrated on", w=44, h=11, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.box(ax, 75, 80, "the compounds that actually arrived", w=44, h=11, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.molecule(ax, 27, 60, "CCCc1ccccc1O", w=26, h=22, label="light: RMSE 0.46, coverage 95 %")
cs.molecule(ax, 75, 60, "CC(C)CCCCCCOC(=O)c1ccc(cc1)-c1ccc(Cl)cc1", w=38, h=22, label="heavy: RMSE 1.69, coverage 44 %")
cs.box(ax, 50, 32, "and the misses are almost all in one direction: 1.17 log units too optimistic", w=84, h=13, colour=cs.PLUM, wrap=76, fontsize=10, bold=True)
cs.tip(ax, 50, 12, "An interval advertised as missing one in ten missed more than half. Nothing errored.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 22.4  Conformal intervals are calibrated for one pool and silently wrong for another.')
```


The experiment is a deliberate covariate shift: train and calibrate on the lighter half of the dataset, then test on compounds the model was never meant to see.

```{code-cell} ipython3
mw = X.MolWt.to_numpy()
cut = float(np.median(mw))
light = np.flatnonzero(mw <= cut)
heavy = np.flatnonzero(mw > cut)
l_fit, l_rest = train_test_split(light, test_size=0.4, random_state=5)
l_cal, l_test = train_test_split(l_rest, test_size=0.5, random_state=5)
h_test = rng.choice(heavy, size=len(l_test), replace=False)

shift_model = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                            min_samples_leaf=10, random_state=0)
shift_model.fit(X.iloc[l_fit], y[l_fit])
q_shift = conformal_q(np.abs(y[l_cal] - shift_model.predict(X.iloc[l_cal])), 0.10)

print(f"trained on MolWt <= {cut:.0f} ({len(l_fit)} compounds), "
      f"calibrated on {len(l_cal)}")
print(f"90% half-width from calibration: +/- {q_shift:.2f}\n")
for label, idx in [("in-distribution (light)", l_test), ("shifted (heavy)", h_test)]:
    p = shift_model.predict(X.iloc[idx])
    e = np.abs(y[idx] - p)
    print(f"{label:<26} n={len(idx):>3}  RMSE {root_mean_squared_error(y[idx], p):.3f}  "
          f"bias {np.mean(p - y[idx]):+.3f}  coverage {(e <= q_shift).mean():.1%}")
```

The light test set behaves: RMSE 0.457 and 94.6 % coverage, comfortably above the promised 90 %. The heavy set does not. RMSE nearly quadruples to 1.693, the predictions are biased upward by 1.17 log units — the model systematically says heavy compounds are more soluble than they are, because it never saw how far solubility keeps falling — and coverage collapses to 43.8 %. More than half the predictions fall outside an interval advertised as missing one in ten, and the misses are almost all in the same, optimistic direction.

```{admonition} ⚠️ What conformal prediction does not do
:class: warning
Conformal intervals are calibrated for the population you calibrated on, and silently wrong for any other. They are not a substitute for an applicability domain; they are the thing an applicability domain protects. Every deployed model needs both: intervals to quantify uncertainty inside the domain, and a domain check to decide whether the intervals apply at all.
```

## Detecting the shift without the answers

In the experiment above we could see the failure because we had the measurements. In deployment you do not — the whole point of the model is that nobody has measured these compounds. So the detector must work on structures alone.

Chapter 16 built three domain measures; the useful one here is similarity to the training set, because unlike leverage it is computed on fingerprints and needs no descriptor covariance, and unlike ensemble disagreement it reacts to novelty rather than difficulty.

```{code-cell} ipython3
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in compounds.mol]

def nearest_similarity(query_idx, reference_idx):
    ref = [fps[i] for i in reference_idx]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], ref))
                     for i in query_idx])

sim_light = nearest_similarity(l_test, l_fit)
sim_heavy = nearest_similarity(h_test, l_fit)
print(f"nearest-training Tanimoto, light test: median {np.median(sim_light):.2f}")
print(f"nearest-training Tanimoto, heavy test: median {np.median(sim_heavy):.2f}")
print(f"fraction below 0.35 — light {np.mean(sim_light < 0.35):.0%}, "
      f"heavy {np.mean(sim_heavy < 0.35):.0%}")
```

The signal is unambiguous: the median nearest-training similarity falls from 0.53 to 0.31, and the fraction of compounds below a 0.35 threshold goes from 9 % to 56 %. A six-fold change in flag rate is an alarm a monitoring job can act on, and it required nothing but SMILES strings.

It is worth noticing *why* a fingerprint measure caught a shift that was constructed in descriptor space. Larger molecules contain more distinct Morgan environments, so a heavier compound is less similar to a light training set almost automatically. The agreement here is real but partly a coincidence of how this particular shift was built, and the general lesson is the cautious one: a domain measure detects the kinds of novelty it is built to see, so a deployed model should carry more than one. The complementary check works in descriptor space directly.

```{code-cell} ipython3
from scipy.stats import ks_2samp

watch = ["MolWt", "MolLogP", "TPSA", "NumRotatableBonds", "FractionCSP3", "RingCount"]
ref = X.iloc[l_fit]
drift = pd.DataFrame({
    "training mean": ref[watch].mean(),
    "light mean": X.iloc[l_test][watch].mean(),
    "heavy mean": X.iloc[h_test][watch].mean(),
    "KS light": [ks_2samp(ref[c], X.iloc[l_test][c]).statistic for c in watch],
    "KS heavy": [ks_2samp(ref[c], X.iloc[h_test][c]).statistic for c in watch]})
print(drift.to_string(formatters={c: "{:.2f}".format for c in drift.columns}))
```

The Kolmogorov–Smirnov statistic is the largest gap between two cumulative distributions. It assumes nothing about their shape, which makes it blunt but trustworthy. Against the light test set every statistic sits around 0.02–0.10, which is what "no drift" looks like. Against the heavy set molecular weight reaches 1.00 — by construction the two distributions do not overlap at all — while ring count hits 0.50, logP 0.49 and polar surface area 0.45. A monitoring job that computed this table nightly and alerted on any statistic above, say, 0.3 would have caught this shift on the day the first batch arrived, using no measurements whatsoever.

## Watching a model decay

Real drift is not a step change; it is a slow slide, and the question is how early it can be seen. The stream below is the dataset re-ordered so that compounds arrive in increasing molecular weight, which imitates a campaign growing its molecules — the most common drift in medicinal chemistry, and the one every project eventually causes.

```{code-cell} ipython3
stream = np.argsort(mw)
stream = stream[~np.isin(stream, l_fit)]              # the model has already seen these
batches = np.array_split(stream, 10)
monitor = []
for k, batch in enumerate(batches, 1):
    p = shift_model.predict(X.iloc[batch])
    monitor.append({
        "batch": k,
        "mean MolWt": X.iloc[batch].MolWt.mean(),
        "KS MolWt": ks_2samp(ref.MolWt, X.iloc[batch].MolWt).statistic,
        "KS prediction": ks_2samp(shift_model.predict(ref), p).statistic,
        "median sim": float(np.median(nearest_similarity(batch, l_fit))),
        "coverage": float(np.mean(np.abs(y[batch] - p) <= q_shift)),
        "RMSE": root_mean_squared_error(y[batch], p)})
monitor = pd.DataFrame(monitor)
print(monitor.to_string(index=False, formatters={
    "batch": "{:.0f}".format, "mean MolWt": "{:.0f}".format, "KS MolWt": "{:.2f}".format,
    "KS prediction": "{:.2f}".format, "median sim": "{:.2f}".format,
    "coverage": "{:.0%}".format, "RMSE": "{:.2f}".format}))
```

The last two columns are the ones you cannot have in deployment, and they decay exactly as expected: RMSE rises from 0.40 in the lightest batch to 2.71 in the heaviest, and coverage of the stated 90 % interval falls from 95 % to 12 %. The first three columns are free. The interesting question is how well the free ones predict the expensive ones, and the answer is mixed in an instructive way.

The KS statistic on molecular weight fails twice. It reads 0.66 in batch 1 — a loud alarm on a batch where the model is performing *better* than it does on its own training distribution (RMSE 0.40, coverage 95 %) — because those compounds are lighter than anything in training, and extrapolating towards smaller, simpler molecules turns out to be easy. Then it saturates at 1.00 from batch 4 onwards and cannot distinguish a mild problem from a catastrophic one. A one-sided distance applied to a quantity with a direction is a bad alarm: it fires on benign shifts and goes flat just when the severity starts mattering.

Nearest-training similarity behaves far better. It declines almost monotonically, 0.50 → 0.21, it does *not* flag batch 1 as unusual, and its drop tracks the RMSE rise closely. The KS statistic on the predicted values is intermediate: it also misfires at batch 1, but it keeps climbing (0.39 → 0.52) where molecular weight has saturated, because the model's output distribution keeps moving even after its input distribution has left the training range entirely.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(monitor.batch, monitor["KS MolWt"], "o-", color=OCEAN, label="KS on MolWt (free)")
ax.plot(monitor.batch, monitor["KS prediction"], "s-", color=SAGE,
        label="KS on predictions (free)")
ax.plot(monitor.batch, 1 - monitor["median sim"], "v-", color="0.35",
        label="1 - median similarity to training (free)")
ax.plot(monitor.batch, 1 - monitor.coverage, "^--", color=CORAL,
        label="miss rate of 90% interval (needs labels)")
ax.axhline(0.10, color=CORAL, lw=0.8, ls=":")
ax.axhline(0.30, color="0.5", lw=0.8, ls=":")
ax.annotate("nominal miss rate", (0.6, 0.12), color=CORAL, fontsize=8)
ax.annotate("alert threshold", (0.6, 0.32), color="0.4", fontsize=8)
ax2 = ax.twinx()
ax2.plot(monitor.batch, monitor.RMSE, "d-", color=PLUM, label="RMSE (needs labels)")
ax2.set_ylabel("RMSE / log units", color=PLUM)
ax.set(xlabel="batch (compounds arriving in order of increasing size)",
       ylabel="statistic", title="Label-free drift signals against the decay they predict")
ax.legend(fontsize=8, loc="upper left")
ax2.legend(fontsize=8, loc="lower right")
fig.tight_layout()
```

The solid lines are what a monitoring dashboard can show you today; the dashed and diamond lines are what you will learn in six months when the assay results come back. The grey line — the complement of median similarity — is the one that rises smoothly alongside them, and it is the signal to put on the dashboard. The molecular-weight line is the cautionary one: high at batch 1, where nothing is wrong, and pinned at its maximum from batch 4 onwards, where things get steadily worse.

The cost of ignoring all of them is quantifiable. Acting on batches 6 to 10 as though the model's stated 90 % interval applied would have meant that roughly two predictions in three fell outside an interval advertised as missing one in ten, with the bias all in the optimistic direction — which in a solubility context means pushing a series of insoluble compounds forward and discovering it in the formulation group.

## Saying it in a sentence a decision maker can use

None of the above reaches a project unless it is said plainly. A prediction handed over as `-4.73` invites false precision; the same prediction handed over with its interval, its domain verdict and its nearest measured analogues invites a conversation. The function below is deliberately boring: it produces a paragraph, not a dashboard.

```{code-cell} ipython3
full = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                     min_samples_leaf=10, random_state=0).fit(X_fit, y_fit)
full_forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                    random_state=0, n_jobs=1).fit(X_fit, y_fit)
fit_rows = np.asarray(X_fit.index)
fit_fps = [fps[i] for i in fit_rows]
cal_pred, cal_sd = spread(full_forest, X_cal)
beta_full = float(np.median(cal_sd))
q_full = conformal_q(np.abs(y_cal - cal_pred) / (cal_sd + beta_full), 0.10)

def assess(smiles, n_analogues=3):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"{smiles}: not a parsable structure."
    desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(mol).values()))],
                        columns=names)[X.columns]
    desc[huge] = np.log1p(desc[huge].clip(lower=0))
    point = float(full.predict(desc)[0])
    _, sd = spread(full_forest, desc)
    half = float(q_full * (sd[0] + beta_full))
    fp = gen.GetFingerprint(mol)
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, fit_fps))
    near = np.argsort(sims)[::-1][:n_analogues]
    verdict = ("inside the domain" if sims.max() >= 0.5 else
               "at the edge of the domain" if sims.max() >= 0.35 else
               "outside the domain — treat the number as a guess")
    lines = [f"{smiles}",
             f"  predicted log S {point:+.2f}  (90% interval {point - half:+.2f} "
             f"to {point + half:+.2f}, width {2 * half:.2f} log units)",
             f"  nearest training compound Tanimoto {sims.max():.2f} — {verdict}",
             "  closest measured analogues:"]
    for j in near:
        row = compounds.loc[fit_rows[j]]
        lines.append(f"    {sims[j]:.2f}  {row['name'][:34]:<34} measured {row.logS:+.2f}")
    if 2 * half > 2.5:
        lines.append("  the interval spans more than two log units: this prediction "
                     "ranks compounds, it does not size a formulation.")
    return "\n".join(lines)

for smi in ["OC(=O)c1ccccc1O",                                     # salicylic acid
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                        # ibuprofen
            "Cc1ccc(cc1)-c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",  # celecoxib
            "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"]:       # penicillin G
    print(assess(smi), "\n")
```

Four compounds, four different answers. Salicylic acid sits at the edge of the domain and, revealingly, its three nearest analogues in the training split measure −3.12, −1.66 and 0.00: the model is interpolating across a three-log-unit range of neighbours, which is precisely why its interval is 2.3 units wide. Ibuprofen has a genuine structural analogue in isobutylbenzene and gets the narrowest interval of the four. Celecoxib's nearest neighbour is a tosylamide measuring −1.74 while the prediction is −4.65 — the model is extrapolating well beyond any neighbour it can point to, and the report says so twice, through the domain verdict and through the width. Penicillin G is the one that matters most: a β-lactam is unlike anything in this training set, the nearest neighbour similarity of 0.26 says so plainly, and a reader handed only "−3.18" would have no way to know.

Notice what the analogue list does that no statistic can. For celecoxib it exposes a specific contradiction — the prediction disagrees with every compound the model could have learned from — and a chemist reading that list will reject the number for the right reason, in seconds, without knowing anything about conformal prediction.

Three rules make reports like this useful rather than decorative.

1. **State the interval before the point estimate** when the interval is wide. The width is the finding.
2. **Give the analogues.** A chemist can evaluate "this resembles ibuprofen, and ibuprofen measures −3.9" in a way they can never evaluate a model's internals.
3. **Say what the number is fit for.** Ranking a hundred compounds is a different job from choosing a dose, and the same model is often adequate for the first and useless for the second.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'What to hand over for one compound')
cs.box(ax, 50, 80, "predicted log S \u22124.73", w=54, h=11, colour=cs.PLUM, fontsize=10.5, bold=True)
for x, name, body, colour, ic in [(18, "the interval", "90 %: \u22125.9 to \u22123.6", cs.OCEAN, "chart"),
                                  (50, "the domain verdict", "nearest training Tanimoto 0.26: outside", cs.CORAL, "warning"),
                                  (82, "the analogues", "three measured compounds and their values", cs.SAGE, "database")]:
    cs.box(ax, x, 64, name, w=28, h=12, colour=colour, wrap=26, fontsize=10, bold=True)
    cs.icon(ax, x, 48, ic, size=7, colour=colour)
    cs.detail(ax, x, 34, body, colour=colour, wrap=30, fontsize=9)
cs.tip(ax, 50, 12, "A bare number invites a decision the model cannot support.", w=90, wrap=80)
cs.finish(fig, ax, 'Figure 22.5  The four things that travel together, or the number should not travel at all.')
```


```{admonition} Summary
:class: tip
- Find the assay's reproducibility first. It sets a floor on achievable RMSE — about 0.54 log units for heterogeneous literature solubility and affinity data — and a model below that floor has learned noise.
- Split conformal prediction turns any model into an interval whose coverage is guaranteed by construction, at the cost of a held-out calibration set. Here 90 % coverage costs ±1.19 log units.
- Normalising the nonconformity score by ensemble disagreement redistributes the width: conditional coverage across easy-to-hard quartiles went from 100 %/84 % to 98 %/91 %, bought with half-widths of 0.94 against 1.39.
- The guarantee holds only under exchangeability. Under a deliberate size shift, 90 % coverage fell to 44 % with a 1.17 log unit optimistic bias.
- Shift in the inputs is detectable with no measurements at all, and it leads performance decay — but choose the statistic carefully. Nearest-training similarity tracked the decay; a KS distance on molecular weight fired on a benign batch and then saturated.
- Report an interval, a domain verdict, nearest measured analogues and the intended use. A bare number invites a decision the model cannot support.
```

## Exercises

**★ 1.** Recompute the conformal intervals with a calibration set of 50 compounds instead of the chapter's 224. How much does the 90 % half-width move between three different random calibration splits, and what does that say about how large a calibration set needs to be?

**★ 2.** Build the drift table for a stream ordered by `MolLogP` instead of `MolWt`. Which watched descriptors raise the alarm, and does the RMSE decay as sharply?

**★★ 3.** Use the number of aromatic rings as the difficulty estimate $\sigma$ in the normalised conformal interval. Report overall and conditional coverage, and explain why validity survives a difficulty estimate this crude while efficiency does not.

**★★ 4.** Turn the regression into the classification task of Chapter 20 (log S < −4) and build a conformal *set* predictor: for each compound, output every class whose nonconformity score is below the threshold. Count how often the set is empty, singleton or both labels, and say what each case should mean to a project.

**★★★ 5.** Implement cross-conformal prediction — run five-fold cross-validation on the pool, collect residuals from every fold, and use the pooled residuals as the calibration set. Compare interval width and coverage against the split-conformal version, and state what is gained and what guarantee is weakened.

**★★★ 6.** Write a `retrain_trigger(batch)` function that recommends retraining from label-free signals alone. Tune it on the stream above so that it fires no later than batch 6 and does not fire on the in-distribution light test set, then report what it would have cost in false alarms on five random re-orderings of the stream.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
A reliable model is still not a trustworthy one. Chapter 23 turns to the surrounding obligations — the environment and seed that let someone else reproduce this chapter, the OECD principles a regulator will ask you to satisfy, the licence on the data you used, the bias in the chemical record itself, and the decisions about publication that no validation statistic can settle.
```
