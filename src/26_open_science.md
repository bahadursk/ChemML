---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Benchmarks, Reporting Standards and Open Science

```{admonition} 🟣 Research level · closes the book
:class: track-3
How much room a benchmark actually has, what a paper owes its readers, what a release has to contain, and how to review someone else's work — including your own.
```

This book has spent twenty-five chapters building models. The last one turns the lens around and asks what the field does with them, because a model's value is set less by its architecture than by the conventions of the community that evaluates it. Those conventions are currently loose enough that a method can look better than its predecessor without being better, and tight enough in places that honest work is harder to publish than exciting work.

Four practical things follow: knowing how much room a benchmark has before you claim part of it, reporting enough that someone can check you, releasing enough that someone can build on you, and reviewing in a way that rewards the first three.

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
fig, ax = cs.scheme(9.6, 4.0, 'What the last chapter is for')
for x, name, body, colour, ic in [(16, "measure the room", "how much is left to win on this benchmark?", cs.OCEAN, "magnifier"),
                                  (38, "report", "enough that a stranger can check you", cs.SAGE, "document"),
                                  (62, "release", "enough that a stranger can build on you", cs.CORAL, "database"),
                                  (86, "review", "including, and especially, your own work", cs.PLUM, "tick")]:
    cs.box(ax, x, 78, name, w=21, h=12, colour=colour, wrap=20, fontsize=10, bold=True)
    cs.icon(ax, x, 60, ic, size=7, colour=colour)
    cs.detail(ax, x, 46, body, colour=colour, wrap=24, fontsize=8.5)
cs.tip(ax, 50, 22, "A model's value is set less by its architecture than by the conventions of the community that judges it.", w=92, wrap=88)
cs.finish(fig, ax, 'Figure 26.1  The four obligations that decide whether a result counts.')
```


```{code-cell} ipython3
import json, tempfile, textwrap
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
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

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
y = compounds.logS.to_numpy()
print(f"benchmark: {len(compounds)} compounds")
```

## How much room does a benchmark have?

A benchmark is useful when the distance between a trivial method and the best achievable result is large enough to tell methods apart. That distance is measurable, and measuring it first changes how you read every subsequent claim.

The ladder below runs from the most naive prediction to the ceiling set by the measurements themselves.

```{code-cell} ipython3
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]
X[huge] = np.log1p(X[huge].clip(lower=0))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

logp_train = X_train[["MolLogP"]]
logp_test = X_test[["MolLogP"]]
rungs = {
    "predict the mean": np.full_like(y_test, y_train.mean()),
    "logP alone (linear)": LinearRegression().fit(logp_train, y_train).predict(logp_test),
    "two descriptors (logP, MolWt)":
        LinearRegression().fit(X_train[["MolLogP", "MolWt"]], y_train)
                          .predict(X_test[["MolLogP", "MolWt"]]),
    "199 descriptors (ridge)":
        make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
            .fit(X_train, y_train).predict(X_test),
    "199 descriptors (boosting)":
        HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                      min_samples_leaf=10, random_state=0)
            .fit(X_train, y_train).predict(X_test),
}
ladder = pd.DataFrame({"approach": list(rungs),
                       "test RMSE": [root_mean_squared_error(y_test, p)
                                     for p in rungs.values()]})
NOISE_FLOOR = 0.54          # cross-laboratory reproducibility, Chapter 22
ladder.loc[len(ladder)] = ["assay noise floor (Kramer et al.)", NOISE_FLOOR]
ladder["gap to floor"] = ladder["test RMSE"] - NOISE_FLOOR
print(ladder.to_string(index=False, float_format="{:.3f}".format))

trivial, best = ladder["test RMSE"].iloc[0], ladder["test RMSE"].iloc[-2]
print(f"\ntotal headroom, trivial to noise floor: {trivial - NOISE_FLOOR:.2f} log units")
print(f"already captured by standard methods:    "
      f"{(trivial - best) / (trivial - NOISE_FLOOR):.0%}")
print(f"remaining for any new method to claim:   {best - NOISE_FLOOR:.2f} log units")
```

This is the single most useful table to build before entering a benchmark.

- Predicting the mean: **2.18**.
- A one-variable linear model on calculated logP, which you could fit in your head: **1.23**.
- Adding molecular weight: **1.06**.
- Standard machine learning on 199 descriptors: **0.57**.
- The assay noise floor: about **0.54**.

So standard methods have already captured 98 % of the available headroom, and everything any new architecture can possibly claim on this benchmark lives in the remaining 0.03 log units.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'The headroom ladder')
rungs = [("predict the mean", 2.18, "#9aa7ad"), ("logP alone", 1.23, cs.OCEAN),
         ("logP and weight", 1.06, cs.OCEAN), ("199 descriptors, tuned", 0.57, cs.SAGE),
         ("the assay floor", 0.54, cs.CORAL)]
for k, (name, value, colour) in enumerate(rungs):
    y = 81 - k * 14.5
    width = 6 + (value / 2.18) * 62
    cs.box(ax, 8 + width / 2, y, name, w=width, h=11, colour=colour, wrap=40, fontsize=9.5, bold=True)
    ax.text(width + 12, y, f"RMSE {value:.2f}", va="center", fontsize=9.5, color=colour, fontweight="bold")
cs.tip(ax, 50, 9, "A paper reporting 0.55 and one reporting 0.57 are not different. One reporting 0.45 is reporting something other than solubility.", w=94, wrap=92)
cs.finish(fig, ax, 'Figure 26.2  Draw this before you claim part of a benchmark, not after.')
```

A paper reporting 0.55 and a paper reporting 0.57 are not meaningfully different, and a paper reporting 0.45 is reporting something other than solubility.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(8, 3.8))
values = ladder["test RMSE"].to_numpy()
labels = ladder["approach"].to_numpy()
colours = [OCEAN] * (len(values) - 1) + [CORAL]
ax.barh(range(len(values)), values, color=colours)
ax.axvline(NOISE_FLOOR, color=CORAL, lw=1.2, ls="--")
ax.annotate("assay noise floor", (NOISE_FLOOR + 0.03, 0.2), color=CORAL, fontsize=9)
ax.set_yticks(range(len(values)), labels)
ax.invert_yaxis()
ax.set(xlabel="test RMSE / log units", title="the whole ladder of a solubility benchmark")
fig.tight_layout()
```

### What difference could you even detect?

The second question is the benchmark's resolution. Chapter 23 measured a standard deviation of 0.044 log units in the *paired* difference between two models across random splits. That number sets a floor on what can be distinguished, and the arithmetic is the same as for any experiment.

```{code-cell} ipython3
PAIRED_SD = 0.044               # Chapter 23, ridge vs boosting across 25 splits
for n_seeds in (1, 5, 10, 25, 100):
    standard_error = PAIRED_SD / np.sqrt(n_seeds)
    print(f"{n_seeds:>4} seeds: standard error {standard_error:.4f}, "
          f"smallest difference detectable at 95% confidence "
          f"{2.8 * standard_error:.3f} log units")
print(f"\nremaining headroom on this benchmark: "
      f"{best - NOISE_FLOOR:.3f} log units")
```

Read those two outputs together and the problem becomes concrete.

With a **single split** — which is what most papers report — nothing smaller than 0.12 log units is distinguishable. The entire remaining headroom is 0.03.

Even with **a hundred seeds** the resolution is 0.012. That is finer than the headroom, but it means the whole question hinges on differences a tenth the size of the measurement error.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'Headroom against resolution')
ax.plot([14, 86], [66, 66], color="#b7c0c5", lw=2.5, solid_capstyle="round")
ax.annotate("", xy=(14, 78), xytext=(50, 78), arrowprops=dict(arrowstyle="<|-|>", color=cs.CORAL, lw=2))
ax.text(32, 84, "what one split can resolve: 0.12", ha="center", fontsize=9.5, color=cs.CORAL, fontweight="bold")
ax.annotate("", xy=(14, 54), xytext=(23, 54), arrowprops=dict(arrowstyle="<|-|>", color=cs.SAGE, lw=2))
ax.text(30, 48, "what is left to win: 0.03", ha="left", fontsize=9.5, color=cs.SAGE, fontweight="bold")
cs.tip(ax, 50, 26, "When the resolution is larger than the headroom, the benchmark is finished.", w=90, wrap=82)
cs._used(ax, 44, 86)
cs.finish(fig, ax, 'Figure 26.3  A benchmark has a lifetime, and this one has reached the end of its.')
```


```{admonition} The uncomfortable conclusion
:class: warning
This benchmark is finished. It cannot distinguish modern methods from each other, and reported differences between them are noise unless demonstrated across many splits. That is not a criticism of the dataset — it was an excellent benchmark in 2004 — but a benchmark has a lifetime, and continuing to use one past the point where its headroom is smaller than its resolution produces a literature of differences that are not there.
```

A benchmark is worth using when it has headroom larger than its resolution, a defined and relevant endpoint, a split that reflects the deployment question, and enough data that the resolution is not dominated by the test-set size. The field needs new ones more than it needs new architectures.

## What a paper should report

Below is a checklist that follows from everything in this book. It is deliberately short: a long checklist is ignored.

```{admonition} Reporting checklist for a molecular-ML result
:class: note
**Data** — source and version or content hash; how duplicates were resolved; how many compounds were excluded and why; the licence.
**Split** — type (random, scaffold, cluster, time), how it was constructed, and the number of seeds. Report scaffold or cluster performance if deployment involves new chemistry.
**Baselines** — at least one trivial baseline and one standard-descriptor model, tuned with comparable effort to the proposed method.
**Performance** — a distribution across seeds, not one number; a paired comparison against the baseline; and a prediction interval or other per-compound uncertainty.
**Domain** — how applicability is decided, and performance inside and outside it.
**Negative controls** — y-randomisation, and a leakage check for duplicate or near-duplicate compounds across the split.
**Reproducibility** — library versions, seeds, and the code that produced each number.
**Limits** — one explicit sentence naming the chemistry the model should not be applied to.
```

Most of the entries have been produced in earlier chapters. Assembling them into a single machine-readable artefact costs a few lines and makes the claim checkable.

```{code-cell} ipython3
def report_card(model_name, **fields):
    card = {"model": model_name, **fields}
    print(json.dumps(card, indent=2))
    return card

card = report_card(
    "ESOL solubility model (Chapters 15-22)",
    endpoint="aqueous solubility, log S (mol/L), 20-25 C",
    data={"source": "Delaney (2004), doi:10.1021/ci034243x",
          "records": int(len(raw)), "unique_compounds": int(len(compounds)),
          "duplicates": "merged by InChIKey, median of repeats",
          "licence": "MIT (DeepChem mirror); attribution to Delaney (2004)"},
    split={"type": "random 80/20", "seed": 42, "seeds_reported": 25,
           "scaffold_split_RMSE": 0.951, "cluster_split_RMSE": 0.913},
    baselines={"predict the mean": round(float(ladder["test RMSE"][0]), 3),
               "logP alone": round(float(ladder["test RMSE"][1]), 3)},
    performance={"test_RMSE": round(float(ladder["test RMSE"][4]), 3),
                 "seed_range": [0.529, 0.700],
                 "conformal_90pc_half_width": 1.19,
                 "assay_noise_floor": NOISE_FLOOR},
    domain={"rule": "nearest-training Tanimoto >= 0.35 (Morgan r=2, 2048 bits)",
            "in_domain_RMSE": 0.517, "out_of_domain_RMSE": 0.848},
    negative_controls={"y_randomisation_z": 41.5,
                       "duplicate_leakage_checked": True},
    limits=("not evaluated on organometallics, peptides, macrocycles, "
            "compounds above 500 Da, or stereochemically complex natural products"),
)
```

Every number in that card was measured somewhere in this book, and a reader can check any of them against the chapter that produced it. That is the whole purpose: not completeness for its own sake, but making each claim traceable to the computation behind it.

## Releasing the work

Open science in cheminformatics has a specific, boring shape. The FAIR principles ask that data be findable, accessible, interoperable and reusable {cite:p}`wilkinson2016`; in practice that means a repository with a predictable set of files, and the fastest way to get it right is to check mechanically.

```{code-cell} ipython3
REQUIRED = {
    "README.md": "what this is, how to run it, what it produces",
    "LICENSE": "a licence for the code",
    "CITATION.cff": "machine-readable citation metadata",
    "requirements.txt": "pinned environment",
    "data/README.md": "provenance and licence for every dataset",
    "data/manifest.json": "content hashes of the data files",
}
RECOMMENDED = {
    "notebooks/": "the analysis, runnable end to end",
    "models/": "serialised models or the script that rebuilds them",
    "results/": "the numbers in the paper, as files",
}

def audit_release(root):
    root = Path(root)
    rows = []
    for path, purpose in {**REQUIRED, **RECOMMENDED}.items():
        target = root / path
        rows.append({"path": path,
                     "required": path in REQUIRED,
                     "present": target.exists(),
                     "purpose": purpose})
    frame = pd.DataFrame(rows)
    missing = frame[frame.required & ~frame.present]
    return frame, missing

# a minimal example release, created in a temporary directory so that the
# check is reproducible and leaves nothing behind
example = Path(tempfile.mkdtemp()) / "example_release"
for path in ["data", "notebooks", "results"]:
    (example / path).mkdir(parents=True, exist_ok=True)
for path in ["README.md", "LICENSE", "requirements.txt", "data/README.md"]:
    (example / path).write_text("placeholder\n")

frame, missing = audit_release(example)
print(frame.to_string(index=False))
print(f"\n{len(missing)} required files missing: {', '.join(missing.path)}"
      if len(missing) else "\nrelease is complete")
```

The two files missing from the example are the two missing from most real releases, and they are the two that matter most to a stranger.

`CITATION.cff` is how a repository tells *software*, not just people, how to cite it — and it is what connects a GitHub repository to a Zenodo DOI.

`data/manifest.json` is the content hash from Chapter 23, without which "we used the public solubility data" is not a reproducible statement.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'What a release has to contain')
for x, name, colour in [(16, "README.md", cs.OCEAN), (38, "LICENSE", cs.OCEAN),
                        (62, "requirements.txt", cs.OCEAN), (86, "data/README.md", cs.OCEAN)]:
    cs.box(ax, x, 78, name, w=21, h=11, colour=colour, wrap=20, fontsize=9.5, bold=True)
for x, name in [(28, "CITATION.cff"), (72, "data/manifest.json")]:
    cs.box(ax, x, 54, name, w=34, h=12, colour=cs.CORAL, wrap=30, fontsize=10, bold=True)
cs.detail(ax, 28, 38, "how machines cite you, and how Zenodo mints a DOI", colour=cs.CORAL, wrap=36, fontsize=9)
cs.detail(ax, 72, 38, "the content hash, without which the data claim is not checkable", colour=cs.CORAL, wrap=36, fontsize=9)
cs.tip(ax, 50, 16, "Audit it mechanically. A missing file is cheaper to find with a script than with a reviewer.", w=92, wrap=86)
cs.finish(fig, ax, 'Figure 26.4  The six required files, and the two that are usually missing.')
```


```{code-cell} ipython3
citation = textwrap.dedent("""\
    cff-version: 1.2.0
    title: Example solubility models
    message: If you use this software, please cite it as below.
    type: software
    authors:
      - family-names: Example
        given-names: Author
        orcid: https://orcid.org/0000-0000-0000-0000
    license: MIT
    version: 1.0.0
    date-released: 2026-01-01
    """)
(example / "CITATION.cff").write_text(citation)

manifest = {"files": [{"path": "data/esol_delaney.csv",
                       "sha256": "see Chapter 23 for how this is computed",
                       "source": "Delaney (2004), doi:10.1021/ci034243x",
                       "licence": "MIT (mirror)"}]}
(example / "data/manifest.json").write_text(json.dumps(manifest, indent=2))

frame, missing = audit_release(example)
print(f"required files present: {int((frame.required & frame.present).sum())}"
      f" of {int(frame.required.sum())}")
print(f"recommended present:    {int((~frame.required & frame.present).sum())}"
      f" of {int((~frame.required).sum())}")
```

Three further release decisions are worth making deliberately rather than by default.

**Licence the code and the data separately.** They are different works with different constraints, and a permissive code licence attached to redistribution-restricted data helps nobody.

**Archive, do not only publish.** A GitHub repository can be force-pushed, renamed or deleted. An archive with a DOI — Zenodo, Figshare, an institutional repository — cannot, and it is what a citation should point at.

**Release the failures.** The models that did not work, the splits that gave different answers, the ablation that went the wrong way: these are the most useful part of a release and the part most consistently withheld. Every one of this book's chapters contains a result that contradicted its first draft, and those are the parts that taught the most.

## Reviewing a paper, including your own

The most efficient way to use the checklist is as a review rubric. Below it is applied to this book's own solubility model, treated as a submission — which is the right way to test any rubric, because the failures are the interesting part.

```{code-cell} ipython3
review = [
    ("Data and provenance", "pass",
     "source, version, licence, duplicate handling and content hash all stated"),
    ("Baselines", "pass",
     "trivial and logP-only baselines reported alongside the model"),
    ("Split discipline", "partial",
     "random split headline with scaffold and cluster results given; the random "
     "split should not have been the headline for a model intended for new chemistry"),
    ("Seeds", "pass",
     "25 splits reported with the full range, not a single number"),
    ("Uncertainty", "pass",
     "conformal intervals with measured coverage, plus a domain rule"),
    ("Negative controls", "pass",
     "y-randomisation and a duplicate-leakage check"),
    ("Headroom", "fail",
     "the benchmark's remaining headroom (0.03 log units) is below the resolution "
     "of a single split; no new claim on this dataset can be supported"),
    ("External validation", "fail",
     "no independent dataset; every number comes from one 2004 compilation"),
    ("Limits stated", "pass",
     "explicit negative statement about chemistry outside the training set"),
]
verdict = pd.DataFrame(review, columns=["criterion", "outcome", "note"])
print(verdict.to_string(index=False, max_colwidth=80))
print(f"\npass {int((verdict.outcome == 'pass').sum())}, "
      f"partial {int((verdict.outcome == 'partial').sum())}, "
      f"fail {int((verdict.outcome == 'fail').sum())}")
```

The two failures are real and neither is fixable by better modelling. There is no second solubility dataset in this book, so nothing here has been validated externally; and the benchmark has no room left. If this were a paper proposing a new method, those two lines would be sufficient grounds to ask for a different dataset — and the authors would have saved themselves months by drawing the headroom ladder first.

Three habits make a review useful rather than merely critical. Ask what evidence would change the authors' conclusion, because a claim that nothing could falsify is not a result. Distinguish "this is wrong" from "this is unsupported"; most papers are the second. And say what you would accept, since a review that lists objections without naming a reachable bar costs everyone another round.

## Where this is going

Three shifts seem well underway, and they are consistent with the measurements in this book.

**Benchmarks are becoming the bottleneck.** When standard methods capture 98 % of a dataset's headroom, further progress is invisible until someone builds a harder, larger, better-characterised dataset with a split that reflects a real deployment question. Community benchmark suites have improved markedly {cite:p}`wu2018,polykovskiy2020`, and the frontier is now datasets with uncertainty estimates attached, prospective holdouts, and endpoints that matter to a decision rather than to a leaderboard.

**Uncertainty is becoming standard equipment.** A decade ago a point prediction was an acceptable deliverable. It is increasingly not, and the methods in Chapter 22 are cheap enough that there is no longer an excuse.

**Scale is real but specific.** Large pretrained models help most where labels are scarcest, which is precisely where most real projects live — and least where a well-understood descriptor already encodes the physics {cite:p}`jiang2021,li2023`. Both halves of that sentence keep being confirmed, and the interesting work is in knowing which regime you are in.

What has not changed, and is unlikely to, is the part this book has spent most of its length on.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'What the twenty-six chapters add up to')
for y, text, colour in [(80, "the chemistry is harder than the machine learning", cs.OCEAN),
                        (60, "data quality decides more than architecture", cs.SAGE),
                        (40, "a model that cannot say when it does not know is not usable", cs.CORAL),
                        (20, "the person who checks their own result hardest is the one whose results survive", cs.PLUM)]:
    cs.box(ax, 50, y, text, w=82, h=14, colour=colour, wrap=74, fontsize=10.5, bold=True)
cs.finish(fig, ax, 'Figure 26.5  Four things that were true before any of these methods existed.')
```


```{admonition} Summary
:class: tip
- Draw the headroom ladder before entering a benchmark: trivial baseline, simple baseline, standard method, noise floor. On our solubility benchmark, standard methods already capture 98 % of the available room.
- Compare the headroom against the benchmark's resolution. With one split, nothing below 0.12 log units is detectable here, and only 0.03 remains — the benchmark is finished.
- Report data provenance, split type and seed count, baselines tuned with equal effort, a distribution rather than a number, a domain rule, negative controls, and an explicit statement of limits.
- A release needs README, LICENSE, CITATION.cff, a pinned environment, data provenance and a content manifest. Licence code and data separately; archive with a DOI; publish the failures.
- Review by asking what would falsify the claim, separating wrong from unsupported, and naming a bar the authors can reach.
- The durable lessons are not about architectures: data quality, honest validation and stated uncertainty decide whether a model is worth anything.
```

## Exercises

**★ 1.** Build the headroom ladder for a classification version of this task (log S < −4). Use accuracy of the majority class as the trivial rung and a tuned model as the top one. What is the resolution of that benchmark, and how would you estimate its noise floor?

**★ 2.** Fill in the reporting card for a model you have built yourself, leaving `null` wherever you do not have the number. The nulls are the exercise.

**★★ 3.** Extend `audit_release` to check *contents* rather than existence: that `requirements.txt` pins versions, that `CITATION.cff` parses as YAML with the required fields, and that every file in `data/` appears in the manifest.

**★★ 4.** Find a recent open-access molecular-ML paper, apply the review rubric, and write a 300-word review. Include the sentence naming what you would accept.

**★★★ 5.** Propose a replacement for this solubility benchmark: which data source, how many compounds, what split, what metric, and what noise floor. Justify each choice with a number, and state the headroom your benchmark would have.

**★★★ 6.** Take any result from Chapters 13–25 and attempt to reproduce it from the text alone, without looking at the notebook. Record every ambiguity you hit. That list is the most honest review this book will get — send it to the author.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 The end, and the beginning
:class: ml-corner
That is the whole arc: a SMILES string in Chapter 1, a reviewed and released model here. What remains is the part no book can do for you — picking a real problem, getting measurements you trust, and being the person who checks hardest. The appendices hold the worked answers, the datasets, the cheat sheets and the glossary. Go and build something, and tell someone what did not work.
```
