---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Generative Design and Closed-Loop Discovery

```{admonition} 🟣 Research level · builds on Modules 3–6
:class: track-3
Two generators built from scratch, a demonstration of what happens when you optimise a model instead of a molecule, and a retrospective active-learning campaign on real measurements.
```

Prediction answers "how good is this molecule?". Generation asks the harder question — "which molecule should I make?" — and the difference is not one of degree.

A predictive model is handed a finite list. A generator faces a space estimated at 10⁶⁰ drug-like structures, of which perhaps 10⁸ have ever been synthesised.

The interesting part of the problem is not producing novel structures. That is easy. It is producing ones worth the three weeks of a chemist's time that making them costs.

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
fig, ax = cs.scheme(9.6, 4.2, 'Two kinds of question')
cs.box(ax, 27, 80, "prediction", w=42, h=11, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 80, "generation", w=42, h=11, colour=cs.CORAL, fontsize=10.5, bold=True)
cs.detail(ax, 27, 64, "score the molecules on this list", colour=cs.OCEAN, wrap=38, fontsize=9.5)
cs.detail(ax, 75, 64, "propose a molecule from 10\u2076\u2070 possibilities", colour=cs.CORAL, wrap=38, fontsize=9.5)
cs.molecule(ax, 16, 40, "CC(=O)Oc1ccccc1C(=O)O", w=24, h=20)
cs.molecule(ax, 40, 40, "CC(C)Cc1ccc(cc1)C(C)C(=O)O", w=26, h=20)
cs.icon(ax, 68, 40, "target", size=9, colour=cs.CORAL, label="a space nobody has enumerated")
cs.icon(ax, 90, 40, "person", size=9, colour=cs.CORAL, label="three weeks per molecule made")
cs.tip(ax, 50, 14, "Novelty is free. Worth making is the whole difficulty.", w=90, wrap=80)
cs.finish(fig, ax, "Figure 25.1  A generator is a search, and the budget is a chemist's time.")
```


This chapter builds two generators that run in seconds, then spends most of its length on what comes after generation: constraining the output, choosing what to measure next, and evaluating a set of molecules that nobody has made. The last of these is where most of the field's difficulty actually lives.

```{code-cell} ipython3
import itertools, random
from collections import defaultdict
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (AllChem, BRICS, Crippen, Descriptors, Draw, QED,
                        rdFingerprintGenerator, rdMolDescriptors, RDConfig)
from rdkit.Chem.Draw import IPythonConsole
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys, os

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer                                    # Ertl & Schuffenhauer, see Chapter 21

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(25)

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
training_smiles = [Chem.MolToSmiles(m) for m in compounds.mol]
print(f"{len(compounds)} known structures to learn from")
```

## Generating molecules as strings

The string approach treats a molecule as a sentence. Learn the statistics of SMILES characters from a corpus, then sample new sequences character by character. Modern versions use transformers or state-space models and work impressively well {cite:p}`ozcelik2024`; the version below is a character-level n-gram model, which is the same idea with the capacity dialled down far enough to run instantly — and, more usefully, far enough to make the method's failure mode visible.

```{code-cell} ipython3
ORDER = 6                                  # how many previous characters condition the next

def fit_ngram(smiles_list, order=ORDER):
    table = defaultdict(list)
    for smiles in smiles_list:
        padded = "^" * order + smiles + "$"
        for i in range(order, len(padded)):
            table[padded[i - order:i]].append(padded[i])
    return table

def sample_ngram(table, order=ORDER, max_length=120, generator=None):
    generator = generator or random.Random(0)
    context, out = "^" * order, []
    while len(out) < max_length:
        options = table.get(context)
        if not options:
            return None
        character = generator.choice(options)
        if character == "$":
            return "".join(out)
        out.append(character)
        context = (context + character)[-order:]
    return None

table = fit_ngram(training_smiles)
sampler = random.Random(25)
samples = [sample_ngram(table, generator=sampler) for _ in range(4000)]
parsed = [(s, Chem.MolFromSmiles(s)) for s in samples if s]
valid = [(s, m) for s, m in parsed if m is not None]
print(f"contexts learned: {len(table)}")
print(f"sampled {len(samples)}, parsed as SMILES strings: {len(parsed)}")
print(f"chemically valid: {len(valid)} ({len(valid) / len(samples):.1%})")
canonical = {Chem.MolToSmiles(m) for _, m in valid}
novel = canonical - set(training_smiles)
print(f"unique valid structures: {len(canonical)}")
print(f"novel (not in the training corpus): {len(novel)} "
      f"({len(novel) / max(len(canonical), 1):.0%} of the unique ones)")
```

Three numbers summarise the whole method. Validity is 37 %: the generator has no concept of valency or of ring closure, so nearly two thirds of its output consists of strings that look like SMILES and are not molecules — unclosed rings, impossible valences, mismatched brackets. Of the 1,488 valid molecules only 804 are distinct, and only 527 of those are new. Novelty is the opposite worry to validity: with a six-character context learned from a thousand molecules, much of what survives is a training molecule reproduced, because six characters of context is long enough to memorise.

```{code-cell} ipython3
failures = [s for s, m in parsed if m is None][:6]
print("examples of invalid output:")
for s in failures:
    print(f"  {s[:70]}")
show = [Chem.MolFromSmiles(s) for s in sorted(novel)[:8]]
Draw.MolsToGridImage(show, molsPerRow=4, subImgSize=(230, 190),
                     legends=[f"MW {Descriptors.MolWt(m):.0f} · "
                              f"SA {sascorer.calculateScore(m):.1f}" for m in show])
```

The valid novel structures are chemically unremarkable in a revealing way. They are recombinations of common fragments, because that is all a character model of this size can represent.

This is the trade-off the whole field negotiates. Larger models produce more valid, more diverse and more interesting output. They also need corpora and compute that put them out of reach of a chapter like this one, and — as Chapter 24 argued — their advantages need measuring rather than assuming.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Two ways to build a molecule generator')
cs.box(ax, 27, 80, "as a string", w=42, h=11, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 80, "as a graph", w=42, h=11, colour=cs.SAGE, fontsize=10.5, bold=True)
cs.detail(ax, 27, 64, "learn SMILES character by character, then sample", colour=cs.OCEAN, wrap=38, fontsize=9.5)
cs.detail(ax, 75, 64, "cut known molecules at sensible bonds, then reassemble", colour=cs.SAGE, wrap=38, fontsize=9.5)
cs.chip(ax, 16, 44, "37 % valid", colour=cs.CORAL)
cs.chip(ax, 38, 44, "unclosed rings, bad valences", colour=cs.CORAL)
cs.chip(ax, 64, 44, "100 % valid", colour=cs.SAGE)
cs.chip(ax, 88, 44, "but built from the same 518 pieces", colour=cs.SAGE)
cs.box(ax, 50, 24, "one method can say anything and much of it is nonsense; the other can only say what its fragments allow", w=86, h=14, colour=cs.PLUM, wrap=78, fontsize=10, bold=True)
cs.finish(fig, ax, 'Figure 25.2  Validity by learning, or validity by construction.')
```


## Generating molecules as graphs

The alternative is to generate in a representation where invalid molecules cannot be expressed. Fragment-based generation does exactly that: break known molecules at bonds a chemist would actually form, then reassemble the fragments at compatible attachment points. BRICS is one such scheme, and because it recombines only chemically sensible pairs, every output is a valid molecule by construction.

```{code-cell} ipython3
fragments = set()
for m in compounds.mol[:500]:
    fragments |= BRICS.BRICSDecompose(m)
# sorted(): set iteration order varies between Python processes, and BRICSBuild
# consumes its input in order, so without this the library is not reproducible.
fragment_mols = [f for f in (Chem.MolFromSmiles(s) for s in sorted(fragments))
                 if f is not None]
print(f"{len(fragment_mols)} distinct BRICS fragments from 500 molecules")

random.seed(25)
builder = BRICS.BRICSBuild(fragment_mols, scrambleReagents=True, maxDepth=3)
built = []
for candidate in itertools.islice(builder, 4000):
    candidate.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(candidate)
    except ValueError:
        continue
    built.append(Chem.MolToSmiles(candidate))

built_unique = sorted(set(built))
built_novel = [s for s in built_unique if s not in set(training_smiles)]
print(f"built {len(built)}, valid {len(built)} (100% by construction)")
print(f"unique {len(built_unique)}, novel {len(built_novel)} "
      f"({len(built_novel) / len(built_unique):.0%})")
```

Validity is 100 % and novelty is near-total, which looks like a clean win over the string model and is not quite one. What fragment assembly cannot do is invent chemistry outside its fragment vocabulary: every product is a rearrangement of pieces that were already present. String and graph models trade the same currency in different directions — the string model can write anything and mostly writes nonsense; the fragment model can only write sense and cannot be surprising.

```{code-cell} ipython3
library = pd.DataFrame({"smiles": built_novel})
library["mol"] = [Chem.MolFromSmiles(s) for s in library.smiles]
library["MolWt"] = [Descriptors.MolWt(m) for m in library.mol]
library["MolLogP"] = [Crippen.MolLogP(m) for m in library.mol]
library["QED"] = [QED.qed(m) for m in library.mol]
library["SA"] = [sascorer.calculateScore(m) for m in library.mol]
library["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in library.mol]
reference = pd.DataFrame({
    "MolWt": [Descriptors.MolWt(m) for m in compounds.mol],
    "MolLogP": [Crippen.MolLogP(m) for m in compounds.mol],
    "QED": [QED.qed(m) for m in compounds.mol],
    "SA": [sascorer.calculateScore(m) for m in compounds.mol]})
comparison = pd.DataFrame({
    "known (median)": reference.median(),
    "generated (median)": library[["MolWt", "MolLogP", "QED", "SA"]].median(),
    "known (mean)": reference.mean(),
    "generated (mean)": library[["MolWt", "MolLogP", "QED", "SA"]].mean()})
print(comparison.to_string(float_format="{:.2f}".format))
print(f"\ndistinct Murcko scaffolds in the generated library: {library.scaffold.nunique()}")
print(f"generated molecules above 500 Da: {(library.MolWt > 500).mean():.0%} "
      f"(known: {(reference.MolWt > 500).mean():.0%})")
```

Already a problem is visible before any optimisation has happened, and it is a large one. The median generated molecule weighs 610 daltons against the known set's 182, its calculated logP is 6.7 against 2.3, and its QED has collapsed from 0.53 to 0.20. Ninety-one per cent of the library is above 500 daltons; one per cent of the known compounds are. Assembling three fragments produces something roughly three fragments large, and nothing in the procedure knew that was undesirable.

This is the generic behaviour, not a quirk of BRICS: a generator reproduces the statistics of its *procedure*, not of its training set, unless something forces it to. It is why every practical pipeline wraps generation in constraints rather than trusting the output.

## What happens when you optimise a model

Here is the experiment that should be run before anyone trusts a generative pipeline. Take a predictive model — ours, from Chapter 15, trained on real measurements — and ask the generated library for the molecules it scores best. Pure single-objective optimisation, exactly as a naive reward function would do it.

```{code-cell} ipython3
names = [n for n, _ in Descriptors.descList]
def featurise(mols):
    frame = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                          for m in mols], columns=names)
    return frame

X_all = featurise(list(compounds.mol))
keep = np.isfinite(X_all.to_numpy()).all(axis=0) & (X_all.std() > 0).to_numpy()
columns = X_all.columns[keep]
X_all = X_all[columns]
huge = columns[X_all.abs().max() > 1e6]
X_all[huge] = np.log1p(X_all[huge].clip(lower=0))
y_all = compounds.logS.to_numpy()

oracle_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                     random_state=0, n_jobs=1).fit(X_all, y_all)

X_lib = featurise(list(library.mol))[columns]
X_lib[huge] = np.log1p(X_lib[huge].clip(lower=0))
X_lib = X_lib.replace([np.inf, -np.inf], np.nan).fillna(0.0)
library["predicted_logS"] = oracle_model.predict(X_lib)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
known_fps = [gen.GetFingerprint(m) for m in compounds.mol]
library["nearest_known"] = [
    max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), known_fps))
    for m in library.mol]

top = library.nlargest(8, "predicted_logS")
print(top[["smiles", "predicted_logS", "MolWt", "QED", "SA", "nearest_known"]]
      .to_string(index=False, float_format="{:.2f}".format,
                 formatters={"smiles": lambda s: s[:34]}))
print(f"\ndistinct scaffolds among the top 8:  {top.scaffold.nunique()}")
print(f"distinct scaffolds among the top 50: "
      f"{library.nlargest(50, 'predicted_logS').scaffold.nunique()}")
print(f"correlation between predicted logS and similarity to known chemistry: "
      f"{library.predicted_logS.corr(library.nearest_known, method='spearman'):+.2f}")
floor = library.predicted_logS.min() + 0.3
print(f"molecules pinned within 0.3 log units of the model's floor: "
      f"{(library.predicted_logS <= floor).mean():.0%}")
```

Two things have gone wrong, and the first is visible without reading a single structure.

The library's median molecule weighs 610 daltons. Every one of the model's eight favourites weighs between 160 and 266. Out of four thousand molecules the optimiser has walked straight back to the smallest objects it can find, because the dominant pattern in the training data is that small polar molecules dissolve — and once a model has learned a monotone rule, maximising it means pushing to the edge of the space where the rule was ever tested. That is reward hacking in its purest form: the result is a correct statement about the model and a useless one about chemistry.

The second is **mode collapse**. Those eight molecules sit on three scaffolds and the top fifty on fifteen, out of 1,200 scaffolds in the library, and the first seven are all substituted pteridines. Maximising a smooth function over a discrete space finds the single best region and then reports every molecule in it, so a project handed this list pays for eight compounds and learns about three.

The model is not wrong in either case. It was asked which molecules it scores highest, and it answered.

The error is in treating a model's extremum as a design goal, when the model's accuracy was only ever established near its training data.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'What optimising a model gets you')
cs.box(ax, 50, 80, "ask a model for its favourite molecules", w=68, h=11, colour=cs.PLUM, wrap=56, fontsize=10.5, bold=True)
cs.box(ax, 26, 62, "reward hacking", w=42, h=11, colour=cs.CORAL, wrap=38, fontsize=10, bold=True)
cs.box(ax, 76, 62, "mode collapse", w=42, h=11, colour=cs.OCEAN, wrap=38, fontsize=10, bold=True)
cs.detail(ax, 26, 48, "a library with a median weight of 610 daltons, and every favourite between 160 and 266", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.detail(ax, 76, 48, "eight favourites on three scaffolds, out of 1,200 in the library", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.molecule(ax, 26, 26, "CCO", w=18, h=16, label="the edge of the space")
cs.molecule(ax, 70, 26, "Nc1ncnc2nc[nH]c12", w=24, h=18, label="the same scaffold, seven times")
cs.tip(ax, 50, 6, "You pay for eight compounds and learn about three.", w=90, wrap=80)
cs.finish(fig, ax, "Figure 25.3  A model's extremum is a statement about the model, not about chemistry.")
```


```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7.5, 4.4))
sc = ax.scatter(library.nearest_known, library.predicted_logS, s=12,
                c=library.QED, cmap="viridis", alpha=0.75)
ax.scatter(top.nearest_known, top.predicted_logS, s=90, facecolor="none",
           edgecolor=CORAL, linewidth=1.6, label="top 8 by predicted solubility")
ax.axvline(0.35, color=CORAL, ls="--", lw=1)
ax.annotate("domain threshold", (0.36, library.predicted_logS.min() + 0.3),
            color=CORAL, fontsize=8)
ax.set(xlabel="Tanimoto to nearest known compound",
       ylabel="predicted log S",
       title="the best-scoring molecules sit near the domain boundary")
fig.colorbar(sc, ax=ax, label="QED")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
```

The trend is real but modest — Spearman −0.23 between predicted solubility and similarity to known chemistry — and the circled points show where it bites. The top eight have nearest-known similarities of 0.37 to 0.54, which is to say they sit just inside the domain threshold and nowhere near the well-supported centre. The optimiser did not run off to absurd chemistry; it found the boundary and sat on it, which is both harder to notice and more dangerous.

### Constraints are the fix, and they are cheap

The remedy is to score the whole object a project needs rather than the one number a model produces: keep the prediction, but require the molecule to be inside the model's domain, synthetically reasonable, and drug-like enough to be worth making.

```{code-cell} ipython3
def design_score(frame, weights=(1.0, 1.0, 0.5)):
    """Multi-objective design score: solubility, drug-likeness, synthesisability.
    Each term is scaled to roughly 0-1 before weighting, and hard constraints
    are applied as a mask rather than a penalty."""
    solubility = (frame.predicted_logS - frame.predicted_logS.min()) / np.ptp(
        frame.predicted_logS)
    synthesis = (10 - frame.SA) / 9
    w1, w2, w3 = weights
    return (w1 * solubility + w2 * frame.QED + w3 * synthesis) / (w1 + w2 + w3)

inside = library.nearest_known >= 0.35
drug_like = (library.MolWt.between(150, 500) & library.MolLogP.between(-1, 5)
             & (library.SA <= 4.5))
eligible = library[inside & drug_like].copy()
eligible["design_score"] = design_score(eligible)

print(f"library {len(library)} -> inside domain {int(inside.sum())} "
      f"-> also drug-like {len(eligible)}")
best = eligible.nlargest(8, "design_score")
print(best[["smiles", "design_score", "predicted_logS", "QED", "SA", "nearest_known"]]
      .to_string(index=False, float_format="{:.2f}".format,
                 formatters={"smiles": lambda s: s[:34]}))
```

```{code-cell} ipython3
Draw.MolsToGridImage(list(best.mol), molsPerRow=4, subImgSize=(240, 200),
                     legends=[f"score {r.design_score:.2f} · logS {r.predicted_logS:.1f}\n"
                              f"QED {r.QED:.2f} · SA {r.SA:.1f}"
                              for _, r in best.iterrows()])
```

Look carefully at what the constraints did and did not achieve. They removed 97 % of the library — 3,999 molecules down to 132 — almost all of it the oversized fragment assemblies the generator drifted into. But the top of the list is still the pteridine series, in nearly the same order, because that series was *already* inside the domain, synthetically simple and reasonably drug-like. The constraints never objected to it.

That is the honest lesson, and it is more useful than a clean rescue would have been: filters remove the unmakeable, they do not fix a degenerate objective. Mode collapse is a property of the search, and the fix for it belongs in the search — a diversity term in the score, a maximum per scaffold, or an explicit batch-diversity step of the kind Chapter 21 used for triage.

## Choosing what to make next

Generation produces candidates; the budget decides which get made. This is the closed loop: propose, measure a few, retrain, propose again. Its value is measurable, and the right way to measure it is retrospectively, on a dataset where every answer is already known.

We treat the 1,117 measured compounds as a virtual library, hide all the labels, reveal 25 at random to start, and then let four strategies each choose 20 compounds per round for ten rounds. The goal is to find the 50 most soluble compounds in the library using as few measurements as possible.

```{code-cell} ipython3
TOP_K = 50
elite = set(np.argsort(y_all)[::-1][:TOP_K])          # the answer, hidden from the loop
pool = np.arange(len(y_all))

def run_campaign(strategy, seed, rounds=10, batch=20, start=25):
    picker = np.random.default_rng(seed)
    labelled = list(picker.choice(pool, size=start, replace=False))
    found = [len(set(labelled) & elite)]
    for _ in range(rounds):
        remaining = np.setdiff1d(pool, labelled)
        if strategy == "random":
            chosen = picker.choice(remaining, size=batch, replace=False)
        else:
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                           random_state=0, n_jobs=1)
            forest.fit(X_all.iloc[labelled], y_all[labelled])
            per_tree = np.stack([t.predict(np.asarray(X_all.iloc[remaining]))
                                 for t in forest.estimators_])
            mean, spread = per_tree.mean(axis=0), per_tree.std(axis=0)
            utility = {"greedy": mean,
                       "uncertainty": spread,
                       "upper confidence": mean + 1.0 * spread}[strategy]
            chosen = remaining[np.argsort(utility)[::-1][:batch]]
        labelled.extend(chosen)
        found.append(len(set(labelled) & elite))
    return found

strategies = ["random", "greedy", "uncertainty", "upper confidence"]
campaigns = {s: np.array([run_campaign(s, seed) for seed in range(5)])
             for s in strategies}
budget = [25 + 20 * r for r in range(11)]
print(pd.DataFrame({s: campaigns[s].mean(axis=0) for s in strategies},
                   index=pd.Index(budget, name="measurements"))
        .to_string(float_format="{:.1f}".format))
```

The numbers are a recall curve: how many of the fifty most soluble compounds the campaign has found, averaged over five starting sets. Random search is the baseline every active-learning claim must beat, and it is a surprisingly tough one — with a quarter of the library measured it will have found roughly a quarter of the elite by luck alone.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for strategy, colour in zip(strategies, [OCEAN, PLUM, SAGE, CORAL]):
    curves = campaigns[strategy]
    axes[0].plot(budget, curves.mean(axis=0), "o-", color=colour, label=strategy)
    axes[0].fill_between(budget, curves.min(axis=0), curves.max(axis=0),
                         color=colour, alpha=0.12)
axes[0].plot(budget, [TOP_K * b / len(y_all) for b in budget], "k--", lw=1,
             label="random expectation")
axes[0].set(xlabel="compounds measured", ylabel=f"top-{TOP_K} compounds found",
            title="a retrospective active-learning campaign")
axes[0].legend(fontsize=8)

final = {s: campaigns[s][:, -1] for s in strategies}
axes[1].bar(range(len(strategies)), [np.mean(final[s]) for s in strategies],
            yerr=[np.std(final[s]) for s in strategies], capsize=4,
            color=[OCEAN, PLUM, SAGE, CORAL])
axes[1].set_xticks(range(len(strategies)), strategies, rotation=20, ha="right")
axes[1].set(ylabel=f"top-{TOP_K} found after {budget[-1]} measurements",
            title="where each strategy ends up")
fig.tight_layout()
```

Two lessons sit in that pair of panels, and the second one is the useful one.

The size of the effect is the first lesson. After 225 measurements — a fifth of the library — greedy selection has found 43.6 of the 50 best compounds, and random selection has found 11.8.

The model is worth roughly four times the budget.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The same budget, spent three ways')
for x, name, score, body, colour in [(20, "random", "11.8 / 50", "the baseline every claim must beat", "#7b8a94"),
                                     (50, "greedy", "43.6 / 50", "test what the model likes most", cs.SAGE),
                                     (80, "uncertainty", "10.0 / 50", "test what the model understands least", cs.CORAL)]:
    cs.box(ax, x, 80, name, w=26, h=11, colour=colour, fontsize=10.5, bold=True)
    cs.chip(ax, x, 62, score, colour=colour)
    cs.detail(ax, x, 48, body, colour=colour, wrap=28, fontsize=9)
cs.box(ax, 50, 28, "uncertainty sampling builds a model that is accurate everywhere. That is a different goal.", w=84, h=13, colour=cs.PLUM, wrap=76, fontsize=10, bold=True)
cs.tip(ax, 50, 10, "After 225 of 1,100 measurements, with the same assay and the same compounds.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 25.4  Choosing what to measure next is worth more than any modelling choice here.')
```


The second lesson is in the ordering. Pure uncertainty sampling finishes at 10.0, *worse than random*, because it spends every measurement on the compounds the model understands least, and those are rarely the compounds a project wants. Uncertainty sampling is the correct strategy for a different objective — building a model that is accurate everywhere — and conflating the two objectives is a common and expensive mistake.

Greedy and upper-confidence selection are indistinguishable at the end, 43.6 against 43.0 across five starts, but they do not get there the same way. Greedy is ahead early here; upper-confidence, which adds a multiple of the model's own disagreement to its prediction, catches up by the middle rounds and is the safer default, because greedy's early lead depends entirely on whether its initial 25 compounds happened to contain a good one.

### Rounds against batch size

A self-driving laboratory — a system that plans, executes and interprets experiments without a human in the loop — is in one sense just the loop above with the latency removed. Its real advantage is not speed but *round count*: a fixed measurement budget delivers more when it is spent in many small rounds than in one large batch, because each round's results inform the next.

```{code-cell} ipython3
def fixed_budget(strategy, seed, total=200, batch=20):
    return run_campaign(strategy, seed, rounds=total // batch, batch=batch, start=25)[-1]

rows = []
for batch in (200, 100, 50, 25, 10):
    scores = [fixed_budget("upper confidence", seed, total=200, batch=batch)
              for seed in range(5)]
    rows.append({"batch size": batch, "rounds": 200 // batch,
                 f"top-{TOP_K} found": np.mean(scores), "spread": np.std(scores)})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.1f}".format))
```

The same 200 measurements, spent in different shapes. The trend is the argument for automation stated quantitatively: nothing about the chemistry changed, only how often the model was allowed to update.

## Evaluating a generated library honestly

A generative paper's results section is usually a table of metrics computed on the generated set. Those metrics are easy to game and the standard ones exist precisely because the field noticed {cite:p}`polykovskiy2020`. Four of them, computed on our fragment library, and what each can and cannot tell you:

```{code-cell} ipython3
def evaluate(generated_smiles, reference_mols, reference_smiles):
    mols = [Chem.MolFromSmiles(s) for s in generated_smiles]
    mols = [m for m in mols if m is not None]
    canonical = [Chem.MolToSmiles(m) for m in mols]
    ref_fps = [gen.GetFingerprint(m) for m in reference_mols]
    fps = [gen.GetFingerprint(m) for m in mols]
    sample = fps[:400]
    pairwise = [DataStructs.BulkTanimotoSimilarity(sample[i], sample[i + 1:])
                for i in range(len(sample) - 1)]
    flat = np.concatenate([np.array(p) for p in pairwise if len(p)])
    return {
        "valid": len(mols) / len(generated_smiles),
        "unique": len(set(canonical)) / max(len(canonical), 1),
        "novel": len(set(canonical) - set(reference_smiles)) / max(len(set(canonical)), 1),
        "internal diversity (1 - mean Tanimoto)": 1 - flat.mean(),
        "nearest-reference Tanimoto (median)": float(np.median(
            [max(DataStructs.BulkTanimotoSimilarity(f, ref_fps)) for f in fps[:400]])),
        "scaffolds per 100 molecules": 100 * len({
            MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols}) / len(mols),
        "median SA score": float(np.median([sascorer.calculateScore(m) for m in mols])),
    }

report = pd.DataFrame({
    "n-gram SMILES": evaluate([s for s in samples if s][:1500], list(compounds.mol),
                              training_smiles),
    "BRICS fragments": evaluate(built[:1500], list(compounds.mol), training_smiles),
    "the training set itself": evaluate(training_smiles[:1500], list(compounds.mol),
                                        training_smiles),
})
print(report.to_string(float_format="{:.3f}".format))
```

Read the table by column and then by row.

The n-gram model fails on validity (0.391) and on uniqueness (0.680), which is what a small string model does. Its most telling entry is the median nearest-reference Tanimoto of 1.000: half of its valid output is a training molecule copied exactly. Its internal diversity of 0.919 looks excellent, and is excellent for precisely the wrong reason — it is reproducing a diverse training set.

The fragment model is perfect on the first three rows and poor underneath. Its internal diversity is 0.631 against the training set's 0.922, because every product is built from the same 518 pieces; its median SA score is 4.0 against 2.3, because assembled molecules are harder to make than designed ones; and its 33.9 scaffolds per hundred molecules *exceeds* the training set's 24.1, which sounds like a win and is not — it is the signature of recombining ring systems into pairings no chemist chose.

That third column is the control that generative papers almost never include.

Measuring the training set against itself gives the values a generator that had learned the distribution *exactly* would produce. Any metric where a generator beats that reference deserves suspicion rather than a bold font.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The reference column, and why it belongs in the table')
cs.box(ax, 20, 80, "the string model", w=26, h=11, colour=cs.OCEAN, fontsize=10, bold=True)
cs.box(ax, 50, 80, "the fragment model", w=26, h=11, colour=cs.SAGE, wrap=24, fontsize=10, bold=True)
cs.box(ax, 80, 80, "the training set, against itself", w=26, h=11, colour=cs.PLUM, wrap=24, fontsize=10, bold=True)
cs.detail(ax, 20, 64, "diversity 0.919 \u2014 by copying a diverse training set", colour=cs.OCEAN, wrap=28, fontsize=9)
cs.detail(ax, 50, 64, "33.9 scaffolds per hundred \u2014 more than the reference", colour=cs.SAGE, wrap=28, fontsize=9)
cs.detail(ax, 80, 64, "24.1 scaffolds per hundred, chosen by chemists", colour=cs.PLUM, wrap=28, fontsize=9)
cs.box(ax, 50, 38, "beating the reference on diversity is the signature of recombining ring systems nobody chose", w=84, h=14, colour=cs.CORAL, wrap=76, fontsize=10, bold=True)
cs.tip(ax, 50, 14, "Every generative metric needs the number a perfect generator would score.", w=90, wrap=82)
cs.finish(fig, ax, 'Figure 25.5  Without the control column, a worse generator looks like a better one.')
```


```{admonition} ⚠️ The metric that is missing
:class: warning
Nothing in that table says whether a single molecule is any good. Validity, uniqueness, novelty and diversity are properties of a *set*, and a generator can maximise all four while producing nothing worth making. The only honest endpoints are retrospective — does the method recover known actives it was not shown? — or prospective: were the molecules synthesised, and did they work? Papers reporting only set-level metrics have reported that their code runs.
```

## What this does and does not add up to

Taken together, the pieces of this chapter are an argument about where the difficulty really is. Generating structures is easy; two generators above took a dozen lines each. Scoring them is where the trouble starts, because the scoring function is a model and models have domains. Choosing what to make is a solved problem in form — active learning has decades of theory — and an unsolved one in practice, because the measurements are slow and the number of rounds is what matters most.

And the capability is dual-use in a way that is specific rather than rhetorical: the design score in this chapter is a weighted sum, and changing the sign of one term converts a solubility optimiser into an optimiser for the opposite property. Chapter 23 described what happened when a group did exactly that to a toxicity model {cite:p}`urbina2022`. The inversion is three characters of code, which is precisely why the judgement has to be made by people rather than built into the pipeline.

```{admonition} Summary
:class: tip
- String generators can write anything, including nonsense: our character model was 37 % valid, and half of its valid output was copied from the training set.
- Fragment-based generation is valid by construction and cannot invent chemistry outside its fragment vocabulary. The two families trade the same currency in opposite directions.
- Optimising a predictive model's output finds the model's extrapolation edge, not good molecules. From a library whose median molecule weighed 610 daltons, the top eight weighed 160–266 and sat on three scaffolds: reward hacking plus mode collapse.
- Constrain rather than penalise — domain membership, synthesisability and drug-likeness as a mask — but do not expect filters to fix a degenerate objective. They removed 97 % of the library and left the collapsed series at the top.
- Measure active-learning strategies against random selection. Here greedy found 43.6 of the top 50 in 225 measurements against random's 11.8, while pure uncertainty sampling managed 10.0 — worse than random, because it optimises a different objective.
- Rounds beat batch size at a fixed budget: the same 200 measurements found 35.4 of the top 50 in one round and 44.8 in twenty. That, not speed, is the quantitative argument for laboratory automation.
- Report set-level metrics against the training set as a control, and remember that none of them says a molecule is worth making.
```

## Exercises

**★ 1.** Vary the n-gram order from 3 to 10 and plot validity, uniqueness and novelty against it. Explain the shape of each curve, and say which order you would choose and for what purpose.

**★ 2.** Re-run the design score with weights that triple the synthesisability term. How much predicted solubility does the top selection give up, and does the median SA score of the top eight actually improve?

**★★ 3.** Add a fourth active-learning strategy: pick the batch by maximising predicted value subject to a minimum Tanimoto distance between selected compounds. Does enforced batch diversity beat upper-confidence selection, and at which budgets?

**★★ 4.** Run the campaign with the goal changed from "find the top 50" to "minimise RMSE on a held-out set". Show that the ranking of the four strategies reverses, and write the paragraph explaining why to someone who has conflated the two objectives.

**★★★ 5.** Build fragments from only the 300 *least* soluble compounds, generate, and score with the same model. How much of the generated library's apparent quality came from the fragments rather than from the generator?

**★★★ 6.** Implement a simple genetic algorithm over the BRICS library: mutate by swapping one fragment, select by design score, run twenty generations. Track the mean nearest-known Tanimoto across generations and show when the population leaves the model's domain. Propose a stopping rule.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Chapter 26 closes the book by turning the lens on the field itself: what makes a benchmark informative rather than decorative, what a molecular-ML paper should report, how to review one, and what to do with the work once it is finished.
```
