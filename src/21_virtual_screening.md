---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Virtual Screening and Hit Triage

```{admonition} 🟣 Research level · builds on Modules 3–5
:class: track-3
A complete screening run, end to end, on a library we build ourselves so that we know the right answer.
```

Virtual screening is the first piece of cheminformatics most chemists meet, usually in the form of a ranked list someone hands them. The list is the easy part. Producing one that is worth acting on means choosing a cascade of filters whose costs and error rates you understand, measuring enrichment in a way that cannot be gamed by the choice of decoys, and finishing with a triage step that applies judgement no model has.

Everything in this chapter runs on a synthetic library with a known answer. That is deliberate: in a real campaign you cannot measure how many actives your filters threw away, and here you can.

```{admonition} ⚠️ Synthetic data, clearly labelled
:class: warning
The library below is enumerated by the book's own code, and "activity" is produced by a rule we invent and then hide from the models. No measurement is involved, and nothing here is a statement about any real target. The purpose is to test the *method* under conditions where the truth is known — which is exactly what a real campaign cannot offer.
```

```{code-cell} ipython3
import sys, os
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, QED, rdFingerprintGenerator
from rdkit.Chem import FilterCatalog
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.Draw import IPythonConsole
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters import rdSimDivPickers
from rdkit.Chem import RDConfig
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer                                   # Ertl & Schuffenhauer synthetic accessibility

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(21)
```

## A library with a hidden answer

```{code-cell} ipython3
# SYNTHETIC: three reaction types applied to building blocks chosen for this example.
acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1cccnc1", "OC(=O)C1CCCCC1",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)CC1CCCC1", "OC(=O)c1cc2ccccc2s1",
         "OC(=O)c1ccc(C#N)cc1", "OC(=O)c1ccc(cc1)S(C)(=O)=O", "OC(=O)c1ccc(O)c(O)c1",
         "OC(=O)c1ccc([N+](=O)[O-])cc1", "OC(=O)CCCCCCCCCCC", "OC(=O)c1ccc(cc1)-c1ccccc1",
         "OC(=O)c1ccccc1O", "OC(=O)C1CCN(Cc2ccccc2)CC1", "OC(=O)c1ccc2[nH]ccc2c1",
         "OC(=O)c1ccc(cc1)C(F)(F)F", "OC(=O)C1CC1", "OC(=O)c1ccc(cc1)N1CCOCC1",
         "OC(=O)c1cc(Cl)cc(Cl)c1", "OC(=O)CCc1ccc(OCc2ccccc2)cc1", "OC(=O)c1ccco1",
         "OC(=O)c1cnc2ccccc2c1", "OC(=O)CCCCCCCCCCCCCCC", "OC(=O)c1ccc(cc1)N=Nc1ccccc1"]
amines = ["NCCN1CCCC1", "NCCN(C)C", "NCc1ccccc1", "Nc1ccccc1", "NC1CCCCC1", "NCCO",
          "NCCc1ccccc1", "NCCN1CCOCC1", "NCCCN(CC)CC", "NC1CCN(C)CC1", "NCC(F)(F)F",
          "NCc1ccncc1", "NCCSC", "Nc1ccc(F)cc1", "NCC1CC1", "NCCN", "NC(C)Cc1ccccc1",
          "NCCc1c[nH]c2ccccc12", "NCCOC", "NCc1ccc(O)cc1", "CNCc1ccccc1", "C1CCNCC1",
          "C1COCCN1", "NCCCO", "Nc1ccc(Cl)cc1", "NCc1cccs1", "NC1CCOCC1", "NCCCCN",
          "NCc1ccc(F)cc1", "CCCCCCCCN", "Nc1ccc(O)cc1", "NCC(=O)OC", "NCc1ccc(cc1)C#N",
          "NC1CCCC1", "NCCc1ccc(O)c(O)c1", "Nc1ccc([N+](=O)[O-])cc1"]
sulfonyls = ["O=S(=O)(O)c1ccccc1", "O=S(=O)(O)c1ccc(C)cc1", "O=S(=O)(O)c1ccc(Cl)cc1",
             "O=S(=O)(O)c1ccc(cc1)[N+](=O)[O-]", "O=S(=O)(O)C", "O=S(=O)(O)c1ccc2ccccc2c1"]
isocyanate_acids = ["OC(=O)Nc1ccccc1", "OC(=O)NC1CCCCC1", "OC(=O)Nc1ccc(Cl)cc1",
                    "OC(=O)NCc1ccccc1"]

amide = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
sulfonamide = AllChem.ReactionFromSmarts(
    "[S:1](=[O:2])(=[O:4])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[S:1](=[O:2])(=[O:4])[N:3]")

records = []
for reaction, left_side, family in [(amide, acids, "amide"),
                                    (sulfonamide, sulfonyls, "sulfonamide"),
                                    (amide, isocyanate_acids, "carbamate")]:
    for left in left_side:
        for amine in amines:
            for products in reaction.RunReactants((Chem.MolFromSmiles(left),
                                                   Chem.MolFromSmiles(amine))):
                product = products[0]
                if Chem.SanitizeMol(product, catchErrors=True):
                    continue
                records.append({"family": family, "smiles": Chem.MolToSmiles(product)})
library = pd.DataFrame(records).drop_duplicates("smiles").reset_index(drop=True)
library["mol"] = [Chem.MolFromSmiles(s) for s in library.smiles]
print(f"{len(library)} compounds: " + ", ".join(
    f"{k} {v}" for k, v in library.family.value_counts().items()))
```

```{code-cell} ipython3
# The hidden rule. A model would have to discover this from data; we only use it to score.
BASIC_AMINE = Chem.MolFromSmarts("[NX3;H0,H1;!$(N[#6]=[O,S,N]);!$(N[S,P]=O);!$(Nc)]")
AROMATIC_HALIDE = Chem.MolFromSmarts("c[F,Cl]")

def true_activity(mol):
    """A rule we invented: a basic amine plus a lipophilic aromatic core, in a logP window."""
    score = 4.0
    score += 1.8 * bool(mol.GetSubstructMatches(BASIC_AMINE))
    score += 0.9 * bool(mol.HasSubstructMatch(AROMATIC_HALIDE))
    logp = Crippen.MolLogP(mol)
    score -= 0.45 * abs(logp - 2.6)                      # an optimum, not a trend
    score += 0.5 * (Descriptors.NumAromaticRings(mol) >= 2)
    return score

library["pActivity"] = [true_activity(m) + rng.normal(scale=0.35) for m in library.mol]
library["active"] = (library.pActivity > 6.2).astype(int)
print(f"actives: {library.active.sum()} of {len(library)} ({library.active.mean():.1%})")
print(library.groupby("family").active.mean().round(3).to_string())
```

A realistic hit rate — a few per cent — and the actives are not confined to one chemotype, which is what makes the problem interesting. The screening task: we are allowed to "measure" 300 compounds up front, we know five actives from the literature, and we may send 30 compounds for testing at the end.

```{code-cell} ipython3
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
library["fp"] = [generator.GetFingerprint(m) for m in library.mol]

measured = rng.choice(len(library), 300, replace=False)
known_actives = library.index[library.active == 1][:5]
unknown = library.index.difference(measured)
print(f"training set: {len(measured)} compounds, "
      f"{int(library.loc[measured, 'active'].sum())} of them active")
print(f"known actives from the literature: {len(known_actives)}")
print(f"compounds to rank: {len(unknown)}")
```

## A cascade: cheap filters first

A screening cascade runs the cheapest, most reliable filters first and the expensive ones on what survives. The measure that matters at each stage is not how much it removes, but the ratio of the two: how much of the library it discards against how many actives it loses.

```{code-cell} ipython3
alert_params = FilterCatalog.FilterCatalogParams()
for catalogue in ("PAINS", "BRENK", "NIH"):
    alert_params.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, catalogue))
catalog = FilterCatalog.FilterCatalog(alert_params)

def stage_report(name, keep_mask, table):
    kept = table[keep_mask]
    return {"stage": name, "compounds kept": len(kept),
            "library retained": len(kept) / len(table),
            "actives retained": kept.active.sum() / max(table.active.sum(), 1),
            "hit rate": kept.active.mean()}

pool = library.loc[unknown].copy()
pool["MolWt"] = [Descriptors.MolWt(m) for m in pool.mol]
pool["cLogP"] = [Crippen.MolLogP(m) for m in pool.mol]
pool["TPSA"] = [Descriptors.TPSA(m) for m in pool.mol]
pool["HBD"] = [Descriptors.NumHDonors(m) for m in pool.mol]
pool["QED"] = [QED.qed(m) for m in pool.mol]
pool["SA"] = [sascorer.calculateScore(m) for m in pool.mol]
pool["alerts"] = [catalog.HasMatch(m) for m in pool.mol]

stages = [stage_report("everything", np.ones(len(pool), dtype=bool), pool)]
property_ok = (pool.MolWt.between(150, 500) & pool.cLogP.between(-1, 5) & (pool.HBD <= 5))
stages.append(stage_report("property window", property_ok, pool))
alerts_ok = property_ok & ~pool.alerts
stages.append(stage_report("no structural alerts", alerts_ok, pool))
synthesis_ok = alerts_ok & (pool.SA < 4.5)
stages.append(stage_report("synthesisable (SA < 4.5)", synthesis_ok, pool))
print(pd.DataFrame(stages).set_index("stage").round(3).to_string())
```

Read the two retention columns together, and the stages tell very different stories. The property window is almost free: it removes 6% of the library and no actives at all. The structural alerts are expensive — they remove 39% of the library but also a quarter of the actives, and the hit rate rises only from 2.9% to 3.6%. That is the honest arithmetic of alert filters, and it is why they belong in a triage step a chemist reviews rather than in an automatic cascade: some of the compounds they reject are real. The synthetic-accessibility stage removes nothing here, because a library enumerated from amide and sulfonamide couplings is trivially synthesisable by construction; on a vendor catalogue or a generative model's output it would do a great deal of work.

## Ranking what survives

```{code-cell} ipython3
survivors = pool[synthesis_ok].copy()

# 1. Similarity to the five known actives (no training data needed).
known_fps = [library.fp[i] for i in known_actives]
survivors["similarity"] = [max(DataStructs.BulkTanimotoSimilarity(fp, known_fps))
                           for fp in survivors.fp]

# 2. A classifier trained on the 150 measured compounds.
def features(frame):
    return pd.DataFrame({
        "MolWt": [Descriptors.MolWt(m) for m in frame.mol],
        "cLogP": [Crippen.MolLogP(m) for m in frame.mol],
        "TPSA": [Descriptors.TPSA(m) for m in frame.mol],
        "aromatic rings": [Descriptors.NumAromaticRings(m) for m in frame.mol],
        "rotatable": [Descriptors.NumRotatableBonds(m) for m in frame.mol],
        "HBD": [Descriptors.NumHDonors(m) for m in frame.mol],
        "HBA": [Descriptors.NumHAcceptors(m) for m in frame.mol],
        "fsp3": [Descriptors.FractionCSP3(m) for m in frame.mol],
        "basic N": [bool(m.GetSubstructMatches(Chem.MolFromSmarts("[NX3;H0,H1]")))
                    for m in frame.mol],
    }, index=frame.index)

training = library.loc[measured]
classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
    features(training), training.active)
survivors["model score"] = classifier.predict_proba(features(survivors))[:, 1]

# 3. Consensus: rank by each, then average the ranks.
survivors["consensus"] = (survivors["similarity"].rank(pct=True)
                          + survivors["model score"].rank(pct=True)) / 2

for column in ["similarity", "model score", "consensus"]:
    print(f"{column:<12} ROC AUC {roc_auc_score(survivors.active, survivors[column]):.3f}")
```

```{code-cell} ipython3
def enrichment(scores, labels, fraction):
    cut = max(1, int(len(labels) * fraction))
    top = np.argsort(-np.asarray(scores))[:cut]
    return (np.asarray(labels)[top].mean()) / np.asarray(labels).mean()

rows = []
for column in ["similarity", "model score", "consensus"]:
    rows.append({"ranking": column,
                 **{f"EF @ {f:.0%}": enrichment(survivors[column], survivors.active, f)
                    for f in (0.02, 0.05, 0.10)}})
print(pd.DataFrame(rows).set_index("ranking").round(2).to_string())
print(f"\nbase hit rate in the surviving pool: {survivors.active.mean():.1%}")
```

Enrichment factors are the currency of virtual screening: EF at 1% of 10 means the top 1% of the ranked list contains ten times the hit rate of the pool. Note which method wins at which depth — similarity searching is usually sharp at the very top, where it finds analogues of what you already know, while a trained model does better across a broader slice because it has learned something more general than "looks like these five".

## Decoy bias, and how to avoid fooling yourself

```{code-cell} ipython3
actives = library[library.active == 1]
random_decoys = library[library.active == 0].sample(len(actives) * 20, random_state=1)

# Property-matched decoys: same size and lipophilicity distribution as the actives.
inactive = library[library.active == 0].copy()
inactive["MolWt"] = [Descriptors.MolWt(m) for m in inactive.mol]
inactive["cLogP"] = [Crippen.MolLogP(m) for m in inactive.mol]
matched = []
for _, hit in actives.iterrows():
    target_wt, target_logp = Descriptors.MolWt(hit.mol), Crippen.MolLogP(hit.mol)
    distance = ((inactive.MolWt - target_wt) / 50) ** 2 + (inactive.cLogP - target_logp) ** 2
    matched.extend(distance.nsmallest(20).index)
matched_decoys = inactive.loc[pd.Index(matched).unique()]

for label, decoys in [("random decoys", random_decoys), ("property-matched decoys", matched_decoys)]:
    subset = pd.concat([actives, decoys])
    logp_only = -np.abs(np.array([Crippen.MolLogP(m) for m in subset.mol]) - 2.6)
    print(f"{label:<24} n={len(subset):>4}  "
          f"'screen' using logP alone: ROC AUC {roc_auc_score(subset.active, logp_only):.3f}, "
          f"EF@5% {enrichment(logp_only, subset.active, 0.05):.1f}")
```

A "model" that knows nothing but lipophilicity scores well against randomly chosen decoys and much less well against decoys matched for size and lipophilicity. The difference is not a property of the method — it is a property of the benchmark. Published enrichment factors are comparable only when the decoy sets are built the same way, which is why property-matched decoy sets exist and why a screening result quoted without its decoy design is uninterpretable.

```{admonition} ⚗️ Chemistry note
:class: chem-note
The same trap appears in reverse in real campaigns. If your known actives all come from one patent series, a similarity-based screen will "discover" that series and nothing else, and the enrichment will look spectacular. Always report how many *distinct scaffolds* your hits represent, not only how many hits there were.
```

## Triage: choosing the thirty compounds to test

```{code-cell} ipython3
shortlist = survivors.nlargest(120, "consensus").copy()
shortlist["scaffold"] = [Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
                         for m in shortlist.mol]
print(f"top 120 by consensus: {shortlist.active.sum()} actives, "
      f"{shortlist.scaffold.nunique()} scaffolds, "
      f"median SA score {shortlist.SA.median():.2f}, median QED {shortlist.QED.median():.2f}")

picker = rdSimDivPickers.MaxMinPicker()
diverse = list(picker.LazyBitVectorPick(list(shortlist.fp), len(shortlist), 30, seed=0xC0FFEE))
selection = shortlist.iloc[diverse]
greedy = shortlist.nlargest(30, "consensus")

for label, chosen in [("top 30 by score", greedy), ("30 diverse from the top 120", selection)]:
    print(f"{label:<30} actives {int(chosen.active.sum()):>2}/30, "
          f"scaffolds {chosen.scaffold.nunique():>2}, "
          f"median SA {chosen.SA.median():.2f}")
```

This is the decision a project actually makes, and here the price of diversity is brutal: 13 hits from the greedy pick against 2 from the diverse one, in exchange for 28 scaffolds instead of 21. MaxMin deliberately selects the most unusual compounds in the shortlist, and in a library where activity is concentrated in one region of chemical space those are exactly the compounds least likely to be active.

So the trade-off is real but it must be measured rather than assumed. Diversity buys information for the *next* round — a hit from an unexplored scaffold is worth more than the fourth analogue of a known one — but on this library it costs eleven hits to buy seven scaffolds, and a project with one round of testing left should take the greedy pick. A reasonable compromise, and what most campaigns actually do, is to split the budget: twenty compounds from the top of the ranking and ten diverse ones from further down.

```{code-cell} ipython3
show = selection.nlargest(8, "consensus")
legends = [f"score {row.consensus:.2f} · SA {row.SA:.1f} · "
           f"{'ACTIVE' if row.active else 'inactive'}" for _, row in show.iterrows()]
Draw.MolsToGridImage(list(show.mol), legends=legends, molsPerRow=4, subImgSize=(250, 200))
```

```{code-cell} ipython3
split_budget = pd.concat([greedy.head(20),
                          shortlist.iloc[diverse].drop(index=greedy.head(20).index,
                                                       errors="ignore").head(10)])
for label, tested in [("greedy 30", greedy), ("diverse 30", selection),
                      ("20 greedy + 10 diverse", split_budget)]:
    print(f"{label:<24} {int(tested.active.sum()):>2} actives "
          f"({tested.active.mean():.0%} hit rate, "
          f"{tested.active.mean() / library.active.mean():.1f}x the library rate), "
          f"{tested[tested.active == 1].scaffold.nunique()} hit scaffolds")
print(f"\nwhat the screen cost: {len(measured)} measurements up front, 30 at the end, "
      "and a couple of minutes of computation.")
```

On this run the split budget came out ahead of both: 14 hits against 13 for the greedy pick and 2 for the pure diversity pick, with the same ten hit scaffolds as the greedy selection. That will not happen every time — it depends on where the diverse picks land — but it is the behaviour the compromise is designed to produce, and it costs nothing to compute both and look.

```{admonition} Summary
:class: tip
- Order a cascade by cost, and judge each filter by library removed against actives lost — not by how much it removes.
- Similarity searching finds analogues of what you know; a trained model generalises further. Consensus ranking of the two is usually better than either.
- Enrichment factors depend on the decoy set: a lipophilicity-only "model" looks good against random decoys and poor against property-matched ones.
- Report the number of distinct scaffolds among your hits, not only the hit count.
- Triage is a trade-off between the hits you get this round and the information you gain for the next one.
- On a synthetic benchmark you can measure what a real campaign cannot: how many actives each stage threw away.
```

## Exercises

**★ 1.** Change the property window to Lipinski's exact limits and recompute the stage table. How many actives does the stricter filter cost, and is it worth it?

**★ 2.** Rank the surviving pool by QED alone and report its ROC AUC and EF at 1%. What does the result say about using drug-likeness as a screening score?

**★★ 3.** Vary the number of known actives from 1 to 20 and plot the similarity search's EF at 1%. Where does it saturate, and what does that imply about campaigns with a single literature hit?

**★★ 4.** Replace the consensus rule (mean of ranks) with the maximum of the two percentile ranks and with a weighted average. Compare EF at 1% and 10%, and say which rule you would defend in a project meeting.

**★★★ 5.** Build decoys matched on four properties instead of two (add TPSA and rotatable bonds) and repeat the logP-only experiment. Report how much of the apparent enrichment survives, and write the sentence a methods section should contain about decoy construction.

**★★★ 6.** Simulate two rounds: test 30 compounds, add the results to the training set, retrain, and test 30 more. Compare the total hits with testing 60 in a single round, and explain the difference in terms of what the first round taught the model.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
A screen produces compounds; a project needs to know whether they will survive contact with biology. Chapter 22 turns to ADMET prediction, and to the question this chapter quietly avoided: how confident is the model about any single compound, and how do you say so to someone who has to make a decision?
```
