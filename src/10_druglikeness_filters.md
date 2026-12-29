---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Drug-likeness and ADMET-style Filters

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 2, 7 and 9. The chapter is about judgement as much as code.
```

A screening library holds a million compounds. The budget runs to a thousand assays. Something has to choose.

For thirty years the first cut has been made by rules: molecular weight below 500, cLogP below 5, not too many hydrogen-bond donors, no reactive groups, nothing that lights up every assay it touches. The rules are cheap and fast, and they have been right often enough to shape which compounds exist, because vendors stock what passes them.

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
fig, ax = cs.scheme(9.6, 4.6, 'The funnel, and the question nobody asks')
cs.icon(ax, 14, 70, "funnel", size=11, colour=cs.OCEAN)
for k, (text, colour) in enumerate([("a million compounds", cs.OCEAN), ("property rules", cs.OCEAN),
                                    ("structural alerts", cs.PLUM), ("a thousand assays", cs.SAGE)]):
    cs.box(ax, 45, 84 - 17 * k, text, w=30, h=13, colour=colour, bold=k in (0, 3), fontsize=10)
    if k < 3:
        cs.arrow(ax, (45, 77.5 - 17 * k), (45, 73.5 - 17 * k), width=1.6)
cs.icon(ax, 82, 56, "warning", size=7, colour=cs.CORAL)
ax.text(88, 56, cs._wrap("how many of the actives went out with the rest?", 22), va="center", fontsize=10, color=cs.CORAL)
cs.finish(fig, ax, 'Figure 10.1  Every stage removes compounds. Only an audit says what it removed.')
```

The rules are also routinely misused. A rule derived from oral drugs gets applied to compounds that will be injected. A statement about *likelihood* is used as a *verdict* on one molecule. A list of substructure alerts assembled from one laboratory's assay history is treated as a law of chemistry.

This chapter implements the main filters properly, shows what they do to a library, and then does the thing that is almost never done: audits a filter against labelled data, to see what it costs in actives you will never now find.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, QED, rdMolDescriptors
from rdkit.Chem import FilterCatalog
from rdkit.Chem.FilterCatalog import FilterCatalogParams
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(1023)
```

## The rule of five and its descendants

Lipinski and colleagues looked at compounds that had reached the later stages of clinical development, and noticed that poor absorption was more likely when any of four quantities was too large {cite:p}`lipinski1997`.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'The rule of five')
for k, (name, limit, colour) in enumerate([("molecular weight", "> 500", cs.OCEAN), ("cLogP", "> 5", cs.PLUM),
                                           ("H-bond donors", "> 5", cs.SAGE), ("H-bond acceptors", "> 10", cs.CORAL)]):
    x = 15 + 24 * k
    cs.box(ax, x, 74, name, w=21, h=13, colour=colour, fontsize=9.5, wrap=18, bold=True)
    ax.text(x, 62, limit, ha="center", fontsize=12, color=colour, fontweight="bold")
cs.tip(ax, 50, 36, "Two or more of these, and oral absorption is less likely. One on its own says very little, and none of it applies to a compound that will be injected.", w=88, wrap=70)
cs.finish(fig, ax, 'Figure 10.2  Four thresholds, every one a multiple of five. Hence the name.')
```

Veber later added that oral bioavailability in rats went with having ten or fewer rotatable bonds and a polar surface area under 140 Å² {cite:p}`veber2002`.

```{code-cell} ipython3
def profile(mol):
    return {"MW": Descriptors.MolWt(mol), "cLogP": Descriptors.MolLogP(mol),
            "HBD": rdMolDescriptors.CalcNumHBD(mol), "HBA": rdMolDescriptors.CalcNumHBA(mol),
            "TPSA": rdMolDescriptors.CalcTPSA(mol),
            "RotB": rdMolDescriptors.CalcNumRotatableBonds(mol),
            "QED": QED.qed(mol)}

def rule_of_five(p):
    return int(p["MW"] > 500) + int(p["cLogP"] > 5) + int(p["HBD"] > 5) + int(p["HBA"] > 10)

def veber(p):
    return p["RotB"] <= 10 and p["TPSA"] <= 140

drugs = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "metformin": "CN(C)C(=N)NC(=N)N",
    "diphenhydramine": "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "celecoxib": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
    "cholesterol": "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
    "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
}
rows = {}
for name, smi in drugs.items():
    p = profile(Chem.MolFromSmiles(smi))
    p["Ro5 violations"] = rule_of_five(p)
    p["Veber ok"] = veber(p)
    rows[name] = p
drug_table = pd.DataFrame(rows).T
numeric = ["MW", "cLogP", "HBD", "HBA", "TPSA", "RotB", "QED", "Ro5 violations"]
drug_table[numeric] = drug_table[numeric].astype(float)
drug_table.round(2)
```

Everything in that table passes except cholesterol, whose cLogP of 7.4 breaks one rule. And cholesterol is absorbed perfectly well from food, by a route involving bile salts that the rule knows nothing about.

That is the first lesson. One violation means very little. Lipinski's own formulation was that compounds breaking **two or more** rules are less likely to be orally absorbed, and even that describes a population, not a molecule.

The second lesson is about the shape of the rule. Pass or fail throws information away: a compound of molecular weight 501 is treated exactly like one of 900, and a compound of 499 is waved through. **QED**, the quantitative estimate of drug-likeness, scores instead of judging. It combines eight properties into one number between 0 and 1, by asking how typical each value is among approved oral drugs {cite:p}`bickerton2012`.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7.4, 4.0))
order = drug_table.sort_values("QED")
colours = [CORAL if v >= 1 else OCEAN for v in order["Ro5 violations"]]
ax.barh(order.index, order.QED.astype(float), color=colours)
ax.bar_label(ax.containers[0], fmt="%.2f", padding=3, fontsize=9)
ax.set(xlabel="QED  (0 = unlike oral drugs, 1 = very like them)", xlim=(0, 1.08),
       title="QED, with rule-of-five violators in coral")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

Read the ranking, and then read it sceptically.

The small, unremarkable, orally dosed compounds score highest, which is reassuring. Glucose and metformin score low, because both are far more polar than a typical oral drug — and both are taken by mouth every day by millions of people. QED is measuring resemblance to the average approved drug, not whether a compound works.

Still, a score beats a threshold when you have more candidates than capacity, which is the usual situation. You can rank by it and work down the list.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Cyclosporin A, a cyclic peptide of molecular weight 1200 with many donors, is orally active: it hides its polar groups by internal hydrogen bonding and changes conformation between water and membrane. The "beyond rule of five" field exists because a whole class of useful molecules — macrocycles, peptides, PROTACs — sits outside the rules and works anyway.
```

## Structural alerts

The second kind of filter looks for substructures rather than properties: groups that are chemically reactive, that interfere with assays, or that an organisation's own history says lead nowhere. RDKit ships several published catalogues, and applying them is a few lines.

```{code-cell} ipython3
params = FilterCatalogParams()
for catalogue in [FilterCatalogParams.FilterCatalogs.PAINS,
                  FilterCatalogParams.FilterCatalogs.BRENK,
                  FilterCatalogParams.FilterCatalogs.NIH]:
    params.AddCatalog(catalogue)
catalog = FilterCatalog.FilterCatalog(params)
print("alert patterns loaded:", catalog.GetNumEntries())

def alerts(mol):
    return [(m.GetProp("FilterSet"), m.GetDescription()) for m in catalog.GetMatches(mol)]

suspects = {
    "quinone": "O=C1C=CC(=O)C=C1",
    "catechol": "Oc1ccccc1O",
    "Michael acceptor": "C=CC(=O)c1ccccc1",
    "aldehyde": "O=Cc1ccccc1",
    "nitro aromatic": "O=[N+]([O-])c1ccccc1",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "celecoxib": drugs["celecoxib"],
}
for name, smi in suspects.items():
    hits = alerts(Chem.MolFromSmiles(smi))
    shown = "; ".join(f"{s}:{d}" for s, d in hits[:2]) or "no alerts"
    print(f"{name:<18} {len(hits):>2} alert(s)  {shown[:72]}")
```

**PAINS** stands for pan-assay interference compounds. These are substructures that kept coming up as hits across unrelated assays in one set of screening campaigns {cite:p}`baell2010`. A compound that appears to hit every target you test it against is probably not hitting any of them.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Why a quinone hits everything')
cs.molecule(ax, 15, 62, "O=C1C=CC(=O)C=C1", w=22, h=26, label="a quinone")
for k, (text, colour) in enumerate([("swaps electrons with whatever is nearby", cs.CORAL),
                                    ("absorbs light where the assay reads it", cs.CORAL),
                                    ("reacts with protein side chains", cs.CORAL)]):
    cs.arrow(ax, (29, 66 - 2 * k), (41, 84 - 20 * k), colour=colour, curve=.08)
    cs.box(ax, 70, 84 - 20 * k, text, w=42, h=14, colour=colour, wrap=42, fontsize=9.5)
cs.tip(ax, 50, 22, "A hit containing one of these is more likely an artefact than a ligand.", w=76)
cs.finish(fig, ax, 'Figure 10.3  Interference is chemistry, not fraud: the compound really does affect the readout.')
```

Quinones and catechols are the classic examples. The **Brenk** list is a different idea: groups that are reactive, unstable or toxic enough that you would not want them in a lead compound, whatever the assay says {cite:p}`brenk2008`.

```{code-cell} ipython3
flagged = {n: s for n, s in suspects.items() if alerts(Chem.MolFromSmiles(s))}
mols = [Chem.MolFromSmiles(s) for s in flagged.values()]
legends = [f"{n}: {len(alerts(m))} alerts" for n, m in zip(flagged, mols)]
Draw.MolsToGridImage(mols, legends=legends, molsPerRow=4, subImgSize=(210, 175))
```

Two things to take from this.

First, **paracetamol is flagged**. A drug taken by hundreds of millions of people trips an alert, because its aminophenol group is the kind of thing worth a second look in a screening deck. An alert is a reason to think, not a reason to delete.

Second, alerts are **empirical**. The PAINS patterns came from a particular set of assay technologies in a particular period, and how far they generalise has been questioned in the literature {cite:p}`capuzzi2017`. They are a record of what misbehaved in one setting, not a law of chemistry.

```{admonition} ⚠️ Where alerts belong in a workflow
:class: warning
Filtering a library *before* screening, using alerts, removes compounds that might have been real. Applying alerts *after* screening, to prioritise which hits to follow up, costs nothing and catches artefacts. The second is almost always the better place.
```

## What a filter does to a library

Apply the whole stack to the synthetic library from Chapter 9 and count.

```{code-cell} ipython3
# Synthetic library: amides enumerated from building blocks, as in Chapter 9.
acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)C1CC1",
         "OC(=O)c1cccnc1", "OC(=O)CCc1ccccc1", "OC(=O)C1CCCCC1", "OC(=O)CC(C)C",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1cc(C)ccc1O", "OC(=O)c1ccc(O)c(O)c1",
         "OC(=O)C=Cc1ccccc1"]
amines = ["NCc1ccccc1", "C1COCCN1", "NC1CCCCC1", "Nc1ccccc1", "CN", "NCCO",
          "NCCc1ccccc1", "C1CCNCC1", "NCC(F)(F)F", "NCCN1CCOCC1"]
coupling = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
library = set()
for a in acids:
    for n in amines:
        for ps in coupling.RunReactants((Chem.MolFromSmiles(a), Chem.MolFromSmiles(n))):
            p = ps[0]
            if not Chem.SanitizeMol(p, catchErrors=True):
                library.add(Chem.MolToSmiles(p))
library = sorted(library)

records = []
for smi in library:
    m = Chem.MolFromSmiles(smi)
    p = profile(m)
    p.update({"smiles": smi, "Ro5": rule_of_five(p), "Veber": veber(p),
              "alerts": len(alerts(m))})
    records.append(p)
lib = pd.DataFrame(records)

stages = {
    "enumerated": np.ones(len(lib), bool),
    "Ro5 ≤ 1 violation": lib.Ro5 <= 1,
    "+ Veber": (lib.Ro5 <= 1) & lib.Veber,
    "+ QED ≥ 0.5": (lib.Ro5 <= 1) & lib.Veber & (lib.QED >= 0.5),
    "+ no alerts": (lib.Ro5 <= 1) & lib.Veber & (lib.QED >= 0.5) & (lib.alerts == 0),
}
counts = pd.Series({k: int(v.sum()) for k, v in stages.items()})
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.barh(list(counts.index), counts.values, color=[OCEAN, OCEAN, OCEAN, SAGE, PLUM])
ax.bar_label(ax.containers[0], padding=3)
ax.invert_yaxis()
ax.set(xlabel="compounds surviving", xlim=(0, len(lib) * 1.12),
       title=f"A filter cascade applied to {len(lib)} enumerated amides")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

Look at how little happens. The property filters remove nothing at all, and only the structural alerts take a meaningful bite.

That is not a bug in the code. It is what these filters do to a library built from ordinary, commercially available building blocks. The rules were derived from compounds like these, and vendors stock building blocks that make compounds like these. A library enumerated from a catalogue is drug-like before anyone filters it, and running a drug-likeness cascade over it is mostly ceremony.

Filters earn their keep on libraries that are not already drug-like: combinatorial explosions, generative output (Chapter 25), natural-product collections. And the only honest way to know whether a cascade is helping is to measure what it removes. That is a question about the actives, and answering it needs labels.

## Auditing a filter on labelled data

Treat the filter as a classifier. It predicts "worth testing"; the assay says "active". Then the usual questions apply: how many actives did it keep, and how much did it enrich the set?

```{code-cell} ipython3
# Synthetic labels: activity simulated from a known rule, written for this example.
# Truth: activity rises with an aromatic amide and a modest logP, plus noise.
feature = (lib.cLogP.clip(0, 4) / 4
           + 0.5 * lib.smiles.str.contains("F").astype(float)
           - 0.4 * (lib.TPSA > 60).astype(float))
probability = 1 / (1 + np.exp(-(3 * (feature - feature.mean()) / feature.std())))
lib["active"] = rng.random(len(lib)) < 0.25 * probability / probability.mean() * 0.4
print(f"{lib.active.sum()} actives among {len(lib)} compounds "
      f"({lib.active.mean():.1%} hit rate)")

def audit(mask, name):
    kept, total = mask.sum(), len(lib)
    actives_kept = lib.active[mask].sum()
    hit_rate = lib.active[mask].mean() if kept else np.nan
    return {"filter": name, "kept": int(kept), "kept %": 100 * kept / total,
            "actives kept": int(actives_kept),
            "recall %": 100 * actives_kept / lib.active.sum(),
            "hit rate %": 100 * hit_rate,
            "enrichment": hit_rate / lib.active.mean() if kept else np.nan}

audit_table = pd.DataFrame([audit(m, k) for k, m in stages.items()]).set_index("filter")
audit_table.round(1)
```

This is the table that should accompany every filter and almost never does. Two columns carry it.

**Recall** is the share of actives that survived the filter. If it is 90 %, you kept nine actives in ten.

**Enrichment** is how much richer the surviving set is than the library was. An enrichment of 2 means a hit rate twice as high as before, so you find twice as much per assay.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'What a filter is for, and how to tell whether it worked')
for y, head, kept, recall, verdict, colour, picture in [(74, "halves the library, keeps 90% of actives", "50% kept", "90% recall", "real work", cs.SAGE, "tick"),
                                                        (34, "halves the library, keeps 50% of actives", "50% kept", "50% recall", "no better than a coin", cs.CORAL, "cross")]:
    cs.box(ax, 30, y, head, w=44, h=16, colour=colour, wrap=42, fontsize=10, bold=True)
    cs.icon(ax, 62, y, picture, size=4.4, colour=colour)
    ax.text(68, y, verdict, va="center", fontsize=11, color=colour, fontweight="bold")
cs.tip(ax, 50, 12, "Both look equally principled from the outside. Only the audit tells them apart.", w=82)
cs.finish(fig, ax, 'Figure 10.4  A filter is worth running only if the actives survive it better than the rest.')
```

On this library the first three stages have an enrichment of exactly 1.0, because they remove almost nothing. The alert stage removes about a sixth of the library and raises the hit rate by roughly a tenth, at the cost of one active. With these labels, the cascade is barely worth running.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.plot(audit_table["kept %"], audit_table["recall %"], marker="o", color=OCEAN, lw=2)
for name, row in audit_table.iterrows():
    ax.annotate(name, (row["kept %"], row["recall %"]), textcoords="offset points",
                xytext=(6, -10), fontsize=8.5)
ax.plot([0, 100], [0, 100], color="#c9d4da", ls="--", lw=1.2)
ax.text(62, 55, "random selection", color="#7b8a94", fontsize=9, rotation=32)
ax.set(xlabel="% of library kept", ylabel="% of actives kept",
       title="What each stage of the cascade costs", xlim=(0, 105), ylim=(0, 105))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

Points above the diagonal are better than random; points on it are not. Here the curve hugs the top-right corner and then drops slightly: the cascade keeps nearly everything, and what it does remove is no more likely to be inactive than average. Published filters are tuned to separate drug-like from non-drug-like chemistry, not to find actives within a series that is already drug-like — and this plot is how you find that out before, rather than after, discarding half your compounds.

```{admonition} 📊 A synthetic audit is a method, not a result
:class: data-note
The activity labels here were generated by a rule this notebook defines, so the numbers say nothing about real chemistry. What transfers is the procedure: run your filter against whatever labelled data you have — historical screens, a public activity set, even a small pilot — and report recall and enrichment before you apply it to anything that matters.
```

```{admonition} Summary
:class: tip
- The rule of five is a statement about populations of orally dosed compounds, and about *two or more* violations. One violation means little, and nothing in the rule applies to compounds given by other routes.
- Veber's rotatable-bond and TPSA criteria, lead-likeness rules and the rule of three are the same idea at different stages; beyond-rule-of-five chemistry exists and works.
- QED scores rather than judges, which is more useful than a threshold when you must rank.
- Structural alerts (PAINS, Brenk, NIH) are empirical, derived from particular assays in particular periods. Use them to scrutinise hits, not to sieve libraries.
- Approved drugs trip alerts. An alert is a reason to look closely, not a verdict.
- Audit any filter against labelled data and report what share of the library it keeps, what share of the actives it keeps, and the enrichment. A filter that is no better than random selection is worse than none, because it looks principled.
```

## Exercises

**★ 1.** Compute rule-of-five violations and QED for ten compounds of your choice, and find one that passes every rule while having a low QED. Explain what QED is seeing that the rules are not.

**★ 2.** Which of the alert catalogues (PAINS, Brenk, NIH) flags the most compounds in the chapter's synthetic library? Report the three most frequently matched patterns and draw a molecule matching each.

**★★ 3.** Implement the rule of three for fragment screening (MW ≤ 300, cLogP ≤ 3, HBD ≤ 3, HBA ≤ 3, rotatable bonds ≤ 3) and apply it to the library. How many compounds qualify as fragments, and what does their property distribution look like compared with the whole set?

**★★ 4.** Build a filter cascade of your own with four stages and plot the kept-versus-recall curve for it on the chapter's synthetic labels. Order the stages differently and show that the final set is the same but the curve is not.

**★★★ 5.** Generate three synthetic activity models — one where actives are concentrated in rule-of-five space, one where they are spread uniformly, and one where they are concentrated outside it — and report what the same cascade does to each. Write a paragraph on what this implies about applying published filters to a new target class.

**★★★ 6.** Take the paracetamol alert from this chapter, find the exact pattern that matched, and argue for or against removing compounds matching it from a screening library. Support your argument with the number of approved drugs you can find that would also be removed.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
These filters are the cheapest stage of the virtual screening cascade in Chapter 21, where enrichment is the measure that matters. The habit built here — never apply a filter without measuring what it costs in actives — is the same habit that Chapter 19 applies to data splits and Chapter 22 to prediction thresholds.
```
