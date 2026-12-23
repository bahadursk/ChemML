---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Substructure Search and Reactions in Code

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 1–6, especially the SMARTS of Chapter 2.
```

Two questions run through all of applied cheminformatics. *Does this molecule contain that?* — the substructure question, which is how you find the compounds in a collection that carry a warhead, a scaffold or a liability. And *what would this become?* — the reaction question, which is how virtual libraries are enumerated, how retrosynthesis tools work backwards, and how a medicinal chemist's "what if we put a fluorine there" becomes ten thousand structures to score.

Both are built on graph matching, and both are easy to get subtly wrong. A query drawn as a saturated ring will not find the aromatic version. A reaction template that matches twice on a symmetrical substrate produces products you did not intend. A library enumerated without checking produces structures that no chemist would attempt and that will nonetheless be scored, ranked and reported. This chapter does each operation carefully and spends as much effort on checking the output as on generating it.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
import pandas as pd
import matplotlib.pyplot as plt
import time

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
```

## Three kinds of matching

"Is this compound in my collection?" has three different answers depending on what you mean.

```{code-cell} ipython3
library = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "salicylic acid": "OC(=O)c1ccccc1O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "benzoic acid": "OC(=O)c1ccccc1",
    "phenyl acetate": "CC(=O)Oc1ccccc1",
    "cyclohexanecarboxylic acid": "OC(=O)C1CCCCC1",
    "nicotine": "CN1CCC[C@H]1c1cccnc1",
}
mols = {n: Chem.MolFromSmiles(s) for n, s in library.items()}
query = Chem.MolFromSmiles("OC(=O)c1ccccc1")        # benzoic acid

exact = [n for n, m in mols.items() if Chem.MolToSmiles(m) == Chem.MolToSmiles(query)]
sub = [n for n, m in mols.items() if m.HasSubstructMatch(query)]
scaffolds = {n: Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) for n, m in mols.items()}
same_scaffold = [n for n, s in scaffolds.items()
                 if s == Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(query))]

print("exact match      :", exact)
print("substructure     :", sub)
print("same scaffold    :", same_scaffold)
```

Exact matching finds one compound. Substructure matching finds every molecule containing a benzene ring with a carboxylic acid attached — aspirin, salicylic acid and benzoic acid itself, but not ibuprofen, whose acid is one carbon away from the ring. **Bemis–Murcko scaffold** matching strips side chains down to the ring systems and the linkers between them {cite:p}`bemis1996`, so it groups every benzene-cored compound together, which is far too coarse here and exactly right when you want to count the distinct chemotypes in a screening library (Chapter 12).

```{code-cell} ipython3
scaffold_counts = pd.Series(scaffolds).value_counts()
print(scaffold_counts.to_string())
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in scaffold_counts.index],
                     legends=[f"{n} compound(s)" for n in scaffold_counts.values],
                     molsPerRow=4, subImgSize=(200, 160))
```

Three distinct scaffolds in eight compounds, and six of the eight share one. Everything built on a benzene ring — aspirin, salicylic and benzoic acid, paracetamol, ibuprofen and phenyl acetate — reduces to the same bare ring, because the scaffold keeps only ring systems and the linkers between them. Cyclohexanecarboxylic acid reduces to cyclohexane, and nicotine keeps both of its rings and the bond joining them. The coarseness is the point: it makes scaffolds useless for telling an acid from an ester, and exactly right for asking how many distinct chemotypes a screening library contains.

### Where substructure queries go wrong

A query built with `MolFromSmiles` is a *molecule* used as a pattern, and it carries the aromaticity of what you typed. A query built with `MolFromSmarts` is a pattern language, and can be deliberately vague.

```{code-cell} ipython3
targets = {"benzene": "c1ccccc1", "cyclohexane": "C1CCCCC1",
           "cyclohexene": "C1=CCCCC1", "pyridine": "c1ccncc1"}
queries = {
    "SMILES c1ccccc1 (aromatic)": Chem.MolFromSmiles("c1ccccc1"),
    "SMILES C1CCCCC1 (saturated)": Chem.MolFromSmiles("C1CCCCC1"),
    "SMARTS [#6]1[#6][#6][#6][#6][#6]1 (any carbon 6-ring)":
        Chem.MolFromSmarts("[#6]1[#6][#6][#6][#6][#6]1"),
    "SMARTS [r6] (any atom in a 6-ring)": Chem.MolFromSmarts("[r6]"),
}
table = pd.DataFrame({qname: {tname: Chem.MolFromSmiles(t).HasSubstructMatch(q)
                              for tname, t in targets.items()}
                      for qname, q in queries.items()})
table.T
```

The first two rows are the trap. A benzene query does not match cyclohexane and a cyclohexane query does not match benzene, because aromatic and aliphatic atoms are different atom types as far as matching is concerned — this is the single most common reason a substructure search "mysteriously" returns nothing. The third query, written in SMARTS with `[#6]` meaning "a carbon of any kind", matches all four. The fourth matches any atom that sits in a six-membered ring.

```{code-cell} ipython3
amine = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]")      # primary or secondary amine, not amide
chiral_q = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
racemate = Chem.MolFromSmiles("CC(N)C(=O)O")
enantiomer = Chem.MolFromSmiles("C[C@@H](N)C(=O)O")
print("ignoring chirality (the default):",
      enantiomer.HasSubstructMatch(chiral_q),
      racemate.HasSubstructMatch(chiral_q))
print("with useChirality=True        :",
      enantiomer.HasSubstructMatch(chiral_q, useChirality=True),
      racemate.HasSubstructMatch(chiral_q, useChirality=True))
```

By default matching **ignores stereochemistry**, so an (*R*) query matches the (*S*) compound. That default is right for finding a chemotype and wrong for finding a specific isomer, and since Chapter 1 went to such trouble to preserve configuration it is worth passing `useChirality=True` deliberately when it matters.

## Reactions as templates

A reaction in RDKit is a SMARTS-like template with the atoms mapped: `[C:1](=[O:2])[OH]>>[C:1](=[O:2])Cl` says "an acid becomes an acid chloride, and these atoms are the same atoms before and after". `RunReactants` applies it.

```{code-cell} ipython3
amide_coupling = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
acid = Chem.MolFromSmiles("OC(=O)c1ccccc1")
amine = Chem.MolFromSmiles("NCc1ccccc1")
products = amide_coupling.RunReactants((acid, amine))
print(f"{len(products)} product set(s)")
product = products[0][0]
Chem.SanitizeMol(product)
print("product:", Chem.MolToSmiles(product))
Draw.MolsToGridImage([acid, amine, product], legends=["acid", "amine", "amide"],
                     molsPerRow=3, subImgSize=(220, 180))
```

Three details decide whether a template behaves. The **atom maps** carry substituents across: `[C:1]` in the product is the same carbon, with whatever was attached to it. The **exclusions** in the amine query — `!$(N=*)` and `!$(N[C]=[O,S,N])` — stop the template firing on an imine or an existing amide, which is the kind of thing that makes an enumerated library full of impossible products. And **products are not sanitised** when they come out, so you must do it yourself before computing anything.

```{code-cell} ipython3
symmetrical = Chem.MolFromSmiles("OC(=O)c1ccc(C(=O)O)cc1")      # terephthalic acid
sets = amide_coupling.RunReactants((symmetrical, amine))
smiles = {Chem.MolToSmiles(p[0]) for p in sets}
print(f"{len(sets)} product sets, {len(smiles)} distinct products")
for s in smiles:
    print(" ", s)
```

A diacid has two sites, so the template fires twice and returns the same product twice — once for each way of matching. Deduplicating on canonical SMILES is not optional; without it, your library's size and its composition are both wrong.

## Enumerating a small library

With the template checked, enumeration is a double loop and a careful filter.

```{code-cell} ipython3
acids = {"benzoic": "OC(=O)c1ccccc1", "4-F-benzoic": "OC(=O)c1ccc(F)cc1",
         "cyclopropane-COOH": "OC(=O)C1CC1", "nicotinic": "OC(=O)c1cccnc1"}
amines = {"benzylamine": "NCc1ccccc1", "morpholine": "C1COCCN1",
          "cyclohexylamine": "NC1CCCCC1", "aniline": "Nc1ccccc1",
          "methylamine": "CN"}

rows, seen = [], set()
for a_name, a_smi in acids.items():
    for n_name, n_smi in amines.items():
        for product_set in amide_coupling.RunReactants(
                (Chem.MolFromSmiles(a_smi), Chem.MolFromSmiles(n_smi))):
            p = product_set[0]
            if Chem.SanitizeMol(p, catchErrors=True):
                continue                                   # a product that is not a molecule
            smi = Chem.MolToSmiles(p)
            if smi in seen:
                continue
            seen.add(smi)
            rows.append({"acid": a_name, "amine": n_name, "product": smi,
                         "MW": Descriptors.MolWt(p), "cLogP": Descriptors.MolLogP(p),
                         "TPSA": rdMolDescriptors.CalcTPSA(p),
                         "HBD": rdMolDescriptors.CalcNumHBD(p)})
lib = pd.DataFrame(rows)
print(f"{len(acids)} acids x {len(amines)} amines = {len(acids) * len(amines)} combinations "
      f"-> {len(lib)} distinct products")
lib.head(8).round(2)
```

Twenty combinations give twenty products here because every pairing is productive and none collides. That will not always be true: a template that cannot fire on a given pair returns nothing at all, silently, and your library is then smaller than the grid you think you enumerated. Print the comparison every time.

```{code-cell} ipython3
show = lib.head(10)
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in show["product"]],
                     legends=[f"{r.acid} + {r.amine}" for r in show.itertuples()],
                     molsPerRow=5, subImgSize=(210, 170))
```

## Checking that the products make sense

An enumerated library is a hypothesis about what could be made, and it needs the same scepticism as any other model output. Three checks catch most of the nonsense.

```{code-cell} ipython3
checks = pd.DataFrame({
    "parses": [Chem.MolFromSmiles(s) is not None for s in lib["product"]],
    "MW under 500": lib.MW < 500,
    "cLogP under 5": lib.cLogP < 5,
    "no duplicate": ~lib["product"].duplicated(),
})
print(checks.all(axis=1).sum(), "of", len(lib), "products pass every check\n")
print(checks.mean().mul(100).round(0).astype(int).astype(str).add("%").to_string())

fig, ax = plt.subplots(figsize=(6.4, 4.2))
sc = ax.scatter(lib.MW, lib.cLogP, c=lib.TPSA, cmap="viridis", s=70,
                edgecolor="white", linewidth=0.6)
ax.axvline(500, color=CORAL, ls="--", lw=1.2)
ax.axhline(5, color=CORAL, ls="--", lw=1.2)
ax.set(xlabel="molecular weight", ylabel="cLogP",
       title=f"The enumerated library ({len(lib)} amides)")
plt.colorbar(sc, label="TPSA / Å$^2$")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

Every product here is small and unremarkable, which is what you expect from small building blocks. The checks matter because enumerations usually are not: couple a long-chain acid to a bulky amine and half the library crosses the drug-likeness lines of Chapter 10 while still looking perfectly reasonable as SMILES.

The fourth check is the one no code can do for you.

```{code-cell} ipython3
suspicious = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
awkward_pairs = [("OC(=O)C(=O)O", "NC"),          # oxalic acid: two acids, one carbon apart
                 ("OC(=O)c1ccccc1O", "Nc1ccccc1N")]   # salicylic acid + a diamine
for a, n in awkward_pairs:
    out = suspicious.RunReactants((Chem.MolFromSmiles(a), Chem.MolFromSmiles(n)))
    distinct = {Chem.MolToSmiles(p[0]) for p in out}
    print(f"{a:<18} + {n:<12} -> {len(out)} matches, {len(distinct)} distinct")
    for s in distinct:
        print("   ", s)
```

Both of these enumerate happily and neither is a sensible single-step synthesis: the diamine can react at either nitrogen, the diacid at either carbonyl, and in a flask you would get a mixture, polymer, or an intramolecular product the template knows nothing about. Templates encode *connectivity change*, not feasibility, selectivity, protecting groups or yield. Chapter 21 returns to this when triaging screening hits, and Chapter 25 to the synthesisability scores that try to put a number on it.

```{admonition} ⚗️ Chemistry note
:class: chem-note
The gap between "a template fires" and "a chemist can make it" is where most published virtual libraries lose their credibility. The honest way to present an enumerated set is with the building blocks named, the template written out, and a statement of what the template does not model.
```

```{admonition} Summary
:class: tip
- Exact, substructure and scaffold matching answer three different questions; Bemis–Murcko scaffolds group compounds by ring system and linker.
- Aromatic and aliphatic atoms are different atom types in matching: a benzene query will not find cyclohexane. Use SMARTS such as `[#6]` or `[r6]` when you mean "either".
- Substructure matching ignores stereochemistry unless you pass `useChirality=True`.
- Reaction SMARTS maps atoms from reactants to products; exclusions in the query stop templates firing on groups you did not mean.
- `RunReactants` returns one product set per match, so symmetrical substrates give duplicates — always deduplicate on canonical SMILES, and always sanitise products before computing anything.
- Compare the number of products with the number of combinations: a template that cannot fire fails silently.
- A template encodes connectivity change only. Feasibility, selectivity and yield are not modelled, and must be stated rather than assumed.
```

## Exercises

**★ 1.** Find every molecule in the chapter's library that contains a phenol, using a SMARTS you write yourself. Check your answer against the structures by drawing the hits with the matching atoms highlighted.

**★ 2.** Compute Bemis–Murcko scaffolds for fifteen drugs of your choice and report how many distinct scaffolds there are. Draw the three most common.

**★★ 3.** Write a reaction template for reductive amination (an aldehyde or ketone plus a primary or secondary amine giving an amine). Add the exclusions needed to stop it firing on an amide or an ester, and demonstrate with at least two cases that should and two that should not react.

**★★ 4.** Enumerate a library from four aldehydes and four amines with your template from Exercise 3. Report combinations attempted, product sets returned, distinct products, and how many pass a molecular-weight and cLogP filter.

**★★★ 5.** Take a symmetrical substrate with three identical reactive sites and show how many product sets `RunReactants` returns. Then write a function that returns only the distinct products, and extend it to return the *doubly* reacted product as well by running the template a second time on its own output.

**★★★ 6.** Build a small set of ten enumerated products and write an honest one-page report on them: the template used, what it assumes, what it cannot model, the property distribution, and which three products you would actually ask a chemist to attempt, with reasons.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Enumerated libraries are where virtual screening (Chapter 21) gets its candidates and where generative models (Chapter 25) are benchmarked. The substructure filters here become the structural alerts of Chapter 10, and the scaffold assignment becomes the scaffold split of Chapter 19 — the split that decides whether a model's reported accuracy means anything.
```
