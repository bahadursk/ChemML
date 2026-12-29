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

Two questions run through all of applied cheminformatics.

*Does this molecule contain that?* This is the **substructure** question. It is how you find every compound in a collection that carries a particular scaffold, a reactive group or a known liability.

*What would this become?* This is the **reaction** question. It is how virtual libraries get enumerated, how retrosynthesis tools work backwards, and how a chemist's "what if we put a fluorine there" turns into ten thousand structures to score.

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
fig, ax = cs.scheme(9.6, 4.5, 'Two questions, one kind of machinery')
cs.icon(ax, 12, 72, "magnifier", size=8, colour=cs.OCEAN)
cs.box(ax, 40, 72, "does this molecule contain that?", w=34, h=15, colour=cs.OCEAN, bold=True, wrap=32)
cs.detail(ax, 40, 62, "find the hits in a collection", colour=cs.OCEAN, wrap=34)
cs.molecule(ax, 78, 72, "CC(=O)Oc1ccccc1C(=O)O", w=22, h=22, highlight="C(=O)[OH]")
cs.icon(ax, 12, 30, "gear", size=8, colour=cs.CORAL)
cs.box(ax, 40, 30, "what would this become?", w=34, h=15, colour=cs.CORAL, bold=True, wrap=32)
cs.detail(ax, 40, 20, "build the products", colour=cs.CORAL, wrap=34)
cs.molecule(ax, 78, 30, "O=C(NCc1ccccc1)c1ccccc1", w=24, h=22, highlight="C(=O)N", highlight_colour=cs.CORAL)
cs.finish(fig, ax, 'Figure 7.1  Both questions are answered by matching a pattern onto a graph.')
```

Both rest on the same machinery, and both are easy to get subtly wrong in ways that produce an answer rather than an error. A query drawn as a saturated ring will not find the aromatic version. A reaction template that matches twice on a symmetrical substrate hands you the same product twice. A library enumerated without checking contains structures no chemist would attempt, and they will be scored, ranked and reported along with the rest.

So this chapter spends as much effort on checking the output as on producing it.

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

"Is this compound in my collection?" sounds like one question. It is three, and they give different answers.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, 'Three ways to ask whether a compound is in your collection')
for x, name, says, hits, colour in [(16, "exact", "the same molecule, atom for atom", "1 hit", cs.OCEAN),
                                    (50, "substructure", "contains this piece somewhere", "3 hits", cs.CORAL),
                                    (84, "same scaffold", "built on the same ring system", "6 hits", cs.PLUM)]:
    cs.box(ax, x, 78, name, w=26, h=13, colour=colour, bold=True, fontsize=11)
    cs.detail(ax, x, 68, says, colour=colour, wrap=26)
    ax.text(x, 54, hits, ha="center", fontsize=11, color=colour, fontweight="bold")
cs.molecule(ax, 16, 32, "OC(=O)c1ccccc1", w=20, h=22, label="benzoic acid only")
cs.molecule(ax, 50, 32, "CC(=O)Oc1ccccc1C(=O)O", w=22, h=22, highlight="OC(=O)c1ccccc1", highlight_colour=cs.CORAL, label="aspirin too")
cs.molecule(ax, 84, 32, "CC(C)Cc1ccc(cc1)C(C)C(=O)O", w=24, h=22, highlight="c1ccccc1", highlight_colour=cs.PLUM, label="ibuprofen too")
cs.finish(fig, ax, 'Figure 7.2  The same library, searched three ways, with benzoic acid as the query.')
```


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

**Exact matching** found one compound, because only benzoic acid is benzoic acid.

**Substructure matching** found three: aspirin, salicylic acid and benzoic acid itself. Each contains a benzene ring with a carboxylic acid attached directly to it. Ibuprofen did not qualify, and the reason is worth seeing: its acid group sits one carbon away from the ring, so the pattern does not fit.

**Bemis–Murcko scaffold** matching found six. A scaffold is what is left when you strip the side chains away and keep only the ring systems and whatever links them {cite:p}`bemis1996`. Every compound here built around a benzene ring reduces to the same bare ring, so they all group together. That is far too coarse for this question and exactly right for a different one: how many distinct chemotypes does a screening library contain? Chapter 12 uses it that way.

```{code-cell} ipython3
scaffold_counts = pd.Series(scaffolds).value_counts()
print(scaffold_counts.to_string())
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in scaffold_counts.index],
                     legends=[f"{n} compound(s)" for n in scaffold_counts.values],
                     molsPerRow=4, subImgSize=(200, 160))
```

Three distinct scaffolds in eight compounds, and six of the eight share one. Everything built on a benzene ring — aspirin, salicylic and benzoic acid, paracetamol, ibuprofen and phenyl acetate — reduces to the same bare ring, because the scaffold keeps only ring systems and the linkers between them. Cyclohexanecarboxylic acid reduces to cyclohexane, and nicotine keeps both of its rings and the bond joining them. The coarseness is the point: it makes scaffolds useless for telling an acid from an ester, and exactly right for asking how many distinct chemotypes a screening library contains.

### Where substructure queries go wrong

Here is the mistake that costs people an afternoon.

A query built with `MolFromSmiles` is a *molecule* being used as a pattern, and it carries the aromaticity of exactly what you typed. A query built with `MolFromSmarts` is a question, and a question can be deliberately vague.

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

The first two rows are the trap, and they are symmetrical. A benzene query does not find cyclohexane. A cyclohexane query does not find benzene. As far as matching is concerned, an aromatic carbon and an aliphatic carbon are different kinds of atom, as different as carbon and nitrogen.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'Why a search returns nothing')
cs.molecule(ax, 20, 62, "c1ccccc1", w=20, h=24, label="query: c1ccccc1")
for x, smiles, name, ok in [(55, "C1CCCCC1", "cyclohexane", False), (85, "c1ccncc1", "pyridine", False)]:
    cs.molecule(ax, x, 62, smiles, w=20, h=24, label=name)
    cs.icon(ax, x + 13, 66, "cross", size=3.4, colour=cs.CORAL)
cs.arrow(ax, (31, 62), (43, 62), colour=cs.CORAL, dashed=True, label="no match", label_offset=5)
cs.tip(ax, 50, 26, "Write [#6] for a carbon of any kind, or [r6] for any atom in a six-ring, when you mean either.", w=88)
cs.finish(fig, ax, 'Figure 7.3  Aromatic and aliphatic atoms do not match each other. This is the usual reason a search finds nothing.')
```

The third query avoids the problem. Written in SMARTS, `[#6]` means "a carbon, aromatic or not", so it matches all four targets. The fourth, `[r6]`, matches any atom that sits in a six-membered ring, whatever it is made of.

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

By default, matching **ignores stereochemistry**. A query drawn as one enantiomer matches the other one, and matches the compound with no configuration at all.

Is that wrong? Not always. If you are looking for a chemotype, you want both enantiomers. If you are looking for one specific isomer, because only one of them is active, you do not. Chapter 1 went to trouble to keep configuration in your data; `useChirality=True` is how you ask the search to use it.

## Reactions as templates

A reaction in RDKit is written as a template: a pattern for what goes in, then `>>`, then a pattern for what comes out. The numbers after the colons are **atom maps**, and they are the heart of it.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'How a reaction template works')
ax.text(50, 88, "[C:1](=[O:2])[OX2H1]  .  [N:3]   >>   [C:1](=[O:2])[N:3]", ha="center", fontsize=12, color=cs.INK, fontweight="bold")
cs.detail(ax, 50, 80, "the same label before and after means the same atom, with everything attached to it", wrap=72, fontsize=9.5)
cs.molecule(ax, 16, 48, "OC(=O)c1ccccc1", w=22, h=24, highlight="C(=O)[OH]", label="acid")
ax.text(33, 48, "+", ha="center", va="center", fontsize=16, color=cs.INK)
cs.molecule(ax, 46, 48, "NCc1ccccc1", w=20, h=24, highlight="[NX3;H2]", highlight_colour=cs.SAGE, label="amine")
cs.arrow(ax, (58, 48), (68, 48))
cs.molecule(ax, 85, 48, "O=C(NCc1ccccc1)c1ccccc1", w=26, h=24, highlight="C(=O)N", label="amide")
cs.finish(fig, ax, 'Figure 7.4  Atom 1 keeps its ring on the way through, because the label says it is the same atom.')
```

`RunReactants` applies the template to a tuple of reactants and hands back the products.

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

Three details decide whether a template behaves.

**The atom maps carry substituents across.** `[C:1]` in the product is the same carbon as `[C:1]` in the reactant, and it arrives with the benzene ring still attached, even though the template never mentions a ring.

**The exclusions keep it honest.** The two conditions on the amine, `!$(N=*)` and `!$(N[C]=[O,S,N])`, stop the template firing on an imine or on a nitrogen that is already an amide. Without them, an enumeration fills up with products that could not be made.

**Products come out unsanitised.** RDKit has built a graph, not yet a molecule: the ring information and aromaticity are not worked out. Call `SanitizeMol` yourself before you compute anything from the product.

```{code-cell} ipython3
symmetrical = Chem.MolFromSmiles("OC(=O)c1ccc(C(=O)O)cc1")      # terephthalic acid
sets = amide_coupling.RunReactants((symmetrical, amine))
smiles = {Chem.MolToSmiles(p[0]) for p in sets}
print(f"{len(sets)} product sets, {len(smiles)} distinct products")
for s in smiles:
    print(" ", s)
```

Terephthalic acid has two identical acid groups, so the template found two ways to match and returned two product sets. But the two products are the same molecule; the only difference is which end of the symmetrical molecule reacted.

So deduplicate on canonical SMILES. It is not optional. Without it, both the size of your library and its composition are wrong, and the error grows with every symmetrical building block you add.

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

Twenty combinations gave twenty products, because every pairing worked and no two products coincided.

Do not expect that. When a template cannot fire on a pair, `RunReactants` returns an empty list and says nothing about it. Your library is then smaller than the grid you think you enumerated, and the missing rows are invisible. Print the two numbers side by side every time, as the cell above does.

```{code-cell} ipython3
show = lib.head(10)
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in show["product"]],
                     legends=[f"{r.acid} + {r.amine}" for r in show.itertuples()],
                     molsPerRow=5, subImgSize=(210, 170))
```

## Checking that the products make sense

An enumerated library is not a set of compounds. It is a hypothesis about what could be made, and it deserves the same scepticism as any other model output. Three automatic checks catch most of the nonsense: does it parse, is it a sensible size, is it absurdly greasy.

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

Both of these enumerated happily, and neither is a sensible one-step synthesis.

Oxalic acid has two acid groups one bond apart; the diamine has two nitrogens on neighbouring carbons. In a flask, each would react at either site, and you would get a mixture, or a polymer, or a ring the template has never heard of. Nothing in the output hints at any of that.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'What a template does not know')
for k, (text, colour) in enumerate([("which site reacts first", cs.CORAL), ("whether a group needs protecting", cs.CORAL),
                                    ("whether the yield is 90% or 0%", cs.CORAL), ("whether a ring forms instead", cs.CORAL)]):
    cs.icon(ax, 20, 80 - 16 * k, "cross", size=3.4, colour=colour)
    ax.text(25, 80 - 16 * k, text, va="center", fontsize=10.5, color=cs.INK)
cs.box(ax, 78, 58, "a template says only:\nthese bonds break,\nthose bonds form", w=30, h=24, colour=cs.OCEAN, bold=True, wrap=28, fontsize=10)
cs.icon(ax, 78, 84, "gear", size=7, colour=cs.OCEAN)
cs.tip(ax, 50, 20, "The gap between “the template fired” and “a chemist can make it” is where virtual libraries lose credibility.", w=90)
cs.finish(fig, ax, 'Figure 7.5  A template encodes a change in connectivity. Everything else is your job.')
```

Chapter 21 comes back to this when triaging screening hits, and Chapter 25 to the synthesisability scores that try to put a number on it.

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
