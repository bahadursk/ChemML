---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Molecules as Text: SMILES and the Molecular Graph

```{admonition} 🔵 Foundations · basic Python is enough
:class: track-1
You need only lists, dictionaries, loops and functions. Everything about chemistry in code starts here.
```

A chemist draws a molecule. A computer stores a graph. Between those two pictures sits a line of text, and this chapter is about that line. **SMILES** — the Simplified Molecular Input Line Entry System — writes a structure as a short string such as `CC(=O)Oc1ccccc1C(=O)O`, and that string is what travels through databases, spreadsheets, web forms and machine-learning pipelines {cite:p}`weininger1988`. Almost every workflow in this book begins by turning text into a molecule object and ends by turning a molecule object back into text, so the fidelity of that round trip decides whether the rest of the analysis means anything. A duplicated compound that two suppliers spelled differently will inflate a similarity score; a lost stereocentre will make two mirror-image drugs look like one; a silently rejected string will quietly shrink a dataset by five per cent and nobody will notice.

This chapter takes SMILES apart, one piece at a time. You will learn to read the grammar well enough to write strings by hand and to work out what an unfamiliar one means. You will turn text into RDKit molecules and back again. You will see why a *canonical* form is the only safe way to compare structures as strings, and how to keep stereochemistry instead of losing it. Then you will look underneath the text, at the graph itself: the atoms, the bonds and the adjacency matrix that every descriptor and every graph neural network in later chapters is computed from. The chapter ends with the unglamorous but essential job of checking a column of strings that arrived from somewhere else, which is how most real projects actually begin.

The picture below is the whole chapter in one view. Read it left to right: text comes in, a toolkit turns it into an object, and that object is really two tables of numbers. Everything else in this book sits to the right of that last arrow.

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
fig, ax = cs.scheme(9.6, 5.0, 'From a line of text to something a model can read')
steps = [(12, "document", "text\nCC(=O)Oc1ccccc1C(=O)O", cs.OCEAN), (37, None, "a molecule object: atoms, bonds, rings", cs.SAGE),
         (62, "database", "an atom table and a bond table", cs.PLUM), (87, "chart", "numbers: descriptors, fingerprints, graphs", cs.CORAL)]
for x, picture, text, colour in steps:
    if picture:
        cs.icon(ax, x, 78, picture, size=7.5, colour=colour)
    cs.box(ax, x, 48, text, w=19, h=20, colour=colour, wrap=17, fontsize=9)
cs.molecule(ax, 37, 78, "CC(=O)Oc1ccccc1C(=O)O", w=20, h=24)
for x, label in [(22, "parse"), (47, "read off"), (72, "compute")]:
    cs.arrow(ax, (x, 48), (x + 5, 48), label=label, label_offset=5)
cs.tip(ax, 50, 22, "The first arrow is the one that fails quietly: a bad string gives None, not an error.", w=84)
cs.finish(fig, ax, 'Figure 1.1  The pipeline every chapter of this book sits inside.')
```

The imports below are the working set for the whole chapter: RDKit's core `Chem` module, its drawing tools, NumPy and pandas for tables, and Matplotlib for figures. Setting `ipython_useSVG` makes structures render as sharp vector drawings rather than bitmaps. The last two imports load this book's own drawing helpers, which produce the schemes and the soft "cartoon" structures you will see throughout.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D, IPythonConsole
from rdkit import RDLogger
from IPython.display import SVG
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from chemml_schemes import (OCEAN, CORAL, SAGE, PLUM, INK, scheme, box, arrow,
                            note, chip, bracket, band, detail, finish, cartoon,
                            cartoon_row)

IPythonConsole.ipython_useSVG = True
IPythonConsole.molSize = (340, 250)
print("RDKit", Chem.rdBase.rdkitVersion)
```

## How a SMILES string encodes a graph

Imagine walking around a molecule with a pencil, writing down each atom as you reach it. You never lift the pencil, and when you reach a dead end you go back to the last junction and set off again. That walk, written down, is a SMILES string. Nothing more complicated is going on.

Four rules carry almost all the weight.

**Atoms are written as their element symbols**: `C`, `N`, `O`, `Cl`. A capital letter means an ordinary, non-aromatic atom; a lower-case letter means an atom in an aromatic ring. So `C` is an sp³ carbon and `c` is a carbon inside a benzene-like ring. Hydrogens are usually not written at all. The toolkit works out how many each atom needs from its normal valence, which is why the single letter `C` means methane: carbon makes four bonds, no neighbours are written, so four hydrogens are implied.

**Bonds between neighbouring atoms are single unless you say otherwise.** `CC` is therefore ethane — two carbons joined by a single bond, with the hydrogens implied. Write `=` for a double bond and `#` for a triple one, giving `C=C` for ethene and `C#N` for hydrogen cyanide.

**Branches go in parentheses.** `CC(C)C` is isobutane: walk to a carbon, step aside into a methyl group, come back, carry on. Whatever is inside the brackets hangs off the atom written just before them.

**Rings are closed with matching digits.** In `C1CCCCC1` the first carbon is tagged `1` and so is the last, which tells the reader to join those two atoms. The digit is a label, not a count: it is reused as soon as its ring is closed, so a molecule with ten rings rarely needs a digit above `3`.

The scheme below shows all four rules at work on one real molecule, and the four strings after it show them one at a time.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 5.2, 'Reading CC(=O)Oc1ccccc1C(=O)O one piece at a time')
pieces = [(11, "CC", "two carbons, single bond", cs.OCEAN), (30, "(=O)", "a branch holding a double-bonded oxygen", cs.CORAL),
          (49, "O", "back on the main walk: an ester oxygen", cs.SAGE), (68, "c1ccccc1", "six aromatic carbons; the two 1s close the ring", cs.PLUM),
          (88, "C(=O)O", "a carboxylic acid hanging off the ring", cs.CORAL)]
for x, text, says, colour in pieces:
    cs.box(ax, x, 78, text, w=14, h=13, colour=colour, fontsize=11, bold=True)
    cs.detail(ax, x, 67, says, colour=colour, wrap=20, fontsize=8.6)
for x in (19, 38, 57, 76.5):
    cs.arrow(ax, (x - .5, 78), (x + 3, 78), width=1.6)
cs.molecule(ax, 50, 34, "CC(=O)Oc1ccccc1C(=O)O", w=36, h=34, label="put the five pieces together and you have aspirin")
cs.finish(fig, ax, 'Figure 1.2  A SMILES string is read in order, like a sentence.')
```

```{code-cell} ipython3
basics = {
    "ethanol  CCO": "CCO",
    "acetone  CC(=O)C": "CC(=O)C",
    "benzene  c1ccccc1": "c1ccccc1",
    "pyridine  c1ccncc1": "c1ccncc1",
}
mols = [Chem.MolFromSmiles(s) for s in basics.values()]
Draw.MolsToGridImage(mols, legends=list(basics), molsPerRow=4, subImgSize=(200, 170))
```

Each drawing is RDKit's own layout, not part of the string. This is worth pausing on, because it surprises people: SMILES records *what is bonded to what* and nothing about where the atoms sit on a page. Two chemists who draw aspirin at different angles, or flipped left to right, still write the same SMILES. The picture is generated fresh every time, by whichever program is doing the drawing.

Reading a longer string is just a matter of walking it slowly. The function below annotates a SMILES character by character, which is a useful habit when an unfamiliar string arrives and you want to know what it claims to be.

```{code-cell} ipython3
def explain(smiles):
    """Describe each character of a SMILES string in plain words."""
    words = {"=": "double bond", "#": "triple bond", "(": "branch opens",
             ")": "branch closes", "[": "explicit atom opens", "]": "explicit atom closes",
             "@": "stereocentre marker", "+": "positive charge", "-": "negative charge or single bond",
             "/": "directional bond", "\\": "directional bond", "%": "two-digit ring label"}
    for ch in smiles:
        if ch.isdigit():
            note = "ring-closure label"
        elif ch.isalpha():
            note = f"{'aromatic' if ch.islower() else 'aliphatic'} atom"
        else:
            note = words.get(ch, "")
        print(f"  {ch}   {note}")

explain("CC(=O)Oc1ccccc1")   # the acetyl ester part of aspirin
```

The output reads as a sentence: a methyl carbon, bonded to a carbon that carries a double-bonded oxygen in a branch, then a single-bonded oxygen, then six aromatic carbons closing a ring. That is an acetate ester on a benzene ring — the left-hand half of aspirin.

Here is the same molecule drawn in this book's cartoon style, with that acetyl ester washed in colour so you can see which characters of the string became which atoms. Every figure of this kind in the book is made the same way: the pattern is given as SMARTS (Chapter 2 explains the notation), and whatever it matches is tinted.

```{code-cell} ipython3
SVG(cartoon("CC(=O)Oc1ccccc1C(=O)O", highlight="CC(=O)O[c]", size=(430, 300)))
```

The tinted region is `CC(=O)O` — the first six characters of the string. The untinted part is everything the walk met afterwards. A string and a structure are the same object seen two ways, and being able to move between the two views in your head is most of what "reading SMILES" means.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Lower-case atoms are a claim about electronic structure, not a spelling choice. `c1ccccc1` asserts an aromatic sextet; `C1=CC=CC=C1` asserts alternating double bonds. RDKit treats both as benzene because it re-perceives aromaticity when it reads the string, but toolkits differ, and some older software does not.
```

## Reading and writing with RDKit

`Chem.MolFromSmiles` turns a string into a `Mol` object. It does four jobs while it reads: it works out how many hydrogens each atom needs, it checks that every valence is possible, it finds the rings, and it decides which atoms are aromatic. `Chem.MolToSmiles` goes the other way, writing an object back out as text.

Once you hold a `Mol`, you have more than a string — you have something you can ask questions of. The first questions worth asking are how big it is and what it is made of.

```{code-cell} ipython3
aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
print("heavy atoms:", aspirin.GetNumAtoms())
print("with hydrogens:", Chem.AddHs(aspirin).GetNumAtoms())
print("bonds:", aspirin.GetNumBonds())
print("formula:", rdMolDescriptors.CalcMolFormula(aspirin))
print("back to SMILES:", Chem.MolToSmiles(aspirin))
```

Thirteen heavy atoms, twenty-one atoms once the eight hydrogens are made explicit, and the formula C₉H₈O₄ with a relative molecular mass near 180 — which is aspirin, so the string parsed as intended. Notice that the SMILES that comes back out is *not* the string that went in: RDKit has rewritten it in its own canonical order. That rewriting is the subject of the next section, and it is the single most useful habit in this chapter.

Hydrogens deserve a moment of their own, because they are the commonest source of confusion for newcomers. RDKit keeps them *implicit* by default: it knows they are there, it counts them, but it does not store them as separate atoms. It does this because a graph with explicit hydrogens is about three times larger while carrying no extra information for most purposes — the hydrogens are implied by the heavy atoms and their bonds.

Two calls switch between the views. `AddHs` makes the hydrogens into real atoms, which you need before generating 3D coordinates (Chapter 6) or computing a descriptor that counts them geometrically. `RemoveHs` puts them away again. The number that appears in a table depends on which view you are in, so when a count looks wrong by a factor of two or three, this is the first thing to check.

Now a more realistic task than a single molecule: a small table of structures, parsed in bulk, with a derived column. This is the shape of nearly every cheminformatics script you will write.

```{code-cell} ipython3
analgesics = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "naproxen": "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O",
    "diclofenac": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "codeine": "COc1ccc2c3c1O[C@H]1[C@@H](O)C=C[C@H]4[C@@H](C2)N(C)CC[C@@]341",
}

rows = []
for name, smi in analgesics.items():
    m = Chem.MolFromSmiles(smi)
    rows.append({
        "name": name,
        "formula": rdMolDescriptors.CalcMolFormula(m),
        "heavy atoms": m.GetNumAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(m),
        "rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
        "canonical SMILES": Chem.MolToSmiles(m),
    })

table = pd.DataFrame(rows).set_index("name")
table[["formula", "heavy atoms", "rings", "rotatable bonds"]]
```

The table already says something chemical. Aspirin, paracetamol and ibuprofen are small single-ring molecules of eleven to fifteen heavy atoms with a few freely rotating bonds; codeine has five rings and one rotatable bond in twenty-two heavy atoms, because its skeleton is locked into a fused cage. Flexibility and ring count are two of the descriptors we will use as model inputs in Module 3, and they are computed here from nothing but a string.

```{code-cell} ipython3
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in analgesics.values()],
                     legends=[f"{n} · {f}" for n, f in zip(analgesics, table.formula)],
                     molsPerRow=3, subImgSize=(260, 210))
```

## Canonical SMILES: the only safe way to compare strings

One molecule has many valid SMILES. This follows directly from how the string is made: the walk can start at any atom, and at every junction it can take the branches in any order. Ethanol can be written `CCO` if you start at the methyl end, `OCC` if you start at the oxygen, or `C(C)O` if you treat the second carbon as a branch. All three are correct, and all three parse to the same molecule.

The consequence matters more than the fact. **Comparing raw SMILES strings tells you nothing.** Two different strings are often the same compound. If you deduplicate a table by its structure column as it arrived, you will keep both copies, and the compound will be counted twice in everything you do afterwards — every average, every similarity, every model.

```{code-cell} ipython3
for s in ["CCO", "OCC", "C(C)O", "[CH3][CH2][OH]"]:
    m = Chem.MolFromSmiles(s)
    print(f"{s:>16}  ->  {Chem.MolToSmiles(m)}")
```

Every spelling collapses to the same output. That output is the **canonical SMILES**: the one string a toolkit picks for a structure, chosen by numbering the atoms in a reproducible way before writing the walk. The algorithm does not care which string came in; it always produces the same string out for the same molecule.

So the rule is simple, and the scheme below says it in one picture. Two canonical strings that agree are strong evidence of the same structure. Two raw strings that disagree are evidence of nothing at all.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.8, 'Why you canonicalise before you compare')
for y, text, colour in [(82, "CCO", cs.OCEAN), (65, "OCC", cs.CORAL), (48, "C(C)O", cs.SAGE), (31, "[CH3][CH2][OH]", cs.PLUM)]:
    cs.box(ax, 15, y, text, w=22, h=11, colour=colour, fontsize=10, bold=True, wrap=20)
    cs.arrow(ax, (27, y), (40, 56.5), colour=colour, curve=(y - 56) / 250, width=1.6)
cs.detail(ax, 15, 23, "four spellings a chemist might type, all of them correct", wrap=30, fontsize=8.8)
cs.icon(ax, 50, 78, "gear", size=6, colour=cs.INK)
cs.box(ax, 50, 56, "MolFromSmiles\nthen MolToSmiles", w=18, h=17, colour=cs.INK, bold=True, fontsize=9, wrap=18)
cs.arrow(ax, (60, 56), (69, 56))
cs.box(ax, 81, 56, "CCO", w=21, h=14, colour=cs.OCEAN, fontsize=13, bold=True)
cs.molecule(ax, 81, 79, "CCO", w=20, h=18)
cs.detail(ax, 81, 45, "one canonical string: safe to compare, safe to use as a join key", colour=cs.OCEAN, wrap=28, fontsize=8.8)
cs.finish(fig, ax, 'Figure 1.3  Canonicalisation is the step that makes string comparison mean something.')
```

There is one caveat, and it is important enough to state twice in this book. *Canonical* means canonical within one toolkit and one version. RDKit's canonical SMILES for a molecule need not match another program's, so a canonical SMILES is a key for your own analysis, not a universal identifier. Chapter 2 introduces InChIKey, which is designed for that job.

Here is the real task: a compound list that arrived with duplicate structures hiding behind different spellings, as happens whenever two suppliers' catalogues are concatenated.

```{code-cell} ipython3
# Synthetic data: a deliberately messy catalogue, written for this example.
catalogue = pd.DataFrame({
    "supplier_id": ["A-101", "A-102", "A-103", "B-55", "B-56", "B-57", "B-58", "C-9"],
    "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "CCO",
               "O=C(O)c1ccccc1OC(C)=O", "OCC", "CC(=O)Nc1ccc(cc1)O",
               "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "c1ccc(cc1)C(=O)O"],
})
catalogue["canonical"] = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in catalogue.smiles]
catalogue["unique_structure"] = catalogue.groupby("canonical").ngroup()
catalogue
```

Eight catalogue entries, five distinct structures. Look at which rows pair up. `A-101` and `B-55` are both aspirin, written from opposite ends of the molecule. `A-102` and `B-57` are both paracetamol, differing only in where the brackets fall. `A-103` and `B-56` are both ethanol.

A deduplication that compared the `smiles` column directly would have kept all eight rows. Aspirin would then carry twice the weight of every other compound in any model trained on this table, for no reason other than that two suppliers typed it differently. This is not a rare edge case: it is what happens by default whenever two catalogues are concatenated.

```{code-cell} ipython3
dupes = catalogue.groupby("canonical").supplier_id.apply(list)
print(f"{len(catalogue)} entries -> {catalogue.canonical.nunique()} unique structures\n")
for canon, ids in dupes.items():
    flag = "  <-- duplicate" if len(ids) > 1 else ""
    print(f"{', '.join(ids):<14} {canon}{flag}")
```

```{admonition} ⚠️ A habit worth forming
:class: warning
Canonicalise on the way in. The first thing a loader should do with a structure column is parse it, canonicalise it, and keep the canonical form as the join key — never the string the file happened to contain.
```

## Stereochemistry, and how to lose it

Two molecules can have exactly the same atoms joined in exactly the same way and still be different compounds, because the atoms are arranged differently in space. That difference is sometimes the difference between a medicine and a poison, so it has to survive every step of a pipeline.

SMILES records it with two notations. `@` and `@@` mark a tetrahedral centre — a carbon with four different groups around it, which can be arranged in two mirror-image ways. `/` and `\` mark the geometry around a double bond, which cannot rotate, so its substituents are locked on the same side or opposite sides. A string carrying either kind of mark is called an *isomeric* SMILES.

```{code-cell} ipython3
pairs = {"(S)-alanine": "C[C@H](N)C(=O)O", "(R)-alanine": "C[C@@H](N)C(=O)O",
         "(E)-but-2-ene": "C/C=C/C", "(Z)-but-2-ene": "C/C=C\\C"}
for name, smi in pairs.items():
    m = Chem.MolFromSmiles(smi)
    centres = Chem.FindMolChiralCenters(m, useLegacyImplementation=False)
    bonds = [str(b.GetStereo()).replace("STEREO", "") for b in m.GetBonds()
             if str(b.GetStereo()) != "STEREONONE"]
    print(f"{name:<14} centres={centres}  double-bond stereo={bonds}")
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in pairs.values()],
                     legends=list(pairs), molsPerRow=4, subImgSize=(200, 170))
```

RDKit derives alanine's *R*/*S* label from the `@`/`@@` marker and the atomic numbers of the neighbours: `C[C@H](N)C(=O)O` is the (*S*) enantiomer, the one that occurs in proteins. Double-bond geometry is reported as `TRANS` or `CIS` relative to the atoms RDKit chooses as references, which for but-2-ene is the same thing as *E* and *Z*; for a more substituted alkene the two naming systems can disagree, so always read the stereo atoms rather than assuming. The important thing is what happens when the markers are absent.

```{code-cell} ipython3
flat = Chem.MolFromSmiles("CC(N)C(=O)O")          # alanine with no stereo written
print("unspecified:", Chem.FindMolChiralCenters(flat, includeUnassigned=True,
                                                useLegacyImplementation=False))
print("canonical  :", Chem.MolToSmiles(flat))
```

The atom is still recognised as a potential stereocentre, but it is marked `?`: the string simply does not say. That is an honest record of an unknown configuration, and it is also what you get when a careless conversion throws stereochemistry away.

Stereochemistry is lost in two common ways, and both are silent — no error, no warning, just a table that now describes the wrong compound.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.8, 'Two silent ways to throw stereochemistry away')
cs.molecule(ax, 14, 76, "C[C@H](N)C(=O)O", w=20, h=26)
cs.box(ax, 14, 50, "C[C@H](N)C(=O)O\none enantiomer", w=24, h=16, colour=cs.SAGE, bold=True, fontsize=9, wrap=24)
cs.box(ax, 50, 72, "MolToSmiles(m, isomericSmiles=False)", w=28, h=16, colour=cs.CORAL, fontsize=9, wrap=26)
cs.box(ax, 50, 32, "save to a format with no place for stereo", w=28, h=16, colour=cs.CORAL, fontsize=9, wrap=26)
cs.box(ax, 86, 50, "CC(N)C(=O)O\nwhich one? nobody knows", w=24, h=16, colour=cs.INK, bold=True, fontsize=9, wrap=26)
cs.icon(ax, 86, 74, "warning", size=6.5, colour=cs.CORAL)
for a, b, bend in [((27, 54), (35, 70), -.1), ((27, 46), (35, 34), .1), ((65, 70), (73, 55), -.1), ((65, 34), (73, 45), .1)]:
    cs.arrow(ax, a, b, colour=cs.CORAL, curve=bend)
cs.tip(ax, 50, 10, "No error is raised, and nothing downstream can put the information back.", w=74)
cs.finish(fig, ax, 'Figure 1.4  Configuration is easy to lose and impossible to recover.')
```

The first way is asking for a non-isomeric SMILES; the second is round-tripping through a file format that has no place to store configuration.

```{code-cell} ipython3
naproxen = Chem.MolFromSmiles(analgesics["naproxen"])
with_stereo = Chem.MolToSmiles(naproxen)
without = Chem.MolToSmiles(naproxen, isomericSmiles=False)
print("isomeric    :", with_stereo)
print("non-isomeric:", without)
print("identical strings?", with_stereo == without)
print("centres kept:", Chem.FindMolChiralCenters(Chem.MolFromSmiles(without),
                                                 includeUnassigned=True,
                                                 useLegacyImplementation=False))
```

Naproxen is sold as the single (*S*) enantiomer; its mirror image is hepatotoxic. The `isomericSmiles=False` string describes both at once. In a drug-discovery dataset that is a serious error, and no later step can repair it, because the information is simply no longer in the file.

The rule that follows is short. Keep isomeric SMILES everywhere, by default, at every step. Strip stereochemistry only deliberately — when you have decided that the model you are about to train genuinely cannot use it, and you have written down that you made that choice.

```{admonition} ⚗️ Chemistry note
:class: chem-note
`@` and `@@` are not *R* and *S*. They record the order in which the neighbours appear in the string as seen from the first neighbour — a bookkeeping convention. The Cahn–Ingold–Prelog label depends on atomic numbers and must be derived, which is what `FindMolChiralCenters` does.
```

## The graph underneath

Everything so far has been about text. Now look underneath it.

A molecule, to a toolkit, is a **graph**: a set of nodes joined by edges. The atoms are the nodes, and each one carries a handful of features — which element it is, what charge it has, whether it is aromatic, how it is hybridised, how many hydrogens hang off it. The bonds are the edges, and they carry features too: the bond order, whether the bond is in a ring, and any stereochemistry.

That is the whole data structure. Every descriptor in Module 3 and every graph neural network in Module 5 reads those two tables and nothing else, so it is worth seeing them plainly, once, before anything is computed from them.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, 'What a molecule is, once the text is gone')
cs.molecule(ax, 10, 64, "CC(=O)O", w=16, h=30, label="acetic acid")
cs.arrow(ax, (19, 64), (24, 64))
for x, head, says, colour in [(36, "atom table\none row per atom", "element, charge, aromatic? in a ring? hydrogens, degree", cs.OCEAN),
                              (61, "bond table\none row per bond", "begin, end, order, aromatic? in a ring? stereo", cs.CORAL),
                              (87, "adjacency and distance matrices", "1 if bonded, else 0; and the bond count along shortest paths", cs.PLUM)]:
    cs.box(ax, x, 64, head, w=21, h=22, colour=colour, bold=True, wrap=20)
    cs.detail(ax, x, 50, says, colour=colour, wrap=26, fontsize=8.8)
cs.arrow(ax, (72.5, 64), (75.5, 64), width=1.6)
cs.tip(ax, 50, 23, "Everything in Modules 3 to 5 is computed from these tables.", w=70)
cs.finish(fig, ax, 'Figure 1.5  Two tables and a matrix: the whole of a molecule, as software sees it.')
```

```{code-cell} ipython3
caffeine = Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
atoms = pd.DataFrame([{
    "idx": a.GetIdx(), "symbol": a.GetSymbol(), "aromatic": a.GetIsAromatic(),
    "degree": a.GetDegree(), "implicit H": a.GetTotalNumHs(),
    "hybridisation": str(a.GetHybridization()), "in ring": a.IsInRing(),
} for a in caffeine.GetAtoms()])
atoms.head(8)
```

Each row is one node of the graph, and each column is a feature a model could use. Read a few rows against the structure and the table stops being abstract. Atom 0 is an sp³ methyl carbon: three hydrogens, no ring. Atoms 1 to 5 make up the aromatic five-membered imidazole ring of the purine, every one of them sp² and flagged aromatic. Atom 7 is a carbonyl oxygen with a single neighbour, which is why its degree is 1.

The bond table is the other half: the edge list of the same graph.

```{code-cell} ipython3
bonds = pd.DataFrame([{
    "begin": b.GetBeginAtomIdx(), "end": b.GetEndAtomIdx(),
    "type": str(b.GetBondType()), "aromatic": b.GetIsAromatic(), "in ring": b.IsInRing(),
} for b in caffeine.GetBonds()])
print(f"{caffeine.GetNumAtoms()} atoms, {len(bonds)} bonds, "
      f"{rdMolDescriptors.CalcNumRings(caffeine)} rings")
bonds.head(6)
```

The same information as a matrix is the form linear algebra wants. The **adjacency matrix** has a 1 wherever two atoms are bonded; its row sums are the atom degrees, and its powers count walks of a given length, which is where topological descriptors such as the Wiener index come from.

```{code-cell} ipython3
A = Chem.GetAdjacencyMatrix(caffeine)
D = Chem.GetDistanceMatrix(caffeine)          # bonds along the shortest path
print("adjacency shape:", A.shape, " symmetric:", bool((A == A.T).all()))
print("bonds from matrix:", int(A.sum() // 2), " degrees:", A.sum(1))
print("graph diameter:", int(D.max()), "bonds")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
labels = [f"{a.GetSymbol()}{a.GetIdx()}" for a in caffeine.GetAtoms()]
for ax, M, title, cmap in [(axes[0], A, "Adjacency: bonded or not", "Blues"),
                           (axes[1], D, "Topological distance / bonds", "copper_r")]:
    im = ax.imshow(M, cmap=cmap)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title(title, color="#0b5d8a" if M is A else "#b3541e", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle("Caffeine as a graph", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
```

Both panels repay a slow look, because they show the SMILES walk and the ring closures as two different kinds of mark.

The dark band running down the diagonal of the left panel is the walk itself: atom 0 bonded to atom 1, atom 1 to atom 2, and so on, which is exactly the order the string visits them in. The isolated bright squares far from the diagonal are the ring closures — the bonds created by the matching digits in `Cn1cnc2c1...`, joining atoms that the walk visited at very different times.

The right panel answers a different question: how far apart are two atoms, counted in bonds? Nothing in caffeine is more than six bonds from anything else, which is the signature of a small, compact, fused molecule. A long flexible chain would show a pale band widening steadily away from the diagonal instead.

One more thing the graph gives you free: because the two rings share atoms, the SMILES needed two ring-closure labels, and because RDKit perceives rings rather than trusting the string, it can tell you which atoms belong to which.

```{code-cell} ipython3
ri = caffeine.GetRingInfo()
print("ring sizes:", [len(r) for r in ri.AtomRings()])
shared = set(ri.AtomRings()[0]) & set(ri.AtomRings()[1])
print("atoms shared by both rings (the fusion bond):", sorted(shared))

d = rdMolDraw2D.MolDraw2DSVG(380, 280)
d.drawOptions().addAtomIndices = True
rdMolDraw2D.PrepareAndDrawMolecule(
    d, caffeine, highlightAtoms=sorted(shared),
    highlightAtomColors={i: (0.04, 0.36, 0.54, 0.45) for i in shared},
    legend="caffeine: the two atoms fusing the purine rings")
d.FinishDrawing()
SVG(d.GetDrawingText())
```

## When strings go wrong

Real structure columns contain mistakes. Strings get truncated when a spreadsheet column is too narrow. Valences come out impossible when someone edits a string by hand. Cells arrive empty, padded with spaces, or holding a completely different notation.

RDKit's response to all of this is the same: `MolFromSmiles` returns `None`. It does not raise an exception. That design choice is deliberate — it lets you process a million rows without wrapping every one in a `try` — but it has a consequence worth stating plainly. **A failure is silent.** The `None` travels downstream until something unrelated breaks, often several steps later, and the error message when it finally appears will point at the wrong line.

Handling it costs one `if`. The examples below show what passes and what does not.

```{code-cell} ipython3
RDLogger.DisableLog("rdApp.*")          # keep the parser's own messages out of the output

suspect = {
    "truncated ring": "c1ccccc",
    "five-bonded carbon": "C(C)(C)(C)(C)C",
    "unbalanced branch": "CC(=O",
    "nitrogen over-valence": "c1ccccn1(C)C",
    "empty string": "",
    "leading whitespace": "  CCO ",
    "fine": "CC(=O)Oc1ccccc1C(=O)O",
}
for label, smi in suspect.items():
    m = Chem.MolFromSmiles(smi)
    print(f"{label:<22} {'parsed: ' + Chem.MolToSmiles(m) if m else 'REJECTED'}")
```

Four of the seven are rejected outright, and a chemist would reject the same four: a ring that never closes, a carbon with five bonds, an unbalanced branch, and an aromatic nitrogen carrying two substituents are all impossible structures.

The interesting cases are the ones that *pass*.

The string with leading and trailing spaces parses fine, because RDKit strips them. That is convenient, and it is also a habit not worth relying on: a tab, or the non-breaking space that arrives when text is pasted out of a spreadsheet or a web page, will not be forgiven.

The empty string is the dangerous one. It does **not** fail. It parses into a perfectly valid molecule that happens to contain no atoms, and writing that molecule back out gives the empty string again. A loop that only checks `if mol is None` will carry this phantom straight into the dataset, where it becomes a row of zero-valued descriptors sitting quietly among the real ones. Counting the atoms is what catches it, and that is the check the validator below adds.

So a validator for a whole column has four jobs, and each one catches a failure the others miss:

1. **Reject what is not text at all** — a `None`, a float, a blank cell.
2. **Report why each row failed**, rather than returning a bare `None`. A count of failures by reason is what tells you whether you have a data problem or a parsing problem.
3. **Canonicalise whatever survives**, so the output column is safe to compare and to join on.
4. **Check that the canonical form parses back**, and that the molecule has at least one atom. The round trip catches the subtle failures, and the atom count closes the empty-string hole found above.

Here is that function, and the messy column it is given.

```{code-cell} ipython3
def validate(smiles):
    """Parse one SMILES; return (canonical, note). canonical is None on failure."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "empty or not text"
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, "unparseable"
    canon = Chem.MolToSmiles(mol)
    if Chem.MolFromSmiles(canon) is None:
        return None, "canonical form does not re-parse"
    if mol.GetNumAtoms() == 0:
        return None, "no atoms"
    return canon, "ok"

incoming = pd.DataFrame({
    "id": ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"],
    "structure": ["CC(=O)Oc1ccccc1C(=O)O", "c1ccccc", "  CN1C=NC2=C1C(=O)N(C)C(=O)N2C ",
                  "", "C(C)(C)(C)(C)C", "[Na+].[Cl-]", "CC(=O)Nc1ccc(O)cc1", "InChI=1S/H2O/h1H2"],
})
checked = incoming.structure.apply(validate)
incoming["canonical"] = [c for c, _ in checked]
incoming["note"] = [n for _, n in checked]
incoming
```

Four of the eight rows survive, and the four failures are each of a different kind — which is exactly why the validator reports a reason instead of a boolean.

`X6` is the row to look at twice. `[Na+].[Cl-]` parses perfectly well: the dot separates two disconnected components, so sodium chloride is a syntactically flawless SMILES. It passes every check the validator makes, and it is still useless as a drug-like structure. Records like this are the salts and counter-ions that Chapter 4 strips, and no amount of *string* validation will ever catch them, because nothing about the string is wrong. Deciding what to do with them is a chemical judgement, not a parsing one.

`X8` is a different reminder: a structure column is not always SMILES. That row holds an InChI string, which needs `Chem.MolFromInchi` instead, and Chapter 2 covers it.

The last thing a loading script should do is say out loud what it threw away. A dataset that has quietly halved deserves a second look before anybody trains a model on it, and the only way anyone notices is if the number is printed where they will see it.

```{code-cell} ipython3
summary = incoming.note.value_counts()
colours = ["#0b5d8a" if n == "ok" else "#ef6a4c" for n in summary.index]
ax = summary.plot.barh(color=colours, figsize=(6.4, 2.6))
ax.bar_label(ax.containers[0], padding=3)
ax.set(xlabel="records", ylabel="", title="Outcome of validating 8 incoming structures",
       xlim=(0, len(incoming)))
ax.invert_yaxis()
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
plt.tight_layout()
plt.show()
print(f"kept {incoming.canonical.notna().sum()} of {len(incoming)} "
      f"({incoming.canonical.notna().mean():.0%})")
```

```{admonition} Summary
:class: tip
- SMILES writes a molecular graph as a depth-first walk: atoms as element symbols, lower case for aromatic, `=`/`#` for bond order, parentheses for branches, matching digits for ring closures.
- `Chem.MolFromSmiles` parses text into a `Mol`; `Chem.MolToSmiles` writes it back, always in RDKit's canonical form.
- One structure has many valid SMILES, so **canonicalise before comparing**. Canonical SMILES is a reliable key within one toolkit and version, not a universal identifier.
- Keep isomeric SMILES. `isomericSmiles=False` and stereo-blind formats discard configuration silently, and no later step can recover it.
- The graph beneath the string — atom table, bond table, adjacency and distance matrices — is what every descriptor and graph model actually consumes.
- `MolFromSmiles` returns `None`, not an exception, on bad input, and an empty string returns a valid molecule with no atoms. Validate a structure column explicitly, record why each row failed, count the atoms, and check that what you kept still round-trips.
- A syntactically perfect string can still be the wrong kind of record: `[Na+].[Cl-]` passes every check a parser can make. Some decisions are chemical, not computational.
```

## Exercises

**★ 1.** Write SMILES by hand, then check each one against RDKit, for: propan-2-ol, ethanoic acid, toluene, cyclohexanone and pyrrole. Draw the five as a grid with their formulae as legends.

**★ 2.** `C1=CC=CC=C1`, `c1ccccc1` and `C1=CC=CC=C1` with explicit hydrogens all describe benzene. Parse all three and show that their canonical SMILES agree. Then find a pair of strings that look similar but are *not* the same molecule.

**★★ 3.** Take the six analgesics in this chapter and write a function that returns, for each, the number of atoms, the number of rings, and whether the molecule contains at least one stereocentre with an assigned configuration. Present the result as a sorted table.

**★★ 4.** Extend `validate` so that it also flags multi-component records (those containing a `.`) and reports the number of components. Run it on a list that mixes neutral molecules, hydrochloride salts and a solvate.

**★★★ 5.** For caffeine and for codeine, compute the adjacency matrix and use it to calculate the Wiener index — the sum of all shortest topological distances between pairs of atoms, counted once per pair. Compare your value with `rdMolDescriptors` and explain why the two molecules differ so much.

**★★★ 6.** Build a small benchmark of your own: take twenty SMILES from an open source such as the examples in this chapter, deliberately corrupt five of them (truncate a ring, break a branch, over-fill a valence), shuffle the list, and show that your validator recovers exactly the fifteen intact structures. Report precision and recall.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
The canonical strings and graphs built here are the inputs to everything that follows: identifiers and substructure queries in Chapter 2, descriptors in Chapter 6, fingerprints in Chapter 11, and the atom and bond feature tables that a graph neural network consumes in Chapter 17.
```
