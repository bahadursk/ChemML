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

A chemist draws a molecule; a computer stores a graph. Between those two pictures sits a line of text. **SMILES** — the Simplified Molecular Input Line Entry System — writes a structure as a short string such as `CC(=O)Oc1ccccc1C(=O)O`, and that string is what travels through databases, spreadsheets, web forms and machine-learning pipelines {cite:p}`weininger1988`. Almost every workflow in this book begins by turning text into a molecule object and ends by turning a molecule object back into text, so the fidelity of that round trip decides whether the rest of the analysis means anything. A duplicated compound that two suppliers spelled differently will inflate a similarity score; a lost stereocentre will make two mirror-image drugs look like one; a silently rejected string will quietly shrink a dataset by five per cent and nobody will notice.

This chapter takes SMILES apart. You will read the grammar well enough to write strings by hand and to recognise what an unfamiliar one means, convert text into RDKit molecules and back, see why a *canonical* form is the only safe way to compare structures as strings, handle stereochemistry without losing it, and look at the graph that lives underneath — the atoms, the bonds and the adjacency matrix that every descriptor and every graph neural network in later chapters is computed from. We finish with the unglamorous but essential work of validating a column of strings that arrived from somewhere else, which is how most real projects actually begin.

The imports below are the working set for the whole chapter: RDKit's core `Chem` module, its drawing tools, NumPy and pandas for tables, and Matplotlib for figures. Setting `ipython_useSVG` makes structures render as sharp vector drawings rather than bitmaps.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D, IPythonConsole
from rdkit import RDLogger
from IPython.display import SVG
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IPythonConsole.ipython_useSVG = True
IPythonConsole.molSize = (340, 250)
print("RDKit", Chem.rdBase.rdkitVersion)
```

## How a SMILES string encodes a graph

A SMILES string is a depth-first walk along the molecular graph, written down as you go. Four rules carry most of the weight. **Atoms** are their element symbols: `C`, `N`, `O`, `Cl`. A capital letter means an aliphatic atom, a lower-case letter an aromatic one, so `C` is an sp³ carbon and `c` a carbon in an aromatic ring. Hydrogens are not written at all for the common elements; they are inferred from the standard valence, which is why `C` on its own means methane. **Bonds** between consecutive atoms are single by default, so `CC` is ethane; `=` and `#` mark double and triple bonds, giving `C=C` for ethene and `C#N` for hydrogen cyanide. **Branches** are parenthesised: `CC(C)C` is isobutane, where the walk steps out to a methyl group and comes back. **Rings** are closed by a pair of matching digits: in `C1CCCCC1` the first and last carbons both carry the label `1`, which tells the reader to bond them together.

Four strings are enough to show all four rules at once.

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

Each drawing is RDKit's own layout, not part of the string: SMILES records *what is bonded to what*, never where the atoms sit on a page. Two chemists who draw aspirin differently still write the same SMILES, and that is the point.

Reading a longer string is a matter of walking it slowly. The function below annotates a SMILES character by character, which is a useful habit when an unfamiliar string arrives and you want to know what it claims to be.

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

```{admonition} ⚗️ Chemistry note
:class: chem-note
Lower-case atoms are a claim about electronic structure, not a spelling choice. `c1ccccc1` asserts an aromatic sextet; `C1=CC=CC=C1` asserts alternating double bonds. RDKit treats both as benzene because it re-perceives aromaticity when it reads the string, but toolkits differ, and some older software does not.
```

## Reading and writing with RDKit

`Chem.MolFromSmiles` parses a string into a `Mol` object: it works out implicit hydrogens, checks that every valence is possible, and perceives rings and aromaticity. `Chem.MolToSmiles` goes the other way. A molecule is more than its string — it is a queryable object — and the first thing worth asking is how big it is and what it is made of.

```{code-cell} ipython3
aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
print("heavy atoms:", aspirin.GetNumAtoms())
print("with hydrogens:", Chem.AddHs(aspirin).GetNumAtoms())
print("bonds:", aspirin.GetNumBonds())
print("formula:", rdMolDescriptors.CalcMolFormula(aspirin))
print("back to SMILES:", Chem.MolToSmiles(aspirin))
```

Thirteen heavy atoms, twenty-one atoms once the eight hydrogens are made explicit, and the formula C₉H₈O₄ with a relative molecular mass near 180 — which is aspirin, so the string parsed as intended. Notice that the SMILES that comes back out is *not* the string that went in: RDKit has rewritten it in its own canonical order. That rewriting is the subject of the next section, and it is the single most useful habit in this chapter.

Hydrogens deserve a moment. RDKit keeps them implicit by default because a graph with explicit hydrogens is three times larger and no more informative for most purposes. `AddHs` makes them real atoms, which you need before generating 3D coordinates (Chapter 6) or counting them in a geometric descriptor; `RemoveHs` puts them away again.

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

A molecule has many valid SMILES, because the walk can start at any atom and take branches in any order. Ethanol is `CCO`, `OCC` and `C(C)O`; all three parse to the same molecule. Comparing raw strings therefore tells you nothing: two different strings may be the same compound, and that is how duplicate rows survive into a dataset.

```{code-cell} ipython3
for s in ["CCO", "OCC", "C(C)O", "[CH3][CH2][OH]"]:
    m = Chem.MolFromSmiles(s)
    print(f"{s:>16}  ->  {Chem.MolToSmiles(m)}")
```

Every spelling collapses to the same output. A **canonical SMILES** is the one string a toolkit chooses for a structure by numbering the atoms in a reproducible way, so that identical molecules always produce identical text. Two canonical strings agreeing is strong evidence of the same structure; two raw strings disagreeing is evidence of nothing at all.

The caveat is that *canonical* means canonical within one toolkit and one version. RDKit's canonical SMILES for a molecule need not match another program's, so a canonical SMILES is a key for your own analysis, not a universal identifier. Chapter 2 introduces InChIKey, which is designed for that job.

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

Eight catalogue entries, five distinct structures. `A-101` and `B-55` are both aspirin, written from opposite ends; `A-102` and `B-57` are both paracetamol; `A-103` and `B-56` are both ethanol. A deduplication that compared the `smiles` column directly would have kept all eight and quietly weighted aspirin twice in every model trained on this table.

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

Two molecules with the same connectivity can differ in the arrangement of their atoms in space, and that difference can be the difference between a medicine and a poison. SMILES records it with two notations: `@` and `@@` for tetrahedral centres, and `/` and `\` for the geometry of double bonds. Strings that carry these marks are often called *isomeric* SMILES.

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

Stereochemistry is lost in two common ways, and both are silent. The first is asking for a non-isomeric SMILES; the second is round-tripping through a format that has no place to store it.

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

Naproxen is sold as the single (*S*) enantiomer; its mirror image is hepatotoxic. The `isomericSmiles=False` string describes both at once, which in a drug-discovery dataset is a serious error that no later step can repair. The rule follows: keep isomeric SMILES everywhere, and strip stereochemistry only deliberately, when the model you are about to train genuinely cannot see it.

```{admonition} ⚗️ Chemistry note
:class: chem-note
`@` and `@@` are not *R* and *S*. They record the order in which the neighbours appear in the string as seen from the first neighbour — a bookkeeping convention. The Cahn–Ingold–Prelog label depends on atomic numbers and must be derived, which is what `FindMolChiralCenters` does.
```

## The graph underneath

Everything so far has been about text. Underneath, a molecule is a graph: atoms are nodes carrying features (element, charge, aromaticity, hybridisation, hydrogen count) and bonds are edges carrying their own (order, ring membership, stereochemistry). Every descriptor in Module 3 and every graph neural network in Module 5 reads those two tables, so it is worth seeing them plainly once.

```{code-cell} ipython3
caffeine = Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
atoms = pd.DataFrame([{
    "idx": a.GetIdx(), "symbol": a.GetSymbol(), "aromatic": a.GetIsAromatic(),
    "degree": a.GetDegree(), "implicit H": a.GetTotalNumHs(),
    "hybridisation": str(a.GetHybridization()), "in ring": a.IsInRing(),
} for a in caffeine.GetAtoms()])
atoms.head(8)
```

Each row is one node of the graph, and each column is a feature a model could use. Atom 0 is an sp³ methyl carbon carrying three hydrogens and belonging to no ring; atoms 1 to 5 are the aromatic five-membered imidazole ring of the purine, every one of them sp², and atom 7 is a carbonyl oxygen with a single neighbour. The bond table is the edge list.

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

The dark diagonal band in the left panel is the chain of the SMILES walk; the isolated bright squares away from it are the ring closures, exactly the bonds that the digits in `Cn1cnc2c1...` created. The right panel shows that no two atoms in caffeine are more than six bonds apart — a compact, fused molecule.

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

Real structure columns contain mistakes: truncated strings, impossible valences, stray whitespace, empty cells, and compounds written in a different notation altogether. `MolFromSmiles` returns `None` for anything it cannot parse, and because `None` is falsy rather than an exception, the failure propagates quietly until something unrelated breaks. Handling it explicitly is one `if`.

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

Four of the seven are rejected outright, as a chemist would expect: a ring that never closes, a carbon with five bonds, an unbalanced branch and an aromatic nitrogen with two substituents are all impossible. Two of the remaining three are the traps. The leading and trailing spaces are stripped silently, which is convenient but not to be relied on, since a tab or a non-breaking space pasted from a spreadsheet will not be forgiven. More dangerous, the empty string does **not** fail: it parses into a perfectly valid molecule with no atoms at all, whose SMILES is the empty string again. A loop that only checks `if mol is None` will carry that phantom into the dataset, where it becomes a row of zero-valued descriptors.

A validation function for a whole column should therefore do four things: reject what is not text at all, report *why* each row failed, canonicalise what survives, and confirm that the canonical form parses back — the round trip that catches the subtler failures. Checking the atom count is what closes the empty-molecule hole found above.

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

Four of the eight rows survive, and the four that failed each failed differently. `X6` is the one to look at twice: `[Na+].[Cl-]` parses perfectly well, because the dot separates disconnected components, so sodium chloride passes every syntactic check while being useless as a drug-like structure. Multi-component records like this are the salts and counter-ions that Chapter 4 strips, and no amount of string validation will catch them — that takes a chemical decision. `X8` is a reminder that a structure column is not always SMILES: an InChI string needs `Chem.MolFromInchi`, which Chapter 2 covers.

A short summary of where the losses came from is the thing to print in a loading script, because a dataset that has quietly halved deserves a second look before anybody trains a model on it.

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
