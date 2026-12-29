---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# RDKit Fundamentals: Reading, Sanitising, Manipulating

```{admonition} 🔵 Foundations · basic Python is enough
:class: track-1
Uses Chapters 1–4. This chapter explains what has been happening behind `MolFromSmiles` all along.
```

Every chapter so far has called `Chem.MolFromSmiles` and trusted the answer. It is time to open the box.

That function does much more than read text. A SMILES string says which atoms are joined to which, and almost nothing else. It does not say how many hydrogens each atom carries, which rings are aromatic, or whether the arrangement is chemically possible at all. RDKit works all of that out, in a step called **sanitisation**.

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
fig, ax = cs.scheme(9.6, 4.4, 'What MolFromSmiles does in the time it takes to blink')
cs.box(ax, 12, 68, "“c1ccccc1C(=O)O”\nnine atoms and some brackets", w=22, h=20, colour=cs.OCEAN, bold=True, wrap=22, fontsize=9)
cs.arrow(ax, (24, 68), (33, 68), label="parse", label_offset=5)
cs.box(ax, 45, 68, "a bare graph:\natoms and bonds, nothing worked out", w=22, h=20, colour=cs.INK, wrap=24, fontsize=9)
cs.arrow(ax, (57, 68), (66, 68), label="sanitise", label_offset=5)
cs.molecule(ax, 88, 68, "c1ccccc1C(=O)O", w=22, h=24)
for k, text in enumerate(["which rings are there", "which atoms are aromatic", "how many hydrogens each atom carries",
                          "is this arrangement even possible"]):
    cs.icon(ax, 40, 44 - 9 * k, "tick", size=2.6, colour=cs.SAGE)
    ax.text(43, 44 - 9 * k, text, va="center", fontsize=9.5, color=cs.INK)
ax.text(40, 51, "sanitisation answers:", ha="center", fontsize=9.5, color=cs.SAGE, fontweight="bold")
cs.finish(fig, ax, 'Figure 5.1  The chemistry is derived, not read. That is what sanitisation does.')
```

Why should you care about a step that normally just works? Two reasons. When a public file has a few thousand records that fail, knowing which part of sanitisation rejected them is the difference between dropping them and rescuing them on purpose. And when two programs disagree about a molecule, this is usually where the disagreement begins.

The chapter opens sanitisation up and runs it in pieces. Then it rescues molecules that fail. Then it edits molecules atom by atom, draws them so a reader learns something from the picture, and attaches data to them so the data survives the rest of your pipeline.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D, IPythonConsole, rdDepictor
from rdkit import RDLogger
from IPython.display import SVG
import pandas as pd

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
IPythonConsole.molSize = (320, 240)
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
```

## What sanitisation actually does

The easiest way to see what sanitisation contributes is to switch it off. Pass `sanitize=False` and you get the bare graph: the atoms and bonds exactly as written, with no chemistry worked out. Put that molecule beside a normal one and the difference is the step's whole contribution.

```{code-cell} ipython3
smi = "c1ccccc1C(=O)O"            # benzoic acid, written aromatic
raw = Chem.MolFromSmiles(smi, sanitize=False)
san = Chem.MolFromSmiles(smi)

def ask(question):
    """Query a molecule, reporting 'not computed' where RDKit has not derived it yet."""
    try:
        return question()
    except RuntimeError:
        return "not computed"

def snapshot(mol, label):
    a = mol.GetAtomWithIdx(0)
    return {"molecule": label,
            "rings": ask(lambda: mol.GetRingInfo().NumRings()),
            "atom 0 aromatic": a.GetIsAromatic(),
            "atom 0 implicit H": ask(a.GetNumImplicitHs),
            "atom 0 hybridisation": ask(lambda: str(a.GetHybridization()))}

pd.DataFrame([snapshot(raw, "unsanitised"), snapshot(san, "sanitised")]).set_index("molecule").T
```

Compare the two columns. The unsanitised molecule knows that atom 0 was typed in lower case, so it is flagged aromatic. Beyond that it knows nothing: no ring count, no hybridisation, no hydrogen count. Those are *derived*, and deriving them is sanitisation's job.

Sanitisation is not one action but a short list of them, and you can run them one at a time.

```{code-cell} ipython3
operations = {
    "SANITIZE_SYMMRINGS": Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
    "SANITIZE_KEKULIZE": Chem.SanitizeFlags.SANITIZE_KEKULIZE,
    "SANITIZE_PROPERTIES": Chem.SanitizeFlags.SANITIZE_PROPERTIES,
    "SANITIZE_SETAROMATICITY": Chem.SanitizeFlags.SANITIZE_SETAROMATICITY,
    "SANITIZE_SETCONJUGATION": Chem.SanitizeFlags.SANITIZE_SETCONJUGATION,
    "SANITIZE_SETHYBRIDIZATION": Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION,
    "SANITIZE_ADJUSTHS": Chem.SanitizeFlags.SANITIZE_ADJUSTHS,
}
mol = Chem.MolFromSmiles(smi, sanitize=False)
for name, flag in operations.items():
    Chem.SanitizeMol(mol, sanitizeOps=flag, catchErrors=True)
    a = mol.GetAtomWithIdx(0)
    print(f"after {name:<28} rings={ask(lambda: mol.GetRingInfo().NumRings())} "
          f"aromatic={a.GetIsAromatic()} "
          f"hyb={str(ask(lambda: str(a.GetHybridization()))):<13} "
          f"implicitH={ask(a.GetNumImplicitHs)}")
```

Read the output as a sequence, because each step depends on the one before.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 5.0, 'Sanitisation, one operation at a time')
steps = [("find the rings", "aromaticity cannot be judged without them", cs.OCEAN),
         ("kekulise", "assign alternating single and double bonds", cs.PLUM),
         ("check valences", "reject a nitrogen with four bonds and no charge", cs.CORAL),
         ("set aromaticity", "put the aromatic flags back", cs.SAGE),
         ("hybridisation, hydrogens", "the last derived facts", cs.INK)]
for k, (name, says, colour) in enumerate(steps):
    y = 84 - 17 * k
    cs.box(ax, 20, y, f"{k + 1}  {name}", w=32, h=13, colour=colour, bold=True, fontsize=9.5, wrap=30)
    ax.text(39, y, says, va="center", fontsize=9.5, color=colour)
    if k < 4:
        cs.arrow(ax, (20, y - 6.5), (20, y - 10.5), width=1.6)
cs.icon(ax, 88, 50, "warning", size=7, colour=cs.CORAL, label="step 3 is where most public records fail")
cs.finish(fig, ax, 'Figure 5.2  Each operation depends on the one above it, which is why the order is fixed.')
```

Ring perception comes first, because aromaticity cannot be assigned without knowing the rings. Kekulisation then lays alternating single and double bonds around each aromatic ring, which is why the aromatic flag drops away for a moment and `SANITIZE_SETAROMATICITY` has to put it back. `SANITIZE_PROPERTIES` is the valence check: the step that asks whether this arrangement of bonds is possible. Hybridisation and hydrogen counts come last.

The `not computed` entries are worth a second look. Several of these operations clear the ring cache, so a molecule caught part-way through sanitisation is in a state where perfectly ordinary questions have no answer.

In normal use you call none of this, because `MolFromSmiles` runs the whole list. It matters when a molecule fails, because then you want to know *which* operation rejected it.

```{code-cell} ipython3
problems = {"pentavalent nitrogen": "CN(C)(C)C",
            "pentavalent carbon": "c1ccccc1C(C)(C)(C)C",
            "aromatic ring that will not kekulise": "c1cccc1",
            "text that is not a molecule": "hello",
            "fine": "CCO"}
for label, s in problems.items():
    m = Chem.MolFromSmiles(s, sanitize=False)
    if m is None:
        print(f"{label:<38} parse failed before sanitisation")
        continue
    failed = Chem.SanitizeMol(m, catchErrors=True)
    print(f"{label:<38} {'OK' if int(failed) == 0 else f'failed at {failed}'}")
```

`catchErrors=True` is the flag that makes this usable in bulk. Instead of raising an exception that stops your loop, it returns the name of the operation that failed.

The results group into three kinds of failure, and each has a different remedy.

**A valence that cannot exist.** `CN(C)(C)C` is a nitrogen with four single bonds and no charge, which no nitrogen does. `c1ccccc1C(C)(C)(C)C` has a carbon with five. Both are caught by `SANITIZE_PROPERTIES`. The first has an obvious fix and the second does not: a four-bonded nitrogen is almost always a missing `+` charge, so it should have been written `C[N+](C)(C)C`.

**A ring that cannot be kekulised.** `c1cccc1` is five aromatic carbons in a ring, and there is no way to lay alternating single and double bonds around it. This fails later, at `SANITIZE_KEKULIZE`.

**Text that is not a molecule.** `hello` never reaches sanitisation at all. The parser rejects it first.

### Salvaging what you can

Sometimes a record is wrong in a way you can repair, and throwing it away loses real data. The recipe has three steps, and the middle one is yours.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.9, 'Rescuing a record instead of dropping it')
for x, text, says, colour in [(16, "parse with\nsanitize=False", "take the graph as written", cs.OCEAN),
                              (50, "make one\nspecific repair", "a four-bonded neutral N gets a + charge", cs.CORAL),
                              (84, "sanitise\nnow", "if it passes, keep it; if not, drop it", cs.SAGE)]:
    cs.box(ax, x, 70, text, w=24, h=18, colour=colour, bold=True, wrap=22, fontsize=9.5)
    cs.detail(ax, x, 59, says, colour=colour, wrap=26, fontsize=9)
for x in (29, 63):
    cs.arrow(ax, (x, 70), (36 if x == 29 else 70, 70), width=1.8)
cs.tip(ax, 50, 36, "Repair only what you can verify. A rule that guesses puts invented chemistry in your data.", w=86)
cs.finish(fig, ax, 'Figure 5.3  The repair is specific and recorded. Everything else is a guess.')
```

Below, the repair looks for a nitrogen with four bonds and no charge, which is nearly always a positive charge somebody forgot to type.

```{code-cell} ipython3
def repair_quaternary_n(smiles):
    """A neutral four-coordinate nitrogen is almost always a missing charge."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        if (atom.GetSymbol() == "N" and atom.GetFormalCharge() == 0
                and sum(int(b.GetBondTypeAsDouble()) for b in atom.GetBonds()) == 4):
            atom.SetFormalCharge(1)
            atom.SetNoImplicit(True)
    if Chem.SanitizeMol(mol, catchErrors=True):
        return None
    return mol

for s in ["CN(C)(C)C", "CN(C)(C)CCO", "CCO"]:
    repaired = repair_quaternary_n(s)
    print(f"{s:<14} -> {Chem.MolToSmiles(repaired) if repaired else 'unrecoverable'}")
```

Two records that `MolFromSmiles` would have thrown away are now usable cations, and ethanol passed through untouched, which is just as important: a repair rule that changes molecules that were never broken is worse than no rule at all.

Keep repairs *specific*. Adding a missing charge is safe, because there was only one possible answer. Guessing which tautomer a depositor meant is not safe, because there were several, and your guess would become data.

```{admonition} ⚠️ Record every repair
:class: warning
Keep a column saying which records were repaired and how, exactly as the standardisation pipeline of Chapter 4 did. If a model later behaves strangely on a subset, the first question is whether those are the repaired rows.
```

## Editing a molecule

A `Mol` object cannot be changed. If you want a different molecule you must build one.

The low-level tool is `RWMol`, a read-write molecule that lets you add and remove atoms and bonds by index. It is powerful and easy to get wrong, because you are responsible for every index. There are higher-level functions for the common jobs, and you should prefer them.

```{code-cell} ipython3
mol = Chem.MolFromSmiles("CCOc1ccccc1")        # phenetole
rw = Chem.RWMol(mol)
idx = rw.AddAtom(Chem.Atom(17))                # a chlorine
rw.AddBond(idx, 4, Chem.BondType.SINGLE)       # onto an aromatic carbon
edited = rw.GetMol()
Chem.SanitizeMol(edited)
print("edited:", Chem.MolToSmiles(edited))
Draw.MolsToGridImage([mol, edited], legends=["phenetole", "after RWMol edit"],
                     molsPerRow=2, subImgSize=(250, 200))
```

Index 4 was an aromatic carbon with one hydrogen on it. Adding a chlorine there gives a chloro-phenetole, and the sanitisation afterwards quietly drops the hydrogen count on that carbon from one to zero.

Notice what made this work: you had to know that index 4 was the atom you wanted. Change the input SMILES and index 4 is a different atom. That fragility is why the following shortcuts, which find their target by pattern rather than by number, are usually the better choice.

```{code-cell} ipython3
paracetamol = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")
# Replace the phenol OH with a methoxy: the replacement's first atom is the join
methylated = AllChem.ReplaceSubstructs(paracetamol,
                                       Chem.MolFromSmarts("[OX2H]"),
                                       Chem.MolFromSmiles("OC"),
                                       replaceAll=True)[0]
Chem.SanitizeMol(methylated)
# Strip a group entirely
stripped = AllChem.DeleteSubstructs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"),
                                    Chem.MolFromSmarts("C(=O)[OH]"))
# And the case that goes wrong
split = AllChem.ReplaceSubstructs(paracetamol, Chem.MolFromSmarts("[CH3][CX3](=O)[NX3]"),
                                  Chem.MolFromSmiles("FC(F)(F)C(=O)N"), replaceAll=True)[0]
print("methylated:", Chem.MolToSmiles(methylated))
print("stripped  :", Chem.MolToSmiles(stripped))
print("split     :", Chem.MolToSmiles(split))
Draw.MolsToGridImage([paracetamol, methylated, stripped],
                     legends=["paracetamol", "O-methylated", "aspirin minus its acid"],
                     molsPerRow=3, subImgSize=(230, 190))
```

Three outcomes, and the third is the lesson.

The first worked: replacing the phenol's `OH` with `OC` gives methoxyacetanilide. It joined in the right place because the replacement fragment's *first* atom is the one used for the join.

The second worked too: deleting the carboxylic acid from aspirin leaves phenyl acetate, a real molecule and a useful scaffold.

The third looks just as reasonable and produced `NC(=O)C(F)(F)F.Oc1ccccc1` — two separate pieces, as the dot in the middle tells you. The query had matched four atoms, including the nitrogen that was attached to the ring, and the replacement fragment had no way of knowing which of its own atoms should take over that bond. So it took over none, and the molecule fell apart.

Whenever a replacement spans the point of attachment, either name the joining atom with `replacementConnectionPoint` or build the product with `molzip`. And whatever you do, check the output for a dot.

Combining molecules is the other half, and is how virtual libraries are built (Chapter 7):

```{code-cell} ipython3
core = Chem.MolFromSmiles("c1ccc(cc1)[*:1]")          # a phenyl with an attachment point
for r_smiles in ["C[*:1]", "CC(C)[*:1]", "FC(F)(F)[*:1]"]:
    r_group = Chem.MolFromSmiles(r_smiles)
    joined = Chem.molzip(Chem.Mol(core), r_group)      # joins matching atom maps
    print(f"{r_smiles:<14} -> {Chem.MolToSmiles(joined)}")
```

`molzip` joins atoms that carry the same map number. The `[*:1]` in each fragment is a labelled socket, and the function plugs together the sockets with matching labels.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.9, 'molzip joins labelled sockets, not numbered atoms')
cs.molecule(ax, 18, 66, "c1ccc(cc1)C", w=22, h=26, label="core with a socket [*:1]")
ax.text(32, 66, "+", ha="center", va="center", fontsize=18, color=cs.INK)
cs.molecule(ax, 46, 66, "CC(C)C", w=18, h=24, label="R-group with [*:1]")
cs.arrow(ax, (58, 66), (68, 66), label="molzip", label_offset=5)
cs.molecule(ax, 84, 66, "CC(C)c1ccccc1", w=26, h=28, label="one molecule")
cs.tip(ax, 50, 26, "No atom indices anywhere, so the code does not break when the input changes.", w=80)
cs.finish(fig, ax, 'Figure 5.4  The labels do the bookkeeping that RWMol would make you do by hand.')
```


## Drawing so that the picture says something

A default drawing is fine for checking that you built what you meant to build. A drawing for a reader is a different thing, and it needs three qualities: every molecule in the same orientation, a highlight that answers the question being asked, and nothing else on the page.

```{code-cell} ipython3
series = ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Nc1ccc(OC)cc1", "CC(=O)Nc1ccc(Cl)cc1",
          "CC(=O)Nc1ccc(C(F)(F)F)cc1"]
mols = [Chem.MolFromSmiles(s) for s in series]
core = Chem.MolFromSmiles("CC(=O)Nc1ccccc1")
rdDepictor.Compute2DCoords(core)
for m in mols:
    rdDepictor.GenerateDepictionMatching2DStructure(m, core)   # same orientation for all
Draw.MolsToGridImage(mols, legends=["4-OH", "4-OMe", "4-Cl", "4-CF3"],
                     molsPerRow=4, subImgSize=(220, 180),
                     highlightAtomLists=[list(m.GetSubstructMatch(core)) for m in mols])
```

Aligning a series to a common core is the single biggest improvement you can make to a figure of analogues. Drawn any old way, your reader re-reads the skeleton four times before noticing the one group that differs. Aligned, the skeleton registers once and the eye goes straight to the difference. The highlight marks the part they all share, so what stands out is what varies.

```{code-cell} ipython3
def annotated(mol, values, legend="", size=(420, 320)):
    """Draw a molecule with a number written beside each atom."""
    mol = Chem.Mol(mol)
    for atom, value in zip(mol.GetAtoms(), values):
        atom.SetProp("atomNote", f"{value:.2f}")
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    d.drawOptions().annotationFontScale = 0.7
    d.drawOptions().legendFontSize = 17
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, legend=legend)
    d.FinishDrawing()
    return SVG(d.GetDrawingText())

m = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")
AllChem.ComputeGasteigerCharges(m)
charges = [a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()]
annotated(m, charges, legend="paracetamol: Gasteiger partial charges")
```

Read the numbers around the molecule. The two oxygens and the nitrogen are negative; the carbons next to them are positive, because those atoms pulled electron density away. That pattern is exactly why the amide oxygen accepts a hydrogen bond and the phenol hydrogen donates one.

Writing a number beside each atom is the clearest way to show any atom-level quantity. Keep the function: in Chapter 20 it will show a model's own explanation of its prediction, one atom at a time.

## Properties: carrying data on a molecule

A `Mol` can hold named properties, which is how SDF fields arrived in Chapter 3 and how you keep an identifier beside a structure through a pipeline.

```{code-cell} ipython3
m = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
m.SetProp("_Name", "MIM-001")                 # names beginning with _ are private by convention
m.SetProp("source", "synthetic example")
m.SetDoubleProp("logS", -1.72)
m.SetIntProp("plate", 1)
print(m.GetPropsAsDict(includePrivate=True))

copy = Chem.Mol(m)                            # a copy keeps the properties
print("copy keeps them:", copy.GetProp("source"))
print("after SMILES round trip:",
      Chem.MolFromSmiles(Chem.MolToSmiles(m)).HasProp("source"))
```

Read the last two lines together. A copy keeps the properties. A trip out to SMILES and back loses them, because a SMILES string has nowhere to put them. This is the most common way a dataset loses its identifiers halfway through a script, and nothing warns you.

Two defences. Keep the identifier in a DataFrame column, not only on the molecule, as Chapter 8 does throughout. And when you save molecules with pickle, tell RDKit to include the properties.

```{code-cell} ipython3
import pickle
Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
restored = pickle.loads(pickle.dumps(m))
print("pickled with properties:", restored.GetPropsAsDict(includePrivate=True))
```

Atom-level properties work the same way, and atom map numbers — the `:1` in `[*:1]` above — are a special case that survives SMILES, which is why reaction code uses them to track which atom went where.

```{admonition} Summary
:class: tip
- Sanitisation derives what the string did not say: rings, aromaticity, valence legality, hybridisation and implicit hydrogens. `MolFromSmiles` runs it all.
- `Chem.SanitizeMol(mol, catchErrors=True)` reports which operation failed instead of raising, which is what a loop over a large file needs.
- Parse with `sanitize=False`, make a specific repair, then sanitise — and record every repair. Never guess at chemistry you cannot verify.
- `RWMol` edits atom by atom; `ReplaceSubstructs`, `DeleteSubstructs` and `molzip` do the common jobs with less bookkeeping.
- Align a series to a common core before drawing it, and highlight what the figure is about.
- Molecules carry named properties; they survive a copy and a pickle (with `SetDefaultPickleProperties`) but not a trip through SMILES.
```

## Exercises

**★ 1.** Take `c1ccc1`, `C1=CC=C1` and `C1=CC=CC=C1`. For each, say whether it parses, and if it fails, which sanitisation operation rejected it and why.

**★ 2.** Write a function that reports, for any molecule, the number of rings, the number of aromatic atoms and the total implicit hydrogen count. Run it on benzene, cyclohexane, pyridine and pyrrole and explain the differences.

**★★ 3.** Extend `repair_quaternary_n` to also repair a neutral three-coordinate oxygen with three single bonds (which should be `[O+]`). Build a list of five broken SMILES, run the repairs, and report how many were recovered.

**★★ 4.** Use `molzip` to build all nine products of combining three cores with three R-groups. Draw them as a grid aligned on the core, and compute the molecular weight of each.

**★★★ 5.** Write a loader for a list of SMILES that, for every failure, records the failing sanitisation operation. Run it on a list containing at least four different kinds of failure, and present the result as a table of failure mode against count. Which failures would you attempt to repair in a real project, and which would you drop?

**★★★ 6.** Build a figure that compares four analogues of a scaffold of your choice: aligned to a common core, with the core highlighted, each annotated with its molecular weight and cLogP in the legend, and the varying substituent highlighted in a second colour. Write two sentences on what the figure shows that a table would not.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Sanitisation decides what a descriptor sees: aromaticity perception changes ring counts, hydrogen-bond donor counts and fingerprint bits alike. When two toolkits disagree about a model's input, this is usually where the disagreement starts.
```
