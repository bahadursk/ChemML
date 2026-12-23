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

Every chapter so far has called `Chem.MolFromSmiles` and taken the result on trust. That function does far more than parse: between the text going in and the molecule coming out, RDKit works out which atoms are aromatic, how many hydrogens each atom carries, what the rings are, and whether the valences are possible at all — a process called **sanitisation**. Understanding it is the difference between a pipeline that silently drops five per cent of a public dataset and one that salvages those records on purpose, and between a drawing that looks right and one that is right.

This chapter opens up sanitisation and shows how to run it in pieces, how to rescue molecules that fail it, how to edit a molecule atom by atom when you need to build or modify structures in code, how to draw molecules so that a reader learns something from the picture, and how to attach data to a molecule so that it survives the rest of your pipeline.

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

Parse a SMILES with sanitisation switched off and you get the bare graph: atoms and bonds exactly as written, with none of the chemistry worked out. Comparing that molecule with the sanitised one shows what the step contributes.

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

The unsanitised molecule knows that atom 0 was written in lower case, so it is flagged aromatic, but it has no ring information, no hybridisation and no hydrogen count: those are *derived* properties, and deriving them is sanitisation's job. Run it explicitly and you can choose which parts to do.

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

Read it as a sequence of derivations. Ring perception comes first, because aromaticity cannot be assigned without knowing the rings. Kekulisation then assigns alternating single and double bonds, which is why the aromatic flag drops away and `SANITIZE_SETAROMATICITY` has to put it back. `SANITIZE_PROPERTIES` is the valence check, the step that rejects a pentavalent carbon. Hybridisation and hydrogen counts come last. The `not computed` entries are worth noticing: several of these operations invalidate the ring cache, so a molecule part-way through sanitisation is in a state where perfectly ordinary questions have no answer. In normal use you call none of this, because `MolFromSmiles` runs the lot. It matters when a molecule fails, because then you want to know *which* operation failed.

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

`catchErrors=True` turns an exception into a returned flag naming the operation that failed, which is what you want inside a loop over a hundred thousand records. The two valence failures are caught by `SANITIZE_PROPERTIES`: `CN(C)(C)C` is a nitrogen with four single bonds and no charge, and the *tert*-butyl-like carbon has five. The five-membered all-carbon aromatic ring `c1cccc1` fails later, at `SANITIZE_KEKULIZE`, because no arrangement of single and double bonds satisfies five aromatic carbons — a different kind of error with a different remedy. The nitrogen's fix is chemical, not computational: it should have been written `C[N+](C)(C)C`.

### Salvaging what you can

Sometimes a record is wrong in a way you can repair, and throwing it away loses real data. The pattern is: parse without sanitising, fix the specific problem, then sanitise.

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

Two records that `MolFromSmiles` would have returned `None` for are now usable choline-like cations. Repairs like this must be *specific*: a rule that guesses at a structure you cannot verify will put invented chemistry into your dataset. Fixing an obviously missing charge is reasonable; guessing which of two tautomers a depositor meant is not.

```{admonition} ⚠️ Record every repair
:class: warning
Keep a column saying which records were repaired and how, exactly as the standardisation pipeline of Chapter 4 did. If a model later behaves strangely on a subset, the first question is whether those are the repaired rows.
```

## Editing a molecule

`Mol` objects are read-only. To change one you use an `RWMol`, which supports adding and removing atoms and bonds, or one of the higher-level functions that wrap it.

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

Index 4 was an aromatic CH; adding a chlorine to it gives a chloro-phenetole, and sanitisation afterwards fixes the hydrogen count. For common edits there are shortcuts that are harder to get wrong.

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

Three outcomes, and the third is the lesson. Replacing the phenol gives methoxyacetanilide, because the replacement fragment's first atom is used as the join. Deleting the carboxylic acid from aspirin leaves phenyl acetate, which is a real molecule and a useful scaffold. The last call looks reasonable and produces two disconnected fragments: the query matched four atoms including the nitrogen that was attached to the ring, and the replacement had no way of knowing which of its own atoms should take over that bond. When a replacement spans the point of attachment, give `replacementConnectionPoint` explicitly or build the product with `molzip` instead — and always check the output for a dot.

Combining molecules is the other half, and is how virtual libraries are built (Chapter 7):

```{code-cell} ipython3
core = Chem.MolFromSmiles("c1ccc(cc1)[*:1]")          # a phenyl with an attachment point
for r_smiles in ["C[*:1]", "CC(C)[*:1]", "FC(F)(F)[*:1]"]:
    r_group = Chem.MolFromSmiles(r_smiles)
    joined = Chem.molzip(Chem.Mol(core), r_group)      # joins matching atom maps
    print(f"{r_smiles:<14} -> {Chem.MolToSmiles(joined)}")
```

`molzip` connects atoms carrying the same map number, which keeps the chemistry explicit and avoids the index bookkeeping that makes `RWMol` code fragile.

## Drawing so that the picture says something

A default drawing is fine for checking a structure. A drawing for a reader needs three things: a consistent orientation, a highlight that answers the question being asked, and no clutter.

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

Aligning every member of a series to the same core is the single biggest improvement you can make to a figure of analogues: the eye then compares the substituents instead of re-reading each skeleton. The highlight marks the shared core, so the difference is what stands out.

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

The two oxygens and the nitrogen carry the negative charge, their neighbouring carbons the compensating positive — which is the pattern that makes the amide a hydrogen-bond acceptor and the phenol a donor. Writing per-atom numbers onto a structure is the clearest way to present any atom-level quantity, and in Chapter 20 the same function will display a model's atom-level attributions.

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

Properties survive a copy and die in a round trip through SMILES, which is the single most common way a dataset loses its identifiers halfway through a script. Two defences: carry the identifier in a DataFrame column rather than only on the molecule, and, when you must pickle molecules, tell RDKit to include the properties.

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
