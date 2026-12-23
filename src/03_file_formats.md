---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Connection Tables and Files: MOL, SDF and Friends

```{admonition} 🔵 Foundations · basic Python is enough
:class: track-1
Uses Chapters 1 and 2. Some of the file handling will be familiar from any Python course.
```

A SMILES string is a sentence; a MOL file is a table. The two carry different things, and the difference decides which one you should be storing. SMILES records what is bonded to what and, if you are careful, the stereochemistry; it says nothing about where the atoms are. A **connection table** — the format at the heart of MOL and SDF files, designed at Molecular Design Limited in the 1980s and still the lingua franca of chemical data exchange — lists every atom with its coordinates and every bond with its order, which means it can carry a drawing, a 3D conformation, wedge bonds, explicit hydrogens and atom-by-atom annotations that a line notation cannot.

That is why almost every real dataset you download arrives as an **SDF**: a connection table per compound, each followed by an arbitrary list of named properties — measured activities, identifiers, assay conditions, whatever the depositor attached. Learning to read and write this format properly is what lets you take data in and give results back without quietly dropping half of what was there. This chapter opens a molblock line by line, writes and reads an SDF with properties, streams a file too large to hold in memory, and then looks hard at what is lost in each conversion between formats.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
import gzip
import io
from pathlib import Path
import pandas as pd

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
WORK = Path("chem_files")          # everything this chapter writes goes here
WORK.mkdir(exist_ok=True)
print("writing to", WORK.resolve())
```

## A molblock, line by line

`Chem.MolToMolBlock` produces the V2000 connection table for a molecule. It is plain text, and it is short enough to read.

```{code-cell} ipython3
ethanol = Chem.MolFromSmiles("CCO")
AllChem.Compute2DCoords(ethanol)                 # a molblock needs coordinates
block = Chem.MolToMolBlock(ethanol)
print(block)
```

Four parts. The first three lines are the **header**: a name (empty here), a line for the program that wrote the file, and a comment line. Then the **counts line**, `  3  2  0  0  0  0  0  0  0  0999 V2000`, which says three atoms, two bonds and, after a run of legacy fields, the format version. Then the **atom block**, one line per atom: x, y and z coordinates, the element symbol, and more legacy fields. Then the **bond block**, one line per bond: first atom, second atom, bond order, and the stereo flag. `M  END` closes it.

Two details matter in practice. Atom indices in a molblock start at **1**, while RDKit's `GetIdx()` starts at 0, which is a classic off-by-one when you parse these files by hand. And the coordinates here are a *drawing*: `Compute2DCoords` laid the molecule out for display, with every z equal to zero. A file from a crystal structure or a conformer generator carries real 3D coordinates in the same slot, and nothing in the format tells you which you have — you have to look at the z column.

```{code-cell} ipython3
def table_from_block(block):
    """Pull the atom and bond blocks of a V2000 molblock into two DataFrames."""
    lines = block.split("\n")
    n_atoms, n_bonds = int(lines[3][0:3]), int(lines[3][3:6])
    atoms = pd.DataFrame(
        [{"idx(file)": i + 1, "element": lines[4 + i][31:34].strip(),
          "x": float(lines[4 + i][0:10]), "y": float(lines[4 + i][10:20]),
          "z": float(lines[4 + i][20:30])} for i in range(n_atoms)])
    start = 4 + n_atoms
    bonds = pd.DataFrame(
        [{"atom 1": int(lines[start + j][0:3]), "atom 2": int(lines[start + j][3:6]),
          "order": int(lines[start + j][6:9]), "stereo": int(lines[start + j][9:12])}
         for j in range(n_bonds)])
    return atoms, bonds

atoms, bonds = table_from_block(block)
print(atoms.to_string(index=False), "\n")
print(bonds.to_string(index=False))
```

Fixed-width columns, not comma-separated: the format predates CSV conventions and every field sits at a defined character position. That is why a molblock with a slightly wrong number of spaces fails to parse in one toolkit and works in another, and why you should never assemble one by hand with string concatenation when `MolToMolBlock` will do it correctly.

### What the table can carry that a string cannot

Three things, and each is a reason that data arrives as SDF rather than SMILES.

```{code-cell} ipython3
glucose = Chem.MolFromSmiles("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")
with_h = Chem.AddHs(glucose)
AllChem.Compute2DCoords(with_h)
print("heavy-atom block :", Chem.MolToMolBlock(glucose).count("\n"), "lines")
print("with hydrogens   :", Chem.MolToMolBlock(with_h).count("\n"), "lines")

AllChem.EmbedMolecule(with_h, randomSeed=0xC0FFEE)    # a real 3D conformer
AllChem.MMFFOptimizeMolecule(with_h)
z = [with_h.GetConformer().GetAtomPosition(i).z for i in range(with_h.GetNumAtoms())]
print("conformer is 3D:", with_h.GetConformer().Is3D())
print(f"z runs from {min(z):.2f} to {max(z):.2f} A, so this is a real conformation")
```

Explicit hydrogens, real coordinates, and — the third — **wedge bonds**, the drawing convention that puts a bond in front of or behind the plane of the page. A molblock stores stereochemistry twice over: once in the bond block's stereo flag (1 for a wedge, 6 for a hash) and once, when the file was written by a modern program, in the coordinates themselves. RDKit reads the wedges and assigns configuration from them.

```{code-cell} ipython3
wedged = """
  Mrv  01012600002D

  5  4  0  0  1  0            999 V2000
    0.0000    0.0000    0.0000 C   0  0
    1.2990    0.7500    0.0000 C   0  0
   -1.2990    0.7500    0.0000 O   0  0
    0.0000   -1.5000    0.0000 C   0  0
    2.5981    0.0000    0.0000 C   0  0
  1  2  1  0
  1  3  1  1
  1  4  1  0
  2  5  1  0
M  END
"""
m = Chem.MolFromMolBlock(wedged)
print("parsed:", Chem.MolToSmiles(m))
print("stereocentres:", Chem.FindMolChiralCenters(m, includeUnassigned=True,
                                                  useLegacyImplementation=False))
m
```

The molecule is butan-2-ol, and the `1` in the fourth column of the bond line `1  3  1  1` is the wedge on the C–O bond, and it is what turns a flat drawing into a defined stereocentre. If a supplier sends you structures drawn without wedges, no amount of processing will recover the configuration; the information was never in the file.

## SDF: connection tables with data attached

An SDF file is one or more molblocks, each followed by property fields in the form `> <name>` on one line, the value on the next, a blank line between fields, and `$$$$` to end the record. RDKit writes them with `SDWriter` and reads them with `SDMolSupplier`, and properties travel on the molecule object as named properties.

```{code-cell} ipython3
# Synthetic data: five compounds with made-up measurements, written for this example.
batch = pd.DataFrame({
    "compound_id": ["MIM-001", "MIM-002", "MIM-003", "MIM-004", "MIM-005"],
    "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1",
               "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
               "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O"],
    "logS_measured": [-1.72, -1.03, -3.97, -0.88, -4.21],   # synthetic, not experimental
    "assay_plate": ["P1", "P1", "P2", "P2", "P3"],
})

sdf_path = WORK / "batch.sdf"
writer = Chem.SDWriter(str(sdf_path))
for row in batch.itertuples():
    mol = Chem.MolFromSmiles(row.smiles)
    AllChem.Compute2DCoords(mol)
    mol.SetProp("_Name", row.compound_id)                  # the title line of the record
    mol.SetProp("logS_measured", str(row.logS_measured))
    mol.SetProp("assay_plate", row.assay_plate)
    writer.write(mol)
writer.close()

first_record = sdf_path.read_text().split("$$$$")[0]
print("M  END" + first_record.split("M  END")[1].rstrip())   # the data part of record 1
print("$$$$")
print("file size:", sdf_path.stat().st_size, "bytes for", len(batch), "compounds")
```

The tail of the record shows the field syntax. Note that every value is written as **text**: an SDF has no types, so a number comes back as a string and must be converted. Forgetting that is how a column of activities ends up sorted alphabetically, with `-10.2` between `-1.0` and `-2.3`.

```{code-cell} ipython3
records = []
for mol in Chem.SDMolSupplier(str(sdf_path)):
    if mol is None:                                  # a record that failed to parse
        continue
    props = mol.GetPropsAsDict()                     # converts numbers where it can
    records.append({"name": mol.GetProp("_Name"),
                    "smiles": Chem.MolToSmiles(mol),
                    **props})
back = pd.DataFrame(records)
print(back.dtypes.to_string())
back
```

`GetPropsAsDict` does the conversion for you where a value looks numeric, which is why `logS_measured` comes back as a float while `assay_plate` stays text. When you read a file written by someone else, check the dtypes before you trust them.

### Streaming a file too large to hold

`SDMolSupplier` loads an index of the whole file, which is convenient for a few thousand compounds and impossible for a few million. `ForwardSDMolSupplier` reads forwards only, one record at a time, from any file-like object — including a gzip stream, which is how large collections are usually distributed.

```{code-cell} ipython3
gz_path = WORK / "batch.sdf.gz"
with gzip.open(gz_path, "wb") as fh:
    fh.write(sdf_path.read_bytes())

kept, failed, heavy_atoms = 0, 0, []
with gzip.open(gz_path, "rb") as fh:
    for mol in Chem.ForwardSDMolSupplier(fh):
        if mol is None:
            failed += 1
            continue
        kept += 1
        heavy_atoms.append(mol.GetNumAtoms())

print(f"{kept} records read, {failed} unparseable")
print(f"mean heavy atoms {sum(heavy_atoms) / kept:.1f}")
print(f"compressed {gz_path.stat().st_size} B vs plain {sdf_path.stat().st_size} B")
```

The pattern to copy is the `if mol is None: continue` with a counter beside it. Public SDF files routinely contain records that no toolkit can parse — a broken valence, a truncated block, an exotic query feature — and a loop that silently skips them will under-report your dataset size without ever saying so. Count the failures and print the count.

```{code-cell} ipython3
broken = sdf_path.read_text().replace("  1  2  1  0", "  1 99  1  0", 1)   # a bond to an atom that does not exist
(WORK / "broken.sdf").write_text(broken)
good, bad = 0, 0
for mol in Chem.SDMolSupplier(str(WORK / "broken.sdf")):
    good += mol is not None
    bad += mol is None
print(f"{good} parsed, {bad} failed — and the loop ran to the end without raising")
```

## What each conversion costs

Every format carries a subset of what a molecule is, so every conversion loses something. The table below is the summary; the code underneath demonstrates the two losses that cause the most trouble.

| From → to | Kept | Lost |
|---|---|---|
| SMILES → molblock | atoms, bonds, stereo | nothing (coordinates are invented) |
| molblock → SMILES | atoms, bonds, stereo | coordinates, wedges, atom-by-atom data |
| SDF → DataFrame of SMILES | structures, properties you copy across | coordinates, any property you forget |
| any → SMILES without `isomericSmiles` | connectivity | stereochemistry (Chapter 1) |
| 3D SDF → 2D depiction | connectivity, stereo if re-perceived | conformation |

```{code-cell} ipython3
# 1. Coordinates do not survive a trip through SMILES.
mol3d = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
AllChem.EmbedMolecule(mol3d, randomSeed=7)
print("before:", mol3d.GetNumConformers(), "conformer(s), 3D:", mol3d.GetConformer().Is3D())
round_tripped = Chem.MolFromSmiles(Chem.MolToSmiles(mol3d))
print("after :", round_tripped.GetNumConformers(), "conformer(s)")

# 2. Properties do not survive unless you carry them yourself.
tagged = Chem.MolFromSmiles("CCO")
tagged.SetProp("batch", "P7")
print("property after SMILES round trip:",
      Chem.MolFromSmiles(Chem.MolToSmiles(tagged)).HasProp("batch"))
```

Both results are obvious once stated and both are forgotten weekly. A pipeline that reads an SDF, converts to SMILES for convenience, models, and writes results out has thrown away the conformers and every field the depositor attached. If you need them later, keep the original file and join back on an identifier — which is exactly what the InChIKey of Chapter 2 is for.

One conversion that does *not* lose what you might expect:

```{code-cell} ipython3
chiral = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
AllChem.Compute2DCoords(chiral)
via_block = Chem.MolFromMolBlock(Chem.MolToMolBlock(chiral))
print("original :", Chem.MolToSmiles(chiral))
print("via block:", Chem.MolToSmiles(via_block))
print("stereo preserved:", Chem.MolToSmiles(chiral) == Chem.MolToSmiles(via_block))
```

Stereochemistry survives the trip because `MolToMolBlock` writes wedge bonds derived from the `@` marker, and `MolFromMolBlock` reads them back. It survives only because both ends of the conversion were done properly: a molblock written without coordinates, or with the wedges stripped, would come back flat.

```{admonition} 📊 Where real files come from
:class: data-note
The SDF files you will meet are mostly from PubChem, ChEMBL and ZINC (Chapter 4), from your own instruments and ELN exports, and from suppliers' catalogues. Every one of them has its own property names, its own conventions for salts, and its own idea of what belongs in the title line. Read the first record of any new file before you write a loop over it.
```

```{admonition} Summary
:class: tip
- A connection table lists atoms with coordinates and bonds with orders in fixed-width columns; indices start at 1, not 0.
- MOL and SDF can carry what SMILES cannot: coordinates, explicit hydrogens, wedge bonds and arbitrary named properties.
- Nothing in the format says whether coordinates are a 2D drawing or a real conformation; check the z column.
- `SDWriter` and `SDMolSupplier` move molecules and properties in and out; every SDF property is text until you convert it, and `GetPropsAsDict` does the obvious conversions.
- `ForwardSDMolSupplier` streams a large or gzipped file one record at a time; always count the `None` records rather than skipping them silently.
- Every conversion costs something. SMILES loses coordinates and properties; a molblock without wedges loses stereochemistry. Keep the original file and join back on an identifier.
```

## Exercises

**★ 1.** Write caffeine to a molblock and parse the counts line, atom block and bond block by hand into DataFrames, as in this chapter. Check your atom count against `GetNumAtoms()` and explain the difference if the molecule has explicit hydrogens.

**★ 2.** Generate a 3D conformer of ibuprofen, write it as a MOL file, read it back and show that the coordinates survived. Then round-trip the same molecule through SMILES and show that they did not.

**★★ 3.** Build an SDF of ten compounds of your choice with two properties each, one numeric and one text. Read it back, check the dtypes, and show what happens if you sort on the numeric column before converting it from text.

**★★ 4.** Write a loader that streams a gzipped SDF, keeps the records that parse, and returns a DataFrame with one column per property found anywhere in the file, filling missing values with `NA`. Test it on a file where one record is missing a property.

**★★★ 5.** Take a molecule with a defined stereocentre and write it to a molblock three ways: normally, with the wedge flags set to zero, and with `kekulize=False`. Read each back and report which conversions preserved the configuration and the aromaticity, with an explanation of each result.

**★★★ 6.** Write a function that compares two SDF files compound by compound on InChIKey and reports: compounds in both, in only one, and in both but with a differing value for a named property. Test it on two synthetic files you build yourself, with at least one deliberate mismatch of each kind.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
The property fields read here are where labels come from: the activity or solubility column that a model is trained to predict in Module 4 usually arrives as an SDF field written by whoever ran the assay. Chapter 4 cleans those labels; Chapter 8 keeps the identifier beside the features so you can always get back to this file.
```
