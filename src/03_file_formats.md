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

A SMILES string is a sentence; a MOL file is a table. The two carry different things, and the difference decides which one you should be storing.

SMILES records what is bonded to what and, if you are careful, the stereochemistry. It says nothing about *where the atoms are*. Two people can draw the same molecule in completely different poses and the SMILES will be identical.

A **connection table** does record where the atoms are. It lists every atom with its x, y and z coordinates, and every bond with its order. That means it can carry things a line of text cannot: a drawing, a 3D shape, wedge bonds, explicit hydrogens, and notes attached to single atoms. This format sits at the heart of MOL and SDF files. It was designed at Molecular Design Limited, decades ago, and it is still the common language of chemical data exchange.

That is why so many real datasets arrive as an **SDF**. Think of an SDF as a stack of index cards. Each card holds one compound: its connection table at the top, and below it any facts the depositor wanted to attach, such as a measured activity, an identifier or an assay condition.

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
fig, ax = cs.scheme(9.6, 5.4, 'One molecule, two ways of writing it down')
cs.molecule(ax, 50, 76, "CC(O)CC", w=22, h=26, label="butan-2-ol")
cs.arrow(ax, (38, 74), (24, 64), curve=0.12, colour=cs.OCEAN)
cs.arrow(ax, (62, 74), (76, 64), curve=-0.12, colour=cs.PLUM)
cs.box(ax, 20, 53, "SMILES: a sentence\nCCC(C)O", w=32, h=17, colour=cs.OCEAN, bold=True, wrap=30)
cs.box(ax, 80, 53, "connection table: a table\nx, y, z, element … atom, atom, order", w=36, h=17, colour=cs.PLUM, bold=True, wrap=38)
for k, (left, right) in enumerate([("bonds and stereo", "bonds and stereo"), ("no coordinates", "a drawing or a 3D shape"),
                                   ("nothing attached", "named properties (in an SDF)")]):
    y = 36 - 9 * k
    cs.icon(ax, 7, y, "tick" if k == 0 else "cross", size=2.8, colour=cs.SAGE if k == 0 else cs.CORAL)
    ax.text(10, y, left, va="center", fontsize=9, color=cs.INK)
    cs.icon(ax, 65, y, "tick", size=2.8, colour=cs.SAGE)
    ax.text(68, y, right, va="center", fontsize=9, color=cs.INK)
cs.finish(fig, ax, 'Figure 3.1  A string is compact; a table has room for everything else.')
```

Reading and writing this format properly is what lets you take data in and give results back without quietly dropping half of what was there. The chapter goes in four steps. First we open a molblock and read it line by line. Then we write and read an SDF with properties attached. Then we stream a file too large to hold in memory. Finally we look hard at what is lost each time you convert from one format to another.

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

It looks dense, but it has only four parts, and they always come in the same order.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 5.6, 'The four parts of a molblock')
rows = [(82, 15, "header: three lines", "name, program that wrote it, comment", cs.INK),
        (65, 11, "3  2  0 …  V2000", "counts line: 3 atoms, 2 bonds, format version", cs.CORAL),
        (45, 20, "x  y  z  C\nx  y  z  C\nx  y  z  O", "atom block: one line per atom, position then element", cs.OCEAN),
        (24, 14, "1  2  1  0\n2  3  1  0", "bond block: first atom, second atom, order, stereo flag", cs.SAGE),
        (10, 8, "M  END", "the end marker", cs.INK)]
for y, h, text, says, colour in rows:
    cs.box(ax, 20, y, text, w=32, h=h, colour=colour, bold=True, fontsize=9.5, wrap=34, radius=1)
    ax.text(39, y, says, va="center", fontsize=9.5, color=colour)
cs.molecule(ax, 88, 56, "CCO", w=18, h=24, label="ethanol: atoms 1, 2 and 3")
cs.finish(fig, ax, 'Figure 3.2  Header, counts, atoms, bonds. Every V2000 molblock follows this plan.')
```

1. The first three lines are the **header**: a name (empty here), a line for the program that wrote the file, and a comment line.
2. Then comes the **counts line**, `  3  2  0  0  0  0  0  0  0  0999 V2000`. It says three atoms, two bonds and, after a run of old fields nobody uses, the format version.
3. The **atom block** has one line per atom: x, y and z coordinates, then the element symbol, then more old fields.
4. The **bond block** has one line per bond: first atom, second atom, bond order, and a stereo flag. `M  END` closes the record.

Two details matter in practice.

**Counting starts at 1.** The first atom in a molblock is atom 1, but RDKit's `GetIdx()` calls the same atom 0. If you ever read these files by hand, this is the mistake you will make first.

**The coordinates may be only a drawing.** Here `Compute2DCoords` laid the molecule out flat for display, so every z is zero. A file from a crystal structure carries real 3D positions in exactly the same columns. RDKit writes `2D` or `3D` in the second header line, but other programs may leave it blank, so look at the z column before you trust the numbers.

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

Look at how the function finds each value. It does not split on commas or spaces. It cuts each line at fixed positions: characters 0 to 9 are x, characters 10 to 19 are y, and so on.

This is called a **fixed-width** format, and it explains a common frustration. If someone adds or removes a single space, every value after it shifts out of its slot. One program may cope and another may fail on the same file. So never build a molblock by gluing strings together. `MolToMolBlock` does it correctly every time.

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

The first two things are on show here. Adding hydrogens makes the block longer, because each hydrogen now has its own line. Embedding the molecule gives it a real shape, and you can see that from the z values, which are no longer all zero.

The third is **wedge bonds**. These are the solid and hashed triangles chemists draw to show a bond coming towards you or going away from you. In a flat drawing, the wedge is the only thing that says which mirror image you mean. The bond block stores it as a number in the stereo column: 1 for a solid wedge, 6 for a hashed one. In a 3D file no wedge is needed, because the positions themselves show the arrangement.

RDKit reads the wedges and works out the configuration from them. The next block is butan-2-ol, written out by hand so you can see the flag.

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

Find the bond line `1  3  1  1`. It says: atom 1 is joined to atom 3, by a single bond, with a solid wedge. That last `1` is the only thing that turns this flat drawing into one definite stereocentre.

The lesson works in reverse too. If a supplier sends you flat structures drawn without wedges, no software can work out the configuration afterwards. The information was never in the file.

## SDF: connection tables with data attached

A MOL file describes one molecule and stops. An **SDF** extends the idea in two simple ways: it can hold many molecules, and each one can carry data.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 5.0, 'An SDF is a stack of index cards')
for k in (2, 1):
    cs.box(ax, 27 + 2.2 * k, 53 + 3.2 * k, "", w=44, h=62, colour=cs.OCEAN, fill="white", radius=1.2, zorder=2 - k * .5)
cs.box(ax, 27, 53, "", w=44, h=62, colour=cs.OCEAN, fill="white", radius=1.2, zorder=3)
cs.molecule(ax, 27, 70, "CC(=O)Oc1ccccc1C(=O)O", w=26, h=22)
ax.text(27, 54.5, "molblock:  … M  END", ha="center", fontsize=9, color=cs.OCEAN, fontweight="bold", zorder=9)
ax.text(8, 46, "> <logS_measured>\n-1.72\n\n> <assay_plate>\nP1", ha="left", va="top", fontsize=9, color=cs.PLUM, zorder=9)
ax.text(27, 23.6, "\\$\\$\\$\\$", ha="center", fontsize=11, color=cs.CORAL, fontweight="bold", zorder=9)
for y, says, colour in [(68, "the structure, exactly as in a MOL file", cs.OCEAN), (41, "named properties: a name line, a value line, a blank line", cs.PLUM),
                        (25, "four dollar signs end the record", cs.CORAL)]:
    cs.arrow(ax, (63, y), (57, y), colour=colour, width=1.5)
    ax.text(64.5, y, cs._wrap(says, 34), va="center", fontsize=9.5, color=colour)
cs.finish(fig, ax, 'Figure 3.3  One record of an SDF. The next record starts straight after the dollar signs.')
```

Each record is a molblock, followed by its properties. A property is written as `> <name>` on one line and the value on the next, with a blank line after it. The line `$$$$` ends the record, and the next compound begins.

In RDKit, `SDWriter` writes these files and `SDMolSupplier` reads them. The properties travel on the molecule object itself: you attach one with `SetProp` and read it back with `GetProp`. The special property `_Name` is the title line at the top of the record.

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

The end of the record shows the field layout just described. Notice one thing: every value is written as plain **text**. An SDF has no idea that `-1.72` is a number.

This matters as soon as you sort. Text is sorted letter by letter, so `-10.2` lands between `-1.0` and `-2.3`, because `1` comes before `2`. The list looks sorted and is wrong. Always convert numeric fields to numbers before doing anything with them.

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

`GetPropsAsDict` helps here. If a value looks like a number, it converts it. That is why `logS_measured` came back as a float while `assay_plate` stayed as text.

It can only go by appearances, though. A batch code such as `0042` looks like a number and would lose its zeros; an activity written as `>10` does not look like one and stays text. When a file comes from someone else, print the dtypes and read them before you go on.

### Streaming a file too large to hold

`SDMolSupplier` lets you jump to any record, as you would in a list. That is convenient, but it needs a plain file it can move around in, and it is tempting to pull every molecule into memory at once. For a few thousand compounds that is fine. For a few million it is not.

`ForwardSDMolSupplier` works like a conveyor belt instead. One record arrives, you deal with it, and it is gone before the next one comes. You cannot go back, but the memory used stays small however long the file is. It also reads straight from a compressed gzip file, which is how large collections are usually shared.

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

The pattern worth copying is `if mol is None`, with a counter beside it.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.9, 'Reading a large file as a conveyor belt')
cs.icon(ax, 9, 62, "database", size=8, colour=cs.OCEAN, label="batch.sdf.gz")
cs.arrow(ax, (15, 62), (25, 62), label="one record", label_offset=5)
cs.box(ax, 36, 62, "did it parse?", w=19, h=16, colour=cs.INK, bold=True)
cs.arrow(ax, (47, 66), (59, 78), colour=cs.SAGE, label="yes", label_offset=5)
cs.arrow(ax, (47, 58), (59, 44), colour=cs.CORAL, label="None", label_offset=-6)
cs.icon(ax, 64, 80, "tick", size=4.5, colour=cs.SAGE)
ax.text(68, 80, "use it, then let it go", va="center", fontsize=10, color=cs.SAGE)
cs.icon(ax, 64, 42, "cross", size=4.5, colour=cs.CORAL)
ax.text(68, 42, "add 1 to the failure count", va="center", fontsize=10, color=cs.CORAL)
cs.tip(ax, 50, 20, "At the end, print both numbers. A skipped record nobody counted is a silent error.", w=80)
cs.finish(fig, ax, 'Figure 3.4  Memory use stays flat, and nothing disappears without being counted.')
```

Public files often contain records that a toolkit cannot parse: an atom with too many bonds, a block cut short, an unusual query feature. A loop that skips them in silence leaves you with a smaller dataset and no warning. Count the failures and print the count.

To see this for real, the next cell damages one record on purpose. It rewrites a bond so that it points to atom 99, which does not exist.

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

No format holds everything there is to know about a molecule. So whenever you move from one format to another, ask one question: *does the new format have a place for everything the old one held?* Whatever has no place is dropped, and no warning is given.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, 'What falls off on the way from SDF to SMILES')
cs.icon(ax, 10, 62, "document", size=9, colour=cs.PLUM, label="SDF")
for x, y, text, keep in [(34, 85, "atoms and bonds", True), (34, 69, "stereochemistry", True), (34, 53, "3D coordinates", False),
                         (34, 37, "named properties", False)]:
    colour = cs.SAGE if keep else cs.CORAL
    cs.box(ax, x, y, text, w=26, h=11, colour=colour, fontsize=10)
    if keep:
        cs.arrow(ax, (48, y), (74, 66 + (y - 77) * .5), colour=colour)
    else:
        cs.arrow(ax, (48, y), (57, y - 10), colour=colour, curve=-.25, dashed=True)
        ax.text(59, y - 10, "lost", va="center", fontsize=10, color=colour, fontweight="bold")
cs.box(ax, 87, 66, "SMILES", w=20, h=16, colour=cs.OCEAN, bold=True, fontsize=12)
cs.tip(ax, 50, 12, "Keep the original file, and keep an InChIKey so you can find your way back to it.", w=80)
cs.finish(fig, ax, 'Figure 3.5  Two things survive the conversion and two do not.')
```

The table lists the common conversions. The code below it demonstrates the two losses that cause the most trouble.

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

Both results are obvious once stated, and both are easy to forget.

Picture a typical project. You read an SDF, convert to SMILES because it is convenient, train a model, and write the results out. Somewhere in the middle you lost the 3D shapes and every field the depositor attached, and nothing told you. The cure is simple: keep the original file, and keep an identifier in your table so you can join the two again. That is exactly what the InChIKey of Chapter 2 is for.

One conversion that does *not* lose what you might expect:

```{code-cell} ipython3
chiral = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
AllChem.Compute2DCoords(chiral)
via_block = Chem.MolFromMolBlock(Chem.MolToMolBlock(chiral))
print("original :", Chem.MolToSmiles(chiral))
print("via block:", Chem.MolToSmiles(via_block))
print("stereo preserved:", Chem.MolToSmiles(chiral) == Chem.MolToSmiles(via_block))
```

Stereochemistry survived. `MolToMolBlock` saw the `@` in the SMILES and turned it into a wedge bond; `MolFromMolBlock` saw the wedge and turned it back into an `@`.

It survived only because both ends did their job. If the wedges had been stripped out on the way, the molecule would have come back with no configuration at all.

```{admonition} 📊 Where real files come from
:class: data-note
The SDF files you will meet are mostly from PubChem, ChEMBL and ZINC (Chapter 4), from your own instruments and ELN exports, and from suppliers' catalogues. Every one of them has its own property names, its own conventions for salts, and its own idea of what belongs in the title line. Read the first record of any new file before you write a loop over it.
```

```{admonition} Summary
:class: tip
- A connection table lists atoms with coordinates and bonds with orders in fixed-width columns; indices start at 1, not 0.
- MOL and SDF can carry what SMILES cannot: coordinates, explicit hydrogens, wedge bonds and arbitrary named properties.
- Coordinates may be a flat drawing or a real shape. The header may say `2D` or `3D`, but check the z column to be sure.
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
