---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# From Structure to Numbers: 2D and 3D Descriptors

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 1–5. The output of this chapter is the input to every model in the book.
```

A model cannot read a molecule. It reads a row of numbers. **Descriptors** are those numbers: quantities computed from a structure that stand in for size, polarity, flexibility, shape or electronic character.

One RDKit call produces more than two hundred of them, and that ease is a trap. Descriptors are not all the same kind of thing. The difference that matters is this one.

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
fig, ax = cs.scheme(9.6, 4.8, 'Two kinds of descriptor, and only one is safe to quote')
cs.molecule(ax, 15, 70, "CC(C)Cc1ccc(cc1)C(C)C(=O)O", w=26, h=26, label="ibuprofen, as a graph")
cs.arrow(ax, (30, 74), (42, 84), curve=.1, colour=cs.OCEAN)
cs.arrow(ax, (30, 66), (42, 50), curve=-.1, colour=cs.CORAL)
cs.box(ax, 62, 84, "2D: computed from the graph alone", w=34, h=15, colour=cs.OCEAN, bold=True, wrap=34)
cs.detail(ax, 62, 74, "weight, TPSA, rotatable bonds — one molecule, one answer, every time", colour=cs.OCEAN, wrap=44)
cs.box(ax, 62, 50, "3D: computed from a shape you generated", w=34, h=15, colour=cs.CORAL, bold=True, wrap=34)
cs.detail(ax, 62, 40, "radius of gyration, asphericity — a different shape gives a different number", colour=cs.CORAL, wrap=44)
cs.icon(ax, 90, 84, "tick", size=5, colour=cs.SAGE)
cs.icon(ax, 90, 50, "warning", size=6, colour=cs.CORAL)
cs.finish(fig, ax, 'Figure 6.1  A 2D descriptor describes the molecule. A 3D descriptor describes one pose of it.')
```

A 2D descriptor depends only on the graph, so it is defined for anything you can parse and it never changes. A 3D descriptor depends on coordinates, and the molecule did not come with any. Your software had to invent them. Invent a different arrangement and the number moves.

This chapter computes descriptors in bulk, draws that line clearly, generates conformers properly with RDKit's ETKDG method, ranks them by energy with a force field, and then measures how much a 3D descriptor actually moves when the conformer changes. Chapter 9 returns to what each family of descriptors measures; the business here is getting the numbers right in the first place.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, rdMolDescriptors
from rdkit.Chem import rdMolTransforms, rdFreeSASA
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
```

## Descriptors in bulk

`Descriptors.CalcMolDescriptors` returns every descriptor RDKit knows as a dictionary. Applied across a list of molecules it gives the feature matrix that Module 4 will model.

```{code-cell} ipython3
probe = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "nicotine": "CN1CCC[C@H]1c1cccnc1",
    "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "cholesterol": "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
    "metformin": "CN(C)C(=N)NC(=N)N",
}
mols = {name: Chem.MolFromSmiles(smi) for name, smi in probe.items()}

t0 = time.perf_counter()
desc = pd.DataFrame({name: Descriptors.CalcMolDescriptors(m) for name, m in mols.items()}).T
dt = time.perf_counter() - t0
print(f"{desc.shape[1]} descriptors for {desc.shape[0]} molecules in {dt:.2f} s "
      f"({1000 * dt / len(mols):.0f} ms per molecule)")
desc[["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
      "NumRotatableBonds", "RingCount", "FractionCSP3"]].round(2)
```

Two hundred and seventeen columns came back. Eight of them are worth reading now.

- **MolWt** is the molecular weight, and the hydrogen-bond donor and acceptor counts are what they sound like.
- **MolLogP** estimates how oily a molecule is: how it would divide itself between octanol and water. It is computed by adding up a contribution from each atom, so it is a prediction, not a measurement.
- **TPSA**, the topological polar surface area, adds up the surface contributed by the polar atoms, mostly nitrogens and oxygens. It stands in for how hard it is for a molecule to cross a membrane.
- **FractionCSP3** is the share of carbons that are sp³, a rough measure of how three-dimensional a molecule is. Flat aromatic compounds score near zero.

The eight columns already sort the molecules the way a chemist would. Cholesterol is heavy, greasy and almost all sp³. Glucose and metformin are small and extremely polar. Caffeine sits in between.

Two practical points before you feed a matrix like this to a model. First, some descriptors fail on some molecules and return `NaN` or an infinity, and a model will not train on those.

```{code-cell} ipython3
bad_columns = desc.columns[desc.isna().any() | np.isinf(desc.select_dtypes("number")).any()]
print("columns with NaN or inf:", list(bad_columns) or "none")
print("constant columns (no information):",
      int((desc.nunique() == 1).sum()), "of", desc.shape[1])
```

Nothing failed here, but 68 of the 217 columns are the same value for all eight molecules. A column that never varies tells a model nothing.

Second, many descriptors are near-copies of each other. RDKit reports several variants of one idea, so a matrix of 217 columns holds far fewer than 217 independent facts. Chapter 9 measures that overlap and Chapter 14 deals with it.

## The line between 2D and 3D

Everything above came from the graph alone. A **3D descriptor** needs coordinates, and RDKit refuses to invent them quietly: ask for one without a conformer and you get an error. That refusal is a kindness, because the alternative would be a number with nothing behind it.

```{code-cell} ipython3
ibuprofen = Chem.MolFromSmiles(probe["ibuprofen"])
try:
    rdMolDescriptors.CalcNPR1(ibuprofen)
except Exception as exc:
    print("without a conformer:", type(exc).__name__, "-", str(exc)[:80])

mol3d = Chem.AddHs(ibuprofen)
AllChem.EmbedMolecule(mol3d, randomSeed=0xf00d)
AllChem.MMFFOptimizeMolecule(mol3d)
print("with a conformer:")
for name, fn in [("NPR1", rdMolDescriptors.CalcNPR1), ("NPR2", rdMolDescriptors.CalcNPR2),
                 ("radius of gyration", rdMolDescriptors.CalcRadiusOfGyration),
                 ("asphericity", rdMolDescriptors.CalcAsphericity),
                 ("PBF (planarity)", rdMolDescriptors.CalcPBF)]:
    print(f"  {name:<22} {fn(mol3d):.3f}")
```

Those five numbers describe a shape, so it helps to know what shapes they describe.

NPR1 and NPR2 are the **normalised principal moments of inertia**. Spin a molecule about each of its three axes: the moments say how hard each spin is, and normalising leaves two numbers that place any shape inside one triangle.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.8, 'The shape triangle: where a molecule sits between rod, disc and sphere')
import numpy as np
tri = np.array([[20, 20], [52, 80], [84, 20]])
ax.fill(tri[:, 0], tri[:, 1], color="#dceaf4", zorder=1)
ax.plot(list(tri[:, 0]) + [20], list(tri[:, 1]) + [20], color=cs.OCEAN, lw=2, zorder=2)
for (x, y), (mx, my), name, smiles in [((20, 20), (14, 33), "rod", "C#CC#CC#C"), ((52, 80), (72, 86), "disc", "c1ccc2ccccc2c1"),
                                       ((84, 20), (90, 33), "sphere", "CC(C)(C)C(C)(C)C")]:
    cs.molecule(ax, mx, my, smiles, w=17, h=13, labels=False)
    ax.text(x, y - 6, name, ha="center", fontsize=10.5, color=cs.OCEAN, fontweight="bold", zorder=6)
    ax.scatter([x], [y], s=70, color=cs.OCEAN, zorder=6)
ax.scatter([46], [41], s=170, color=cs.CORAL, edgecolors="white", zorder=5)
ax.text(49, 41, "most drug-sized molecules land in here", va="center", fontsize=9.5, color=cs.CORAL, zorder=6)
cs.detail(ax, 52, 14, "the corners are ideal shapes; nothing real reaches them", wrap=60, fontsize=9)
cs.finish(fig, ax, 'Figure 6.2  NPR1 against NPR2. Every molecule falls somewhere in this triangle.')
```

The other three are simpler. The **radius of gyration** says how far the mass sits from the centre, so it measures spread. **Asphericity** says how far the molecule is from being a ball. The **plane-of-best-fit distance** says how flat it is: fit the best plane through the atoms and measure how far they stray from it.

```{admonition} ⚠️ A 3D descriptor is a property of a conformer
:class: warning
Quote a 3D descriptor and you are quoting a number about one arrangement of atoms that your software invented. Whether that arrangement resembles the one in a protein pocket, a crystal or a solution is a separate question, and usually unanswered. Chapter 18 returns to how much this limits what 3D features can do for a model.
```

## Generating conformers properly

How does a program turn a flat graph into a three-dimensional shape? RDKit's **ETKDG** method does it in two moves. First, distance geometry: it works out how far every pair of atoms must be from every other, given the bonds, and finds positions that satisfy those distances. Then it corrects the result using torsion angles measured in real crystal structures, because pure geometry is happy to produce arrangements that chemistry never adopts {cite:p}`riniker2015`.

Three choices decide whether you get a usable set of shapes: hydrogens, how many conformers, and the random seed.

```{code-cell} ipython3
def conformers(smiles, n_confs=None, seed=0xC0FFEE, prune=0.5):
    """Embed an ensemble, refine it with MMFF, and return (mol, energies sorted)."""
    heavy = Chem.MolFromSmiles(smiles)
    rot = rdMolDescriptors.CalcNumRotatableBonds(heavy)
    mol = Chem.AddHs(heavy)
    if n_confs is None:                       # a common rule of thumb
        n_confs = 50 if rot <= 5 else (200 if rot <= 10 else 300)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune             # discard near-duplicates
    AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)
    energies = np.array([e for converged, e in results])
    return mol, energies, rot

for name in ["aspirin", "ibuprofen", "cholesterol"]:
    mol, energies, rot = conformers(probe[name])
    rel = energies - energies.min()
    print(f"{name:<12} {rot} rotatable bonds, {mol.GetNumConformers():>3} conformers kept, "
          f"lowest {energies.min():8.2f} kcal/mol, "
          f"{int((rel < 3).sum())} within 3 kcal/mol of it")
```

Three points of craft are built into that function, and all three are commonly got wrong.

**Add the hydrogens first.** Geometry depends on them. A conformer generated from the heavy atoms alone is simply wrong, and this is the most frequent mistake in 3D cheminformatics code. The `Chem.AddHs` call is not optional.

**Scale the number of conformers with flexibility.** A rigid molecule has few shapes to find; a chain with ten rotatable bonds has an enormous number. The rule of thumb in the function (50, 200 or 300 by rotatable-bond count) is a starting point, not a law.

**Set the seed.** Without one, the same script gives different numbers on different days. The fact that this is rarely noticed says something uncomfortable about how often 3D descriptors get checked.

Two more settings do quiet work. `pruneRmsThresh` discards a new conformer that is nearly the same shape as one already found, which is why the counts printed above are far below the numbers requested: ibuprofen kept 11 of 50, and aspirin just 2. Then `MMFFOptimizeMoleculeConfs` relaxes each surviving shape downhill to its nearest local minimum and reports its energy, so the set can be ranked from most to least stable.

```{code-cell} ipython3
mol, energies, _ = conformers(probe["ibuprofen"])
rel = np.sort(energies - energies.min())
k_T = 0.593                                     # kcal/mol at 298 K
weights = np.exp(-rel / k_T)
weights /= weights.sum()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].plot(rel, marker="o", ms=3, lw=1, color=OCEAN)
axes[0].axhline(3, color=CORAL, ls="--", lw=1.2, label="3 kcal/mol window")
axes[0].set(xlabel="conformer, ranked", ylabel="relative energy / kcal mol$^{-1}$",
            title="Ibuprofen conformer energies")
axes[0].legend(frameon=False, fontsize=9)
axes[1].plot(np.cumsum(weights), color=PLUM)
axes[1].set(xlabel="conformer, ranked", ylabel="cumulative Boltzmann weight",
            title="How few conformers matter at 298 K", ylim=(0, 1.02))
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
print(f"{int(np.searchsorted(np.cumsum(weights), 0.9)) + 1} conformers carry 90% of the "
      f"Boltzmann weight, out of {len(rel)} kept")
```

The right-hand curve is the one to study. It asks: if you had a flask of this molecule at room temperature, how many of these shapes would actually be occupied?

The answer comes from the Boltzmann factor, `exp(-E / kT)`. At 298 K, `kT` is about 0.6 kcal/mol, so a shape 1 kcal/mol above the best is roughly five times rarer, and one 3 kcal/mol above it is rarer still but not absent.

For ibuprofen, eight of the eleven conformers are needed to account for 90 % of the population. No single structure is "the" conformer of ibuprofen; the molecule is genuinely wandering between many. For a molecule with a deeper energy well the same curve would rise almost vertically, with one or two shapes carrying everything.

Either way, do not average a descriptor over every conformer you happened to generate, because that gives a high-energy shape nobody adopts the same weight as the one everybody does. Take the lowest-energy conformer, or weight by the Boltzmann factor, or keep only an energy window. Any of the three is defensible. Not saying which you did is not.

## Shape, and how much it moves

Now the point of the chapter. Compute a 3D descriptor for every conformer of one molecule and look at the spread.

```{code-cell} ipython3
def shape_table(smiles, name):
    mol, energies, _ = conformers(smiles)
    rel = energies - energies.min()
    rows = []
    for conf_id, e in zip([c.GetId() for c in mol.GetConformers()], rel):
        rows.append({"molecule": name, "conf": conf_id, "rel_E": e,
                     "NPR1": rdMolDescriptors.CalcNPR1(mol, confId=conf_id),
                     "NPR2": rdMolDescriptors.CalcNPR2(mol, confId=conf_id),
                     "Rg": rdMolDescriptors.CalcRadiusOfGyration(mol, confId=conf_id)})
    return pd.DataFrame(rows)

shapes = pd.concat([shape_table(probe[n], n)
                    for n in ["aspirin", "ibuprofen", "nicotine", "cholesterol"]])
summary = shapes.groupby("molecule").agg(
    conformers=("conf", "size"),
    NPR1_min=("NPR1", "min"), NPR1_max=("NPR1", "max"),
    Rg_lowest=("Rg", "first"), Rg_mean=("Rg", "mean"), Rg_spread=("Rg", lambda s: s.max() - s.min()))
summary.round(3)
```

Read the `Rg_spread` column, which is the gap between the largest and smallest radius of gyration among one molecule's own conformers.

Aspirin: 0.001. It is rigid, every conformer is much the same size, and quoting a single value is harmless.

Nicotine: 0.013. Still small.

Ibuprofen: 0.222. Cholesterol: 0.853.

Now compare those last two numbers with the gap *between* molecules: aspirin sits at 2.43 and cholesterol at 4.94. Cholesterol's own conformers vary by nearly a sixth of the distance between two quite different compounds. Feed one conformer's value to a model and part of what the model learns is which shape your script happened to generate that day. That is not a reason to avoid 3D descriptors; it is a reason to generate an ensemble, to choose an aggregation deliberately, and to report it.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.2, 5.4))
triangle = [(0.0, 1.0), (0.5, 0.5), (1.0, 1.0), (0.0, 1.0)]   # rod, disc, sphere
ax.plot(*zip(*triangle), color="#c9d4da", lw=1)
for (name, g), colour in zip(shapes.groupby("molecule"), [OCEAN, CORAL, PLUM, SAGE]):
    keep = g[g.rel_E < 5]
    ax.scatter(keep.NPR1, keep.NPR2, s=22, alpha=0.65, color=colour, label=f"{name} ({len(keep)})")
for x, y, label, ha, va in [(0.0, 1.02, "rod", "left", "bottom"),
                            (0.5, 0.47, "disc", "center", "top"),
                            (1.0, 1.02, "sphere", "right", "bottom")]:
    ax.text(x, y, label, ha=ha, va=va, fontsize=11, color="#51606b")
ax.set(xlabel="NPR1  (I$_1$/I$_3$)", ylabel="NPR2  (I$_2$/I$_3$)",
       title="Shape space: conformers within 5 kcal/mol", xlim=(-0.05, 1.08), ylim=(0.42, 1.10))
ax.legend(frameon=False, fontsize=9, loc="lower left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

This triangle is the standard shape plot and it rewards a careful look. Aspirin's two conformers land on top of each other half-way down the rod–disc edge, where flat rigid molecules belong, and nicotine makes a single tight knot near the rod corner: for molecules like these, one point describes the shape fairly. Ibuprofen and cholesterol lie towards the rod corner and spread out along it, cholesterol over a wide arc, because a flexible molecule genuinely *has* several shapes. A single point per molecule — which is what a descriptor column hands a model — throws that spread away.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Shape matters because binding sites are shaped. Rod-like molecules thread into narrow channels; discs stack against flat surfaces; the sp³-rich, three-dimensional compounds that medicinal chemists have been urged to make for twenty years sit towards the sphere corner. The NPR plot is how a library's shape diversity is usually reported.
```

## What it costs

3D work is orders of magnitude slower than 2D, which decides where it can be used.

```{code-cell} ipython3
timings = []
for name in ["metformin", "aspirin", "ibuprofen", "cholesterol"]:
    m = Chem.MolFromSmiles(probe[name])
    t0 = time.perf_counter()
    Descriptors.CalcMolDescriptors(m)
    t_2d = time.perf_counter() - t0
    t0 = time.perf_counter()
    conformers(probe[name])
    t_3d = time.perf_counter() - t0
    timings.append({"molecule": name,
                    "rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
                    "2D descriptors (ms)": 1000 * t_2d,
                    "conformers + MMFF (ms)": 1000 * t_3d,
                    "ratio": t_3d / t_2d})
pd.DataFrame(timings).set_index("molecule").round(1)
```

Tens of times slower for a rigid molecule, thousands of times for a flexible one — and the cost grows faster than the descriptor list does, because every extra rotatable bond multiplies the conformers worth generating. For a virtual screen of a million compounds (Chapter 21) that is the difference between an afternoon and a month, which is why a screening cascade puts cheap 2D filters first and generates conformers only for what survives them.

```{admonition} Summary
:class: tip
- `Descriptors.CalcMolDescriptors` gives 200+ graph descriptors in one call; check for `NaN`, infinities and constant columns before modelling.
- A 3D descriptor is a property of a conformer, not of a molecule, and raises an error if no conformer exists.
- Add hydrogens before embedding, scale the number of conformers with rotatable bonds, set a random seed, and prune near-duplicates.
- Refine with MMFF and rank by energy: a handful of conformers usually carries almost all of the Boltzmann weight at room temperature.
- For flexible molecules a 3D descriptor varies as much across conformers as it does between molecules. Choose an aggregation — lowest energy, Boltzmann-weighted or an energy window — and report which.
- 3D is thousands of times slower than 2D, which is why screening cascades compute it last.
```

## Exercises

**★ 1.** Compute the full descriptor matrix for ten molecules of your choice and report how many columns are constant across your set. Why does a constant column carry no information for a model?

**★ 2.** Generate conformers for caffeine and for a short peptide of your choice. Report the number kept after pruning for each and explain the difference in one sentence.

**★★ 3.** For one flexible molecule, generate ensembles with three different random seeds and compare the lowest energy found and the radius of gyration of the lowest-energy conformer. How reproducible is each?

**★★ 4.** Write a function that returns a Boltzmann-weighted average of any 3D descriptor over an ensemble at a given temperature. Use it to compare the weighted and lowest-energy radius of gyration for five molecules, and say when the two differ most.

**★★★ 5.** Make the NPR shape plot for a set of twenty molecules you choose to span rods, discs and spheres, using only the lowest-energy conformer of each. Then repeat with a Boltzmann-weighted average position per molecule, and write a paragraph on how the picture changes and which version you would publish.

**★★★ 6.** Measure how the conformer-generation time scales with rotatable bond count across at least fifteen molecules. Fit a simple model to the relationship, and use it to estimate the compute time needed to generate ensembles for a library of 100 000 drug-like compounds on your machine.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Chapter 8 wraps this computation in a pipeline so that it is cached, parallel and reproducible; Chapter 9 asks what each descriptor family actually measures; and Chapter 18 asks the harder question of whether the 3D information is worth its cost in a model at all.
```
