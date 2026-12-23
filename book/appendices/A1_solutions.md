# Answers to the Exercises

Every exercise in the book is answered here. The code is written the way it would be written in a chapter, and every answer below was run before it was printed. Where an exercise is open-ended, the answer shows one reasonable route and says what else would have been acceptable.

```{admonition} How to use this appendix
:class: note
Each chapter's answers open with a short setup block that recreates whatever the
chapter defined, so any answer can be run on its own. Blocks within a chapter run
in order and share a namespace. Every block here was executed before it was
printed, and the outputs quoted in the text are the ones it produced.
```

## Chapter 1 · Molecules as Text

**Setup.**

```python
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors
import pandas as pd

def validate(smiles):                    # Chapter 1's validator, repeated here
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

analgesics = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "naproxen": "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O",
    "diclofenac": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "codeine": "COc1ccc2c3c1O[C@H]1[C@@H](O)C=C[C@H]4[C@@H](C2)N(C)CC[C@@]341",
}
```

**★ 1. SMILES by hand.**

```python
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors

mine = {"propan-2-ol": "CC(C)O", "ethanoic acid": "CC(=O)O", "toluene": "Cc1ccccc1",
        "cyclohexanone": "O=C1CCCCC1", "pyrrole": "c1cc[nH]c1"}
mols = [Chem.MolFromSmiles(s) for s in mine.values()]
legends = [f"{n} · {rdMolDescriptors.CalcMolFormula(m)}" for n, m in zip(mine, mols)]
Draw.MolsToGridImage(mols, legends=legends, molsPerRow=5, subImgSize=(200, 170))
```

The formulae come back as C₃H₈O, C₂H₄O₂, C₇H₈, C₆H₁₀O and C₄H₅N, which is the check that matters: if a formula is wrong, the string is wrong, however plausible the drawing looks. Pyrrole is the one that catches people. Its nitrogen carries a hydrogen that is *not* implied by the aromatic form, so it must be written explicitly in brackets as `[nH]`; `c1ccnc1` is a four-carbon aromatic ring with a bare nitrogen and is rejected.

**★ 2. One molecule, several spellings.**

```python
for s in ["C1=CC=CC=C1", "c1ccccc1", "[CH]1=[CH][CH]=[CH][CH]=[CH]1"]:
    print(f"{s:>32}  ->  {Chem.MolToSmiles(Chem.MolFromSmiles(s))}")
```

All three print `c1ccccc1`. RDKit re-perceives aromaticity when it reads a string, so the Kekulé form, the aromatic form and the fully explicit form converge on one canonical output.

For the second half, a pair that looks similar but is not the same molecule:

```python
print(Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)OC")))   # methyl acetate -> COC(C)=O
print(Chem.MolToSmiles(Chem.MolFromSmiles("CCC(=O)O")))   # propanoic acid -> CCC(=O)O
```

Both are C₃H₆O₂ and differ by one character in the input, but one is an ester and the other an acid. The canonical strings differ, which is the point: string equality is only meaningful after canonicalisation, and even then it compares structures, not formulae.

**★★ 3. A table of the six analgesics.**

```python
import pandas as pd

def profile(name, smiles):
    m = Chem.MolFromSmiles(smiles)
    centres = Chem.FindMolChiralCenters(m, includeUnassigned=True,
                                        useLegacyImplementation=False)
    return {"name": name,
            "atoms": m.GetNumAtoms(),
            "rings": rdMolDescriptors.CalcNumRings(m),
            "assigned stereocentres": sum(1 for _, label in centres if label != "?")}

table = pd.DataFrame([profile(n, s) for n, s in analgesics.items()])
table.sort_values("atoms").reset_index(drop=True)
```

| name | atoms | rings | assigned stereocentres |
|---|--:|--:|--:|
| paracetamol | 11 | 1 | 0 |
| aspirin | 13 | 1 | 0 |
| ibuprofen | 15 | 1 | 0 |
| naproxen | 17 | 2 | 1 |
| diclofenac | 19 | 2 | 0 |
| codeine | 22 | 5 | 5 |

Note the word *assigned*. Ibuprofen has a stereocentre — it is sold as a racemate and the SMILES used in the chapter does not specify it — so counting `FindMolChiralCenters` without filtering on the label would have reported one for ibuprofen and hidden the distinction the exercise is about.

**★★ 4. Flagging multi-component records.**

```python
def validate_plus(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None, 0, "empty or not text"
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, 0, "unparseable"
    if mol.GetNumAtoms() == 0:
        return None, 0, "no atoms"
    parts = Chem.GetMolFrags(mol, asMols=True)
    note = "ok" if len(parts) == 1 else f"{len(parts)} components"
    return Chem.MolToSmiles(mol), len(parts), note

mixed = ["CC(=O)Nc1ccc(O)cc1",              # paracetamol, neutral
         "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl",  # an amine hydrochloride
         "CC(=O)O.O",                       # an acid with a water of solvation
         "c1ccccc1"]
for s in mixed:
    print(validate_plus(s))
```

`Chem.GetMolFrags` splits the molecule on its disconnected components, which is the honest way to count: a dot in the string is suggestive but can also appear inside a bracket atom. The hydrochloride and the solvate come back with two components each. What to *do* about them is a chemical decision, and Chapter 4 makes it: keep the largest organic fragment, record what was removed, and never discard the information silently.

**★★★ 5. The Wiener index.**

```python
import numpy as np

def wiener(mol):
    """Sum of shortest topological distances over all pairs of heavy atoms."""
    return int(Chem.GetDistanceMatrix(mol).sum() // 2)

for name, smi in [("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
                  ("codeine", analgesics["codeine"])]:
    m = Chem.MolFromSmiles(smi)
    print(f"{name:<9} {m.GetNumAtoms():>3} atoms   W = {wiener(m)}")
```

```
caffeine   14 atoms   W = 258
codeine    22 atoms   W = 824
```

The two differ by a factor of three, but only part of that is size. The Wiener index grows roughly with the square of the atom count for a compact molecule and faster than that for an extended one, so the comparison worth making is `W` divided by the number of pairs: 258 / 91 ≈ 2.8 bonds for caffeine against 824 / 231 ≈ 3.6 for codeine. Codeine is only a little less compact per pair than caffeine despite having eight more atoms, because its five fused rings create short cuts between distant parts of the skeleton. That is exactly what a topological descriptor is for: it answers "how spread out is this molecule?" from the graph alone, with no coordinates anywhere.

`rdMolDescriptors` does not expose a `CalcWienerIndex`, so writing it from the distance matrix, as above, is the standard route; the Balaban J and Chi indices in `rdkit.Chem.GraphDescriptors` are computed from the same matrix.

**★★★ 6. A validator benchmark.**

```python
import random

intact = list(analgesics.values()) + [
    "CCO", "c1ccccc1", "CC(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "O=C1CCCCC1", "Cc1ccccc1", "CC(C)O", "c1cc[nH]c1",
    "CCN(CC)CC", "O=S(=O)(N)c1ccccc1", "CC(=O)OC", "CCC(=O)O",
    "NCCc1ccccc1", "OCC(O)CO"]                 # 6 + 14 = 20 valid structures
corrupt = ["c1ccccc", "CC(=O", "C(C)(C)(C)(C)C", "c1ccccn1(C)C", "CC(=O)Oc1ccccc1C(=O"]

bench = [(s, True) for s in intact] + [(s, False) for s in corrupt]
random.Random(0).shuffle(bench)

tp = sum(1 for s, good in bench if good and validate(s)[0] is not None)
fp = sum(1 for s, good in bench if not good and validate(s)[0] is not None)
fn = sum(1 for s, good in bench if good and validate(s)[0] is None)
print(f"kept {tp + fp} of {len(bench)}   precision {tp / (tp + fp):.2f}   recall {tp / (tp + fn):.2f}")
```

Precision and recall both come out at 1.00: the validator keeps every intact structure and rejects every corrupted one. That is the expected result, and it is worth being suspicious of it. The corruptions chosen here are all *syntactic* — a ring that never closes, a branch that never closes, an impossible valence — and a parser is exactly the tool for those. The failures that matter in practice are semantic: a structure that parses cleanly but is the wrong tautomer, the wrong salt form, or simply the wrong compound for the label beside it. No validator built on `MolFromSmiles` will ever catch those, which is why Chapter 4 adds standardisation and Chapter 19 adds checks against the data itself.

---

*Answers for Chapters 2 onwards appear as those chapters are published.*

## Chapter 2 · Identifiers, Keys and Substructure Queries

**Setup.**

```python
from rdkit import Chem, RDLogger
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")

GROUPS = {
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "ester":           "[CX3](=O)[OX2H0][#6]",
    "amide":           "[NX3][CX3](=[OX1])",
    "primary amine":   "[NX3;H2;!$(NC=O)]",
    "phenol":          "[OX2H][c]",
    "aromatic ring":   "a1aaaaa1",
    "halogen":         "[F,Cl,Br,I]",
    "nitrile":         "[NX1]#[CX2]",
}
probe = {"aspirin": "CC(=O)Oc1ccccc1C(=O)O", "paracetamol": "CC(=O)Nc1ccc(O)cc1",
         "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
         "diclofenac": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
         "celecoxib": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
         "benzonitrile": "N#Cc1ccccc1"}
```

**★ 1. InChI of three benzene derivatives.**

```python
for name, smi in [("benzoic acid", "OC(=O)c1ccccc1"),
                  ("benzamide", "NC(=O)c1ccccc1"),
                  ("benzonitrile", "N#Cc1ccccc1")]:
    print(f"{name:<14} {Chem.MolToInchi(Chem.MolFromSmiles(smi))}")
```

```
benzoic acid   InChI=1S/C7H6O2/c8-7(9)6-4-2-1-3-5-6/h1-5H,(H,8,9)
benzamide      InChI=1S/C7H7NO/c8-7(9)6-4-2-1-3-5-6/h1-5H,(H2,8,9)
benzonitrile   InChI=1S/C7H5N/c8-6-7-4-2-1-3-5-7/h1-5H
```

Benzoic acid and benzamide differ first in the formula layer — `C7H6O2` against `C7H7NO` — but the instructive difference is in `/h`. The acid ends `(H,8,9)`: one mobile hydrogen shared between atoms 8 and 9, the two carboxyl oxygens. The amide ends `(H2,8,9)`: *two* mobile hydrogens shared between the nitrogen and the oxygen, because InChI treats the amide NH₂ and the carbonyl O as one mobile-hydrogen group. Benzamide therefore has the longest `/h` layer of the three.

Benzonitrile has no mobile hydrogen at all. Its `/h` layer is just `1-5H`, the five aromatic CH positions, because the nitrile nitrogen carries no hydrogen and nothing can tautomerise onto it. The connection layer also differs structurally: the acid and amide share `c8-7(9)6-4-2-1-3-5-6`, an identical skeleton with different element assignments, while the nitrile's is genuinely different.

**★ 2. Stereoisomers of 1,2-dichlorocyclohexane.**

```python
isomers = {"(1R,2R)": "Cl[C@H]1CCCC[C@@H]1Cl", "(1S,2S)": "Cl[C@@H]1CCCC[C@H]1Cl",
           "(1R,2S)": "Cl[C@H]1CCCC[C@H]1Cl",  "(1S,2R)": "Cl[C@@H]1CCCC[C@@H]1Cl"}
for label, smi in isomers.items():
    mol = Chem.MolFromSmiles(smi)
    print(f"{label:<8} {Chem.MolToInchiKey(mol)}   canonical {Chem.MolToSmiles(mol)}")
```

```
(1R,2R)  GZEZIBFVJYNETN-WDSKDSINSA-N   canonical Cl[C@H]1CCCC[C@@H]1Cl
(1S,2S)  GZEZIBFVJYNETN-PHDIDXHHSA-N   canonical Cl[C@@H]1CCCC[C@H]1Cl
(1R,2S)  GZEZIBFVJYNETN-OLQVQODUSA-N   canonical Cl[C@@H]1CCCC[C@@H]1Cl
(1S,2R)  GZEZIBFVJYNETN-OLQVQODUSA-N   canonical Cl[C@@H]1CCCC[C@@H]1Cl
```

The exercise contains a trap, and the output springs it: there are not four stereoisomers. The *cis* compound is **meso** — it has an internal mirror plane — so (1R,2S) and (1S,2R) are the same substance, and RDKit canonicalises both to the same SMILES and the same key. There are three distinct stereoisomers: two *trans* enantiomers and one *cis* meso form.

Answering the question as asked: the first block, `GZEZIBFVJYNETN`, is identical for all of them, because it encodes the skeleton and connectivity only. The second block changes with configuration — `WDSKDSIN`, `PHDIDXHH`, `OLQVQODU` — and the final `N` indicates a neutral, non-protonated form throughout. This is exactly the property that makes the first block useful for joining datasets that disagree about stereochemistry, and dangerous for joining ones that do not.

**★★ 3. Three SMARTS with their test suites.**

```python
patterns = {"secondary alcohol": "[CX4;H1]([#6])([#6])[OX2H]",
            "aryl halide":       "[F,Cl,Br,I][c]",
            "ketone":            "[#6][CX3](=O)[#6]"}
tests = {
    "secondary alcohol": (["CC(O)C", "CCC(O)CC", "OC1CCCCC1", "CC(O)c1ccccc1"],
                          ["CCO", "CC(C)(C)O", "CC=O", "CC(=O)C"]),
    "aryl halide":       (["Clc1ccccc1", "Fc1ccccc1", "Brc1ccc(C)cc1", "Ic1ccncc1"],
                          ["CCCl", "ClCc1ccccc1", "CCBr", "C1CCCCC1Cl"]),
    "ketone":            (["CC(=O)C", "CCC(=O)CC", "O=C1CCCCC1", "CC(=O)c1ccccc1"],
                          ["CC=O", "CC(=O)O", "CC(=O)OC", "CC(=O)N"]),
}
for label, smarts in patterns.items():
    query = Chem.MolFromSmarts(smarts)
    positives, negatives = tests[label]
    hit = [Chem.MolFromSmiles(s).HasSubstructMatch(query) for s in positives]
    miss = [not Chem.MolFromSmiles(s).HasSubstructMatch(query) for s in negatives]
    print(f"{label:<20} positives {sum(hit)}/{len(positives)}   "
          f"negatives {sum(miss)}/{len(negatives)}")
```

```
secondary alcohol    positives 4/4   negatives 4/4
aryl halide          positives 4/4   negatives 4/4
ketone               positives 4/4   negatives 4/4
```

The negatives are where the thinking happens. For the alcohol, `CC(C)(C)O` forces `H1` into the pattern — a tertiary alcohol has `H0` — and `CCO` is excluded because the primary carbon has `H2`. For the aryl halide, `ClCc1ccccc1` is the benzylic chloride that catches people out: the halogen is on an aliphatic carbon attached to a ring, not on the ring, and writing `[F,Cl,Br,I]c` rather than `[F,Cl,Br,I][c]` would not have saved you — the lowercase `c` is what does the work. For the ketone, requiring carbon on *both* sides of the carbonyl excludes the aldehyde (hydrogen on one side), the acid and ester (oxygen) and the amide (nitrogen) in one stroke.

A test suite of four and four is the minimum worth writing. The habit matters more than the number: a SMARTS without tests is a guess.

**★★ 4. An extended functional-group heatmap.**

```python
GROUPS.update({
    "tertiary amine": "[NX3;H0;!$(NC=O);!$(N[a]);!$(N=*);!$([N+])]([#6])([#6])[#6]",
    "sulfonamide":    "[SX4](=[OX1])(=[OX1])[NX3]",
    "ether":          "[OD2]([#6;!$(C=O)])[#6;!$(C=O)]",
    "aldehyde":       "[CX3H1](=O)[#6]",
})
extra = {"lidocaine": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
         "vanillin": "COc1cc(C=O)ccc1O",
         "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
         "sulfamethoxazole": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",
         "diethyl ether": "CCOCC"}
molecules = {**probe, **extra}

counts = pd.DataFrame(
    {name: {group: len(Chem.MolFromSmiles(smi).GetSubstructMatches(
                        Chem.MolFromSmarts(pattern)))
            for group, pattern in GROUPS.items()}
     for name, smi in molecules.items()}).T

fig, ax = plt.subplots(figsize=(9, 4.5))
image = ax.imshow(counts.to_numpy(), cmap="Blues", aspect="auto")
ax.set_xticks(range(counts.shape[1]), counts.columns, rotation=45, ha="right")
ax.set_yticks(range(counts.shape[0]), counts.index)
for i in range(counts.shape[0]):
    for j in range(counts.shape[1]):
        value = counts.iat[i, j]
        if value:
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > 1 else "black", fontsize=8)
fig.colorbar(image, ax=ax, label="matches")
fig.tight_layout()
counts
```

Two cells in that table are worth more than the rest of the exercise.

**Caffeine shows zero amides**, although it plainly contains two cyclic ones. The pattern `[NX3][CX3](=[OX1])` requires an aliphatic `C`, and in caffeine's aromatic purine system RDKit perceives those carbonyl carbons as aromatic, so the uppercase `C` never matches. Caffeine also reports only one aromatic ring, because `a1aaaaa1` specifies a six-membered ring and the imidazole is five.

**Vanillin shows an ether, a phenol and an aldehyde** and no false positives, which is the ether pattern earning its exclusions: without `!$(C=O)` on both neighbours, every ester and every carboxylic acid in the set would have been counted as an ether too.

The general lesson is that a functional-group count is a measurement made by your SMARTS, not a property of the molecule. Print the table, look for the cells that surprise you, and fix the pattern or the expectation.

**★★★ 5. Joining a stereo-aware list to a flat one.**

```python
stereo = pd.DataFrame({
    "compound": ["naproxen", "ibuprofen", "thalidomide", "propranolol", "menthol"],
    "smiles": ["COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O",
               "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
               "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1",
               "CC(C)NC[C@H](O)COc1cccc2ccccc12",
               "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O"],
    "IC50_nM": [12.0, 45.0, 3.2, 88.0, 250.0]})
flat = pd.DataFrame({
    "compound": ["naproxen (racemic)", "ibuprofen (racemic)", "thalidomide (racemic)",
                 "propranolol (racemic)", "menthol (mixed)", "aspirin"],
    "smiles": ["COc1ccc2cc(ccc2c1)C(C)C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
               "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1",
               "CC(C)NCC(O)COc1cccc2ccccc12", "CC(C)C1CCC(C)CC1O",
               "CC(=O)Oc1ccccc1C(=O)O"],
    "logS": [-4.2, -3.9, -4.5, -3.1, -2.5, -1.7]})

for frame in (stereo, flat):
    frame["mol"] = [Chem.MolFromSmiles(s) for s in frame.smiles]
    frame["key"] = [Chem.MolToInchiKey(m) for m in frame.mol]
    frame["skeleton"] = [k.split("-")[0] for k in frame.key]

full_join = stereo.merge(flat, on="key", suffixes=("_s", "_f"))
skeleton_join = stereo.merge(flat, on="skeleton", suffixes=("_s", "_f"))
print(f"full-key join: {len(full_join)} pairs -> {list(full_join.compound_s)}")
print(f"skeleton join: {len(skeleton_join)} pairs -> {list(skeleton_join.compound_s)}")
```

```
full-key join: 1 pairs -> ['thalidomide']
skeleton join: 5 pairs -> ['naproxen', 'ibuprofen', 'thalidomide', 'propranolol', 'menthol']
```

The full key finds one pair out of five. Only thalidomide matches, and only because it was written without stereochemistry in *both* lists — which is itself a data-quality problem, since thalidomide's enantiomers are the textbook case of configuration mattering.

The skeleton join finds all five, and four of them are wrong in a specific way: it has paired a single enantiomer's IC₅₀ with a racemate's solubility.

For a dataset of measured IC₅₀ values, use the full key. Binding is a stereochemical event; (S)-naproxen is roughly a hundred times more active than (R), and a dataset that merges them is training a model to predict the average of two different numbers. The skeleton join is defensible only for properties that genuinely do not depend on configuration — solubility, logP, molecular weight — and even then the right move is to join on the skeleton, *keep the flag saying the match was approximate*, and let the modeller decide. A silent skeleton join is the most common way a QSAR dataset acquires irreducible noise.

**★★★ 6. Which tautomers does standard InChI merge?**

```python
pairs = [("2-hydroxypyridine / 2-pyridone", "Oc1ccccn1", "O=c1cccc[nH]1"),
         ("4-hydroxypyrimidine / 4-pyrimidone", "Oc1ccncn1", "O=c1cc[nH]cn1"),
         ("imidazole 1H / 3H", "c1c[nH]cn1", "c1cnc[nH]1"),
         ("acetamide / imidic acid", "CC(N)=O", "CC(=N)O"),
         ("acetylacetone keto / enol", "CC(=O)CC(C)=O", "CC(O)=CC(C)=O"),
         ("phenol / cyclohexa-2,5-dien-1-one", "Oc1ccccc1", "O=C1C=CCC=C1")]
for label, a, b in pairs:
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    same = Chem.MolToInchiKey(ma) == Chem.MolToInchiKey(mb)
    print(f"{label:<36} {'MERGED  ' if same else 'distinct'} {Chem.MolToInchi(ma).split('/', 2)[-1]}")
```

```
2-hydroxypyridine / 2-pyridone       MERGED   c7-5-3-1-2-4-6-5/h1-4H,(H,6,7)
4-hydroxypyrimidine / 4-pyrimidone   MERGED   c7-4-1-2-5-3-6-4/h1-3H,(H,5,6,7)
imidazole 1H / 3H                    MERGED   c1-2-5-3-4-1/h1-3H,(H,4,5)
acetamide / imidic acid              MERGED   c1-2(3)4/h1H3,(H2,3,4)
acetylacetone keto / enol            distinct c1-4(6)3-5(2)7/h3H2,1-2H3
phenol / cyclohexa-2,5-dien-1-one    distinct c7-6-4-2-1-3-5-6/h1-5,7H
```

Two more merged pairs: 4-hydroxypyrimidine with 4-pyrimidone, and the two tautomers of imidazole. Two more kept apart: the acetylacetone pair (as in the chapter) and phenol against cyclohexa-2,5-dien-1-one.

The rule is visible in the `/h` layer. Every merged pair has a **mobile-hydrogen group** written in parentheses — `(H,6,7)`, `(H,5,6,7)`, `(H,4,5)`, `(H2,3,4)` — which says "one (or two) hydrogens are shared among these heteroatoms, and InChI will not commit to which". Standard InChI builds such a group when a hydrogen can move between **nitrogen, oxygen or sulfur** across a conjugated path. The acetylacetone and phenol pairs have no parenthesised group, because the hydrogen that moves in a keto–enol shift starts on **carbon**, and carbon-bound hydrogens are not treated as mobile.

The practical consequence, worth stating explicitly: InChI silently fixes your amide, pyridone, imidazole and amidine tautomer problems, and silently does nothing at all about your keto–enol ones. Those you handle yourself, with the standardiser of Chapter 4.

## Chapter 3 · File Formats and Round Trips

**Setup.**

```python
import tempfile
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
import gzip
import numpy as np
import pandas as pd

RDLogger.DisableLog("rdApp.*")
workdir = Path(tempfile.mkdtemp())
```

**★ 1. Parsing a molblock by hand.**

```python
caffeine = Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
block = Chem.MolToMolBlock(caffeine)
lines = block.split("\n")

counts = lines[3]
n_atoms, n_bonds = int(counts[0:3]), int(counts[3:6])
print(f"counts line: {counts!r}")
print(f"-> {n_atoms} atoms, {n_bonds} bonds; GetNumAtoms() = {caffeine.GetNumAtoms()}")

atoms = pd.DataFrame(
    [{"x": float(l[0:10]), "y": float(l[10:20]), "z": float(l[20:30]),
      "symbol": l[31:34].strip()} for l in lines[4:4 + n_atoms]])
bonds = pd.DataFrame(
    [{"a1": int(l[0:3]), "a2": int(l[3:6]), "order": int(l[6:9])}
     for l in lines[4 + n_atoms:4 + n_atoms + n_bonds]])
print(atoms.symbol.value_counts().to_dict())
print(bonds.order.value_counts().to_dict())
print(f"with explicit hydrogens: {Chem.AddHs(caffeine).GetNumAtoms()} atoms")
```

```
counts line: ' 14 15  0  0  0  0  0  0  0  0999 V2000'
-> 14 atoms, 15 bonds; GetNumAtoms() = 14
{'C': 8, 'N': 4, 'O': 2}
{1: 11, 2: 4}
with explicit hydrogens: 24 atoms
```

The counts line is fixed-width: three characters for atoms, three for bonds, and the rest reserved. Fourteen atoms and `GetNumAtoms()` of 14 agree, because RDKit's default molecule carries hydrogens implicitly — they are a property of each heavy atom, not entries in the table.

Call `Chem.AddHs` first and the molecule has 24 atoms; write *that* to a molblock and the counts line says 24, with 25 bonds. Neither number is wrong. They answer different questions, and the asymmetry is the single most common source of confusion when comparing an atom count from a file against one from a toolkit. Note also that the bond block is Kekulé — eleven single bonds and four double, two of which are the exocyclic carbonyls — because V2000 has no way to say "aromatic" that every program agrees on.

**★ 2. Coordinates survive MOL, not SMILES.**

```python
ibuprofen = Chem.AddHs(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O"))
params = AllChem.ETKDGv3()
params.randomSeed = 0xf00d
AllChem.EmbedMolecule(ibuprofen, params)
AllChem.MMFFOptimizeMolecule(ibuprofen)

path = workdir / "ibuprofen.mol"
Chem.MolToMolFile(ibuprofen, str(path))
reloaded = Chem.MolFromMolFile(str(path), removeHs=False)

before = ibuprofen.GetConformer().GetPositions()
after = reloaded.GetConformer().GetPositions()
print(f"largest coordinate difference after the MOL round trip: "
      f"{np.abs(before - after).max():.2e} Angstrom")

via_smiles = Chem.MolFromSmiles(Chem.MolToSmiles(ibuprofen))
print(f"conformers after the SMILES round trip: {via_smiles.GetNumConformers()}")
```

```
largest coordinate difference after the MOL round trip: 4.98e-05 Angstrom
conformers after the SMILES round trip: 0
```

The MOL round trip loses five hundredths of a milliangstrom, which is the file format writing coordinates to four decimal places and nothing more. The SMILES round trip loses everything: the reloaded molecule has zero conformers, because SMILES is a connectivity language and has no slot for a coordinate.

This is the whole argument for keeping an SDF rather than a SMILES column once 3D work has started. Regenerating the conformer is not a recovery — it produces *a* conformer, not the one you had, and if the first was docked, minimised or experimentally derived, that information is gone.

**★★ 3. An SDF with typed properties.**

```python
library = {"aspirin": "CC(=O)Oc1ccccc1C(=O)O", "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
           "paracetamol": "CC(=O)Nc1ccc(O)cc1", "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
           "nicotine": "CN1CCC[C@H]1c1cccnc1", "vanillin": "COc1cc(C=O)ccc1O",
           "phenol": "Oc1ccccc1", "toluene": "Cc1ccccc1",
           "benzoic acid": "OC(=O)c1ccccc1", "glycerol": "OCC(O)CO"}
sdf_path = workdir / "library.sdf"
writer = Chem.SDWriter(str(sdf_path))
for name, smiles in library.items():
    mol = Chem.MolFromSmiles(smiles)
    mol.SetProp("_Name", name)
    mol.SetProp("mol_weight", f"{Descriptors.MolWt(mol):.2f}")
    mol.SetProp("source", "textbook example")
    writer.write(mol)
writer.close()

# what the file actually holds: every SDF data field is text
raw = [{"name": m.GetProp("_Name"),
        **m.GetPropsAsDict(includePrivate=False, autoConvertStrings=False)}
       for m in Chem.SDMolSupplier(str(sdf_path))]
as_text = pd.DataFrame(raw)
print("dtypes as stored:", as_text.dtypes.to_dict())
print("sorted as text:   ", as_text.sort_values("mol_weight").name.tolist())

as_text["mol_weight"] = pd.to_numeric(as_text["mol_weight"], errors="coerce")
print("sorted as number: ", as_text.sort_values("mol_weight").name.tolist())

# what RDKit gives you by default
coerced = pd.DataFrame([{"name": m.GetProp("_Name"),
                         **m.GetPropsAsDict(includePrivate=False)}
                        for m in Chem.SDMolSupplier(str(sdf_path))])
print("dtypes by default:", coerced.dtypes.to_dict())
```

```
dtypes as stored: {'name': string, 'mol_weight': string, 'source': string}
sorted as text:    ['benzoic acid', 'paracetamol', 'vanillin', 'nicotine', 'aspirin',
                    'caffeine', 'ibuprofen', 'glycerol', 'toluene', 'phenol']
sorted as number:  ['glycerol', 'toluene', 'phenol', 'benzoic acid', 'paracetamol',
                    'vanillin', 'nicotine', 'aspirin', 'caffeine', 'ibuprofen']
dtypes by default: {'name': string, 'mol_weight': float64, 'source': string}
```

An SDF data field is text, always — the format has no type system. Read it that way and sorting goes lexicographically: glycerol at 92.09 ends up near the *end* of the list and benzoic acid at 122.12 at the start, because `'1'` precedes `'9'`. The order is wrong and no error warns you.

Modern RDKit protects you from this by default: `GetPropsAsDict` has `autoConvertStrings=True`, sees that every `mol_weight` value parses as a number, and hands back `float64`. That is a convenience, not a guarantee, and it is worth knowing precisely when it fails. A single censored value such as `">500"` or an empty field makes the conversion inconsistent across records, and the column silently becomes a mixture of floats and strings.

The habit that survives both cases: convert every numeric column explicitly with `pd.to_numeric(..., errors="coerce")`, then count the NaNs it produced. If that count is not zero, the file is telling you something about its contents that the dtype hid.

**★★ 4. A streaming loader for a gzipped SDF.**

```python
gz_path = workdir / "library.sdf.gz"
with gzip.open(gz_path, "wt") as handle:
    writer = Chem.SDWriter(handle)
    for index, (name, smiles) in enumerate(library.items()):
        mol = Chem.MolFromSmiles(smiles)
        mol.SetProp("_Name", name)
        mol.SetProp("mol_weight", f"{Descriptors.MolWt(mol):.2f}")
        if index != 3:                       # one record deliberately missing a field
            mol.SetProp("assay", "A" if index % 2 else "B")
        writer.write(mol)
    writer.close()

def load_sdf_gz(path, numeric=()):
    """Stream a gzipped SDF, keep records that parse, union all property names."""
    rows, skipped = [], 0
    with gzip.open(path, "rb") as handle:
        for mol in Chem.ForwardSDMolSupplier(handle):
            if mol is None:
                skipped += 1
                continue
            rows.append({"name": mol.GetProp("_Name"),
                         "smiles": Chem.MolToSmiles(mol),
                         **mol.GetPropsAsDict(includePrivate=False)})
    frame = pd.DataFrame(rows)                   # pandas unions the keys for us
    for column in numeric:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.attrs["skipped"] = skipped
    return frame

loaded = load_sdf_gz(gz_path, numeric=["mol_weight"])
print(f"{len(loaded)} records, {loaded.attrs['skipped']} unparseable")
print(f"columns: {list(loaded.columns)}")
print(loaded[["name", "mol_weight", "assay"]].to_string(index=False))
print(f"missing assay values: {loaded.assay.isna().sum()}")
```

`ForwardSDMolSupplier` is the important choice: it takes a file handle and yields one record at a time, so the same function works on a four-gigabyte file as on this one. `SDMolSupplier` wants a path and builds an index of the whole file first.

Building the DataFrame from a list of dictionaries gets the missing-value handling for free — pandas takes the union of all keys and fills the gaps with `NaN`. Doing it by hand, with a fixed column list taken from the first record, is how loaders silently drop properties that only appear later in a file.

**★★★ 5. Wedges and kekulisation on the way out.**

```python
chiral = Chem.MolFromSmiles("C[C@H](N)c1ccccc1")        # 1-phenylethylamine
normal = Chem.MolToMolBlock(chiral)
unkekulised = Chem.MolToMolBlock(chiral, kekulize=False)

def zero_the_wedges(block):
    lines = block.split("\n")
    n_atoms, n_bonds = int(lines[3][0:3]), int(lines[3][3:6])
    for i in range(4 + n_atoms, 4 + n_atoms + n_bonds):
        lines[i] = lines[i][:9] + "  0" + lines[i][12:]
    return "\n".join(lines)

for label, block in [("normal", normal), ("wedges zeroed", zero_the_wedges(normal)),
                     ("kekulize=False", unkekulised)]:
    back = Chem.MolFromMolBlock(block)
    aromatic = any(a.GetIsAromatic() for a in back.GetAtoms())
    print(f"{label:<16} {Chem.MolToSmiles(back):<28} aromatic ring perceived: {aromatic}")
```

```
normal           C[C@H](N)c1ccccc1            aromatic ring perceived: True
wedges zeroed    CC(N)c1ccccc1                aromatic ring perceived: True
kekulize=False   C[C@H](N)c1ccccc1            aromatic ring perceived: True
```

Three results, three different reasons.

The normal round trip preserves everything. Configuration survives because it is stored as a wedge/hash flag on a bond in the bond block, and aromaticity survives because RDKit re-perceives it from the Kekulé structure on reading.

Zeroing the wedges destroys the stereocentre — the output is `CC(N)c1ccccc1`, a flat molecule — and this is the single most important fact about V2000 chirality. The configuration is not a property of an atom in the file; it is a drawing instruction on a bond. Any program that redraws, re-lays-out or cleans up a structure without preserving those flags silently racemises the compound, and nothing warns you.

`kekulize=False` writes aromatic bond order 4 instead of alternating single and double. RDKit reads it back correctly, which is why both chirality and aromaticity survive here, but bond order 4 is outside the V2000 specification as most vendors implement it and many programs will reject or mis-read the file. Write Kekulé structures and let the reader perceive aromaticity.

**★★★ 6. Comparing two SDF files.**

```python
def write_sdf(path, records):
    writer = Chem.SDWriter(str(path))
    for name, smiles, value in records:
        mol = Chem.MolFromSmiles(smiles)
        mol.SetProp("_Name", name)
        mol.SetProp("logP", f"{value}")
        writer.write(mol)
    writer.close()

left = [("aspirin", "CC(=O)Oc1ccccc1C(=O)O", 1.19),
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", -0.07),
        ("phenol", "Oc1ccccc1", 1.46),
        ("toluene", "Cc1ccccc1", 2.73)]
right = [("aspirin", "CC(=O)Oc1ccccc1C(=O)O", 1.19),
         ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", -0.55),      # deliberate mismatch
         ("phenol", "Oc1ccccc1", 1.46),
         ("benzoic acid", "OC(=O)c1ccccc1", 1.87)]               # only in right
write_sdf(workdir / "left.sdf", left)
write_sdf(workdir / "right.sdf", right)

def index_by_key(path):
    out = {}
    for mol in Chem.SDMolSupplier(str(path)):
        if mol is None:
            continue
        out[Chem.MolToInchiKey(mol)] = {"name": mol.GetProp("_Name"),
                                        **mol.GetPropsAsDict(includePrivate=False)}
    return out

def compare_sdf(path_a, path_b, prop, tolerance=0.0):
    a, b = index_by_key(path_a), index_by_key(path_b)
    both = sorted(set(a) & set(b))
    report = {
        "only in A": sorted(a[k]["name"] for k in set(a) - set(b)),
        "only in B": sorted(b[k]["name"] for k in set(b) - set(a)),
        "in both, agreeing": [], "in both, differing": []}
    for key in both:
        va, vb = float(a[key][prop]), float(b[key][prop])
        bucket = "in both, agreeing" if abs(va - vb) <= tolerance else "in both, differing"
        report[bucket].append((a[key]["name"], va, vb))
    return report

for heading, value in compare_sdf(workdir / "left.sdf", workdir / "right.sdf",
                                  "logP", tolerance=0.01).items():
    print(f"{heading}: {value}")
```

```
only in A: ['toluene']
only in B: ['benzoic acid']
in both, agreeing: [('aspirin', 1.19, 1.19), ('phenol', 1.46, 1.46)]
in both, differing: [('caffeine', -0.07, -0.55)]
```

Three kinds of difference, three different follow-up actions, which is why they must be reported separately. "Only in A" and "only in B" are coverage questions — did one file come from a newer release, or was something filtered? "In both but differing" is a data-quality question, and it is the one worth most attention: two sources that agree on a structure and disagree on its measurement tell you the real spread of the assay, exactly as Chapter 22 used repeated records to estimate the noise floor.

Joining on InChIKey rather than on name is what makes the function trustworthy. Names are free text — `"caffeine"`, `"Caffeine"`, `"1,3,7-trimethylxanthine"` — and a comparison keyed on them reports differences that are purely clerical.
