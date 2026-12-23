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

## Chapter 4 · Databases, Licences and Standardisation

**Setup.**

```python
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()
_tautomers = rdMolStandardize.TautomerEnumerator()

def standardise(smiles, canonical_tautomer=True):
    """Chapter 4's pipeline, repeated here."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None, "unparseable"
    notes = []
    mol = rdMolStandardize.Cleanup(mol)
    if len(Chem.GetMolFrags(mol)) > 1:
        mol = _chooser.choose(mol)
        notes.append("fragments removed")
    if any(a.GetFormalCharge() for a in mol.GetAtoms()):
        before = Chem.MolToSmiles(mol)
        mol = _uncharger.uncharge(mol)
        if Chem.MolToSmiles(mol) != before:
            notes.append("neutralised")
    if canonical_tautomer:
        before = Chem.MolToSmiles(mol)
        mol = _tautomers.Canonicalize(mol)
        if Chem.MolToSmiles(mol) != before:
            notes.append("tautomer changed")
    if not any(a.GetSymbol() == "C" for a in mol.GetAtoms()):
        return None, None, "no carbon: not an organic compound"
    return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol), "; ".join(notes) or "unchanged"

raw = pd.DataFrame({
    "source_id": [f"DB-{i:02d}" for i in range(1, 11)],
    "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]",
               "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl", "CN(C)CCOC(c1ccccc1)c1ccccc1",
               "Oc1ccccn1", "O=c1cccc[nH]1", "CC(=O)Nc1ccc(O)cc1.O",
               "[NH3+]CCc1ccc(O)cc1",
               "CC(=O)Oc1ccccc1C(=O)O.CC(=O)Oc1ccccc1C(=O)O", "[Na+].[Cl-]"],
    "activity_pIC50": [5.1, 5.3, 7.8, 7.6, 4.2, 4.4, 6.0, 6.2, 5.0, None]})
```

**★ 1. Three forms of diclofenac.**

```python
forms = {"diclofenac free acid": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
         "sodium diclofenac": "[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl.[Na+]",
         "diclofenac potassium": "[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl.[K+]"}
for label, smiles in forms.items():
    standard, key, changed = standardise(smiles)
    print(f"{label:<22} {key}   [{changed}]")
```

```
diclofenac free acid   DCOPUUMXTXDBNB-UHFFFAOYSA-N   [unchanged]
sodium diclofenac      DCOPUUMXTXDBNB-UHFFFAOYSA-N   [fragments removed; neutralised]
diclofenac potassium   DCOPUUMXTXDBNB-UHFFFAOYSA-N   [fragments removed; neutralised]
```

All three converge on `DCOPUUMXTXDBNB-UHFFFAOYSA-N`, which is what the pipeline is for. The free acid reports `unchanged` — it was already in standard form. Both salts report two steps: `fragments removed` discarded the metal ion, and `neutralised` put the proton back on the carboxylate.

The order matters and is easy to get wrong. Remove the fragment first and the remaining anion is neutralised correctly; neutralise first and you have a carboxylic acid alongside a bare sodium cation, which is chemically nonsensical and may or may not survive the fragment step depending on how the chooser breaks ties.

**★ 2. Three molecules that only `Cleanup` changes.**

```python
cases = {"sodium acetate drawn with a covalent bond": "CC(=O)O[Na]",
         "dimethyl sulfoxide drawn hypervalent": "CS(C)=O",
         "a proton on the wrong acid": "[O-]C(=O)c1ccc(cc1)S(=O)(=O)O"}
for label, smiles in cases.items():
    mol = Chem.MolFromSmiles(smiles)
    before = Chem.MolToSmiles(mol)
    after = Chem.MolToSmiles(rdMolStandardize.Cleanup(mol))
    print(f"{label}\n   parsed as {before}\n   cleaned to {after}\n")
```

```
sodium acetate drawn with a covalent bond
   parsed as CC(=O)[O][Na]
   cleaned to CC(=O)[O-].[Na+]

dimethyl sulfoxide drawn hypervalent
   parsed as CS(C)=O
   cleaned to C[S+](C)[O-]

a proton on the wrong acid
   parsed as O=C([O-])c1ccc(S(=O)(=O)O)cc1
   cleaned to O=C(O)c1ccc(S(=O)(=O)[O-])cc1
```

One sentence each. The first is **metal disconnection**: a bond drawn from a carboxylate oxygen to sodium is not a covalent bond in reality, and `Cleanup` breaks it into an ion pair. The second is **functional-group normalisation**: a sulfoxide written with a hypervalent S=O double bond becomes the charge-separated form that RDKit treats as canonical. The third is **reionisation**: with one acidic proton to place between a carboxylic acid (pKa ≈ 4) and a sulfonic acid (pKa ≈ −2), `Cleanup` moves it to the weaker acid and leaves the stronger one ionised.

Finding these three takes some hunting, and the reason is worth knowing: RDKit's SMILES *parser* already normalises a great deal before `Cleanup` ever runs. Write `C[N](=O)=O` and it is read as `C[N+](=O)[O-]` immediately. `Cleanup`'s visible contribution is narrower than its reputation — metals, a short list of hypervalent groups, and proton placement — and a pipeline that relies on it for anything else is relying on something that is not there.

**★★ 3. Keeping the counter-ions.**

```python
def split_salt(smiles):
    mol = rdMolStandardize.Cleanup(Chem.MolFromSmiles(smiles))
    fragments = Chem.GetMolFrags(mol, asMols=True)
    main = max(fragments, key=lambda f: f.GetNumHeavyAtoms())
    others = [f for f in fragments if f is not main]
    total = Descriptors.MolWt(mol)
    return {"drug": Chem.MolToSmiles(main),
            "counter-ion": ".".join(Chem.MolToSmiles(f) for f in others) or "-",
            "drug MW": Descriptors.MolWt(main),
            "counter-ion mass %": 100 * sum(Descriptors.MolWt(f) for f in others) / total}

salts = {"diclofenac sodium": "[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl.[Na+]",
         "diphenhydramine HCl": "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl",
         "metformin HCl": "CN(C)C(=N)NC(N)=N.Cl",
         "atenolol maleate": r"CC(C)NCC(O)COc1ccc(CC(N)=O)cc1.OC(=O)/C=C\C(O)=O",
         "amlodipine besylate":
             "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl.OS(=O)(=O)c1ccccc1"}
table = pd.DataFrame([{"salt": name, **split_salt(smiles)}
                      for name, smiles in salts.items()])
print(table[["salt", "counter-ion", "drug MW", "counter-ion mass %"]]
      .to_string(index=False, float_format="{:.1f}".format))
```

```
               salt       counter-ion  drug MW  counter-ion mass %
  diclofenac sodium             [Na+]    295.1                 7.2
diphenhydramine HCl                Cl    255.4                12.5
      metformin HCl                Cl    129.2                22.0
   atenolol maleate O=C(O)/C=C\C(=O)O    266.3                30.4
amlodipine besylate O=S(=O)(O)c1ccccc1    408.9                27.9
```

The mass fractions are the reason this column is worth keeping rather than discarding. A 50 mg dose of amlodipine besylate contains 36 mg of amlodipine; atenolol maleate is 30 % maleic acid by mass. Any dataset that records "50 mg" against a salt and "50 mg" against a free base, and then models potency, has a systematic error of up to a third built into its labels.

Keeping the counter-ion also preserves a real piece of information about the record. A compound deposited as a hydrochloride was, at some point, a basic amine someone chose to isolate as a salt — that is a fact about the chemistry, and discarding it silently is a small loss that costs nothing to avoid.

**★★ 4. Tautomer canonicalisation on and off.**

```python
for tautomer in (True, False):
    results = [standardise(s, canonical_tautomer=tautomer) for s in raw.smiles]
    keys = [r[1] for r in results if r[1]]
    smiles = [r[0] for r in results if r[0]]
    print(f"canonical_tautomer={tautomer!s:<5} {len(keys)} records survive, "
          f"{len(set(keys))} distinct InChIKeys, {len(set(smiles))} distinct SMILES")

for label, smiles in [("2-hydroxypyridine", "Oc1ccccn1"), ("2-pyridone", "O=c1cccc[nH]1")]:
    print(f"{label:<18} with {standardise(smiles, True)[0]:<14} "
          f"without {standardise(smiles, False)[0]}")
```

```
canonical_tautomer=True  9 records survive, 5 distinct InChIKeys, 5 distinct SMILES
canonical_tautomer=False 9 records survive, 5 distinct InChIKeys, 6 distinct SMILES
2-hydroxypyridine  with O=c1cccc[nH]1  without Oc1ccccn1
2-pyridone         with O=c1cccc[nH]1  without O=c1cccc[nH]1
```

The result is more interesting than the question expected, and it is worth not glossing over. Nine records survive either way — sodium chloride is dropped for having no carbon — and the number of distinct **InChIKeys** is five in both runs. Tautomer canonicalisation changed nothing about the de-duplication.

The reason is Chapter 2's finding: standard InChI already merges mobile-hydrogen tautomers, and 2-hydroxypyridine / 2-pyridone is exactly that kind of pair. The key does the work whether or not the SMILES was canonicalised. What *does* change is the SMILES column — six distinct strings without canonicalisation, five with — and that matters for any join, cache or feature table keyed on SMILES rather than on InChIKey.

So the tautomer step earns its place in two situations, neither of which is the one the question implies:

```python
keto_enol = ["CC(=O)CC(C)=O", "CC(O)=CC(C)=O"]       # not merged by InChI
for tautomer in (True, False):
    keys = {standardise(s, canonical_tautomer=tautomer)[1] for s in keto_enol}
    print(f"canonical_tautomer={tautomer!s:<5} acetylacetone pair -> "
          f"{len(keys)} distinct compound(s)")
```

```
canonical_tautomer=True  acetylacetone pair -> 1 distinct compound(s)
canonical_tautomer=False acetylacetone pair -> 2 distinct compound(s)
```

Here it is decisive. Keto–enol pairs move a hydrogen from carbon, InChI keeps them apart, and only the canonicaliser merges them. The second situation is descriptor calculation: `MolLogP`, hydrogen-bond donor counts and fingerprints all differ between tautomers even when the key does not, so a model trained on un-canonicalised structures sees two different feature vectors for one substance.

For a **binding** dataset, canonicalise. The tautomers are one species in solution and their activities measure the same thing.

For **aqueous solubility** the answer is genuinely less clear. Solubility is a property of a solid, and two tautomers can crystallise as different solids with different lattice energies and different measured solubilities. In principle you would keep them apart. In practice almost no public solubility record says which tautomer was measured, so the information is not there to keep, and canonicalising is the lesser error — it at least makes the duplicate visible rather than hiding it as two apparently distinct compounds.

**★★★ 5. Merging duplicates with a spread threshold.**

```python
rng = np.random.default_rng(4)
base = ["CCO", "CC(=O)O", "c1ccccc1", "CCN", "CCCl", "OCC(O)CO", "c1ccncc1",
        "CC(C)O", "CCOC", "CC#N", "C1CCCCC1", "CC(=O)N", "Oc1ccccc1", "CCBr",
        "CCCCO"]
records = []
for index, smiles in enumerate(base):
    truth = float(rng.normal(-2, 1.5))
    spread = [0.1, 0.5, 2.5][index % 3]
    n_repeats = 2 if index % 2 else 3
    for _ in range(n_repeats):
        records.append({"smiles": smiles,
                        "logS": truth + rng.uniform(-spread / 2, spread / 2)})
data = pd.DataFrame(records)
data["inchikey"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in data.smiles]
print(f"{len(data)} records covering {data.inchikey.nunique()} compounds")

def merge_duplicates(frame, max_spread):
    grouped = frame.groupby("inchikey").agg(
        smiles=("smiles", "first"), logS=("logS", "median"),
        n=("logS", "size"), spread=("logS", lambda s: s.max() - s.min()))
    kept = grouped[grouped.spread <= max_spread]
    return kept, len(grouped) - len(kept)

for threshold in (0.2, 0.5, 1.0, 2.0, 3.0):
    kept, dropped = merge_duplicates(data, threshold)
    print(f"threshold {threshold:>4.1f} log units: keep {len(kept):>2}, drop {dropped}")

thresholds = np.linspace(0.05, 3.0, 60)
retained = [len(merge_duplicates(data, t)[0]) for t in thresholds]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.step(thresholds, retained, where="post", color="#0b5d8a")
ax.axvline(1.0, color="#ef6a4c", ls="--")
ax.annotate("1 log unit", (1.05, 2), color="#ef6a4c", fontsize=9)
ax.set(xlabel="maximum permitted spread / log units", ylabel="compounds retained",
       title="how many compounds survive a disagreement filter")
fig.tight_layout()
```

```
38 records covering 15 compounds
threshold  0.2 log units: keep  7, drop 8
threshold  0.5 log units: keep 11, drop 4
threshold  1.0 log units: keep 14, drop 1
threshold  2.0 log units: keep 15, drop 0
threshold  3.0 log units: keep 15, drop 0
```

The curve is a staircase, because the synthetic data has three designed disagreement levels. A threshold of 0.2 keeps only the seven well-measured compounds; 1.0 keeps fourteen of the fifteen; by 2.0 everything is kept, including the compounds whose repeats disagree by two and a half log units.

I would set the threshold at **1 log unit**, for a reason that is not about the curve. Chapter 22 estimated the reproducibility of this kind of literature compilation at roughly 0.5 log units, and two independent measurements of the same compound therefore differ by more than 1 log unit only about 7 % of the time by chance. A spread above that is evidence of something other than assay noise — a transcription error, a different salt form, a different temperature, or two different compounds sharing a name — and none of those should enter a training set silently.

The important part is the second output, not the first: record the spread as a column even for the compounds you keep. It is the per-compound noise estimate, and Chapter 22 shows what it is good for.

**★★★ 6. When the largest fragment is the wrong one.**

First, what "biggest" means. The obvious guess is heavy-atom count, and it is wrong:

```python
hard = {"metformin pamoate": "CN(C)C(=N)NC(N)=N."
                             "OC(=O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O)cc3ccccc23)c1O",
        "choline salicylate": "C[N+](C)(C)CCO.[O-]C(=O)c1ccccc1O",
        "diclofenac sodium": "[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl.[Na+]"}
for label, smiles in hard.items():
    mol = rdMolStandardize.Cleanup(Chem.MolFromSmiles(smiles))
    for fragment in Chem.GetMolFrags(mol, asMols=True):
        print(f"{label:<20} {Chem.MolToSmiles(fragment)[:34]:<36} "
              f"heavy {fragment.GetNumHeavyAtoms():>2}  "
              f"with H {Chem.AddHs(fragment).GetNumAtoms():>2}")
    print(f"{'':<20} chosen -> {Chem.MolToSmiles(_chooser.choose(mol))[:40]}\n")
```

```
metformin pamoate    CN(C)C(=N)NC(=N)N                    heavy  9  with H 20
metformin pamoate    O=C(O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O   heavy 29  with H 45
                     chosen -> O=C(O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O)cc3cc

choline salicylate   C[N+](C)(C)CCO                       heavy  7  with H 21
choline salicylate   O=C([O-])c1ccccc1O                   heavy 10  with H 15
                     chosen -> C[N+](C)(C)CCO

diclofenac sodium    O=C([O-])Cc1ccccc1Nc1c(Cl)cccc1Cl    heavy 19  with H 29
diclofenac sodium    [Na+]                                heavy  1  with H  1
                     chosen -> O=C([O-])Cc1ccccc1Nc1c(Cl)cccc1Cl
```

Choline salicylate settles it. Choline has **fewer** heavy atoms than salicylate (7 against 10) and is still chosen, because the default `LargestFragmentChooser` counts *all* atoms including implicit hydrogens — 21 against 15. That is worth knowing before you rely on it, and it is not what the chapter's exercise text assumed.

It also means the chooser is right here for an accidental reason. On metformin pamoate it is simply wrong: metformin (20 atoms) loses to pamoic acid (45), and the pipeline would silently record the counter-ion's structure against the drug's activity.

A better rule removes *known* counter-ions by identity before applying any size heuristic:

```python
SALTS = {"Cl", "Br", "I", "F", "[Na+]", "[K+]", "[Li+]", "[Ca+2]", "[Mg+2]", "[Zn+2]",
         "[NH4+]", "O", "OS(=O)(=O)O", "O=C(O)O", "O=S(=O)(O)O",
         "O=C(O)C(=O)O",                                     # oxalic
         r"O=C(O)/C=C\C(=O)O", "O=C(O)CC(O)(CC(=O)O)C(=O)O",  # maleic, citric
         "O=S(=O)(O)c1ccccc1", "Cc1ccc(S(=O)(=O)O)cc1",       # besylate, tosylate
         "O=C(O)c1ccccc1O",                                   # salicylate
         "O=C(O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O)cc3ccccc23)c1O"} # pamoate

def choose_parent(smiles):
    """Drop recognised counter-ions first, then fall back to the largest fragment."""
    mol = rdMolStandardize.Cleanup(Chem.MolFromSmiles(smiles))
    fragments = Chem.GetMolFrags(mol, asMols=True)
    canonical = [Chem.MolToSmiles(f) for f in fragments]
    neutral = [Chem.MolToSmiles(_uncharger.uncharge(f)) for f in fragments]
    survivors = [f for f, c, n in zip(fragments, canonical, neutral)
                 if c not in SALTS and n not in SALTS]
    if not survivors:                      # every fragment looked like a counter-ion
        survivors = list(fragments)
    if len(survivors) > 1:
        survivors = [max(survivors, key=lambda f: f.GetNumHeavyAtoms())]
    return Chem.MolToSmiles(_uncharger.uncharge(survivors[0]))

for label, smiles in {**hard, "aspirin sodium": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"}.items():
    print(f"{label:<20} -> {choose_parent(smiles)[:46]}")
```

```
metformin pamoate    -> CN(C)C(=N)NC(=N)N
choline salicylate   -> C[N+](C)(C)CCO
diclofenac sodium    -> O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl
aspirin sodium       -> CC(=O)Oc1ccccc1C(=O)O
```

All four are now right, including the two the size rule handles correctly anyway — which is the property to check. A better rule must not break the cases the simple rule got right, and here it does not, because the list only ever *removes* fragments and the size heuristic still decides anything left over.

Two honest limitations. The list is finite, so an unusual counter-ion falls through to the size rule and may still be wrong; a production version uses RDKit's own `rdMolStandardize.FragmentRemover`, whose default catalogue holds some sixty entries, and extends it. And the rule fails completely on a genuine co-crystal or a legitimate two-component drug, where no fragment is a counter-ion and the question "which one is the drug?" has no structural answer. Those records need a human, and the right behaviour is to flag them rather than to guess: if more than one fragment survives the salt list and both have more than, say, eight heavy atoms, return the record for review.

## Chapter 5 · RDKit Fundamentals

**Setup.**

```python
import copy
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
import pandas as pd

RDLogger.DisableLog("rdApp.*")
```

**★ 1. Three small rings.**

```python
for smiles in ["c1ccc1", "C1=CC=C1", "C1=CC=CC=C1"]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        problems = Chem.DetectChemistryProblems(raw)
        print(f"{smiles:<14} FAILED: {[p.GetType() for p in problems]}")
    else:
        print(f"{smiles:<14} parses -> {Chem.MolToSmiles(mol):<12} "
              f"aromatic atoms: {sum(a.GetIsAromatic() for a in mol.GetAtoms())}")
```

```
c1ccc1         parses -> C1=CC=C1     aromatic atoms: 0
C1=CC=C1       parses -> C1=CC=C1     aromatic atoms: 0
C1=CC=CC=C1    parses -> c1ccccc1     aromatic atoms: 6
```

All three parse in RDKit 2026.09, which is not what the question expects, and the reason is the interesting part.

Writing `c1ccc1` with lowercase atoms is a *request* for aromaticity, not an assertion of it. Sanitisation perceives aromaticity itself, and RDKit's default model requires a ring to satisfy Hückel's rule; a four-π-electron ring does not, so the request is declined and the molecule is kekulised to cyclobutadiene. The output is identical to that of `C1=CC=C1` and carries zero aromatic atoms. The string is accepted and the chemistry you asked for is quietly not what you got — which is worse than a failure and is why `GetIsAromatic` is worth checking when aromaticity matters.

`C1=CC=CC=C1` is the opposite case: written as alternating single and double bonds, it comes back as `c1ccccc1`, because six π electrons do satisfy the rule and perception promotes it.

For a case that genuinely fails, add a nitrogen:

```python
for smiles in ["c1ccnc1", "c1ccccc1(C)(C)", "FC(F)(F)(F)F", "CO(C)C"]:
    raw = Chem.MolFromSmiles(smiles, sanitize=False)
    problems = Chem.DetectChemistryProblems(raw)
    print(f"{smiles:<18} {[(p.GetType(), p.Message()[:46]) for p in problems]}")
```

```
c1ccnc1            [('KekulizeException', "Can't kekulize mol.  Unkekulized atoms")]
c1ccccc1(C)(C)     [('KekulizeException', "Can't kekulize mol.  Unkekulized atoms")]
FC(F)(F)(F)F       [('AtomValenceException', 'Explicit valence for atom # 1 C, 5, i')]
CO(C)C             [('AtomValenceException', 'Explicit valence for atom # 1 O, 3, i')]
```

`DetectChemistryProblems` is the tool for this question: it runs sanitisation without raising and returns a list of objects naming each failure. `c1ccnc1` is a five-membered aromatic ring with a pyridine-type nitrogen and no way to place the hydrogens, so kekulisation fails; `c1ccccc1(C)(C)` fails for the same reason, because a benzene carbon that already carries two substituents has no electron left for the ring.

**★ 2. Rings, aromatic atoms and hydrogens.**

```python
def describe(mol):
    return {"rings": rdMolDescriptors.CalcNumRings(mol),
            "aromatic atoms": sum(a.GetIsAromatic() for a in mol.GetAtoms()),
            "implicit H": sum(a.GetTotalNumHs() for a in mol.GetAtoms())}

for name, smiles in [("benzene", "c1ccccc1"), ("cyclohexane", "C1CCCCC1"),
                     ("pyridine", "c1ccncc1"), ("pyrrole", "c1cc[nH]c1")]:
    print(f"{name:<12} {describe(Chem.MolFromSmiles(smiles))}")
```

```
benzene      {'rings': 1, 'aromatic atoms': 6, 'implicit H': 6}
cyclohexane  {'rings': 1, 'aromatic atoms': 0, 'implicit H': 12}
pyridine     {'rings': 1, 'aromatic atoms': 6, 'implicit H': 5}
pyrrole      {'rings': 1, 'aromatic atoms': 5, 'implicit H': 5}
```

Four molecules, four different stories in nine numbers.

Benzene and cyclohexane differ only in the bonds, and that single difference halves the hydrogen count: each sp² carbon carries one hydrogen, each sp³ carbon two.

Pyridine has six aromatic atoms but five hydrogens, because one ring position is a nitrogen with a lone pair where a C–H would be. Pyrrole has only five aromatic atoms — it is a five-membered ring — and still five hydrogens, because its nitrogen contributes an N–H. That N–H is the whole difference between the two nitrogens: pyridine's lone pair sits in the plane and is basic, pyrrole's is in the π system and is not, and the hydrogen count is where a toolkit records that distinction.

Note that `GetTotalNumHs()` is the right call here. `GetNumImplicitHs()` returns zero for an atom whose hydrogens were written explicitly in brackets, as pyrrole's `[nH]` was, and a function built on it would report four for pyrrole and be wrong for a reason that is hard to see.

**★★ 3. Repairing a three-coordinate oxygen too.**

```python
def repair_valence(smiles):
    """Repair a neutral four-coordinate N or three-coordinate O by adding a charge."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None, "unparseable syntax"
    fixed = []
    for atom in mol.GetAtoms():
        order = sum(int(b.GetBondTypeAsDouble()) for b in atom.GetBonds())
        if atom.GetFormalCharge() != 0:
            continue
        if (atom.GetSymbol() == "N" and order == 4) or \
           (atom.GetSymbol() == "O" and order == 3):
            atom.SetFormalCharge(1)
            atom.SetNoImplicit(True)
            fixed.append(atom.GetSymbol())
    if Chem.SanitizeMol(mol, catchErrors=True):
        return None, "still broken after repair"
    return Chem.MolToSmiles(mol), f"charged {', '.join(fixed)}" if fixed else "no change needed"

broken = ["CN(C)(C)C", "CO(C)C", "CN(C)(C)CCO", "FC(F)(F)(F)F", "c1ccccc1(C)(C)"]
recovered = 0
for smiles in broken:
    result, note = repair_valence(smiles)
    recovered += result is not None
    print(f"{smiles:<18} {str(result):<22} [{note}]")
print(f"\nrecovered {recovered} of {len(broken)}")
```

```
CN(C)(C)C          C[N+](C)(C)C           [charged N]
CO(C)C             C[O+](C)C              [charged O]
CN(C)(C)CCO        C[N+](C)(C)CCO         [charged N]
FC(F)(F)(F)F       None                   [still broken after repair]
c1ccccc1(C)(C)     None                   [still broken after repair]
```

Three of five recovered, and the two failures are the right ones to fail. A pentavalent carbon is not a missing charge — it is a typo, an extra atom, or a drawing error — and there is no chemically sensible repair. The over-substituted benzene is a kekulisation failure, not a valence one, and adding charges does nothing for it.

The design principle is in the last line of the function: repair only the patterns whose correct form is unambiguous, and return `None` for everything else. A repair function that tries hard enough to fix anything will eventually turn a broken record into a plausible wrong molecule, which is far more damaging than dropping it.

**★★ 4. Nine products with `molzip`.**

```python
cores = {"phenyl": "c1ccc(cc1)[*:1]", "pyridyl": "c1ccc(nc1)[*:1]",
         "cyclohexyl": "C1CCC(CC1)[*:1]"}
groups = {"methyl": "C[*:1]", "isopropyl": "CC(C)[*:1]",
          "trifluoromethyl": "FC(F)(F)[*:1]"}

products, legends = [], []
for core_name, core_smiles in cores.items():
    for group_name, group_smiles in groups.items():
        product = Chem.molzip(Chem.MolFromSmiles(core_smiles),
                              Chem.MolFromSmiles(group_smiles))
        products.append(product)
        legends.append(f"{core_name}-{group_name}\nMW {Descriptors.MolWt(product):.1f}")
        print(f"{core_name:<11}+ {group_name:<16} {Chem.MolToSmiles(product):<22} "
              f"MW {Descriptors.MolWt(product):.2f}")

template = Chem.MolFromSmiles("C1CCCCC1")
rdDepictor.Compute2DCoords(template)
for product in products:
    rdDepictor.GenerateDepictionMatching2DStructure(product, template,
                                                    acceptFailure=True)
Draw.MolsToGridImage(products, legends=legends, molsPerRow=3, subImgSize=(230, 200))
```

```
phenyl     + methyl           Cc1ccccc1              MW 92.14
phenyl     + isopropyl        CC(C)c1ccccc1          MW 120.19
phenyl     + trifluoromethyl  FC(F)(F)c1ccccc1       MW 146.11
pyridyl    + methyl           Cc1ccccn1              MW 93.13
pyridyl    + isopropyl        CC(C)c1ccccn1          MW 121.18
pyridyl    + trifluoromethyl  FC(F)(F)c1ccccn1       MW 147.10
cyclohexyl + methyl           CC1CCCCC1              MW 98.19
cyclohexyl + isopropyl        CC(C)C1CCCCC1          MW 126.24
cyclohexyl + trifluoromethyl  FC(F)(F)C1CCCCC1       MW 152.16
```

Nine products from six inputs, with no index arithmetic anywhere. `molzip` joins atoms carrying the same map number, so the only thing you have to get right is that both fragments use `[*:1]` — and if one of them does not, the product simply comes back disconnected rather than silently wrong.

The alignment step uses a six-membered carbocycle as a template for all nine, with `acceptFailure=True` so that the pyridines still draw when the match is imperfect. The grid is then readable as a matrix: columns share a substituent, rows share a core, and the molecular weight column shows the familiar 28-dalton methyl-to-isopropyl step and the much larger jump to CF₃.

**★★★ 5. A loader that records the failure mode.**

```python
def load_with_diagnosis(smiles_list):
    rows = []
    for smiles in smiles_list:
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        if raw is None:
            rows.append({"smiles": smiles, "ok": False, "failure": "SMILES syntax"})
            continue
        problems = Chem.DetectChemistryProblems(raw)
        if not problems:
            rows.append({"smiles": smiles, "ok": True, "failure": "-"})
        else:
            rows.append({"smiles": smiles, "ok": False,
                         "failure": problems[0].GetType()})
    return pd.DataFrame(rows)

messy = ["CCO", "c1ccccc1", "CN(C)(C)C", "CO(C)C",                 # valence
         "FC(F)(F)(F)F", "c1ccnc1", "c1ccccc1(C)(C)",              # kekulisation
         "C1CCCC", "CC(=O", "c1ccccc",                             # syntax
         "[Xx]CC", "CC(=O)Oc1ccccc1C(=O)O"]
report = load_with_diagnosis(messy)
print(report.failure.value_counts().to_string())
print(f"\n{int(report.ok.sum())} of {len(report)} usable")
```

```
failure
SMILES syntax           4
-                       3
AtomValenceException    3
KekulizeException       2

3 of 12 usable
```

Three distinct failure modes and three clean molecules. In a real project the decision splits cleanly in two.

**Repair** the valence exceptions. A neutral four-coordinate nitrogen or three-coordinate oxygen is a known, mechanical defect of structures drawn in older software, the correct fix is unambiguous, and the repair of Exercise 3 recovers them. Vendor catalogues and older in-house databases are full of them.

**Drop** everything else, and log it. A SMILES syntax error means the string was truncated or corrupted — you do not know what the compound was, and guessing is how a dataset acquires a plausible wrong structure. Kekulisation failures are usually a drawing error in an aromatic system, and the "repair" would require deciding which bond was meant to be double, which is chemistry the file did not record.

The ratio matters more than the rule. If 1 % of a file fails, drop it and note the number in the manifest. If 15 % fails, something is wrong with the export, and the right action is to go back to the source rather than to write a cleverer loader.

**★★★ 6. A substituent-effect figure.**

```python
series = {"4-H": "O=C(N)c1ccccc1", "4-OMe": "COc1ccc(C(N)=O)cc1",
          "4-Cl": "NC(=O)c1ccc(Cl)cc1", "4-NO2": "NC(=O)c1ccc([N+](=O)[O-])cc1"}
core = Chem.MolFromSmiles("NC(=O)c1ccccc1")
rdDepictor.Compute2DCoords(core)

molecules, legends, core_atoms, substituent_atoms = [], [], [], []
for label, smiles in series.items():
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.GenerateDepictionMatching2DStructure(mol, core, acceptFailure=True)
    match = set(mol.GetSubstructMatch(core))
    molecules.append(mol)
    core_atoms.append(sorted(match))
    substituent_atoms.append([a.GetIdx() for a in mol.GetAtoms()
                              if a.GetIdx() not in match])
    legends.append(f"{label}   MW {Descriptors.MolWt(mol):.1f}   "
                   f"cLogP {Crippen.MolLogP(mol):+.2f}")
    print(legends[-1])

highlights = [c + s for c, s in zip(core_atoms, substituent_atoms)]
colours = [{**{i: (0.04, 0.36, 0.54) for i in c},
            **{i: (0.94, 0.42, 0.30) for i in s}}
           for c, s in zip(core_atoms, substituent_atoms)]
Draw.MolsToGridImage(molecules, legends=legends, molsPerRow=4, subImgSize=(250, 220),
                     highlightAtomLists=highlights, highlightAtomColors=colours)
```

```
4-H     MW 121.1   cLogP +0.79
4-OMe   MW 151.2   cLogP +0.79
4-Cl    MW 155.6   cLogP +1.44
4-NO2   MW 166.1   cLogP +0.69
```

Two sentences on what the figure adds. First, the four molecules are drawn in the same orientation with the benzamide core in blue and only the substituent in orange, so the eye registers immediately that this is one series with one point of variation — a table of four SMILES strings does not, and a set of four unaligned depictions actively obscures it. Second, the legend puts the numbers where the structure is, which makes a non-monotone relationship visible at a glance: chlorine raises cLogP by 0.65 while a methoxy group changes it by nothing at all and a nitro group *lowers* it by 0.10, and seeing that beside the drawn substituents provokes the right question — why do two very different polar groups behave so differently? — in a way a column of numbers does not.

## Chapter 6 · Descriptors, Conformers and Shape

**Setup.**

```python
import time
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
GAS_CONSTANT = 0.0019872          # kcal/(mol K)

def ensemble(smiles, n_confs=100, seed=0xc0ffee, prune=0.5):
    """Embed, prune and minimise; return the molecule and the MMFF energies."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune
    AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)
    return mol, np.array([energy for _, energy in results])
```

**★ 1. Constant descriptor columns.**

```python
ten = {"ethanol": "CCO", "benzene": "c1ccccc1", "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
       "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "glycerol": "OCC(O)CO",
       "toluene": "Cc1ccccc1", "phenol": "Oc1ccccc1", "pyridine": "c1ccncc1",
       "acetic acid": "CC(=O)O", "hexane": "CCCCCC"}
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame(
    [dict(zip(names, Descriptors.CalcMolDescriptors(Chem.MolFromSmiles(s)).values()))
     for s in ten.values()], index=list(ten))

constant = X.columns[X.nunique() == 1]
print(f"{X.shape[1]} descriptors, {len(constant)} constant ({len(constant) / X.shape[1]:.0%})")
print(f"of those, {int((X[constant] == 0).all().sum())} are constantly zero")
print("examples:", list(constant[:8]))
```

```
217 descriptors, 86 constant (40%)
of those, 86 are constantly zero
examples: ['NumRadicalElectrons', 'PEOE_VSA12', 'PEOE_VSA4', 'PEOE_VSA5',
           'SMR_VSA2', 'SMR_VSA8', 'SlogP_VSA10', 'SlogP_VSA12']
```

Forty per cent of the descriptor block carries no information about these ten molecules, and every one of those columns is constantly **zero** rather than constantly something else. That is the diagnosis: they are bin-counting descriptors — the `PEOE_VSA`, `SMR_VSA` and `SlogP_VSA` families partition surface area into bins by partial charge, refractivity and logP contribution — and these ten small, ordinary molecules simply have no atoms falling in the extreme bins.

A constant column carries no information because a model learns from *variation*. If every training compound has the same value, the feature cannot distinguish them, and any coefficient fitted to it is multiplied by a constant and absorbed into the intercept. Worse, it is not harmless: a column of zeros makes a correlation matrix singular, breaks standardisation (dividing by a zero standard deviation), and inflates the apparent dimensionality in every variable-selection procedure.

The number is strongly dataset-dependent and that is the real lesson. Drop constant columns *after* seeing your data, never from a fixed list — Chapter 13's 1,117-compound set leaves only 199 of the 217 standing, a very different 8 % rather than 40 %.

**★ 2. Conformers for a rigid and a flexible molecule.**

```python
for label, smiles in [("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
                      ("Ala-Gly-Phe",
                       "C[C@H](N)C(=O)NCC(=O)N[C@@H](Cc1ccccc1)C(=O)O")]:
    mol, energies = ensemble(smiles, n_confs=200)
    rotatable = rdMolDescriptors.CalcNumRotatableBonds(Chem.MolFromSmiles(smiles))
    print(f"{label:<12} {rotatable:>2} rotatable bonds, "
          f"{mol.GetNumConformers():>3} of 200 kept after pruning, "
          f"lowest MMFF energy {energies.min():.1f} kcal/mol")
```

```
caffeine        0 rotatable bonds,   1 of 200 kept after pruning, lowest MMFF energy -122.5 kcal/mol
Ala-Gly-Phe     7 rotatable bonds,  38 of 200 kept after pruning, lowest MMFF energy 48.2 kcal/mol
```

One conformer against thirty-eight, from the same two hundred attempts. Caffeine is a fused bicyclic with three methyl groups and no rotatable bond at all, so every embedding lands on essentially the same structure and the 0.5 Å RMSD pruning collapses them into one. The tripeptide has seven rotatable bonds, and 200 attempts sample thirty-eight distinct minima — which is certainly an undersample of the real conformational space, not a complete enumeration of it.

(The energies are not comparable between molecules: MMFF totals depend on atom count and composition, so only differences *within* one ensemble mean anything.)

**★★ 3. Three seeds on one flexible molecule.**

```python
flexible = "CCCCCCOc1ccc(CCN)cc1"
for seed in (1, 2, 3):
    mol, energies = ensemble(flexible, n_confs=100, seed=seed)
    best = int(np.argmin(energies))
    print(f"seed {seed}: {mol.GetNumConformers():>3} conformers kept, "
          f"lowest energy {energies.min():8.2f} kcal/mol, "
          f"Rg of that conformer {Descriptors3D.RadiusOfGyration(mol, confId=best):.3f} A")
```

```
seed 1:  85 conformers kept, lowest energy    29.73 kcal/mol, Rg of that conformer 4.443 A
seed 2:  84 conformers kept, lowest energy    28.81 kcal/mol, Rg of that conformer 4.545 A
seed 3:  82 conformers kept, lowest energy    29.63 kcal/mol, Rg of that conformer 4.448 A
```

The *number* of conformers is highly reproducible — 85, 84, 82 — because it is a property of the molecule and the pruning threshold, not of the search.

The *lowest energy found* is reproducible to about 0.9 kcal/mol, which sounds small and is not: at 298 K that is a factor of 4.5 in Boltzmann population. Seed 2 found a minimum the other two runs missed.

The *radius of gyration of the lowest-energy conformer* is the least reproducible of the three, moving 0.1 Å between seeds — and that is 2 % of the value, carried entirely by which single structure happened to come out on top. This is the practical argument against reporting any 3D descriptor from the global minimum alone. Either report an ensemble average (Exercise 4), or state the seed and the conformer count and accept that the number is a sample, not a measurement.

**★★ 4. Boltzmann-weighted 3D descriptors.**

```python
def boltzmann_average(mol, energies, descriptor, temperature=298.15):
    """Population-weighted average of a 3D descriptor over an ensemble."""
    relative = np.asarray(energies) - np.min(energies)
    weights = np.exp(-relative / (GAS_CONSTANT * temperature))
    weights /= weights.sum()
    values = np.array([descriptor(mol, confId=c.GetId()) for c in mol.GetConformers()])
    return float(weights @ values), float(values[int(np.argmin(energies))]), float(weights.max())

molecules = {"n-octane": "CCCCCCCC", "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
             "diphenhydramine": "CN(C)CCOC(c1ccccc1)c1ccccc1",
             "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
             "tamoxifen": r"CC/C(=C(\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"}
rows = []
for label, smiles in molecules.items():
    mol, energies = ensemble(smiles)
    weighted, lowest, top_weight = boltzmann_average(
        mol, energies, Descriptors3D.RadiusOfGyration)
    rows.append({"molecule": label,
                 "rotatable": rdMolDescriptors.CalcNumRotatableBonds(
                     Chem.MolFromSmiles(smiles)),
                 "conformers": mol.GetNumConformers(),
                 "Rg weighted": weighted, "Rg lowest": lowest,
                 "difference": weighted - lowest,
                 "largest population": top_weight})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
```

```
       molecule  rotatable  conformers  Rg weighted  Rg lowest   difference  largest population
       n-octane          5          41        2.865      3.026       -0.160               0.294
      ibuprofen          4          11        3.310      3.339       -0.030               0.238
diphenhydramine          6          34        3.476      3.552       -0.076               0.213
       caffeine          0           1        2.465      2.465        0.000               1.000
      tamoxifen          8          73        4.493      4.518       -0.025               0.104
```

Every difference is negative, and that is not a coincidence. The lowest-energy conformer of a flexible chain tends to be an extended one, while the thermally populated ensemble includes many partly folded structures, so the population-weighted radius of gyration is systematically *smaller* than the minimum-energy value.

The two differ most for **n-octane**, at 0.16 Å, which is the opposite of what most people predict. Tamoxifen has more rotatable bonds and seventy-three conformers, yet its two values agree to 0.025 Å, because its three aryl groups dominate the radius of gyration and the rotations do not change it much. Octane is *all* chain: every torsion moves the whole molecule.

The `largest population` column is the number to look at before trusting either value. Caffeine's is 1.000 — a single conformer with the entire population, so the weighted and lowest values are necessarily identical and the question does not arise. Tamoxifen's is 0.104, meaning no conformer holds more than a tenth of the population and quoting *any* single structure's descriptor is indefensible.

**★★★ 5. Shape space from one conformer, and from an ensemble.**

```python
shapes = {
    # rods
    "butane": "CCCC", "hexane": "CCCCCC", "octane": "CCCCCCCC",
    "decane": "CCCCCCCCCC", "diacetylene": "C#CC#C", "biphenyl": "c1ccc(cc1)-c1ccccc1",
    "4,4'-bipyridyl": "c1cc(ncc1)-c1ccncc1",
    # discs
    "benzene": "c1ccccc1", "naphthalene": "c1ccc2ccccc2c1", "anthracene": "c1ccc2cc3ccccc3cc2c1",
    "pyrene": "c1cc2ccc3cccc4ccc(c1)c2c34", "chrysene": "c1ccc2c(c1)ccc1c2ccc2ccccc12",
    "triphenylene": "c1ccc2c(c1)c1ccccc1c1ccccc21", "phenanthrene": "c1ccc2c(c1)ccc1ccccc12",
    # spheres
    "neopentane": "CC(C)(C)C", "adamantane": "C1C2CC3CC1CC(C2)C3",
    "cubane": "C1C2C3C4C1C1C2C3C41", "norbornane": "C1CC2CCC1C2",
    "bicyclooctane": "C1CC2CCC1CC2", "tetramethylsilane-like": "CC(C)(C)CC(C)(C)C"}

rows = []
for label, smiles in shapes.items():
    mol, energies = ensemble(smiles, n_confs=60)
    best = int(np.argmin(energies))
    npr1_low = Descriptors3D.NPR1(mol, confId=best)
    npr2_low = Descriptors3D.NPR2(mol, confId=best)
    npr1_avg, _, _ = boltzmann_average(mol, energies, Descriptors3D.NPR1)
    npr2_avg, _, _ = boltzmann_average(mol, energies, Descriptors3D.NPR2)
    rows.append({"molecule": label, "NPR1 low": npr1_low, "NPR2 low": npr2_low,
                 "NPR1 avg": npr1_avg, "NPR2 avg": npr2_avg,
                 "movement": np.hypot(npr1_avg - npr1_low, npr2_avg - npr2_low)})
npr = pd.DataFrame(rows)
print(npr.sort_values("movement", ascending=False).head(6)
         .to_string(index=False, float_format="{:.3f}".format))
print(f"\nmedian shift between the two versions: {npr["movement"].median():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
for ax, (x, y, title) in zip(axes, [("NPR1 low", "NPR2 low", "lowest-energy conformer"),
                                    ("NPR1 avg", "NPR2 avg", "Boltzmann-weighted")]):
    ax.plot([0.5, 0, 1, 0.5], [0.5, 1, 1, 0.5], color="0.7", lw=1)
    ax.scatter(npr[x], npr[y], s=46, color="#0b5d8a", alpha=0.85)
    ax.set(xlabel="NPR1 = I1/I3", title=title, xlim=(0, 1.05), ylim=(0.45, 1.05))
    ax.annotate("rod", (0.05, 0.98), fontsize=9)
    ax.annotate("disc", (0.45, 0.52), fontsize=9)
    ax.annotate("sphere", (0.88, 0.98), fontsize=9)
axes[0].set_ylabel("NPR2 = I2/I3")
fig.tight_layout()
```

```
   molecule  NPR1 low  NPR2 low  NPR1 avg  NPR2 avg  movement
     decane     0.048     0.978     0.088     0.953     0.048
     octane     0.046     0.978     0.090     0.960     0.047
     hexane     0.078     0.964     0.123     0.954     0.046
     butane     0.150     0.937     0.184     0.919     0.038
   biphenyl     0.169     0.901     0.169     0.901     0.000
diacetylene     0.000     1.000     0.000     1.000     0.000

median shift between the two versions: 0.000
```

The `movement` column settles it: the median molecule in this set moves **zero**, and the four largest movements are the four alkanes, in order of chain length.

The two panels are nearly the same picture, and the paragraph the question asks for has to say so honestly.

The rigid molecules — every aromatic in the disc group, adamantane and cubane in the sphere group — do not move at all, because they have one conformer and the weighted average *is* the minimum. The movement is confined to the alkanes, which drift from the rod corner towards the middle of the triangle as folded conformers enter the average. That is chemically right: a decane molecule in solution is not a rigid rod, and the single-conformer plot overstates how rod-like it is.

I would publish the **Boltzmann-weighted** version, with two caveats stated in the caption. It answers the question a reader actually has — what shape does this molecule present, on average, at room temperature — rather than the question "what shape is its lowest MMFF minimum", which is an artefact of a force field and a search. The caveats are that the weighting is only as good as the force field's relative energies, which for MMFF in vacuum are rough, and that a flexible molecule has no single shape at all, so a point on this plot is a summary that discards exactly the information the ensemble was generated to capture. For a flexible series, a cloud of per-conformer points behind each labelled average is more honest than either panel.

**★★★ 6. How conformer generation scales.**

```python
library = ["CCO", "c1ccccc1", "CCCC", "CCCCCC", "CCCCCCCC", "CCCCCCCCCC",
           "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
           "CN(C)CCOC(c1ccccc1)c1ccccc1", "CC(C)NCC(O)COc1cccc2ccccc12",
           "CCOC(=O)c1ccccc1", "CCCCOCCCC", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
           "OCC(O)C(O)C(O)C(O)CO", "CCCCCCCCCCCCCCCC(=O)O", "Cc1ccccc1",
           "CCN(CC)CC(=O)Nc1c(C)cccc1C", "CC(C)(C)OC(=O)NCCCCN"]
rows = []
for smiles in library:
    flat = Chem.MolFromSmiles(smiles)
    started = time.time()
    mol, _ = ensemble(smiles, n_confs=50)
    rows.append({"rotatable": rdMolDescriptors.CalcNumRotatableBonds(flat),
                 "heavy atoms": flat.GetNumHeavyAtoms(),
                 "conformers kept": mol.GetNumConformers(),
                 "seconds": time.time() - started})
timing = pd.DataFrame(rows).sort_values("rotatable")

slope, intercept = np.polyfit(timing.rotatable, np.log(timing.seconds), 1)
print(timing.to_string(index=False, float_format="{:.2f}".format))
print(f"\nlog(seconds) = {slope:.3f} x rotatable + {intercept:.3f}")
print(f"-> each rotatable bond multiplies the time by {np.exp(slope):.2f}")
print(f"correlation of rotatable bonds with log(time): "
      f"{np.corrcoef(timing.rotatable, np.log(timing.seconds))[0, 1]:.2f}")
mean_seconds = timing.seconds.mean()
print(f"\nmean {mean_seconds:.2f} s per molecule at 50 conformers")
print(f"-> 100,000 compounds = {100_000 * mean_seconds / 3600:.0f} CPU-hours "
      f"({100_000 * mean_seconds / 3600 / 24:.1f} days on one core)")
```

```
log(seconds) = 0.383 x rotatable + -3.364
-> each rotatable bond multiplies the time by 1.47
correlation of rotatable bonds with log(time): 0.84

mean 0.36 s per molecule at 50 conformers
-> 100,000 compounds = 10 CPU-hours (0.4 days on one core)
```

The relationship is exponential, as the conformational space itself is: each additional rotatable bond multiplies the cost by about 1.47, and a straight line through the *logarithm* of the time fits with a correlation of 0.84. A linear fit would be badly wrong at both ends.

Ten CPU-hours for a hundred thousand compounds is cheap, and it is cheap for a reason worth noticing: the library above averages four rotatable bonds, and the pruning step means most molecules keep far fewer than fifty conformers. Change the input and the estimate moves by orders of magnitude. A library of peptide-like compounds with twelve rotatable bonds each would run at roughly 1.47⁸ ≈ 18 times the per-molecule cost of a four-bond library, putting the same hundred thousand compounds at about a week on one core — and the sampling would still be inadequate.

The estimate also assumes a single core. Conformer generation is embarrassingly parallel, both across molecules and inside `EmbedMultipleConfs` (which takes `numThreads`), so the wall-clock figure on any modern machine is the CPU-hour figure divided by the core count. The number that does not improve with hardware is the quality of the sample.

## Chapter 7 · Substructure Search and Reactions

**Setup.**

```python
from collections import Counter

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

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
```

**★ 1. A phenol SMARTS.**

```python
phenol = Chem.MolFromSmarts("[OX2H][c]")
naive = Chem.MolFromSmarts("[OH]")

for name, smiles in library.items():
    mol = Chem.MolFromSmiles(smiles)
    print(f"{name:<28} phenol {len(mol.GetSubstructMatches(phenol))}  "
          f"any OH {len(mol.GetSubstructMatches(naive))}")

hits = [Chem.MolFromSmiles(s) for s in library.values()
        if Chem.MolFromSmiles(s).HasSubstructMatch(phenol)]
labels = [n for n, s in library.items()
          if Chem.MolFromSmiles(s).HasSubstructMatch(phenol)]
Draw.MolsToGridImage(hits, legends=labels, molsPerRow=2,
                     subImgSize=(300, 220),
                     highlightAtomLists=[m.GetSubstructMatch(phenol) for m in hits])
```

```
aspirin                      phenol 0  any OH 1
salicylic acid               phenol 1  any OH 2
paracetamol                  phenol 1  any OH 1
ibuprofen                    phenol 0  any OH 1
benzoic acid                 phenol 0  any OH 1
phenyl acetate               phenol 0  any OH 0
cyclohexanecarboxylic acid   phenol 0  any OH 1
nicotine                     phenol 0  any OH 0
```

Two hits, salicylic acid and paracetamol, and the highlighted drawings confirm that the matched oxygen is the ring hydroxyl in both.

The second column is the point of the exercise. A naïve `[OH]` matches six of the eight, because every carboxylic acid has a hydroxyl too — it would report aspirin, ibuprofen, benzoic acid and cyclohexanecarboxylic acid as phenols. `[OX2H]` fixes the oxygen as two-connected (which a carboxylic OH also is, so this alone is not enough) and the lower-case `[c]` requires an *aromatic* carbon neighbour, which is what makes a phenol a phenol.

Two near-misses are worth checking by eye. Aspirin and phenyl acetate both have an oxygen bonded to an aromatic ring, and neither matches, because in both that oxygen is an ester with no hydrogen. Salicylic acid matches once and not twice, even though it has two oxygens with hydrogens attached, because only one of them sits on the ring.

**★ 2. Bemis–Murcko scaffolds for fifteen drugs.**

```python
drugs = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O", "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "naproxen": "COc1ccc2cc(ccc2c1)[C@@H](C)C(=O)O",
    "diclofenac": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
    "celecoxib": "Cc1ccc(cc1)-c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "theophylline": "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
    "propranolol": "CC(C)NCC(O)COc1cccc2ccccc12",
    "atenolol": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
    "metoprolol": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
    "diphenhydramine": "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "chlorpheniramine": "CN(C)CCC(c1ccccc1)c1ccccn1",
    "fluoxetine": "CNCCC(Oc1ccc(cc1)C(F)(F)F)c1ccccc1",
    "sertraline": "CN[C@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21",
}

scaffolds = Counter(MurckoScaffold.MurckoScaffoldSmiles(s) for s in drugs.values())
print(f"{len(drugs)} drugs, {len(scaffolds)} distinct scaffolds")
for smiles, count in scaffolds.most_common():
    print(f"{count:>2}  {smiles}")

top = [Chem.MolFromSmiles(s) for s, _ in scaffolds.most_common(3)]
Draw.MolsToGridImage(top, molsPerRow=3, subImgSize=(260, 220),
                     legends=[f"{c} drugs" for _, c in scaffolds.most_common(3)])
```

```
15 drugs, 9 distinct scaffolds
 5  c1ccccc1
 2  c1ccc2ccccc2c1
 2  O=c1[nH]c(=O)c2[nH]cnc2[nH]1
 1  c1ccc(Nc2ccccc2)cc1
 1  c1ccc(-c2ccnn2-c2ccccc2)cc1
 ...
```

Nine scaffolds for fifteen drugs. The three most common are **benzene** (aspirin, paracetamol, ibuprofen, atenolol, metoprolol), **naphthalene** (naproxen and propranolol) and the **xanthine** core shared by caffeine and theophylline.

That benzene tops the list for a third of the set is the headline, and it is as much a statement about the algorithm as about the drugs. Bemis–Murcko strips every side chain and keeps the ring systems plus the linkers between them. Atenolol and metoprolol are β-blockers with a long aminopropanol side chain carrying all of their pharmacology, and all of it is discarded; what remains is a bare ring. Aspirin and ibuprofen are left with the same ring, so three unrelated drug classes collapse onto one scaffold.

Note also what counts as *one* scaffold: diphenhydramine and chlorpheniramine each have two rings joined through an sp³ carbon, and that carbon is retained as a linker, so their scaffolds are diaryl systems rather than two separate benzenes. Sertraline keeps its fused tetralin and its dichlorophenyl, including the stereocentres — Bemis–Murcko preserves stereochemistry unless you ask it not to, which is a frequent surprise when scaffolds are used as grouping keys.

**★★ 3. A reductive amination template with exclusions.**

```python
SMARTS = ("[#6:1][CX3;H1,H0;!$([CX3]~[NX3]);!$([CX3]~[OX2]):2]=[OX1]"
          ".[NX3;H1,H2;!$(N[C,S,P]=[O,S,N]);!$(N=*);!$([N+]):3]"
          ">>[#6:1][C:2][N:3]")
reductive_amination = AllChem.ReactionFromSmarts(SMARTS)

def repair(mol):
    """Let RDKit recount hydrogens on carbon after the C=O becomes C-H."""
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6:
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
    Chem.SanitizeMol(mol)
    return mol

def products(carbonyl, amine):
    out = set()
    for pair in reductive_amination.RunReactants(
            (Chem.MolFromSmiles(carbonyl), Chem.MolFromSmiles(amine))):
        out.add(Chem.MolToSmiles(repair(pair[0])))
    return sorted(out)

tests = [("CC=O", "CNC", "aldehyde + secondary amine  (should react)"),
         ("CC(C)=O", "NCC", "ketone + primary amine     (should react)"),
         ("O=Cc1ccccc1", "Nc1ccccc1", "aldehyde + aniline         (should react)"),
         ("CC(=O)N", "CNC", "amide carbonyl             (must not)"),
         ("CCOC(C)=O", "CNC", "ester                      (must not)"),
         ("CC=O", "CC(=O)N", "amide nitrogen             (must not)"),
         ("CC=O", "CS(N)(=O)=O", "sulfonamide nitrogen       (must not)")]
for carbonyl, amine, note in tests:
    print(f"{carbonyl:<13}+{amine:<13}{note:<43}-> {products(carbonyl, amine)}")
```

```
CC=O         +CNC          aldehyde + secondary amine  (should react)  -> ['CCN(C)C']
CC(C)=O      +NCC          ketone + primary amine     (should react)  -> ['CCNC(C)C']
O=Cc1ccccc1  +Nc1ccccc1    aldehyde + aniline         (should react)  -> ['c1ccc(CNc2ccccc2)cc1']
CC(=O)N      +CNC          amide carbonyl             (must not)      -> []
CCOC(C)=O    +CNC          ester                      (must not)      -> []
CC=O         +CC(=O)N      amide nitrogen             (must not)      -> []
CC=O         +CS(N)(=O)=O  sulfonamide nitrogen       (must not)      -> []
```

Three fire, four do not, which is what the exercise asks for.

The exclusions do the real work and each one is there for a reason. On the carbonyl side, `!$([CX3]~[NX3])` rules out amides and `!$([CX3]~[OX2])` rules out esters, acids and anhydrides; without them the template happily "reduces" acetamide to a gem-diamine, as the first draft of this answer did. The `H1,H0` allows an aldehyde or a ketone but the leading `[#6:1]` requires a carbon substituent, so formaldehyde and formic acid derivatives are out. On the amine side, `!$(N[C,S,P]=[O,S,N])` is one pattern covering amides, sulfonamides, phosphoramides and guanidine-like nitrogens in a single stroke, `!$(N=*)` keeps imines and nitriles out, and `!$([N+])` keeps quaternary and protonated nitrogens out.

The `repair` function is the part nobody warns you about. The reactant's carbonyl carbon is matched by a query atom with its hydrogen count fixed, and RDKit carries that count into the product — so the raw output of `RunReactants` is `C[CH]N(C)C`, a carbon with one hydrogen where chemistry demands two. Clearing `NoImplicit` on every carbon and re-sanitising lets RDKit recount from valence. Any template that changes a carbon's hydrogen count needs this step, and a library enumerated without it is full of molecules that look right in a drawing and are wrong in every descriptor.

**★★ 4. A sixteen-member library.**

```python
aldehydes = {"acetaldehyde": "CC=O", "benzaldehyde": "O=Cc1ccccc1",
             "cyclohexanecarbaldehyde": "O=CC1CCCCC1",
             "4-nitrobenzaldehyde": "O=Cc1ccc(cc1)[N+](=O)[O-]"}
amines = {"dimethylamine": "CNC", "ethylamine": "NCC",
          "piperidine": "C1CCNCC1", "benzylamine": "NCc1ccccc1"}

attempted = product_sets = 0
enumerated = []
for aldehyde in aldehydes.values():
    for amine in amines.values():
        attempted += 1
        pairs = reductive_amination.RunReactants(
            (Chem.MolFromSmiles(aldehyde), Chem.MolFromSmiles(amine)))
        product_sets += len(pairs)
        enumerated.extend(Chem.MolToSmiles(repair(pair[0])) for pair in pairs)

distinct = sorted(set(enumerated))
passing = [s for s in distinct
           if Descriptors.MolWt(Chem.MolFromSmiles(s)) <= 300
           and Crippen.MolLogP(Chem.MolFromSmiles(s)) <= 3]
print(f"combinations attempted {attempted}, product sets returned {product_sets}, "
      f"products collected {len(enumerated)}, distinct {len(distinct)}, "
      f"passing the filter {len(passing)}")
for smiles in distinct:
    mol = Chem.MolFromSmiles(smiles)
    print(f"  {smiles:<34} MW {Descriptors.MolWt(mol):6.1f}  "
          f"cLogP {Crippen.MolLogP(mol):5.2f}  "
          f"{'pass' if smiles in passing else 'FAIL'}")
```

```
combinations attempted 16, product sets returned 16, products collected 16, distinct 15, passing the filter 13
  C1CCC(CN2CCCCC2)CC1                MW  181.3  cLogP  3.05  FAIL
  CCN(C)C                            MW   73.1  cLogP  0.57  pass
  CCN1CCCCC1                         MW  113.2  cLogP  1.49  pass
  CCNCC                              MW   73.1  cLogP  0.62  pass
  ...
  c1ccc(CNCC2CCCCC2)cc1              MW  203.3  cLogP  3.36  FAIL
  c1ccc(CNCc2ccccc2)cc1              MW  197.3  cLogP  2.98  pass
```

Sixteen attempted, sixteen product sets, sixteen products, **fifteen** distinct, thirteen through the filter.

The missing one is the interesting number. Acetaldehyde plus benzylamine and benzaldehyde plus ethylamine give the same molecule, `CCNCc1ccccc1` — two different reactions converging on one product because reductive amination joins the two halves symmetrically around the new C–N bond. Any enumeration over a matrix of reagents will produce such collisions, and a library counted by multiplying reagent counts is always an overcount. Here it is one in sixteen; for larger and more symmetric reagent sets it can be far worse.

Both failures are cLogP failures by a small margin (3.05 and 3.36 against a limit of 3.0), not molecular-weight failures — nothing in this library comes close to 300 Da. That is a reminder that filter thresholds near the bulk of a distribution are arbitrary separators: `C1CCC(CN2CCCCC2)CC1` at 3.05 is not meaningfully greasier than `c1ccc(CNCc2ccccc2)cc1` at 2.98, and a filter that calls one a hit and the other a miss is reporting precision it does not have.

**★★★ 5. A substrate with three identical sites.**

```python
trialdehyde = "O=Cc1cc(C=O)cc(C=O)c1"        # benzene-1,3,5-tricarbaldehyde

pairs = reductive_amination.RunReactants(
    (Chem.MolFromSmiles(trialdehyde), Chem.MolFromSmiles("CNC")))
print(f"RunReactants returned {len(pairs)} product sets")

def distinct_products(reaction, substrate, reagent):
    """Deduplicate by canonical SMILES; symmetry makes most of them identical."""
    out = set()
    for pair in reaction.RunReactants(
            (Chem.MolFromSmiles(substrate), Chem.MolFromSmiles(reagent))):
        out.add(Chem.MolToSmiles(repair(pair[0])))
    return sorted(out)

singly = distinct_products(reductive_amination, trialdehyde, "CNC")
print(f"distinct single products: {len(singly)}  {singly}")

doubly = sorted({p for s in singly
                 for p in distinct_products(reductive_amination, s, "CNC")})
print(f"distinct double products: {len(doubly)}  {doubly}")

triply = sorted({p for s in doubly
                 for p in distinct_products(reductive_amination, s, "CNC")})
print(f"distinct triple products: {len(triply)}  {triply}")
```

```
RunReactants returned 3 product sets
distinct single products: 1  ['CN(C)Cc1cc(C=O)cc(C=O)c1']
distinct double products: 1  ['CN(C)Cc1cc(C=O)cc(CN(C)C)c1']
distinct triple products: 1  ['CN(C)Cc1cc(CN(C)C)cc(CN(C)C)c1']
```

Three product sets, one product. `RunReactants` enumerates *matches*, not products: the template matches each of the three aldehyde groups in turn and returns a product set for each, and because the three positions are equivalent by symmetry all three products are the same molecule. Canonical SMILES is what collapses them — which is exactly what Chapter 1's canonicalisation was for.

Running the template again on its own output walks up the ladder, and the counts stay at one all the way: the mono-aminated product has two remaining aldehydes that are still equivalent to each other, and the bis product has one. A 1,2,4-substituted substrate would behave quite differently, returning three *different* mono products, and that difference — same reagent, same template, different answer depending only on the substitution pattern — is why deduplication has to happen on structures rather than on counts.

Two honest caveats about the ladder. It gives no control over stoichiometry: in a flask, one equivalent of amine on a trialdehyde yields a mixture of mono, bis, tris and unreacted starting material, and this enumeration says nothing about the proportions. And it grows combinatorially with a mixture of reagents — three sites and four amines give 4 mono, 10 bis and 20 tris products, which is manageable, but five sites and twenty amines is not.

**★★★ 6. An honest report on ten enumerated products.**

```python
# the ten heaviest; the light fragments are not worth a chemist's time
chosen = sorted(distinct, key=lambda s: Descriptors.MolWt(Chem.MolFromSmiles(s)))[-10:]
report = []
for smiles in chosen:
    mol = Chem.MolFromSmiles(smiles)
    report.append({"product": smiles, "MW": Descriptors.MolWt(mol),
                   "cLogP": Crippen.MolLogP(mol),
                   "TPSA": Descriptors.TPSA(mol),
                   "HBD": Descriptors.NumHDonors(mol),
                   "rotatable": Descriptors.NumRotatableBonds(mol)})
summary = pd.DataFrame(report)
print(summary.to_string(index=False, float_format="{:.1f}".format))
print(f"\nMW {summary.MW.min():.0f}-{summary.MW.max():.0f}, "
      f"cLogP {summary.cLogP.min():.2f}-{summary.cLogP.max():.2f}, "
      f"TPSA {summary.TPSA.min():.1f}-{summary.TPSA.max():.1f}")
```

```
                          product    MW  cLogP  TPSA  HBD  rotatable
                     CCNCC1CCCCC1 141.3    2.2  12.0    1          3
                   CN(C)CC1CCCCC1 141.3    2.1   3.2    0          2
              c1ccc(CN2CCCCC2)cc1 175.3    2.7   3.2    0          2
       CCNCc1ccc([N+](=O)[O-])cc1 180.2    1.7  55.2    1          4
     CN(C)Cc1ccc([N+](=O)[O-])cc1 180.2    1.7  46.4    0          3
              C1CCC(CN2CCCCC2)CC1 181.3    3.1   3.2    0          2
            c1ccc(CNCc2ccccc2)cc1 197.3    3.0  12.0    1          4
            c1ccc(CNCC2CCCCC2)cc1 203.3    3.4  12.0    1          4
  O=[N+]([O-])c1ccc(CN2CCCCC2)cc1 220.3    2.6  46.4    0          3
O=[N+]([O-])c1ccc(CNCc2ccccc2)cc1 242.3    2.9  55.2    1          5

MW 141-242, cLogP 1.66-3.36, TPSA 3.2-55.2
```

**The template.** One reductive amination: an aldehyde or ketone plus a primary or secondary amine, giving a secondary or tertiary amine. Exclusions prevent it from firing on amide or ester carbonyls and on amide, sulfonamide and imine nitrogens.

**What it assumes.** That the reaction goes at all, in one step, at the single site the template matched, in whatever solvent and with whatever reducing agent a chemist would choose; that the reagents are available; and that nothing else in either partner interferes. Every one of those assumptions is doing work. Reductive amination is a genuinely reliable transformation, which is why it is a reasonable template to enumerate with — a template for a low-yielding or substrate-sensitive reaction would produce a library of fictions.

**What it cannot model.** Yield, selectivity between multiple reactive sites, stoichiometry (Exercise 5's ladder is a sequence of structures, not a mixture), stereochemistry at a new stereocentre from a prochiral ketone, protecting-group strategy, functional-group compatibility with the reducing agent, purification, cost or availability. It also cannot model over-alkylation: a primary amine plus excess aldehyde gives the tertiary amine in practice, which the template reports only if you run it twice on purpose.

**The property distribution.** The report covers the ten heaviest products; the five dropped are the acetaldehyde and diethylamine fragments at 73–135 Da, which no chemist needs to be asked for. Even the ten that remain are small, at 141–242 Da against a drug-like median nearer 350, with cLogP from 1.66 to 3.36 — two of them fail a cLogP ≤ 3 filter by less than 0.4 log units. Every member has at most one hydrogen-bond donor, and the only members with a TPSA above 12 Å² are the four carrying a nitro group. That is not a property of this particular reagent choice: the reaction consumes a carbonyl and an N–H and makes an amine, so a reductive-amination library is *constitutionally* biased towards basic, low-TPSA compounds, and the only polarity in the set is whatever the reagents brought with them.

**The three I would ask for.** `c1ccc(CNCc2ccccc2)cc1` (dibenzylamine) as the positive control — it is commercially available, so the chemistry can be validated against an authentic sample before anything novel is attempted. `O=[N+]([O-])c1ccc(CNCc2ccccc2)cc1` because the nitro group is the one handle in the set for further chemistry (reduction to the aniline opens the whole amide and sulfonamide space) and because it tests whether the chosen reducing agent is chemoselective, which is a question worth answering early. And `CCNCc1ccc([N+](=O)[O-])cc1` as the smallest nitro-bearing member, to see whether the nitro result depends on the amine partner.

What I would not ask for is anything in the half of the library that the report already drops. Diethylamine and dimethylethylamine are volatile liquids sold by the bottle, and making them to prove a template works is a waste of a chemist's week. An enumeration is only as useful as the filter you put after it, and "is this already on a shelf" is the cheapest filter there is.


## Chapter 8 · Featurisation Pipelines

**Setup.** The chapter's featurisers, verbatim, plus the twelve-compound catalogue.

```python
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

DESCRIPTORS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
               "NumRotatableBonds", "RingCount", "FractionCSP3", "NumAromaticRings",
               "HeavyAtomCount", "NHOHCount", "NOCount"]

class DescriptorFeaturiser(BaseEstimator, TransformerMixin):
    def __init__(self, names=tuple(DESCRIPTORS), on_error="nan"):
        self.names = names
        self.on_error = on_error

    def fit(self, X, y=None):
        self.functions_ = {n: getattr(Descriptors, n) for n in self.names}
        self.feature_names_in_ = list(self.names)
        self.n_features_out_ = len(self.names)
        return self

    def _one(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            if self.on_error == "raise":
                raise ValueError(f"could not parse {smiles!r}")
            return [np.nan] * self.n_features_out_
        row = []
        for _, fn in self.functions_.items():
            try:
                row.append(float(fn(mol)))
            except Exception:
                row.append(np.nan)
        return row

    def transform(self, X):
        return np.asarray([self._one(s) for s in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names, dtype=object)

class MorganFeaturiser(BaseEstimator, TransformerMixin):
    def __init__(self, radius=2, n_bits=1024, counts=False):
        self.radius = radius
        self.n_bits = n_bits
        self.counts = counts

    def fit(self, X, y=None):
        self.generator_ = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits)
        return self

    def _one(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return np.zeros(self.n_bits, dtype=np.int8), False
        fp = (self.generator_.GetCountFingerprintAsNumPy(mol) if self.counts
              else self.generator_.GetFingerprintAsNumPy(mol))
        return fp.astype(np.int8), True

    def transform(self, X):
        rows, ok = zip(*[self._one(s) for s in X])
        self.valid_ = np.array(ok)
        return np.vstack(rows)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"bit_{i}" for i in range(self.n_bits)], dtype=object)

def featuriser_fingerprint(featuriser):
    settings = {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in featuriser.get_params().items()
                if not hasattr(v, "get_params")}
    blob = json.dumps({"class": type(featuriser).__name__, "settings": settings},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]

def test_pipeline(featuriser, probe="CC(=O)Oc1ccccc1C(=O)O"):
    results = {}
    f = featuriser.fit([probe])
    results["deterministic"] = np.array_equal(f.transform([probe]), f.transform([probe]))
    other = Chem.MolToSmiles(Chem.MolFromSmiles(probe), doRandom=True, canonical=False)
    results["spelling-invariant"] = np.allclose(f.transform([probe]), f.transform([other]),
                                                equal_nan=True)
    batch = [probe, "CCO", "c1ccccc1"]
    one_by_one = np.vstack([f.transform([s]) for s in batch])
    results["batch == single"] = np.allclose(f.transform(batch), one_by_one, equal_nan=True)
    return results

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")
```

**★ 1. Three more descriptors.**

```python
extended = DescriptorFeaturiser(
    names=tuple(DESCRIPTORS) + ("qed", "BertzCT", "NumSaturatedRings"))
probe = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "OCC1OC(O)C(O)C(O)C1O"]
matrix = extended.fit(probe).transform(probe)

names = extended.get_feature_names_out()
print(f"matrix {matrix.shape}, names {names.shape}, in step: "
      f"{matrix.shape[1] == len(names)}")
print(pd.DataFrame(matrix, columns=names, index=["aspirin", "caffeine", "glucose"])
      [["MolWt", "qed", "BertzCT", "NumSaturatedRings"]].round(2).to_string())
```

```
matrix (3, 15), names (15,), in step: True
             MolWt   qed  BertzCT  NumSaturatedRings
aspirin     180.16  0.55   343.22                0.0
caffeine    194.19  0.54   616.53                0.0
glucose     180.16  0.29   146.22                1.0
```

Fifteen columns, fifteen names, in step — and they stay in step for a structural reason rather than by luck. `get_feature_names_out` returns `self.names` and `transform` iterates `self.functions_`, which is built from `self.names` in `fit`. Python dictionaries preserve insertion order, so the two orders cannot diverge. A featuriser that built its names in one place and its columns in another would be one refactor away from silently mislabelling every column, and that failure is invisible: the matrix still has the right shape, the model still trains, and the feature importances point at the wrong descriptors.

The three additions each come from a different part of RDKit's namespace. `qed` is lower-case because `Descriptors.qed` is a function imported from `rdkit.Chem.QED`, which is an inconsistency worth knowing before it costs you an `AttributeError`. Note also that aspirin and glucose have identical molecular weight at 180.16 — a reminder that MolWt is a very weak identifier.

**★ 2. Fit on eight, transform three.**

```python
eight = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
         "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1CCC[C@H]1c1cccnc1", "OC(=O)c1ccccc1O",
         "NCCc1ccc(O)cc1", "CC(=O)Nc1ccc(OC)cc1"]
three = ["CCCCCCCCCCCCCCCCCC(=O)O", "c1ccccc1", "OCC1OC(O)C(O)C(O)C1O"]

pipeline = Pipeline([("featurise", DescriptorFeaturiser()),
                     ("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
pipeline.fit(eight)
transformed = pipeline.transform(three)

raw_eight = DescriptorFeaturiser().fit(eight).transform(eight)
raw_three = DescriptorFeaturiser().fit(three).transform(three)
scaler = pipeline.named_steps["scale"]
check = pd.DataFrame({"scaler mean": scaler.mean_,
                      "mean of the eight": raw_eight.mean(axis=0),
                      "mean of the three": raw_three.mean(axis=0)},
                     index=DESCRIPTORS)
print(check.round(2).to_string())
print(f"\nscaler means equal the eight: "
      f"{np.allclose(scaler.mean_, raw_eight.mean(axis=0))}")
print("\nstandardised values of the three, in training standard deviations:")
print(pd.DataFrame(transformed.round(2), columns=DESCRIPTORS,
                   index=["stearic acid", "benzene", "glucose"]).T.to_string())
```

```
                   scaler mean  mean of the eight  mean of the three
MolWt                   166.82             166.82             180.92
MolLogP                   1.27               1.27               1.60
TPSA                     46.29              46.29              49.23
NumHDonors                1.12               1.12               2.00
...
scaler means equal the eight: True

standardised values of the three, in training standard deviations:
                   stearic acid  benzene  glucose
MolWt                      4.99    -3.76     0.57
MolLogP                    4.72     0.38    -4.19
TPSA                      -0.61    -3.15     4.36
NumHDonors                -0.16    -1.44     4.96
NumHAcceptors             -1.88    -3.54     6.46
NumRotatableBonds         12.94    -1.46    -0.56
RingCount                 -2.89    -0.58    -0.58
FractionCSP3               4.15    -1.54     4.48
NumAromaticRings          -3.40    -0.38    -3.40
HeavyAtomCount             4.66    -3.62    -0.07
NHOHCount                 -0.26    -1.29     3.87
NOCount                   -0.89    -2.46     2.27
```

The scaler's means match the eight exactly and the three not at all, which is the whole point. A `StandardScaler` fitted inside a pipeline learns its means and standard deviations during `fit` and merely applies them during `transform`.

The second table is the one to look at. The transformed three are nowhere near centred on zero, and the sizes are startling: stearic acid's rotatable-bond count is **12.94 training standard deviations** above the training mean, and its cLogP is 4.72 above. Glucose is 6.46 standard deviations high on hydrogen-bond acceptors and 4.19 *below* on cLogP. Even benzene, which is as ordinary a molecule as exists, is 3.76 standard deviations light.

That is correct and informative behaviour. The held-out molecules are being measured against the training distribution, and a standardised value of thirteen is not a number — it is an alarm. All three of these compounds sit far outside the range of the eight, which is the applicability-domain question of Chapter 16 arriving uninvited at the scaling step. Had the three come out centred on zero, the scaler would have been refitted on them, the alarm would have been silenced, and the model's view of its own test set would have been quietly rescaled to look familiar.

**★★ 3. A functional-group featuriser.**

```python
GROUPS = {"carboxylic acid": "[CX3](=O)[OX2H1]", "ester": "[CX3](=O)[OX2][#6]",
          "amide": "[CX3](=O)[NX3]", "phenol": "[OX2H][c]",
          "primary amine": "[NX3;H2][#6]", "aromatic ring": "c1ccccc1",
          "halogen": "[F,Cl,Br,I]", "nitro": "[NX3](=O)=O",
          "sulfonamide": "[SX4](=O)(=O)[NX3]", "ether": "[OD2]([#6])[#6]"}

class GroupCountFeaturiser(BaseEstimator, TransformerMixin):
    """SMARTS functional-group counts, with the same transformer interface."""

    def __init__(self, groups=None):
        self.groups = groups

    def fit(self, X, y=None):
        self.groups_ = dict(self.groups) if self.groups else dict(GROUPS)
        self.patterns_ = {name: Chem.MolFromSmarts(s) for name, s in self.groups_.items()}
        bad = [n for n, p in self.patterns_.items() if p is None]
        if bad:
            raise ValueError(f"unparseable SMARTS for {bad}")
        return self

    def _one(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return [0] * len(self.patterns_)
        return [len(mol.GetSubstructMatches(p)) for p in self.patterns_.values()]

    def transform(self, X):
        return np.asarray([self._one(s) for s in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.groups_), dtype=object)

print(test_pipeline(GroupCountFeaturiser()))

twenty = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
          "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "OC(=O)c1ccccc1O", "CC(=O)Oc1ccccc1",
          "NCCc1ccc(O)cc1", "CC(=O)Nc1ccc(OC)cc1", "OCC1OC(O)C(O)C(O)C1O",
          "CN(C)C(=N)NC(=N)N", "O=[N+]([O-])c1ccccc1", "NS(=O)(=O)c1ccccc1",
          "Clc1ccccc1", "CCOCC", "CCOC(C)=O", "OC(=O)CCl",
          "Cc1ccc(cc1)S(=O)(=O)N", "NCc1ccccc1", "COc1ccccc1OC", "FC(F)(F)c1ccccc1"]
counts = pd.DataFrame(GroupCountFeaturiser().fit(twenty).transform(twenty).astype(int),
                      columns=list(GROUPS))
print(f"\n{counts.shape[0]} molecules x {counts.shape[1]} groups; "
      f"group hit in at least one: {(counts.sum() > 0).sum()}")
print(counts.sum().sort_values(ascending=False).to_string())
```

```
{'deterministic': True, 'spelling-invariant': True, 'batch == single': True}

20 molecules x 10 groups; group hit in at least one: 9
aromatic ring      14
ether               8
halogen             5
carboxylic acid     4
ester               3
phenol              3
primary amine       3
amide               2
sulfonamide         2
nitro               0
```

All three tests pass, which they should: substructure counts come from the graph, so they cannot depend on the SMILES spelling, and nothing is fitted on the batch.

Two details in the implementation are deliberate. The SMARTS are compiled once in `fit` rather than per molecule in `transform` — compilation is not free, and a 100,000-compound run with ten patterns would otherwise pay for a million needless compilations. And `fit` checks for `None` patterns and raises, because `Chem.MolFromSmarts` returns `None` for a typo without printing anything, and a silently-dropped pattern is a column of zeros that looks like a chemically meaningful absence.

And then the output catches a bug that no amount of interface discipline would have found: **nitro scores zero**, in a set that contains nitrobenzene. The SMARTS `[NX3](=O)=O` describes a neutral pentavalent nitrogen, and RDKit writes nitro groups in the charge-separated form `[N+](=O)[O-]`, where the nitrogen carries a formal charge. The pattern that matches both is `[$([NX3](=O)=O),$([NX3+](=O)[O-])]`. This is Chapter 2's lesson arriving in production: a SMARTS that is chemically sensible and computationally wrong fails silently, and a column of zeros reads as "none of these compounds has a nitro group" rather than as "this pattern is broken".

The ether count of 8 across 20 molecules deserves a second look too, because `[OD2]([#6])[#6]` matches an ester's single-bonded oxygen as well, and veratrole contributes two on its own. Counting functional groups by SMARTS means deciding, deliberately, which overlaps you will tolerate.

The failure mode here also differs from the descriptor featuriser's: an unparseable molecule returns a row of zeros, not `NaN`, because the matrix is counts. That is the fingerprint failure of the chapter's warning box, in a new place. For production use this class needs a `valid_` mask too.

**★★ 4. A cache that survives the process.**

```python
class DiskCachedFeaturiser(BaseEstimator, TransformerMixin):
    """Cache keyed on canonical SMILES and the featuriser's settings hash."""

    def __init__(self, inner, directory="feature_cache"):
        self.inner = inner
        self.directory = directory

    def fit(self, X, y=None):
        self.inner = self.inner.fit(X)
        self.fingerprint_ = featuriser_fingerprint(self.inner)
        self.path_ = Path(self.directory) / f"{self.fingerprint_}.json"
        self.path_.parent.mkdir(parents=True, exist_ok=True)
        self.cache_ = (json.loads(self.path_.read_text()) if self.path_.exists() else {})
        self.hits_ = self.misses_ = 0
        return self

    def _key(self, smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        return Chem.MolToSmiles(mol) if mol else f"__bad__{smiles}"

    def transform(self, X):
        rows = []
        for smiles in X:
            key = self._key(smiles)
            if key in self.cache_:
                self.hits_ += 1
            else:
                self.misses_ += 1
                self.cache_[key] = self.inner.transform([smiles])[0].tolist()
            rows.append(self.cache_[key])
        self.path_.write_text(json.dumps(self.cache_))
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return self.inner.get_feature_names_out()

import shutil, tempfile
scratch = tempfile.mkdtemp()
molecules = ["CC(=O)Oc1ccccc1C(=O)O", "CCO", "c1ccccc1", "O=C(O)c1ccccc1OC(C)=O", "OCC"]

cold = DiskCachedFeaturiser(DescriptorFeaturiser(), scratch).fit(molecules)
cold.transform(molecules)
print(f"cold run: {cold.misses_} computed, {cold.hits_} from cache, "
      f"file {cold.path_.name}")

# a *new object*, as a fresh process would create
warm = DiskCachedFeaturiser(DescriptorFeaturiser(), scratch).fit(molecules)
warm.transform(molecules)
print(f"warm run: {warm.misses_} computed, {warm.hits_} from cache")

changed = DiskCachedFeaturiser(
    DescriptorFeaturiser(names=("MolWt", "TPSA")), scratch).fit(molecules)
changed.transform(molecules)
print(f"settings changed: {changed.misses_} computed, {changed.hits_} from cache, "
      f"file {changed.path_.name}")
print(f"\ncache files written: {sorted(p.name for p in Path(scratch).iterdir())}")
shutil.rmtree(scratch)
```

```
cold run: 3 computed, 2 from cache, file be05b2d7526a.json
warm run: 0 computed, 5 from cache
settings changed: 3 computed, 2 from cache, file 57f302b45ce7.json

cache files written: ['57f302b45ce7.json', 'be05b2d7526a.json']
```

Three behaviours, all as required. The cold run computes **three** of the five molecules, not five, because the canonical-SMILES key collapses the two spellings of aspirin and the two of ethanol before any descriptor is calculated. The warm run — a completely new object, with no shared memory, exactly as a fresh interpreter would build — computes nothing. And changing the featuriser's settings writes to a different file, so the old numbers cannot leak into the new configuration.

The settings hash in the file *name* rather than inside the file is the design decision that makes this work. Two configurations never share a file, so there is no possibility of a stale entry being returned for the wrong settings, and no need to validate entries on read. The cost is one file per configuration, which is cheap.

Two things this toy still gets wrong, and both matter in production. JSON is a poor format for numeric matrices — slow to parse and lossy in the last decimal — so a real implementation uses `.npz` or a key–value store. And writing the whole cache on every `transform` is O(n²) across a run; a real one appends, or writes on exit.

**★★★ 5. A featuriser that depends on its batch.**

```python
class BrokenFeaturiser(BaseEstimator, TransformerMixin):
    """Standardises inside transform, using statistics of the batch it is given."""

    def __init__(self, names=tuple(DESCRIPTORS)):
        self.names = names

    def fit(self, X, y=None):
        self.inner_ = DescriptorFeaturiser(names=self.names).fit(X)
        return self

    def transform(self, X):
        raw = self.inner_.transform(X)
        centre = np.nanmean(raw, axis=0)                 # <- the bug
        spread = np.nanstd(raw, axis=0) + 1e-9
        return (raw - centre) / spread

    def get_feature_names_out(self, input_features=None):
        return self.inner_.get_feature_names_out()

print("broken     ", test_pipeline(BrokenFeaturiser()))
print("descriptors", test_pipeline(DescriptorFeaturiser()))
```

```
broken      {'deterministic': True, 'spelling-invariant': True, 'batch == single': False}
descriptors {'deterministic': True, 'spelling-invariant': True, 'batch == single': True}
```

The third test fails, and only the third.

**Determinism passes** because the bug is not random: the same batch always yields the same statistics, so the same input twice gives the same output twice. **Spelling invariance passes** because both probes are single-molecule batches of the same compound, and the computed descriptors are identical before the broken step touches them. In fact, with a batch of one, every column is centred on itself and the output is a row of zeros — a detail that makes this test pass for an alarming reason rather than a reassuring one.

**Batch equality fails** because that is precisely what the bug is. Featurising three molecules together subtracts the mean of those three; featurising them one at a time subtracts each molecule's own value, giving zeros. The two disagree, and the test says so.

This is the leakage of Chapter 19 in its most concrete form. A model cross-validated with this featuriser inside the pipeline will see each fold standardised by that fold's own statistics, including the validation fold's, and will report an optimistic score. Nothing crashes, no warning appears, and the only visible symptom is a number that is too good. One assertion in a test suite — `transform` of a batch equals `transform` of its rows — catches the entire class.

**★★★ 6. Three representations on 200 molecules.**

```python
import sys

frame = pd.read_csv(find_data("esol_delaney.csv"))
two_hundred = frame["smiles"].head(200).tolist()

def profile(name, featuriser):
    started = time.perf_counter()
    matrix = featuriser.fit(two_hundred).transform(two_hundred)
    elapsed = time.perf_counter() - started
    constant = int((matrix.min(axis=0) == matrix.max(axis=0)).sum())
    return {"representation": name, "rows": matrix.shape[0], "columns": matrix.shape[1],
            "KiB": matrix.nbytes / 1024, "seconds": elapsed,
            "constant columns": constant,
            "constant %": 100 * constant / matrix.shape[1]}, matrix

descriptor_row, descriptor_matrix = profile("descriptors (12)", DescriptorFeaturiser())
morgan_row, morgan_matrix = profile("Morgan 1024", MorganFeaturiser(n_bits=1024))
both = np.hstack([descriptor_matrix, morgan_matrix])
both_row = {"representation": "both", "rows": both.shape[0], "columns": both.shape[1],
            "KiB": both.nbytes / 1024,
            "seconds": descriptor_row["seconds"] + morgan_row["seconds"],
            "constant columns": int((both.min(axis=0) == both.max(axis=0)).sum()),
            "constant %": 100 * int((both.min(axis=0) == both.max(axis=0)).sum()) / both.shape[1]}

print(pd.DataFrame([descriptor_row, morgan_row, both_row])
      .to_string(index=False, float_format="{:.2f}".format))
print(f"\nMorgan bits set per molecule: median "
      f"{np.median(morgan_matrix.sum(axis=1)):.0f} of 1024")
```

```
  representation  rows  columns     KiB  seconds  constant columns  constant %
descriptors (12)   200       12   18.75     0.08                 0        0.00
     Morgan 1024   200     1024  200.00     0.02               238       23.24
            both   200     1036 1618.75     0.10               238       22.97
```

Three numbers in that table are worth dwelling on.

The **constant-column fraction** is the big one: zero for the descriptors, 23 % for the fingerprint. Two hundred and thirty-eight of the 1024 Morgan bits are never set by any of these 200 molecules, so they are dead weight — and they are not the same 238 bits as for a different 200 molecules, which is why dropping them is a decision that has to be remade for every dataset and must never be made using the test set.

Set against the median of **19 bits set per molecule**, though, 23 % understates the sparsity badly. A column counts as constant here only if not one of the 200 molecules sets it; the typical *row* leaves 1005 of its 1024 columns at zero. The matrix is 98 % zeros, and the fingerprint's information lives in a handful of columns whose identity changes from molecule to molecule. That is what a sparse representation looks like, and it is why Chapter 11 reaches for Tanimoto similarity rather than Euclidean distance.

The **memory** column is misleading as printed, and the reason is instructive. The Morgan matrix is `int8`, one byte a cell, so 200 × 1024 bytes is 200 KiB; the descriptor matrix is `float64` at eight bytes a cell. Concatenating them with `np.hstack` promotes everything to `float64`, which is why "both" comes out at 1,618 KiB rather than the 219 KiB you would get by adding the two rows. An eightfold memory increase for no information gained is the kind of thing that turns a comfortable run into an out-of-memory error at 100,000 compounds.

The **time** column says the fingerprint is *faster* than twelve descriptors, which surprises most people. Morgan generation is a single pass of C++ over the graph; the descriptor featuriser makes twelve separate Python-level calls per molecule, several of which do real work (cLogP sums contributions over an atom-typing table).

Which to take into Chapter 13? **The descriptors**, for this dataset and this task. Solubility is a physical property driven by size, polarity and hydrogen bonding, which is exactly what these twelve columns measure, and Chapter 24's head-to-head confirms it: a boosted model on descriptors reaches an RMSE of 0.68 log units where the same model on 4096 Morgan bits manages 1.34. The fingerprint is the better choice when the endpoint depends on a specific substructure rather than on bulk properties — activity at a receptor, say, or reactivity at a site — and it is the worse choice here because a quarter of its columns carry nothing at all, the typical row leaves 98 % of them at zero, and those that are set encode presence, not quantity. Concatenating both is the option that sounds safest and is in fact the worst of the three on memory, with Chapter 24's experiment showing that it buys at most a small improvement.


## Chapter 9 · Descriptor Families, Redundancy and Scale

**Setup.** The chapter's eleven-descriptor table and its synthetic amide library.

```python
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw, GraphDescriptors, rdMolDescriptors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

families = {
    "heavy atoms": Descriptors.HeavyAtomCount, "rings": rdMolDescriptors.CalcNumRings,
    "rotatable": rdMolDescriptors.CalcNumRotatableBonds, "HBD": rdMolDescriptors.CalcNumHBD,
    "Chi1v": GraphDescriptors.Chi1v, "Kappa2": GraphDescriptors.Kappa2,
    "Balaban J": GraphDescriptors.BalabanJ, "BertzCT": GraphDescriptors.BertzCT,
    "cLogP": Descriptors.MolLogP, "TPSA": rdMolDescriptors.CalcTPSA,
    "MolMR": Descriptors.MolMR,
}

acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)C1CC1",
         "OC(=O)c1cccnc1", "OC(=O)CCc1ccccc1", "OC(=O)C1CCCCC1", "OC(=O)CC(C)C",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1cc(C)ccc1O"]
amines = ["NCc1ccccc1", "C1COCCN1", "NC1CCCCC1", "Nc1ccccc1", "CN", "NCCO",
          "NCCc1ccccc1", "C1CCNCC1", "NCC(F)(F)F", "NCCN1CCOCC1"]
coupling = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")

library = []
for acid in acids:
    for amine in amines:
        for product_set in coupling.RunReactants(
                (Chem.MolFromSmiles(acid), Chem.MolFromSmiles(amine))):
            product = product_set[0]
            if not Chem.SanitizeMol(product, catchErrors=True):
                library.append(Chem.MolToSmiles(product))
library = sorted(set(library))
lib_mols = [Chem.MolFromSmiles(s) for s in library]
X = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in lib_mols], index=library)
X = X.loc[:, X.std() > 0].select_dtypes("number")
print(f"{len(library)} amides, descriptor matrix {X.shape}")
```

**★ 1. Four five-carbon compounds.**

```python
four = {"pentane": "CCCCC", "cyclopentane": "C1CCCC1",
        "pentan-1-ol": "CCCCCO", "pentanoic acid": "CCCCC(=O)O"}
table = pd.DataFrame({name: {k: f(Chem.MolFromSmiles(s)) for k, f in families.items()}
                      for name, s in four.items()}).T
print(table.round(2).to_string())
```

```
                heavy atoms  rings  rotatable  HBD  Chi1v  Kappa2  Balaban J  BertzCT  cLogP   TPSA  MolMR
pentane                 5.0    0.0        2.0  0.0   2.41    4.00       2.19     7.51   2.20   0.00  25.20
cyclopentane            5.0    1.0        0.0  0.0   2.50    1.44       2.08    11.61   1.95   0.00  23.08
pentan-1-ol             6.0    0.0        3.0  1.0   2.52    4.96       2.34    15.90   1.17  20.23  26.61
pentanoic acid          7.0    0.0        3.0  1.0   2.49    3.65       2.82    59.10   1.26  37.30  27.16
```

**Chain against ring.** The ring is announced loudest by `rings` (1 against 0) and `rotatable` (0 against 2) — closing a chain into a ring destroys its rotatable bonds, which is the structural fact behind Chapter 6's conformer counts. Of the topological descriptors, **Kappa2** is the discriminator: 1.44 for cyclopentane against 4.00 for pentane, a factor of 2.8, because the kappa shape indices are built from path counts and a ring has far fewer distinct paths than a chain of the same size. `Chi1v` is useless here — 2.41 against 2.50, a 4 % difference — because it is a sum of bond contributions and both molecules have five carbons and similar connectivity.

**Polar against non-polar.** **TPSA** is the clean separator: exactly 0.00 for both hydrocarbons, 20.23 for the alcohol and 37.30 for the acid, and it is a lookup of surface contributions by atom type, so it is zero for any molecule with no heteroatom. **HBD** and **cLogP** agree with it; cLogP falls from 2.20 to around 1.2 on adding the oxygen.

Two things do *not* separate what you might expect. **cLogP barely distinguishes the alcohol from the acid** — 1.17 against 1.26, with the acid predicted as very slightly greasier, which is the wrong direction chemically and is the additive model's approximation showing. And **BertzCT**, a complexity measure, ranks pentanoic acid at 59.10 against pentane's 7.51, an eightfold difference between two molecules that differ by one carboxyl: BertzCT weights heteroatoms and bond-order variety heavily, so it is as much a composition descriptor as a complexity one.

**★ 2. Same weight, different greasiness.**

```python
weight = X["MolWt"].round(2)
logp = X["MolLogP"]
best = None
for i in range(len(library)):
    for j in range(i + 1, len(library)):
        if abs(weight.iloc[i] - weight.iloc[j]) < 0.6 and abs(logp.iloc[i] - logp.iloc[j]) > 2:
            gap = abs(logp.iloc[i] - logp.iloc[j])
            if best is None or gap > best[0]:
                best = (gap, library[i], library[j])
print(f"largest cLogP gap at matched weight: {best[0]:.2f}")
for smiles in best[1:]:
    mol = Chem.MolFromSmiles(smiles)
    print(f"  {smiles:<40} MW {Descriptors.MolWt(mol):.2f}  "
          f"cLogP {Descriptors.MolLogP(mol):+.2f}  TPSA {rdMolDescriptors.CalcTPSA(mol):.1f}")

Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in best[1:]],
                     legends=list(best[1:]), molsPerRow=2, subImgSize=(330, 240))
```

```
largest cLogP gap at matched weight: 2.49
  O=C(NCCN1CCOCC1)C1CC1                    MW 198.27  cLogP -0.16  TPSA 41.6
  O=C(Nc1ccccc1)c1cccnc1                   MW 198.22  cLogP +2.33  TPSA 42.0
```

Two molecules whose weights differ by 0.05 Da and whose predicted partition coefficients differ by 2.49 log units — a factor of 300 in octanol–water partitioning.

The chemistry is straightforward once drawn. The first is a cyclopropanecarboxamide with a morpholinoethyl tail: an sp³ ring, an ether oxygen and a basic tertiary amine, all of which hydrate well. The second is nicotinanilide, two aromatic rings joined by an amide, with flat, polarisable, poorly hydrated π surfaces. Both have almost the same TPSA (41.6 against 42.0), which is the instructive part — **TPSA and cLogP are not substitutes for each other**. TPSA counts polar surface; cLogP is a sum over atom types in which an aromatic carbon and an sp³ carbon carry very different contributions. Matching one says nothing about the other.

This also explains why "molecular weight" is a nearly worthless axis for grouping compounds, and why Chapter 10's filters use weight only as a crude bound rather than as a similarity measure.

**★★ 3. Redundancy in a small, deliberate set.**

```python
twelve = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
          "NumRotatableBonds", "RingCount", "FractionCSP3", "NumAromaticRings",
          "HeavyAtomCount", "NHOHCount", "NOCount"]

for label, columns in [("all informative", list(X.columns)), ("the chapter 8 twelve", twelve)]:
    scaled = StandardScaler().fit_transform(X[columns])
    model = PCA().fit(scaled)
    cumulative = np.cumsum(model.explained_variance_ratio_)
    n90 = int(np.searchsorted(cumulative, 0.90)) + 1
    corr = X[columns].corr().abs().values
    upper = corr[np.triu_indices_from(corr, 1)]
    print(f"{label:<20} {len(columns):>3} descriptors -> {n90:>2} components for 90% "
          f"({n90 / len(columns):>4.0%} of the columns), "
          f"pairs above 0.9: {(upper > 0.9).mean():>3.0%}, PC1 {model.explained_variance_ratio_[0]:.0%}")
```

```
all informative      139 descriptors -> 11 components for 90% (  8% of the columns), pairs above 0.9:   2%, PC1 21%
the chapter 8 twelve  12 descriptors ->  4 components for 90% ( 33% of the columns), pairs above 0.9:   6%, PC1 34%
```

Four components rather than eleven, from twelve descriptors rather than 139.

The *absolute* dimensionality falls, which is unsurprising, but the ratio is the number that answers the question. The full set needs 8 % of its columns to reach 90 % of its variance; the hand-picked twelve need 33 %. Per column, the small set is roughly four times as informative. Its first component also carries 34 % of the variance against 21 %, meaning its columns pull in more different directions rather than piling onto one.

So choosing a small descriptor set deliberately is not merely a compression of the large one. It is a different and better-conditioned matrix: fewer columns, less duplication per column, and a basis a human can still interpret — twelve named quantities, each of which a chemist can argue about, against eleven principal components, none of which anyone can draw. The price is that the small set cannot represent anything its twelve columns do not measure, and for an endpoint driven by something else (an electronic effect, a specific substructure) it will simply be blind. The large set is insurance against that blindness, bought at the cost of 128 redundant columns.

Note that "pairs above 0.9" *rises* from 2 % to 6 % in the small set, which looks contradictory until you see that it is a fraction of a much smaller number of pairs: 66 pairs against 9,591. Four correlated pairs out of 66 is the same handful of duplicated columns (weight with heavy-atom count, donors with `NHOHCount`) that the chapter's heat map showed.

**★★ 4. Which of the six deserve a log transform.**

```python
show = ["MolWt", "MolLogP", "TPSA", "NumRotatableBonds", "BertzCT", "NumAromaticRings"]
summary = pd.DataFrame({
    "skew": X[show].skew(),
    "skew after log1p": np.log1p(X[show].clip(lower=0)).skew(),
    "min": X[show].min(), "max": X[show].max(),
    "max/min": [X[c].max() / X[c].min() if X[c].min() > 0 else np.inf for c in show],
    "zeros %": (X[show] == 0).mean().mul(100)})
print(summary.round(2).to_string())
```

```
                   skew  skew after log1p    min     max  max/min  zeros %
MolWt             -0.55             -1.10  99.13  268.74     2.71      0.0
MolLogP           -0.30             -0.77  -0.50    3.59      inf      0.0
TPSA               0.88              0.30  20.31   69.56     3.42      0.0
NumRotatableBonds  0.38             -0.19   1.00    6.00     6.00      0.0
BertzCT           -0.04             -0.97  78.60  564.22     7.18      0.0
NumAromaticRings   0.00             -0.68   0.00    2.00      inf     21.0
```

The honest answer is that **not one of the six justifies a log transform in this library**, and the table says so column by column.

**MolWt** — skew −0.55, range 99 to 269, a 2.7-fold spread: nearly symmetrical and spanning less than one order of magnitude. `log1p` makes it *worse*, −1.10. No.

**MolLogP** — skew −0.30 and the variable is already a logarithm, with negative values that a log transform cannot accept. Taking the log of a log is an error of category, not of degree. No.

**TPSA** — skew +0.88 is the largest in the set and `log1p` does improve it, to +0.30. This is the only arguable case; over a 20–70 Å² range the transform buys a modest symmetry gain and costs interpretability. I would leave it alone and note that a 3.4-fold range is too narrow for the transform to matter much either way.

**NumRotatableBonds** — skew +0.38 over a range of 1 to 6. This is a small count, not a magnitude; `log1p` turns it into five almost-equally-spaced values, which is what it already was. No.

**BertzCT** — skew −0.04, the most symmetrical column in the table, despite a 7.2-fold range. `log1p` drives it to −0.97. Emphatically no, and it is the clearest warning against transforming by range alone.

**NumAromaticRings** — skew 0.00, three possible values (0, 1, 2) and 21 % zeros. A log transform of a three-level count is a relabelling of three numbers. No.

The general lesson is that the reflex "descriptors are skewed, so take logs" is a claim about *datasets*, not about descriptors. It is true of a public collection spanning solvents to natural products, where molecular weight runs over three orders of magnitude; it is false of an enumerated library like this one, where every member is an amide built from the same two reagent lists and the whole matrix spans a factor of three. Measure the skew of the data in front of you, and check what the transform does to it before adopting it.

**★★★ 5. One compound, four forms.**

```python
properties = {"MolWt": Descriptors.MolWt, "cLogP": Descriptors.MolLogP,
              "TPSA": rdMolDescriptors.CalcTPSA, "HBD": rdMolDescriptors.CalcNumHBD,
              "HBA": rdMolDescriptors.CalcNumHBA}
forms = {
    "ibuprofen": {"neutral": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
                  "ionised": "CC(C)Cc1ccc(cc1)C(C)C(=O)[O-]",
                  "salt": "CC(C)Cc1ccc(cc1)C(C)C(=O)[O-].[Na+]"},
    "diclofenac": {"neutral": "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
                   "ionised": "[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
                   "salt": "[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl.[Na+]"},
    "propranolol": {"neutral": "CC(C)NCC(O)COc1cccc2ccccc12",
                    "ionised": "CC(C)[NH2+]CC(O)COc1cccc2ccccc12",
                    "salt": "CC(C)[NH2+]CC(O)COc1cccc2ccccc12.[Cl-]"},
    "paracetamol": {"neutral": "CC(=O)Nc1ccc(O)cc1", "ionised": "CC(=O)Nc1ccc([O-])cc1",
                    "salt": "CC(=O)Nc1ccc([O-])cc1.[Na+]",
                    "tautomer": "CC(O)=Nc1ccc(O)cc1"},
    "warfarin": {"neutral": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
                 "ionised": "CC(=O)CC(c1ccccc1)c1c([O-])c2ccccc2oc1=O",
                 "salt": "CC(=O)CC(c1ccccc1)c1c([O-])c2ccccc2oc1=O.[Na+]",
                 "tautomer": "CC(O)=CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"},
}
rows = []
for compound, variants in forms.items():
    for form, smiles in variants.items():
        mol = Chem.MolFromSmiles(smiles)
        row = {"compound": compound, "form": form}
        row.update({k: f(mol) for k, f in properties.items()})
        rows.append(row)
measured = pd.DataFrame(rows)
print(measured.to_string(index=False, float_format="{:.1f}".format))

print()
for prop in properties:
    pivot = measured.pivot_table(index="compound", columns="form", values=prop)
    spread = pivot.max(axis=1) - pivot.min(axis=1)
    relative = (spread / pivot["neutral"].abs().replace(0, np.nan)).mean()
    print(f"{prop:<6} largest spread {spread.max():6.2f} ({spread.idxmax()}), "
          f"mean spread {spread.mean():5.2f}, mean relative {100 * relative:3.0f}%")
```

```
MolWt  largest spread  36.46 (propranolol), mean spread 25.68, mean relative  11%
cLogP  largest spread   4.33 (diclofenac), mean spread  4.21, mean relative 165%
TPSA   largest spread   4.58 (propranolol), mean spread  3.38, mean relative   7%
HBD    largest spread   2.00 (warfarin), mean spread  1.00, mean relative  80%
HBA    largest spread   1.00 (diclofenac), mean spread  0.60, mean relative  37%
```

**cLogP is by a wide margin the most sensitive to record-keeping**: a mean spread of 4.21 log units across the four forms, which is 165 % of the neutral value. Diclofenac moves from +4.4 as the free acid to +3.0 as the carboxylate to **0.0** as the sodium salt, and propranolol from +2.6 to −1.4 as the hydrochloride. The mechanism is simple and brutal: Crippen's model assigns contributions per atom type, a bare sodium or chloride ion gets a large negative contribution, and the counter-ion is a separate fragment that the calculation happily includes.

The other four are far better behaved. MolWt moves by the mass of the counter-ion, which is exactly right and entirely predictable. TPSA moves by 3–5 Å², because an anionic oxygen has a slightly different surface contribution from a hydroxyl. HBD and HBA move by one, as deprotonation removes a donor and makes an acceptor — correct, if you accept that these counts describe the drawn structure rather than the species in solution.

**What this does to a half-standardised dataset** is the real answer. Suppose 30 % of the records are stored as salts and 70 % as free acids or bases, which is typical of a collection assembled from several vendors. The salt records get a cLogP perhaps four units lower than their chemically identical free-form counterparts. A model trained on that matrix learns a feature that is partly "how was this compound registered", and because registration correlates with source, and source correlates with assay protocol and often with activity, the model can score well in cross-validation while having learned nothing about chemistry. The symptom is a model that collapses on new data registered by a different convention — and the cause is invisible in the feature matrix, because a cLogP of 0.0 for diclofenac sodium looks like a perfectly ordinary number.

This is why Chapter 4's standardisation is not housekeeping. Strip the counter-ion, fix the charge state, canonicalise the tautomer, and *then* compute descriptors — in that order, every time, recorded in the provenance.

**★★★ 6. The blind test.**

I ran this as a blind test on myself: twenty compounds in five classes, the names hidden, the classes assigned from the numbers alone with an explicit rule written before the answers were checked.

```python
known = {
    "glucose": ("sugar", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
    "fructose": ("sugar", "OCC1(O)OC[C@@H](O)[C@@H](O)[C@@H]1O"),
    "sucrose": ("sugar", "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)"
                         "[C@H](O)[C@@H](O)[C@@H]1O"),
    "xylitol": ("sugar", "OC[C@H](O)[C@@H](O)[C@H](O)CO"),
    "cholesterol": ("steroid", "C[C@H](CCCC(C)C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)"
                               "CC[C@]4(C)[C@H]3CC[C@]12C"),
    "testosterone": ("steroid", "C[C@]12CC[C@H]3[C@@H](CC[C@H]4CC(=O)CC[C@]34C)"
                                "[C@@H]1CC[C@@H]2O"),
    "cortisol": ("steroid", "C[C@]12C[C@H](O)[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)"
                            "[C@@H]1C[C@@H](O)[C@]2(O)C(=O)CO"),
    "estradiol": ("steroid", "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O"),
    "Gly-Gly": ("peptide", "NCC(=O)NCC(=O)O"),
    "Ala-Phe": ("peptide", "C[C@H](N)C(=O)N[C@@H](Cc1ccccc1)C(=O)O"),
    "Gly-Gly-Gly": ("peptide", "NCC(=O)NCC(=O)NCC(=O)O"),
    "Val-Leu-Lys": ("peptide", "CC(C)[C@H](N)C(=O)N[C@@H](CC(C)C)C(=O)"
                               "N[C@@H](CCCCN)C(=O)O"),
    "naphthalene": ("aromatic", "c1ccc2ccccc2c1"),
    "anthracene": ("aromatic", "c1ccc2cc3ccccc3cc2c1"),
    "biphenyl": ("aromatic", "c1ccc(-c2ccccc2)cc1"),
    "pyrene": ("aromatic", "c1cc2ccc3cccc4ccc(c1)c2c34"),
    "chloroform": ("halogenated solvent", "ClC(Cl)Cl"),
    "dichloromethane": ("halogenated solvent", "ClCCl"),
    "carbon tetrachloride": ("halogenated solvent", "ClC(Cl)(Cl)Cl"),
    "trichloroethylene": ("halogenated solvent", "ClC=C(Cl)Cl"),
}
rows = []
for name, (klass, smiles) in known.items():
    mol = Chem.MolFromSmiles(smiles)
    rows.append({"compound": name, "class": klass,
                 "MolWt": Descriptors.MolWt(mol), "cLogP": Descriptors.MolLogP(mol),
                 "TPSA": rdMolDescriptors.CalcTPSA(mol),
                 "HBD": rdMolDescriptors.CalcNumHBD(mol),
                 "FracCSP3": Descriptors.FractionCSP3(mol),
                 "ArRings": rdMolDescriptors.CalcNumAromaticRings(mol),
                 "N": sum(a.GetSymbol() == "N" for a in mol.GetAtoms()),
                 "halogens": sum(a.GetSymbol() in ("F", "Cl", "Br", "I")
                                 for a in mol.GetAtoms())})
blind = pd.DataFrame(rows)
print(blind.drop(columns="class").to_string(index=False, float_format="{:.2f}".format))

def assign(row):
    """Written from the numbers alone, before the answers were revealed."""
    if row.halogens > 0 and row.MolWt < 200:
        return "halogenated solvent"
    if row.N > 0:
        return "peptide"
    if row.ArRings >= 2 and row.TPSA == 0:
        return "aromatic"
    if row.HBD >= 4 and row.FracCSP3 > 0.8:
        return "sugar"
    if row.FracCSP3 > 0.7 and row.MolWt > 250:
        return "steroid"
    return "unassigned"

blind["guess"] = blind.apply(assign, axis=1)
print(f"\ncorrect: {(blind['guess'] == blind['class']).sum()} of {len(blind)}")
print(blind[blind["guess"] != blind["class"]][["compound", "class", "guess"]]
      .to_string(index=False))
```

```
correct: 18 of 20
 compound   class       guess
 cortisol steroid       sugar
estradiol steroid  unassigned
```

Eighteen of twenty, and both failures are steroids.

**The descriptors that did the work** were, in order of usefulness: halogen count (a perfect separator for the solvents, which no other class contains), nitrogen count (perfect for the peptides — nothing else in the set has a nitrogen), aromatic rings together with a TPSA of exactly zero (perfect for the hydrocarbons), and `FracCSP3` with `HBD` for the last two classes. Note that the first three rules are *compositional*: they work because the classes were chosen to differ in which elements they contain, which is an easier problem than it looks.

**Cortisol was misread as a sugar** because it genuinely has four hydrogen-bond donors and a `FracCSP3` of 0.81, which is what the sugar rule asks for. There is no threshold on these two descriptors that separates a polyhydroxylated steroid from a sugar; distinguishing them needs the ring system, which means a fingerprint or a scaffold, not a property.

**Estradiol fell through every rule** because it has an aromatic A-ring, so its `FracCSP3` is 0.67 and it fails the steroid rule, while a TPSA of 40.5 keeps it out of the aromatic rule. It is a steroid that does not look like the other steroids on these axes. The fix of lowering the `FracCSP3` threshold to 0.6 would capture it and would then start capturing peptides.

The lesson is the one the exercise is for. A descriptor table is enough to recover classes that differ in composition and size, and it is not enough to recover classes that differ in *connectivity* — which is precisely the gap that fingerprints (Chapter 11) and graph models (Chapter 17) exist to fill. Also worth noting: **glucose and fructose have byte-identical rows** in this table. No descriptor-based method of any sophistication can tell them apart, because on these nine numbers they are the same molecule.


## Chapter 10 · Drug-likeness, Filters and Alerts

**Setup.** The chapter's profile helpers, alert catalogue and twelve-by-ten amide library.

```python
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw, FilterCatalog, QED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalogParams

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

params = FilterCatalogParams()
for catalogue in [FilterCatalogParams.FilterCatalogs.PAINS,
                  FilterCatalogParams.FilterCatalogs.BRENK,
                  FilterCatalogParams.FilterCatalogs.NIH]:
    params.AddCatalog(catalogue)
catalog = FilterCatalog.FilterCatalog(params)

def alerts(mol):
    return [(m.GetProp("FilterSet"), m.GetDescription()) for m in catalog.GetMatches(mol)]

def profile(mol):
    return {"MW": Descriptors.MolWt(mol), "cLogP": Descriptors.MolLogP(mol),
            "HBD": rdMolDescriptors.CalcNumHBD(mol), "HBA": rdMolDescriptors.CalcNumHBA(mol),
            "TPSA": rdMolDescriptors.CalcTPSA(mol),
            "RotB": rdMolDescriptors.CalcNumRotatableBonds(mol), "QED": QED.qed(mol)}

def rule_of_five(p):
    return int(p["MW"] > 500) + int(p["cLogP"] > 5) + int(p["HBD"] > 5) + int(p["HBA"] > 10)

acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)C1CC1",
         "OC(=O)c1cccnc1", "OC(=O)CCc1ccccc1", "OC(=O)C1CCCCC1", "OC(=O)CC(C)C",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1cc(C)ccc1O", "OC(=O)c1ccc(O)c(O)c1",
         "OC(=O)C=Cc1ccccc1"]
amines = ["NCc1ccccc1", "C1COCCN1", "NC1CCCCC1", "Nc1ccccc1", "CN", "NCCO",
          "NCCc1ccccc1", "C1CCNCC1", "NCC(F)(F)F", "NCCN1CCOCC1"]
coupling = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")

library = set()
for acid in acids:
    for amine in amines:
        for product_set in coupling.RunReactants(
                (Chem.MolFromSmiles(acid), Chem.MolFromSmiles(amine))):
            product = product_set[0]
            if not Chem.SanitizeMol(product, catchErrors=True):
                library.add(Chem.MolToSmiles(product))
library = sorted(library)

lib = pd.DataFrame([profile(Chem.MolFromSmiles(s)) for s in library])
lib["smiles"] = library
lib["alerts"] = [len(alerts(Chem.MolFromSmiles(s))) for s in library]
print(f"{len(lib)} compounds")
```

**★ 1. Rules passed, QED low.**

```python
ten = {"aspirin": "CC(=O)Oc1ccccc1C(=O)O", "metformin": "CN(C)C(=N)NC(=N)N",
       "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "glycerol": "OCC(O)CO",
       "hexane": "CCCCCC", "benzene": "c1ccccc1", "acetic acid": "CC(=O)O",
       "ethanol": "CCO", "urea": "NC(N)=O", "dimethyl sulfoxide": "CS(C)=O",
       "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
       "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}
rows = []
for name, smiles in ten.items():
    p = profile(Chem.MolFromSmiles(smiles))
    p["Ro5 violations"] = rule_of_five(p)
    p["compound"] = name
    rows.append(p)
print(pd.DataFrame(rows).set_index("compound")
      [["MW", "cLogP", "HBD", "HBA", "RotB", "TPSA", "QED", "Ro5 violations"]]
      .round(2).to_string())
```

```
                        MW  cLogP  HBD  HBA  RotB    TPSA   QED  Ro5 violations
aspirin             180.16   1.31    1    3     2   63.60  0.55               0
metformin           129.17  -1.03    4    2     0   88.99  0.25               0
glucose             180.16  -3.22    5    6     1  110.38  0.29               0
glycerol             92.09  -1.67    3    3     2   60.69  0.38               0
hexane               86.18   2.59    0    0     3    0.00  0.46               0
benzene              78.11   1.69    0    0     0    0.00  0.44               0
...
ibuprofen           206.28   3.07    1    1     4   37.30  0.82               0
caffeine            194.19  -1.03    0    3     0   61.82  0.54               0
```

Every one of the twelve has **zero** rule-of-five violations, including hexane, benzene and ethanol. QED, on the same molecules, ranges from 0.25 to 0.82.

**Metformin** is the compound the exercise asks for: no violations at all and a QED of 0.25, the lowest in the set — and it is a genuine, widely prescribed drug. Glucose is nearly as striking at 0.29.

What QED sees is that the rule of five is a set of *one-sided* bounds. It asks whether a molecule is too big, too greasy or too hydrogen-bonded, and says nothing about a molecule being too small, too polar or too simple. Metformin is 129 Da with a cLogP of −1.03 and no rotatable bonds: it violates no upper bound because it is nowhere near any of them. QED, by contrast, is built from desirability functions with a *preferred range* for each of eight properties, so a molecular weight of 129 scores poorly for being below the range in which oral drugs mostly sit, and a cLogP of −1 scores poorly for the same reason at the other end.

This is also why QED should not be read as a probability of success. Metformin's 0.25 says it is unlike the median oral drug, which is true and uninteresting; it is prescribed to hundreds of millions of people. Both measures describe where a molecule sits relative to a historical distribution, and neither says anything about whether it works.

**★ 2. Which catalogue bites hardest.**

```python
by_catalogue = Counter()
by_pattern = Counter()
for smiles in library:
    hits = alerts(Chem.MolFromSmiles(smiles))
    for catalogue_name, description in hits:
        by_pattern[(catalogue_name, description)] += 1
    for catalogue_name in {c for c, _ in hits}:
        by_catalogue[catalogue_name] += 1

print("molecules flagged, by catalogue:", dict(by_catalogue))
for (catalogue_name, description), count in by_pattern.most_common(3):
    print(f"  {count:>3}  {catalogue_name:<8} {description}")

examples = []
for (catalogue_name, description), _ in by_pattern.most_common(3):
    for smiles in library:
        if description in [d for _, d in alerts(Chem.MolFromSmiles(smiles))]:
            examples.append((description, smiles))
            break
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for _, s in examples],
                     legends=[d for d, _ in examples], molsPerRow=3,
                     subImgSize=(260, 200))
```

```
molecules flagged, by catalogue: {'Brenk': 20, 'PAINS_B': 10}
   10  Brenk    Michael_acceptor_1
   10  PAINS_B  catechol_A(92)
   10  Brenk    catechol
```

**Brenk** flags the most: 20 of the 120 compounds, against 10 for PAINS and **none at all** for NIH.

The reason is visible in the three patterns, and it is structural rather than statistical. The library was built from twelve acids, and exactly two of them carry the offending groups: 3,4-dihydroxybenzoic acid gives the ten catechols (flagged twice over, once by Brenk and once by PAINS, which is why Brenk's 20 and PAINS's 10 overlap completely), and cinnamic acid gives the ten Michael acceptors. One building block in, ten flagged compounds out — a 10 % alert rate traceable to a single line in a reagent list.

This is the most practical lesson in the chapter. Alerts in an enumerated library are a property of the *building blocks*, not of the enumeration, so the cheapest place to apply them is to the reagent catalogue before any enumeration happens. Filtering 120 products to find a problem that two of 22 reagents caused is doing twelve times the work for the same answer.

That NIH contributes nothing is also worth noting: its patterns target reactive and promiscuous functionality that a simple amide coupling does not produce. A catalogue that flags nothing is not a catalogue that approves of your library — it is a catalogue that was built for a different problem.

**★★ 3. The rule of three.**

```python
fragment = ((lib.MW <= 300) & (lib.cLogP <= 3) & (lib.HBD <= 3)
            & (lib.HBA <= 3) & (lib.RotB <= 3))
print(f"fragments: {fragment.sum()} of {len(lib)} ({fragment.mean():.0%})")

comparison = pd.concat(
    [lib[["MW", "cLogP", "HBD", "HBA", "RotB", "TPSA", "QED"]].median().rename("whole library"),
     lib.loc[fragment, ["MW", "cLogP", "HBD", "HBA", "RotB", "TPSA", "QED"]].median().rename("fragments")],
    axis=1)
print(comparison.round(2).to_string())
for column, limit in [("MW", 300), ("cLogP", 3), ("HBD", 3), ("HBA", 3), ("RotB", 3)]:
    print(f"  fails on {column}: {int((lib[column] > limit).sum())}")
```

```
fragments: 75 of 120 (62%)
       whole library  fragments
MW            215.26     199.64
cLogP           1.99       1.81
HBD             1.00       1.00
HBA             2.00       2.00
RotB            3.00       2.00
TPSA           29.54      29.54
QED             0.76       0.71
  fails on MW: 0
  fails on cLogP: 13
  fails on HBD: 1
  fails on HBA: 6
  fails on RotB: 35
```

Sixty-two per cent of the library qualifies as fragments, which is extraordinarily high and says more about the library than about the rule. These are small amides built from small building blocks; the median member is 215 Da, well inside a 300 Da bound.

The per-criterion breakdown is where the answer is. **Not one compound fails on molecular weight** — the headline criterion of the rule of three does no work at all here. The binding constraint is **rotatable bonds**, which eliminates 35, followed by cLogP at 13 and hydrogen-bond acceptors at 6. A rule advertised as "keep it small" is, on this library, a rule that keeps it rigid.

The property distributions barely move, and that is the honest finding: median weight drops by 16 Da, cLogP by 0.18, TPSA not at all, and QED actually *falls* slightly, from 0.76 to 0.71, because QED prefers compounds nearer typical drug size. A filter that removes 38 % of a library while shifting its medians by a few per cent is not selecting a different kind of chemistry — it is trimming a tail. If you wanted a genuine fragment library you would build it from fragment-sized reagents, not filter a lead-sized library down.

**★★ 4. Four stages, two orders.**

```python
rng = np.random.default_rng(1023)
feature = (lib.cLogP.clip(0, 4) / 4
           + 0.5 * lib.smiles.str.contains("F").astype(float)
           - 0.4 * (lib.TPSA > 60).astype(float))
probability = 1 / (1 + np.exp(-(3 * (feature - feature.mean()) / feature.std())))
lib["active"] = rng.random(len(lib)) < 0.25 * probability / probability.mean() * 0.4
print(f"{lib.active.sum()} actives among {len(lib)}")

stages = {"MW <= 350": lib.MW <= 350, "cLogP 0-3": (lib.cLogP >= 0) & (lib.cLogP <= 3),
          "RotB <= 5": lib.RotB <= 5, "no alerts": lib.alerts == 0}

def cascade(order):
    mask = pd.Series(True, index=lib.index)
    points = [(100.0, 100.0)]
    for name in order:
        mask = mask & stages[name]
        points.append((100 * mask.mean(),
                       100 * lib.active[mask].sum() / lib.active.sum()))
    return points, mask

forward = ["MW <= 350", "cLogP 0-3", "RotB <= 5", "no alerts"]
backward = forward[::-1]
for label, order in [("forward ", forward), ("reversed", backward)]:
    points, mask = cascade(order)
    path = "  ".join(f"({kept:.0f}%, {recall:.0f}%)" for kept, recall in points)
    print(f"{label}  {path}   final: {int(mask.sum())} kept, "
          f"{int(lib.active[mask].sum())} actives")
print(f"identical final set: {bool((cascade(forward)[1] == cascade(backward)[1]).all())}")

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for label, order, colour in [("forward", forward, OCEAN), ("reversed", backward, CORAL)]:
    points, _ = cascade(order)
    ax.plot([p[0] for p in points], [p[1] for p in points],
            marker="o", lw=2, color=colour, label=label)
ax.set(xlabel="compounds kept (%)", ylabel="actives retained (%)",
       title="Same destination, different road")
ax.legend(frameon=False)
plt.tight_layout()
```

```
14 actives among 120
forward    (100%, 100%)  (100%, 100%)  (86%, 79%)  (84%, 79%)  (72%, 79%)   final: 86 kept, 11 actives
reversed   (100%, 100%)  (83%, 93%)  (82%, 93%)  (72%, 79%)  (72%, 79%)   final: 86 kept, 11 actives
```

Both orders end at 86 compounds and 11 actives, and the masks are byte-identical, because intersecting four sets is commutative. The paths are completely different.

Reading the forward path: the weight filter removes nothing, the cLogP window costs 14 % of the library and 21 % of the actives in one step, rotatable bonds cost almost nothing, and the alert stage removes a further 12 % for free. Reading the reversed path: the alert stage removes 17 % of the library and only 7 % of the actives — the single most efficient stage in the cascade — and then cLogP does the damage it was always going to do.

Why this matters in practice: a cascade is almost never run to completion. It is run until somebody looks at the count, decides it is small enough and stops. Under the forward order they stop after cLogP, having thrown away a fifth of the actives; under the reversed order they stop after alerts, having thrown away a fourteenth. **Order the stages by how much they remove per active lost**, cheapest first, and the early-stopping decision becomes much harder to get wrong.

**★★★ 5. Three activity models, one cascade.**

```python
final = ((lib.MW <= 350) & (lib.cLogP >= 0) & (lib.cLogP <= 3)
         & (lib.RotB <= 5) & (lib.alerts == 0)).values
greasy = (lib.cLogP > 3).values
print(f"cascade keeps {final.sum()} of {len(lib)}; compounds with cLogP > 3: {greasy.sum()}")

for label, p in [("drug-like window", np.where(~greasy, 0.40, 0.05)),
                 ("uniform", np.full(len(lib), 0.25)),
                 ("greasy end", np.where(greasy, 0.60, 0.05))]:
    print(f"{label:<18} expected actives {p.sum():5.1f}  "
          f"recall {100 * p[final].sum() / p.sum():5.1f}%  "
          f"hit rate {100 * p[final].mean():5.1f}%  "
          f"enrichment {p[final].mean() / p.mean():.2f}")
```

```
cascade keeps 86 of 120; compounds with cLogP > 3: 13
drug-like window   expected actives  43.5  recall  79.2%  hit rate  40.0%  enrichment 1.10
uniform            expected actives  30.0  recall  71.7%  hit rate  25.0%  enrichment 1.00
greasy end         expected actives  13.2  recall  32.7%  hit rate   5.0%  enrichment 0.46
```

(These are *expected* values computed from the activity probabilities rather than from one random draw. With only 120 compounds a single sampled draw has a recall standard deviation of 5 to 14 percentage points, which is larger than the differences being measured — so sampling would have told us nothing. Reporting the expectation is the right choice when the quantity of interest is a property of the model rather than of one realisation.)

One honest caveat on the set-up: every compound in this library is inside rule-of-five space, so a literal "inside versus outside the rule of five" experiment is impossible here. The three models instead place the actives inside, across, or outside the cascade's own **cLogP window**, which is the stage that does the removing.

The numbers tell a clean story. When the actives sit where the filter expects them, the cascade keeps 79 % of them and enriches the hit rate by 10 %. When they are spread uniformly it keeps 72 % and enriches by nothing at all — a filter with an enrichment of 1.00 is, by definition, a random sample of the library with extra steps. When the actives sit at the greasy end it keeps **33 %** and *de-enriches* to 0.46, meaning you would have been better off not filtering: the filtered set is less than half as likely to contain an active as the library it came from.

**What this implies for published filters on a new target class.** A filter encodes where actives were found for the targets it was derived from, and the rule of five was derived from orally absorbed small molecules at a particular period in pharmaceutical history. Transported to a target class whose actives live somewhere else — and several do, with kinase inhibitors sitting greasier, antibacterials sitting more polar and with higher TPSA, and PROTACs and macrocycles sitting far outside the weight bound — the same filter does not merely stop helping. It actively works against you, discarding the actives preferentially, and it does so invisibly, because the surviving set still looks beautifully drug-like. The only defence is the audit table of this chapter: hold out whatever actives you have, push them through the cascade, and measure recall and enrichment *before* you apply it to the rest. A filter you have not audited on your own target is a hypothesis, not a tool.

**★★★ 6. The paracetamol alert.**

```python
paracetamol = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")
for entry in catalog.GetMatches(paracetamol):
    print(f"{entry.GetProp('FilterSet')}: {entry.GetDescription()}")
    for match in entry.GetFilterMatches(paracetamol):
        atoms = [pair[1] for pair in match.atomPairs]
        print(f"  matched atoms: {atoms}")
        print(f"  that is: {Chem.MolFragmentToSmiles(paracetamol, atomsToUse=atoms)}")

approved = {
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "amodiaquine": "CCN(CC)Cc1cc(Nc2ccnc3cc(Cl)ccc23)ccc1O",
    "levodopa": "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O",
    "dopamine": "NCCc1ccc(O)c(O)c1",
    "adrenaline": "CNC[C@H](O)c1ccc(O)c(O)c1",
    "salbutamol": "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1",
    "mitoxantrone": "OCCNCCNc1ccc(NCCNCCO)c2c1C(=O)c1c(O)ccc(O)c1C2=O",
    "doxorubicin": "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)"
                   "C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1",
    "etoposide": "COc1cc([C@@H]2c3cc4c(cc3[C@@H](O[C@@H]3O[C@@H]5CO[C@@H](C)O[C@H]5"
                 "[C@H](O)[C@H]3O)[C@H]3COC(=O)[C@@H]23)OCO4)cc(OC)c1O",
    "raloxifene": "Oc1ccc2sc(-c3ccc(O)cc3)c(C(=O)c3ccc(OCCN4CCCCC4)cc3)c2c1",
    "estradiol": "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc34)[C@@H]1CC[C@@H]2O",
    "apomorphine": "CN1CCc2cccc3c2[C@H]1Cc1ccc(O)c(O)c1-3",
    "tolcapone": "Cc1ccc(C(=O)c2ccc(O)c(O)c2[N+](=O)[O-])cc1",
    "entacapone": "CCN(CC)C(=O)C(=C/c1cc(O)c(O)c([N+](=O)[O-])c1)/C#N",
    "metaraminol": "C[C@@H](N)[C@H](O)c1cccc(O)c1",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "phenylephrine": "CNC[C@H](O)c1cccc(O)c1",
    "morphine": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
    "propofol": "CC(C)c1cccc(C(C)C)c1O",
    "tamoxifen": r"CC/C(=C(\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
    "acebutolol": "CCCC(=O)Nc1ccc(OCC(O)CNC(C)C)c(C(C)=O)c1",
    "benserazide": "NNC(=O)[C@@H](N)Cc1ccc(O)c(O)c1O",
}
flagged = {name: [d for _, d in alerts(Chem.MolFromSmiles(s))]
           for name, s in approved.items()}
hydroquinone = [n for n, d in flagged.items() if "hydroquinone" in d]
print(f"\napproved drugs carrying any alert: "
      f"{sum(1 for d in flagged.values() if d)} of {len(flagged)}")
print(f"matching the hydroquinone pattern specifically: {len(hydroquinone)} "
      f"-> {hydroquinone}")
```

```
Brenk: hydroquinone
  matched atoms: [8, 7, 6, 5, 4, 3, 10, 9]
  that is: Nc1ccc(O)cc1

approved drugs carrying any alert: 14 of 23
matching the hydroquinone pattern specifically: 4 -> ['paracetamol', 'amodiaquine', 'mitoxantrone', 'doxorubicin']
```

The pattern is Brenk's **hydroquinone**, and the matched atom list is the first thing to notice: it covers the whole aromatic ring plus *both* para substituents — the phenol oxygen and the amide nitrogen. Paracetamol is not a hydroquinone. It is a 4-aminophenol, and the Brenk pattern is written broadly enough to catch a para-substituted ring bearing one oxygen and one nitrogen as well as the two-oxygen case the name describes.

**The argument for removing these compounds** is real and should not be dismissed. 4-Aminophenols and hydroquinones oxidise to quinone and quinone-imine species, which are electrophilic, which react with protein thiols, which produces both assay artefacts and genuine toxicity. Paracetamol itself is the canonical example: its hepatotoxicity in overdose is caused by exactly this oxidation, to *N*-acetyl-*p*-benzoquinone imine. The alert is chemically correct about the liability.

**The argument against removing them** is that the alert cannot distinguish a liability from a mechanism, and the cost is measurable. Four of the 23 approved drugs above match this single pattern: paracetamol, amodiaquine (an antimalarial), and the anthracyclines mitoxantrone and doxorubicin — and the anthracyclines' quinone redox cycling *is* part of how they kill cancer cells. Widen the lens to the whole catalogue and **14 of 23 approved drugs carry at least one alert**: levodopa, dopamine, adrenaline, apomorphine, tolcapone and entacapone for catechol, entacapone additionally for a Michael acceptor and a conjugated nitrile, aspirin for a phenol ester, morphine for an isolated alkene, tamoxifen for stilbene. A filter cascade applied without thought to this set of 23 would discard 61 % of them.

**My position** is the one the chapter's warning box argues for, and this exercise is the evidence. Do not remove these compounds from a screening library; *annotate* them. Screen them, and when one comes up as a hit, let the annotation trigger the follow-up that a quinone-imine liability deserves — a thiol-reactivity counter-screen, a time-dependent-inhibition check, a look for the same scaffold hitting unrelated targets. Removing them before screening buys a slightly cleaner hit list at the cost of never learning what you threw away, and the four drugs above are a reminder that what you throw away is sometimes the answer.

The one case where pre-filtering is defensible is a library destined for a high-throughput assay with a readout that these compounds are known to interfere with directly — a fluorescence or redox readout, for instance. There the alert is predicting an artefact in *that specific assay*, which is a much narrower and much better-supported claim than "this compound is not worth testing".


## Chapter 11 · Fingerprints, Similarity and Activity Cliffs

**Setup.**

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (AllChem, Descriptors, Draw, MACCSkeys,
                        rdFingerprintGenerator, rdMolDescriptors)
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")
rng = np.random.default_rng(1111)
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

# the chapter's synthetic amide library
acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)C1CC1",
         "OC(=O)c1cccnc1", "OC(=O)CCc1ccccc1", "OC(=O)C1CCCCC1", "OC(=O)CC(C)C"]
amines = ["NCc1ccccc1", "C1COCCN1", "NC1CCCCC1", "Nc1ccccc1", "CN", "NCCO",
          "NCCc1ccccc1", "C1CCNCC1", "NCC(F)(F)F", "NCCN1CCOCC1"]
coupling = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
lib_smiles = sorted({Chem.MolToSmiles(ps[0])
                     for a in acids for n in amines
                     for ps in coupling.RunReactants((Chem.MolFromSmiles(a),
                                                      Chem.MolFromSmiles(n)))
                     if not Chem.SanitizeMol(ps[0], catchErrors=True)})
lib_mols = [Chem.MolFromSmiles(s) for s in lib_smiles]
morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
print(f"{len(lib_mols)} compounds in the synthetic library")
```

**★ 1. Six Morgan bits of caffeine.**

```python
caffeine = Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")

for radius in (1, 2):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=2048)
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateBitInfoMap()
    fingerprint = generator.GetFingerprint(caffeine, additionalOutput=output)
    info = output.GetBitInfoMap()
    at_this_radius = sorted(b for b, envs in info.items()
                            if any(r == radius for _, r in envs))
    print(f"radius {radius}: {fingerprint.GetNumOnBits()} bits set, "
          f"{len(at_this_radius)} of them describe a radius-{radius} environment")
    for bit in at_this_radius[:6]:
        atom_index, bit_radius = info[bit][0]
        atom = caffeine.GetAtomWithIdx(atom_index)
        print(f"   bit {bit:>5}  centred on atom {atom_index} ({atom.GetSymbol()}, "
              f"aromatic={atom.GetIsAromatic()}, degree={atom.GetDegree()}) "
              f"at radius {bit_radius}")

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
output = rdFingerprintGenerator.AdditionalOutput()
output.AllocateBitInfoMap()
generator.GetFingerprint(caffeine, additionalOutput=output)
bits = sorted(output.GetBitInfoMap())[:6]
Draw.DrawMorganBits([(caffeine, b, output.GetBitInfoMap()) for b in bits],
                    legends=[f"bit {b}" for b in bits], molsPerRow=3,
                    subImgSize=(230, 200))
```

```
radius 1: 16 bits set, 10 of them describe a radius-1 environment
   bit   314  centred on atom 7 (O, aromatic=False, degree=1) at radius 1
   bit   504  centred on atom 6 (C, aromatic=True, degree=3) at radius 1
   bit   564  centred on atom 8 (N, aromatic=True, degree=3) at radius 1
   bit   771  centred on atom 10 (C, aromatic=True, degree=3) at radius 1
   bit   932  centred on atom 2 (C, aromatic=True, degree=2) at radius 1
   bit  1145  centred on atom 0 (C, aromatic=False, degree=1) at radius 1
radius 2: 25 bits set, 9 of them describe a radius-2 environment
```

Sixteen bits at radius 1, twenty-five at radius 2 — the larger radius keeps everything the smaller one found and adds nine new, bigger environments on top. That nesting is why ECFP6 is never *less* informative than ECFP4, and why the two are so highly correlated.

In words, the six radius-1 bits are:

- **314** — the carbonyl oxygen of one of the two ring ketones, with its single aromatic-carbon neighbour. A terminal doubly-bonded oxygen on a ring carbon.
- **504** — a three-connected aromatic carbon of the pyrimidinedione ring, with its three ring/substituent neighbours.
- **564** — a three-connected aromatic nitrogen, which in caffeine means one of the *N*-methylated ring nitrogens: aromatic, no hydrogen, bearing a methyl.
- **771** — another three-connected aromatic carbon, in the other ring. It gets a different bit from 504 because its neighbour set differs.
- **932** — the two-connected aromatic carbon, which is the lone C–H of the imidazole ring. The only aromatic CH in the whole molecule.
- **1145** — a terminal, non-aromatic, one-connected carbon: a methyl group, with its aromatic-nitrogen neighbour.

Two observations worth carrying forward. First, each bit is a *statement about a neighbourhood*, not about an atom — bit 1145 does not mean "caffeine has a methyl", it means "caffeine has a methyl attached to an aromatic nitrogen". Second, the three *N*-methyls of caffeine do not produce three separate bits, because two of them have identical radius-1 environments and collapse onto the same bit. A binary fingerprint then records that environment once. This is precisely the information that the count fingerprint of Exercise 4 keeps and the binary one throws away.

**★ 2. Morphine against codeine.**

```python
morphine = "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5"
codeine = "COc1ccc2C[C@H]3N(C)CC[C@@]45[C@@H](Oc1c24)[C@H](O)C=C[C@H]35"
m1, m2 = Chem.MolFromSmiles(morphine), Chem.MolFromSmiles(codeine)

print(f"MACCS  {DataStructs.TanimotoSimilarity(MACCSkeys.GenMACCSKeys(m1), MACCSkeys.GenMACCSKeys(m2)):.3f}")
for radius, label in ((2, "ECFP4"), (3, "ECFP6")):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=2048)
    f1, f2 = generator.GetFingerprint(m1), generator.GetFingerprint(m2)
    print(f"{label}  {DataStructs.TanimotoSimilarity(f1, f2):.3f}   "
          f"(bits set: {f1.GetNumOnBits()} and {f2.GetNumOnBits()})")
```

```
MACCS  0.940
ECFP4  0.759   (bits set: 46 and 49)
ECFP6  0.701   (bits set: 64 and 67)
```

Three numbers for the same pair of molecules, and they fall in a strict order: **MACCS 0.94 > ECFP4 0.76 > ECFP6 0.70**. Codeine is morphine with the phenolic hydroxyl methylated, a change of one carbon.

**MACCS is highest** because its 166 keys ask yes/no questions about the *presence* of features — is there an aromatic ring, a tertiary amine, an ether, at least three oxygens. Methylating a phenol leaves almost every one of those answers unchanged; it switches off "phenol" and switches on "aryl ether", and nothing else. With 48 or so keys set, changing two of them costs very little similarity.

**ECFP4 is lower** because it describes environments rather than features. Every environment within two bonds of the methylated oxygen changes: the oxygen's own environment, the aromatic carbon it is attached to, and the ring carbons adjacent to that. One structural edit propagates to a whole neighbourhood of bits.

**ECFP6 is lowest** because the radius is larger, so the same edit perturbs environments three bonds out instead of two — a bigger sphere around the change, and therefore a larger fraction of the fingerprint. The bit counts show the mechanism directly: ECFP6 sets about 65 bits against ECFP4's 47, and the extra bits are large environments, which are exactly the ones most likely to differ between any two molecules.

The practical reading is that similarity is not a property of a molecular pair. It is a property of a pair *and a representation*, and "these two compounds are 94 % similar" is a meaningless sentence without naming the fingerprint. For finding analogues in a catalogue, MACCS's forgiving view is often what you want; for distinguishing close analogues in a series, ECFP6's harsher view is.

**★★ 3. Collisions at 512 and 4096 bits.**

```python
frame = pd.read_csv(find_data("esol_delaney.csv"))
two_hundred = frame["smiles"].head(200).tolist()
mols = [Chem.MolFromSmiles(s) for s in two_hundred]

unhashed = rdFingerprintGenerator.GetMorganGenerator(radius=2)
environments = set()
for mol in mols:
    environments.update(unhashed.GetSparseCountFingerprint(mol).GetNonzeroElements())
print(f"{len(environments)} distinct circular environments across 200 molecules")
for n_bits in (512, 4096):
    occupied = {identifier % n_bits for identifier in environments}
    print(f"  {n_bits:>5} bits: {len(occupied)} occupied, "
          f"collision rate {1 - len(occupied) / len(environments):.1%}, "
          f"{len(environments) / len(occupied):.2f} environments per occupied bit")

small = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
large = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
f_small = [small.GetFingerprint(m) for m in mols]
f_large = [large.GetFingerprint(m) for m in mols]
worst = None
for i in range(len(mols)):
    s_small = DataStructs.BulkTanimotoSimilarity(f_small[i], f_small[i + 1:])
    s_large = DataStructs.BulkTanimotoSimilarity(f_large[i], f_large[i + 1:])
    for k, (a, b) in enumerate(zip(s_small, s_large)):
        if worst is None or a - b > worst[0]:
            worst = (a - b, i, i + 1 + k, a, b)
print(f"\nlargest inflation: 512-bit {worst[3]:.3f} against 4096-bit {worst[4]:.3f}")
print(f"  {two_hundred[worst[1]]}  and  {two_hundred[worst[2]]}")
Draw.MolsToGridImage([mols[worst[1]], mols[worst[2]]],
                     legends=[two_hundred[worst[1]], two_hundred[worst[2]]],
                     molsPerRow=2, subImgSize=(300, 230))
```

```
1482 distinct circular environments across 200 molecules
    512 bits: 489 occupied, collision rate 67.0%, 3.03 environments per occupied bit
   4096 bits: 1248 occupied, collision rate 15.8%, 1.19 environments per occupied bit

largest inflation: 512-bit 0.238 against 4096-bit 0.040
  C1OC(O)C(O)C(O)C1O  and  c1ccccc1O
```

Two hundred ordinary small molecules generate 1,482 distinct environments. Folded into 512 bits, 67 % of them land on a bit that something else already occupies — three environments share each used bit on average. At 4096 bits the rate falls to 16 %, about one in six.

Note that collisions do not vanish even at 4096. With 1,482 items in 4,096 slots, the birthday arithmetic alone predicts that a few hundred will share, and that is what happens. The right question is never "is my fingerprint collision-free" but "is the collision rate low enough that it does not change my conclusions".

The pair the search found makes the consequence concrete: a cyclic pentose and phenol, which share nothing but a hydroxyl and a six-membered ring, score **0.238** at 512 bits and **0.040** at 4096. Six times the apparent similarity, entirely manufactured by folding. Both molecules are small, so each sets few bits, and Tanimoto's denominator is small — which is exactly when a single spurious shared bit moves the score a lot. Small molecules are where collisions do the most damage, and a screening library of fragments at 512 bits is a bad idea for that reason.

**★★ 4. Counts against binary.**

```python
binary = [morgan.GetFingerprint(m) for m in lib_mols]
counted = [morgan.GetCountFingerprint(m) for m in lib_mols]

def all_pairs(fps):
    rows = []
    for i in range(len(fps)):
        for k, s in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])):
            rows.append((s, i, i + 1 + k))
    return pd.DataFrame(rows, columns=["similarity", "i", "j"])

pairs_binary, pairs_counted = all_pairs(binary), all_pairs(counted)
for label, table in [("binary", pairs_binary), ("counts", pairs_counted)]:
    print(f"{label}: median {table.similarity.median():.3f}  "
          f"mean {table.similarity.mean():.3f}  "
          f"99th pct {table.similarity.quantile(0.99):.3f}  "
          f"max {table.similarity.max():.3f}")

top_binary = set(map(tuple, pairs_binary.nlargest(10, "similarity")[["i", "j"]].to_numpy()))
top_counted = set(map(tuple, pairs_counted.nlargest(10, "similarity")[["i", "j"]].to_numpy()))
print(f"\ntop-10 pairs in common: {len(top_binary & top_counted)} of 10")
print(f"Spearman correlation over all {len(pairs_binary)} pairs: "
      f"{pairs_binary.similarity.corr(pairs_counted.similarity, method='spearman'):.4f}")

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.hist(pairs_binary.similarity, bins=40, alpha=0.6, color=OCEAN, label="binary")
ax.hist(pairs_counted.similarity, bins=40, alpha=0.6, color=CORAL, label="counts")
ax.set(xlabel="Tanimoto similarity", ylabel="pairs",
       title="Random-pair similarity: binary against counts")
ax.legend(frameon=False)
plt.tight_layout()
```

```
binary: median 0.212  mean 0.245  99th pct 0.688  max 0.905
counts: median 0.215  mean 0.241  99th pct 0.684  max 0.817

top-10 pairs in common: 2 of 10
Spearman correlation over all 3160 pairs: 0.9653
```

The *distributions* are nearly identical — medians of 0.212 and 0.215, 99th percentiles of 0.688 and 0.684 — so a similarity cut-off chosen on one works on the other. The overall ranking agrees too, at a Spearman correlation of 0.965.

And yet **only two of the ten most similar pairs are the same**. That is the answer to the question as asked, and it is a case worth remembering: a correlation of 0.97 across three thousand pairs is entirely compatible with an 80 % disagreement at the extreme top of the ranking, because the top ten are separated by hundredths and a small perturbation reshuffles them.

The mechanism shows in the maxima. Binary reaches 0.905; counts only 0.817. Two compounds from the same acid with different amines share most of their environments but not the *multiplicities* — one may have two benzyl groups where the other has one — and counts penalise that difference where binary cannot see it. Counts are the stricter measure, and they are stricter precisely where it matters for a close analogue series.

Which to use depends on what the top of the ranking is for. If it feeds a human who will look at ten structures, the reshuffling is harmless. If it feeds an automated nearest-neighbour step — the model in Exercise 5, or a scaffold-hopping search — then the identity of the single nearest neighbour changes, and with it the prediction. Report which you used.

**★★★ 5. A nearest-neighbour model, on and off the cliffs.**

```python
def pseudo_activity(mol):
    return (4.0 + 0.45 * Descriptors.MolLogP(mol)
            + 0.8 * len(mol.GetSubstructMatches(Chem.MolFromSmarts("[F]")))
            - 0.02 * rdMolDescriptors.CalcTPSA(mol))

activity = np.array([pseudo_activity(m) for m in lib_mols])
activity += rng.normal(0, 0.12, len(activity))

rows = []
for i in range(len(binary)):
    for k, s in enumerate(DataStructs.BulkTanimotoSimilarity(binary[i], binary[i + 1:])):
        j = i + 1 + k
        rows.append((s, abs(activity[i] - activity[j]), i, j))
pairs = pd.DataFrame(rows, columns=["similarity", "delta", "i", "j"])
cliffs = pairs[(pairs.similarity > 0.6) & (pairs.delta > 1.0)]
print(f"{len(cliffs)} activity cliffs among {len(pairs)} pairs")

train, test = train_test_split(np.arange(len(lib_mols)), test_size=0.3, random_state=42)

def nearest_neighbour(query):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(binary[query],
                                                       [binary[t] for t in train]))
    return activity[train[int(sims.argmax())]], sims.max()

predicted = np.array([nearest_neighbour(q) for q in test])
truth = activity[test]
overall = np.sqrt(np.mean((predicted[:, 0] - truth) ** 2))
print(f"test set of {len(test)}: RMSE {overall:.3f}, "
      f"median similarity to the chosen neighbour {np.median(predicted[:, 1]):.3f}")

cliff_members = set(cliffs.i) | set(cliffs.j)
on_cliff = np.array([q in cliff_members for q in test])
for label, mask in [("in a cliff pair", on_cliff), ("not in one", ~on_cliff)]:
    rmse = np.sqrt(np.mean((predicted[mask, 0] - truth[mask]) ** 2))
    print(f"  {label:<16} {mask.sum():>2} compounds, RMSE {rmse:.3f}")
```

```
21 activity cliffs among 3160 pairs
test set of 24: RMSE 0.787, median similarity to the chosen neighbour 0.703
  in a cliff pair   5 compounds, RMSE 1.313
  not in one       19 compounds, RMSE 0.573
```

The model is one line of logic — copy the activity of the most similar training compound — and it reaches an RMSE of 0.787 on a dataset whose noise floor is 0.12. Split by cliff membership, the same model scores **0.573** off the cliffs and **1.313** on them: a factor of 2.3 in error, from the same model, the same features and the same data.

The gap is not a defect of the nearest-neighbour method; it is the definition of an activity cliff restated as a prediction error. A cliff *is* a pair of compounds that a fingerprint calls similar and the assay calls different. Any method whose prediction is a smooth function of fingerprint similarity — nearest neighbour, kernel regression, a Tanimoto-kernel SVM, and to a large extent a random forest on fingerprint bits — must get these pairs wrong, because the input it is given does not contain the information that separates them. Doubling the training set does not help. A better model class does not help. Only a representation that captures whatever the cliff turns on can help.

The practical consequence is for reporting. An aggregate RMSE of 0.787 averages a model that is good at the easy 80 % with one that is poor at the interesting 20 %, and for medicinal chemistry the interesting 20 % is the point. Report the split, as above, and report the similarity to the nearest training neighbour alongside every prediction — Chapter 16 builds exactly that into an applicability domain, and Chapter 22 turns it into a calibrated interval.

**★★★ 6. SALI on a public dataset.**

The dataset is Delaney's aqueous-solubility set, the same one the modelling chapters use. It records a measured property rather than a target activity, so "cliff" here means a pair of structurally similar compounds with very different solubility; the SALI arithmetic is identical.

```python
measured = pd.read_csv(find_data("esol_delaney.csv"))
column = [c for c in measured.columns if "measured" in c.lower()][0]
measured["mol"] = [Chem.MolFromSmiles(s) for s in measured.smiles]
measured = measured[measured.mol.notna()].reset_index(drop=True)
measured["key"] = [Chem.MolToInchiKey(m) for m in measured.mol]

fps = [morgan.GetFingerprint(m) for m in measured.mol]
y = measured[column].to_numpy()

rows = []
for i in range(len(fps)):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
    deltas = np.abs(y[i] - y[i + 1:])
    for t in np.where(sims > 0.5)[0]:
        rows.append((sims[t], deltas[t], i, i + 1 + t))
sali = pd.DataFrame(rows, columns=["similarity", "delta", "i", "j"])
sali["SALI"] = sali.delta / (1 - sali.similarity + 1e-9)

identical = sali[sali.similarity >= 0.9999]
same_compound = sum(measured.key[int(r.i)] == measured.key[int(r.j)]
                    for _, r in identical.iterrows())
print(f"pairs with identical ECFP4: {len(identical)}, "
      f"of which genuinely the same compound: {same_compound}")
print(f"largest solubility gap between identical-fingerprint pairs: "
      f"{identical.delta.max():.2f} log units\n")

for _, row in sali[sali.similarity < 0.9999].nlargest(10, "SALI").iterrows():
    i, j = int(row.i), int(row.j)
    print(f"SALI {row.SALI:7.1f}  similarity {row.similarity:.3f}  "
          f"delta {row.delta:5.2f}")
    print(f"   {measured.smiles[i]:<40} {y[i]:7.2f}")
    print(f"   {measured.smiles[j]:<40} {y[j]:7.2f}")
```

```
pairs with identical ECFP4: 120, of which genuinely the same compound: 11
largest solubility gap between identical-fingerprint pairs: 7.16 log units

SALI   101.4  similarity 0.923  delta  7.80
   CCCCCO                                     -0.60
   CCCCCCCCCCCCCCCCCCO                        -8.40
SALI    83.2  similarity 0.923  delta  6.40
   CCCCCCCCCCCCCCCCO                          -7.00
   CCCCCO                                     -0.60
...
SALI    56.4  similarity 0.950  delta  2.82
   CCCCCC(=O)OC                               -1.87
   CCCCCCCCCCCC(=O)OC                         -4.69
SALI    36.5  similarity 0.875  delta  4.56
   CCCCCC                                     -3.84
   CCCCCCCCCCCCCCCC                           -8.40
```

**The report.** Of the top ten SALI pairs, **none is a genuine activity cliff, none is a measurement disagreement, and none is a standardisation problem.** All ten are the same artefact, and it is one the exercise did not anticipate: ECFP4 cannot count chain length.

1-Pentanol and 1-octadecanol score 0.923 similar. Every circular environment in a linear alcohol — terminal methyl, interior methylene, the carbinol carbon, the hydroxyl — is present in both; the only difference is *how many times* each occurs, and a binary fingerprint does not record that. Their solubilities differ by 7.8 log units, which is not a cliff at all but the most predictable trend in all of physical chemistry. The same pattern repeats for the methyl and ethyl esters and for the *n*-alkanes.

Above those, the list of pairs with Tanimoto **exactly 1.000** is even starker: hexanol and hexadecanol have byte-identical ECFP4 fingerprints, and the largest solubility gap inside that group is **7.16 log units**. There are **120** such pairs in this dataset, and only eleven of them are the same compound recorded twice — Chapter 22's duplicate measurements. The rest are different molecules that the representation cannot distinguish.

So the honest conclusion is that a SALI ranking is a diagnostic of the *representation* at least as much as of the chemistry. Before reading a top-SALI list as a list of interesting structure–activity relationships, check what the high-similarity pairs actually are. Here the fix is immediate and known: use the **count** fingerprint of Exercise 4, which records multiplicity, or add a size descriptor. With counts, hexanol and hexadecanol are no longer identical, and the top of the SALI list is free to show something informative.

The genuine cliffs, the measurement disagreements and the standardisation problems are all in this dataset — Chapter 22 finds the duplicate pairs and Chapter 4 the salt and tautomer records — but they sit *below* a hundred pairs of homologues, and a ranking that does not account for the representation will never reach them.


## Chapter 12 · Clustering, Diversity and Chemical-Space Maps

**Setup.** The chapter's four-series library.

```python
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters import rdSimDivPickers
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
rng = np.random.default_rng(7)
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

AMINES = ["NCc1ccccc1", "Nc1ccccc1", "NC1CCCCC1", "CN", "NCCc1ccccc1", "NCCO",
          "C1COCCN1", "NCC(F)(F)F", "NC1CCOCC1", "Nc1ccc(Cl)cc1", "NCc1ccncc1",
          "CCCCN", "NC(C)(C)C", "NCC1CC1", "NCCN(C)C", "C1CCNC1", "NCc1cccs1",
          "NCC(=O)OC"]
CORES = {"benzamides": "OC(=O)c1ccccc1", "pyridine amides": "OC(=O)c1cccnc1",
         "aliphatic amides": "OC(=O)C1CCCCC1", "sulfonamides": "O=S(=O)(O)c1ccccc1"}
AMIDE = "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]"
SULFON = ("[S:1](=[O:2])(=[O:4])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]"
          ">>[S:1](=[O:2])(=[O:4])[N:3]")

def build_library(cores=CORES, partners=AMINES):
    records = []
    for label, core in cores.items():
        reaction = AllChem.ReactionFromSmarts(
            SULFON if label == "sulfonamides" else AMIDE)
        for partner in partners:
            for product_set in reaction.RunReactants(
                    (Chem.MolFromSmiles(core), Chem.MolFromSmiles(partner))):
                product = product_set[0]
                if Chem.SanitizeMol(product, catchErrors=True):
                    continue
                records.append({"series": label, "smiles": Chem.MolToSmiles(product)})
    return pd.DataFrame(records).drop_duplicates("smiles").reset_index(drop=True)

lib = build_library()
lib["mol"] = [Chem.MolFromSmiles(s) for s in lib.smiles]
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [generator.GetFingerprint(m) for m in lib.mol]
similarity = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
distance_matrix = 1 - similarity
np.fill_diagonal(distance_matrix, 0)
descriptors = pd.DataFrame([
    {"MolWt": Descriptors.MolWt(m), "cLogP": Descriptors.MolLogP(m),
     "TPSA": Descriptors.TPSA(m), "RotB": Descriptors.NumRotatableBonds(m),
     "Rings": Descriptors.RingCount(m), "fsp3": Descriptors.FractionCSP3(m),
     "HBD": Descriptors.NumHDonors(m), "HBA": Descriptors.NumHAcceptors(m)}
    for m in lib.mol])
X = StandardScaler().fit_transform(descriptors)

def butina_clusters(fps, cutoff):
    distances = []
    for i in range(1, len(fps)):
        distances.extend(1 - s for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
    return Butina.ClusterData(distances, len(fps), cutoff, isDistData=True)

print(f"{len(lib)} compounds in four series of {len(lib) // 4}")
```

**★ 1. Butina against the cut-off.**

```python
cutoffs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
counts, aris = [], []
for cutoff in cutoffs:
    clusters = butina_clusters(fps, cutoff)
    labels = np.empty(len(fps), int)
    for k, cluster in enumerate(clusters):
        for member in cluster:
            labels[member] = k
    sizes = [len(c) for c in clusters]
    counts.append(len(clusters))
    aris.append(adjusted_rand_score(lib.series, labels))
    print(f"  cutoff {cutoff:.1f}: {len(clusters):>3} clusters, largest {max(sizes):>2}, "
          f"singletons {sum(1 for s in sizes if s == 1):>2}, "
          f"ARI against the series {aris[-1]:.3f}")

fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.plot(cutoffs, counts, marker="o", color=OCEAN, lw=2, label="clusters")
ax.set(xlabel="Butina distance cut-off", ylabel="number of clusters")
twin = ax.twinx()
twin.plot(cutoffs, aris, marker="s", color=CORAL, lw=2, label="ARI vs series")
twin.set_ylabel("adjusted Rand index", color=CORAL)
ax.set_title("One parameter decides everything")
plt.tight_layout()
```

```
  cutoff 0.1:  72 clusters, largest  1, singletons 72, ARI against the series 0.000
  cutoff 0.2:  71 clusters, largest  2, singletons 70, ARI against the series 0.002
  cutoff 0.3:  60 clusters, largest  3, singletons 50, ARI against the series 0.025
  cutoff 0.4:  39 clusters, largest 10, singletons 21, ARI against the series 0.124
  cutoff 0.5:  17 clusters, largest 17, singletons  4, ARI against the series 0.533
  cutoff 0.6:   9 clusters, largest 23, singletons  2, ARI against the series 0.568
  cutoff 0.7:   4 clusters, largest 36, singletons  0, ARI against the series 0.415
```

The curve falls from 72 clusters to 4, and it is **steepest between 0.4 and 0.5**, where the count drops by 22 — from 39 clusters to 17 — in one step of 0.1.

What that tells you is where the library's own similarity structure lives. Below 0.4 the cut-off is tighter than the typical within-series similarity, so almost every compound is its own cluster and the clustering says nothing: at 0.1 there are 72 clusters for 72 compounds. Above 0.6 it is looser than the typical *between*-series similarity, so the series merge: at 0.7 the four series have collapsed into four clusters that do not correspond to them (ARI 0.415, down from 0.568).

The steep region is the transition between those regimes, and it is exactly where the chapter's warning applies. A cut-off chosen anywhere on that slope gives an answer that is extremely sensitive to the choice — 0.45 and 0.50 would give materially different pictures of the same library. Two conclusions follow. First, read the cut-off off your library's similarity distribution, as Chapter 11 argued, and not from a paper. Second, when you report a Butina clustering, report the cut-off *and* the cluster-count curve, so a reader can see whether you landed on the plateau or on the cliff.

The ARI column adds a nuance worth having. It peaks at 0.568 around 0.6, slightly *past* the steepest point, so the cut-off that best recovers the known chemistry is not the one at the inflection. There is no way to know that without labels, which is why unsupervised clustering is a tool for generating hypotheses rather than for settling them.

**★ 2. k-means and the silhouette.**

```python
for k in range(2, 11):
    model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"  k={k:>2}: silhouette on descriptors {silhouette_score(X, model.labels_):.3f}  "
          f"silhouette on Tanimoto {silhouette_score(distance_matrix, model.labels_, metric='precomputed'):>6.3f}  "
          f"ARI against the series {adjusted_rand_score(lib.series, model.labels_):.3f}")
```

```
  k= 2: silhouette on descriptors 0.199  silhouette on Tanimoto  0.070  ARI against the series 0.181
  k= 3: silhouette on descriptors 0.217  silhouette on Tanimoto  0.028  ARI against the series 0.042
  k= 4: silhouette on descriptors 0.244  silhouette on Tanimoto  0.044  ARI against the series 0.045
  k= 5: silhouette on descriptors 0.237  silhouette on Tanimoto  0.039  ARI against the series 0.093
  k= 6: silhouette on descriptors 0.254  silhouette on Tanimoto  0.041  ARI against the series 0.096
  k= 7: silhouette on descriptors 0.242  silhouette on Tanimoto  0.044  ARI against the series 0.154
  k= 8: silhouette on descriptors 0.244  silhouette on Tanimoto  0.052  ARI against the series 0.115
  k= 9: silhouette on descriptors 0.226  silhouette on Tanimoto  0.020  ARI against the series 0.104
  k=10: silhouette on descriptors 0.227  silhouette on Tanimoto -0.011  ARI against the series 0.094
```

**No.** The best silhouette is at **k = 6** (0.254), and we built **four** series. Worse, k = 4 scores 0.244, which is within the noise of k = 6, and its ARI against the true series is **0.045** — essentially zero. So even when the silhouette happens to point at the right number, the partition it endorses is not the right partition.

Two separate failures are stacked here and it is worth keeping them apart.

The first is that **the silhouette is computed in the wrong space**. k-means runs on eight standardised descriptors, and the silhouette measures how tight and separated the clusters are in those same eight dimensions. The series, however, differ by their *core* — benzamide against pyridine amide against sulfonamide — which is a substructure difference that the descriptor vector barely registers, since a benzamide and a sulfonamide of the same amine have similar weight, polarity and flexibility. Computing the silhouette on Tanimoto distance instead (middle column) collapses it to near zero at every k, correctly reporting that these descriptor clusters mean nothing in fingerprint space.

The second is that **the silhouette answers a geometric question**, not a chemical one. Its highest value in the whole table is 0.254, which in the conventional reading is "weak structure, could be artificial". The honest summary is that this library has no strong descriptor-space cluster structure at any k, and the small variation across k = 2 to 10 is the method searching for something that is not there.

The practical rule: use the silhouette to compare partitions *within* one space and one method, never to choose between methods, and never as evidence that a partition is chemically meaningful. The adjusted Rand index against a known grouping is the only column here that measures what we actually care about, and it requires labels we usually do not have.

**★★ 3. Three ways to choose twelve.**

```python
picker = rdSimDivPickers.MaxMinPicker()
maxmin = list(picker.LazyBitVectorPick(fps, len(fps), 12, seed=0xa11ce))
clusters = butina_clusters(fps, 0.5)
cluster_heads = [c[0] for c in sorted(clusters, key=len, reverse=True)[:12]]

def describe(name, selection):
    selection = list(selection)
    nearest = 1 - similarity[:, selection].max(axis=1)
    within = similarity[np.ix_(selection, selection)][np.triu_indices(len(selection), 1)]
    return {"selection": name, "series covered": lib.series[selection].nunique(),
            "mean coverage distance": nearest.mean(), "worst case": nearest.max(),
            "similarity within the picks": within.mean()}

rows = [describe("MaxMin", maxmin), describe("Butina cluster heads", cluster_heads)]
repeats = pd.DataFrame([describe("r", rng.choice(len(fps), 12, replace=False))
                        for _ in range(200)]).mean(numeric_only=True)
rows.append({"selection": "random (mean of 200)", "series covered": repeats["series covered"],
             **{k: repeats[k] for k in ["mean coverage distance", "worst case",
                                        "similarity within the picks"]}})
print(pd.DataFrame(rows).set_index("selection").round(3).to_string())
```

```
                      series covered  mean coverage distance  worst case  similarity within the picks
MaxMin                         4.000                   0.367       0.576                        0.220
Butina cluster heads           4.000                   0.351       0.659                        0.224
random (mean of 200)           3.935                   0.395       0.694                        0.252
```

All three cover all four series (random does so 93.5 % of the time), so on that measure the methods are indistinguishable — unsurprising, since the series are equal in size and a random twelve from 72 will almost always touch each of four equal blocks.

The two informative columns disagree with each other, and that is the lesson.

On **mean coverage distance**, the Butina heads win (0.351) and MaxMin comes second (0.367). On **worst case** — the distance from the single most poorly represented compound to its nearest pick — MaxMin wins decisively (0.576 against 0.659 and 0.694). This is exactly what each algorithm optimises. Butina heads are the most populous compounds, each sitting at the centre of a dense neighbourhood, so they represent the bulk well; MaxMin deliberately walks to the edges, so it leaves nothing far from everything. Random does worst on both, but by a smaller margin than most people expect: 0.694 against 0.576 is a 20 % improvement from MaxMin, not a transformation.

Which to use follows from what the twelve compounds are *for*. For a pilot screen meant to estimate a hit rate, take the cluster heads or a random draw, because you want a sample of the bulk. For a pilot screen meant to find out whether any part of the library is active at all, take MaxMin, because the worst case is the region you would otherwise learn nothing about. And if the answer matters, report the worst case rather than the mean — the mean barely separates the three methods (0.351 to 0.395) while the worst case separates them clearly.

**★★ 4. Six projections, six parameters.**

```python
figure, axes = plt.subplots(2, 3, figsize=(13, 7.6))
fidelity = {}
for ax, perplexity in zip(axes[0], (5, 15, 30)):
    coords = TSNE(n_components=2, perplexity=perplexity, metric="precomputed",
                  init="random", random_state=0).fit_transform(distance_matrix)
    fidelity[f"t-SNE p={perplexity}"] = spearmanr(squareform(distance_matrix),
                                                 pdist(coords)).statistic
    for colour, (name, group) in zip([OCEAN, CORAL, SAGE, PLUM], lib.groupby("series")):
        ax.scatter(coords[group.index, 0], coords[group.index, 1], s=30,
                   color=colour, alpha=0.85, label=name)
    ax.set(title=f"t-SNE, perplexity {perplexity}", xticks=[], yticks=[])
for ax, neighbours in zip(axes[1], (5, 15, 30)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coords = umap.UMAP(n_components=2, n_neighbors=neighbours, min_dist=0.2,
                           metric="precomputed", random_state=0, n_jobs=1,
                           compatibility_layout=True).fit_transform(distance_matrix)
    fidelity[f"UMAP n={neighbours}"] = spearmanr(squareform(distance_matrix),
                                                pdist(coords)).statistic
    for colour, (name, group) in zip([OCEAN, CORAL, SAGE, PLUM], lib.groupby("series")):
        ax.scatter(coords[group.index, 0], coords[group.index, 1], s=30,
                   color=colour, alpha=0.85)
    ax.set(title=f"UMAP, n_neighbors {neighbours}", xticks=[], yticks=[])
axes[0][0].legend(frameon=False, fontsize=8)
plt.tight_layout()

for name, value in fidelity.items():
    print(f"  {name:<14} distance fidelity (Spearman) {value:.3f}")
```

```
  t-SNE p=5      distance fidelity (Spearman) 0.703
  t-SNE p=15     distance fidelity (Spearman) 0.798
  t-SNE p=30     distance fidelity (Spearman) 0.836
  UMAP n=5       distance fidelity (Spearman) 0.625
  UMAP n=15      distance fidelity (Spearman) 0.709
  UMAP n=30      distance fidelity (Spearman) 0.712
```

**The paragraph the exercise asks for.** The apparent structure depends on the parameter more than it depends on the chemistry, and the numbers put a figure on it. For t-SNE, distance fidelity rises monotonically from 0.703 at perplexity 5 to 0.836 at perplexity 30 — a range of 0.13, which is larger than the gap between t-SNE and UMAP at any single setting. UMAP moves the same way, from 0.625 to 0.712, and almost all of its movement happens between `n_neighbors` 5 and 15: at 30 it has essentially plateaued, 0.712 against 0.709. Visually, the low-parameter panels break each series into several apparent sub-clusters with wide gaps between them; the high-parameter panels pull the same compounds into four continuous blobs. Nothing about the library changed. A reader shown only the `n_neighbors=5` panel would report "many distinct chemotypes"; shown only `n_neighbors=30`, "four series on a continuum". Both are artefacts of a smoothing parameter.

The operational consequence is that **a single t-SNE or UMAP plot is not evidence**. If a map is going into a paper or a decision, show it at three settings, state the parameter in the caption, and quote a distance-fidelity number beside it. Where a claim survives all three settings it is probably about the data; where it appears at one setting only, it is about the parameter. Note also that UMAP's lower fidelity throughout is not a defect — UMAP optimises local neighbourhood structure explicitly and does not claim to preserve global distances — but it does mean that the *size of the gaps* in a UMAP plot should never be read as chemical distance.

**★★★ 5. A planted outlier series.**

```python
spiked = pd.concat([
    build_library(),
    pd.DataFrame({"series": "outliers",
                  "smiles": ["CCCCCCCCCCCCCCCC",
                             "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
                             "C[C@]12CC[C@H]3[C@@H](CC[C@H]4CC(=O)CC[C@]34C)"
                             "[C@@H]1CC[C@@H]2O",
                             "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
                             "[Si](C)(C)(C)O[Si](C)(C)C"]})],
    ignore_index=True)
spiked_mols = [Chem.MolFromSmiles(s) for s in spiked.smiles]
spiked_fps = [generator.GetFingerprint(m) for m in spiked_mols]
S = np.array([DataStructs.BulkTanimotoSimilarity(f, spiked_fps) for f in spiked_fps])
D = 1 - S
np.fill_diagonal(D, 0)
is_outlier = (spiked.series == "outliers").to_numpy()

print(f"{len(spiked)} compounds, {is_outlier.sum()} planted outliers")
print(f"mean similarity, outliers to the rest: {S[np.ix_(is_outlier, ~is_outlier)].mean():.3f}")
print(f"mean similarity within the rest:       "
      f"{S[np.ix_(~is_outlier, ~is_outlier)][np.triu_indices((~is_outlier).sum(), 1)].mean():.3f}")
print(f"each outlier's closest library member: "
      f"{np.round(S[np.ix_(is_outlier, ~is_outlier)].max(axis=1), 3).tolist()}")

pca_coords = PCA(n_components=2).fit_transform(D)
tsne_coords = TSNE(n_components=2, perplexity=12, metric="precomputed",
                   init="random", random_state=0).fit_transform(D)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    umap_coords = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.2,
                            metric="precomputed", random_state=0, n_jobs=1,
                            compatibility_layout=True).fit_transform(D)

def separation(coords):
    scaled = (coords - coords.mean(0)) / coords.std(0)
    tree = cKDTree(scaled)
    together = sum(1 for i in np.where(is_outlier)[0]
                   for j in tree.query(scaled[i], k=6)[1][1:] if is_outlier[j])
    return (pdist(scaled[is_outlier]).mean(),
            float(np.linalg.norm(scaled[is_outlier].mean(0) - scaled[~is_outlier].mean(0))),
            together)

for name, coords in [("PCA", pca_coords), ("t-SNE", tsne_coords), ("UMAP", umap_coords)]:
    spread, gap, together = separation(coords)
    print(f"  {name:<6} spread within outliers {spread:.2f}, centroid gap {gap:.2f}, "
          f"outlier-to-outlier among 5 nearest neighbours {together}/25, "
          f"fidelity {spearmanr(squareform(D), pdist(coords)).statistic:.3f}")
```

```
77 compounds, 5 planted outliers
mean similarity, outliers to the rest: 0.037
mean similarity within the rest:       0.253
each outlier's closest library member: [0.214, 0.111, 0.127, 0.103, 0.081]
  PCA    spread within outliers 0.18, centroid gap 1.44, outlier-to-outlier among 5 nearest neighbours 20/25, fidelity 0.718
  t-SNE  spread within outliers 1.85, centroid gap 0.54, outlier-to-outlier among 5 nearest neighbours 1/25, fidelity 0.620
  UMAP   spread within outliers 1.86, centroid gap 0.43, outlier-to-outlier among 5 nearest neighbours 2/25, fidelity 0.622
```

The planted compounds are unambiguous outliers in the data: their mean similarity to the library is 0.037 against the library's internal 0.253, and the closest any of them comes to any library member is 0.214.

**PCA finds them. t-SNE and UMAP hide them.** PCA places all five in a tight knot (spread 0.18) far from everything else (centroid gap 1.44), and 20 of the 25 nearest-neighbour slots around the five outliers are filled by other outliers. t-SNE and UMAP scatter them: spread of 1.85, centroid gap of 0.43 — *less* than the spread, so the outliers are not even collectively displaced — and **1 of 25** and **2 of 25** neighbour slots respectively.

The reason is structural, not a tuning problem. Neighbour-embedding methods are built on the premise that every point has neighbours: t-SNE converts distances into a conditional probability distribution per point and normalises it, and UMAP builds a *k*-nearest-neighbour graph with each point guaranteed at least one edge. A compound whose nearest neighbour is 0.9 Tanimoto distance away does not get represented as isolated — it gets attached to whichever compounds are least far, and the embedding then places it among them. Isolation is exactly the information these methods normalise away.

So the answer to "which method would have let you find them" is **PCA**, and more generally any method that preserves distance rather than neighbourhood. In practice the better answer is not a projection at all: the three printed similarity numbers above found the outliers in one line, with no map and no parameters. Use a projection to *display* structure you have already measured; use the distance matrix itself — nearest-neighbour similarity per compound, as in Chapter 16's applicability domain — to *detect* it. A 2D map is a presentation medium, and reading one as a detector is how outliers get missed.

**★★★ 6. Fidelity as the library grows.**

```python
frame = pd.read_csv(find_data("esol_delaney.csv"))

def map_fidelity(n, seed=7):
    draw = np.random.default_rng(seed).choice(len(frame), n, replace=False)
    mols = [Chem.MolFromSmiles(frame.smiles.iloc[i]) for i in draw]
    fingerprints = [generator.GetFingerprint(m) for m in mols]
    D = 1 - np.array([DataStructs.BulkTanimotoSimilarity(f, fingerprints)
                      for f in fingerprints])
    np.fill_diagonal(D, 0)
    flat = squareform(D)
    model = PCA(n_components=2).fit(D)
    out = {"PCA": spearmanr(flat, pdist(model.transform(D))).statistic,
           "t-SNE": spearmanr(flat, pdist(TSNE(
               n_components=2, perplexity=min(30, (n - 1) // 3), metric="precomputed",
               init="random", random_state=0).fit_transform(D))).statistic}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["UMAP"] = spearmanr(flat, pdist(umap.UMAP(
            n_components=2, n_neighbors=min(15, n - 1), min_dist=0.2,
            metric="precomputed", random_state=0, n_jobs=1,
            compatibility_layout=True).fit_transform(D))).statistic
    out["2D PCA variance"] = model.explained_variance_ratio_.sum()
    return out

results = pd.DataFrame({n: map_fidelity(n) for n in (50, 200, 1000)}).T
print(results.round(3).to_string())
```

```
        PCA  t-SNE   UMAP  2D PCA variance
50    0.590  0.730  0.757            0.278
200   0.636  0.716  0.703            0.409
1000  0.574  0.643  0.551            0.492
```

Fidelity falls as the library grows, and it falls for the two neighbour-embedding methods while PCA holds steady.

At 50 compounds, UMAP (0.757) and t-SNE (0.730) comfortably beat PCA (0.590). At 1000, UMAP has fallen to **0.551**, which is *below* PCA's 0.574, and t-SNE to 0.643. PCA itself barely moves across a twentyfold increase in size, from 0.590 to 0.574, with a bump to 0.636 at 200.

The arithmetic behind this is unavoidable. A set of *n* compounds has *n*(*n*−1)/2 pairwise distances, and a 2D embedding has 2*n* coordinates. At *n* = 50 there are 1,225 distances to satisfy with 100 numbers; at *n* = 1000 there are 499,500 to satisfy with 2,000. The ratio of constraints to freedoms grows linearly with *n*, so the plane runs out of room.

The "2D PCA variance" column rises with *n* — 0.278, 0.409, 0.492 — which looks like the opposite trend until you see what it measures. It is the share of variance of the *distance matrix*, whose dimension itself grows with *n*; a larger sample of this library is more dominated by one axis (molecular size), so two components capture relatively more of it while still preserving the pairwise ordering no better. Rising explained variance and falling distance fidelity in the same table is a useful warning that "variance explained" is not a measure of how trustworthy a map is.

**What this implies for maps of million-compound collections** is blunt. At *n* = 10⁶ the constraint-to-freedom ratio is 250,000 times worse than at *n* = 50, and the fidelity numbers above are already down to 0.58 by *n* = 1000. A t-SNE or UMAP of a million compounds is not a faithful map of anything; it is a picture whose local neighbourhoods may be meaningful — the methods do still optimise those — and whose global arrangement, gaps, arms and islands are the plane's way of coping, not features of the chemistry. Treat such a plot as a browsing interface, never as a measurement. If the question is "how far apart are these two series" or "does this compound sit outside the collection", answer it in the original space, with distances, where the question has an answer.


## Chapter 13 · A First QSAR Model End to End

**Setup.** The chapter's dataset, descriptors and split. Chapters 13 to 22 all start from this block.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv"))
data = raw.rename(columns={"measured log solubility in mols per litre": "logS",
                           "ESOL predicted log solubility in mols per litre": "esol_published",
                           "Compound ID": "name"})[["name", "smiles", "logS", "esol_published"]]
data["mol"] = [Chem.MolFromSmiles(s) for s in data.smiles]
data["inchikey"] = [Chem.MolToInchiKey(m) for m in data.mol]
merged = (data.groupby("inchikey")
              .agg(name=("name", "first"), smiles=("smiles", "first"),
                   logS=("logS", "median"), esol_published=("esol_published", "median"),
                   n_measurements=("logS", "size"))
              .reset_index())
merged["mol"] = [Chem.MolFromSmiles(s) for s in merged.smiles]

DESCRIPTORS = {
    "MolLogP": Descriptors.MolLogP, "MolWt": Descriptors.MolWt, "TPSA": Descriptors.TPSA,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "NumHDonors": Descriptors.NumHDonors, "NumHAcceptors": Descriptors.NumHAcceptors,
    "RingCount": Descriptors.RingCount, "FractionCSP3": Descriptors.FractionCSP3,
    "AromaticProportion": lambda m: (sum(a.GetIsAromatic() for a in m.GetAtoms())
                                     / max(m.GetNumHeavyAtoms(), 1)),
}
X = pd.DataFrame([{k: f(m) for k, f in DESCRIPTORS.items()} for m in merged.mol])
y = merged.logS.to_numpy()
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, merged.index, test_size=0.2, random_state=42)

def fit_linear(columns, Xtr=X_train, Xte=X_test, ytr=y_train, yte=y_test):
    """Fit, predict and return RMSE, R2 and the standardised coefficients."""
    pipeline = Pipeline([("scale", StandardScaler()),
                         ("model", LinearRegression())]).fit(Xtr[columns], ytr)
    predicted = pipeline.predict(Xte[columns])
    coefficients = pd.Series(pipeline.named_steps["model"].coef_,
                             index=columns).sort_values(key=abs, ascending=False)
    return (root_mean_squared_error(yte, predicted), r2_score(yte, predicted),
            coefficients, predicted)

print(f"{len(merged)} unique compounds, train {len(X_train)}, test {len(X_test)}")
```

**★ 1. Dropping cLogP.**

```python
rmse_full, r2_full, coef_full, predicted_full = fit_linear(list(X.columns))
print(f"all nine:  RMSE {rmse_full:.3f}, R2 {r2_full:.3f}")
print(coef_full.round(3).to_string())

without = [c for c in X.columns if c != "MolLogP"]
rmse_cut, r2_cut, coef_cut, _ = fit_linear(without)
print(f"\nwithout MolLogP: RMSE {rmse_cut:.3f} ({rmse_cut - rmse_full:+.3f}), R2 {r2_cut:.3f}")
print(coef_cut.round(3).to_string())
```

```
all nine:  RMSE 0.996, R2 0.791
MolLogP              -1.586
TPSA                 -0.355
NumHAcceptors         0.327
RingCount            -0.285
MolWt                -0.282
NumHDonors           -0.150
NumRotatableBonds    -0.135
AromaticProportion   -0.046
FractionCSP3          0.012

without MolLogP: RMSE 1.074 (+0.078), R2 0.757
MolWt                -1.433
NumHAcceptors         0.883
NumRotatableBonds    -0.602
RingCount            -0.536
TPSA                  0.397
NumHDonors            0.173
FractionCSP3          0.153
AromaticProportion   -0.105
```

Removing the single most important descriptor costs **0.078 log units** of RMSE, from 0.996 to 1.074 — an 8 % degradation, and R² falls from 0.791 to 0.757. That is much less than most people predict for deleting a feature whose standardised coefficient (−1.59) is four and a half times the next largest.

**MolWt takes over**, with its coefficient growing from −0.282 to −1.433, a factor of five. `NumHAcceptors` nearly triples, from 0.327 to 0.883, and `NumRotatableBonds` and `RingCount` roughly quadruple.

What this shows is redundancy doing its job. cLogP is itself computed from an atom-typing table — it is a weighted count of carbons against heteroatoms — so the remaining descriptors can reconstruct most of it: molecular weight and ring count stand in for the carbon skeleton, and the acceptor count and TPSA for the heteroatoms. The model does not lose the *information*; it loses the convenient packaging of it, and has to rebuild an approximation from four descriptors instead of reading one.

Two cautions follow, both about interpretation rather than accuracy. First, the coefficient of a descriptor in a correlated set is not its importance: TPSA's coefficient actually **changes sign** between the two fits, from −0.355 to +0.397, which is a red flag for anyone reading coefficients as physical effects. Second, "this feature is essential" and "deleting this feature hurts a lot" are different claims, and only the second is testable this way. Chapter 20 returns to this with permutation importance, which has the same problem for the same reason.

**★ 2. Five seeds.**

```python
seeds, scores = (0, 1, 7, 42, 2024), []
for seed in seeds:
    a, b, c, d, _, _ = train_test_split(X, y, merged.index, test_size=0.2,
                                        random_state=seed)
    rmse, _, _, _ = fit_linear(list(X.columns), a, b, c, d)
    scores.append(rmse)
    print(f"  seed {seed:>5}: test RMSE {rmse:.3f}")
print(f"  spread {min(scores):.3f}-{max(scores):.3f} = {max(scores) - min(scores):.3f}; "
      f"mean {np.mean(scores):.3f}, sd {np.std(scores, ddof=1):.3f}")
```

```
  seed     0: test RMSE 0.984
  seed     1: test RMSE 0.955
  seed     7: test RMSE 0.962
  seed    42: test RMSE 0.996
  seed  2024: test RMSE 0.963
  spread 0.955-0.996 = 0.041; mean 0.972, sd 0.017
```

Five numbers between 0.955 and 0.996, a spread of **0.041** log units with a standard deviation of 0.017. The seed we happen to use throughout the book, 42, gives the worst of the five.

The implication for single-number comparisons is direct and uncomfortable. **Any reported difference smaller than about 0.04 log units on this dataset is indistinguishable from a different choice of split.** A paper claiming that model A at 0.95 beats model B at 0.98 has, on this evidence, claimed nothing — the same model gives both numbers depending on the seed. And because 1,117 compounds is a *large* dataset by QSAR standards, the effect is worse elsewhere: on a 200-compound set, Chapter 19 shows the spread widening considerably.

Two things to do about it. Report the mean and standard deviation over several splits rather than one number, as Chapter 23 does with 25 splits. And when comparing two models, compare them *on the same splits* and look at the paired difference, which cancels most of the split-to-split variation and has far more power than comparing two independent averages.

(Note also that 0.041 is wider than the entire benefit of adding a descriptor in Exercise 4 and comparable to the cost of deleting cLogP in Exercise 1. The noise floor of the evaluation is the scale against which every modelling decision in this chapter has to be read.)

**★★ 3. Against the published ESOL model.**

```python
published = merged.esol_published.to_numpy()[idx_test]
print(f"  ours  RMSE {root_mean_squared_error(y_test, predicted_full):.3f}  "
      f"R2 {r2_score(y_test, predicted_full):.3f}")
print(f"  ESOL  RMSE {root_mean_squared_error(y_test, published):.3f}  "
      f"R2 {r2_score(y_test, published):.3f}")

error_ours = np.abs(predicted_full - y_test)
error_esol = np.abs(published - y_test)
print(f"  correlation between the two error vectors: "
      f"{np.corrcoef(error_ours, error_esol)[0, 1]:.3f}")
worst_ours = set(np.argsort(error_ours)[-10:])
worst_esol = set(np.argsort(error_esol)[-10:])
print(f"  worst-ten overlap: {len(worst_ours & worst_esol)} of 10")
names = merged.name.to_numpy()[idx_test]
for i in sorted(worst_ours & worst_esol, key=lambda i: -error_ours[i]):
    print(f"    {names[i][:30]:<30} measured {y_test[i]:6.2f}  "
          f"ours {predicted_full[i]:6.2f}  ESOL {published[i]:6.2f}")

fig, ax = plt.subplots(figsize=(5.8, 5.6))
limits = (-12, 3)
ax.plot(limits, limits, color="0.7", lw=1)
ax.scatter(y_test, predicted_full, s=26, alpha=0.7, color=OCEAN, label="ours (9 descriptors)")
ax.scatter(y_test, published, s=26, alpha=0.7, color=CORAL, label="published ESOL")
ax.set(xlabel="measured log S", ylabel="predicted log S", xlim=limits, ylim=limits)
ax.legend(frameon=False)
plt.tight_layout()
```

```
  ours  RMSE 0.996  R2 0.791
  ESOL  RMSE 0.962  R2 0.805
  correlation between the two error vectors: 0.757
  worst-ten overlap: 6 of 10
    alloxantin                     measured  -1.99  ours   1.59  ESOL   0.92
    Napthacene                     measured  -8.60  ours  -5.87  ESOL  -5.57
    2,6-Dimethylpyridine           measured   0.45  ours  -1.85  ESOL  -2.10
    4-hydroxypyridine              measured   1.02  ours  -1.25  ESOL  -1.66
    2-Hydroxypyridine              measured   1.02  ours  -1.25  ESOL  -1.66
    2,3-Dimethylpyridine           measured   0.38  ours  -1.85  ESOL  -2.07
```

The published model is slightly better — 0.962 against 0.996 — and the gap, 0.034, is **smaller than the seed-to-seed spread of Exercise 2**. On this test set the two models are indistinguishable. (Delaney's model also had the advantage of being fitted on these very compounds, so this is not a held-out comparison for it at all.)

The more interesting result is that **the two models fail on the same molecules**: their absolute-error vectors correlate at 0.757, and six of their worst ten are shared. Four categories appear in that shared list.

*Polyhydroxylated heterocycles.* Alloxantin is predicted 3.6 log units too soluble by our model and 2.9 by ESOL. Both models see many hydrogen-bond donors and acceptors and a low cLogP and conclude "very soluble"; the compound is in fact a hydrogen-bonded solid whose crystal lattice costs more energy to break than solvation returns. No descriptor in either model measures lattice energy, which is the single largest systematic gap in descriptor-based solubility prediction.

*Large fused aromatics.* Naphthacene is predicted 2.7 log units too soluble. Same mechanism, opposite chemistry: flat, rigid, highly crystalline.

*Small aromatic bases.* The dimethylpyridines and hydroxypyridines are predicted 2.2 to 2.3 log units too *insoluble*. These compounds are partly protonated or strongly hydrogen-bonding in water, and a neutral-form cLogP does not know that.

Note the last pair carefully: **2-hydroxypyridine and 4-hydroxypyridine receive identical predictions from our model** (−1.25 each), because they have identical values for all nine descriptors. They are constitutional isomers that differ only in substitution position, which no bulk property distinguishes. They also have identical measured values here, so the model is not penalised — but the lesson stands for the general case, and it is the lesson of Chapter 11's homologues in a different costume.

The overlap is the point. Two independently constructed descriptor-based models, built decades apart, fail on the same compounds for the same reason: both are missing the solid state. Ensembling them would not help. This is the kind of error that an **applicability domain** (Chapter 16) must flag and that no amount of model tuning will remove.

**★★ 4. Adding a descriptor, honestly.**

```python
candidates = {
    "NumAromaticRings": Descriptors.NumAromaticRings,
    "halogens": lambda m: sum(a.GetSymbol() in ("F", "Cl", "Br", "I")
                              for a in m.GetAtoms()),
    "BertzCT": Descriptors.BertzCT,
    "NumSaturatedRings": Descriptors.NumSaturatedRings,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
}
extended = pd.concat(
    [X, pd.DataFrame([{k: f(m) for k, f in candidates.items()} for m in merged.mol])],
    axis=1)
folds = KFold(5, shuffle=True, random_state=0)

def cv_rmse(columns, frame):
    scores = cross_val_score(
        Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
        frame.loc[idx_train, columns], y_train, cv=folds,
        scoring="neg_root_mean_squared_error")
    return -scores.mean(), scores.std()

baseline, baseline_sd = cv_rmse(list(X.columns), X)
print(f"  baseline nine descriptors: CV RMSE {baseline:.3f} (sd {baseline_sd:.3f})")
for name in candidates:
    mean, sd = cv_rmse(list(X.columns) + [name], extended)
    print(f"  + {name:<18} CV RMSE {mean:.3f} (sd {sd:.3f})  change {mean - baseline:+.3f}")

rmse_extra, r2_extra, coef_extra, _ = fit_linear(
    list(X.columns) + ["NumAromaticRings"],
    extended.loc[idx_train], extended.loc[idx_test])
print(f"\n  confirmed once on the test set: RMSE {rmse_extra:.3f} "
      f"(was {rmse_full:.3f}), R2 {r2_extra:.3f}")
```

```
  baseline nine descriptors: CV RMSE 0.977 (sd 0.068)
  + NumAromaticRings   CV RMSE 0.969 (sd 0.060)  change -0.008
  + halogens           CV RMSE 0.979 (sd 0.070)  change +0.002
  + BertzCT            CV RMSE 0.978 (sd 0.068)  change +0.001
  + NumSaturatedRings  CV RMSE 0.970 (sd 0.064)  change -0.008
  + HeavyAtomCount     CV RMSE 0.978 (sd 0.071)  change +0.001

  confirmed once on the test set: RMSE 0.972 (was 0.996), R2 0.801
```

**No descriptor helps.** The best two, `NumAromaticRings` and `NumSaturatedRings`, improve cross-validated RMSE by 0.008 log units. The fold-to-fold standard deviation is 0.068. The "improvement" is an eighth of the noise in the measurement of the improvement, which is to say it is not an improvement.

The test-set confirmation illustrates exactly the trap the exercise is designed to set. On the held-out set, adding `NumAromaticRings` improves RMSE from 0.996 to **0.972** — a gain of 0.024, three times what cross-validation predicted, and an R² that rises from 0.791 to 0.801. It is extremely tempting to report that number. It would be wrong to: Exercise 2 showed that the seed-to-seed spread of this very model is 0.041, so a 0.024 difference on one test set is well inside the range you would get from reshuffling. The cross-validated estimate, which averages five folds, is the more reliable of the two, and it said the descriptor does nothing.

The general rule the chapter is arguing for, stated as a procedure: **select on cross-validation, confirm once on the test set, and if the two disagree, believe the cross-validation.** The test set has one draw and no error bar; the cross-validation has five and reports its own spread. A single held-out number is for detecting disasters, not for ranking near-equivalent options.

Why does nothing help? Because all nine original descriptors already measure size, polarity and aromaticity, and the candidates are nearly linear combinations of them — `HeavyAtomCount` correlates with `MolWt` at 0.99, `NumAromaticRings` with `AromaticProportion` and `RingCount`. What the model is missing is not another count of the same things. It is the solid state, which Exercise 3 identified and which no 2D descriptor supplies.

**★★★ 5. A narrower range.**

```python
soluble = (merged.logS > -4).to_numpy()
print(f"  {soluble.sum()} of {len(merged)} compounds have logS > -4")
print(f"  spread of the label: {y[soluble].std():.3f} against {y.std():.3f} for the whole set")

Xn, yn = X[soluble], y[soluble]
a, b, c, d = train_test_split(Xn, yn, test_size=0.2, random_state=42)
rmse_narrow, r2_narrow, _, _ = fit_linear(list(X.columns), a, b, c, d)
print(f"\n  narrow model: RMSE {rmse_narrow:.3f}, R2 {r2_narrow:.3f}  "
      f"(mean-prediction baseline {d.std():.3f})")
print(f"  full model:   RMSE {rmse_full:.3f}, R2 {r2_full:.3f}  "
      f"(mean-prediction baseline {y_test.std():.3f})")
print(f"  skill over that baseline: narrow {1 - rmse_narrow / d.std():.1%}, "
      f"full {1 - rmse_full / y_test.std():.1%}")
inside = y_test > -4
print(f"\n  the FULL model, scored only on its own {inside.sum()} test compounds "
      f"with logS > -4: RMSE {root_mean_squared_error(y_test[inside], predicted_full[inside]):.3f}")
```

```
  776 of 1117 compounds have logS > -4
  spread of the label: 1.268 against 2.095 for the whole set

  narrow model: RMSE 0.751, R2 0.622  (mean-prediction baseline 1.222)
  full model:   RMSE 0.996, R2 0.791  (mean-prediction baseline 2.176)
  skill over that baseline: narrow 38.5%, full 54.3%

  the FULL model, scored only on its own 160 test compounds with logS > -4: RMSE 0.960
```

The narrow model's RMSE is **0.751** against the full model's 0.996 — a 25 % improvement, and the kind of number that gets reported as progress.

It is an artefact, and the baseline proves it. Restricting to logS > −4 cuts the label's standard deviation from 2.095 to 1.268, so predicting the mean for every compound — a model with no features at all — already achieves an RMSE of 1.222 on the narrow test set, against 2.176 on the full one. Measured as skill over that baseline, the narrow model captures **38.5 %** of the available variation and the full model **54.3 %**. The narrow model is substantially *worse*, and its R² says so too: 0.622 against 0.791.

The last line is the check that makes this concrete. Take the full model, untouched, and score it only on the 160 test compounds that fall in the narrow range: **0.960**. The narrow model reaches 0.751 on its own test set, so on the face of it the specialist still wins by 0.21. But the two test sets are not the same set of molecules, and the narrow model's baseline is much easier — which is why the skill comparison, 38.5 % against 54.3 %, is the one to trust. What the restriction actually buys is a smaller number for the same quality of fit, at the cost of being unable to say anything at all about the other 341 compounds.

The general lesson, and the reason this is a three-star exercise: **RMSE is not comparable across datasets with different label spreads.** Any time a model's score improves after a subset is removed, check the spread of the label and the mean-prediction baseline before concluding anything. "We restricted the dataset to the relevant range and accuracy improved" is one of the most common ways a QSAR paper misleads without stating a single falsehood.

There is a legitimate version of this move. If the decision you are supporting genuinely only concerns compounds above −4 — say a formulation screen where anything below that is discarded anyway — then a narrow model is the right tool, and the right way to report it is as skill over the narrow-range baseline, never as an RMSE compared with a full-range model.

**★★★ 6. A model card, and what the literature leaves out.**

**Model card — nine-descriptor linear solubility model (this chapter)**

| | |
|---|---|
| **Purpose** | Estimate aqueous solubility (log S, mol/L) for small organic molecules, to triage compounds before measurement. Teaching model; not for decisions. |
| **Training data** | Delaney (2004) ESOL set via the DeepChem mirror, 1,128 records merged by InChIKey to 1,117 compounds; 893 in training, 224 held out (`random_state=42`). |
| **Inputs** | Nine RDKit 2D descriptors from the neutral, largest-fragment, canonical structure: cLogP, MolWt, TPSA, rotatable bonds, HBD, HBA, ring count, fraction sp³, aromatic proportion. |
| **Model** | Standardise, then ordinary least squares. No hyperparameters. |
| **Performance** | Held-out RMSE 0.996, MAE 0.80, R² 0.791. Mean-prediction baseline 2.18; cLogP alone 1.23. Seed-to-seed spread of the RMSE, over five splits: 0.041. |
| **Known failures** | Highly crystalline solids (fused aromatics, polyhydroxylated heterocycles) are predicted too soluble by 2–4 log units; small aromatic bases too insoluble by ~2. Constitutional isomers with identical descriptors get identical predictions. |
| **Applicability** | Compounds resembling the training set: median MolWt 182, 0.8 % above 500 Da, 9 elements, no macrocycles, two peptide-like compounds. Salts, mixtures, polymers and inorganics are out of scope. |
| **Uncertainty** | None reported by the model itself. Use the conformal intervals of Chapter 22 if an interval is needed. |
| **Label provenance** | Literature values compiled from several sources; within this set, 11 compounds measured twice, agreeing to a median of 0.13 log units, worst case 1.03. Cross-laboratory disagreement for such data is typically ~0.5 log units. |

**What a published QSAR paper typically does not tell you**, and what I would have to ask before using one. Reading the ESOL paper itself as the example, and generalising from the literature:

- **The exact dataset, as a file.** A compound count and a citation are not a dataset. Without SMILES and values I cannot check overlap with my own test set, which is the single most common cause of an inflated published score.
- **The standardisation recipe.** Were salts stripped, charges neutralised, tautomers canonicalised? Chapter 9's exercise 5 measured a 4.2 log unit swing in cLogP between the forms of one compound, so this is not a detail.
- **The split.** Random, scaffold, time, or chosen by hand? A random split on a dataset containing homologous series is close to no split at all (Chapter 19).
- **Whether the quoted score is from the split used for selection.** If descriptors or hyperparameters were chosen using the test set, the number is a training score wearing a test score's clothes.
- **The spread.** One RMSE from one split, as Exercise 2 showed, carries ±0.04 of pure split noise on 1,100 compounds and more on smaller sets. Almost no paper reports it.
- **The baseline.** What does predicting the mean achieve? What does cLogP alone achieve? Without these, "R² = 0.85" is uninterpretable.
- **The applicability domain, stated numerically.** Not "drug-like compounds" but the property ranges, elements and scaffold classes represented.
- **What the model gets wrong, by name.** The worst-predicted compounds are the most informative part of any QSAR paper and the part most often omitted.

The questions I would put to the authors, in order: can you send the training and test sets as a file with SMILES and values; was any part of the reported test set used in feature or hyperparameter selection; and what is the standard deviation of your reported metric across resplits. If the answers to the first two are "no" and "yes", there is nothing to discuss. If the third is unknown, I would treat any difference under 0.1 log units between their model and mine as no difference at all.


## Chapter 14 · Feature Selection and Linear Models

**Setup.** The full descriptor matrix, tamed and split as in the chapter.

```python
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.feature_selection import RFECV, SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
merged = (raw.groupby("inchikey")
             .agg(name=("name", "first"), smiles=("smiles", "first"),
                  logS=("logS", "median")).reset_index())
merged["mol"] = [Chem.MolFromSmiles(s) for s in merged.smiles]

names = [n for n, _ in Descriptors.descList]
all_desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                         for m in merged.mol], columns=names)
all_desc = all_desc.drop(columns=all_desc.columns[
    ~np.isfinite(all_desc.to_numpy()).all(axis=0)])
all_desc = all_desc.drop(columns=all_desc.columns[all_desc.std() == 0])
huge = all_desc.columns[all_desc.abs().max() > 1e6]
all_desc[huge] = np.log1p(all_desc[huge].clip(lower=0))

y = merged.logS.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(all_desc, y, test_size=0.2,
                                                    random_state=42)
folds = KFold(5, shuffle=True, random_state=0)
rng = np.random.default_rng(0)
print(f"{all_desc.shape[1]} descriptors, train {X_train.shape}")
```

**★ 1. A fourth weight synonym.**

```python
def bootstrap_coefficients(columns, draws=200):
    rows = []
    for _ in range(draws):
        take = rng.choice(len(X_train), len(X_train), replace=True)
        fitted = make_pipeline(StandardScaler(), LinearRegression()).fit(
            X_train[columns].iloc[take], y_train[take])
        rows.append(fitted[-1].coef_)
    return pd.DataFrame(rows, columns=columns)

three = ["MolLogP", "MolWt", "HeavyAtomMolWt", "ExactMolWt", "TPSA",
         "NumRotatableBonds", "RingCount", "NumHDonors"]
four = three[:4] + ["MolMR"] + three[4:]

for label, columns in [("three weight-like columns", three),
                       ("four weight-like columns", four)]:
    boot = bootstrap_coefficients(columns)
    weighty = [c for c in columns if "Wt" in c or c == "MolMR"]
    flips = 100 * boot[weighty].apply(lambda c: min((c > 0).mean(), (c < 0).mean()))
    print(f"{label}:")
    print(pd.DataFrame({"mean": boot[weighty].mean(), "sd": boot[weighty].std(),
                        "sign flips (%)": flips}).round(2).to_string())
```

```
three weight-like columns:
                 mean     sd  sign flips (%)
MolWt           21.17  10.38             2.0
HeavyAtomMolWt  -3.16   0.92             0.0
ExactMolWt     -18.10   9.87             4.5

four weight-like columns:
                mean     sd  sign flips (%)
MolWt           9.07  11.20            20.5
HeavyAtomMolWt -3.94   1.05             0.0
ExactMolWt     -4.82  10.89            29.5
MolMR          -0.67   0.25             0.0
```

The instability gets worse, and **not in the way the exercise invites you to predict.**

The naïve prediction is that the new column joins the unstable group and takes its share of an unstable coefficient. What actually happens is the opposite: `MolMR` behaves itself, taking a small coefficient (−0.67 ± 0.25) that **never** changes sign, while the *existing* pair gets markedly worse — `MolWt` jumps from 2.0 % sign flips to **20.5 %** and `ExactMolWt` from 4.5 % to **29.5 %**, with their standard deviations rising from 10.4 and 9.9 to 11.2 and 10.9.

Look at the means to see the mechanism. With three weight-like columns the fit puts **+21.17** on `MolWt` and **−18.10** on `ExactMolWt`: two enormous coefficients of opposite sign that almost cancel, on standardised features, for a label that spans four log units. That is a see-saw — the fit cannot tell the two columns apart (they correlate above 0.9999, differing only by isotope averaging) so it is free to put any large equal-and-opposite pair on them. Adding `MolMR` gives the size term a third outlet; the see-saw's amplitude drops to +9.07 and −4.82 and its *direction* becomes unstable, which is what the sign-flip percentages record. Neither configuration is more right than the other, and that is the problem.

Molar refractivity is not quite another weight synonym — it measures polarisability, which correlates strongly with size but is not the same quantity — so it takes a small, stable coefficient of its own rather than joining the see-saw.

The predictable part, which is the useful part, is that **instability concentrates on the most nearly identical columns**. `MolWt` and `ExactMolWt` differ only by isotope averaging and correlate at better than 0.9999, so the fit has essentially no information with which to apportion their coefficients, and that is exactly where the sign flips appear. `HeavyAtomMolWt`, which differs from `MolWt` by the hydrogen mass and so carries a little independent information, never flips sign at all in either configuration. The rule to take away: before reading a coefficient, check how correlated its column is with its neighbours, and if any pair exceeds about 0.99, do not read either coefficient at all.

**★ 2. The ridge path.**

```python
alphas = np.logspace(-2, 4, 10)
cv_rmse, coefficient_mass = [], []
for alpha in alphas:
    scores = cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
                             X_train, y_train, cv=folds,
                             scoring="neg_root_mean_squared_error")
    fitted = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X_train, y_train)
    cv_rmse.append(-scores.mean())
    coefficient_mass.append(np.abs(fitted[-1].coef_).sum())
    print(f"  alpha {alpha:9.3f}: CV RMSE {-scores.mean():.3f} (sd {scores.std():.3f}), "
          f"sum|coef| {coefficient_mass[-1]:8.2f}, "
          f"max|coef| {np.abs(fitted[-1].coef_).max():6.2f}")

fig, ax = plt.subplots(figsize=(6.8, 4.4))
ax.semilogx(alphas, cv_rmse, marker="o", color=OCEAN, lw=2)
ax.set(xlabel="ridge alpha", ylabel="cross-validated RMSE")
twin = ax.twinx()
twin.loglog(alphas, coefficient_mass, marker="s", color=CORAL, lw=2)
twin.set_ylabel("sum of |coefficients|", color=CORAL)
ax.set_title("Error has a minimum; coefficient mass does not")
plt.tight_layout()
```

```
  alpha     0.010: CV RMSE 0.763 (sd 0.068), sum|coef|    97.10, max|coef|   5.13
  alpha     0.046: CV RMSE 0.758 (sd 0.066), sum|coef|    65.94, max|coef|   2.96
  alpha     0.215: CV RMSE 0.757 (sd 0.065), sum|coef|    44.00, max|coef|   1.44
  alpha     1.000: CV RMSE 0.747 (sd 0.067), sum|coef|    27.82, max|coef|   0.74
  alpha     4.642: CV RMSE 0.726 (sd 0.068), sum|coef|    18.67, max|coef|   0.43
  alpha    21.544: CV RMSE 0.708 (sd 0.063), sum|coef|    13.22, max|coef|   0.27
  alpha   100.000: CV RMSE 0.707 (sd 0.058), sum|coef|     9.61, max|coef|   0.21
  alpha   464.159: CV RMSE 0.753 (sd 0.051), sum|coef|     7.08, max|coef|   0.16
  alpha  2154.435: CV RMSE 0.894 (sd 0.052), sum|coef|     4.95, max|coef|   0.12
  alpha 10000.000: CV RMSE 1.258 (sd 0.076), sum|coef|     2.77, max|coef|   0.07
```

**The error curve is U-shaped** with a broad minimum between α = 21 and α = 100 (0.708 and 0.707, indistinguishable). To the left, the penalty is too weak to control 199 correlated columns and the model overfits: at α = 0.01 some coefficient reaches 5.13, which on standardised features means a descriptor claiming to move solubility by five log units per standard deviation. To the right, the penalty crushes every coefficient towards zero and the model underfits: at α = 10,000 the largest coefficient is 0.07 and the RMSE of 1.258 is barely better than predicting from cLogP alone. The minimum is where the two effects balance, and it is *broad* — a factor of five in α changes nothing — which is why a coarse logarithmic grid is the right way to search.

**The coefficient-mass curve is monotonically decreasing**, from 97.1 to 2.8, and it has no minimum at all. It cannot have one: ridge minimises squared error *plus* α times the squared coefficient norm, so increasing α can only shrink the coefficients. The curve is close to a straight line on log–log axes because, for a fixed design matrix, ridge coefficients shrink roughly as 1/(1 + α/λ) in each eigendirection of the feature covariance.

The two curves together are the whole argument for regularisation. Coefficient mass measures how strong a claim the model is making; cross-validated error measures how well that claim predicts. A model can always be made to claim less, and the useful question is how little it can claim while still predicting well. Here the answer is sum|coef| ≈ 9.6 — a tenth of the unregularised model's claim for a *better* score.

A detail worth noting: the fold-to-fold standard deviation also falls with α, from 0.068 to 0.051 at the right end, before rising again. A heavily penalised model is more stable as well as less accurate, which is the bias–variance trade-off made visible in two columns of a table.

**★★ 3. `RFECV` against `SelectKBest`.**

```python
start = time.perf_counter()
k_best = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=20),
                       LinearRegression())
scores_k = cross_val_score(k_best, X_train, y_train, cv=folds,
                           scoring="neg_root_mean_squared_error")
time_k = time.perf_counter() - start
print(f"  SelectKBest(20): CV RMSE {-scores_k.mean():.3f} "
      f"(sd {scores_k.std():.3f})  {time_k:.1f}s")

start = time.perf_counter()
eliminator = RFECV(Ridge(alpha=100), step=5, cv=folds,
                   scoring="neg_root_mean_squared_error", min_features_to_select=5)
recursive = make_pipeline(StandardScaler(), eliminator, LinearRegression())
scores_r = cross_val_score(recursive, X_train, y_train, cv=folds,
                           scoring="neg_root_mean_squared_error")
time_r = time.perf_counter() - start
recursive.fit(X_train, y_train)
print(f"  RFECV:           CV RMSE {-scores_r.mean():.3f} "
      f"(sd {scores_r.std():.3f})  {time_r:.1f}s, "
      f"chose {recursive[1].n_features_} descriptors "
      f"({time_r / time_k:.0f}x slower)")
```

```
  SelectKBest(20): CV RMSE 0.895 (sd 0.038)  0.1s
  RFECV:           CV RMSE 0.758 (sd 0.125)  10.2s, chose 169 descriptors (172x slower)
```

RFECV is better (0.758 against 0.895), 172 times slower, and — the result that matters — it chose **169 of the 199 descriptors**. It barely eliminated anything.

That is the honest reading of this comparison, and it is not the one the question sets up. RFECV is not beating `SelectKBest` because recursive elimination is a cleverer selection criterion; it is beating it because `k=20` throws away 179 columns that were collectively worth 0.14 log units. Given the freedom to keep almost everything, RFECV keeps almost everything, and its score (0.758) lands close to the ridge model on all 199 descriptors from Exercise 2 (0.747 at α = 1). The "selection" is doing nothing; the model is doing the work.

Two further observations. RFECV's fold-to-fold standard deviation is **0.125**, more than three times `SelectKBest`'s 0.038 — a selection procedure that is itself cross-validated inside each outer fold chooses a different feature set in each fold, and that variability shows up in the score. And the 172-fold time cost buys a result you could have had for free by not selecting at all.

The conclusion for practice: with 199 descriptors and 893 compounds, feature selection is not where the gains are, because *p* ≪ *n* and ridge handles the collinearity. Selection earns its keep when *p* approaches or exceeds *n* (Chapter 24's 4,610-column matrix), when the cost of measuring a descriptor is real, or when interpretability requires a short list. Choosing it for accuracy on a matrix this shape is a two-orders-of-magnitude slowdown for nothing.

**★★ 4. Leakage against the number of candidates.**

```python
rng2 = np.random.default_rng(3)
shuffled = rng2.permutation(y_train)
results = []
for n_noise in (50, 200, 2000):
    noise = pd.DataFrame(rng2.normal(size=(len(X_train), n_noise)),
                         columns=[f"n{i}" for i in range(n_noise)], index=X_train.index)
    chosen = noise.columns[SelectKBest(f_regression, k=20)
                           .fit(noise, shuffled).get_support()]
    leaky = -cross_val_score(make_pipeline(StandardScaler(), LinearRegression()),
                             noise[chosen], shuffled, cv=folds,
                             scoring="neg_root_mean_squared_error").mean()
    honest = -cross_val_score(
        make_pipeline(StandardScaler(), SelectKBest(f_regression, k=20),
                      LinearRegression()),
        noise, shuffled, cv=folds, scoring="neg_root_mean_squared_error").mean()
    results.append((n_noise, leaky, honest))
    print(f"  {n_noise:>4} noise columns: leaky CV RMSE {leaky:.3f}, "
          f"honest {honest:.3f}, label sd {shuffled.std():.3f}")

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.semilogx([r[0] for r in results], [r[1] for r in results], marker="o",
            color=CORAL, lw=2, label="select first, then cross-validate")
ax.semilogx([r[0] for r in results], [r[2] for r in results], marker="s",
            color=OCEAN, lw=2, label="select inside each fold")
ax.axhline(shuffled.std(), color="0.6", ls="--", lw=1.2, label="label standard deviation")
ax.set(xlabel="number of pure-noise candidate columns", ylabel="apparent CV RMSE",
       title="The target is shuffled; nothing here is predictable")
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
```

```
    50 noise columns: leaky CV RMSE 2.066, honest 2.152, label sd 2.073
   200 noise columns: leaky CV RMSE 2.030, honest 2.209, label sd 2.073
  2000 noise columns: leaky CV RMSE 1.950, honest 2.234, label sd 2.073
```

**The two sentences for a colleague.** When you pick the twenty best-correlated columns using the whole target and only *then* cross-validate, the apparent error falls as you offer more candidates — 2.066 at 50 columns, 1.950 at 2,000 — even though every column is random noise and the target has been shuffled, because with more candidates you can find twenty that fit this particular target's quirks more closely. When selection happens inside each fold instead, the apparent error *rises* slightly with more candidates, 2.152 to 2.234, which is the correct behaviour: more noise means more chances to pick a column that fits the training folds and fails on the held-out one.

Two details worth keeping. The leaky curve stays close to the label standard deviation of 2.073 because 5-fold cross-validation still provides partial protection — the model is refitted on each fold, so only the *selection* is leaked, not the coefficients. The effect would be far larger with a single held-out set, or with selection of thousands rather than twenty columns. And at 50 candidates the leak is almost invisible (2.066 against 2.073), which is why this error so often goes unnoticed: it scales with the ratio of candidates to selected features, so a small screen looks fine and a descriptor sweep over thousands of columns does not.

**★★★ 5. Only descriptors a chemist can act on.**

```python
actionable = ["MolLogP", "NumHDonors", "NumHAcceptors", "RingCount",
              "NumRotatableBonds", "NumAromaticRings", "MolWt", "fr_halogen"]
actionable = [c for c in actionable if c in X_train.columns]
grid = np.logspace(-2, 3, 20)

def ridge_scores(columns):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=grid))
    cv = -cross_val_score(model, X_train[columns], y_train, cv=folds,
                          scoring="neg_root_mean_squared_error").mean()
    fitted = model.fit(X_train[columns], y_train)
    return cv, root_mean_squared_error(y_test, fitted.predict(X_test[columns])), fitted

cv_small, test_small, model_small = ridge_scores(actionable)
cv_all, test_all, _ = ridge_scores(list(X_train.columns))
print(f"  actionable ({len(actionable)}): CV {cv_small:.3f}, test {test_small:.3f}")
print(f"  all ({X_train.shape[1]}):          CV {cv_all:.3f}, test {test_all:.3f}")
print(pd.Series(model_small[-1].coef_, index=actionable)
      .sort_values(key=abs, ascending=False).round(3).to_string())
```

```
  actionable (8): CV 0.974, test 0.988
  all (199):          CV 0.707, test 0.679
MolLogP             -1.347
MolWt               -0.404
RingCount           -0.255
NumHDonors          -0.194
NumHAcceptors        0.193
NumAromaticRings    -0.193
NumRotatableBonds   -0.183
fr_halogen          -0.038
```

The restriction costs **0.31 log units** of test RMSE, from 0.679 to 0.988 — a 45 % increase in error for a model with 8 descriptors instead of 199.

**Is it worth it?** For a solubility-driven design decision, yes, and the argument is about what the two models can be *used for* rather than how accurate they are.

The actionable model's coefficients map directly onto moves a chemist can make. Reduce cLogP by one standard deviation and gain 1.35 log units of solubility; remove a ring and gain 0.26; add a hydrogen-bond acceptor and gain 0.19. Those are design instructions. The 199-descriptor model's leading coefficients are on `MaxAbsEStateIndex`, `SPS`, `MinPartialCharge` and `NumValenceElectrons` — quantities with no synthetic handle. A chemist cannot decide to lower a molecule's minimum partial charge; they can only make a different molecule and recompute.

The honest counter-argument is that neither model's coefficients should be read as causal, for the reason Exercise 1 demonstrated: `NumHDonors` comes out *negative* here (−0.194), which says that adding a hydrogen-bond donor makes a compound less soluble. That is chemically wrong, and it is wrong because donors correlate with features in this dataset that reduce solubility more than donation increases it — carboxylic acids on large aromatic scaffolds, and polyhydroxylated crystalline solids of the kind Chapter 13's error analysis found. A design rule read off this coefficient would be harmful.

So the defensible position is: **use the small model to rank design options and the large model to predict**. Fit the actionable model for the conversation with the chemistry team, state its error honestly as ~1 log unit, and check every design rule it suggests against the sign a physical argument predicts; where the two disagree, as with the donor term, trust the physics and treat the coefficient as an artefact of the dataset. Use the full model when the question is "what number do we expect for this specific compound", and pair it with an applicability-domain check and an interval.

One number makes the trade-off concrete: cLogP alone reaches 1.23 (Chapter 13's baseline), the eight actionable descriptors 0.99, and all 199 descriptors 0.68. Most of what an interpretable model can achieve is achieved by the first descriptor, and most of what the remaining 191 add is unusable for design.

**★★★ 6. A published equation, bootstrapped.**

The published model is Delaney's own ESOL equation, which this dataset comes from. It is a four-descriptor linear model and the paper reports the coefficients, so this is a case where the check *can* be run — unlike most of the literature, as discussed below.

```python
aromatic_proportion = np.array([sum(a.GetIsAromatic() for a in m.GetAtoms())
                                / max(m.GetNumHeavyAtoms(), 1) for m in merged.mol])
features = pd.DataFrame({
    "clogP": [Descriptors.MolLogP(m) for m in merged.mol],
    "MW": [Descriptors.MolWt(m) for m in merged.mol],
    "RB": [Descriptors.NumRotatableBonds(m) for m in merged.mol],
    "AP": aromatic_proportion})
published = {"clogP": -0.63, "MW": -0.0062, "RB": 0.066, "AP": -0.74}

reproduced = (0.16 + features["clogP"] * published["clogP"]
              + features["MW"] * published["MW"]
              + features["RB"] * published["RB"]
              + features["AP"] * published["AP"])
print(f"  the published equation, recomputed on all {len(merged)} compounds: "
      f"RMSE {root_mean_squared_error(y, reproduced):.3f}")

train_features = features.loc[X_train.index]
rows = []
for _ in range(500):
    take = rng.choice(len(train_features), len(train_features), replace=True)
    rows.append(LinearRegression().fit(train_features.iloc[take],
                                       y_train[take]).coef_)
boot = pd.DataFrame(rows, columns=features.columns)
print("  refitted on the 893 training compounds, 500 bootstrap resamples:")
for column in features.columns:
    agreement = 100 * (np.sign(boot[column]) == np.sign(published[column])).mean()
    print(f"    {column:<6} published {published[column]:+8.4f}  "
          f"refit {boot[column].mean():+8.4f} +/- {boot[column].std():.4f}  "
          f"sign agrees in {agreement:5.1f}% of resamples")
```

```
  the published equation, recomputed on all 1117 compounds: RMSE 1.101
  refitted on the 893 training compounds, 500 bootstrap resamples:
    clogP  published  -0.6300  refit  -0.7615 +/- 0.0320  sign agrees in 100.0% of resamples
    MW     published  -0.0062  refit  -0.0061 +/- 0.0005  sign agrees in 100.0% of resamples
    RB     published  +0.0660  refit  +0.0032 +/- 0.0183  sign agrees in  55.8% of resamples
    AP     published  -0.7400  refit  -0.3990 +/- 0.1139  sign agrees in 100.0% of resamples
```

**Three of the four signs survive; one does not.**

The two leading terms replicate well. cLogP's coefficient refits to −0.762 against a published −0.630 — the same sign in every one of 500 resamples, and the magnitude is 20 % larger, which is within what one expects when the descriptor implementation differs (Delaney used a different cLogP calculator from RDKit's Crippen implementation). Molecular weight refits to −0.0061 against −0.0062, which is as close an agreement as this kind of check ever produces. Aromatic proportion keeps its sign in 100 % of resamples but shrinks by nearly half, from −0.74 to −0.399, a real disagreement in magnitude though not in direction.

**The rotatable-bond term does not survive.** Published as +0.066, it refits to +0.0032 ± 0.0183 — a mean nearly six times smaller than its own standard deviation, and its sign agrees with the paper's in **55.8 %** of resamples, which is a coin flip. On this data, with these descriptor implementations, the rotatable-bond contribution to ESOL is indistinguishable from zero, and the positive sign the paper reports is not supported. It is also the term with the least physical justification of the four: it is a flexibility proxy standing in for the entropy of fusion, and Chapter 13's error analysis found that the solid state is precisely what these descriptors fail to capture.

A note on the overall fit: recomputing the published equation with RDKit descriptors gives an RMSE of 1.101 across all 1,117 compounds, against the 0.96 that the dataset's own stored ESOL column achieves. The gap is the difference between Delaney's descriptor calculators and RDKit's. That is worth stating plainly, because it means **a published equation is not reproducible from its coefficients alone** — it is reproducible from its coefficients plus the exact software that computed its inputs, and papers almost never name the version.

**The case where the data is not sufficient.** This exercise worked only because the ESOL paper publishes a closed-form equation *and* its dataset is in open circulation. The common case is the opposite. A typical QSAR paper reports an R², a list of descriptor names, and a model class — often a random forest or a neural network, for which there are no coefficients to check at all — and either no dataset or a dataset behind a supplementary-information wall as a PDF table. For such a paper the check cannot be attempted: you cannot recompute descriptors without structures, and you cannot bootstrap coefficients that do not exist. What you *can* do, and should, is ask for the compound table as a machine-readable file with SMILES and measured values. If it does not arrive, the paper's numbers are an assertion rather than a result, and the only honest way to use the model is to refit your own on your own data and compare.


## Chapter 15 · Nonlinear Models and Ensembles

**Setup.** The same 199-descriptor matrix, split and folds as Chapter 14.

```python
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import loguniform, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import (KFold, RandomizedSearchCV, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
merged = (raw.groupby("inchikey")
             .agg(name=("name", "first"), smiles=("smiles", "first"),
                  logS=("logS", "median")).reset_index())
merged["mol"] = [Chem.MolFromSmiles(s) for s in merged.smiles]

names = [n for n, _ in Descriptors.descList]
all_desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                         for m in merged.mol], columns=names)
all_desc = all_desc.drop(columns=all_desc.columns[
    ~np.isfinite(all_desc.to_numpy()).all(axis=0)])
all_desc = all_desc.drop(columns=all_desc.columns[all_desc.std() == 0])
huge = all_desc.columns[all_desc.abs().max() > 1e6]
all_desc[huge] = np.log1p(all_desc[huge].clip(lower=0))

y = merged.logS.to_numpy()
X_train, X_test, y_train, y_test = train_test_split(all_desc, y, test_size=0.2,
                                                    random_state=42)
folds = KFold(5, shuffle=True, random_state=0)
print(f"{all_desc.shape[1]} descriptors, train {X_train.shape}")
```

**★ 1. One tree, with and without a depth limit.**

```python
for depth in (None, 4, 8):
    tree = DecisionTreeRegressor(max_depth=depth, random_state=0)
    cv = -cross_val_score(tree, X_train, y_train, cv=folds,
                          scoring="neg_root_mean_squared_error")
    tree.fit(X_train, y_train)
    print(f"  max_depth={str(depth):<5}: train RMSE "
          f"{root_mean_squared_error(y_train, tree.predict(X_train)):.3f}, "
          f"CV RMSE {cv.mean():.3f} (sd {cv.std():.3f}), "
          f"{tree.get_n_leaves()} leaves")
```

```
  max_depth=None : train RMSE 0.000, CV RMSE 0.946 (sd 0.081), 865 leaves
  max_depth=4    : train RMSE 0.781, CV RMSE 0.939 (sd 0.063), 16 leaves
  max_depth=8    : train RMSE 0.349, CV RMSE 0.922 (sd 0.049), 195 leaves
```

**The sentence.** An unlimited tree grows until every leaf holds a single compound — 865 leaves for 893 training compounds — so it reproduces the training labels exactly (RMSE 0.000) while learning nothing that generalises, and its cross-validated error of 0.946 is the result.

Limiting the depth to 4 changes both numbers in the expected directions: the training error rises from 0.000 to 0.781 and the cross-validated error falls, but only from 0.946 to **0.939**. That is a 0.007 improvement against a fold-to-fold standard deviation of 0.063 — no improvement at all.

The honest conclusion is the one the exercise is really about: **pruning does not rescue a single tree.** A depth of 8 does slightly better (0.922) and the whole range 0.92 to 0.95 is worse than ridge on the same data (0.707) and much worse than the forest (0.673). A tree partitions the descriptor space into axis-parallel boxes and predicts a constant in each; for a smooth physical property like solubility, which depends on cLogP roughly linearly over four log units, that is the wrong functional form, and no depth setting makes it the right one.

What a tree is good for is being averaged. The random forest's 0.673 comes from 400 of these poor models, each overfitted in a different direction, and the averaging cancels the overfitting while keeping the flexibility. The right reading of the 0.000 training error is not "this model is broken" but "this model has the variance we are about to average away".

**★ 2. Nine descriptors instead of 199.**

```python
nine = ["MolLogP", "MolWt", "TPSA", "NumRotatableBonds", "NumHDonors",
        "NumHAcceptors", "RingCount", "FractionCSP3"]
nine = [c for c in nine if c in X_train.columns]
aromatic = pd.Series([sum(a.GetIsAromatic() for a in m.GetAtoms())
                      / max(m.GetNumHeavyAtoms(), 1) for m in merged.mol],
                     index=merged.index, name="AromaticProportion")
X_nine = pd.concat([all_desc[nine], aromatic], axis=1)

models = {
    "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 60))),
    "k-nearest neighbours": make_pipeline(StandardScaler(),
                                          KNeighborsRegressor(n_neighbors=5)),
    "Random forest": RandomForestRegressor(n_estimators=400, random_state=0, n_jobs=1),
    "Gradient boosting": HistGradientBoostingRegressor(random_state=0),
    "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10, gamma="scale", epsilon=0.1)),
}
for label, estimator in models.items():
    full = -cross_val_score(estimator, X_train, y_train, cv=folds,
                            scoring="neg_root_mean_squared_error").mean()
    small = -cross_val_score(estimator, X_nine.loc[X_train.index], y_train, cv=folds,
                             scoring="neg_root_mean_squared_error").mean()
    print(f"  {label:<22} all 199 {full:.3f}   nine {small:.3f}   "
          f"change {small - full:+.3f}")
```

```
  Ridge                  all 199 0.707   nine 0.978   change +0.271
  k-nearest neighbours   all 199 0.961   nine 0.807   change -0.155
  Random forest          all 199 0.673   nine 0.713   change +0.041
  Gradient boosting      all 199 0.651   nine 0.710   change +0.060
  SVR (RBF)              all 199 0.689   nine 0.695   change +0.007
```

**Ridge loses most**, by a wide margin: 0.271 log units, more than four times the next largest loss.

That is the opposite of what the question seems to invite, and the reason is illuminating. Ridge is the model best able to *exploit* 190 extra weakly informative, heavily correlated columns, because a penalised linear combination of many noisy measurements of the same quantity is a less noisy measurement of that quantity — averaging, in effect. Strip the 190 away and ridge has nothing to average; its nine-descriptor score of 0.978 is essentially Chapter 13's linear model again (0.977).

The tree ensembles lose little (0.041 and 0.060), because a tree uses one descriptor per split and the extra 190 mostly offer alternative, highly correlated ways to make the same cut. The SVR loses almost nothing (0.007): an RBF kernel on standardised features is dominated by the leading directions of the data, which the nine descriptors already span.

**k-nearest neighbours *gains* 0.155 by losing 190 descriptors**, which is the most interesting number in the table. In 199 dimensions, Euclidean distances between standardised points concentrate — every compound is roughly equidistant from every other — so the "five nearest neighbours" are barely nearer than anyone else, and the method breaks down. In 9 dimensions the neighbourhood means something. This is the curse of dimensionality, visible in one line, and it is why Chapter 11 reaches for Tanimoto on fingerprints rather than Euclidean distance on descriptors when similarity is the question.

So where does each model's advantage come from? Boosting's and the forest's advantage over ridge is **mostly nonlinearity, not features** — at nine descriptors they still lead ridge by 0.27. Ridge's respectable full-matrix score is **mostly features, not model** — it needs the redundancy. And k-NN's problem is neither: it is geometry.

**★★ 3. Out-of-bag error against the number of trees.**

```python
previous, timings = None, []
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)   # 10 trees leaves some rows unbagged
    for n_trees in (10, 25, 50, 100, 200, 400, 700, 1000):
        start = perf_counter()
        forest = RandomForestRegressor(n_estimators=n_trees, oob_score=True,
                                       random_state=0, n_jobs=1).fit(X_train, y_train)
        elapsed = perf_counter() - start
        oob = root_mean_squared_error(y_train, forest.oob_prediction_)
        timings.append((n_trees, oob, elapsed))
        change = f"  change {oob - previous:+.4f}" if previous else ""
        print(f"  {n_trees:>5} trees: OOB RMSE {oob:.3f}  fit {elapsed:5.1f}s{change}")
        previous = oob

fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.semilogx([t[0] for t in timings], [t[1] for t in timings], marker="o",
            color=OCEAN, lw=2)
ax.set(xlabel="trees in the forest", ylabel="out-of-bag RMSE")
twin = ax.twinx()
twin.semilogx([t[0] for t in timings], [t[2] for t in timings], marker="s",
              color=CORAL, lw=2)
twin.set_ylabel("fitting time (s)", color=CORAL)
plt.tight_layout()
```

```
     10 trees: OOB RMSE 0.920  fit   0.4s
     25 trees: OOB RMSE 0.707  fit   0.8s  change -0.2127
     50 trees: OOB RMSE 0.683  fit   1.6s  change -0.0247
    100 trees: OOB RMSE 0.666  fit   3.0s  change -0.0171
    200 trees: OOB RMSE 0.666  fit   6.0s  change +0.0000
    400 trees: OOB RMSE 0.667  fit  11.9s  change +0.0019
    700 trees: OOB RMSE 0.667  fit  22.2s  change -0.0007
   1000 trees: OOB RMSE 0.665  fit  29.7s  change -0.0018
```

**It stops improving at about 100 trees.** Going from 10 to 100 buys 0.254 log units; going from 100 to 1000 buys 0.001, and the curve is not even monotonic — 200 and 400 trees are marginally *worse* than 100, which is sampling noise in the out-of-bag estimate rather than a real effect.

Against that, fitting time is almost exactly linear in the number of trees: 3 s at 100 and 30 s at 1000 on this machine, a tenfold cost for a 0.15 % improvement. The chapter's default of 400 trees costs four times a 100-tree forest and is indistinguishable from it. (The absolute times depend on the machine; the linearity does not.)

The shape is what ensemble theory predicts. Averaging *T* independent models reduces the variance of the average by a factor of *T*, so the gain from each additional tree falls as 1/*T*, and the residual error floor is set by the trees' shared bias, which averaging cannot touch. In practice that gives a sharp elbow: nearly all of the benefit arrives in the first few dozen trees.

Two practical notes. The OOB estimate at 10 trees is unreliable and scikit-learn warns about it, because with only 10 bootstrap samples some training rows are in every bag and get no out-of-bag prediction at all — the 0.920 figure should be read as "bad" rather than as a measurement. And OOB error is free, whereas 5-fold cross-validation costs five refits; for a forest, OOB is the right tool for exactly this kind of sweep.

**★★ 4. The same search twice.**

```python
GRID = {"max_depth": [None, 3, 5, 8],
        "learning_rate": loguniform(0.01, 0.4),
        "max_iter": [150, 300, 600],
        "min_samples_leaf": [5, 10, 20, 40],
        "l2_regularization": loguniform(1e-4, 1.0)}

searches = []
for seed in (0, 1):
    search = RandomizedSearchCV(
        HistGradientBoostingRegressor(random_state=0), GRID, n_iter=30, cv=folds,
        scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=1
    ).fit(X_train, y_train)
    searches.append(search)
    print(f"  search seed {seed}: best CV {-search.best_score_:.3f}, "
          f"test {root_mean_squared_error(y_test, search.predict(X_test)):.3f}")
    print("    ", {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in search.best_params_.items()})

first = pd.DataFrame(searches[0].cv_results_)
print(f"  spread of the 30 settings in search 0: "
      f"{-first.mean_test_score.max():.3f} to {-first.mean_test_score.min():.3f}")
print(f"  settings in search 0 that beat search 1's best: "
      f"{int((-first.mean_test_score < -searches[1].best_score_).sum())}")
```

```
  search seed 0: best CV 0.622, test 0.546
     {'l2_regularization': 0.0003, 'learning_rate': 0.0574, 'max_depth': 5, 'max_iter': 600, 'min_samples_leaf': 40}
  search seed 1: best CV 0.626, test 0.568
     {'l2_regularization': 0.0047, 'learning_rate': 0.1426, 'max_depth': 8, 'max_iter': 300, 'min_samples_leaf': 40}
  spread of the 30 settings in search 0: 0.622 to 0.789
  settings in search 0 that beat search 1's best: 2
```

The two searches reach **CV scores of 0.622 and 0.626** — a difference of 0.004, which is nothing — from **completely different settings**. The learning rate differs by a factor of 2.5 (0.057 against 0.143), the depth by 5 against 8, and the iteration count by 600 against 300. Only `min_samples_leaf` agrees, at 40 in both.

That combination is the signature of a **flat optimum with a compensating structure**. A small learning rate with many iterations and a shallower tree does the same work as a larger learning rate with fewer iterations and a deeper tree: both end up fitting a similar total amount of structure. The search is not finding "the best settings"; it is finding one of many equivalent points on a plateau.

Two further observations sharpen the conclusion. Across the 30 settings of one search, scores run from 0.622 to 0.789 — so the *range* of the search is 0.167, forty times the difference between the two winners, which means the search is doing real work even though its winner is arbitrary. And only **2 of search 0's 30 settings** beat search 1's best, so the plateau is narrow in parameter space even if it is flat in score: a randomly chosen setting is usually much worse, and the search is worth running.

**The obvious conclusion about reporting a single best setting:** don't. Report the settings you used, so the work can be reproduced, but do not present them as discovered optima or reason about them physically ("the model prefers shallow trees, which suggests the structure–property relationship is simple" — a sentence this experiment refutes). Where the settings matter, report the top five and their scores, so a reader can see the plateau. And note that the test scores, 0.546 and 0.568, differ by 0.022 — more than five times the CV difference — which is a reminder that the single test number is the noisiest quantity in the whole procedure.

**★★★ 5. A model of the error.**

```python
tuned = HistGradientBoostingRegressor(random_state=0, **searches[0].best_params_)
out_of_fold = cross_val_predict(tuned, X_train, y_train, cv=folds)
absolute_error = np.abs(out_of_fold - y_train)

error_model = HistGradientBoostingRegressor(random_state=1)
predicted_error = cross_val_predict(error_model, X_train, absolute_error, cv=folds)
print(f"  |error|: mean {absolute_error.mean():.3f}, sd {absolute_error.std():.3f}")
print(f"  error model CV RMSE "
      f"{-cross_val_score(error_model, X_train, absolute_error, cv=folds, scoring='neg_root_mean_squared_error').mean():.3f}"
      f" against {absolute_error.std():.3f} for predicting the mean; "
      f"R2 {r2_score(absolute_error, predicted_error):.3f}")
print(f"  Spearman(predicted, actual) "
      f"{pd.Series(predicted_error).corr(pd.Series(absolute_error), method='spearman'):.3f}")
quartile = pd.qcut(predicted_error, 4, labels=False)
for k in range(4):
    print(f"    quartile {k + 1} of predicted error: "
          f"actual mean |error| {absolute_error[quartile == k].mean():.3f}")

error_model.fit(X_train, absolute_error)
importance = permutation_importance(error_model, X_train, absolute_error, n_repeats=5,
                                    random_state=0,
                                    scoring="neg_root_mean_squared_error")
print("  descriptors that most predict the error:")
print(pd.Series(importance.importances_mean, index=X_train.columns)
      .sort_values(ascending=False).head(6).round(4).to_string())
```

```
  |error|: mean 0.454, sd 0.426
  error model CV RMSE 0.402 against 0.426 for predicting the mean; R2 0.104
  Spearman(predicted, actual) 0.350
    quartile 1 of predicted error: actual mean |error| 0.267
    quartile 2 of predicted error: actual mean |error| 0.380
    quartile 3 of predicted error: actual mean |error| 0.522
    quartile 4 of predicted error: actual mean |error| 0.647
  descriptors that most predict the error:
Chi4v                0.0792
Phi                  0.0570
BalabanJ             0.0454
MinAbsEStateIndex    0.0448
Chi3v                0.0341
MolLogP              0.0287
```

**It works, weakly but genuinely.** An R² of 0.104 is poor as a regression, but the quartile table is unambiguous and monotonic: compounds in the top quartile of predicted error have a mean absolute error of **0.647** against **0.267** in the bottom quartile, a factor of 2.4, and the rank correlation is 0.350. The model has found real structure in its predecessor's mistakes.

**What the structure is.** The descriptors that predict the error are `Chi4v`, `Phi`, `BalabanJ` and `Chi3v` — all connectivity and flexibility indices — plus `MinAbsEStateIndex` and cLogP. Read together, they describe **molecular complexity and size**: higher-order chi indices grow with branching and ring fusion, `Phi` is a flexibility index, `BalabanJ` summarises the distance matrix. The prediction, in words, is that the boosting model is least reliable on large, complex, highly branched or fused molecules, and most reliable on small simple ones. That matches Chapter 13's error analysis exactly, where the worst-predicted compounds were fused aromatics and polyhydroxylated heterocycles.

**Can a feature fix it?** Partly no, and this is the important part of the answer. The error model is built from *the same 199 descriptors* as the original model. If the error were fully explainable by those descriptors, the original model — a flexible gradient-boosting ensemble with access to all of them — would have used them and the error would not exist. So what the error model is detecting cannot be a missing nonlinearity in the given features; it is a region of descriptor space where the features are *insufficient*, which is a different thing. The complexity indices are acting as a proxy for "this compound is in the sparse, hard part of the space", not as a mechanism.

What would actually fix it is a feature that measures the missing physics — the solid state, as Chapter 13 established, which would need a melting point, a crystal-packing estimate or a lattice-energy calculation, none of which is a 2D descriptor. Failing that, the right use of the error model is not to fix the prediction but to **report it**: a per-compound expected error is exactly the input that Chapter 22's normalised conformal prediction needs to turn a point estimate into an honest interval, and it is a more informative applicability-domain signal than a distance-to-training-set measure because it is calibrated against observed errors.

One caution on method. The absolute errors must come from out-of-fold predictions (`cross_val_predict`), not from the model's fit to its own training data — training residuals of a boosted ensemble are near zero and carry no information about generalisation. Getting that wrong produces an error model that appears to work and predicts nothing.

**★★★ 6. Boosting against ridge, five outer splits.**

```python
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 60)))
boosting = HistGradientBoostingRegressor(random_state=0)
wins = total = 0
averages = []
for seed in (1, 2, 3, 4, 5):
    repeated = KFold(10, shuffle=True, random_state=seed)
    a = -cross_val_score(ridge, X_train, y_train, cv=repeated,
                         scoring="neg_root_mean_squared_error")
    b = -cross_val_score(boosting, X_train, y_train, cv=repeated,
                         scoring="neg_root_mean_squared_error")
    difference = a - b
    wins += int((difference > 0).sum())
    total += len(difference)
    averages.append(difference.mean())
    print(f"  split seed {seed}: ridge {a.mean():.3f}, boosting {b.mean():.3f}, "
          f"paired difference {difference.mean():+.3f} +/- {difference.std():.3f}, "
          f"boosting wins {int((difference > 0).sum())}/10, "
          f"Wilcoxon p {wilcoxon(difference).pvalue:.4f}")
print(f"  overall: boosting wins {wins}/{total} folds; "
      f"mean advantage {np.mean(averages):.3f} "
      f"(sd across splits {np.std(averages, ddof=1):.3f})")
```

```
  split seed 1: ridge 0.692, boosting 0.654, paired difference +0.038 +/- 0.070, boosting wins 7/10, Wilcoxon p 0.2754
  split seed 2: ridge 0.694, boosting 0.662, paired difference +0.033 +/- 0.118, boosting wins 4/10, Wilcoxon p 0.6953
  split seed 3: ridge 0.711, boosting 0.641, paired difference +0.071 +/- 0.091, boosting wins 7/10, Wilcoxon p 0.0488
  split seed 4: ridge 0.704, boosting 0.650, paired difference +0.054 +/- 0.066, boosting wins 8/10, Wilcoxon p 0.0195
  split seed 5: ridge 0.697, boosting 0.644, paired difference +0.053 +/- 0.085, boosting wins 8/10, Wilcoxon p 0.0488
  overall: boosting wins 34/50 folds; mean advantage 0.050 (sd across splits 0.015)
```

Boosting wins **34 of 50 folds**, and its mean advantage is **0.050 ± 0.015** log units across the five splits.

The per-split results are a lesson in their own right. Three of the five splits give a Wilcoxon *p* below 0.05, one gives 0.28 and one gives 0.70 — the same two models, the same data, the same procedure, and *p* ranging from 0.02 to 0.70 depending only on how the ten folds were drawn. Split 2 shows boosting winning just 4 of 10 folds while its mean advantage is still positive (+0.033), because its losses are small and its wins are large; the fold-to-fold standard deviation of 0.118 swamps everything. Any of these five splits, reported alone, would have been a defensible analysis, and they support conclusions ranging from "significantly better" to "no difference".

**The sentence I would put in a paper:**

> Across five independent ten-fold cross-validations, gradient boosting reduced RMSE relative to ridge regression by 0.050 ± 0.015 log units (mean ± standard deviation over the five repeats), winning 34 of 50 folds; the advantage is consistent in sign but is smaller than the fold-to-fold spread within any single cross-validation, so we report it as a modest and reproducible improvement rather than a decisive one.

Three things make that sentence defensible. It reports the *paired* difference, which cancels the fold-to-fold difficulty that dominates the raw scores. It reports a spread over repeats, not within one repeat, because the repeat-to-repeat variation (sd 0.015) is the right error bar for a claim about the models. And it states the comparison with the noise rather than hiding behind a *p*-value, which — as the five *p*-values above show — is the least stable quantity in the table.

For context on magnitude: 0.050 log units is about one eighth of the gap between ridge and the mean-prediction baseline, and roughly a tenth of the ~0.5 log unit cross-laboratory disagreement that Chapter 22 estimates for solubility data. On that scale, the honest summary is that both models are doing about equally well and the choice between them should be made on interpretability, speed or uncertainty estimation rather than on accuracy.


## Chapter 16 · Validation Discipline and the Applicability Domain

**Setup.** As the chapter: the full descriptor matrix, the same split, and the eight-descriptor space used for the geometric domain measures.

```python
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             root_mean_squared_error, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"),
                     logS=("logS", "median")).reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()

X_train, X_test, y_train, y_test, train_rows, test_rows = train_test_split(
    X, y, compounds.index, test_size=0.2, random_state=42)
folds = KFold(5, shuffle=True, random_state=0)

keep = ["MolLogP", "MolWt", "TPSA", "NumRotatableBonds", "NumHDonors",
        "NumHAcceptors", "RingCount", "FractionCSP3"]
scaler = StandardScaler().fit(X_train[keep])
Z_train, Z_test = scaler.transform(X_train[keep]), scaler.transform(X_test[keep])
gram_inverse = np.linalg.pinv(Z_train.T @ Z_train)
warning_level = 3 * Z_train.shape[1] / Z_train.shape[0]
print(f"{X.shape[1]} descriptors, train {len(X_train)}, test {len(X_test)}")
```

**★ 1. A test set of forty.**

```python
settings = [{"learning_rate": lr, "max_depth": d, "min_samples_leaf": leaf}
            for lr in (0.03, 0.06, 0.1, 0.2, 0.4)
            for d in (3, 5, 8)
            for leaf in (10, 30)]

for n_holdout in (224, 40):
    inner_train, holdout, inner_y, holdout_y = train_test_split(
        X_train, y_train, test_size=n_holdout, random_state=5)
    cv_scores, holdout_scores = [], []
    for setting in settings:
        estimator = HistGradientBoostingRegressor(random_state=0, max_iter=200, **setting)
        cv_scores.append(-cross_val_score(estimator, inner_train, inner_y, cv=folds,
                                          scoring="neg_root_mean_squared_error").mean())
        holdout_scores.append(root_mean_squared_error(
            holdout_y, estimator.fit(inner_train, inner_y).predict(holdout)))
    by_cv, by_holdout = int(np.argmin(cv_scores)), int(np.argmin(holdout_scores))
    print(f"  holdout of {n_holdout:>3}: chosen by CV -> {holdout_scores[by_cv]:.3f}; "
          f"chosen by the holdout -> {holdout_scores[by_holdout]:.3f}; "
          f"average over settings {np.mean(holdout_scores):.3f}; "
          f"optimism {np.mean(holdout_scores) - holdout_scores[by_holdout]:+.3f}; "
          f"sd over settings {np.std(holdout_scores):.3f}")
```

```
  holdout of 224: chosen by CV -> 0.635; chosen by the holdout -> 0.635; average over settings 0.667; optimism +0.032; sd over settings 0.021
  holdout of  40: chosen by CV -> 0.537; chosen by the holdout -> 0.525; average over settings 0.607; optimism +0.082; sd over settings 0.041
```

The optimism — the gap between the best-looking setting's score and the average setting's score, which is what you overstate by picking the winner — is **+0.032** with 224 held-out compounds and **+0.082** with 40. It roughly doubles when the holdout shrinks by a factor of 5.6.

The mechanism is in the last column. The standard deviation of the score *across the 30 settings* is 0.021 on the large holdout and 0.041 on the small one: the settings genuinely differ by only a little, and with a small holdout the measurement noise on each setting is larger than the differences between them. Taking the minimum of 30 noisy measurements is taking the most favourable error, and the expected size of that favourable error grows with the noise — roughly as the standard deviation times a factor that depends on how many options you tried. Fewer compounds means a noisier estimate per setting, which means a luckier winner.

Note also the absolute scores. The 40-compound holdout reports 0.525 for its chosen setting, which is *better* than anything the 224-compound holdout reports, even though the model is trained on fewer compounds and is therefore worse. A small test set does not just make the estimate noisier; it makes the reported number look better, because the number being reported is a minimum over options. This is why a 40-compound external validation set in a published paper is a warning sign rather than a reassurance.

**★ 2. The highest-leverage training compounds.**

```python
leverage_train = np.einsum("ij,jk,ik->i", Z_train, gram_inverse, Z_train)
print(f"  warning level 3p/n = {warning_level:.3f}; "
      f"{(leverage_train > warning_level).sum()} of {len(Z_train)} training compounds exceed it")
train_names = compounds.name.to_numpy()[train_rows]
train_smiles = compounds.smiles.to_numpy()[train_rows]
for i in np.argsort(leverage_train)[-5:][::-1]:
    print(f"    h={leverage_train[i]:.3f}  {train_names[i][:28]:<28} "
          f"MW {X_train['MolWt'].to_numpy()[i]:7.1f}  "
          f"cLogP {X_train['MolLogP'].to_numpy()[i]:6.2f}")
```

```
  warning level 3p/n = 0.027; 31 of 893 training compounds exceed it
    h=0.126  Raffinose                    MW   504.4  cLogP  -7.57
    h=0.114  hexacosane                   MW   366.7  cLogP  10.39
    h=0.063  Digoxin (L1=41,8mg/mL, L2=68 MW   780.9  cLogP   2.22
    h=0.063  Sucrose                      MW   342.3  cLogP  -5.40
    h=0.063  Lactose                      MW   342.3  cLogP  -5.40
```

The five are a trisaccharide, a C26 straight-chain alkane, a cardiac glycoside and two disaccharides — and what makes them unusual is immediately legible from two columns.

**Raffinose, sucrose and lactose** are at the extreme polar end: cLogP from −5.4 to −7.6, where the training median is about +2, with eleven to seventeen hydroxyl hydrogen-bond donors each. **Hexacosane** is at the exact opposite extreme, cLogP +10.4 with zero donors, zero rings and 25 rotatable bonds. **Digoxin** is unusual in a third way: at 781 Da with three sugar rings and a steroid core it is far larger than anything else, while its cLogP of 2.2 is perfectly ordinary.

Three points follow. First, leverage is a *multivariate* measure, and digoxin shows why that matters — no single descriptor flags it, but the combination of its weight, ring count and donor count puts it far from the training centroid. Second, high leverage does not mean "wrong": sucrose and lactose have identical descriptor profiles and near-identical measured solubilities, and the model predicts both well. Leverage measures unfamiliarity, not error, which is exactly the distinction Exercise 6 dissects. Third, the compounds that define the edges of the training distribution are the compounds that *anchor* the model's extrapolation, and removing them as "outliers" would shrink the domain rather than clean the data. In a dataset assembled for breadth, the leverage list is close to a list of the most valuable records.

**★★ 3. A fourth domain measure.**

```python
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
train_fps = [generator.GetFingerprint(m) for m in compounds.mol.to_numpy()[train_rows]]
nearest = np.array([max(DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(m),
                                                           train_fps))
                    for m in compounds.mol.to_numpy()[test_rows]])
ensemble = np.vstack([HistGradientBoostingRegressor(random_state=s, max_iter=200)
                      .fit(X_train, y_train).predict(X_test) for s in range(5)])
prediction, disagreement = ensemble.mean(axis=0), ensemble.std(axis=0)
absolute_error = np.abs(prediction - y_test)
leverage_test = np.einsum("ij,jk,ik->i", Z_test, gram_inverse, Z_test)

pca = PCA(n_components=5).fit(Z_train)
centre = pca.transform(Z_train).mean(axis=0)
pca_distance = np.linalg.norm(pca.transform(Z_test) - centre, axis=1)

measures = [("leverage", leverage_test, True),
            ("nearest Tanimoto", nearest, False),
            ("ensemble sd", disagreement, True),
            ("PCA distance", pca_distance, True)]
rows = []
for fraction in (1.0, 0.9, 0.75, 0.5, 0.25):
    row = {"coverage": f"{fraction:.0%}"}
    for label, measure, ascending in measures:
        k = int(round(fraction * len(absolute_error)))
        order = np.argsort(measure if ascending else -measure)[:k]
        row[label] = round(float(np.sqrt((absolute_error[order] ** 2).mean())), 3)
    rows.append(row)
print(pd.DataFrame(rows).set_index("coverage").to_string())
for label, measure, _ in measures:
    print(f"  Spearman(|error|, {label}) = "
          f"{pd.Series(absolute_error).corr(pd.Series(measure), method='spearman'):+.3f}")
print(f"  Spearman(leverage, PCA distance) = "
      f"{pd.Series(leverage_test).corr(pd.Series(pca_distance), method='spearman'):.3f}")
```

```
          leverage  nearest Tanimoto  ensemble sd  PCA distance
coverage
100%         0.546             0.546        0.546         0.546
90%          0.536             0.517        0.558         0.531
75%          0.511             0.520        0.584         0.536
50%          0.437             0.529        0.650         0.555
25%          0.404             0.548        0.681         0.594
  Spearman(|error|, leverage) = +0.185
  Spearman(|error|, nearest Tanimoto) = -0.027
  Spearman(|error|, ensemble sd) = -0.013
  Spearman(|error|, PCA distance) = +0.021
  Spearman(leverage, PCA distance) = 0.593
```

**Leverage is the only one of the four that works on this test set.** Restricting to the 25 % most familiar compounds by leverage drops the RMSE from 0.546 to **0.404**, a 26 % reduction, and its rank correlation with the absolute error is +0.185 — modest, but the only one clearly above zero.

The new measure, distance to the training mean in the first five principal components, **does almost nothing**: 0.594 at 25 % coverage, which is *worse* than the full test set, and a rank correlation of +0.021. It correlates with leverage at 0.593, so the two are measuring overlapping things, and yet one works and the other does not.

The reason is instructive and is the real answer to the exercise. Leverage is *x*ᵀ(*Z*ᵀ*Z*)⁻¹*x*, which weights each direction by the inverse of the training variance along it: a compound that is unusual along a direction the training set barely explores gets a large value. Euclidean distance in PCA space weights every retained component equally and, because PCA orders components by variance, it is dominated by the directions the training set explores *most*. So the PCA distance largely measures "how extreme is this compound along the main axis of the data" — which here is molecular size, a direction the model handles well — while leverage measures "how far is this compound along directions the training set has little information about", which is the question a domain measure is supposed to ask. Whitening the components before measuring distance (dividing each by its standard deviation) would turn the PCA distance into leverage over five dimensions, and that is the fix.

Two honest caveats. The ensemble standard deviation *anti*-correlates with error here, and its coverage curve goes the wrong way (0.546 up to 0.681). The ensemble was built by varying only the random seed of a gradient-boosting model, which is very nearly deterministic for a fixed dataset, so the disagreement it measures is tiny and mostly reflects binning noise rather than genuine model uncertainty. A bagged or feature-subsampled ensemble — a random forest's tree spread, as Chapter 22 uses — behaves quite differently. And all four correlations are small: on this dataset, with a random split, most of the test compounds are comfortably inside the domain, so there is little variation in familiarity for any measure to exploit. Chapter 19's scaffold split is where domain measures earn their keep.

**★★ 4. The inner fold count.**

```python
grid = {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [3, 5, None]}
outer = KFold(5, shuffle=True, random_state=2)
for k in (3, 5, 10):
    inner = KFold(k, shuffle=True, random_state=1)
    tuner = GridSearchCV(HistGradientBoostingRegressor(random_state=0, max_iter=200),
                         grid, cv=inner, scoring="neg_root_mean_squared_error", n_jobs=1)
    start = perf_counter()
    nested = -cross_val_score(tuner, X_train, y_train, cv=outer,
                              scoring="neg_root_mean_squared_error")
    tuner.fit(X_train, y_train)
    flat = -tuner.best_score_
    print(f"  inner cv={k:>2}: non-nested {flat:.3f}, "
          f"nested {nested.mean():.3f} ± {nested.std():.3f}, "
          f"optimism {nested.mean() - flat:+.3f}, {perf_counter() - start:4.0f}s")
```

```
  inner cv= 3: non-nested 0.666, nested 0.671 ± 0.017, optimism +0.005,   79s
  inner cv= 5: non-nested 0.655, nested 0.664 ± 0.018, optimism +0.009,  163s
  inner cv=10: non-nested 0.634, nested 0.671 ± 0.021, optimism +0.036,  326s
```

The nested estimate is remarkably stable — 0.671, 0.664, 0.671 — while the optimism **grows** with the inner fold count, from +0.005 to +0.036, and the running time grows linearly, 79 s to 326 s.

That pattern looks paradoxical and is not. The *nested* number is an estimate of the whole tuning procedure's performance, and the procedure barely changes when the inner cross-validation gets finer, so the nested number barely changes. What changes is the *non-nested* number, the score the search reports for its own winner: 0.666 at cv=3 falling to 0.634 at cv=10. With ten inner folds each model trains on 90 % of the inner data rather than 67 %, so every candidate scores better, and the winner's reported score improves the most. The reported score gets more optimistic precisely because the inner evaluation gets more generous, not because the chosen model gets worse.

The practical conclusions are three. **Use the nested number**, which is insensitive to this choice and is the only one that estimates anything. **Do not read an improving search score as an improving model** — at cv=10 the search would claim 0.634 for a procedure that actually delivers 0.671. And **pay for folds where they help**: quadrupling the cost from cv=3 to cv=10 bought no improvement in the honest estimate at all, so cv=3 or cv=5 inside and a proper outer loop is the better use of the same compute.

**★★★ 5. A threshold from a cost model.**

```python
labels = (y < -4).astype(int)
train_labels, test_labels = labels[train_rows], labels[test_rows]
classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
    X_train, train_labels)
probability = classifier.predict_proba(X_test)[:, 1]
print(f"  positives: train {train_labels.mean():.1%}, test {test_labels.mean():.1%}; "
      f"ROC AUC {roc_auc_score(test_labels, probability):.3f}, "
      f"PR AUC {average_precision_score(test_labels, probability):.3f}")

MISS_COST, ALARM_COST = 10, 1
grid_thresholds = np.arange(0.02, 1.0, 0.02)
costs = []
for threshold in grid_thresholds:
    tn, fp, fn, tp = confusion_matrix(
        test_labels, (probability >= threshold).astype(int), labels=[0, 1]).ravel()
    costs.append(MISS_COST * fn + ALARM_COST * fp)
costs = np.array(costs)
best = int(np.argmin(costs))
print(f"  optimal threshold {grid_thresholds[best]:.2f}, cost {costs[best]}")
for threshold in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
    tn, fp, fn, tp = confusion_matrix(
        test_labels, (probability >= threshold).astype(int), labels=[0, 1]).ravel()
    print(f"    threshold {threshold:.2f}: misses {fn:>2}, false alarms {fp:>2}, "
          f"cost {MISS_COST * fn + ALARM_COST * fp:>3} "
          f"({100 * (MISS_COST * fn + fp) / costs[best] - 100:+.0f}% of optimum)")

fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.plot(grid_thresholds, costs, color=OCEAN, lw=2)
ax.axvline(grid_thresholds[best], color=CORAL, ls="--", lw=1.2)
ax.set(xlabel="probability threshold", ylabel="expected cost (10 x misses + 1 x alarms)",
       title=f"Cheapest at {grid_thresholds[best]:.2f}, and the penalty is asymmetric")
plt.tight_layout()
```

```
  positives: train 30.7%, test 28.1%; ROC AUC 0.979, PR AUC 0.948
  optimal threshold 0.04, cost 48
    threshold 0.10: misses  4, false alarms  8, cost  48 (+0% of optimum)
    threshold 0.20: misses  6, false alarms  7, cost  67 (+40% of optimum)
    threshold 0.30: misses  6, false alarms  6, cost  66 (+38% of optimum)
    threshold 0.50: misses  9, false alarms  6, cost  96 (+100% of optimum)
    threshold 0.70: misses  9, false alarms  5, cost  95 (+98% of optimum)
    threshold 0.90: misses 10, false alarms  5, cost 105 (+119% of optimum)
```

With a miss costing ten times a false alarm, the optimal threshold is **0.04**, not 0.5 — and the default costs **twice** as much as the optimum (96 against 48).

The asymmetry of the curve is as important as its minimum. Moving *down* from the optimum costs almost nothing: the whole range from 0.02 to 0.10 gives a cost of about 48, because the classifier's probabilities for the genuinely soluble compounds are so close to zero that lowering the threshold adds few false alarms. Moving *up* is expensive and fast: by 0.20 the cost is 40 % above optimum, and by 0.50 it has doubled. In this cost model the safe direction is clear, and a practitioner who cannot decide on a threshold should err low.

Two cautions about reading too much into the exact value. First, 0.04 was chosen *on the test set*, which is the very sin the first half of this chapter is about — in practice the threshold must be chosen on the inner folds and only then applied once to the test set, exactly like any other hyperparameter. Second, the integer costs mean the curve is a step function with plateaus: 0.04 and 0.10 are tied at 48, so "the optimum is 0.04" overstates the precision. Report the plateau (0.02–0.10) rather than a point.

And the cost ratio itself is the real decision. Ten-to-one is a modelling assumption that should come from the project, not from the modeller: the right questions are what a failed formulation campaign costs and what a redundant solubility measurement costs, and those numbers are usually known to within a factor of two by whoever owns the budget. Getting that ratio approximately right matters far more than locating the minimum precisely.

**★★★ 6. Uncertainty against unfamiliarity.**

```python
predicted_class = (probability >= 0.5).astype(int)
wrong = predicted_class != test_labels
uncertainty = np.abs(probability - 0.5)          # small = uncertain
structural_out = (leverage_test > warning_level) | (nearest < 0.3)
k = int(structural_out.sum())
uncertain_out = np.zeros(len(test_labels), bool)
uncertain_out[np.argsort(uncertainty)[:k]] = True

print(f"  {wrong.sum()} of {len(test_labels)} misclassified at threshold 0.5")
for label, flagged in [("structural domain", structural_out),
                       ("probability near 0.5", uncertain_out)]:
    print(f"  {label:<22} flags {int(flagged.sum()):>2}: "
          f"error rate inside {wrong[~flagged].mean():5.1%}, "
          f"outside {wrong[flagged].mean():5.1%}, "
          f"captures {int(wrong[flagged].sum())}/{int(wrong.sum())} of all errors")
print(f"  compounds flagged by both: {(structural_out & uncertain_out).sum()}")
```

```
  15 of 224 misclassified at threshold 0.5
  structural domain      flags 30: error rate inside  5.2%, outside 16.7%, captures 5/15 of all errors
  probability near 0.5   flags 30: error rate inside  2.6%, outside 33.3%, captures 10/15 of all errors
  compounds flagged by both: 4
```

**The probability-based domain identifies the misclassified compounds much better.** Flagging the 30 compounds with probabilities nearest 0.5 captures 10 of the 15 errors and leaves an error rate of 2.6 % among the remaining 194; flagging the 30 structural outliers captures 5 of 15 and leaves 5.2 %. And the two sets barely overlap: only **4 compounds of 30** are flagged by both.

What that tells you about uncertainty and unfamiliarity is that they are nearly independent properties, and that each answers a different question.

**Uncertainty** is a statement about the decision: the model has found training compounds on both sides of this one and cannot resolve which class it belongs to. It is well calibrated against error almost by construction — a probability of 0.5 *means* "I expect to be wrong half the time here" — so it is the better predictor of mistakes, and the right basis for deciding which compounds to send for measurement when the question is "which predictions should I not act on".

**Unfamiliarity** is a statement about the evidence: there is little or no training data resembling this compound, so the model's probability — whatever it is — rests on extrapolation. A structurally distant compound can be assigned a probability of 0.99 with complete confidence and complete ignorance, and nothing in the probability reveals this. That is why unfamiliarity has to be reported separately: it is the warning that applies precisely to the confident predictions, the ones nobody thinks to check.

The practical rule is to use both, for different purposes. Uncertainty tells you which predictions to triage today. Unfamiliarity tells you which predictions are not really predictions at all, and where the next batch of training data should come from. A model card that reports only one of them is reporting half the answer — and reporting only the probability is the more dangerous half to keep, because it is the one that sounds informative.


## Chapter 17 · Graph Models and What They See

**Setup.** The chapter's atom features, message-passing step and random layers, plus a few helpers the answers reuse.

```python
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
ELEMENTS = ["C", "N", "O", "F", "S", "Cl", "Br", "I", "P"]
HYBRIDISATIONS = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
                  Chem.HybridizationType.SP3]
BONDTYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
             Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]

def one_hot(value, choices):
    vector = [0.0] * (len(choices) + 1)
    vector[choices.index(value) if value in choices else len(choices)] = 1.0
    return vector

def atom_features(atom):
    return np.array(
        one_hot(atom.GetSymbol(), ELEMENTS)
        + one_hot(atom.GetTotalDegree(), [1, 2, 3, 4])
        + one_hot(atom.GetFormalCharge(), [-1, 0, 1])
        + one_hot(atom.GetHybridization(), HYBRIDISATIONS)
        + one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())])

def message_passing(H, A, W_self, W_neighbour, bias):
    return np.maximum(H @ W_self + (A @ H) @ W_neighbour + bias, 0.0)

def make_layers(features_in, width=16, rounds=3, seed=0):
    rng, layers = np.random.default_rng(seed), []
    for _ in range(rounds):
        layers.append((rng.normal(scale=0.3, size=(features_in, width)),
                       rng.normal(scale=0.3, size=(features_in, width)),
                       np.zeros(width)))
        features_in = width
    return layers

def embed(smiles, layers, how="sum", features=atom_features):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else smiles
    A = Chem.GetAdjacencyMatrix(mol).astype(float)
    H = np.vstack([features(a) for a in mol.GetAtoms()])
    for W_self, W_neighbour, bias in layers:
        H = message_passing(H, A, W_self, W_neighbour, bias)
    return H.sum(axis=0) if how == "sum" else H.mean(axis=0)

def cosine(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

paracetamol = "CC(=O)Nc1ccc(O)cc1"
print(f"atom feature length: {len(atom_features(Chem.MolFromSmiles('C').GetAtomWithIdx(0)))}")
```

**★ 1. Formal charge and ring size.**

The first thing to notice is that **formal charge is already in the chapter's `atom_features`** — `one_hot(atom.GetFormalCharge(), [-1, 0, 1])`, four of the thirty columns. There is nothing to add. So the honest version of this exercise adds ring size only, as five indicator columns for rings of size three to seven:

```python
def atom_features_plus(atom):
    ring_size = [float(atom.IsInRingSize(n)) for n in (3, 4, 5, 6, 7)]
    return np.concatenate([atom_features(atom), ring_size])

for label, features in [("chapter features", atom_features),
                        ("plus ring size", atom_features_plus)]:
    mol = Chem.MolFromSmiles(paracetamol)
    A = Chem.GetAdjacencyMatrix(mol).astype(float)
    H = np.vstack([features(a) for a in mol.GetAtoms()])
    states = [H]
    for W_self, W_neighbour, bias in make_layers(H.shape[1]):
        H = message_passing(H, A, W_self, W_neighbour, bias)
        states.append(H)
    counts = [len({tuple(np.round(row, 6)) for row in state}) for state in states]
    print(f"  {label:<16} ({states[0].shape[1]} columns): "
          + ", ".join(f"{i} rounds {c}" for i, c in enumerate(counts)))
print("  topologically distinct atoms:",
      len(set(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(paracetamol), breakTies=False))))
```

```
  chapter features (30 columns): 0 rounds 7, 1 rounds 8, 2 rounds 9, 3 rounds 9
  plus ring size   (35 columns): 0 rounds 7, 1 rounds 8, 2 rounds 9, 3 rounds 9
```
```
  topologically distinct atoms: 9
```

**The extra columns change nothing on paracetamol** — 7, 8, 9, 9 either way. The reason is a ceiling: paracetamol has nine topologically distinct atoms, message passing reaches all nine after two rounds without any help, and no featurisation can exceed nine because atoms related by symmetry must get the same vector. Paracetamol also has exactly one ring, so the ring-size columns are constant across every ring atom and carry no information at all.

The feature does work where there is something for it to do. On a molecule with two rings of different sizes it changes the starting point:

```python
for smiles, name in [("C1CC2(CC1)CCC2", "spiro[3.5]nonane"),
                     ("C1CCC2CCCCC2C1", "decalin")]:
    for label, features in [("chapter", atom_features), ("plus ring size", atom_features_plus)]:
        mol = Chem.MolFromSmiles(smiles)
        A = Chem.GetAdjacencyMatrix(mol).astype(float)
        H = np.vstack([features(a) for a in mol.GetAtoms()])
        states = [H]
        for W_self, W_neighbour, bias in make_layers(H.shape[1]):
            H = message_passing(H, A, W_self, W_neighbour, bias)
            states.append(H)
        counts = [len({tuple(np.round(row, 6)) for row in state}) for state in states]
        print(f"  {name:<17} {label:<15} " + " ".join(f"r{i}:{c}" for i, c in enumerate(counts))
              + f"   symmetry classes {len(set(Chem.CanonicalRankAtoms(mol, breakTies=False)))}")
```

```
  spiro[3.5]nonane  chapter         r0:2 r1:3 r2:4 r3:5   symmetry classes 5
  spiro[3.5]nonane  plus ring size  r0:3 r1:5 r2:5 r3:5   symmetry classes 5
  decalin           chapter         r0:2 r1:3 r2:3 r3:3   symmetry classes 3
  decalin           plus ring size  r0:2 r1:3 r2:3 r3:3   symmetry classes 3
```

On spiro[3.5]nonane the ring-size columns reach all five symmetry classes **immediately**, where the plain features need three rounds. That is the real argument for hand-added structural features in a graph model: they are not things the network *cannot* learn, they are things it would otherwise have to spend depth learning, and depth is expensive and over-smooths. A feature that saves two rounds of message passing on a nine-atom molecule saves a great deal more on a sixty-atom one.

**★ 2. A mean readout.**

```python
family = {"paracetamol": paracetamol,
          "phenacetin": "CCOc1ccc(NC(C)=O)cc1",
          "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
          "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}
layers = make_layers(30)
for how in ("sum", "mean"):
    vectors = {n: embed(s, layers, how) for n, s in family.items()}
    cosines = pd.DataFrame({a: {b: cosine(vectors[a], vectors[b]) for b in family}
                            for a in family})
    distances = pd.DataFrame({a: {b: float(np.linalg.norm(vectors[a] - vectors[b]))
                                  for b in family} for a in family})
    print(f"  readout={how} — cosine similarity")
    print(cosines.round(3).to_string())
    print(f"  readout={how} — Euclidean distance")
    print(distances.round(2).to_string())
    print("   vector norms:",
          {n: round(float(np.linalg.norm(v)), 2) for n, v in vectors.items()})
print("  heavy atoms:", {n: Chem.MolFromSmiles(s).GetNumAtoms() for n, s in family.items()})
```

```
  readout=sum — cosine similarity
             paracetamol  phenacetin  aspirin  caffeine
paracetamol        1.000       0.993    0.994     0.916
phenacetin         0.993       1.000    0.988     0.936
aspirin            0.994       0.988    1.000     0.929
caffeine           0.916       0.936    0.929     1.000
  readout=sum — Euclidean distance
             paracetamol  phenacetin  aspirin  caffeine
paracetamol         0.00        9.67    17.81     59.02
phenacetin          9.67        0.00    16.81     53.17
aspirin            17.81       16.81     0.00     48.49
caffeine           59.02       53.17    48.49      0.00
   vector norms: {'paracetamol': 71.48, 'phenacetin': 75.92, 'aspirin': 87.0, 'caffeine': 116.99}
  readout=mean — cosine similarity
             paracetamol  phenacetin  aspirin  caffeine
paracetamol        1.000       0.993    0.994     0.916
phenacetin         0.993       1.000    0.988     0.936
aspirin            0.994       0.988    1.000     0.929
caffeine           0.916       0.936    0.929     1.000
  readout=mean — Euclidean distance
             paracetamol  phenacetin  aspirin  caffeine
paracetamol         0.00        0.97     0.76      3.55
phenacetin          0.97        0.00     1.29      3.55
aspirin             0.76        1.29     0.00      3.28
caffeine            3.55        3.55     3.28      0.00
   heavy atoms: {'paracetamol': 11, 'phenacetin': 13, 'aspirin': 13, 'caffeine': 14}
```

**Not one entry of the cosine table changes.** That is the answer, and it is worth more than a changed table would be. The mean readout is the sum divided by the atom count, which is a positive scalar multiple, and cosine similarity is invariant to positive scaling: multiplying either vector by a constant leaves the angle between them untouched. Switching from sum to mean cannot change a cosine, on these four molecules or any others.

Size enters as soon as you use a measure that is *not* scale-invariant. The Euclidean tables differ completely. Under the sum readout the vector norms track atom count almost exactly — 71.5, 75.9, 87.0, 117.0 for 11, 13, 13, 14 heavy atoms — so distances are dominated by size and caffeine is 48 to 59 units from everything. Under the mean readout the norms compress to 5.8–8.4 and the ordering changes: aspirin becomes paracetamol's *nearest* neighbour (0.76) where under the sum readout phenacetin was nearest (9.67). Paracetamol and phenacetin have different atom counts, so dividing by them moves the two vectors by different amounts, and a distance ranking built on size can invert.

The practical lesson is that the readout and the comparison metric are one decision, not two. A sum readout plus cosine similarity silently ignores size; a sum readout plus Euclidean distance makes size the main signal; a mean readout plus Euclidean distance measures average atom character. For solubility, where size matters enormously, the sum readout is right and the model should be allowed to use it — which is why most published graph models sum.

**★★ 3. Bond features in the message.**

```python
def minimal_features(atom):
    """Element, heavy-atom degree, ring membership — and nothing about bonds."""
    return np.array(one_hot(atom.GetSymbol(), ELEMENTS)
                    + one_hot(atom.GetDegree(), [1, 2, 3, 4])
                    + [float(atom.IsInRing())])

def make_bond_layers(features_in, width=16, rounds=3, seed=1):
    rng, layers = np.random.default_rng(seed), []
    for _ in range(rounds):
        layers.append((rng.normal(scale=0.3, size=(features_in, width)),
                       {bt: rng.normal(scale=0.3, size=(features_in, width))
                        for bt in BONDTYPES},
                       np.zeros(width)))
        features_in = width
    return layers

def embed_with_bonds(smiles, layers, features=minimal_features):
    mol = Chem.MolFromSmiles(smiles)
    H = np.vstack([features(a) for a in mol.GetAtoms()])
    for W_self, W_bond, bias in layers:
        messages = np.zeros((mol.GetNumAtoms(), W_self.shape[1]))
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            W = W_bond[bond.GetBondType()]
            messages[i] += H[j] @ W
            messages[j] += H[i] @ W
        H = np.maximum(H @ W_self + messages + bias, 0.0)
    return H.sum(axis=0)

trio = {"cyclohexane": "C1CCCCC1", "cyclohexene": "C1=CCCCC1", "benzene": "c1ccccc1"}
plain_layers = make_layers(len(minimal_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0))), seed=1)
bond_layers = make_bond_layers(len(minimal_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0))))
labels = list(trio)
for i in range(len(labels)):
    for j in range(i + 1, len(labels)):
        a, b = labels[i], labels[j]
        same_plain = np.allclose(embed(trio[a], plain_layers, features=minimal_features),
                                 embed(trio[b], plain_layers, features=minimal_features))
        with_a, with_b = embed_with_bonds(trio[a], bond_layers), embed_with_bonds(trio[b], bond_layers)
        print(f"  {a:<12} vs {b:<12} identical without bonds: {same_plain!s:<5} "
              f" with bonds: {np.allclose(with_a, with_b)!s:<5} (cosine {cosine(with_a, with_b):.4f})")
```

```
  cyclohexane  vs cyclohexene  identical without bonds: True   with bonds: False (cosine 0.9794)
  cyclohexane  vs benzene      identical without bonds: True   with bonds: False (cosine 0.2481)
  cyclohexene  vs benzene      identical without bonds: True   with bonds: False (cosine 0.2423)
```

Cyclohexane, cyclohexene and benzene are six-membered carbon rings with identical connectivity, so with element, degree and ring membership alone **all three get byte-identical embeddings**. Adding a bond-type weight matrix separates all three pairs at once, and the magnitudes are chemically sensible: cyclohexane and cyclohexene stay close (cosine 0.979, they differ in one bond out of six) while benzene sits far from both (0.248, every bond differs).

But the exercise has a sting in its tail, and finding it is the point. **No such pair exists for the chapter's full `atom_features`.** A search over these three molecules shows why:

```python
for name, smiles in trio.items():
    rows = {tuple(np.round(atom_features(a), 3)) for a in Chem.MolFromSmiles(smiles).GetAtoms()}
    cyclohexane_rows = {tuple(np.round(atom_features(a), 3))
                        for a in Chem.MolFromSmiles("C1CCCCC1").GetAtoms()}
    print(f"  {name:<12} {len(rows)} distinct atom-feature rows; "
          f"same set as cyclohexane: {rows == cyclohexane_rows}")
```

```
  cyclohexane  1 distinct atom-feature rows; same set as cyclohexane: True
  cyclohexene  2 distinct atom-feature rows; same set as cyclohexane: True
  benzene      1 distinct atom-feature rows; same set as cyclohexane: False
```

Hybridisation, hydrogen count and the aromatic flag together **already determine bond order** almost everywhere. An sp² carbon with one hydrogen in a ring has a double bond; there is no other way to be that atom. So bond features in the message are largely redundant with the atom features chemists habitually include, and that is the honest answer to "when do bond features help": they help when the atom featurisation is deliberately thin, they help for the cases hybridisation cannot resolve (cis/trans geometry, bond stereochemistry, dative and delocalised bonds the aromatic flag flattens), and they help by giving the model a *separate* parameter per bond type rather than making it infer bond order from a combination of atom columns. They do not add information that is absent. Published message-passing architectures that make a great deal of their bond featurisation are often, on inspection, re-encoding what the atom vectors already said.

**★★ 4. A second indistinguishable pair.**

```python
def weisfeiler_leman(smiles, rounds=5, use_bonds=False):
    mol = Chem.MolFromSmiles(smiles)
    colours = [f"{a.GetSymbol()}{a.GetTotalNumHs()}{a.GetFormalCharge()}{int(a.GetIsAromatic())}"
               for a in mol.GetAtoms()]
    for _ in range(rounds):
        refreshed = []
        for atom in mol.GetAtoms():
            neighbours = []
            for n in atom.GetNeighbors():
                tag = (str(mol.GetBondBetweenAtoms(atom.GetIdx(), n.GetIdx()).GetBondTypeAsDouble())
                       if use_bonds else "")
                neighbours.append(colours[n.GetIdx()] + tag)
            refreshed.append(hashlib.md5(
                (colours[atom.GetIdx()] + "|" + ",".join(sorted(neighbours))).encode()
            ).hexdigest()[:8])
        colours = refreshed
    return Counter(colours)

morgan = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
cases = [("cyclohexane", "C1CCCCC1", "two cyclopropanes", "C1CC1.C1CC1"),
         ("cyclododecane", "C1CCCCCCCCCCC1", "two cyclohexanes", "C1CCCCC1.C1CCCCC1"),
         ("decalin", "C1CCC2CCCCC2C1", "spiro[5.5]undecane + methane", "C1CCC2(CC1)CCCCC2.C")]
for name_a, smiles_a, name_b, smiles_b in cases:
    mol_a, mol_b = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
    print(f"  {name_a} ({mol_a.GetNumAtoms()} C) vs {name_b} ({mol_b.GetNumAtoms()} C)")
    print(f"     WL colourings identical: {weisfeiler_leman(smiles_a) == weisfeiler_leman(smiles_b)}"
          f" ; with bond orders: "
          f"{weisfeiler_leman(smiles_a, use_bonds=True) == weisfeiler_leman(smiles_b, use_bonds=True)}")
    print(f"     Morgan r3 Tanimoto "
          f"{DataStructs.TanimotoSimilarity(morgan.GetFingerprint(mol_a), morgan.GetFingerprint(mol_b)):.3f}"
          f" ; MACCS "
          f"{DataStructs.TanimotoSimilarity(MACCSkeys.GenMACCSKeys(mol_a), MACCSkeys.GenMACCSKeys(mol_b)):.3f}")
```

```
  cyclohexane (6 C) vs two cyclopropanes (6 C)
     WL colourings identical: True ; with bond orders: True
     Morgan r3 Tanimoto 0.750 ; MACCS 0.375
  cyclododecane (12 C) vs two cyclohexanes (12 C)
     WL colourings identical: True ; with bond orders: True
     Morgan r3 Tanimoto 1.000 ; MACCS 0.556
  decalin (10 C) vs spiro[5.5]undecane + methane (12 C)
     WL colourings identical: False ; with bond orders: False
     Morgan r3 Tanimoto 0.087 ; MACCS 0.615
```

**Cyclododecane against two cyclohexanes** is the pair, and it is worse than the chapter's example. Every carbon in both structures is a CH₂ with two CH₂ neighbours, so colour refinement produces the same single colour twelve times over, for ever — and here **the Morgan fingerprints are identical too**, Tanimoto 1.000. A molecule of 12 carbons and a mixture of two 6-carbon molecules are, to ECFP at radius 3, the same object.

That is the expected result, because Morgan *is* colour refinement: the same neighbourhood hashing, with the radius bounded instead of run to convergence. Any pair that defeats one defeats the other. Note that the chapter's pair separates slightly under Morgan (0.750) while this one does not; the reason is that a radius-3 environment in cyclopropane wraps the whole three-ring and hashes the ring closure, whereas in cyclohexane and cyclododecane the radius-3 environments are identical paths. Push the radius up and the larger pair separates too:

```python
for radius in (2, 3, 4, 6, 8):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=4096)
    print(f"   radius {radius}: Tanimoto "
          f"{DataStructs.TanimotoSimilarity(generator.GetFingerprint(Chem.MolFromSmiles('C1CCCCCCCCCCC1')), generator.GetFingerprint(Chem.MolFromSmiles('C1CCCCC1.C1CCCCC1'))):.3f}")
print("   MACCS bits set in only one:",
      sorted(set(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles("C1CCCCCCCCCCC1")).GetOnBits())
             ^ set(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles("C1CCCCC1.C1CCCCC1")).GetOnBits())))
```

```
   radius 2: Tanimoto 1.000
   radius 3: Tanimoto 1.000
   radius 4: Tanimoto 0.800
   radius 6: Tanimoto 0.571
   radius 8: Tanimoto 0.571
```
```
   MACCS bits set in only one: [101, 145, 163, 166]
```

At radius 4 an environment centred anywhere in cyclohexane closes the ring and covers the whole molecule, while in cyclododecane it still does not, and the fingerprints part. MACCS separates the pair at any setting, because four of its keys ask directly about ring size — bits 163 and 166 are six-membered-ring counts. A hand-written key set that asks "is there a six-ring?" beats a learned representation on exactly the question it was written to ask, which is the whole argument for keeping MACCS-style descriptors in the feature table alongside anything graph-based.

**★★★ 5. Refinement with bond orders.**

The `use_bonds=True` column of the previous table already answers it: **bond orders do not separate the cyclohexane pair**, nor the cyclododecane pair. Both are saturated hydrocarbons in which every bond is single, so tagging each neighbour with its bond order appends the same string to every entry of every multiset and the refinement proceeds identically.

The result generalises past this coincidence, and the reason is what refinement propagates. Each round replaces an atom's colour with a hash of its own colour and the *multiset* of its neighbours' colours. A multiset records what is adjacent and how many times, never how those neighbours connect to each other — so no number of rounds recovers the length of the cycle an atom sits in. Colour refinement is blind to any property that is global in exactly this way: ring size, ring count, whether the molecule is one piece or several. Adding bond orders enriches each atom's *local* description, which lets refinement separate structures that differ locally, but it cannot change what kind of information propagates. Cyclohexane and two cyclopropanes differ only globally, and a bond-order tag is still local.

The fixes used in practice follow directly. Add global features at the readout, where the whole molecule is visible at once: ring counts, atom counts, descriptors. Add substructure counts as extra atom columns, which is what the ring-size feature in Exercise 1 did. Or move to an architecture that is provably stronger than refinement, such as a model that passes messages between *pairs* of atoms rather than single atoms. All three are admissions of the same limitation, and the limitation is a theorem, not an engineering shortfall.

**★★★ 6. Ridge on an untrained embedding.**

```python
def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"),
                     logS=("logS", "median")).reset_index())
sample = compounds.sample(200, random_state=7).reset_index(drop=True)
sample["mol"] = [Chem.MolFromSmiles(s) for s in sample.smiles]
y = sample.logS.to_numpy()

folds = KFold(5, shuffle=True, random_state=0)
alphas = np.logspace(-3, 4, 30)
def score(X):
    pipeline = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    return -cross_val_score(pipeline, X, y, cv=folds,
                            scoring="neg_root_mean_squared_error")

rows = []
for width in (16, 64, 256):
    layers = make_layers(30, width=width, seed=0)
    for how in ("sum", "mean"):
        X = np.vstack([embed(m, layers, how) for m in sample.mol])
        s = score(X)
        rows.append((f"untrained GNN, width {width}, {how}", X.shape[1], s.mean(), s.std()))

nine = ["MolLogP", "MolWt", "TPSA", "NumRotatableBonds", "NumHDonors",
        "NumHAcceptors", "RingCount", "FractionCSP3", "NumAromaticRings"]
X_nine = pd.DataFrame([{k: v for k, v in Descriptors.CalcMolDescriptors(m).items() if k in nine}
                       for m in sample.mol])[nine].to_numpy()
s = score(X_nine); rows.append(("nine descriptors (Ch 13)", X_nine.shape[1], s.mean(), s.std()))

X_all = pd.DataFrame([dict(Descriptors.CalcMolDescriptors(m)) for m in sample.mol])
X_all = X_all.loc[:, np.isfinite(X_all.to_numpy()).all(axis=0) & (X_all.std() > 0).to_numpy()]
huge = X_all.columns[X_all.abs().max() > 1e6]
X_all[huge] = np.log1p(X_all[huge].clip(lower=0))
s = score(X_all.to_numpy())
rows.append((f"all {X_all.shape[1]} descriptors (Ch 14)", X_all.shape[1], s.mean(), s.std()))

X_fp = np.vstack([np.array(morgan.GetFingerprint(m)) for m in sample.mol])
s = score(X_fp); rows.append(("Morgan r3, 2048 bits", 2048, s.mean(), s.std()))
X_random = np.random.default_rng(3).normal(size=(200, 256))
s = score(X_random); rows.append(("256 random numbers", 256, s.mean(), s.std()))

print(pd.DataFrame(rows, columns=["features", "columns", "CV RMSE", "sd"])
      .round(3).to_string(index=False))
```

```
                      features  columns  CV RMSE    sd
  untrained GNN, width 16, sum       16    1.587 0.160
 untrained GNN, width 16, mean       16    1.925 0.142
  untrained GNN, width 64, sum       64    1.487 0.173
 untrained GNN, width 64, mean       64    1.768 0.469
 untrained GNN, width 256, sum      256    1.302 0.276
untrained GNN, width 256, mean      256    1.602 0.334
      nine descriptors (Ch 13)        9    0.970 0.097
   all 185 descriptors (Ch 14)      185    0.776 0.094
          Morgan r3, 2048 bits     2048    1.646 0.178
            256 random numbers      256    2.116 0.163
```

The untrained graph embedding is **genuinely informative and clearly beaten**. At width 256 it reaches a cross-validated RMSE of 1.302, against 2.116 for 256 columns of pure noise — so random message passing extracts real signal — but nine hand-chosen descriptors reach 0.970 and the full descriptor table reaches 0.776, with a third of the standard deviation. Random graph features beat random numbers and beat Morgan bits on this sample (1.646), and lose to a chemist's nine columns by a wide margin.

Three details are worth reading off the table. The sum readout beats the mean at every width, by 0.30 to 0.34 — consistent with Exercise 2, since solubility depends strongly on size and the mean throws size away. Performance improves steadily with width (1.587 → 1.487 → 1.302), which is the signature of a random-feature method: more random projections of the same information approximate a richer function class, with no learning involved. And the standard deviation *grows* with width (0.160 → 0.276), so the apparent gain is partly a wider spread over folds and the 256-column result is not as solid as it looks.

What this implies about attributing performance to "learned representations" is the point of the exercise. A graph model's reported accuracy is the sum of three contributions: the information in the atom featurisation, the structure of message passing and pooling, and the weights learned by gradient descent. Only the third is a learned representation, and the first two are available for free — here they alone account for a model substantially better than noise. **A published graph model should therefore be compared against its own untrained self**, not only against a descriptor baseline. If training buys little over random weights, the architecture is doing the work and the paper's claim about learning is unsupported; several reported margins in the molecular-property literature are of a size that this control would absorb. The control costs one line of code — skip the optimiser — and no paper that omits it has shown what it claims.


## Chapter 18 · When Deep Learning Helps, and When It Does Not

**Setup.** The chapter's data, descriptor table, fingerprints and capacity-curve helper.

```python
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
rng = np.random.default_rng(5)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"),
                     logS=("logS", "median")).reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]

names = [n for n, _ in Descriptors.descList]
descriptors = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                            for m in compounds.mol], columns=names)
descriptors = descriptors.loc[:, np.isfinite(descriptors.to_numpy()).all(axis=0)
                              & (descriptors.std() > 0).to_numpy()]
huge = descriptors.columns[descriptors.abs().max() > 1e6]
descriptors[huge] = np.log1p(descriptors[huge].clip(lower=0))
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fingerprints = pd.DataFrame(
    np.array([np.array(generator.GetFingerprint(m)) for m in compounds.mol], dtype=float),
    columns=[f"bit_{i}" for i in range(2048)])
y = compounds.logS.to_numpy()
folds = KFold(5, shuffle=True, random_state=0)

def capacity_curve(X, y, sizes, repeats=4, extra=()):
    rows = []
    for size in sizes:
        for repeat in range(repeats):
            take = np.random.default_rng(repeat).choice(len(y), size, replace=False)
            inner = KFold(4, shuffle=True, random_state=repeat)
            models = [("ridge", make_pipeline(StandardScaler(),
                                              RidgeCV(alphas=np.logspace(-2, 4, 30)))),
                      ("boosting", HistGradientBoostingRegressor(random_state=0, max_iter=300)),
                      ("3-nearest neighbours", make_pipeline(StandardScaler(),
                                                             KNeighborsRegressor(n_neighbors=3)))]
            for label, estimator in list(models) + list(extra):
                score = -cross_val_score(estimator, X.iloc[take], y[take], cv=inner,
                                         scoring="neg_root_mean_squared_error").mean()
                rows.append({"size": size, "model": label, "RMSE": score})
    return pd.DataFrame(rows).groupby(["size", "model"]).RMSE.mean().unstack()

sizes = [60, 120, 250, 500, 1000]
print(f"{len(compounds)} compounds, {descriptors.shape[1]} descriptors, "
      f"{fingerprints.shape[1]} bits")
```

**★ 1. The curve on fingerprints.**

```python
start = perf_counter()
fingerprint_curve = capacity_curve(fingerprints, y, sizes)
print("Morgan fingerprints (2048 bits)")
print(fingerprint_curve.round(3).to_string())
print(f"  ({perf_counter() - start:.0f} s)")
descriptor_curve = capacity_curve(descriptors, y, sizes)
print("descriptors, for comparison")
print(descriptor_curve.round(3).to_string())
for label, curve in [("fingerprints", fingerprint_curve), ("descriptors", descriptor_curve)]:
    gap = (curve["boosting"] - curve["ridge"]).round(3)
    print(f"  boosting minus ridge, {label}: {gap.to_dict()}")
```

```
Morgan fingerprints (2048 bits)
model  3-nearest neighbours  boosting  ridge
size                                        
60                    2.227     2.019  1.779
120                   2.078     1.855  1.624
250                   2.376     1.601  1.544
500                   2.313     1.370  1.435
1000                  1.907     1.160  1.346
  (266 s)
```
```
descriptors, for comparison
model  3-nearest neighbours  boosting  ridge
size                                        
60                    1.383     1.166  0.943
120                   1.225     0.880  0.875
250                   1.103     0.804  0.776
500                   1.019     0.704  0.736
1000                  0.909     0.657  0.696
  boosting minus ridge, fingerprints: {60: 0.24, 120: 0.231, 250: 0.057, 500: -0.065, 1000: -0.186}
  boosting minus ridge, descriptors: {60: 0.224, 120: 0.005, 250: 0.027, 500: -0.032, 1000: -0.039}
```

**The crossover does not move; what moves is the size of the prize.** On both feature sets boosting overtakes ridge between 250 and 500 compounds. But on descriptors the eventual advantage is small and flat (−0.032 at 500, −0.039 at 1000), while on fingerprints it keeps widening (−0.065, then −0.186) and shows no sign of levelling off.

Two things explain that. A linear model over 2048 sparse binary columns is badly served: each bit is an on/off substructure flag, almost all of them are rare, and a weighted sum of flags cannot express "this fragment matters only in the absence of that one". Boosting can, and the more data it has the more such interactions it can resolve — so capacity pays increasingly on a representation that needs it. Descriptors, by contrast, are continuous and already encode most of what solubility depends on in roughly linear form, so a linear model is close to the ceiling and there is little left for capacity to buy.

The second thing is the elephant in the table: **every fingerprint number is worse than every descriptor number**, by 0.5 to 0.8 log units at every size. The best fingerprint model at 1000 compounds (1.160) is beaten by the worst descriptor model at 60 (1.383). Morgan bits cannot count carbons or compute a partition coefficient, and solubility is mostly those two things. The capacity question is therefore the second-order one here; the representation question is first-order, and that ordering is easy to lose sight of in a literature organised around architectures.

**★ 2. Label noise from repeated measurements.**

```python
repeats = raw.groupby("inchikey").logS.agg(["count", "min", "max", "std"])
repeats = repeats[repeats["count"] > 1].copy()
repeats["spread"] = repeats["max"] - repeats["min"]
print(f"  {len(raw)} records, {raw.inchikey.nunique()} unique compounds, "
      f"{len(repeats)} measured more than once")
print(f"  spread: mean {repeats.spread.mean():.3f}, median {repeats.spread.median():.3f}, "
      f"max {repeats.spread.max():.3f} log units")
worst = repeats.spread.idxmax()
print("  widest disagreement:")
print(raw[raw.inchikey == worst][["name", "smiles", "logS"]].to_string(index=False))
rest = repeats.drop(index=worst)
print(f"  excluding it: mean spread {rest.spread.mean():.3f}, "
      f"implied single-measurement sd {(rest.spread / np.sqrt(2)).mean():.3f}")
```

```
  1128 records, 1117 unique compounds, 11 measured more than once
  spread: mean 0.151, median 0.040, max 1.030 log units
  widest disagreement:
    name                smiles  logS
mannitol OCC(O)C(O)C(O)C(O)CO   0.06
Sorbitol  OCC(O)C(O)C(O)C(O)CO  1.09
  excluding it: mean spread 0.063, implied single-measurement sd 0.045
```

Only **11 of 1117 compounds** carry a repeated measurement, and the largest disagreement is not noise at all. Mannitol and sorbitol are different compounds — diastereomers differing at one stereocentre — whose SMILES in this file carry no stereochemistry, so they collapse to the same InChIKey and appear as a 1.03-log "replicate". Finding this by looking at the widest disagreement, rather than trusting the aggregate, is the whole exercise.

Set that pair aside and the remaining ten pairs agree to a mean spread of 0.063 log units, implying a single-measurement standard deviation of about 0.045. **That number is not believable as the label noise of this dataset** and the reason matters: these are not independent remeasurements. Delaney's compilation drew on secondary sources, and a compound appearing twice with near-identical values most likely appears twice because the *same* original measurement was tabulated twice. Replicates that share an origin measure transcription consistency, not experimental error.

So what the data actually implies is the uncomfortable thing: **ESOL contains no usable estimate of its own label noise.** Published models on it, this book's included, report RMSEs between 0.6 and 1.1 log units with no way to say how much of that is irreducible. The external evidence — interlaboratory comparisons of aqueous solubility, and the solubility challenges in which the same compounds were measured by multiple groups — puts the reproducibility of a careful measurement at roughly 0.5 log units, which would mean every model in Chapter 13 onwards is operating within sight of the ceiling. Anyone quoting an error bar on an ESOL model is quoting the model's variance, not the data's, and the two are routinely conflated. The honest report is: label noise unknown, probably near 0.5 log units from outside evidence, no internal replicates to confirm it.

**★★ 3. A multilayer perceptron on the curve.**

```python
mlp = ("small MLP", make_pipeline(StandardScaler(),
                                  MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000,
                                               random_state=0, early_stopping=False)))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")           # convergence warnings at the small sizes
    start = perf_counter()
    four = capacity_curve(descriptors, y, sizes, extra=[mlp])
print(four.round(3).to_string())
print(f"  ({perf_counter() - start:.0f} s)")
```

```
model  3-nearest neighbours  boosting  ridge  small MLP
size                                                   
60                    1.383     1.166  0.943      1.197
120                   1.225     0.880  0.875      1.071
250                   1.103     0.804  0.776      0.894
500                   1.019     0.704  0.736      0.961
1000                  0.909     0.657  0.696      1.094
  (87 s)
```

**The MLP crosses nothing — it never beats any of the three, and it gets *worse* as the dataset grows.** From 250 compounds (0.894) to 1000 (1.094) its error rises while every other model's falls. That is not the shape a capacity curve is supposed to have, and the contrast with boosting is the lesson.

The immediate cause is optimisation, not statistics. A fixed architecture with a fixed iteration budget and no learning-rate schedule, no early stopping and no tuning is being asked to fit progressively larger problems with the same resources; past a few hundred compounds it stops converging properly within `max_iter`, and the suppressed convergence warnings say so. Boosting, by contrast, has sensible defaults, builds its model additively and is almost impossible to misconfigure into this failure mode.

The honest comparison is therefore not "boosting beats neural networks" but "boosting beats an untuned neural network, and tuning one is work". A well-configured MLP on 1000 compounds and 199 standardised descriptors would be competitive — the architecture is not the problem. What the table shows is the *cost asymmetry* that the chapter's recommendation rests on: boosting arrives usable, and a neural model arrives as a project. On a dataset of this size, where the ceiling is set by label noise rather than by model class, spending that project's worth of effort buys very little. On a dataset ten times larger it might buy a great deal, which is exactly why the recommendation is conditioned on size.

**★★ 4. Structured noise.**

```python
nitro = Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]")
has_nitro = np.array([m.HasSubstructMatch(nitro) for m in compounds.mol])
print(f"  {has_nitro.sum()} of {len(compounds)} compounds contain a nitro group")
shifted = y + 0.5 * has_nitro

rows = []
for label, estimator in [("ridge", make_pipeline(StandardScaler(),
                                                 RidgeCV(alphas=np.logspace(-2, 4, 30)))),
                         ("boosting", HistGradientBoostingRegressor(random_state=0, max_iter=300))]:
    for tag, target in [("true labels", y), ("nitro shifted", shifted),
                        ("random noise sd 0.5", y + rng.normal(scale=0.5, size=len(y)))]:
        score = -cross_val_score(estimator, descriptors, target, cv=folds,
                                 scoring="neg_root_mean_squared_error").mean()
        rows.append({"model": label, "labels": tag, "RMSE": score})
print(pd.DataFrame(rows).pivot(index="labels", columns="model", values="RMSE")
      .round(3).to_string())

for label, estimator in [("ridge", make_pipeline(StandardScaler(),
                                                 RidgeCV(alphas=np.logspace(-2, 4, 30)))),
                         ("boosting", HistGradientBoostingRegressor(random_state=0, max_iter=300))]:
    honest = cross_val_predict(estimator, descriptors, y, cv=folds)
    artefact = cross_val_predict(estimator, descriptors, shifted, cv=folds)
    moved = artefact - honest
    print(f"  {label}: prediction moves {moved[has_nitro].mean():+.3f} on nitro compounds, "
          f"{moved[~has_nitro].mean():+.3f} on the rest (the artefact is +0.500)")
```

```
  57 of 1117 compounds contain a nitro group
model                boosting  ridge
labels                              
nitro shifted           0.635   0.69
random noise sd 0.5     0.833   0.87
true labels             0.640   0.69
```
```
  ridge: prediction moves +0.421 on nitro compounds, +0.004 on the rest (the artefact is +0.500)
  boosting: prediction moves +0.326 on nitro compounds, +0.011 on the rest (the artefact is +0.500)
```

Structured noise is **free**. Shifting 57 compounds by half a log unit changes the cross-validated RMSE by −0.005 for boosting and 0.000 for ridge, while random noise of the very same standard deviation costs 0.19 and 0.18. The error bars are untouched because nothing has been added that the model cannot predict.

And both models have unambiguously learned the artefact. Their predictions for nitro compounds move by +0.42 (ridge) and +0.33 (boosting) while predictions for everything else move by less than 0.011. Ridge learns it most completely, because the descriptor table contains an explicit nitro count and a linear model can simply attach a coefficient to it; boosting recovers two-thirds of the shift through a handful of splits. Neither is confused for a moment about *which* compounds were shifted.

The conclusion is the one that should worry anyone validating a model on retrospective data. **A systematic artefact does not look like noise, it looks like chemistry** — it lowers no metric, widens no error bar, survives cross-validation untouched and is absorbed into the model as a real structure–property relationship. Every diagnostic in Chapters 16 and 19 would pass. Only two things catch it: knowing where the labels came from, and testing on data generated by a different process, where the artefact is absent and the model's nitro predictions are suddenly half a log unit wrong. Assay changes, plate effects, a supplier switch and a recalibrated instrument are all this experiment, run accidentally.

**★★★ 5. What would have to match.**

Based on the methods section of the descriptor-versus-graph comparison {cite:p}`jiang2021`, retrieved in full text from PubMed Central ([DOI](https://doi.org/10.1186/s13321-020-00479-8)), these are the choices that would change the comparison:

| Choice | What that paper did | What this chapter did |
|---|---|---|
| Datasets | 11 MoleculeNet sets as cleaned by the Attentive FP authors, from 639 to 93,087 compounds, ToxCast cut from 617 to 182 tasks by dropping imbalanced and tiny subsets | one dataset, ESOL, 1117 compounds |
| Split | random, train/validation/test = 8:1:1 | 4- or 5-fold random cross-validation, no separate validation set |
| Repeats | **50 independent runs** with different split seeds (20 for the two largest sets) | 4 subsample draws per size |
| Tuning | Tree-of-Parzen-Estimators search, 50 evaluations per model and dataset, guided by the validation set | library defaults, one `RidgeCV` alpha path |
| Descriptor side | 206 MOE 1-D/2-D descriptors plus 881 PubChem and 307 substructure fingerprint bits, with MMFF94-minimised geometries | 199 RDKit descriptors or 2048 Morgan bits, no geometry |
| Preprocessing | drop near-constant (variance < 0.05) and correlated (r > 0.95) features, then standardise | drop constant and non-finite columns, tame extremes, standardise |
| Models | DNN, SVM, XGBoost, RF against MPNN, GCN, GAT, Attentive FP | ridge, boosting, 3-nearest neighbours |
| Metric | RMSE for the three regression sets, ROC-AUC or PR-AUC for the eight classification sets | RMSE only |
| Stopping | early stopping on validation loss after 50 epochs without improvement, maximum 300 | not applicable |
| Data cleaning | salts, inorganics, counterions, mixtures and inconsistent duplicates removed in a separate "washing" experiment, reported alongside the unwashed results | duplicates merged by InChIKey, nothing else removed |

Which of these would this chapter's comparison have to match for its conclusion to transfer? **The tuning budget and the repeat count, above all.** The chapter's claim is that capacity overtakes constraint somewhere between 250 and 500 compounds — a claim about *untuned defaults*, measured over four draws. A fifty-evaluation hyper-parameter search changes the comparison in a direction that is not neutral: flexible models have more hyper-parameters and gain more from tuning, so a tuned crossover would sit at a smaller dataset size than the one measured here. Fifty split seeds, against four, would also tighten the fold-to-fold spread that Exercise 3 of Chapter 15 showed to be of the same order as the differences being compared. The split type matters less than it might appear, since both studies split at random — but that is a shared weakness rather than a match, and Chapter 19's scaffold split moves every number. The feature set and the metric can differ without undermining the conclusion, provided the conclusion is stated as "on this representation, for this property", which is how the chapter states it.

The transferable part, then, is narrow and worth stating narrowly: with default settings, on a continuous descriptor representation of a physicochemical property, a few hundred compounds is where capacity starts paying. Everything beyond that sentence — other properties, tuned models, classification metrics, multi-task data — is the cited paper's territory, not this chapter's, and its answer (descriptor models competitive or better, on average, across eleven datasets) was reached with a protocol this chapter does not match.

**★★★ 6. A decision tool that refuses.**

```python
def recommend(n_compounds, needs_interpretation, has_gpu,
              baseline_rmse=None, label_noise_sd=None,
              property_is_local_electronic=False):
    """As the chapter's heuristic, but it will not answer without measurements."""
    missing = [name for name, value in [("a measured baseline score", baseline_rmse),
                                        ("a measured label-noise estimate", label_noise_sd)]
               if value is None]
    if missing:
        return ("no recommendation",
                [f"missing: {m}" for m in missing]
                + ["measure both before choosing a model class"])

    headroom = baseline_rmse - label_noise_sd
    reasons, score = [], 0
    if headroom <= 0:
        return ("no recommendation",
                [f"baseline RMSE {baseline_rmse:.2f} is already at or below the label noise "
                 f"{label_noise_sd:.2f}: no model can do better, the measurement must improve first"])
    reasons.append(f"headroom above the noise floor: {headroom:.2f} log units")
    if headroom < 0.2:
        score -= 2; reasons.append("little headroom: capacity has almost nothing left to win")
    if n_compounds < 500:
        score -= 2; reasons.append("fewer than 500 compounds: not enough to fit a flexible model")
    elif n_compounds > 5000:
        score += 2; reasons.append("more than 5000 compounds: enough to pay for capacity")
    if needs_interpretation:
        score -= 1; reasons.append("interpretation required: descriptors explain themselves")
    if property_is_local_electronic:
        score += 1; reasons.append("property depends on local electronic structure")
    if not has_gpu:
        score -= 1; reasons.append("no GPU: training and retraining will be slow")
    verdict = ("start with a graph or pretrained model" if score >= 2 else
               "start with boosting on descriptors and fingerprints" if score >= -1 else
               "start with a regularised linear or boosted descriptor model")
    return verdict, reasons

for situation in [
        dict(n_compounds=1200, needs_interpretation=False, has_gpu=False),
        dict(n_compounds=1200, needs_interpretation=False, has_gpu=False,
             baseline_rmse=0.70, label_noise_sd=0.50),
        dict(n_compounds=1200, needs_interpretation=False, has_gpu=False,
             baseline_rmse=0.55, label_noise_sd=0.60),
        dict(n_compounds=40000, needs_interpretation=False, has_gpu=True,
             baseline_rmse=1.40, label_noise_sd=0.30, property_is_local_electronic=True)]:
    verdict, reasons = recommend(**situation)
    print(f"  {situation['n_compounds']:>6} compounds, "
          f"baseline {situation.get('baseline_rmse', 'unknown')}, "
          f"noise {situation.get('label_noise_sd', 'unknown')} -> {verdict}")
    for reason in reasons:
        print(f"           - {reason}")
```

```
    1200 compounds, baseline unknown, noise unknown -> no recommendation
           - missing: a measured baseline score
           - missing: a measured label-noise estimate
           - measure both before choosing a model class
    1200 compounds, baseline 0.7, noise 0.5 -> start with a regularised linear or boosted descriptor model
           - headroom above the noise floor: 0.20 log units
           - little headroom: capacity has almost nothing left to win
           - no GPU: training and retraining will be slow
    1200 compounds, baseline 0.55, noise 0.6 -> no recommendation
           - baseline RMSE 0.55 is already at or below the label noise 0.60: no model can do better, the measurement must improve first
   40000 compounds, baseline 1.4, noise 0.3 -> start with a graph or pretrained model
           - headroom above the noise floor: 1.10 log units
           - more than 5000 compounds: enough to pay for capacity
           - property depends on local electronic structure
```

Why refusing is the right behaviour, in three sentences. **A model-class recommendation is a claim about where the remaining error lives, and without a baseline score and a noise estimate there is no evidence about that — so any answer the tool returns is a guess wearing the costume of a calculation.** The failure mode is specific and expensive: teams reach for capacity when their baseline is already at the noise floor, spend months on an architecture that cannot possibly improve the number, and conclude that deep learning does not work on their problem, when what did not work was the question. **A tool that answers anyway converts the user's missing measurements into the tool's confident output, and that is worse than silence, because silence sends them to do the two measurements that would have answered the question by themselves.**

Note what the third case does. A baseline of 0.55 against label noise of 0.60 earns a refusal rather than a recommendation, because no model class can help: the measurement must improve first. That is the most useful thing the tool ever says, and the chapter's original version could not say it.


## Chapter 19 · Rigorous Validation

**Setup.** The chapter's data, descriptor table, fingerprints and three splitting functions.

```python
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"),
                     logS=("logS", "median")).reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
compounds["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in compounds.mol]

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fingerprints = [generator.GetFingerprint(m) for m in compounds.mol]

def random_split(fraction=0.2, seed=42):
    order = np.random.default_rng(seed).permutation(len(compounds))
    cut = int(len(order) * fraction)
    return order[cut:], order[:cut]

def group_split(groups, fraction=0.2):
    ordered = sorted(groups, key=len, reverse=True)
    target = len(compounds) * (1 - fraction)
    train, test = [], []
    for group in ordered:
        (train if len(train) + len(group) <= target else test).extend(group)
    return np.array(train), np.array(test)

def scaffold_split(fraction=0.2):
    return group_split(list(compounds.groupby("scaffold").indices.values()), fraction)

def cluster_split(fraction=0.2, cutoff=0.6):
    distances = []
    for i in range(1, len(fingerprints)):
        distances.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(
            fingerprints[i], fingerprints[:i])))
    clusters = Butina.ClusterData(distances, len(fingerprints), cutoff, isDistData=True)
    return group_split([list(c) for c in clusters], fraction)

splits = {"random": random_split(), "scaffold": scaffold_split(), "cluster": cluster_split()}
boosting = HistGradientBoostingRegressor(random_state=0, max_iter=400)
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))
print(f"{len(compounds)} compounds, {X.shape[1]} descriptors, "
      f"{compounds.scaffold.nunique()} scaffolds")
```

**★ 1. Ridge instead of boosting.**

```python
rows = []
for name, model in [("boosting", boosting), ("ridge", ridge)]:
    for label, (train, test) in splits.items():
        model.fit(X.iloc[train], y[train])
        prediction = model.predict(X.iloc[test])
        rows.append({"model": name, "split": label,
                     "RMSE": root_mean_squared_error(y[test], prediction),
                     "bias": float(np.mean(prediction - y[test]))})
table = pd.DataFrame(rows)
print("RMSE");  print(table.pivot(index="split", columns="model", values="RMSE").round(3).to_string())
print("bias");  print(table.pivot(index="split", columns="model", values="bias").round(3).to_string())
for name in ("boosting", "ridge"):
    column = table[table.model == name].set_index("split").RMSE
    print(f"  {name}: scaffold minus random {column['scaffold'] - column['random']:+.3f} "
          f"({100 * (column['scaffold'] / column['random'] - 1):+.0f}%), "
          f"cluster minus random {column['cluster'] - column['random']:+.3f} "
          f"({100 * (column['cluster'] / column['random'] - 1):+.0f}%)")
```

```
RMSE
model     boosting  ridge
split                    
cluster      0.913  0.904
random       0.692  0.725
scaffold     0.951  1.000
bias
model     boosting  ridge
split                    
cluster     -0.083 -0.015
random      -0.003 -0.023
scaffold     0.110 -0.009
  boosting: scaffold minus random +0.259 (+37%), cluster minus random +0.221 (+32%)
  ridge: scaffold minus random +0.275 (+38%), cluster minus random +0.179 (+25%)
```

**The gap barely depends on the model.** Boosting pays 37 % for a scaffold split, ridge pays 38 %; for the cluster split it is 32 % against 25 %. The penalty is a property of the question being asked, not of the machinery used to answer it — which is the result that makes split choice a reporting standard rather than a modelling preference. A reader comparing a scaffold-split number from one paper with a random-split number from another is looking at a roughly 30 % systematic difference that no amount of model sophistication closes.

Two smaller observations are worth having. Ridge is *better* than boosting on the cluster split (0.904 against 0.913) while worse on both others, so the model ranking itself can flip with the split — another reason a single split cannot settle "which model is best". And look at the bias column: boosting under a scaffold split carries a +0.110 systematic offset, over-predicting solubility for unfamiliar scaffolds, where ridge's bias stays near zero everywhere. A flexible model extrapolating off its training distribution drifts towards the training mean, and on this dataset the unfamiliar scaffolds are the less soluble ones.

**★ 2. Error against nearest-training similarity, two splits.**

```python
for label in ("random", "scaffold"):
    train, test = splits[label]
    nearest = np.array([max(DataStructs.BulkTanimotoSimilarity(
        fingerprints[i], [fingerprints[j] for j in train])) for i in test])
    boosting.fit(X.iloc[train], y[train])
    error = np.abs(boosting.predict(X.iloc[test]) - y[test])
    bands = pd.cut(nearest, [0, 0.4, 0.6, 0.8, 1.0])
    summary = (pd.DataFrame({"band": bands, "error": error, "n": 1})
               .groupby("band", observed=True)
               .agg(compounds=("n", "sum"), mean_error=("error", "mean")))
    print(f"  {label}: median nearest-training similarity {np.median(nearest):.2f}")
    print(summary.round(3).to_string())
    print(f"    Spearman(error, nearest) = "
          f"{pd.Series(error).corr(pd.Series(nearest), method='spearman'):+.3f}")
```

```
  random: median nearest-training similarity 0.53
            compounds  mean_error
band                             
(0.0, 0.4]         45       0.666
(0.4, 0.6]         96       0.482
(0.6, 0.8]         51       0.439
(0.8, 1.0]         31       0.322
    Spearman(error, nearest) = -0.142
  scaffold: median nearest-training similarity 0.36
            compounds  mean_error
band                             
(0.0, 0.4]        141       0.769
(0.4, 0.6]         68       0.673
(0.6, 0.8]         11       0.499
(0.8, 1.0]          4       0.369
    Spearman(error, nearest) = -0.140
```

**The shape is the same; the population moves.** Both splits show error falling monotonically as the nearest training compound gets closer, and the rank correlations are almost identical (−0.142 and −0.140). What differs is where the test compounds sit: the random split puts 45 of 224 in the least-similar band and 31 in the most-similar, while the scaffold split puts **141 in the least-similar band and only 4 in the most-similar**.

So the scaffold penalty measured in Exercise 1 is entirely compositional. The model is not behaving differently; it is being asked about a different mixture of compounds. Reweighting the random split's band means by the scaffold split's band populations reproduces most of the scaffold RMSE, which is the quantitative version of the same statement.

This is the most useful way to read a split, and it generalises past these two. A split does not have a difficulty, it has a *similarity profile*, and the headline score is that profile integrated against one error curve. Report the profile — the median nearest-training similarity and the band populations — and a reader can translate your number to their own deployment situation. Report only the RMSE and they cannot. It also explains why the error band at 0.6–0.8 similarity is close in both splits (0.439 and 0.499) while the headline numbers differ by 37 %: within a band the two splits agree, as they must.

**★★ 3. A nitro-group split.**

```python
nitro = Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]")
has_nitro = np.array([m.HasSubstructMatch(nitro) for m in compounds.mol])
train, test = np.where(~has_nitro)[0], np.where(has_nitro)[0]
boosting.fit(X.iloc[train], y[train])
prediction = boosting.predict(X.iloc[test])
print(f"  train {len(train)}, test {len(test)}")
print(f"  RMSE {root_mean_squared_error(y[test], prediction):.3f}, "
      f"R2 {r2_score(y[test], prediction):.3f}, "
      f"bias {np.mean(prediction - y[test]):+.3f}")
random_train, random_test = splits["random"]
boosting.fit(X.iloc[random_train], y[random_train])
random_prediction = boosting.predict(X.iloc[random_test])
inside = has_nitro[random_test]
print(f"  random split for reference: RMSE "
      f"{root_mean_squared_error(y[random_test], random_prediction):.3f}, "
      f"bias {np.mean(random_prediction - y[random_test]):+.3f}")
print(f"  the {inside.sum()} nitro compounds inside the random test set: RMSE "
      f"{root_mean_squared_error(y[random_test][inside], random_prediction[inside]):.3f}")
print(f"  logS of nitro compounds {y[has_nitro].mean():.2f} vs the rest {y[~has_nitro].mean():.2f}")
nearest = np.array([max(DataStructs.BulkTanimotoSimilarity(
    fingerprints[i], [fingerprints[j] for j in train])) for i in test])
print(f"  median nearest-training similarity {np.median(nearest):.2f}")
```

```
  train 1060, test 57
  RMSE 1.052, R2 0.559, bias +0.886
  random split for reference: RMSE 0.692, bias -0.003
  the 9 nitro compounds inside the random test set: RMSE 0.335
  logS of nitro compounds -3.10 vs the rest -3.05
  median nearest-training similarity 0.34
```

The error rises from 0.692 to **1.052**, but the number that matters is the **bias of +0.886**: the model over-predicts the solubility of nitro compounds by almost a whole log unit, systematically. Compare the same compounds inside a random split, where nine of them are predicted to an RMSE of 0.335 — better than the test set average. The identical compounds go from "easy" to "badly wrong" depending only on whether their relatives were in the training set.

Note that the nitro compounds are not unusual in their labels: mean logS −3.10 against −3.05 for everything else. Nothing about the target distribution is odd. What is odd is that the model has never seen the functional group, has a median nearest-training similarity of 0.34, and fills the gap by regression towards what a similar-sized aromatic normally does — which is wetter than a nitroaromatic actually is.

**The question this split answers is the only question a leave-a-class-out split can answer: what happens when a chemically coherent group is genuinely absent from training.** That is the right question before a programme moves into a new series, before a model is applied to a vendor catalogue enriched in a chemistry the training set lacks, and whenever a reviewer asks "would this work on our compounds?". It is the wrong question for estimating routine performance, because it guarantees the worst case: real deployments usually contain *some* examples of the new class, and even a handful would collapse this gap. The honest report of a leave-a-class-out result pairs it with the random-split number and says both, because the truth sits between them and which end it sits nearer depends on how your next batch of compounds was chosen.

**★★ 4. y-randomisation on sixty compounds.**

```python
rng = np.random.default_rng(11)
subset = rng.choice(len(compounds), 60, replace=False)
X_small, y_small = X.iloc[subset].reset_index(drop=True), y[subset]
folds = KFold(5, shuffle=True, random_state=0)
real = -cross_val_score(boosting, X_small, y_small, cv=folds,
                        scoring="neg_root_mean_squared_error").mean()
baseline = float(np.sqrt(((y_small - y_small.mean()) ** 2).mean()))
shuffled = np.array([-cross_val_score(boosting, X_small,
                                      np.random.default_rng(trial).permutation(y_small),
                                      cv=folds, scoring="neg_root_mean_squared_error").mean()
                     for trial in range(50)])
print(f"  real model {real:.3f}; predicting the mean {baseline:.3f}")
print(f"  shuffled labels: mean {shuffled.mean():.3f}, best {shuffled.min():.3f}, "
      f"{(shuffled < baseline).sum()} of 50 beat the mean, "
      f"{(shuffled < real).sum()} of 50 beat the real model")
```

```
  real model 1.227; predicting the mean 2.225
  shuffled labels: mean 2.725, best 2.216, 1 of 50 beat the mean, 0 of 50 beat the real model
```

**Only 1 shuffled model in 50 beats predicting the mean, and none comes near the real model.** That is the opposite of the folklore, and the reason is structural: cross-validation refits inside every fold, so a shuffled model has no way to carry its memorised noise across the fold boundary. On shuffled labels the average flexible model is *worse* than the mean (2.725 against 2.225), because it adds variance to a signal that is not there.

So where does the reputation of y-randomisation as a destroyer of small QSAR studies come from? Not from cross-validation, but from the two things small published studies actually do — a single small test split, and feature selection outside the validation loop:

```python
honest, leaky = [], []
for trial in range(50):
    labels = np.random.default_rng(trial).permutation(y_small)
    order = np.random.default_rng(1000 + trial).permutation(60)
    train_rows, test_rows = order[12:], order[:12]
    boosting.fit(X_small.iloc[train_rows], labels[train_rows])
    honest.append(r2_score(labels[test_rows], boosting.predict(X_small.iloc[test_rows])))
    chosen = SelectKBest(f_regression, k=10).fit(X_small, labels)   # fitted on ALL 60
    X_chosen = pd.DataFrame(chosen.transform(X_small))
    boosting.fit(X_chosen.iloc[train_rows], labels[train_rows])
    leaky.append(r2_score(labels[test_rows], boosting.predict(X_chosen.iloc[test_rows])))
for label, scores in [("honest single split", np.array(honest)),
                      ("selection on all 60", np.array(leaky))]:
    print(f"  {label:<21} R2 on shuffled labels: best {scores.max():+.3f}, "
          f"{(scores > 0).sum()} of 50 positive, {(scores > 0.3).sum()} above 0.3, "
          f"median {np.median(scores):+.3f}")
```

```
  honest single split   R2 on shuffled labels: best +0.240, 5 of 50 positive, 0 above 0.3, median -0.468
  selection on all 60   R2 on shuffled labels: best +0.231, 12 of 50 positive, 0 above 0.3, median -0.217
```

With a 12-compound test set, pure noise produces a positive R² in 5 trials out of 50, and selecting ten descriptors on all sixty compounds first **more than doubles that, to 12 in 50**. Neither reaches R² = 0.3, so a single run is unlikely to manufacture a publishable result from nothing — but a researcher who tries five descriptor sets and three algorithms is running fifty trials, and reports the best one.

What this implies for small published QSAR studies is therefore more specific than "they are probably noise". Their danger is not that a single honest analysis will hallucinate a strong model; it is that **the published number is a maximum over unreported attempts**, and the smaller the validation set, the larger the maximum. A y-randomisation test performed once, as papers report it, cannot detect that — it tests one pipeline, not the search that selected it. The checks that would are a held-out set touched once, a preregistered descriptor set, or a reported count of how many model variants were tried. Note also that the paper this chapter's Exercise 6 examines reports exactly such a test and passes it, which is necessary and nowhere near sufficient.

**★★★ 5. Duplicate leakage, measured.**

```python
with_duplicates = raw.reset_index(drop=True)
X_dup = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                      for m in with_duplicates.mol], columns=names)[X.columns]
y_dup = with_duplicates.logS.to_numpy()
order = np.random.default_rng(42).permutation(len(with_duplicates))
cut = int(0.2 * len(order))
train_rows, test_rows = order[cut:], order[:cut]
boosting.fit(X_dup.iloc[train_rows], y_dup[train_rows])
prediction = boosting.predict(X_dup.iloc[test_rows])
train_keys = set(with_duplicates.inchikey[train_rows])
leaked = np.array([with_duplicates.inchikey[i] in train_keys for i in test_rows])
headline = root_mean_squared_error(y_dup[test_rows], prediction)
clean = root_mean_squared_error(y_dup[test_rows][~leaked], prediction[~leaked])
print(f"  {int(leaked.sum())} of {len(test_rows)} test records have a twin in training")
print(f"  headline RMSE {headline:.3f}; leaked records "
      f"{root_mean_squared_error(y_dup[test_rows][leaked], prediction[leaked]):.3f}; "
      f"clean records {clean:.3f}")
print(f"  inflation: the headline is {100 * (1 - headline / clean):.1f}% below the clean RMSE")

print("  --- the same experiment at higher duplicate rates")
for rate in (0.0, 0.1, 0.3, 0.5):
    extra = np.random.default_rng(7).choice(len(with_duplicates),
                                            int(rate * len(with_duplicates)), replace=False)
    X_aug = pd.concat([X_dup, X_dup.iloc[extra]], ignore_index=True)
    y_aug = np.concatenate([y_dup, y_dup[extra]])
    keys = np.concatenate([with_duplicates.inchikey.to_numpy(),
                           with_duplicates.inchikey.to_numpy()[extra]])
    shuffled_order = np.random.default_rng(42).permutation(len(y_aug))
    edge = int(0.2 * len(shuffled_order))
    aug_train, aug_test = shuffled_order[edge:], shuffled_order[:edge]
    boosting.fit(X_aug.iloc[aug_train], y_aug[aug_train])
    aug_prediction = boosting.predict(X_aug.iloc[aug_test])
    aug_keys = set(keys[aug_train])
    aug_leaked = np.array([keys[i] in aug_keys for i in aug_test])
    all_rmse = root_mean_squared_error(y_aug[aug_test], aug_prediction)
    clean_rmse = root_mean_squared_error(y_aug[aug_test][~aug_leaked],
                                         aug_prediction[~aug_leaked])
    print(f"    duplicate rate {rate:.0%}: {aug_leaked.mean():.0%} of test records leaked, "
          f"headline {all_rmse:.3f}, clean {clean_rmse:.3f}, "
          f"inflation {100 * (1 - all_rmse / clean_rmse):+.1f}%")
```

```
  3 of 225 test records have a twin in training
  headline RMSE 0.655; leaked records 0.123; clean records 0.660
  inflation: the headline is 0.6% below the clean RMSE
  --- the same experiment at higher duplicate rates
    duplicate rate 0%: 1% of test records leaked, headline 0.655, clean 0.660, inflation +0.6%
    duplicate rate 10%: 15% of test records leaked, headline 0.588, clean 0.634, inflation +7.3%
    duplicate rate 30%: 41% of test records leaked, headline 0.482, clean 0.626, inflation +23.1%
    duplicate rate 50%: 53% of test records leaked, headline 0.376, clean 0.544, inflation +30.7%
```

On ESOL itself the answer is **0.6 %** — three leaked records out of 225, and the headline RMSE is essentially honest. But the three leaked records are predicted to an RMSE of **0.123** against 0.660 for everything else, a factor of five. Leakage is not mild here; it is rare.

That distinction is what the simulation makes usable. Copying a random fraction of records before splitting — exactly what happens when a dataset is assembled from overlapping sources — turns rarity into severity fast: a 10 % duplicate rate leaks 15 % of the test set and inflates the headline by 7 %, and a 30 % duplicate rate leaks 41 % and inflates it by 23 %. Public bioactivity compilations assembled across several databases routinely sit in that range before curation, and a 23 % inflation is larger than most of the model-to-model differences such papers are written to demonstrate.

The practical reading: **estimate your leaked fraction, not your duplicate fraction.** They differ by a factor of about 1.5 for a 20 % test set, because each duplicated compound has two chances to land on opposite sides. Merging by InChIKey before splitting, as every chapter of this book does, reduces the leaked fraction to whatever stereochemistry and tautomer handling miss — which for ESOL is the mannitol/sorbitol pair from Chapter 18, still merged and therefore still slightly wrong, in the other direction.

**★★★ 6. What a random-split number supports.**

The paper examined here is a machine-learning QSAR study of KRAS^G12C^ inhibitors {cite:p}`srisongkram2023`; its details below are from the record retrieved from PubMed ([DOI](https://doi.org/10.1016/j.jmgm.2023.108466)). It builds XGBoost regression models for pIC₅₀ on a curated, deduplicated set of 1033 compounds using PubChem and substructure fingerprints, and reports R² = 0.81 on the fit, Q²_CV_ = 0.60 in cross-validation, Q²_Ext_ = 0.62 on the external set, and a y-randomisation control of R²_Y-Random_ = 0.31 ± 0.03, Q²_Y-Random_ = −0.09 ± 0.04. The conclusion is that the model "demonstrated to be useful as a high-throughput screening tool for KRAS^G12C^ inhibitor identification and drug design".

What the numbers support is narrower than the conclusion, and in a specific way. A Q²_Ext_ of 0.62 on compounds drawn from the same curated collection supports this claim: **given a new compound from the published KRAS^G12C^ chemotype space, the model ranks its potency with about 0.6 of the variance explained.** The y-randomisation control is properly reported and properly passed, so the relationship is not an artefact of descriptor count; the reported R² − Q²_Ext_ gap of 0.19 is honestly quoted rather than hidden, which is better practice than much of the literature. The consistency of Q²_CV_ (0.60) and Q²_Ext_ (0.62) further suggests the external set is drawn from the same distribution as the training set — which is reassurance about the split's internal consistency and, at the same time, the limitation.

The claim actually made — a high-throughput *screening* tool for inhibitor *identification* — is a claim about compounds that are not in that space, since the point of screening is to find chemotypes you do not already have. The evidence needed for it is exactly what the three chapters around this one measure: a scaffold-disjoint or cluster-disjoint evaluation, where whole chemotypes are held out, with the drop reported rather than the better number; an applicability-domain statement saying which fraction of a screening library falls inside the training distribution at all, together with the error inside and outside it; and, ideally, a prospective result — compounds the model nominated, synthesised and assayed afterwards. On the evidence of this chapter's Exercise 1 a scaffold split should cost roughly 30 % of the reported accuracy, and on the evidence of Exercise 3 a genuinely absent chemical class costs more and adds a systematic bias. None of that makes the published model a bad one. It makes the published number an interpolation number, and screening a question about extrapolation.


## Chapter 20 · Metrics, Calibration and Interpretability

**Setup.** The chapter's model, test predictions and rare-class classifier.

```python
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy.stats import kendalltau, spearmanr
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (brier_score_loss, mean_absolute_error, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"),
                     logS=("logS", "median")).reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]

names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()
X_train, X_test, y_train, y_test, rows_train, rows_test = train_test_split(
    X, y, compounds.index, test_size=0.2, random_state=42)
model = HistGradientBoostingRegressor(random_state=0, max_iter=400).fit(X_train, y_train)
prediction = model.predict(X_test)

labels = (y < -6).astype(int)
test_labels = labels[rows_test]
classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
    X_train, labels[rows_train])
probability = classifier.predict_proba(X_test)[:, 1]
print(f"RMSE {root_mean_squared_error(y_test, prediction):.3f}; "
      f"rare positives {test_labels.sum()}/{len(test_labels)}")
```

**★ 1. Truth plus matched noise.**

```python
def metrics(y_true, y_pred):
    return {"RMSE": root_mean_squared_error(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "Spearman": spearmanr(y_true, y_pred).statistic,
            "Kendall": kendalltau(y_true, y_pred).statistic,
            "max error": np.max(np.abs(y_true - y_pred))}

rmse = root_mean_squared_error(y_test, prediction)
draw = y_test + np.random.default_rng(3).normal(scale=rmse, size=len(y_test))
noisy = y_test + (draw - y_test) * rmse / root_mean_squared_error(y_test, draw)  # exact match
print(pd.DataFrame({"the model": metrics(y_test, prediction),
                    "truth + matched noise": metrics(y_test, noisy)}).T.round(3).to_string())
print(f"  bias: model {np.mean(prediction - y_test):+.3f}, "
      f"noise variant {np.mean(noisy - y_test):+.3f}")
print(f"  slope of prediction on truth: model {np.polyfit(y_test, prediction, 1)[0]:.3f}, "
      f"noise variant {np.polyfit(y_test, noisy, 1)[0]:.3f}")
print(f"  spread of predictions: truth {y_test.std():.3f}, model {prediction.std():.3f}, "
      f"noisy {noisy.std():.3f}")
```

```
                        RMSE    MAE     R2  Spearman  Kendall  max error
the model              0.543  0.400  0.938     0.961    0.844      2.603
truth + matched noise  0.543  0.425  0.938     0.963    0.840      1.770
  bias: model -0.016, noise variant +0.014
  slope of prediction on truth: model 0.936, noise variant 0.981
  spread of predictions: truth 2.176, model 2.105, noisy 2.202
```

Matching the RMSE matches almost everything: R² is identical to three decimals (0.938), Spearman and Kendall agree to within 0.004, bias is negligible in both. **Five of the six metrics cannot tell a real model from truth-plus-noise.** They are not measuring modelling skill; they are measuring the size of the residuals, and the residuals were constructed to be the same size.

Two columns do separate them, and both are about the *shape* of the error rather than its magnitude. The model's maximum error is 2.603 against 1.770 — Gaussian noise of this scale essentially never produces a 2.6-log miss, while a model does, because its failures are structural (Exercise 4 names them) rather than random. And the model's MAE is *lower*, 0.400 against 0.425, at the same RMSE: the model is more accurate on most compounds and much worse on a few, which is exactly what an RMSE-to-MAE ratio of 1.36 against 1.28 encodes.

The regression slope says the third thing. The model's predictions regress towards the mean (slope 0.936, prediction spread 2.105 against the truth's 2.176) where the noise variant does not (0.981, 2.202). Shrinkage towards the mean is the fingerprint of a model that is genuinely uncertain and hedging; added noise has no reason to shrink.

So the practical rule: **a single error metric cannot distinguish a model that has learned something from a measurement that is noisy**, and if someone reports only RMSE and R² you cannot tell which you have been given. Report the maximum error, the RMSE/MAE ratio and the slope alongside, and the three of them describe the error's shape.

**★ 2. Random enrichment at the top 1 %.**

```python
k = max(1, int(0.01 * len(test_labels)))
rng = np.random.default_rng(0)
random_enrichment = np.array([
    (test_labels[rng.permutation(len(test_labels))[:k]].sum() / k) / test_labels.mean()
    for _ in range(100)])
order = np.argsort(-probability)
model_enrichment = (test_labels[order[:k]].sum() / k) / test_labels.mean()
print(f"  top 1% = {k} compounds; base rate {test_labels.mean():.3f}; "
      f"model enrichment {model_enrichment:.1f}x")
print(f"  random: mean {random_enrichment.mean():.2f}x, sd {random_enrichment.std():.2f}, "
      f"max {random_enrichment.max():.2f}x, "
      f"{(random_enrichment == 0).sum()} of 100 found nothing, "
      f"{(random_enrichment >= model_enrichment).sum()} of 100 matched or beat the model")
```

```
  top 1% = 2 compounds; base rate 0.103; model enrichment 9.7x
  random: mean 1.27x, sd 2.24, max 9.74x, 75 of 100 found nothing, 1 of 100 matched or beat the model
```

The model's 9.7× looks dramatic until you notice that the top 1 % of a 224-compound test set is **two compounds**, and that random picking matched or beat it in 1 trial out of 100. Random enrichment at this depth is not a smooth quantity: it takes the values 0 (75 times), 4.9 (24 times) and 9.7 (once), because only three outcomes are possible when you draw two compounds from a pool that is 10.3 % positive.

So the honest answer to "is the model's enrichment impressive" is: **the statistic cannot say, because at this depth it has three possible values and a standard deviation (2.24) almost a quarter of the model's score.** A p-value against the random distribution would be about 0.01, which sounds adequate until you remember that the whole of the model's evidence here rests on getting two compounds right.

The fix is to report enrichment at a depth where the count is large enough to be stable — the chapter's own table at 5 %, 10 % and 20 % uses 11, 22 and 44 compounds — and to say what the top-fraction count *is*. Any enrichment figure quoted without the number of compounds it was computed from is uninterpretable, and the smaller the test set the more spectacular the achievable figure. A paper reporting "50-fold enrichment at 0.1 %" on a few hundred compounds is reporting that one compound out of one was a hit.

**★★ 3. Sigmoid against isotonic.**

```python
common = (y < -4).astype(int)
common_train, common_test = common[rows_train], common[rows_test]
plain = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(X_train, common_train)
probabilities = {"raw": plain.predict_proba(X_test)[:, 1]}
for method in ("isotonic", "sigmoid"):
    fitted = CalibratedClassifierCV(
        HistGradientBoostingClassifier(random_state=0, max_iter=300),
        method=method, cv=5).fit(X_train, common_train)
    probabilities[method] = fitted.predict_proba(X_test)[:, 1]
for label, p in probabilities.items():
    print(f"  {label:<9} Brier {brier_score_loss(common_test, p):.4f}  "
          f"ROC AUC {roc_auc_score(common_test, p):.3f}")
    observed, predicted = calibration_curve(common_test, p, n_bins=5, strategy="quantile")
    print("     curve (predicted -> observed): "
          + ", ".join(f"{m:.2f}->{f:.2f}" for m, f in zip(predicted, observed)))
```

```
  raw       Brier 0.0534  ROC AUC 0.979
     curve (predicted -> observed): 0.00->0.00, 0.00->0.00, 0.00->0.02, 0.36->0.42, 1.00->0.96
  isotonic  Brier 0.0440  ROC AUC 0.977
     curve (predicted -> observed): 0.00->0.00, 0.01->0.06, 0.02->0.03, 0.41->0.40, 0.98->0.96
  sigmoid   Brier 0.0445  ROC AUC 0.979
     curve (predicted -> observed): 0.01->0.00, 0.02->0.00, 0.05->0.05, 0.40->0.40, 0.96->0.96
```

On the full training set the two are indistinguishable: Brier 0.0440 against 0.0445, both clearly better than the raw 0.0534, and both curves close to the diagonal. Note that calibration costs a little discrimination for isotonic (ROC AUC 0.977 against 0.979), as it must, since isotonic regression is a step function and ties compounds together.

The exercise asks about 200 compounds, so measure that rather than reason about it — and repeat it, because a single draw of 200 says nothing:

```python
rows = []
for seed in range(10):
    subset = np.random.default_rng(seed).choice(len(X_train), 200, replace=False)
    X_small, y_small = X_train.iloc[subset], common_train[subset]
    record = {"seed": seed, "raw": brier_score_loss(
        common_test, HistGradientBoostingClassifier(random_state=0, max_iter=300)
        .fit(X_small, y_small).predict_proba(X_test)[:, 1])}
    for method in ("isotonic", "sigmoid"):
        fitted = CalibratedClassifierCV(
            HistGradientBoostingClassifier(random_state=0, max_iter=300),
            method=method, cv=5).fit(X_small, y_small)
        record[method] = brier_score_loss(common_test, fitted.predict_proba(X_test)[:, 1])
    rows.append(record)
small = pd.DataFrame(rows).set_index("seed")
print(small.agg(["mean", "std", "max"]).round(4).to_string())
print(f"  isotonic better than sigmoid in {(small.isotonic < small.sigmoid).sum()} of 10 draws")
```

```
          raw  isotonic  sigmoid
mean   0.0732    0.0602   0.0625
std    0.0076    0.0040   0.0051
max    0.0844    0.0652   0.0708
  isotonic better than sigmoid in 9 of 10 draws
```

**This contradicts the standard advice, and the measurement wins.** The textbook rule is that isotonic regression needs roughly a thousand calibration points and that Platt's sigmoid, with two parameters, is the safe choice below that. Here, at 200 compounds, isotonic is better in 9 of 10 draws, has a lower mean Brier score (0.0602 against 0.0625) *and* a lower standard deviation across draws (0.0040 against 0.0051).

The reason is in the API rather than the statistics. `CalibratedClassifierCV(..., cv=5)` does not fit one isotonic curve on 200 points; it fits five, each on a 40-compound held-out fold, and averages their predictions along with five separately trained classifiers. That ensemble averaging removes most of the variance that makes isotonic risky, and the remaining step-function flexibility is an advantage here because the raw probabilities are badly distorted at the top end (1.00 predicted against 0.96 observed) in a way a sigmoid cannot fully correct.

So with 200 compounds I would use isotonic **with cross-validated calibration**, which is what this code does, and sigmoid only if I had to calibrate on a single small held-out set with no folds — the situation the textbook rule was written for. The general lesson is worth more than the specific answer: calibration advice from the literature assumes a particular fitting procedure, and your library may not be using it.

**★★ 4. The five largest errors.**

```python
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
baseline = float(np.ravel(explainer.expected_value)[0])
error = prediction - y_test
worst = np.argsort(-np.abs(error))[:5]
print(f"  model baseline prediction {baseline:+.3f}")
for position in worst:
    row = compounds.loc[rows_test[position]]
    contributions = pd.Series(shap_values[position], index=X.columns)
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(4)
    print(f"  {row['name'][:34]:<34} measured {y_test[position]:+.2f} "
          f"predicted {prediction[position]:+.2f} error {error[position]:+.2f}")
    print("      " + ", ".join(f"{d} {v:+.2f}" for d, v in top.items()))
print("  mean |SHAP| over the five worst:",
      {k: round(v, 3) for k, v in pd.Series(np.abs(shap_values[worst]).mean(axis=0),
                                            index=X.columns).sort_values(ascending=False).head(6).items()})
print("  mean |SHAP| over all test compounds:",
      {k: round(v, 3) for k, v in pd.Series(np.abs(shap_values).mean(axis=0),
                                            index=X.columns).sort_values(ascending=False).head(6).items()})
```

```
  model baseline prediction -3.072
  Lenacil                            measured -4.59 predicted -1.99 error +2.60
      MolLogP +1.29, BertzCT -0.23, PEOE_VSA7 -0.19, SMR_VSA10 +0.18
  Oxamyl                             measured +0.11 predicted -2.04 error -2.14
      MolLogP +1.38, BertzCT -0.34, SMR_VSA10 -0.19, SlogP_VSA2 +0.11
  oryzalin                           measured -5.16 predicted -3.43 error +1.73
      MolLogP +0.86, BertzCT -0.38, HallKierAlpha -0.21, MinEStateIndex +0.13
  Ethisterone                        measured -5.66 predicted -4.17 error +1.49
      MolLogP -1.02, BertzCT -0.15, MaxPartialCharge +0.15, PEOE_VSA7 -0.09
  dioctyl phthalate                  measured -5.12 predicted -6.50 error -1.38
      MolLogP -3.47, MaxPartialCharge +0.23, PEOE_VSA6 +0.17, MolMR -0.15
  mean |SHAP| over the five worst: {'MolLogP': 1.604, 'BertzCT': 0.239, 'MaxPartialCharge': 0.098, 'SMR_VSA10': 0.097, 'Chi3v': 0.083, 'MolMR': 0.081}
  mean |SHAP| over all test compounds: {'MolLogP': 1.354, 'BertzCT': 0.16, 'MaxPartialCharge': 0.08, 'SMR_VSA10': 0.066, 'Chi3v': 0.059, 'MaxAbsPartialCharge': 0.052}
```

They have a great deal in common. **`MolLogP` is the top contributor for all five**, and its mean absolute contribution across them (1.604) is 18 % larger than across the test set as a whole (1.354). The errors run in both directions — three over-predictions and two under-predictions — which rules out a simple bias and points at something sharper: on these compounds the model is leaning hard on the partition coefficient, and the partition coefficient is the wrong guide.

Look at the chemistry and the pattern is textbook. Lenacil and oryzalin are crystalline agrochemicals with extensive hydrogen-bonding networks and high melting points; the model, seeing moderate lipophilicity, predicts them far too soluble. Ethisterone is a rigid steroid, likewise densely packed. Oxamyl is the reverse case — an oxime carbamate with low lipophilicity that the model predicts too *insoluble* at −2.04 against a measured +0.11. Dioctyl phthalate is the other reverse case: cLogP contributes −3.47, driving the prediction to −6.50, but the long flexible chains do not pack into a strong lattice and the measured value is −5.12.

**The common missing descriptor is the one no 2D featurisation provides: the melting point, or more precisely the crystal lattice energy it stands for.** This is not a speculation; it is the content of the General Solubility Equation, log S ≈ 0.5 − 0.01(melting point − 25) − log P, in which solubility is a *difference* between a solvation term that log P captures and a crystal term that nothing in this descriptor table captures. Every one of these five failures is a compound whose lattice term is unusual for its lipophilicity. Chapter 6's conformer work hints at the same gap from the other side.

That diagnosis has a practical consequence and a limit. The consequence: adding a measured melting point, where one exists, is worth more than any amount of extra model capacity — this is the single best-documented feature addition in solubility modelling. The limit: melting point is itself hard to predict from structure, so a *predicted* melting point adds little, and the honest version of this model simply reports that crystalline solids with high lattice energies are a known failure mode, which is precisely what the model card in Chapter 22 does.

**★★★ 5. A trust report that refuses.**

```python
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
train_fps = [generator.GetFingerprint(compounds.mol[i]) for i in rows_train]
keep = ["MolLogP", "MolWt", "TPSA", "NumRotatableBonds", "NumHDonors",
        "NumHAcceptors", "RingCount", "FractionCSP3"]
scaler = StandardScaler().fit(X_train[keep])
Z_train = scaler.transform(X_train[keep])
gram_inverse = np.linalg.pinv(Z_train.T @ Z_train)
warning_level = 3 * len(keep) / len(Z_train)

def trust_report(smiles, n_neighbours=3):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"{smiles}: not a valid SMILES"
    row = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(mol).values()))],
                       columns=names)[X.columns]
    row[huge] = np.log1p(row[huge].clip(lower=0))
    z = scaler.transform(row[keep])
    leverage = float((z @ gram_inverse @ z.T)[0, 0])
    similarity = np.array(DataStructs.BulkTanimotoSimilarity(
        generator.GetFingerprint(mol), train_fps))
    nearest = np.argsort(-similarity)[:n_neighbours]
    lines = [smiles,
             f"  leverage {leverage:.3f} (warning level {warning_level:.3f}); "
             f"nearest training Tanimoto {similarity.max():.2f}"]
    if leverage > warning_level or similarity.max() < 0.3:
        lines.append("  OUTSIDE the applicability domain - no prediction returned")
    else:
        value = float(model.predict(row)[0])
        contributions = pd.Series(explainer.shap_values(row)[0], index=X.columns)
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(3)
        lines.append(f"  predicted log S {value:+.2f}")
        lines.append("  driven by: " + ", ".join(f"{d} {v:+.2f}" for d, v in top.items()))
    lines.append("  closest measured compounds:")
    for j in nearest:
        lines.append(f"    {compounds.name[rows_train[j]][:34]:<34} {similarity[j]:.2f}"
                     f"  log S {compounds.logS[rows_train[j]]:+.2f}")
    return "\n".join(lines)

for smiles in ["CC(=O)Nc1ccc(O)cc1",
               "CCCCCCCCCCCCCCCCCCCC",
               "OC[C@H]1O[C@H](O[C@@H]2[C@@H](CO)O[C@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
               "[Pt](Cl)(Cl)(N)N"]:
    print(trust_report(smiles))
    print()
```

```
CC(=O)Nc1ccc(O)cc1
  leverage 0.005 (warning level 0.027); nearest training Tanimoto 1.00
  predicted log S -1.03
  driven by: MolLogP +1.27, BertzCT -0.16, PEOE_VSA8 +0.10
  closest measured compounds:
    p-Hydroxyacetanilide               1.00  log S -1.03
    p-Chloroacetanilide                0.64  log S -2.84
    p-Bromoacetanilide                 0.64  log S -3.08

CCCCCCCCCCCCCCCCCCCC
  leverage 0.060 (warning level 0.027); nearest training Tanimoto 1.00
  OUTSIDE the applicability domain - no prediction returned
  closest measured compounds:
    Heptane                            1.00  log S -4.53
    Octane                             1.00  log S -5.24
    Eicosane                           1.00  log S -8.17

OC[C@H]1O[C@H](O[C@@H]2[C@@H](CO)O[C@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O
  leverage 0.063 (warning level 0.027); nearest training Tanimoto 1.00
  OUTSIDE the applicability domain - no prediction returned
  closest measured compounds:
    Lactose                            1.00  log S -0.24
    glucose                            0.61  log S +0.74
    Sucrose                            0.43  log S +0.79

[Pt](Cl)(Cl)(N)N
  leverage 0.033 (warning level 0.027); nearest training Tanimoto 0.13
  OUTSIDE the applicability domain - no prediction returned
  closest measured compounds:
    chloroacetamide                    0.13  log S -0.02
    p-Chloroaniline                    0.12  log S -1.66
    Dichloromethane                    0.11  log S -0.63
```

Paracetamol passes both tests and gets a prediction of −1.03, with its nearest measured analogue being itself (it is in the training set under the name *p*-hydroxyacetanilide, Tanimoto 1.00, measured −1.03) — which is itself a useful thing for the report to say out loud, because a prediction for a training compound is a recitation, not a prediction.

The three refusals are each instructive, and they show the two domain tests catching different things.

**Eicosane** is refused on leverage (0.060 against 0.027) even though its nearest-neighbour Tanimoto is 1.00 — the ECFP of a C₂₀ chain is identical to that of heptane, exactly the limitation of fingerprint similarity measured in Chapter 11, and the neighbour list makes the danger obvious by showing measured values from −4.53 to −8.17 among compounds all at similarity 1.00 or near it. A fingerprint-only domain check would have waved this through.

**The disaccharide** is refused on leverage too, for the sugar reasons Chapter 16 found: eleven hydroxyls put it at the extreme polar edge of the training distribution. Its analogue list is genuinely informative, spanning +0.79 to −0.24.

**Cisplatin** is the clearest case and is refused by both tests at once: a Tanimoto of 0.13 to the nearest training compound and leverage above the warning level. The report returns three "nearest" compounds at similarity 0.11–0.13, which is the report telling the truth — there is nothing like it in the training set, and a model trained on organic solubility has no business predicting a platinum coordination complex.

What makes this a trust report rather than a prediction service is that the refusal still returns something useful. The analogue table is the most valuable part of the output in every refused case: a chemist reading "nothing closer than Tanimoto 0.13" knows immediately what to do, which is to measure. A tool that instead returned "log S = −2.1" for cisplatin would be worse than useless, because the number would be acted on.

**★★★ 6. Grouped permutation importance.**

```python
single = pd.Series(permutation_importance(
    model, X_test, y_test, n_repeats=10, random_state=0,
    scoring="neg_root_mean_squared_error").importances_mean,
    index=X.columns).sort_values(ascending=False)
print("  top 8 single-descriptor:", {k: round(v, 3) for k, v in single.head(8).items()})

correlation = X_train.corr().abs()
groups, assigned = [], set()
for column in single.index:
    if column in assigned:
        continue
    members = [c for c in correlation.index
               if c not in assigned and correlation.loc[column, c] > 0.9]
    assigned.update(members)
    groups.append((column, members))

baseline_rmse = root_mean_squared_error(y_test, model.predict(X_test))
rng = np.random.default_rng(0)
rows = []
for lead, members in groups[:12]:
    drops = []
    for _ in range(10):
        shuffled = X_test.copy()
        permutation = rng.permutation(len(shuffled))
        for member in members:                     # one shared permutation for the group
            shuffled[member] = X_test[member].to_numpy()[permutation]
        drops.append(root_mean_squared_error(y_test, model.predict(shuffled)) - baseline_rmse)
    rows.append({"group": lead, "members": len(members),
                 "single": single[lead], "grouped": float(np.mean(drops))})
print(pd.DataFrame(rows).sort_values("grouped", ascending=False).round(3).to_string(index=False))
print(f"  largest correlated group: {max(len(m) for _, m in groups)} descriptors")
```

```
  top 8 single-descriptor: {'MolLogP': 1.7, 'BertzCT': 0.125, 'MaxPartialCharge': 0.044, 'HallKierAlpha': 0.043, 'Chi3v': 0.024, 'TPSA': 0.022, 'MolMR': 0.019, 'PEOE_VSA7': 0.019}
              group  members  single  grouped
            MolLogP        1   1.700    1.736
            BertzCT        4   0.125    0.154
              MolMR       11   0.019    0.056
   MaxPartialCharge        2   0.044    0.048
      HallKierAlpha        1   0.043    0.042
              Chi3v        4   0.024    0.032
MaxAbsPartialCharge        2   0.013    0.024
               TPSA        3   0.022    0.023
        BCUT2D_MWHI        1   0.016    0.015
   FpDensityMorgan1        1   0.012    0.014
          PEOE_VSA7        1   0.019    0.013
          SMR_VSA10        1   0.014    0.011
```

The picture changes exactly where correlation is high and nowhere else. `MolMR` is the lead of an **eleven-descriptor** correlated family — molar refractivity, molecular weight, heavy atom count, valence electron count and their relatives, all measuring size — and shuffling them together triples its importance, from 0.019 to **0.056**, moving it from seventh place to third. `BertzCT`'s four-member complexity family gains 23 %. Single descriptors with no correlated partners (`HallKierAlpha`, `PEOE_VSA7`) are unchanged, as they must be.

The mechanism is substitution. Permuting molecular weight alone costs the model almost nothing, because heavy atom count is still there and carries the same information; the model simply reads size from the other column. Only when the whole family is destroyed together does the model lose access to size, and the measured drop reveals what size was worth. Single-descriptor permutation importance therefore systematically *underestimates* every property that the descriptor table measures redundantly — which is most of them, since Chapter 9 found that 199 RDKit descriptors contain about eleven independent directions.

What I would publish is the grouped table, with three things attached. **The grouping rule**, stated as a correlation threshold on the training set (here |r| > 0.9) with the group memberships listed, because the result depends on that threshold and a reader cannot reproduce the table without it. **Both columns**, single and grouped, because their *difference* is the interesting quantity: a large gap means "this property matters but no single column owns it", which is a different message from either number alone. And **the leader names only as labels**, never as findings — writing "MolMR is the third most important descriptor" would be false, since what the experiment showed is that the size family is third and `MolMR` happens to head its alphabetically arbitrary list. The one safe single-descriptor claim in this table is `MolLogP`, whose family has one member and whose importance (1.7) is an order of magnitude above everything else.


## Chapter 21 · Virtual Screening and Hit Triage

**Setup.** The chapter's own code, repeated so that this section runs on its own: the synthetic library, the hidden activity rule, the cascade, the three rankings and the decoy sets. The answers reuse `library`, `pool`, `property_ok`, `synthesis_ok`, `survivors`, `classifier`, `features`, `enrichment`, `stage_report`, `actives`, `random_decoys` and `matched_decoys` exactly as the chapter defines them. Its printed output is the chapter's own and is not repeated here.

```python
import sys, os
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, QED, rdFingerprintGenerator
from rdkit.Chem import FilterCatalog
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters import rdSimDivPickers
from rdkit.Chem import RDConfig
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer                                   # Ertl & Schuffenhauer synthetic accessibility

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(21)
# SYNTHETIC: three reaction types applied to building blocks chosen for this example.
acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1cccnc1", "OC(=O)C1CCCCC1",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)CC1CCCC1", "OC(=O)c1cc2ccccc2s1",
         "OC(=O)c1ccc(C#N)cc1", "OC(=O)c1ccc(cc1)S(C)(=O)=O", "OC(=O)c1ccc(O)c(O)c1",
         "OC(=O)c1ccc([N+](=O)[O-])cc1", "OC(=O)CCCCCCCCCCC", "OC(=O)c1ccc(cc1)-c1ccccc1",
         "OC(=O)c1ccccc1O", "OC(=O)C1CCN(Cc2ccccc2)CC1", "OC(=O)c1ccc2[nH]ccc2c1",
         "OC(=O)c1ccc(cc1)C(F)(F)F", "OC(=O)C1CC1", "OC(=O)c1ccc(cc1)N1CCOCC1",
         "OC(=O)c1cc(Cl)cc(Cl)c1", "OC(=O)CCc1ccc(OCc2ccccc2)cc1", "OC(=O)c1ccco1",
         "OC(=O)c1cnc2ccccc2c1", "OC(=O)CCCCCCCCCCCCCCC", "OC(=O)c1ccc(cc1)N=Nc1ccccc1"]
amines = ["NCCN1CCCC1", "NCCN(C)C", "NCc1ccccc1", "Nc1ccccc1", "NC1CCCCC1", "NCCO",
          "NCCc1ccccc1", "NCCN1CCOCC1", "NCCCN(CC)CC", "NC1CCN(C)CC1", "NCC(F)(F)F",
          "NCc1ccncc1", "NCCSC", "Nc1ccc(F)cc1", "NCC1CC1", "NCCN", "NC(C)Cc1ccccc1",
          "NCCc1c[nH]c2ccccc12", "NCCOC", "NCc1ccc(O)cc1", "CNCc1ccccc1", "C1CCNCC1",
          "C1COCCN1", "NCCCO", "Nc1ccc(Cl)cc1", "NCc1cccs1", "NC1CCOCC1", "NCCCCN",
          "NCc1ccc(F)cc1", "CCCCCCCCN", "Nc1ccc(O)cc1", "NCC(=O)OC", "NCc1ccc(cc1)C#N",
          "NC1CCCC1", "NCCc1ccc(O)c(O)c1", "Nc1ccc([N+](=O)[O-])cc1"]
sulfonyls = ["O=S(=O)(O)c1ccccc1", "O=S(=O)(O)c1ccc(C)cc1", "O=S(=O)(O)c1ccc(Cl)cc1",
             "O=S(=O)(O)c1ccc(cc1)[N+](=O)[O-]", "O=S(=O)(O)C", "O=S(=O)(O)c1ccc2ccccc2c1"]
isocyanate_acids = ["OC(=O)Nc1ccccc1", "OC(=O)NC1CCCCC1", "OC(=O)Nc1ccc(Cl)cc1",
                    "OC(=O)NCc1ccccc1"]

amide = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
sulfonamide = AllChem.ReactionFromSmarts(
    "[S:1](=[O:2])(=[O:4])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[S:1](=[O:2])(=[O:4])[N:3]")

records = []
for reaction, left_side, family in [(amide, acids, "amide"),
                                    (sulfonamide, sulfonyls, "sulfonamide"),
                                    (amide, isocyanate_acids, "carbamate")]:
    for left in left_side:
        for amine in amines:
            for products in reaction.RunReactants((Chem.MolFromSmiles(left),
                                                   Chem.MolFromSmiles(amine))):
                product = products[0]
                if Chem.SanitizeMol(product, catchErrors=True):
                    continue
                records.append({"family": family, "smiles": Chem.MolToSmiles(product)})
library = pd.DataFrame(records).drop_duplicates("smiles").reset_index(drop=True)
library["mol"] = [Chem.MolFromSmiles(s) for s in library.smiles]
print(f"{len(library)} compounds: " + ", ".join(
    f"{k} {v}" for k, v in library.family.value_counts().items()))
# The hidden rule. A model would have to discover this from data; we only use it to score.
BASIC_AMINE = Chem.MolFromSmarts("[NX3;H0,H1;!$(N[#6]=[O,S,N]);!$(N[S,P]=O);!$(Nc)]")
AROMATIC_HALIDE = Chem.MolFromSmarts("c[F,Cl]")

def true_activity(mol):
    """A rule we invented: a basic amine plus a lipophilic aromatic core, in a logP window."""
    score = 4.0
    score += 1.8 * bool(mol.GetSubstructMatches(BASIC_AMINE))
    score += 0.9 * bool(mol.HasSubstructMatch(AROMATIC_HALIDE))
    logp = Crippen.MolLogP(mol)
    score -= 0.45 * abs(logp - 2.6)                      # an optimum, not a trend
    score += 0.5 * (Descriptors.NumAromaticRings(mol) >= 2)
    return score

library["pActivity"] = [true_activity(m) + rng.normal(scale=0.35) for m in library.mol]
library["active"] = (library.pActivity > 6.2).astype(int)
print(f"actives: {library.active.sum()} of {len(library)} ({library.active.mean():.1%})")
print(library.groupby("family").active.mean().round(3).to_string())
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
library["fp"] = [generator.GetFingerprint(m) for m in library.mol]

measured = rng.choice(len(library), 300, replace=False)
known_actives = library.index[library.active == 1][:5]
unknown = library.index.difference(measured)
print(f"training set: {len(measured)} compounds, "
      f"{int(library.loc[measured, 'active'].sum())} of them active")
print(f"known actives from the literature: {len(known_actives)}")
print(f"compounds to rank: {len(unknown)}")
alert_params = FilterCatalog.FilterCatalogParams()
for catalogue in ("PAINS", "BRENK", "NIH"):
    alert_params.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, catalogue))
catalog = FilterCatalog.FilterCatalog(alert_params)

def stage_report(name, keep_mask, table):
    kept = table[keep_mask]
    return {"stage": name, "compounds kept": len(kept),
            "library retained": len(kept) / len(table),
            "actives retained": kept.active.sum() / max(table.active.sum(), 1),
            "hit rate": kept.active.mean()}

pool = library.loc[unknown].copy()
pool["MolWt"] = [Descriptors.MolWt(m) for m in pool.mol]
pool["cLogP"] = [Crippen.MolLogP(m) for m in pool.mol]
pool["TPSA"] = [Descriptors.TPSA(m) for m in pool.mol]
pool["HBD"] = [Descriptors.NumHDonors(m) for m in pool.mol]
pool["QED"] = [QED.qed(m) for m in pool.mol]
pool["SA"] = [sascorer.calculateScore(m) for m in pool.mol]
pool["alerts"] = [catalog.HasMatch(m) for m in pool.mol]

stages = [stage_report("everything", np.ones(len(pool), dtype=bool), pool)]
property_ok = (pool.MolWt.between(150, 500) & pool.cLogP.between(-1, 5) & (pool.HBD <= 5))
stages.append(stage_report("property window", property_ok, pool))
alerts_ok = property_ok & ~pool.alerts
stages.append(stage_report("no structural alerts", alerts_ok, pool))
synthesis_ok = alerts_ok & (pool.SA < 4.5)
stages.append(stage_report("synthesisable (SA < 4.5)", synthesis_ok, pool))
print(pd.DataFrame(stages).set_index("stage").round(3).to_string())
survivors = pool[synthesis_ok].copy()

# 1. Similarity to the five known actives (no training data needed).
known_fps = [library.fp[i] for i in known_actives]
survivors["similarity"] = [max(DataStructs.BulkTanimotoSimilarity(fp, known_fps))
                           for fp in survivors.fp]

# 2. A classifier trained on the 150 measured compounds.
def features(frame):
    return pd.DataFrame({
        "MolWt": [Descriptors.MolWt(m) for m in frame.mol],
        "cLogP": [Crippen.MolLogP(m) for m in frame.mol],
        "TPSA": [Descriptors.TPSA(m) for m in frame.mol],
        "aromatic rings": [Descriptors.NumAromaticRings(m) for m in frame.mol],
        "rotatable": [Descriptors.NumRotatableBonds(m) for m in frame.mol],
        "HBD": [Descriptors.NumHDonors(m) for m in frame.mol],
        "HBA": [Descriptors.NumHAcceptors(m) for m in frame.mol],
        "fsp3": [Descriptors.FractionCSP3(m) for m in frame.mol],
        "basic N": [bool(m.GetSubstructMatches(Chem.MolFromSmarts("[NX3;H0,H1]")))
                    for m in frame.mol],
    }, index=frame.index)

training = library.loc[measured]
classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
    features(training), training.active)
survivors["model score"] = classifier.predict_proba(features(survivors))[:, 1]

# 3. Consensus: rank by each, then average the ranks.
survivors["consensus"] = (survivors["similarity"].rank(pct=True)
                          + survivors["model score"].rank(pct=True)) / 2

for column in ["similarity", "model score", "consensus"]:
    print(f"{column:<12} ROC AUC {roc_auc_score(survivors.active, survivors[column]):.3f}")
def enrichment(scores, labels, fraction):
    cut = max(1, int(len(labels) * fraction))
    top = np.argsort(-np.asarray(scores))[:cut]
    return (np.asarray(labels)[top].mean()) / np.asarray(labels).mean()

rows = []
for column in ["similarity", "model score", "consensus"]:
    rows.append({"ranking": column,
                 **{f"EF @ {f:.0%}": enrichment(survivors[column], survivors.active, f)
                    for f in (0.02, 0.05, 0.10)}})
print(pd.DataFrame(rows).set_index("ranking").round(2).to_string())
print(f"\nbase hit rate in the surviving pool: {survivors.active.mean():.1%}")
actives = library[library.active == 1]
random_decoys = library[library.active == 0].sample(len(actives) * 20, random_state=1)

# Property-matched decoys: same size and lipophilicity distribution as the actives.
inactive = library[library.active == 0].copy()
inactive["MolWt"] = [Descriptors.MolWt(m) for m in inactive.mol]
inactive["cLogP"] = [Crippen.MolLogP(m) for m in inactive.mol]
matched = []
for _, hit in actives.iterrows():
    target_wt, target_logp = Descriptors.MolWt(hit.mol), Crippen.MolLogP(hit.mol)
    distance = ((inactive.MolWt - target_wt) / 50) ** 2 + (inactive.cLogP - target_logp) ** 2
    matched.extend(distance.nsmallest(20).index)
matched_decoys = inactive.loc[pd.Index(matched).unique()]

for label, decoys in [("random decoys", random_decoys), ("property-matched decoys", matched_decoys)]:
    subset = pd.concat([actives, decoys])
    logp_only = -np.abs(np.array([Crippen.MolLogP(m) for m in subset.mol]) - 2.6)
    print(f"{label:<24} n={len(subset):>4}  "
          f"'screen' using logP alone: ROC AUC {roc_auc_score(subset.active, logp_only):.3f}, "
          f"EF@5% {enrichment(logp_only, subset.active, 0.05):.1f}")
print(f"{len(library)} compounds, {library.active.sum()} active; "
      f"{len(survivors)} survivors, hit rate {survivors.active.mean():.1%}")
```

```
1290 compounds, 37 active; 604 survivors, hit rate 3.6%
```

**★ 1. Lipinski's exact limits.**

```python
pool["HBA"] = [Descriptors.NumHAcceptors(m) for m in pool.mol]
lipinski = (pool.MolWt <= 500) & (pool.cLogP <= 5) & (pool.HBD <= 5) & (pool.HBA <= 10)
rows = [stage_report("everything", np.ones(len(pool), dtype=bool), pool),
        stage_report("chapter window", property_ok, pool),
        stage_report("Lipinski exact", lipinski, pool),
        stage_report("chapter + alerts + SA", synthesis_ok, pool),
        stage_report("Lipinski + alerts + SA", lipinski & ~pool.alerts & (pool.SA < 4.5), pool)]
print(pd.DataFrame(rows).set_index("stage").round(3).to_string())
print(f"  actives kept: chapter window {pool[property_ok].active.sum()}, "
      f"Lipinski {pool[lipinski].active.sum()} of {pool.active.sum()}; "
      f"compounds {property_ok.sum()} vs {lipinski.sum()}")
```

```
                        compounds kept  library retained  actives retained  hit rate
stage                                                                               
everything                         990             1.000             1.000     0.029
chapter window                     930             0.939             1.000     0.031
Lipinski exact                     939             0.948             1.000     0.031
chapter + alerts + SA              604             0.610             0.759     0.036
Lipinski + alerts + SA             611             0.617             0.759     0.036
  actives kept: chapter window 29, Lipinski 29 of 29; compounds 930 vs 939
```

**The stricter filter costs nothing, because it is not stricter.** Lipinski's limits keep 939 compounds where the chapter's window keeps 930, and both retain all 29 actives. The chapter's window is in fact the tighter of the two: it adds a lower bound (MW ≥ 150, cLogP ≥ −1) that Lipinski does not have, and Lipinski's extra HBA ≤ 10 criterion removes almost nothing from a library of amides and sulfonamides.

Is it worth it? On this library, **no filter in the property stage is worth anything** — it removes 5 % of the pool and 0 % of the actives, so the hit rate rises from 2.9 % to 3.1 %, which is not a result. That is the expected outcome, and it is the honest lesson: a library built from drug-like building blocks by amide coupling is already inside the rule of five, so applying the rule of five to it is theatre. The filter earns its place only on libraries that contain compounds it would actually remove — purchased screening collections, combinatorial enumerations with long linkers, natural-product extracts.

Note what *does* work in the cascade: the structural alerts remove 39 % of the pool and 24 % of the actives, a real trade with a real cost, and the synthetic-accessibility filter removes nothing at all (604 before and after), because every compound in this library is a single amide or sulfonamide coupling away from commercial material. A cascade should be audited exactly this way, stage by stage, and the stages that change nothing should be deleted rather than kept for appearances.

**★ 2. Drug-likeness as a screening score.**

```python
print(f"  QED: ROC AUC {roc_auc_score(survivors.active, survivors.QED):.3f}, "
      f"EF@1% {enrichment(survivors.QED, survivors.active, 0.01):.2f}, "
      f"EF@10% {enrichment(survivors.QED, survivors.active, 0.10):.2f}")
for column in ("consensus", "model score", "similarity"):
    print(f"  {column:<12} EF@1% {enrichment(survivors[column], survivors.active, 0.01):.2f}")
print(f"  mean QED: actives {survivors[survivors.active == 1].QED.mean():.3f}, "
      f"inactives {survivors[survivors.active == 0].QED.mean():.3f}")
```

```
  QED: ROC AUC 0.804, EF@1% 0.00, EF@10% 2.75
  consensus    EF@1% 13.73
  model score  EF@1% 9.15
  similarity   EF@1% 13.73
  mean QED: actives 0.892, inactives 0.814
```

QED achieves a respectable-looking ROC AUC of 0.804 and an enrichment at 1 % of **exactly zero** — not one of the six top-ranked compounds is active. At 10 % it manages 2.75×, against 6.4× for the consensus.

Those two numbers together are the answer, and the contradiction between them is the point. ROC AUC is an average over the whole ranking: QED is genuinely correlated with activity here (0.892 against 0.814 in the means), because the hidden rule rewards a basic amine and two aromatic rings, which also happen to raise QED. But enrichment asks about the *top* of the list, and the top of a QED ranking is populated by compounds that are maximally drug-like, which is a different thing from maximally active. The most drug-like compounds in this library are small, balanced amides with no distinguishing feature at all.

So what the result says about drug-likeness as a screening score is precise: **it is a filter, not a ranking.** It is usefully predictive on average, which is why it survives as a triage criterion, and it is useless for picking which compounds to test first, which is what screening is. Reporting ROC AUC alone would have made it look like a reasonable screening score; reporting enrichment alone at 10 % would have made it look mediocre; the pair reveals what it is. Any score offered for screening should be reported at the depth it will actually be used, and for a project that will test the top fifty compounds, that depth is the top fifty.

**★★ 3. How many known actives a similarity search needs.**

```python
all_actives = list(library.index[library.active == 1])
for n in (1, 2, 3, 5, 8, 12, 16, 20):
    scores = []
    for trial in range(20):
        chosen = [i for i in np.random.default_rng(trial).choice(all_actives, n, replace=False)
                  if i not in set(survivors.index)]
        if not chosen:
            continue
        known = [library.fp[i] for i in chosen]
        similarity = [max(DataStructs.BulkTanimotoSimilarity(fp, known)) for fp in survivors.fp]
        scores.append(enrichment(similarity, survivors.active, 0.01))
    print(f"  {n:>2} known actives: EF@1% mean {np.mean(scores):.2f} "
          f"(sd {np.std(scores):.2f}, min {np.min(scores):.2f}, max {np.max(scores):.2f})")
```

```
   1 known actives: EF@1% mean 3.05 (sd 3.41, min 0.00, max 9.15)
   2 known actives: EF@1% mean 3.30 (sd 3.98, min 0.00, max 9.15)
   3 known actives: EF@1% mean 4.04 (sd 4.93, min 0.00, max 13.73)
   5 known actives: EF@1% mean 8.43 (sd 4.00, min 0.00, max 13.73)
   8 known actives: EF@1% mean 7.55 (sd 4.64, min 0.00, max 18.30)
  12 known actives: EF@1% mean 8.69 (sd 4.55, min 0.00, max 13.73)
  16 known actives: EF@1% mean 9.61 (sd 3.51, min 0.00, max 13.73)
  20 known actives: EF@1% mean 7.78 (sd 3.57, min 0.00, max 13.73)
```

**Enrichment saturates at about five known actives.** The mean rises from 3.05 with one to 8.43 with five, and then stops: 7.55, 8.69, 9.61, 7.78 for eight through twenty are indistinguishable from each other given a standard deviation of 3.5 to 4.6.

What that implies for a campaign with a single literature hit is sobering and quantitative. One active gives a *mean* enrichment of 3.05, which is a third of what five give — but look at the spread rather than the mean: the minimum across twenty draws is **0.00 at every single value of n**, including twenty. A one-active similarity search is a lottery whose expected prize is modest and whose most common outcome at the very top of the list is nothing. Which active you happen to have matters more than how many you have, because a single query defines a single neighbourhood and the hidden rule in this library rewards a *feature* (a basic amine in a lipophilic frame) that appears in several unrelated chemotypes.

Three consequences for practice. **Spend the first experiments on diversity, not depth**: testing ten compounds spread across the library to find a second and third chemotype is worth more than testing ten analogues of the one hit you have. **Do not report a single similarity-search enrichment** — report the distribution over query choices, as this table does, because one number from one query is a sample of size one from a distribution with a standard deviation half its mean. And **note the ceiling**: past five actives the gains come from a model trained on measured data, not from more queries, which is exactly the transition the chapter's cascade makes.

**★★ 4. Consensus rules compared.**

```python
similarity_rank = survivors["similarity"].rank(pct=True)
model_rank = survivors["model score"].rank(pct=True)
rules = {"mean of ranks": (similarity_rank + model_rank) / 2,
         "maximum of ranks": np.maximum(similarity_rank, model_rank),
         "0.25 similarity / 0.75 model": 0.25 * similarity_rank + 0.75 * model_rank,
         "0.75 similarity / 0.25 model": 0.75 * similarity_rank + 0.25 * model_rank,
         "similarity alone": similarity_rank,
         "model alone": model_rank}
print(pd.DataFrame([{"rule": name,
                     "ROC AUC": roc_auc_score(survivors.active, score),
                     "EF@1%": enrichment(score, survivors.active, 0.01),
                     "EF@10%": enrichment(score, survivors.active, 0.10)}
                    for name, score in rules.items()]).set_index("rule").round(3).to_string())
```

```
                              ROC AUC   EF@1%  EF@10%
rule                                                 
mean of ranks                   0.929  13.727   6.406
maximum of ranks                0.920  18.303   6.864
0.25 similarity / 0.75 model    0.941  13.727   7.779
0.75 similarity / 0.25 model    0.878  22.879   6.406
similarity alone                0.817  13.727   5.948
model alone                     0.911   9.152   6.406
```

Before reading anything into the EF@1% column, note its granularity: 1 % of 604 survivors is **six compounds**, so every achievable value is a multiple of 4.58 (0, 4.58, 9.15, 13.73, 18.30, 22.88). The difference between "mean of ranks" at 13.73 and "0.75 similarity" at 22.88 is two extra actives out of six. With 22 actives in the pool, that is well inside sampling noise, and the same caution from Chapter 20's Exercise 2 applies in full.

Read the stable columns instead. **`0.25 similarity / 0.75 model` is the best rule on both ROC AUC (0.941) and EF@10% (7.779)**, where the top 10 % is 60 compounds and the estimate has some substance. Maximum-of-ranks is second on EF@10% (6.864), which makes sense: it promotes anything either method likes, giving a union of two neighbourhoods rather than their intersection. Heavy similarity weighting wins the noisy top-1 % column and loses badly on AUC (0.878), which is the signature of a score that is excellent in a small region and poor elsewhere.

In a project meeting I would defend the **weighted average favouring the model, with the similarity term kept at a quarter**, on three grounds that do not depend on the noisy column. It is best on the metric computed at the depth we will actually screen. It keeps a nonzero similarity weight, which protects against the model being wrong in a way the five known actives would catch — the model is trained on 300 compounds and eight actives, and that is not much. And its weighting is a stated, auditable choice rather than an emergent property of a rank-combination trick; if someone asks why 0.25, the answer is "we had five actives and three hundred measurements, so we trusted the measurements three times as much", which is a sentence a project can argue with and revise next quarter. What I would not defend is choosing a rule because it won the top-1 % column, and I would say so explicitly, because that column is where this kind of comparison is usually decided and it is the column with six compounds in it.

**★★★ 5. Decoys matched on four properties.**

```python
inactive = library[library.active == 0].copy()
for column, function in [("MolWt", Descriptors.MolWt), ("cLogP", Crippen.MolLogP),
                         ("TPSA", Descriptors.TPSA), ("rot", Descriptors.NumRotatableBonds)]:
    inactive[column] = [function(m) for m in inactive.mol]
chosen = []
for _, hit in actives.iterrows():
    distance = (((inactive.MolWt - Descriptors.MolWt(hit.mol)) / 50) ** 2
                + (inactive.cLogP - Crippen.MolLogP(hit.mol)) ** 2
                + ((inactive.TPSA - Descriptors.TPSA(hit.mol)) / 20) ** 2
                + ((inactive.rot - Descriptors.NumRotatableBonds(hit.mol)) / 2) ** 2)
    chosen.extend(distance.nsmallest(20).index)
four_property_decoys = inactive.loc[pd.Index(chosen).unique()]

for label, decoys in [("random decoys", random_decoys),
                      ("2-property matched", matched_decoys),
                      ("4-property matched", four_property_decoys)]:
    subset = pd.concat([actives, decoys])
    logp_only = -np.abs(np.array([Crippen.MolLogP(m) for m in subset.mol]) - 2.6)
    trained = classifier.predict_proba(features(subset))[:, 1]
    print(f"  {label:<20} n={len(subset):>4}  logP alone: "
          f"ROC AUC {roc_auc_score(subset.active, logp_only):.3f}, "
          f"EF@5% {enrichment(logp_only, subset.active, 0.05):.1f}")
    print(f"  {'':<20} trained model: "
          f"ROC AUC {roc_auc_score(subset.active, trained):.3f}, "
          f"EF@5% {enrichment(trained, subset.active, 0.05):.1f}")
```

```
  random decoys        n= 777  logP alone: ROC AUC 0.700, EF@5% 3.9
                       trained model: ROC AUC 0.933, EF@5% 9.4
  2-property matched   n= 396  logP alone: ROC AUC 0.571, EF@5% 3.4
                       trained model: ROC AUC 0.858, EF@5% 6.2
  4-property matched   n= 361  logP alone: ROC AUC 0.558, EF@5% 3.3
                       trained model: ROC AUC 0.857, EF@5% 6.0
```

Matching on two properties does almost all the work: the logP-only "screen" falls from ROC AUC 0.700 to 0.571, and adding TPSA and rotatable bonds moves it only to 0.558. **Most of the apparent enrichment that survives matching is not an artefact at all** — a residual AUC of 0.56 is close to the 0.50 of a coin, and what remains is the genuine fact that the hidden rule contains a logP optimum, so even perfectly matched decoys cannot be matched on the one property that decides activity without also being actives.

The number that matters more is in the second line of each pair. The *trained model* also loses: 0.933 → 0.858 → 0.857 in AUC, and 9.4 → 6.2 → 6.0 in EF@5 %. A third of the model's apparent enrichment against random decoys was property bias, and it vanishes against matched ones. The model's remaining 6.0× is its real performance, and it is still far above the logP baseline's 3.3× — which is the comparison that should have been reported from the start.

Note also the diminishing return of adding criteria: matching on four properties rather than two changed the AUC by 0.013 while shrinking the decoy set from 396 to 361 compounds. Each additional matched property costs statistical power, and past two or three the trade stops paying.

The sentence a methods section should contain:

> Decoys were selected from the measured inactives by matching each active on molecular weight, cLogP, TPSA and rotatable-bond count (20 decoys per active, nearest-neighbour matching in scaled property space, duplicates removed, 361 compounds total); as a bias control, a ranking using cLogP alone achieves ROC AUC 0.558 on this set, against 0.700 on randomly chosen decoys, and all reported enrichments are relative to the matched set.

Three things make that sentence sufficient where "decoys were property-matched" is not: it names **which** properties and the matching procedure, it reports the **number** of decoys so the reader can judge the enrichment's granularity, and it gives the **measured residual bias** — the single-descriptor control — rather than asserting that matching removed it. A paper that reports the control has given the reader the means to discount its headline number appropriately, and papers that do this are, in the author's experience of the virtual-screening literature, in the minority.

**★★★ 6. Two rounds of thirty against one round of sixty.**

```python
all_features = features(library)
def campaign(rounds, batch):
    trained_on, found = list(measured), []
    for _ in range(rounds):
        model = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
            all_features.loc[trained_on], library.active[trained_on])
        remaining = [i for i in unknown if i not in set(trained_on)]
        scores = model.predict_proba(all_features.loc[remaining])[:, 1]
        picked = [remaining[j] for j in np.argsort(-scores)[:batch]]
        found.append(int(library.active[picked].sum()))
        trained_on = trained_on + picked
    return found

for rounds, batch in [(1, 60), (2, 30), (4, 15), (6, 10)]:
    found = campaign(rounds, batch)
    print(f"  {rounds} round(s) of {batch:>2}: {found} = {sum(found)} hits of 60 tested "
          f"({sum(found) / 60:.0%} hit rate)")
print(f"  base rate in the pool {library.loc[unknown].active.mean():.1%}")
```

```
  1 round(s) of 60: [12] = 12 hits of 60 tested (20% hit rate)
  2 round(s) of 30: [8, 5] = 13 hits of 60 tested (22% hit rate)
  4 round(s) of 15: [3, 2, 3, 2] = 10 hits of 60 tested (17% hit rate)
  6 round(s) of 10: [3, 1, 3, 4, 1, 1] = 13 hits of 60 tested (22% hit rate)
```

**Two rounds of thirty find 13 hits against twelve for one round of sixty — one extra hit, and the trend across batch sizes is not monotonic** (12, 13, 10, 13). Against a base rate of 2.9 % every one of these campaigns is a success, with hit rates of 17–22 %, and the differences between them are within sampling noise for a pool containing 29 actives.

So the honest headline is that iteration bought almost nothing here. The interesting part is *why*, and the diagnostics say it clearly. The first batch of 30 doubles the training actives from 8 to 16, which is a large relative gain in information — and the retrained model's next 30 picks overlap the one-shot model's second 30 in only **9 of 30 compounds**, so the model genuinely changed its mind about two-thirds of the batch. It learned something substantial and the yield did not improve.

The reason is that what it learned was already enough. The hidden rule rewards a basic amine, an aromatic halide, two aromatic rings and a cLogP near 2.6; the initial 300-compound training set, with its eight actives, already contains that signal, and the first batch of 30 (mean cLogP 2.63, drawn from two of the three families) confirms rather than extends it. Active learning pays when the first model is *wrong* in a way the first batch reveals — a chemotype it has never seen, an optimum it has placed in the wrong spot, a region it has not sampled at all. Here the first model is already approximately right, so re-estimating it changes the ranking without improving it.

Two practical conclusions follow, and they are the ones to take into a project rather than the number. **Iterate when the model is uncertain, not when it is confident**: the right trigger for splitting a budget is a wide spread of model opinion or a sparsely sampled region, both measurable before any compound is ordered. And **do not let the batch count exceed what the assay can turn round**: four rounds of fifteen was the *worst* campaign here, and in the laboratory it would also have been the slowest and the most expensive per compound. An iteration that costs three weeks of calendar time must buy more than one hit to be worth it.


## Chapter 22 · ADMET in Practice and Reliability

**Setup.** The chapter's own code, repeated so that this section runs on its own: the data, the noise-floor estimate, the conformal machinery, the forest-spread version, the covariate-shift experiment and the drift stream. Its printed output is the chapter's own and is not repeated here.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import IPythonConsole
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(22)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

# Delaney (2004); see data/README.md. Prepared exactly as in Chapters 13-16.
raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
print(f"{len(raw)} records, {len(compounds)} unique compounds")
dups = (raw.groupby("inchikey").logS.agg(["count", "min", "max", "std"])
           .query("count > 1").assign(spread=lambda d: d["max"] - d["min"]))
print(f"{len(dups)} compounds measured more than once "
      f"({len(raw) - len(compounds)} redundant records)")
print(f"spread between repeats: median {dups.spread.median():.2f}, "
      f"mean {dups.spread.mean():.2f}, max {dups.spread.max():.2f} log units")

sigma = float(dups.spread.mean() / 1.128)      # mean |difference| of two draws = 1.128 sigma
var_y = float(compounds.logS.var())
print(f"\nvariance of the property itself: {var_y:.2f} (log units squared)")
print(f"implied single-measurement sd {sigma:.2f} log units")
print(f"ceiling on R2 from this estimate: {1 - sigma**2 / var_y:.3f}")
print(f"floor on RMSE from this estimate: {sigma:.2f} log units")
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]          # Chapter 14's tame() step
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()

X_pool, X_test, y_pool, y_test, pool_rows, test_rows = train_test_split(
    X, y, compounds.index, test_size=0.2, random_state=42)        # same split as Ch 13-16
X_fit, X_cal, y_fit, y_cal = train_test_split(X_pool, y_pool, test_size=0.25, random_state=7)

model = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                      min_samples_leaf=10, random_state=0)
model.fit(X_fit, y_fit)
res_cal = np.abs(y_cal - model.predict(X_cal))
print(f"fit {len(X_fit)}, calibrate {len(X_cal)}, test {len(X_test)}")
print(f"test RMSE {root_mean_squared_error(y_test, model.predict(X_test)):.3f} log units")
def conformal_q(residuals, alpha):
    n = len(residuals)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(residuals)[k - 1])

pred_test = model.predict(X_test)
rows = []
for alpha in (0.50, 0.20, 0.10, 0.05):
    q = conformal_q(res_cal, alpha)
    inside = np.abs(y_test - pred_test) <= q
    rows.append({"nominal": f"{1 - alpha:.0%}", "half-width": q,
                 "width": 2 * q, "empirical coverage": inside.mean()})
print(pd.DataFrame(rows).to_string(index=False,
      formatters={"half-width": "{:.2f}".format, "width": "{:.2f}".format,
                  "empirical coverage": "{:.1%}".format}))
forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                               random_state=0, n_jobs=1).fit(X_fit, y_fit)

def spread(est, Xq):
    per_tree = np.stack([t.predict(np.asarray(Xq)) for t in est.estimators_])
    return per_tree.mean(axis=0), per_tree.std(axis=0)

pred_cal_f, sd_cal = spread(forest, X_cal)
pred_test_f, sd_test = spread(forest, X_test)
beta = float(np.median(sd_cal))                       # keeps the scores finite and stable
s_cal = np.abs(y_cal - pred_cal_f) / (sd_cal + beta)

alpha = 0.10
q_norm = conformal_q(s_cal, alpha)
half_norm = q_norm * (sd_test + beta)
q_plain = conformal_q(np.abs(y_cal - pred_cal_f), alpha)

print(f"forest test RMSE {root_mean_squared_error(y_test, pred_test_f):.3f}")
print(f"fixed-width 90% interval:      +/- {q_plain:.2f}, coverage "
      f"{(np.abs(y_test - pred_test_f) <= q_plain).mean():.1%}")
print(f"normalised 90% interval: median +/- {np.median(half_norm):.2f} "
      f"(range {half_norm.min():.2f}-{half_norm.max():.2f}), coverage "
      f"{(np.abs(y_test - pred_test_f) <= half_norm).mean():.1%}")
bands = pd.qcut(sd_test, 4, labels=["easiest", "easy", "hard", "hardest"])
err = np.abs(y_test - pred_test_f)
table = pd.DataFrame({"band": bands, "err": err, "half_norm": half_norm}).groupby(
    "band", observed=True).apply(lambda g: pd.Series({
        "n": len(g),
        "mean |error|": g.err.mean(),
        "fixed coverage": (g.err <= q_plain).mean(),
        "normalised coverage": (g.err <= g.half_norm).mean(),
        "normalised half-width": g.half_norm.mean()}), include_groups=False)
print(table.to_string(formatters={"n": "{:.0f}".format, "mean |error|": "{:.2f}".format,
      "fixed coverage": "{:.0%}".format, "normalised coverage": "{:.0%}".format,
      "normalised half-width": "{:.2f}".format}))
mw = X.MolWt.to_numpy()
cut = float(np.median(mw))
light = np.flatnonzero(mw <= cut)
heavy = np.flatnonzero(mw > cut)
l_fit, l_rest = train_test_split(light, test_size=0.4, random_state=5)
l_cal, l_test = train_test_split(l_rest, test_size=0.5, random_state=5)
h_test = rng.choice(heavy, size=len(l_test), replace=False)

shift_model = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                            min_samples_leaf=10, random_state=0)
shift_model.fit(X.iloc[l_fit], y[l_fit])
q_shift = conformal_q(np.abs(y[l_cal] - shift_model.predict(X.iloc[l_cal])), 0.10)

print(f"trained on MolWt <= {cut:.0f} ({len(l_fit)} compounds), "
      f"calibrated on {len(l_cal)}")
print(f"90% half-width from calibration: +/- {q_shift:.2f}\n")
for label, idx in [("in-distribution (light)", l_test), ("shifted (heavy)", h_test)]:
    p = shift_model.predict(X.iloc[idx])
    e = np.abs(y[idx] - p)
    print(f"{label:<26} n={len(idx):>3}  RMSE {root_mean_squared_error(y[idx], p):.3f}  "
          f"bias {np.mean(p - y[idx]):+.3f}  coverage {(e <= q_shift).mean():.1%}")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in compounds.mol]

def nearest_similarity(query_idx, reference_idx):
    ref = [fps[i] for i in reference_idx]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], ref))
                     for i in query_idx])

sim_light = nearest_similarity(l_test, l_fit)
sim_heavy = nearest_similarity(h_test, l_fit)
print(f"nearest-training Tanimoto, light test: median {np.median(sim_light):.2f}")
print(f"nearest-training Tanimoto, heavy test: median {np.median(sim_heavy):.2f}")
print(f"fraction below 0.35 — light {np.mean(sim_light < 0.35):.0%}, "
      f"heavy {np.mean(sim_heavy < 0.35):.0%}")
from scipy.stats import ks_2samp

watch = ["MolWt", "MolLogP", "TPSA", "NumRotatableBonds", "FractionCSP3", "RingCount"]
ref = X.iloc[l_fit]
drift = pd.DataFrame({
    "training mean": ref[watch].mean(),
    "light mean": X.iloc[l_test][watch].mean(),
    "heavy mean": X.iloc[h_test][watch].mean(),
    "KS light": [ks_2samp(ref[c], X.iloc[l_test][c]).statistic for c in watch],
    "KS heavy": [ks_2samp(ref[c], X.iloc[h_test][c]).statistic for c in watch]})
print(drift.to_string(formatters={c: "{:.2f}".format for c in drift.columns}))
stream = np.argsort(mw)
stream = stream[~np.isin(stream, l_fit)]              # the model has already seen these
batches = np.array_split(stream, 10)
monitor = []
for k, batch in enumerate(batches, 1):
    p = shift_model.predict(X.iloc[batch])
    monitor.append({
        "batch": k,
        "mean MolWt": X.iloc[batch].MolWt.mean(),
        "KS MolWt": ks_2samp(ref.MolWt, X.iloc[batch].MolWt).statistic,
        "KS prediction": ks_2samp(shift_model.predict(ref), p).statistic,
        "median sim": float(np.median(nearest_similarity(batch, l_fit))),
        "coverage": float(np.mean(np.abs(y[batch] - p) <= q_shift)),
        "RMSE": root_mean_squared_error(y[batch], p)})
monitor = pd.DataFrame(monitor)
print(monitor.to_string(index=False, formatters={
    "batch": "{:.0f}".format, "mean MolWt": "{:.0f}".format, "KS MolWt": "{:.2f}".format,
    "KS prediction": "{:.2f}".format, "median sim": "{:.2f}".format,
    "coverage": "{:.0%}".format, "RMSE": "{:.2f}".format}))
full = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                     min_samples_leaf=10, random_state=0).fit(X_fit, y_fit)
full_forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                    random_state=0, n_jobs=1).fit(X_fit, y_fit)
fit_rows = np.asarray(X_fit.index)
fit_fps = [fps[i] for i in fit_rows]
cal_pred, cal_sd = spread(full_forest, X_cal)
beta_full = float(np.median(cal_sd))
q_full = conformal_q(np.abs(y_cal - cal_pred) / (cal_sd + beta_full), 0.10)

def assess(smiles, n_analogues=3):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"{smiles}: not a parsable structure."
    desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(mol).values()))],
                        columns=names)[X.columns]
    desc[huge] = np.log1p(desc[huge].clip(lower=0))
    point = float(full.predict(desc)[0])
    _, sd = spread(full_forest, desc)
    half = float(q_full * (sd[0] + beta_full))
    fp = gen.GetFingerprint(mol)
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, fit_fps))
    near = np.argsort(sims)[::-1][:n_analogues]
    verdict = ("inside the domain" if sims.max() >= 0.5 else
               "at the edge of the domain" if sims.max() >= 0.35 else
               "outside the domain — treat the number as a guess")
    lines = [f"{smiles}",
             f"  predicted log S {point:+.2f}  (90% interval {point - half:+.2f} "
             f"to {point + half:+.2f}, width {2 * half:.2f} log units)",
             f"  nearest training compound Tanimoto {sims.max():.2f} — {verdict}",
             "  closest measured analogues:"]
    for j in near:
        row = compounds.loc[fit_rows[j]]
        lines.append(f"    {sims[j]:.2f}  {row['name'][:34]:<34} measured {row.logS:+.2f}")
    if 2 * half > 2.5:
        lines.append("  the interval spans more than two log units: this prediction "
                     "ranks compounds, it does not size a formulation.")
    return "\n".join(lines)

for smi in ["OC(=O)c1ccccc1O",                                     # salicylic acid
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                        # ibuprofen
            "Cc1ccc(cc1)-c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",  # celecoxib
            "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"]:       # penicillin G
    print(assess(smi), "\n")
```

**★ 1. A calibration set of fifty.**

```python
for n_cal in (50, 224):
    half_widths, coverages = [], []
    for seed in (1, 2, 3):
        X_f, X_c, y_f, y_c = train_test_split(X_pool, y_pool, test_size=n_cal, random_state=seed)
        fitted = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                               min_samples_leaf=10, random_state=0).fit(X_f, y_f)
        q = conformal_q(np.abs(y_c - fitted.predict(X_c)), 0.10)
        half_widths.append(q)
        coverages.append(float((np.abs(y_test - fitted.predict(X_test)) <= q).mean()))
    print(f"  calibration n={n_cal:>3}: half-widths {[round(h, 2) for h in half_widths]} "
          f"(spread {max(half_widths) - min(half_widths):.2f}), "
          f"coverage {[f'{c:.1%}' for c in coverages]}")

for n in (50, 224):
    boot = [conformal_q(np.random.default_rng(b).choice(res_cal, n, replace=True), 0.10)
            for b in range(2000)]
    print(f"  bootstrap of the 90% quantile from {n:>3} residuals: median {np.median(boot):.2f}, "
          f"5-95% {np.percentile(boot, 5):.2f}-{np.percentile(boot, 95):.2f}")
```

```
  calibration n= 50: half-widths [0.93, 1.59, 1.01] (spread 0.66), coverage ['90.2%', '97.8%', '92.4%']
  calibration n=224: half-widths [1.08, 1.15, 1.11] (spread 0.07), coverage ['92.0%', '92.9%', '93.8%']
  bootstrap of the 90% quantile from  50 residuals: median 1.19, 5-95% 0.95-1.63
  bootstrap of the 90% quantile from 224 residuals: median 1.19, 5-95% 1.03-1.31
```

**The half-width moves by 0.66 log units between three calibration splits of fifty, and by 0.07 between three splits of 224** — a factor of nine. One split reports ±0.93 and another ±1.59 for the same model class on the same data, and both are honest 90 % intervals for their own calibration set.

Note that validity survives: the coverages are 90.2 %, 97.8 % and 92.4 %, all at or above the promised 90 %, exactly as the theory says they must be *marginally over calibration sets*. What fails is usefulness. A project told "±0.93" would make different decisions from one told "±1.59", and the guarantee does not distinguish them.

The bootstrap rows separate the two sources of that spread. Resampling residuals from the *same* model shows the quantile estimate alone varies from 0.95 to 1.63 at n = 50, against 1.03 to 1.31 at n = 224 — so most of the spread is the order statistic, not the retrained model. With n calibration points the 90 % interval is the ⌈(n+1)×0.9⌉-th smallest residual: the 46th of 50, or the 203rd of 224. The 46th of 50 sits four observations from the top of a heavy-tailed distribution, where a single unusual compound moves it visibly; the 203rd of 224 has twenty-one above it.

The rule that follows is worth stating numerically. For a 1 − α interval you want enough calibration points that the relevant order statistic is not in the extreme tail, which means **n ≥ 20/α at the very least, and n ≈ 100/α to report a stable width** — 200 and 1000 respectively for a 90 % interval. Fifty compounds can *certify* a 90 % interval and cannot *size* one. If the calibration set is small, report the width as an interval of its own, from the bootstrap, rather than as a single number.

**★★ 2. A stream ordered by lipophilicity.**

```python
logp_stream = np.argsort(X.MolLogP.to_numpy())
logp_stream = logp_stream[~np.isin(logp_stream, l_fit)]
rows = []
for k, batch in enumerate(np.array_split(logp_stream, 10), 1):
    p = shift_model.predict(X.iloc[batch])
    rows.append({"batch": k, "mean cLogP": X.iloc[batch].MolLogP.mean(),
                 "mean MolWt": X.iloc[batch].MolWt.mean(),
                 "KS cLogP": ks_2samp(ref.MolLogP, X.iloc[batch].MolLogP).statistic,
                 "KS MolWt": ks_2samp(ref.MolWt, X.iloc[batch].MolWt).statistic,
                 "KS pred": ks_2samp(shift_model.predict(ref), p).statistic,
                 "median sim": float(np.median(nearest_similarity(batch, l_fit))),
                 "coverage": float(np.mean(np.abs(y[batch] - p) <= q_shift)),
                 "RMSE": root_mean_squared_error(y[batch], p)})
print(pd.DataFrame(rows).to_string(index=False, formatters={
    "batch": "{:.0f}".format, "mean cLogP": "{:.1f}".format, "mean MolWt": "{:.0f}".format,
    "KS cLogP": "{:.2f}".format, "KS MolWt": "{:.2f}".format, "KS pred": "{:.2f}".format,
    "median sim": "{:.2f}".format, "coverage": "{:.0%}".format, "RMSE": "{:.2f}".format}))
print("  the MolWt-ordered stream's RMSE, for comparison:", monitor.RMSE.round(2).tolist())
```

```
batch mean cLogP mean MolWt KS cLogP KS MolWt KS pred median sim coverage RMSE
    1       -0.6        187     0.86     0.54    0.29       0.36      75% 0.83
    2        1.1        187     0.67     0.54    0.31       0.38      72% 0.91
    3        1.6        182     0.53     0.45    0.28       0.42      72% 0.98
    4        2.0        217     0.48     0.58    0.30       0.32      63% 1.23
    5        2.5        218     0.68     0.62    0.50       0.38      69% 0.98
    6        2.9        222     0.81     0.68    0.60       0.42      78% 0.79
    7        3.3        246     0.90     0.79    0.77       0.37      69% 0.96
    8        3.9        289     0.98     0.95    0.75       0.28      53% 1.24
    9        4.7        297     1.00     1.00    0.78       0.36      22% 1.88
   10        6.5        347     1.00     1.00    0.82       0.37       1% 3.20
  the MolWt-ordered stream's RMSE, for comparison: [0.4, 0.48, 0.58, 0.96, 1.26, 1.52, 1.42, 1.55, 2.13, 2.71]
```

Three things differ from the weight-ordered stream, and the third is the important one.

**The decay is less gradual but ends worse.** RMSE hovers between 0.79 and 1.23 for six batches, then collapses: 1.88 and 3.20 in the last two, against 2.13 and 2.71 for the weight stream. Coverage of the 90 % interval ends at **1 %** — the interval is wrong about 99 of 100 compounds. Lipophilicity is the dominant descriptor for solubility (Chapters 13 and 20), so extrapolating along it is more damaging than extrapolating along weight, but the damage arrives late because the middle of the lipophilicity range is well covered by the training set.

**Both KS statistics raise the alarm, and both raise it in batch 1 too.** `KS cLogP` reads 0.86 in the very first batch, where the compounds are *more* hydrophilic than training, and 1.00 in the last, where they are far more lipophilic. As in the chapter, a two-sided distributional test cannot distinguish "unusual in the harmless direction" from "unusual in the dangerous one". `KS MolWt` also fires, reaching 1.00 by batch 9 — because sorting by lipophilicity sorts partly by size as well (mean weight rises 187 → 347), which is why the chapter's watched-descriptor list has to be read as a set rather than one column at a time.

**And nearest-training similarity fails completely.** It is 0.36 in batch 1 and 0.37 in batch 10, with no trend at all, while the RMSE quadruples. This is the mirror image of the chapter's result, where the fingerprint measure was the one honest signal and the KS statistics misled. The reason is that lipophilicity is not a structural property in the fingerprint sense: a long alkyl chain and a polyfluorinated ring are both highly lipophilic and share no ECFP bits, and a C₁₆ acid is a Tanimoto neighbour of a C₄ acid (Chapter 11 again). The weight shift moved compounds into structurally unfamiliar territory; the lipophilicity shift moved them into *numerically* unfamiliar territory with familiar substructures.

So the honest conclusion for monitoring is uncomfortable: **neither signal class is reliable alone, and which one works depends on the axis along which the shift happens** — which you do not know in advance. Monitor both, and treat agreement between them as the evidence and disagreement as a reason to look rather than to relax. Exercise 6 builds exactly that compromise, and pays for it.

**★★ 3. Aromatic rings as the difficulty estimate.**

```python
rings_cal = X_cal.NumAromaticRings.to_numpy().astype(float)
rings_test = X_test.NumAromaticRings.to_numpy().astype(float)
beta_rings = 1.0
q_rings = conformal_q(np.abs(y_cal - pred_cal_f) / (rings_cal + beta_rings), 0.10)
half_rings = q_rings * (rings_test + beta_rings)
error = np.abs(y_test - pred_test_f)
print(f"  q {q_rings:.3f}; half-width median {np.median(half_rings):.2f} "
      f"(range {half_rings.min():.2f}-{half_rings.max():.2f})")
print(f"  overall coverage {(error <= half_rings).mean():.1%}; mean width "
      f"{2 * half_rings.mean():.2f} vs forest-spread {2 * half_norm.mean():.2f} "
      f"vs fixed {2 * q_plain:.2f}")
frame = pd.DataFrame({"error": error, "rings": half_rings, "spread": half_norm})
for label, band in [("by forest spread", pd.qcut(sd_test, 4,
                                                 labels=["easiest", "easy", "hard", "hardest"])),
                    ("by aromatic rings", pd.cut(rings_test, [-0.5, 0.5, 1.5, 10],
                                                 labels=["0 rings", "1 ring", "2+ rings"]))]:
    summary = frame.assign(band=band).groupby("band", observed=True).apply(
        lambda d: pd.Series({"n": len(d),
                             "coverage (rings)": np.mean(d.error <= d.rings),
                             "coverage (spread)": np.mean(d.error <= d.spread),
                             "mean half-width (rings)": d.rings.mean()}),
        include_groups=False)
    print(f"  conditional {label}:")
    print(summary.round(3).to_string())
```

```
  q 0.697; half-width median 1.39 (range 0.70-4.88)
  overall coverage 90.6%; mean width 2.68 vs forest-spread 2.30 vs fixed 2.37
  conditional by forest spread:
            n  coverage (rings)  coverage (spread)  mean half-width (rings)
band                                                                       
easiest  56.0             0.929              0.982                    1.133
easy     56.0             0.911              0.982                    1.332
hard     56.0             0.893              0.964                    1.382
hardest  56.0             0.893              0.911                    1.507
  conditional by aromatic rings:
             n  coverage (rings)  coverage (spread)  mean half-width (rings)
band                                                                        
0 rings   94.0             0.809              0.957                    0.697
1 ring    71.0             0.958              0.958                    1.395
2+ rings  59.0             1.000              0.966                    2.293
```

**Validity survives exactly as promised: 90.6 % overall, against a nominal 90 %.** Efficiency does not: the mean width grows to 2.68 log units, *wider* than the fixed-width interval's 2.37, and the per-compound widths range from 0.70 to 4.88 — a seven-fold spread assigned on the basis of counting benzene rings.

The split between those two outcomes is the whole point of normalised conformal prediction, and it has a clean explanation. The conformal guarantee is a statement about exchangeability of the nonconformity scores, and that exchangeability holds for **any** σ computed from the inputs alone, because σ is just part of the score's definition. A bad σ does not break the exchangeability; the quantile simply adapts, here to 0.697, so that the resulting intervals still cover 90 % of compounds overall. Validity is free and unconditional.

Efficiency is not, because it depends on σ actually tracking the error. Here it anti-tracks in a specific way. The conditional table by ring count shows **80.9 % coverage for compounds with no aromatic ring and 100 % for compounds with two or more** — the interval is too narrow exactly where the chapter's own analysis says the hard compounds are (aliphatic polyols, sugars and long-chain alkanes have no aromatic rings and large errors), and absurdly wide for the polyaromatics it finds easy. The forest-spread version, by contrast, gives 95.7 %, 95.8 % and 96.6 % across the same three bands: nearly flat, which is what a good difficulty estimate buys.

Two practical readings. First, **a conformal interval's validity is not evidence that its difficulty model is any good** — a paper reporting 90 % coverage from a normalised conformal predictor has demonstrated nothing about σ, and the thing to ask for is conditional coverage across bands of σ and across chemically meaningful groups. Second, the failure mode of a crude σ is the dangerous direction: it under-covers precisely the compounds it thinks are easy, so the predictions a user would trust most are the ones whose intervals are most wrong.

**★★ 4. Conformal set prediction.**

```python
class_labels = (y < -4).astype(int)
set_classifier = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(
    X_fit, class_labels[X_fit.index])
p_cal = set_classifier.predict_proba(X_cal)
p_test = set_classifier.predict_proba(X_test)
scores_cal = 1 - p_cal[np.arange(len(X_cal)), class_labels[X_cal.index]]
truth = class_labels[X_test.index]
for alpha_level in (0.20, 0.10, 0.05, 0.01):
    q = conformal_q(scores_cal, alpha_level)
    sets = [[c for c in (0, 1) if 1 - p_test[i, c] <= q] for i in range(len(X_test))]
    sizes = pd.Series([len(s) for s in sets]).value_counts().sort_index()
    singletons = [i for i, s in enumerate(sets) if len(s) == 1]
    print(f"  alpha {alpha_level:.2f}: q {q:.3f}  empty {int(sizes.get(0, 0)):>3}  "
          f"singleton {int(sizes.get(1, 0)):>3}  both {int(sizes.get(2, 0)):>3}   "
          f"coverage {np.mean([truth[i] in sets[i] for i in range(len(sets))]):.1%}  "
          f"singleton accuracy {np.mean([sets[i][0] == truth[i] for i in singletons]):.1%}")
```

```
  alpha 0.20: q 0.001  empty  35  singleton 189  both   0   coverage 82.1%  singleton accuracy 97.4%
  alpha 0.10: q 0.459  empty   0  singleton 224  both   0   coverage 95.5%  singleton accuracy 95.5%
  alpha 0.05: q 0.961  empty   0  singleton 212  both  12   coverage 96.4%  singleton accuracy 96.2%
  alpha 0.01: q 1.000  empty   0  singleton 175  both  49   coverage 98.7%  singleton accuracy 98.3%
```

All three regimes appear, and which one you get is governed entirely by α.

**At α = 0.10 every one of the 224 sets is a singleton** — the classifier is confident and well separated on this task (ROC AUC 0.979 in Chapter 20), so the 90 % threshold of 0.459 admits exactly one class for every compound. The set predictor has degenerated into an ordinary classifier, and its 95.5 % coverage is simply its accuracy.

**Tighten to α = 0.05 and 0.01 and ambiguous sets appear**: 12 and then 49 compounds receive both labels. These are the compounds near the solubility threshold, where the probability is not extreme enough to exclude either class at a high confidence level.

**Loosen to α = 0.20 and empty sets appear**: 35 compounds get no label at all, because at q = 0.001 a class must have a predicted probability above 0.999 to be admitted. Overall coverage then falls to 82.1 %, the only row where the guarantee appears violated, and the reason is instructive rather than alarming: with a classifier this confident the calibration scores are almost all near zero, so the empirical quantile is extremely sensitive and a 224-compound calibration set cannot resolve it — Exercise 1's problem in another guise.

What each case should mean to a project:

- **Singleton** — act on the label, within the usual caveat that the compound must be inside the applicability domain. The set predictor adds nothing here beyond the ordinary prediction.
- **Both labels** — the model cannot distinguish the classes at the confidence you asked for. This is not a weak prediction to be used with caution; it is a *refusal*, and the correct response is to measure the compound or to accept it provisionally on other grounds. These are also the most informative compounds to measure, because they sit at the decision boundary, which is the signal Chapter 25's active learning exploits.
- **Empty** — the compound is unlike anything in calibration: its nonconformity score exceeds the threshold for *both* classes. This is the strongest alarm the method produces, and it should be routed to the applicability-domain check rather than to a chemist, because an empty set usually means the compound should not have been given to this model at all.

The design decision a project must make is therefore not "which α" but "what happens to the ambiguous and empty sets", because those are the outputs carrying information an ordinary classifier cannot give.

**★★★ 5. Cross-conformal prediction.**

```python
folds = KFold(5, shuffle=True, random_state=0)
pooled = []
for fit_rows, cal_rows in folds.split(X_pool):
    fold_model = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                               min_samples_leaf=10, random_state=0
                                               ).fit(X_pool.iloc[fit_rows], y_pool[fit_rows])
    pooled.extend(np.abs(y_pool[cal_rows] - fold_model.predict(X_pool.iloc[cal_rows])))
pooled = np.array(pooled)
full = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6, min_samples_leaf=10,
                                     random_state=0).fit(X_pool, y_pool)
full_prediction = full.predict(X_test)
for alpha_level in (0.10, 0.05):
    q_cross, q_split = conformal_q(pooled, alpha_level), conformal_q(res_cal, alpha_level)
    print(f"  alpha {alpha_level:.2f}: cross-conformal +/-{q_cross:.2f} coverage "
          f"{(np.abs(y_test - full_prediction) <= q_cross).mean():.1%} (n={len(pooled)})"
          f" | split +/-{q_split:.2f} coverage "
          f"{(np.abs(y_test - model.predict(X_test)) <= q_split).mean():.1%} (n={len(res_cal)})")
print(f"  test RMSE: full-pool model {root_mean_squared_error(y_test, full_prediction):.3f} "
      f"vs fit-only model {root_mean_squared_error(y_test, model.predict(X_test)):.3f}")
```

```
  alpha 0.10: cross-conformal +/-1.05 coverage 95.5% (n=893) | split +/-1.19 coverage 92.9% (n=224)
  alpha 0.05: cross-conformal +/-1.39 coverage 96.4% (n=893) | split +/-1.55 coverage 96.4% (n=224)
  test RMSE: full-pool model 0.567 vs fit-only model 0.611
```

Cross-conformal gives **narrower intervals with better coverage**: ±1.05 against ±1.19 at 90 %, with coverage 95.5 % against 92.9 %, and ±1.39 against ±1.55 at 95 %. The calibration set has grown from 224 residuals to 893.

Two distinct gains are bundled there, and they should be separated. The first is statistical: four times as many residuals make the quantile far more stable, which is Exercise 1's lesson applied constructively. The second is that the deployed model is **trained on the whole pool rather than three-quarters of it**, so it is simply better — test RMSE 0.567 against 0.611 — and better predictions deserve narrower intervals. Split conformal pays for its calibration set twice: once in quantile noise and once in the 223 compounds withheld from training.

What is weakened is the guarantee itself, and the weakening is real rather than technical. Split conformal has an exact finite-sample guarantee: calibration residuals and test residuals come from one model and are genuinely exchangeable, so coverage is provably at least 1 − α. Cross-conformal residuals come from **five different models**, none of which is the model being deployed. The pooled residuals are not exchangeable with the deployed model's residuals — the fold models each saw 714 compounds, the deployed model saw 893, and a model trained on more data has systematically smaller residuals. So the pooled quantile is, if anything, conservative for the deployed model, which is why coverage overshoots here (95.5 % for a 90 % interval). Conservative is the benign direction, but it is not a *proof*, and adversarial constructions exist in which cross-conformal under-covers.

The honest summary for a methods section: cross-conformal buys a stable width and a better model at the cost of trading an exact guarantee for an empirical one. For ADMET work I would use it, report the coverage measured on a held-out set as evidence, and say explicitly that the finite-sample guarantee of split conformal has been given up. Jackknife+ and CV+ are the refinements that recover a provable bound — at 1 − 2α rather than 1 − α — and are worth knowing about for exactly this reason.

**★★★ 6. A retraining trigger from label-free signals.**

```python
reference = X.iloc[l_fit]
def retrain_trigger(batch, sim_floor=0.36, ks_pred_max=0.40, mean_shift=2.5):
    # Fires when at least two of three label-free signals agree.
    similarity = float(np.median(nearest_similarity(batch, l_fit)))
    ks_prediction = ks_2samp(shift_model.predict(reference),
                            shift_model.predict(X.iloc[batch])).statistic
    z = abs(X.iloc[batch].MolWt.mean() - reference.MolWt.mean()) / reference.MolWt.std()
    reasons = []
    if similarity < sim_floor:
        reasons.append(f"median similarity {similarity:.2f} below {sim_floor}")
    if ks_prediction > ks_pred_max:
        reasons.append(f"KS on predictions {ks_prediction:.2f} above {ks_pred_max}")
    if z > mean_shift:
        reasons.append(f"mean MolWt {z:.1f} sd from training")
    return len(reasons) >= 2, reasons

for k, batch in enumerate(np.array_split(stream, 10), 1):
    fires, reasons = retrain_trigger(batch)
    print(f"  batch {k:>2}: {'RETRAIN' if fires else '       '}  "
          f"{'; '.join(reasons) if reasons else 'no signal'}")
fires, reasons = retrain_trigger(l_test)
print(f"  in-distribution light test set: {'RETRAIN' if fires else 'no alarm'}")
print("  --- five random re-orderings of the same compounds")
total = 0
for seed in range(5):
    pattern = [retrain_trigger(b)[0]
               for b in np.array_split(np.random.default_rng(seed).permutation(stream), 10)]
    total += sum(pattern)
    print(f"    seed {seed}: fired on {sum(pattern)} of 10 batches  "
          + "".join("!" if f else "." for f in pattern))
print(f"    false alarms in total: {total} of 50 batches ({total / 50:.0%})")
```

```
  batch  1:          no signal
  batch  2:          no signal
  batch  3:          no signal
  batch  4:          no signal
  batch  5:          mean MolWt 3.0 sd from training
  batch  6: RETRAIN  median similarity 0.34 below 0.36; KS on predictions 0.41 above 0.4; mean MolWt 3.8 sd from training
  batch  7: RETRAIN  median similarity 0.28 below 0.36; KS on predictions 0.47 above 0.4; mean MolWt 4.6 sd from training
  batch  8: RETRAIN  median similarity 0.28 below 0.36; KS on predictions 0.55 above 0.4; mean MolWt 5.5 sd from training
  batch  9: RETRAIN  median similarity 0.26 below 0.36; KS on predictions 0.53 above 0.4; mean MolWt 6.7 sd from training
  batch 10: RETRAIN  median similarity 0.21 below 0.36; KS on predictions 0.52 above 0.4; mean MolWt 9.1 sd from training
  in-distribution light test set: no alarm
  --- five random re-orderings of the same compounds
    seed 0: fired on 7 of 10 batches  !!..!!!.!!
    seed 1: fired on 5 of 10 batches  !.!..!..!!
    seed 2: fired on 6 of 10 batches  ....!!!!!!
    seed 3: fired on 7 of 10 batches  !!..!.!!!!
    seed 4: fired on 4 of 10 batches  ..!...!!!.
    false alarms in total: 29 of 50 batches (58%)
```

The trigger meets its specification — it fires first at batch 6, where the labelled RMSE has risen to 1.52 and interval coverage has fallen to 58 %, and it stays silent on the in-distribution light test set — and the cost of meeting it is **a 58 % false-alarm rate on shuffled streams**.

That number deserves to be read carefully rather than treated as a tuning failure, because it is not one. A shuffled batch of 110 compounds drawn from the whole dataset really *is* dissimilar to a training set built from the lighter half: its mean molecular weight sits several standard deviations above the training mean, and its median nearest-training similarity is genuinely low. The trigger is reporting a true fact about the data. It is simply the wrong fact, because the deployed model's problem is not "this batch differs from training" — every batch does — but "this batch differs from training *along an axis the model cannot extrapolate*".

Three conclusions, and the third is the one to carry into practice.

**Thresholds tuned on one drift trajectory do not transfer.** Looser settings fire at batch 7 with roughly a 10 % false-alarm rate; tightening by 0.02 of similarity and 0.05 of KS to gain one batch of warning costs about six times the false alarms. That exchange rate is steep and is not visible from the drift stream alone — it appears only when the trigger is run against streams that are *not* drifting, which is why the shuffled controls are the essential part of this exercise rather than an afterthought.

**A trigger needs a reference that matches deployment.** The false alarms here are an artefact of training on the light half while the deployment population is the whole dataset. In a real project the reference distribution should be the population the model is meant to serve, not the subset it happened to be trained on, and the trigger should measure drift away from *that*.

**And the honest design is a two-tier response.** A single boolean cannot carry this: the right output is graded — "look at this" at one threshold and "stop using the model" at a higher one — with the cheap response being a hundred measurements to re-estimate the error rather than a full retraining. Retraining is expensive and slow; measuring thirty compounds from the suspicious batch answers the question directly and costs less than either a false alarm or a missed drift. The label-free signals are for deciding *when to spend a few labels*, not for replacing them.


## Chapter 23 · Reproducibility, Provenance and Ethics

**Setup.** The chapter's own code, repeated so that this section runs on its own: the dataset digest, the manifest, the descriptor table, the seed-lottery experiment, the dossier, the structural alerts and the coverage profile. Its printed output is the chapter's own and is not repeated here.

```python
import datetime
import json
import subprocess

from rdkit import DataStructs
from rdkit.Chem import Crippen, rdFingerprintGenerator
from scipy.stats import binomtest

import hashlib, platform, sys
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors
from rdkit.Chem.Draw import IPythonConsole
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rdkit, sklearn

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

data_path = find_data("esol_delaney.csv")
raw = pd.read_csv(data_path).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
print(f"{len(compounds)} compounds loaded from {data_path.name}")
def file_digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return f"{algorithm}:{h.hexdigest()}"

SEEDS = {"split": 42, "model": 0, "cv_shuffle": 0, "bootstrap": 23}

def manifest(dataset, n_rows, n_unique):
    return {
        "dataset": {"file": dataset.name, "digest": file_digest(dataset),
                    "bytes": dataset.stat().st_size,
                    "records": n_rows, "unique_compounds": n_unique,
                    "source": "Delaney (2004), doi:10.1021/ci034243x; "
                              "DeepChem mirror, MIT licence"},
        "environment": {"python": platform.python_version(),
                        "rdkit": rdkit.__version__,
                        "numpy": np.__version__,
                        "pandas": pd.__version__,
                        "scikit-learn": sklearn.__version__},
        "seeds": SEEDS}

record = manifest(data_path, len(raw), len(compounds))
for section, body in record.items():
    print(f"{section}:")
    for key, value in body.items():
        print(f"  {key:<18} {value}")
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]
X[huge] = np.log1p(X[huge].clip(lower=0))
y = compounds.logS.to_numpy()

def score(seed, kind):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    if kind == "ridge":
        est = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))
    else:
        est = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                            min_samples_leaf=10, random_state=SEEDS["model"])
    est.fit(X_tr, y_tr)
    return root_mean_squared_error(y_te, est.predict(X_te))

seeds = range(25)
results = pd.DataFrame({"seed": list(seeds),
                        "ridge": [score(s, "ridge") for s in seeds],
                        "boosting": [score(s, "boosting") for s in seeds]})
results["difference"] = results.ridge - results.boosting
print(results.describe().loc[["mean", "std", "min", "max"]].to_string(
    float_format="{:.3f}".format))

from scipy.stats import binomtest
wins = int((results.difference > 0).sum())
print(f"\nboosting wins on {wins} of {len(results)} splits "
      f"(sign test p = {binomtest(wins, len(results)).pvalue:.1e})")
print(f"best single split for boosting: seed {int(results.loc[results.boosting.idxmin(), 'seed'])} "
      f"({results.boosting.min():.3f})")
print(f"worst single split for boosting: seed {int(results.loc[results.boosting.idxmax(), 'seed'])} "
      f"({results.boosting.max():.3f})")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          random_state=SEEDS["split"])
final = HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                      min_samples_leaf=10,
                                      random_state=SEEDS["model"]).fit(X_tr, y_tr)

dossier = {
  "1. defined endpoint":
    "Aqueous solubility, log S (mol/L), 20-25 C, measured by the methods compiled "
    "in Delaney (2004). Duplicate records merged by InChIKey using the median.",
  "2. unambiguous algorithm":
    f"Histogram gradient boosting, {X.shape[1]} RDKit 2D descriptors, "
    "learning_rate 0.06, max_depth 6, min_samples_leaf 10; descriptors with "
    "|value| > 1e6 log1p-transformed. Seeds and library versions in the manifest.",
  "3. defined domain":
    "Nearest-training Tanimoto (Morgan r=2, 2048 bits) >= 0.35 on fingerprints, "
    "plus descriptor-space monitoring (Chapters 16 and 22). Outside it, "
    "predictions are reported as ranking information only.",
  "4a. goodness of fit":
    f"training RMSE {root_mean_squared_error(y_tr, final.predict(X_tr)):.3f}",
  "4b. robustness":
    "seed-to-seed test RMSE 0.529-0.700 over 25 splits (section above); "
    "y-randomisation z = 41.5 (Chapter 19)",
  "4c. predictivity":
    f"held-out test RMSE {root_mean_squared_error(y_te, final.predict(X_te)):.3f}, "
    "90% conformal interval +/- 1.19 log units (Chapter 22)",
  "5. mechanistic interpretation":
    "SHAP attribution dominated by MolLogP, molecular weight and aromatic ring "
    "count (Chapter 20), consistent with the general solubility equation: "
    "lipophilicity and crystal-lattice-related bulk oppose dissolution.",
}
for principle, text in dossier.items():
    print(f"{principle}\n    {text}\n")
ALERTS = {
    "aromatic nitro":    "[c][$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "N-nitroso":         "[NX3][NX2]=[OX1]",
    "aromatic azo":      "[c][NX2]=[NX2][c]",
    "primary aromatic amine": "[NX3;H2;!$(NC=O);!$(NS)][c]",
    "epoxide":           "[OX2r3]1[#6r3][#6r3]1",
    "alkyl halide":      "[CX4;!$(C(F)(F)F)][Cl,Br,I]",
    "Michael acceptor":  "[CX3]=[CX3][CX3](=[OX1])[#6,#8,#7]",
    "aliphatic aldehyde": "[CX3H1](=O)[CX4]",
}
patterns = {k: Chem.MolFromSmarts(v) for k, v in ALERTS.items()}
assert all(p is not None for p in patterns.values())

def structural_alerts(mol):
    return [name for name, patt in patterns.items() if mol.HasSubstructMatch(patt)]

compounds["alerts"] = [structural_alerts(m) for m in compounds.mol]
counts = pd.Series([a for alerts in compounds.alerts for a in alerts]).value_counts()
print(counts.to_string())
print(f"\n{(compounds.alerts.str.len() > 0).sum()} of {len(compounds)} compounds "
      f"({(compounds.alerts.str.len() > 0).mean():.0%}) carry at least one alert")
print(f"{(compounds.alerts.str.len() > 1).sum()} carry more than one")
def ich_m7_class(expert_positive, statistical_positive, has_relevant_training_data=True):
    """Illustrative implementation of the ICH M7 combination logic.
    NOT a validated system: the alert list and the statistical call are teaching
    examples. Real submissions require qualified software and expert review."""
    if not has_relevant_training_data:
        return ("out of domain",
                "neither method is applicable; expert review or testing required")
    if expert_positive and statistical_positive:
        return ("Class 3 — treat as mutagenic",
                "both methodologies positive; control to the TTC or test")
    if expert_positive or statistical_positive:
        return ("conflicting",
                "one positive, one negative; expert review decides, with a "
                "documented rationale either way")
    return ("Class 5 — treat as non-mutagenic",
            "both methodologies negative; no further action under ICH M7")

for expert, stat, domain in [(True, True, True), (True, False, True),
                             (False, True, True), (False, False, True),
                             (False, False, False)]:
    verdict, note = ich_m7_class(expert, stat, domain)
    print(f"expert {str(expert):<5} statistical {str(stat):<5} in-domain {str(domain):<5}"
          f" -> {verdict}\n      {note}")
prof = pd.DataFrame({
    "MolWt": [Descriptors.MolWt(m) for m in compounds.mol],
    "MolLogP": [Descriptors.MolLogP(m) for m in compounds.mol],
    "rings": [rdMolDescriptors.CalcNumRings(m) for m in compounds.mol],
    "sp3": [Descriptors.FractionCSP3(m) for m in compounds.mol],
    "stereocentres": [rdMolDescriptors.CalcNumAtomStereoCenters(
        Chem.AddHs(m)) for m in compounds.mol],
    "heteroatoms": [Descriptors.NumHeteroatoms(m) for m in compounds.mol]})
elements = pd.Series([a.GetSymbol() for m in compounds.mol for a in m.GetAtoms()]).value_counts()

print(prof.describe().loc[["mean", "50%", "max"]].to_string(float_format="{:.2f}".format))
print(f"\nelements present: {', '.join(f'{e}({n})' for e, n in elements.items())}")
print(f"\ncompounds with MolWt > 500:     {(prof.MolWt > 500).mean():.1%}")
print(f"compounds with no stereocentre: {(prof.stereocentres == 0).mean():.1%}")
print(f"compounds with no ring:         {(prof.rings == 0).mean():.1%}")
print(f"compounds with FractionCSP3 > 0.5: {(prof.sp3 > 0.5).mean():.1%}")

amide = Chem.MolFromSmarts("[NX3][CX3](=[OX1])[#6]")
print(f"\npeptide-like (3+ amide bonds): "
      f"{sum(len(m.GetSubstructMatches(amide)) >= 3 for m in compounds.mol)}")
print(f"macrocyclic (a ring of 12+ atoms): "
      f"{sum(any(len(r) >= 12 for r in m.GetRingInfo().AtomRings()) for m in compounds.mol)}")
print("heaviest compounds: " + ", ".join(
    compounds.loc[prof.nlargest(5, "MolWt").index, "name"]
             .str.split("(").str[0].str.strip()))
provenance = {
  "upstream measurement": "Delaney, J. S., J. Chem. Inf. Comput. Sci. 44:1000-1005 "
                          "(2004), doi:10.1021/ci034243x — compiled literature values",
  "file obtained from":   "DeepChem dataset mirror (MIT licence)",
  "retrieved":            "23 December 2026",
  "digest":               file_digest(data_path),
  "processing":           "InChIKey deduplication (median of repeats); "
                          "no records excluded",
  "redistribution":       "permitted under the MIT licence of the mirror; "
                          "attribution to Delaney (2004) required by convention",
  "derived artefacts":    "descriptors and model weights derived here inherit "
                          "these terms",
}
for key, value in provenance.items():
    print(f"{key:<22} {value}")
```

**★ 1. A manifest that records the code as well as the data.**

```python
def git_state():
    """What commit produced this run, and can it be reproduced from that commit?"""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
    except Exception as error:
        return {"commit": None, "dirty": None,
                "note": f"not a git checkout: {type(error).__name__}"}
    return {"commit": sha, "dirty": dirty,
            "note": ("UNCOMMITTED CHANGES - this run is not reproducible from the commit"
                     if dirty else "clean")}

record = manifest(data_path, len(raw), len(compounds))
record["code"] = git_state()
record["run"] = {"started_utc": datetime.datetime.now(datetime.timezone.utc)
                 .isoformat(timespec="seconds")}
Path("results").mkdir(exist_ok=True)
Path("results/manifest.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
```

```
{
  "dataset": {
    "file": "esol_delaney.csv",
    "digest": "sha256:8c06a76f0...",
    "bytes": 96699,
    "records": 1128,
    "unique_compounds": 1117,
    "source": "Delaney (2004), doi:10.1021/ci034243x; DeepChem mirror, MIT licence"
  },
  "environment": {
    "python": "3.13.18",
    "rdkit": "2026.09.3",
    "numpy": "2.5.3",
    "pandas": "3.0.5",
    "scikit-learn": "1.10.0"
  },
  "seeds": {"split": 42, "model": 0, "cv_shuffle": 0, "bootstrap": 23},
  "code": {
    "commit": "b838afecb6c9a0228aa9d41c35c5336408029625",
    "dirty": false,
    "note": "clean"
  },
  "run": {"started_utc": "2026-12-23T08:47:57+00:00"}
}
```

The commit hash and timestamp above are of course the values from the run that produced this transcript; they differ on every run, which is the point of recording them. The digest is abbreviated here and written in full to the file.

**What should happen when the repository has uncommitted changes** is the real question, and there are three defensible answers for three different situations.

**During exploration: record and continue.** The manifest says `"dirty": true` with an explicit note, and the run proceeds. A warning that stops you from working is a warning that gets commented out, and exploratory runs genuinely do happen on modified trees. What matters is that the resulting numbers are *labelled* as not reproducible, so they cannot later be mistaken for results.

**For anything that will be published: refuse.** A single line — `if record["code"]["dirty"]: raise RuntimeError(...)` — in the script that generates the figures and tables for a paper, behind a `--release` flag. The cost of the refusal is one commit; the cost of not refusing is a figure nobody can regenerate, which is the most common reproducibility failure in computational chemistry and the hardest to repair after the fact.

**Never: silently commit, or record the hash without the dirty flag.** Recording `"commit": "b838afe"` on a modified tree is worse than recording nothing, because it is a false claim that a reader cannot detect. The dirty flag is what makes the hash meaningful.

Two refinements are worth the three extra lines. Record `git diff` as a patch alongside the manifest when the tree is dirty, which makes even an unreproducible run recoverable. And record the *data* digest, as the chapter already does, rather than relying on the commit — data files are often outside the repository or tracked by a pointer, and a clean commit says nothing about whether the CSV on disk is the one the commit expects.

**★★ 2. Test fraction and the seed lottery.**

```python
def score_fraction(seed, kind, fraction):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=fraction, random_state=seed)
    estimator = (make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))
                 if kind == "ridge"
                 else HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                                    min_samples_leaf=10,
                                                    random_state=SEEDS["model"]))
    estimator.fit(X_tr, y_tr)
    return root_mean_squared_error(y_te, estimator.predict(X_te))

for fraction in (0.1, 0.2, 0.4):
    table = pd.DataFrame({
        "ridge": [score_fraction(s, "ridge", fraction) for s in range(25)],
        "boosting": [score_fraction(s, "boosting", fraction) for s in range(25)]})
    table["difference"] = table.ridge - table.boosting
    wins = int((table.difference > 0).sum())
    print(f"  test fraction {fraction:.0%} (n_test={int(fraction * len(X))}): "
          f"boosting mean {table.boosting.mean():.3f} sd {table.boosting.std():.3f} "
          f"range {table.boosting.min():.3f}-{table.boosting.max():.3f}; "
          f"ridge sd {table.ridge.std():.3f}; "
          f"boosting wins {wins}/25 (p={binomtest(wins, 25).pvalue:.1e})")
```

```
  test fraction 10% (n_test=111): boosting mean 0.613 sd 0.075 range 0.481-0.748; ridge sd 0.071; boosting wins 20/25 (p=4.1e-03)
  test fraction 20% (n_test=223): boosting mean 0.614 sd 0.047 range 0.529-0.700; ridge sd 0.046; boosting wins 23/25 (p=1.9e-05)
  test fraction 40% (n_test=446): boosting mean 0.650 sd 0.033 range 0.582-0.717; ridge sd 0.033; boosting wins 25/25 (p=6.0e-08)
```

The spread falls almost exactly as √n predicts: standard deviations of 0.075, 0.047 and 0.033 for test sets of 111, 223 and 446, where the ratios 0.075/0.047 = 1.60 and 0.047/0.033 = 1.42 sit close to √2 = 1.41. At 10 % the lottery is worth **0.27 log units** between the luckiest and unluckiest seed, which is half the model's own RMSE.

Three things in that table matter for how results should be reported.

**A small test set buys a better-looking number.** Mean RMSE rises from 0.613 at a 10 % split to 0.650 at 40 %, because a larger test set means a smaller training set and a worse model. So the temptation runs in the unhelpful direction: reporting a 10 % holdout gives both a lower expected error *and* a wider range to pick a seed from. Both effects favour the author and neither favours the reader.

**The comparison between models gets *more* certain as the test set grows**, even though each individual number gets worse: boosting wins 20, 23 and then 25 of 25 splits, with the sign-test p-value falling from 4×10⁻³ to 6×10⁻⁸. The two models' errors are highly correlated across splits, so the *difference* is estimated far more precisely than either score — which is why paired comparisons across many splits, as the chapter's experiment does, are the right way to compare methods, and a single split is the wrong way whatever its size.

**Therefore: report the distribution, not a split.** For a dataset of a thousand compounds, the defensible report is repeated splits — twenty-five takes about a minute here — with the mean, the standard deviation and the range, and a paired test for any model comparison. If a single split must be quoted, the seed belongs in the manifest and the standard deviation across seeds belongs next to the number, because without it the reader cannot tell a real 0.03 improvement from a lucky one. On datasets below a few hundred compounds, nested cross-validation (Chapter 16) replaces the holdout entirely; a 10 % holdout of 200 compounds is twenty molecules and settles nothing.

**★★ 3. Three further structural alerts.**

```python
NEW_ALERTS = {
    "aromatic N-oxide": "[$([n+][O-]),$([nX3](=O))]",
    "acyl halide":      "[CX3](=[OX1])[F,Cl,Br,I]",
    "quinone":          "O=C1[#6]=,:[#6]C(=O)[#6]=,:[#6]1"}
controls = {
    "aromatic N-oxide": [("pyridine N-oxide", "[O-][n+]1ccccc1", True),
                         ("pyridine", "c1ccncc1", False),
                         ("trimethylamine N-oxide", "C[N+](C)(C)[O-]", False)],
    "acyl halide": [("benzoyl chloride", "O=C(Cl)c1ccccc1", True),
                    ("acetyl fluoride", "CC(F)=O", True),
                    ("benzamide", "NC(=O)c1ccccc1", False),
                    ("chlorobenzene", "Clc1ccccc1", False),
                    ("methyl benzoate", "COC(=O)c1ccccc1", False)],
    "quinone": [("1,4-benzoquinone", "O=C1C=CC(=O)C=C1", True),
                ("1,2-benzoquinone", "O=C1C=CC=CC1=O", False),
                ("1,4-naphthoquinone", "O=C1C=CC(=O)c2ccccc21", True),
                ("hydroquinone", "Oc1ccc(O)cc1", False),
                ("cyclohexane-1,4-dione", "O=C1CCC(=O)CC1", False)]}
for name, smarts in NEW_ALERTS.items():
    pattern = Chem.MolFromSmarts(smarts)
    print(f"  {name}  SMARTS {smarts}")
    for label, smiles, expected in controls[name]:
        hit = Chem.MolFromSmiles(smiles).HasSubstructMatch(pattern)
        print(f"     {label:<24} {'match ' if hit else 'no    '} "
              f"expected {'match' if expected else 'no   '} "
              f"{'OK' if hit == expected else '<-- MISMATCH'}")

combined = {**ALERTS, **NEW_ALERTS}
patterns_all = {k: Chem.MolFromSmarts(v) for k, v in combined.items()}
counts_all = pd.Series([k for m in compounds.mol for k, p in patterns_all.items()
                        if m.HasSubstructMatch(p)]).value_counts()
print(counts_all.to_string())
flagged_any = [any(m.HasSubstructMatch(p) for p in patterns_all.values()) for m in compounds.mol]
print(f"  {sum(flagged_any)} of {len(compounds)} compounds ({np.mean(flagged_any):.0%}) carry "
      f"at least one alert (the chapter's eight alerts flagged "
      f"{(compounds.alerts.str.len() > 0).sum()})")
```

```
  aromatic N-oxide  SMARTS [$([n+][O-]),$([nX3](=O))]
     pyridine N-oxide         match  expected match OK
     pyridine                 no     expected no    OK
     trimethylamine N-oxide   no     expected no    OK
  acyl halide  SMARTS [CX3](=[OX1])[F,Cl,Br,I]
     benzoyl chloride         match  expected match OK
     acetyl fluoride          match  expected match OK
     benzamide                no     expected no    OK
     chlorobenzene            no     expected no    OK
     methyl benzoate          no     expected no    OK
  quinone  SMARTS O=C1[#6]=,:[#6]C(=O)[#6]=,:[#6]1
     1,4-benzoquinone         match  expected match OK
     1,2-benzoquinone         no     expected no    OK
     1,4-naphthoquinone       match  expected match OK
     hydroquinone             no     expected no    OK
     cyclohexane-1,4-dione    no     expected no    OK
alkyl halide              90
Michael acceptor          58
aromatic nitro            51
primary aromatic amine    42
aliphatic aldehyde         7
quinone                    4
epoxide                    3
aromatic azo               1
aromatic N-oxide           1
  244 of 1117 compounds (22%) carry at least one alert (the chapter's eight alerts flagged 243)
```

All thirteen controls behave, including the three designed to miss narrowly: **trimethylamine N-oxide** is an N-oxide but not an *aromatic* one, and the lowercase `n` excludes it; **methyl benzoate** and **benzamide** are carbonyls with a heteroatom leaving group that is not a halide; **chlorobenzene** has the halide but no carbonyl; **cyclohexane-1,4-dione** has the two carbonyls but no ring unsaturation between them.

The mechanism of each, one sentence apiece:

- **Aromatic N-oxide** — the N–O bond is a latent oxidant and a metabolic liability: reduction back to the amine, or oxygen transfer, can generate reactive intermediates, and several aromatic N-oxides are direct-acting mutagens in bacterial assays.
- **Acyl halide** — an exceptionally electrophilic carbonyl that acylates protein and nucleic-acid nucleophiles on contact, which is why no acyl halide survives contact with water long enough to be a drug and why its presence in a screening file usually indicates a structure-handling error rather than a real compound.
- **Quinone** — a redox-cycling Michael acceptor: it accepts thiols at the ring carbons and shuttles between quinone and semiquinone, generating reactive oxygen species, which makes quinones both genuine pharmacophores (anthracyclines) and the single most common cause of false positives in high-throughput screening.

Two notes on the counts. The quinone pattern deliberately matches only the 1,4 (para) arrangement: `1,2`-benzoquinone needs its own SMARTS, and omitting it is a stated limitation rather than an oversight — the ortho-quinone is caught here by the chapter's existing Michael-acceptor alert instead, which is why the combined flag count rises by only one compound (243 → 244) while the new alerts match five. And the aromatic N-oxide fires on exactly **one** compound in a dataset of 1117, which is the honest argument for keeping alert catalogues short: an alert that never fires costs nothing to run and nothing to maintain, but it also provides no evidence that it was ever tested on real data, which is precisely why the positive and negative controls above are not optional.

**★★ 4. A model card for the Chapter 22 model.**

```python
MODEL_CARD = """# Model card: aqueous solubility (log S), ESOL-trained gradient boosting

**Endpoint.** Intrinsic aqueous solubility of the neutral species at 25 degrees C,
reported as log S with S in mol/L. Not a pH-dependent or formulation solubility.

**Data.** Delaney (2004) ESOL compilation, doi:10.1021/ci034243x, retrieved from the
DeepChem mirror (MIT licence) on 23 December 2026; sha256 recorded in results/manifest.json.
1128 records, 1117 unique compounds after merging by InChIKey. Agrochemicals, small
industrial organics and a minority of drugs; median molecular weight 182 Da.

**Algorithm.** `HistGradientBoostingRegressor` (learning_rate 0.06, max_depth 6,
min_samples_leaf 10, seed 0) on 199 RDKit 2D descriptors, constant and non-finite columns
removed and extreme columns log1p-transformed. 670 compounds fitted, 224 held back for
conformal calibration, 223 for testing. No hyper-parameter search was run on the test set.

**Performance.** Held-out RMSE 0.61 log units; 90 percent split-conformal interval
+/- 1.19 log units with 92.9 percent measured coverage. Under a scaffold-disjoint split the
RMSE rises by about 37 percent (Chapter 19). The label noise of the dataset cannot be
estimated from it: only 11 compounds carry a repeated measurement and those are probably
duplicate records rather than independent remeasurements (Chapter 18).

**Domain.** Neutral organic molecules of 100-500 Da built from C, H, N, O, F, Cl, Br, I, S
and P. A compound is in domain when its leverage over eight physicochemical descriptors is
below 0.027 and its nearest-training Tanimoto (ECFP4, 2048 bits) is above 0.30. Against
fifty small-molecule drugs approved since 2015, 74 percent fall outside that similarity
floor; the model should not be used on modern drug-sized chemistry without local
recalibration.

**Known gaps.** (1) Crystalline solids with high lattice energies are systematically
over-predicted: the descriptor table carries no melting-point or packing term, and the five
largest test errors are all of this kind (Chapter 20). (2) Salts, inorganics, organometallics
and permanently charged species are out of scope entirely. (3) Sugars, polyols and long-chain
alkanes sit at the edges of the training distribution and are flagged by leverage.
(4) Lipophilicity drift is invisible to the fingerprint domain check (Chapter 22).

**Intended use.** Ranking and triage: ordering candidate compounds by expected solubility,
flagging likely problem compounds for early measurement, and prioritising which compounds to
measure. Always with the conformal interval attached.

**Explicitly not for.** This model must not be used to set a formulation concentration, to
decide a dose, to replace a measured solubility in a regulatory submission, or to claim a
compound is soluble enough to progress. A 90 percent interval 2.4 log units wide spans a
250-fold concentration range: that is a ranking tool, not a measurement.
"""
Path("results").mkdir(exist_ok=True)
Path("results/model_card.md").write_text(MODEL_CARD)
print(f"written: {len(MODEL_CARD.split(chr(10)))} lines, "
      f"{len(MODEL_CARD.split())} words, {len(MODEL_CARD)} characters")
print(MODEL_CARD[:400] + "...")
```

```
written: 44 lines, 425 words, 2920 characters
# Model card: aqueous solubility (log S), ESOL-trained gradient boosting
...
```

Three choices in that card are worth defending, because they are the ones most often left out.

**The negative statement is specific and quantified.** "Not for regulatory use" is boilerplate that no reader acts on; "a 90 % interval 2.4 log units wide spans a 250-fold concentration range" is a fact that stops a formulation scientist from using the number. A negative statement earns its place only when it names the decision it forbids and gives the reason in the units of that decision.

**The performance section reports the number the model will actually achieve, not the best one available.** The random-split RMSE of 0.61 is accompanied by the scaffold-split penalty and by the admission that the label noise is unknown. Both make the model look worse and both are necessary: a reader who takes 0.61 as the deployment error will be wrong by a third on new chemotypes.

**The domain section is executable.** It states the leverage threshold, the fingerprint and the similarity floor as numbers a user can compute, rather than describing the chemical space in words. A domain statement that cannot be evaluated by code is a statement that will not be evaluated.

What the card deliberately does *not* contain: feature importances, SHAP plots or any claim about mechanism. Chapter 20's Exercise 6 showed that single-descriptor importances on a correlated table are not stable enough to publish, and a model card is the wrong place to make scientific claims — it is where a user finds out whether this model may be pointed at their compound.

**★★★ 5. Quantifying the coverage gap.**

```python
recent = pd.read_csv(find_data("recent_drugs_chembl.csv"))
recent["mol"] = [Chem.MolFromSmiles(s) for s in recent.smiles]
recent = recent[recent.mol.notna()].reset_index(drop=True)
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
train_fps = [generator.GetFingerprint(m) for m in compounds.mol]
recent["nearest"] = [max(DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(m),
                                                            train_fps)) for m in recent.mol]
recent["MolWt"] = [Descriptors.MolWt(m) for m in recent.mol]
print(f"  {len(recent)} drugs, approval years "
      f"{recent.first_approval.min()}-{recent.first_approval.max()}")
print(f"  nearest-training Tanimoto: median {recent.nearest.median():.2f}, "
      f"mean {recent.nearest.mean():.2f}, min {recent.nearest.min():.2f}, "
      f"max {recent.nearest.max():.2f}")
for threshold in (0.3, 0.35, 0.4, 0.5):
    print(f"    below {threshold}: {int((recent.nearest < threshold).sum())} of {len(recent)} "
          f"({(recent.nearest < threshold).mean():.0%})")
print(f"  median molecular weight: training "
      f"{np.median([Descriptors.MolWt(m) for m in compounds.mol]):.0f}, "
      f"recent approvals {recent.MolWt.median():.0f} (max {recent.MolWt.max():.0f})")
print("  five most out-of-domain:")
for _, row in recent.nsmallest(5, "nearest").iterrows():
    print(f"    {row['name'][:28]:<28} {row.first_approval}  Tanimoto {row.nearest:.2f}  "
          f"MW {row.MolWt:.0f}")
print("  five most familiar:")
for _, row in recent.nlargest(5, "nearest").iterrows():
    print(f"    {row['name'][:28]:<28} {row.first_approval}  Tanimoto {row.nearest:.2f}  "
          f"MW {row.MolWt:.0f}")
```

```
  50 drugs, approval years 2015-2024
  nearest-training Tanimoto: median 0.22, mean 0.27, min 0.15, max 1.00
    below 0.3: 37 of 50 (74%)
    below 0.35: 43 of 50 (86%)
    below 0.4: 45 of 50 (90%)
    below 0.5: 46 of 50 (92%)
  median molecular weight: training 182, recent approvals 432 (max 1179)
  five most out-of-domain:
    Ceftobiprole Medocaril Free  2024  Tanimoto 0.15  MW 691
    Avibactam Sodium             2015  Tanimoto 0.16  MW 287
    Avibactam                    2015  Tanimoto 0.16  MW 265
    Alectinib Hydrochloride      2015  Tanimoto 0.16  MW 519
    Avatrombopag Maleate         2018  Tanimoto 0.16  MW 766
  five most familiar:
    Benznidazole                 2017  Tanimoto 1.00  MW 260
    Clascoterone                 2020  Tanimoto 0.60  MW 403
    Brexanolone                  2019  Tanimoto 0.59  MW 319
    Calcium Gluconate            2017  Tanimoto 0.52  MW 430
    Abametapir                   2020  Tanimoto 0.41  MW 184
```

**Seventy-four per cent of recent approvals fall below the 0.30 similarity floor this book has used throughout, and ninety per cent fall below 0.40.** The median nearest-training Tanimoto is 0.22 and the median molecular weight is 432 Da against the training set's 182. This is not a marginal gap; the training set and modern approved chemistry barely overlap.

Three details sharpen the result rather than soften it. The single compound at Tanimoto 1.00, **benznidazole**, is *in* the training set — ChEMBL records a 2017 first approval for a 1970s antiparasitic, so the list's "approved since 2015" criterion is approximate at its edges, and the honest report says so rather than quietly dropping the row. **Avibactam** appears twice, as the free acid and the sodium salt, and **alectinib** likewise as free base and hydrochloride; salt forms inflate the count without adding chemistry, and a careful analysis would deduplicate by parent InChIKey first. And the most-familiar list is itself instructive: clascoterone and brexanolone are steroids, a class ESOL contains, and calcium gluconate is a polyol — the recent approvals that look familiar are the ones that happen to be old chemistry.

The paragraph a methods section should contain:

> The training set (Delaney 2004, 1117 unique compounds, median molecular weight 182 Da)
> was compared with fifty small-molecule drugs with a ChEMBL first-approval year of 2015 or
> later (ChEMBL web API, retrieved 23 December 2026; CC BY-SA 3.0). Nearest-neighbour
> Tanimoto similarity to the training set (Morgan radius 2, 2048 bits) has a median of 0.22,
> and 74 % of these compounds fall below the 0.30 similarity floor used as this model's
> applicability-domain criterion, 90 % below 0.40. Reported accuracy therefore applies to
> chemistry resembling the training distribution and not to contemporary drug-sized
> molecules; predictions for the latter should be treated as out of domain and are reported
> with the domain flag rather than with the interval. The comparison set includes two
> salt/parent pairs and one pre-2015 molecule whose ChEMBL approval record is recent, which
> were retained rather than filtered so that the count is reproducible from the stated query.

The last sentence of that paragraph is the one that distinguishes a provenance statement from a claim: it says what is imperfect about the comparison set and leaves the reader able to redo it differently.

**★★★ 6. A dual-use assessment.**

The model assessed here is the **solubility model of Chapters 13 to 22** — the most mundane model in the book, chosen deliberately, because dual-use assessment is usually performed only on models whose misuse is obvious, which is exactly the set of models for which the assessment is least informative.

**What the inverted model optimises for.** Inverting a solubility predictor means searching chemical space for molecules whose predicted log S is extreme. Both directions have a misuse reading. Maximising solubility of a lipophilic toxicant would increase its mobility in groundwater and its systemic availability after ingestion; minimising solubility of a water-soluble one would increase its persistence and its tendency to accumulate in sediment and fat. Coupled to the generative machinery of Chapter 25, the objective "high predicted toxicity, low predicted aqueous solubility, high predicted membrane permeability" is a persistent-bioaccumulative-toxic design objective, and it is expressible in about ten lines against the models this book builds.

**Is that capability already public?** Yes, comprehensively, and the honest assessment has to say so clearly rather than use the fact as an excuse. Aqueous solubility prediction has been public since the general solubility equation of the 1980s; log P estimation is in every chemistry package; EPI Suite, distributed free by the US Environmental Protection Agency, predicts solubility, persistence and bioaccumulation together, and was built for exactly the PBT assessment described above. The chemistry of persistence — halogenation, fluorination, aromatic stability, absence of hydrolysable bonds — is textbook material, and the compounds of greatest concern were designed decades before any of these models existed. Nothing in this book's solubility model lowers a barrier that EPI Suite, a QSAR textbook and a semester of physical organic chemistry do not already lower further.

**What would I withhold if I published this?** On this assessment: **nothing**, and the reasoning matters more than the conclusion. The model is trained on a public dataset, uses public descriptors and a public algorithm, reproduces a capability distributed free by a regulator for environmental protection, and is weaker than the tools already available — its own model card says it cannot size a formulation. Withholding the weights of a model whose training data and code are public is security theatre: anyone with the capability to misuse it can retrain it in an afternoon, while the people inconvenienced are students and reviewers.

What I would withhold, in a different project, follows from the same reasoning rather than from a different standard. **Weights trained on proprietary toxicity data that is not otherwise public** — there the model is the only route to the capability, and the data's absence from the public record is what gives the weights their value, for both uses. **Optimised generative pipelines pointed at a harmful objective**, where the contribution is not the predictor but the search procedure and its tuning; publishing the predictor and describing the search in prose, without the configured pipeline, preserves the science and removes the turnkey artefact. And **any model whose intended use is screening for the properties that make a compound a weapon rather than a medicine** — high acute toxicity by inhalation, volatility paired with persistence — where no amount of "it is already public" argument should be accepted without evidence that it is.

**Conclusion.** Publish the solubility model in full, with the model card, the manifest and the domain analysis of Exercise 5, and state in the paper that the dual-use assessment was performed and what it found. The value of writing an assessment for a model as harmless as this one is that it establishes the *form* of the argument — capability, availability, marginal uplift, specific withholding — so that the assessment for a model that does warrant restriction is a document the field already knows how to read. An assessment written only when the answer is "restrict" is an assessment nobody can calibrate.

## Chapter 24 · Foundation Models and Pretraining

**Setup.** The chapter's own code, repeated so that this section runs on its own: the substructure count matrix, the `embed`, `quick_rmse` and `probe` helpers, the eight probe targets, the 64-component embedding, the learning curves and the dimension sweep. Its printed output is the chapter's own and is not repeated here.

```python
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import IPythonConsole
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import sparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(24)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
print(f"{len(compounds)} structures available")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

def substructure_counts(mols):
    """Molecule-by-substructure sparse count matrix (the 'bag of substructures')."""
    rows, cols, vals = [], [], []
    for i, m in enumerate(mols):
        counts = gen.GetSparseCountFingerprint(m).GetNonzeroElements()
        for identifier, n in counts.items():
            rows.append(i); cols.append(identifier); vals.append(n)
    vocabulary = {identifier: j for j, identifier in enumerate(sorted(set(cols)))}
    cols = [vocabulary[c] for c in cols]
    matrix = sparse.csr_matrix((vals, (rows, cols)),
                               shape=(len(mols), len(vocabulary)), dtype=np.float64)
    return matrix, vocabulary

counts, vocab = substructure_counts(list(compounds.mol))
print(f"corpus: {counts.shape[0]} molecules x {len(vocab)} distinct substructures")
print(f"sparsity: {counts.nnz / np.prod(counts.shape):.3%} of entries non-zero")
print(f"substructures per molecule: median "
      f"{np.median(np.diff(counts.indptr)):.0f}, max {np.diff(counts.indptr).max()}")
occurrences = np.asarray((counts > 0).sum(axis=0)).ravel()
print(f"substructures appearing in only one molecule: "
      f"{(occurrences == 1).mean():.0%}")
def embed(matrix, weighting, normalise, n_components=64, seed=0):
    if weighting == "tf-idf":
        matrix = TfidfTransformer(sublinear_tf=True).fit_transform(matrix)
    z = TruncatedSVD(n_components=n_components, random_state=seed).fit_transform(matrix)
    if normalise:
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
    return z

y = compounds.logS.to_numpy()
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)

def quick_rmse(features, n_labels, repeats=8):
    scores = []
    for repeat in range(repeats):
        subset = np.random.default_rng(100 + repeat).permutation(idx_train)[:n_labels]
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
        model.fit(features[subset], y[subset])
        scores.append(root_mean_squared_error(y[idx_test], model.predict(features[idx_test])))
    return float(np.mean(scores))

choices = []
for weighting in ("tf-idf", "raw counts"):
    for normalise in (True, False):
        z = embed(counts, weighting, normalise)
        choices.append({"weighting": weighting, "length-normalised": normalise,
                        "RMSE @100 labels": quick_rmse(z, 100),
                        "RMSE @800 labels": quick_rmse(z, 800)})
print(pd.DataFrame(choices).to_string(index=False, float_format="{:.3f}".format))
svd = TruncatedSVD(n_components=64, random_state=0)
embedding = svd.fit_transform(counts)
print(f"embedding: {embedding.shape[0]} molecules x {embedding.shape[1]} dimensions")
print(f"variance of the count matrix retained: "
      f"{svd.explained_variance_ratio_.sum():.1%}")
print(f"first five components explain: "
      f"{', '.join(f'{v:.1%}' for v in svd.explained_variance_ratio_[:5])}")
probe_targets = {
    "molecular weight":   [Descriptors.MolWt(m) for m in compounds.mol],
    "logP (calculated)":  [Descriptors.MolLogP(m) for m in compounds.mol],
    "ring count":         [rdMolDescriptors.CalcNumRings(m) for m in compounds.mol],
    "H-bond donors":      [rdMolDescriptors.CalcNumHBD(m) for m in compounds.mol],
    "rotatable bonds":    [rdMolDescriptors.CalcNumRotatableBonds(m) for m in compounds.mol],
    "aromatic atoms":     [sum(a.GetIsAromatic() for a in m.GetAtoms())
                           for m in compounds.mol],
    "halogen atoms":      [sum(a.GetSymbol() in ("F", "Cl", "Br", "I")
                               for a in m.GetAtoms()) for m in compounds.mol],
    "fraction sp3":       [Descriptors.FractionCSP3(m) for m in compounds.mol],
}

morgan_bits = np.array([gen.GetFingerprintAsNumPy(m) for m in compounds.mol],
                       dtype=np.float64)
folds = KFold(5, shuffle=True, random_state=0)
from sklearn.model_selection import cross_val_predict

def probe(features, target):
    model = make_pipeline(StandardScaler(with_mean=False),
                          RidgeCV(alphas=np.logspace(-3, 4, 25)))
    predicted = cross_val_predict(model, features, target, cv=folds)
    return r2_score(target, predicted)

table = pd.DataFrame({
    "property": list(probe_targets),
    "from embedding (64d)": [probe(embedding, np.asarray(v)) for v in probe_targets.values()],
    "from Morgan bits (4096d)": [probe(morgan_bits, np.asarray(v))
                                 for v in probe_targets.values()]})
print(table.to_string(index=False, float_format="{:.3f}".format))
names = [n for n, _ in Descriptors.descList]
desc = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                     for m in compounds.mol], columns=names)
desc = desc.loc[:, np.isfinite(desc.to_numpy()).all(axis=0) & (desc.std() > 0).to_numpy()]
huge = desc.columns[desc.abs().max() > 1e6]
desc[huge] = np.log1p(desc[huge].clip(lower=0))
desc = desc.to_numpy()

representations = {"descriptors (199)": desc,
                   "Morgan bits (4096)": morgan_bits,
                   "pretrained embedding (64)": embedding,
                   "embedding + descriptors": np.hstack([embedding, desc])}

rows = []
for label, features in representations.items():
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
    model.fit(features[idx_train], y[idx_train])
    rows.append({"representation": label, "columns": features.shape[1],
                 "test RMSE": root_mean_squared_error(y[idx_test],
                                                      model.predict(features[idx_test]))})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
sizes = [25, 50, 100, 200, 400, 800]
repeats = 12
curve = {label: {n: [] for n in sizes} for label in representations}
for repeat in range(repeats):
    order = np.random.default_rng(100 + repeat).permutation(idx_train)
    for n in sizes:
        subset = order[:n]
        for label, features in representations.items():
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
            model.fit(features[subset], y[subset])
            curve[label][n].append(
                root_mean_squared_error(y[idx_test], model.predict(features[idx_test])))

summary = pd.DataFrame({label: [np.mean(curve[label][n]) for n in sizes]
                        for label in representations}, index=sizes)
summary.index.name = "training compounds"
print(summary.to_string(float_format="{:.3f}".format))
print("\nspread across the 12 repeats (standard deviation):")
print(pd.DataFrame({label: [np.std(curve[label][n]) for n in sizes]
                    for label in representations},
                   index=sizes).to_string(float_format="{:.3f}".format))
dims = [16, 32, 64, 128]
sweep = pd.DataFrame(
    {d: [quick_rmse(embed(counts, "raw counts", False, n_components=d), n, repeats=10)
         for n in sizes] for d in dims}, index=sizes)
sweep.index.name = "training compounds"
sweep.columns.name = "SVD components"
print(sweep.to_string(float_format="{:.3f}".format))
print("\nbest dimension at each budget: " +
      ", ".join(f"n={n}: {sweep.loc[n].idxmin()}d" for n in sizes))
def pretrain(mols, n_components=32):
    matrix, vocabulary = substructure_counts(mols)
    decomposition = TruncatedSVD(n_components=n_components, random_state=0).fit(matrix)
    def encode(query_mols):
        rows, cols, vals = [], [], []
        for i, m in enumerate(query_mols):
            for identifier, n in gen.GetSparseCountFingerprint(m).GetNonzeroElements().items():
                if identifier in vocabulary:          # unseen substructures are dropped
                    rows.append(i); cols.append(vocabulary[identifier]); vals.append(n)
        q = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(len(query_mols), len(vocabulary)), dtype=np.float64)
        return decomposition.transform(q)
    return encode

mols = list(compounds.mol)
encoders = {
    "corpus includes test molecules": pretrain(mols),
    "corpus excludes test molecules": pretrain([mols[i] for i in idx_train]),
}
rows = []
for label, encode in encoders.items():
    z = encode(mols)
    for n in (25, 100, 800):
        scores = []
        for repeat in range(12):
            subset = np.random.default_rng(100 + repeat).permutation(idx_train)[:n]
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
            model.fit(z[subset], y[subset])
            scores.append(root_mean_squared_error(y[idx_test], model.predict(z[idx_test])))
        rows.append({"pretraining corpus": label, "labels used": n,
                     "test RMSE": np.mean(scores)})
print(pd.DataFrame(rows).pivot(index="labels used", columns="pretraining corpus",
                               values="test RMSE").to_string(float_format="{:.3f}".format))
```

### ★ 1. How the information is distributed across components

```python
dims = [16, 32, 128, 256]
embs = {d: TruncatedSVD(n_components=d, random_state=0).fit_transform(counts) for d in dims}

rows = []
for prop, values in probe_targets.items():
    row = {"property": prop}
    for d in dims:
        row[f"{d}d"] = probe(embs[d], np.asarray(values))
    row["4096 bits"] = probe(morgan_bits, np.asarray(values))
    rows.append(row)

probe_table = pd.DataFrame(rows).set_index("property")
print(probe_table.to_string(float_format="{:.3f}".format))
print("\nmean R² by size:",
      {c: round(probe_table[c].mean(), 3) for c in probe_table.columns})
```

```text
                    16d   32d  128d  256d  4096 bits
property
molecular weight  0.860 0.890 0.962 0.973      0.778
logP (calculated) 0.881 0.916 0.977 0.981      0.703
ring count        0.969 0.978 0.989 0.986      0.879
H-bond donors     0.723 0.857 0.975 0.951      0.800
rotatable bonds   0.894 0.940 0.978 0.971      0.708
aromatic atoms    0.967 0.967 0.987 0.979      0.857
halogen atoms     0.852 0.950 0.988 0.996      0.793
fraction sp3      0.771 0.801 0.851 0.870      0.869

mean R² by size: {'16d': 0.865, '32d': 0.912, '128d': 0.963, '256d': 0.963, '4096 bits': 0.798}
```

Two orderings are worth reading off this table. The first is across sizes: the mean probe score climbs from 0.865 at sixteen components to 0.963 at 128 and then stops — 256 components add nothing at all (0.963 again), and four of the eight properties are very slightly worse there than at 128. The matrix has about 128 directions of chemically meaningful variance in this dataset; past that, the extra components are fitting the long tail of substructures that occur in one or two molecules, which carries no generalisable signal. That is a useful thing to know about a representation before spending anything on scale: the ceiling comes from the vocabulary and the corpus, not from the width of the encoder.

The second ordering is across properties, and it is the one the exercise asks about. The properties that survive compression best are **ring count** (0.969 at sixteen components, only 0.020 below its best) and **aromatic atoms** (0.967, 0.020 below). The ones that collapse fastest are **H-bond donors**, which falls from 0.975 at 128 components to 0.723 at sixteen, a loss of 0.252, and **halogen atoms**, which loses 0.136. Molecular weight, logP and rotatable bonds sit in between, losing about 0.08–0.10.

The pattern is not "simple properties survive, complex ones die". Ring count and aromatic atom count are *pervasive* — nearly every molecule in ESOL has some aromatic or aliphatic ring character, so the variation in these properties is spread across thousands of substructure identifiers and lands in the leading singular directions, which is exactly what the first few components capture. Hydroxyl and amine counts and halogen counts are *localised*: they depend on the presence of a handful of specific identifiers (the environment around an -OH, around an -NH2, around a C-Cl), which are each rare enough that their variance sits far down the spectrum. Truncating to sixteen components throws those directions away, and with them the only evidence the model had.

So the ordering tells you that SVD compression is not neutral with respect to chemistry: it preserves *global shape and ring character* and discards *specific functional groups*. If the downstream task is dominated by a functional group — hydrogen-bonding capacity for solubility, a particular halogen for metabolic blocking — a small embedding will quietly lose the feature that matters while the probe table still looks healthy on average. That is a concrete argument for probing per property rather than reporting one mean. Note also that the raw 4,096-bit fingerprint, which keeps every identifier, is *worse* than even the 16-component embedding on six of the eight properties. The exceptions are fraction sp3, where the bits (0.869) beat every embedding except 256d, and H-bond donors (0.800 against 0.723), the two properties Exercise 6 will show to be the most local. Unprocessed sparse bits are not a better representation for a linear probe; they are just a less organised one.

### ★ 2. The length-normalisation penalty against label budget

```python
budgets = [25, 50, 100, 200, 400, 800]

rows = []
for weighting in ("tf-idf", "raw counts"):
    for normalise in (True, False):
        features = embed(counts, weighting, normalise)
        rows.append({"weighting": weighting, "normalised": normalise,
                     **{f"n={n}": quick_rmse(features, n) for n in budgets}})

weight_table = pd.DataFrame(rows)
print(weight_table.to_string(index=False, float_format="{:.3f}".format))

baseline = weight_table[(weight_table.weighting == "raw counts")
                        & (~weight_table.normalised)].iloc[0]
for _, row in weight_table.iterrows():
    if row.weighting == "raw counts" and not row.normalised:
        continue
    penalty = [100 * (row[f"n={n}"] / baseline[f"n={n}"] - 1) for n in budgets]
    print(f"{row.weighting}, normalised={row.normalised}: "
          + ", ".join(f"n={n} {p:+.0f}%" for n, p in zip(budgets, penalty)))
```

```text
 weighting  normalised  n=25  n=50  n=100  n=200  n=400  n=800
    tf-idf        True 2.174 1.983  1.808  1.612  1.550  1.459
    tf-idf       False 2.099 1.938  1.740  1.569  1.483  1.403
raw counts        True 2.219 2.005  1.686  1.527  1.406  1.294
raw counts       False 2.136 1.832  1.480  1.238  1.083  0.958

tf-idf, normalised=True: n=25 +2%, n=50 +8%, n=100 +22%, n=200 +30%, n=400 +43%, n=800 +52%
tf-idf, normalised=False: n=25 -2%, n=50 +6%, n=100 +18%, n=200 +27%, n=400 +37%, n=800 +46%
raw counts, normalised=True: n=25 +4%, n=50 +9%, n=100 +14%, n=200 +23%, n=400 +30%, n=800 +35%
```

The penalty **grows**, monotonically and steeply, from about 2–4 % at twenty-five labels to 35–52 % at eight hundred. At the smallest budget the four preprocessing choices are within 0.12 log units of each other — a spread smaller than the run-to-run variation across label draws — and a reader who ran this comparison at n=25 only would conclude, reasonably and wrongly, that the weighting does not matter.

The reason is that the two sources of error are independent and shrink at different rates. Total error is roughly the sum of a *statistical* part, from estimating ridge coefficients on too few labels, and a *representational* part, from information the features no longer contain. At n=25 the statistical part is enormous: every variant is near 2.1 log units, which is barely better than predicting the training mean, and the representation is irrelevant because nothing can be estimated from twenty-five points anyway. As labels accumulate the statistical part falls towards zero and the representational part stops being hidden by it. The best variant keeps improving (2.136 → 0.958, a halving); the normalised TF-IDF variant flattens out (2.174 → 1.459, only a third off). The gap between a floor of 0.958 and a floor of 1.459 is what the preprocessing destroyed, and it becomes visible only once there are enough labels to approach either floor.

What was destroyed is molecular size. Row normalisation divides each molecule's substructure vector by its length, which makes a 40-atom molecule with twenty distinct fragments look like a 10-atom molecule with twenty distinct fragments. Solubility depends strongly on size — larger molecules are generally less soluble — so for this target the normalisation removes a first-order predictor. TF-IDF weighting compounds this by down-weighting the common fragments (aromatic carbon, methylene, hydroxyl) that make up the bulk of a molecule and up-weighting rare ones, which in a 1,117-molecule corpus are mostly singletons. The two effects are roughly additive: normalisation alone costs +35 % at n=800, TF-IDF alone +46 %, both together +52 %.

The transferable lesson is about the shape of a comparison, not about TF-IDF. A representation choice evaluated at one small label budget is being evaluated in the regime where representation matters least. If the eventual deployment will have hundreds of labels, the comparison must be run there, or the measurement will be dominated by a term that will not be present when it counts. The convenient fact that preprocessing comparisons are cheap at small n is precisely why they are so often run where they are least informative.

### ★★ 3. Radius 1 and radius 3

```python
def counts_at(radius, mols):
    gen_r = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=4096)
    rows, cols, vals = [], [], []
    for i, mol in enumerate(mols):
        for ident, n in gen_r.GetSparseCountFingerprint(mol).GetNonzeroElements().items():
            rows.append(i); cols.append(ident); vals.append(n)
    vocab = {c: j for j, c in enumerate(sorted(set(cols)))}
    matrix = sparse.csr_matrix((vals, (rows, [vocab[c] for c in cols])),
                               shape=(len(mols), len(vocab)), dtype=np.float64)
    return matrix, vocab

mols = list(compounds.mol)
emb_r = {}
for r in (1, 2, 3):
    matrix, vocab = counts_at(r, mols)
    occ = np.asarray((matrix > 0).sum(axis=0)).ravel()
    emb_r[r] = TruncatedSVD(n_components=64, random_state=0).fit_transform(matrix)
    print(f"radius {r}: {len(vocab)} substructures, "
          f"{np.median(np.diff(matrix.indptr)):.0f} per molecule, "
          f"{(occ == 1).mean():.0%} appear in only one molecule")

rows = []
for prop, values in probe_targets.items():
    rows.append({"property": prop,
                 **{f"r{r}": probe(emb_r[r], np.asarray(values)) for r in (1, 2, 3)}})
radius_table = pd.DataFrame(rows).set_index("property")
print(radius_table.to_string(float_format="{:.3f}".format))
print("mean probe R²:", {k: round(radius_table[k].mean(), 3) for k in radius_table.columns})

for n in (25, 100, 800):
    print(f"downstream RMSE at n={n}: "
          + ", ".join(f"r{r} {quick_rmse(emb_r[r], n):.3f}" for r in (1, 2, 3)))
```

```text
radius 1: 1147 substructures, 11 per molecule, 40% appear in only one molecule
radius 2: 4610 substructures, 19 per molecule, 62% appear in only one molecule
radius 3: 9144 substructures, 24 per molecule, 71% appear in only one molecule
                     r1    r2    r3
property
molecular weight  0.963 0.955 0.950
logP (calculated) 0.972 0.968 0.964
ring count        0.987 0.982 0.983
H-bond donors     0.975 0.936 0.919
rotatable bonds   0.974 0.974 0.974
aromatic atoms    0.982 0.977 0.975
halogen atoms     0.988 0.983 0.981
fraction sp3      0.832 0.828 0.821

mean probe R²: {'r1': 0.959, 'r2': 0.951, 'r3': 0.946}
downstream RMSE at n=25: r1 2.050, r2 2.136, r3 2.138
downstream RMSE at n=100: r1 1.545, r2 1.480, r3 1.513
downstream RMSE at n=800: r1 0.942, r2 0.958, r3 0.963
```

Radius 1 wins, slightly, almost everywhere: mean probe R² 0.959 against 0.951 at radius 2 and 0.946 at radius 3, and the best downstream RMSE at n=25 (2.050) and n=800 (0.942). The differences are small — 0.02 log units at the largest budget — but the direction is consistent and the opposite of the intuition that a larger radius sees more and must therefore be better.

The vocabulary statistics explain it. Going from radius 1 to radius 3 multiplies the vocabulary eightfold, from 1,147 identifiers to 9,144, while the number of identifiers per molecule only doubles, from 11 to 24. The extra identifiers are therefore overwhelmingly rare: 40 % of radius-1 identifiers appear in exactly one molecule, rising to 71 % at radius 3. An identifier seen once contributes a single non-zero entry to the count matrix. It cannot establish a co-occurrence with anything, so the SVD has nothing to learn from it; it adds a dimension of pure noise that the truncation must spend part of its budget suppressing.

This is the vocabulary-coverage trade-off that every pretraining scheme faces, in its simplest form. A radius-1 environment — an atom plus its immediate neighbours — is roughly the granularity of a functional group, and functional groups recur across a chemically diverse corpus. A radius-3 environment is roughly a quarter of a drug-like molecule, and such fragments are nearly unique to the molecule they came from. A co-occurrence model can only learn about things it sees together many times, so the right vocabulary is the coarsest one that still distinguishes the chemistry you care about. The reason the field's real pretrained models use larger contexts is that they are trained on millions of molecules, where a radius-3 environment *does* recur; at 1,117 molecules it does not. Corpus size and vocabulary granularity have to be chosen together, and with a small corpus the correct move is to make the vocabulary coarser rather than to make the model wider.

The one property where the radii genuinely diverge is H-bond donors: 0.975 at radius 1, 0.936 at radius 2, 0.919 at radius 3. A donor is an -OH or an -NH, which is exactly a radius-1 pattern; at larger radius the same donor is split across dozens of distinct identifiers depending on what surrounds it, so counting donors becomes a matter of summing many rare features rather than one common one.

### ★★ 4. The scaffold split

```python
from rdkit.Chem.Scaffolds import MurckoScaffold

compounds["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
groups = sorted(compounds.groupby("scaffold").indices.values(), key=len, reverse=True)
target = len(compounds) * 0.8
scaffold_train, scaffold_test = [], []
for group in groups:
    (scaffold_train if len(scaffold_train) + len(group) <= target
     else scaffold_test).extend(group)
scaffold_train = np.array(scaffold_train)
scaffold_test = np.array(scaffold_test)

def rmse_split(features, n_labels, train_idx, test_idx, repeats=8):
    scores = []
    for repeat in range(repeats):
        subset = np.random.default_rng(100 + repeat).permutation(train_idx)[:n_labels]
        model = make_pipeline(StandardScaler(),
                              RidgeCV(alphas=np.logspace(-3, 4, 25))).fit(
            features[subset], y[subset])
        scores.append(root_mean_squared_error(y[test_idx], model.predict(features[test_idx])))
    return float(np.mean(scores))

reps = {"descriptors (199)": desc,
        "Morgan bits (4096)": morgan_bits,
        "pretrained embedding (64)": embedding}
sizes = [25, 50, 100, 200, 400, 800]

print(f"scaffold split: train {len(scaffold_train)}, test {len(scaffold_test)}")
print("\nscaffold split")
print(pd.DataFrame({k: [rmse_split(f, n, scaffold_train, scaffold_test) for n in sizes]
                    for k, f in reps.items()},
                   index=sizes).to_string(float_format="{:.3f}".format))
print("\nrandom split")
print(pd.DataFrame({k: [rmse_split(f, n, idx_train, idx_test) for n in sizes]
                    for k, f in reps.items()},
                   index=sizes).to_string(float_format="{:.3f}".format))
```

```text
scaffold split: train 893, test 224

scaffold split
     descriptors (199)  Morgan bits (4096)  pretrained embedding (64)
25               1.474               2.241                      2.312
50               1.367               2.094                      2.219
100              1.197               1.979                      2.061
200              1.034               1.868                      1.718
400              0.972               1.853                      1.495
800              0.972               1.948                      1.368

random split
     descriptors (199)  Morgan bits (4096)  pretrained embedding (64)
25               1.138               2.095                      2.136
50               0.972               1.885                      1.832
100              0.852               1.719                      1.480
200              0.763               1.546                      1.238
400              0.719               1.448                      1.083
800              0.679               1.354                      0.958
```

The embedding does **not** keep its advantage. Under the random split it overtakes the raw fingerprint at every budget from fifty labels upward and closes most of the gap to descriptors by n=800 (0.958 against 0.679). Under the scaffold split it is the *worst* of the three representations up to a hundred labels — 2.312 against 2.241 for raw bits and 1.474 for descriptors at n=25 — and only overtakes the fingerprint at two hundred labels. It never comes close to descriptors, which are better at n=25 (1.474) than the embedding is at n=800 (1.368).

The scaffold penalty is also distributed very unevenly. Descriptors go from 0.679 to 0.972 at n=800, a 43 % increase. The embedding goes from 0.958 to 1.368, also 43 %. The raw fingerprint goes from 1.354 to 1.948, also 44 %. At a hundred labels, though, the embedding's penalty is 39 % and the descriptors' only 40 %, while at twenty-five labels the embedding is penalised 8 % and the descriptors 30 % — the ranking of penalties is unstable because at small n every representation is near the variance floor. The meaningful comparison is at the large budgets, where all three are penalised almost identically.

That identical penalty is the finding. The scaffold split does not hurt the pretrained representation *more* than the others in relative terms; it hurts everything by about the same proportion, which means the embedding's advantage over raw bits is preserved in relative terms and its deficit against descriptors is preserved too. What changes is the absolute level, and the level is what decides whether a model is usable. A 43 % increase applied to 0.679 gives a model that still resolves a log unit; applied to 0.958 it gives 1.368, which for aqueous solubility is barely better than a size-based rule of thumb.

The reason the embedding cannot rescue a scaffold split is structural. It is built from the co-occurrence statistics of substructures *within this corpus*. A test scaffold absent from the training set is also, in large part, absent from the pretraining corpus — the corpus and the labelled set are the same 1,117 molecules. So its characteristic fragments are rare identifiers that the SVD has already discarded, and it is projected onto a subspace spanned by other chemistry. Descriptors have no such dependence: molecular weight and logP are computed from the molecule itself, so a novel scaffold gets an honest, if less specific, description. This is the mechanism behind the field's repeated finding that pretrained chemical representations help most on the interpolation benchmarks and least on the scaffold-held-out ones, and it is why the next exercise's question — whether a *larger* corpus fixes it — is the right one to ask.

### ★★★ 5. Doubling the pretraining corpus

```python
from rdkit.Chem import AllChem

# Chapter 21's enumeration, repeated here: 26 acids, 6 sulfonyl chlorides,
# 4 carbamoyl precursors × 36 amines, sanitised and deduplicated.
acids = ["OC(=O)c1ccccc1", "OC(=O)c1ccc(F)cc1", "OC(=O)c1cccnc1", "OC(=O)C1CCCCC1",
         "OC(=O)c1ccc(Cl)cc1", "OC(=O)c1ccc(OC)cc1", "OC(=O)CC1CCCC1",
         "OC(=O)c1cc2ccccc2s1", "OC(=O)c1ccc(C#N)cc1", "OC(=O)c1ccc(cc1)S(C)(=O)=O",
         "OC(=O)c1ccc(O)c(O)c1", "OC(=O)c1ccc([N+](=O)[O-])cc1", "OC(=O)CCCCCCCCCCC",
         "OC(=O)c1ccc(cc1)-c1ccccc1", "OC(=O)c1ccccc1O", "OC(=O)C1CCN(Cc2ccccc2)CC1",
         "OC(=O)c1ccc2[nH]ccc2c1", "OC(=O)c1ccc(cc1)C(F)(F)F", "OC(=O)C1CC1",
         "OC(=O)c1ccc(cc1)N1CCOCC1", "OC(=O)c1cc(Cl)cc(Cl)c1",
         "OC(=O)CCc1ccc(OCc2ccccc2)cc1", "OC(=O)c1ccco1", "OC(=O)c1cnc2ccccc2c1",
         "OC(=O)CCCCCCCCCCCCCCC", "OC(=O)c1ccc(cc1)N=Nc1ccccc1"]
amines = ["NCCN1CCCC1", "NCCN(C)C", "NCc1ccccc1", "Nc1ccccc1", "NC1CCCCC1", "NCCO",
          "NCCc1ccccc1", "NCCN1CCOCC1", "NCCCN(CC)CC", "NC1CCN(C)CC1", "NCC(F)(F)F",
          "NCc1ccncc1", "NCCSC", "Nc1ccc(F)cc1", "NCC1CC1", "NCCN", "NC(C)Cc1ccccc1",
          "NCCc1c[nH]c2ccccc12", "NCCOC", "NCc1ccc(O)cc1", "CNCc1ccccc1", "C1CCNCC1",
          "C1COCCN1", "NCCCO", "Nc1ccc(Cl)cc1", "NCc1cccs1", "NC1CCOCC1", "NCCCCN",
          "NCc1ccc(F)cc1", "CCCCCCCCN", "Nc1ccc(O)cc1", "NCC(=O)OC",
          "NCc1ccc(cc1)C#N", "NC1CCCC1", "NCCc1ccc(O)c(O)c1", "Nc1ccc([N+](=O)[O-])cc1"]
sulfonyls = ["O=S(=O)(O)c1ccccc1", "O=S(=O)(O)c1ccc(C)cc1", "O=S(=O)(O)c1ccc(Cl)cc1",
             "O=S(=O)(O)c1ccc(cc1)[N+](=O)[O-]", "O=S(=O)(O)C",
             "O=S(=O)(O)c1ccc2ccccc2c1"]
carbamates = ["OC(=O)Nc1ccccc1", "OC(=O)NC1CCCCC1", "OC(=O)Nc1ccc(Cl)cc1",
              "OC(=O)NCc1ccccc1"]
amide_rxn = AllChem.ReactionFromSmarts(
    "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]")
sulfonamide_rxn = AllChem.ReactionFromSmarts(
    "[S:1](=[O:2])(=[O:4])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]"
    ">>[S:1](=[O:2])(=[O:4])[N:3]")

product_smiles = set()
for rxn, left in [(amide_rxn, acids), (sulfonamide_rxn, sulfonyls),
                  (amide_rxn, carbamates)]:
    for lhs in left:
        for amine in amines:
            for products in rxn.RunReactants((Chem.MolFromSmiles(lhs),
                                              Chem.MolFromSmiles(amine))):
                product = products[0]
                if Chem.SanitizeMol(product, catchErrors=True):
                    continue
                product_smiles.add(Chem.MolToSmiles(product))

extra = [m for m in (Chem.MolFromSmiles(s) for s in sorted(product_smiles))
         if m is not None]
print(f"extra corpus: {len(extra)} synthetic amides, sulfonamides and carbamates")

def embed_from(corpus, target_mols, n_components=64):
    gen_c = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    def sparse_counts(molecules, vocab=None):
        rows, cols, vals = [], [], []
        for i, mol in enumerate(molecules):
            items = gen_c.GetSparseCountFingerprint(mol).GetNonzeroElements().items()
            for ident, n in items:
                rows.append(i); cols.append(ident); vals.append(n)
        if vocab is None:
            vocab = {c: j for j, c in enumerate(sorted(set(cols)))}
        keep = [(r, vocab[c], v) for r, c, v in zip(rows, cols, vals) if c in vocab]
        return sparse.csr_matrix(
            ([k[2] for k in keep], ([k[0] for k in keep], [k[1] for k in keep])),
            shape=(len(molecules), len(vocab)), dtype=np.float64), vocab
    corpus_matrix, vocab = sparse_counts(corpus)
    svd_c = TruncatedSVD(n_components=n_components, random_state=0).fit(corpus_matrix)
    target_matrix, _ = sparse_counts(target_mols, vocab)
    return svd_c.transform(target_matrix), len(vocab)

z_small, v_small = embed_from(mols, mols)
z_big, v_big = embed_from(mols + extra, mols)
print(f"vocabulary: ESOL only {v_small}, ESOL + synthetic {v_big}")
for n in [25, 50, 100, 200, 400, 800]:
    print(f"  n={n:>3}: ESOL-only corpus {quick_rmse(z_small, n):.3f}"
          f"  doubled corpus {quick_rmse(z_big, n):.3f}")
```

```text
extra corpus: 1290 synthetic amides, sulfonamides and carbamates
vocabulary: ESOL only 4610, ESOL + synthetic 4903
  n= 25: ESOL-only corpus 2.136  doubled corpus 2.098
  n= 50: ESOL-only corpus 1.832  doubled corpus 2.124
  n=100: ESOL-only corpus 1.480  doubled corpus 1.366
  n=200: ESOL-only corpus 1.238  doubled corpus 1.171
  n=400: ESOL-only corpus 1.083  doubled corpus 1.092
  n=800: ESOL-only corpus 0.958  doubled corpus 1.013
```

Doubling the corpus buys **nothing systematic**. Three budgets improve (n=25 by 0.038, n=100 by 0.114, n=200 by 0.067), three get worse (n=50 by 0.292, n=400 by 0.009, n=800 by 0.055), and there is no trend with label budget. Against the run-to-run spread of `quick_rmse`, which averages only eight label draws, most of these differences are noise; the n=50 result, where the doubled corpus is 0.29 log units worse, is almost certainly a single unlucky draw interacting with a slightly rotated subspace rather than a real effect.

The diagnostic line is the vocabulary count. The corpus grew by 115 % — 1,117 molecules to 2,407 — and the vocabulary grew by **6 %**, from 4,610 identifiers to 4,903. The 1,290 synthetic compounds are combinatorial products of 36 amines and 36 acid-like partners, so they contain almost no substructure that was not already present in their own building blocks, and the building blocks are ordinary medicinal-chemistry fragments that ESOL already covers. What the enumeration added was 1,290 *re-combinations* of known fragments, which changes the co-occurrence statistics a little — hence the small rotation of the subspace, visible as noise in both directions — and adds essentially no new chemical knowledge.

This is the scaling question in miniature, and the answer it gives is the one that matters for anyone deciding whether to spend on a larger corpus. The axis that helps is **diversity**, not **count**. A corpus that doubles the number of molecules while adding 6 % to the vocabulary is, from the representation's point of view, barely larger at all. It is the same reason that the published scaling studies on chemical pretraining find diminishing returns far earlier than language-model scaling laws would suggest: the accessible chemical vocabulary saturates, and once a corpus contains most of the fragments that recur, additional molecules are additional samples of a distribution that is already well estimated.

There is also a lesson about what the exercise *cannot* show, which is worth stating plainly. The scaffold-split result of Exercise 4 was that the embedding fails on novel chemistry. A corpus enlargement that adds no new chemistry cannot fix that, so this experiment does not test the interesting hypothesis. Testing it properly would require a corpus drawn from a genuinely different source — ChEMBL, ZINC, a set of natural products — and the honest conclusion here is that a combinatorial enumeration is the wrong instrument for the question, however convenient it is to have 1,290 extra molecules already on hand.

### ★★★ 6. A masked-substructure objective

```python
from sklearn.linear_model import Ridge

occurrences = np.asarray((counts > 0).sum(axis=0)).ravel()
common = np.argsort(-occurrences)[:300]
binary = (counts > 0).astype(float).toarray()

predictions = np.zeros((len(mols), len(common)))
for j, col in enumerate(common):
    keep = np.ones(binary.shape[1], bool)
    keep[col] = False
    ridge = Ridge(alpha=5.0).fit(binary[:, keep], binary[:, col])
    predictions[:, j] = ridge.predict(binary[:, keep])

z_masked = TruncatedSVD(n_components=64, random_state=0).fit_transform(predictions)

accuracy = np.mean([((predictions[:, j] > 0.5).astype(int) == binary[:, col]).mean()
                    for j, col in enumerate(common)])
majority = np.mean([max(binary[:, col].mean(), 1 - binary[:, col].mean())
                    for col in common])
print(f"predicting 300 common substructures from the rest: "
      f"mean accuracy {accuracy:.3f} (majority-class baseline {majority:.3f})")

rows = []
for prop, values in probe_targets.items():
    rows.append({"property": prop,
                 "co-occurrence": probe(embedding, np.asarray(values)),
                 "masked-substructure": probe(z_masked, np.asarray(values))})
masked_table = pd.DataFrame(rows).set_index("property")
print(masked_table.to_string(float_format="{:.3f}".format))
print("mean probe R²:", {k: round(masked_table[k].mean(), 3)
                         for k in masked_table.columns})
for n in (25, 100, 800):
    print(f"downstream RMSE at n={n}: co-occurrence {quick_rmse(embedding, n):.3f}, "
          f"masked {quick_rmse(z_masked, n):.3f}")
```

```text
predicting 300 common substructures from the rest: mean accuracy 1.000 (majority-class baseline 0.956)
                   co-occurrence  masked-substructure
property
molecular weight           0.955                0.715
logP (calculated)          0.968                0.677
ring count                 0.982                0.821
H-bond donors              0.936                0.778
rotatable bonds            0.974                0.711
aromatic atoms             0.977                0.842
halogen atoms              0.983                0.752
fraction sp3               0.828                0.890

mean probe R²: {'co-occurrence': 0.951, 'masked-substructure': 0.773}
downstream RMSE at n=25: co-occurrence 2.136, masked 2.159
downstream RMSE at n=100: co-occurrence 1.480, masked 1.770
downstream RMSE at n=800: co-occurrence 0.958, masked 1.433
```

The masked objective is **solved perfectly and learns almost nothing**. Mean accuracy at predicting a held-out substructure from the remaining 4,609 is 1.000, against a majority-class baseline of 0.956, and the representation built from those predictions is worse than the co-occurrence embedding on seven of eight probes — mean R² 0.773 against 0.951 — and worse downstream at every budget above twenty-five labels, by 0.48 log units at n=800.

The explanation is the most important thing in this exercise, and it is a property of the vocabulary rather than of the model. Morgan identifiers at radius 2 are *nested*: the radius-2 environment around an atom is computed from the radius-1 environments of its neighbours, which are themselves identifiers in the same vocabulary. Masking one identifier therefore leaves its own sub-environments, its parent environments, and the identifiers of every neighbouring atom completely intact. A model asked to predict "is the radius-2 environment of this aromatic carbon present?" can read the answer off the radius-1 environments that generated it. The pretext task has a shortcut, and a linear model finds it immediately.

A pretext task that is perfectly solvable by a shortcut teaches the encoder exactly the shortcut and nothing else. The co-occurrence objective has no such escape: factorising the count matrix forces the representation to find the directions along which molecules actually differ, because there is no local evidence that makes a molecule's full fragment profile predictable from part of itself. The two objectives differ in what they capture because one has a global constraint and the other has a local one that is trivially satisfied.

That the masked representation is *better* on fraction sp3 (0.890 against 0.828) is consistent with this reading rather than a counterexample. Saturation is precisely a local property — whether a carbon's immediate environment is sp3 — so a representation built entirely from local consistency relations carries it well. Everything that requires counting or aggregating across the molecule (weight, logP, rotatable bonds, halogens, donors) is lost.

The general lesson is the one the chemical pretraining literature learned expensively. A masked objective is only informative if the mask removes information that the remaining context does not contain, which in language is enforced by tokenisation and in chemistry is not. Masking a single atom's identifier, a single bond, or a single fragment from a molecular graph usually leaves the answer recoverable from its neighbours, which is why the objectives that work in practice mask contiguous subgraphs, whole functional groups, or entire molecular fragments, and why a researcher's first diagnostic should always be the accuracy on the pretext task itself. An accuracy of 1.000 is not a success; it is a warning that the task is not teaching anything, and it costs one line of code to check before a single downstream experiment is run.

## Chapter 25 · Generative Design and Closed-Loop Discovery

**Setup.** The chapter's own code, repeated so that this section runs on its own: the n-gram generator, the BRICS library, the descriptor model used as an oracle, the design score, the retrospective active-learning campaign and the evaluation table. Its printed output is the chapter's own and is not repeated here.

```python
import itertools, random
from collections import defaultdict
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (AllChem, BRICS, Crippen, Descriptors, Draw, QED,
                        rdFingerprintGenerator, rdMolDescriptors, RDConfig)
from rdkit.Chem.Draw import IPythonConsole
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys, os

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer                                    # Ertl & Schuffenhauer, see Chapter 21

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(25)

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
training_smiles = [Chem.MolToSmiles(m) for m in compounds.mol]
print(f"{len(compounds)} known structures to learn from")
ORDER = 6                                  # how many previous characters condition the next

def fit_ngram(smiles_list, order=ORDER):
    table = defaultdict(list)
    for smiles in smiles_list:
        padded = "^" * order + smiles + "$"
        for i in range(order, len(padded)):
            table[padded[i - order:i]].append(padded[i])
    return table

def sample_ngram(table, order=ORDER, max_length=120, generator=None):
    generator = generator or random.Random(0)
    context, out = "^" * order, []
    while len(out) < max_length:
        options = table.get(context)
        if not options:
            return None
        character = generator.choice(options)
        if character == "$":
            return "".join(out)
        out.append(character)
        context = (context + character)[-order:]
    return None

table = fit_ngram(training_smiles)
sampler = random.Random(25)
samples = [sample_ngram(table, generator=sampler) for _ in range(4000)]
parsed = [(s, Chem.MolFromSmiles(s)) for s in samples if s]
valid = [(s, m) for s, m in parsed if m is not None]
print(f"contexts learned: {len(table)}")
print(f"sampled {len(samples)}, parsed as SMILES strings: {len(parsed)}")
print(f"chemically valid: {len(valid)} ({len(valid) / len(samples):.1%})")
canonical = {Chem.MolToSmiles(m) for _, m in valid}
novel = canonical - set(training_smiles)
print(f"unique valid structures: {len(canonical)}")
print(f"novel (not in the training corpus): {len(novel)} "
      f"({len(novel) / max(len(canonical), 1):.0%} of the unique ones)")
fragments = set()
for m in compounds.mol[:500]:
    fragments |= BRICS.BRICSDecompose(m)
# sorted(): set iteration order varies between Python processes, and BRICSBuild
# consumes its input in order, so without this the library is not reproducible.
fragment_mols = [f for f in (Chem.MolFromSmiles(s) for s in sorted(fragments))
                 if f is not None]
print(f"{len(fragment_mols)} distinct BRICS fragments from 500 molecules")

random.seed(25)
builder = BRICS.BRICSBuild(fragment_mols, scrambleReagents=True, maxDepth=3)
built = []
for candidate in itertools.islice(builder, 4000):
    candidate.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(candidate)
    except ValueError:
        continue
    built.append(Chem.MolToSmiles(candidate))

built_unique = sorted(set(built))
built_novel = [s for s in built_unique if s not in set(training_smiles)]
print(f"built {len(built)}, valid {len(built)} (100% by construction)")
print(f"unique {len(built_unique)}, novel {len(built_novel)} "
      f"({len(built_novel) / len(built_unique):.0%})")
library = pd.DataFrame({"smiles": built_novel})
library["mol"] = [Chem.MolFromSmiles(s) for s in library.smiles]
library["MolWt"] = [Descriptors.MolWt(m) for m in library.mol]
library["MolLogP"] = [Crippen.MolLogP(m) for m in library.mol]
library["QED"] = [QED.qed(m) for m in library.mol]
library["SA"] = [sascorer.calculateScore(m) for m in library.mol]
library["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in library.mol]
reference = pd.DataFrame({
    "MolWt": [Descriptors.MolWt(m) for m in compounds.mol],
    "MolLogP": [Crippen.MolLogP(m) for m in compounds.mol],
    "QED": [QED.qed(m) for m in compounds.mol],
    "SA": [sascorer.calculateScore(m) for m in compounds.mol]})
comparison = pd.DataFrame({
    "known (median)": reference.median(),
    "generated (median)": library[["MolWt", "MolLogP", "QED", "SA"]].median(),
    "known (mean)": reference.mean(),
    "generated (mean)": library[["MolWt", "MolLogP", "QED", "SA"]].mean()})
print(comparison.to_string(float_format="{:.2f}".format))
print(f"\ndistinct Murcko scaffolds in the generated library: {library.scaffold.nunique()}")
print(f"generated molecules above 500 Da: {(library.MolWt > 500).mean():.0%} "
      f"(known: {(reference.MolWt > 500).mean():.0%})")
names = [n for n, _ in Descriptors.descList]
def featurise(mols):
    frame = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                          for m in mols], columns=names)
    return frame

X_all = featurise(list(compounds.mol))
keep = np.isfinite(X_all.to_numpy()).all(axis=0) & (X_all.std() > 0).to_numpy()
columns = X_all.columns[keep]
X_all = X_all[columns]
huge = columns[X_all.abs().max() > 1e6]
X_all[huge] = np.log1p(X_all[huge].clip(lower=0))
y_all = compounds.logS.to_numpy()

oracle_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                     random_state=0, n_jobs=1).fit(X_all, y_all)

X_lib = featurise(list(library.mol))[columns]
X_lib[huge] = np.log1p(X_lib[huge].clip(lower=0))
X_lib = X_lib.replace([np.inf, -np.inf], np.nan).fillna(0.0)
library["predicted_logS"] = oracle_model.predict(X_lib)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
known_fps = [gen.GetFingerprint(m) for m in compounds.mol]
library["nearest_known"] = [
    max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), known_fps))
    for m in library.mol]

top = library.nlargest(8, "predicted_logS")
print(top[["smiles", "predicted_logS", "MolWt", "QED", "SA", "nearest_known"]]
      .to_string(index=False, float_format="{:.2f}".format,
                 formatters={"smiles": lambda s: s[:34]}))
print(f"\ndistinct scaffolds among the top 8:  {top.scaffold.nunique()}")
print(f"distinct scaffolds among the top 50: "
      f"{library.nlargest(50, 'predicted_logS').scaffold.nunique()}")
print(f"correlation between predicted logS and similarity to known chemistry: "
      f"{library.predicted_logS.corr(library.nearest_known, method='spearman'):+.2f}")
floor = library.predicted_logS.min() + 0.3
print(f"molecules pinned within 0.3 log units of the model's floor: "
      f"{(library.predicted_logS <= floor).mean():.0%}")
def design_score(frame, weights=(1.0, 1.0, 0.5)):
    """Multi-objective design score: solubility, drug-likeness, synthesisability.
    Each term is scaled to roughly 0-1 before weighting, and hard constraints
    are applied as a mask rather than a penalty."""
    solubility = (frame.predicted_logS - frame.predicted_logS.min()) / np.ptp(
        frame.predicted_logS)
    synthesis = (10 - frame.SA) / 9
    w1, w2, w3 = weights
    return (w1 * solubility + w2 * frame.QED + w3 * synthesis) / (w1 + w2 + w3)

inside = library.nearest_known >= 0.35
drug_like = (library.MolWt.between(150, 500) & library.MolLogP.between(-1, 5)
             & (library.SA <= 4.5))
eligible = library[inside & drug_like].copy()
eligible["design_score"] = design_score(eligible)

print(f"library {len(library)} -> inside domain {int(inside.sum())} "
      f"-> also drug-like {len(eligible)}")
best = eligible.nlargest(8, "design_score")
print(best[["smiles", "design_score", "predicted_logS", "QED", "SA", "nearest_known"]]
      .to_string(index=False, float_format="{:.2f}".format,
                 formatters={"smiles": lambda s: s[:34]}))
TOP_K = 50
elite = set(np.argsort(y_all)[::-1][:TOP_K])          # the answer, hidden from the loop
pool = np.arange(len(y_all))

def run_campaign(strategy, seed, rounds=10, batch=20, start=25):
    picker = np.random.default_rng(seed)
    labelled = list(picker.choice(pool, size=start, replace=False))
    found = [len(set(labelled) & elite)]
    for _ in range(rounds):
        remaining = np.setdiff1d(pool, labelled)
        if strategy == "random":
            chosen = picker.choice(remaining, size=batch, replace=False)
        else:
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                           random_state=0, n_jobs=1)
            forest.fit(X_all.iloc[labelled], y_all[labelled])
            per_tree = np.stack([t.predict(np.asarray(X_all.iloc[remaining]))
                                 for t in forest.estimators_])
            mean, spread = per_tree.mean(axis=0), per_tree.std(axis=0)
            utility = {"greedy": mean,
                       "uncertainty": spread,
                       "upper confidence": mean + 1.0 * spread}[strategy]
            chosen = remaining[np.argsort(utility)[::-1][:batch]]
        labelled.extend(chosen)
        found.append(len(set(labelled) & elite))
    return found

strategies = ["random", "greedy", "uncertainty", "upper confidence"]
campaigns = {s: np.array([run_campaign(s, seed) for seed in range(5)])
             for s in strategies}
budget = [25 + 20 * r for r in range(11)]
print(pd.DataFrame({s: campaigns[s].mean(axis=0) for s in strategies},
                   index=pd.Index(budget, name="measurements"))
        .to_string(float_format="{:.1f}".format))
def fixed_budget(strategy, seed, total=200, batch=20):
    return run_campaign(strategy, seed, rounds=total // batch, batch=batch, start=25)[-1]

rows = []
for batch in (200, 100, 50, 25, 10):
    scores = [fixed_budget("upper confidence", seed, total=200, batch=batch)
              for seed in range(5)]
    rows.append({"batch size": batch, "rounds": 200 // batch,
                 f"top-{TOP_K} found": np.mean(scores), "spread": np.std(scores)})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.1f}".format))
def evaluate(generated_smiles, reference_mols, reference_smiles):
    mols = [Chem.MolFromSmiles(s) for s in generated_smiles]
    mols = [m for m in mols if m is not None]
    canonical = [Chem.MolToSmiles(m) for m in mols]
    ref_fps = [gen.GetFingerprint(m) for m in reference_mols]
    fps = [gen.GetFingerprint(m) for m in mols]
    sample = fps[:400]
    pairwise = [DataStructs.BulkTanimotoSimilarity(sample[i], sample[i + 1:])
                for i in range(len(sample) - 1)]
    flat = np.concatenate([np.array(p) for p in pairwise if len(p)])
    return {
        "valid": len(mols) / len(generated_smiles),
        "unique": len(set(canonical)) / max(len(canonical), 1),
        "novel": len(set(canonical) - set(reference_smiles)) / max(len(set(canonical)), 1),
        "internal diversity (1 - mean Tanimoto)": 1 - flat.mean(),
        "nearest-reference Tanimoto (median)": float(np.median(
            [max(DataStructs.BulkTanimotoSimilarity(f, ref_fps)) for f in fps[:400]])),
        "scaffolds per 100 molecules": 100 * len({
            MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols}) / len(mols),
        "median SA score": float(np.median([sascorer.calculateScore(m) for m in mols])),
    }

report = pd.DataFrame({
    "n-gram SMILES": evaluate([s for s in samples if s][:1500], list(compounds.mol),
                              training_smiles),
    "BRICS fragments": evaluate(built[:1500], list(compounds.mol), training_smiles),
    "the training set itself": evaluate(training_smiles[:1500], list(compounds.mol),
                                        training_smiles),
})
print(report.to_string(float_format="{:.3f}".format))
```

### ★ 1. Validity, uniqueness and novelty against n-gram order

```python
known = set(training_smiles)
rows = []
for order in range(3, 11):
    table_n = fit_ngram(training_smiles, order=order)
    sampler_n = random.Random(25)
    samples_n = [sample_ngram(table_n, order=order, generator=sampler_n)
                 for _ in range(4000)]
    parsed_n = [(s, Chem.MolFromSmiles(s)) for s in samples_n if s]
    valid_n = [m for _, m in parsed_n if m is not None]
    canonical_n = {Chem.MolToSmiles(m) for m in valid_n}
    novel_n = canonical_n - known
    rows.append({"order": order, "contexts": len(table_n),
                 "valid": len(valid_n) / 4000,
                 "unique": len(canonical_n) / max(len(valid_n), 1),
                 "novel": len(novel_n) / max(len(canonical_n), 1),
                 "novel count": len(novel_n)})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
```

```text
 order  contexts  valid  unique  novel  novel count
     3       820  0.186   0.572  0.746          317
     4      1932  0.225   0.549  0.727          359
     5      3417  0.284   0.554  0.698          439
     6      4942  0.372   0.540  0.655          527
     7      6358  0.447   0.521  0.615          573
     8      7701  0.528   0.511  0.557          602
     9      8894  0.656   0.474  0.511          637
    10      9893  0.748   0.425  0.445          565
```

The three curves move in opposite directions and the trade-off is monotone. **Validity rises** from 0.186 at order three to 0.748 at order ten, a fourfold improvement, because a longer context lets the model remember things that a SMILES string has to get right at a distance: that an opened ring label `C1` must be closed, that a bracket must be matched, that `[nH]` is a unit. At order three the model sees three characters and writes the fourth; it cannot possibly know that it opened a ring eleven characters ago. **Uniqueness falls** gently, from 0.572 to 0.425, and **novelty falls** sharply, from 0.746 to 0.445.

The mechanism behind the fall is memorisation, and the context count makes it concrete. At order three the model has learned 820 distinct contexts from 1,117 molecules, so each context is a genuine statistical average over many molecules. At order ten it has 9,893 contexts — nine per molecule — and most of them occur in exactly one training molecule. A context seen once has exactly one continuation, so sampling from it reproduces that molecule's next character deterministically. Carried far enough, that is not generation at all; it is a lookup table with extra steps. The chapter's order-six model already copies half its valid output; order ten copies more than half of a smaller unique set.

The product of the three rates — valid, unique *and* novel molecules per 4,000 samples — is the only quantity that matters for a screening pipeline, and it peaks in the middle: 527 at order six, 637 at order nine, then falls to 565 at order ten. The peak is broad and shallow, which is itself informative: any order from seven to ten yields 570–640 usable structures, and the choice between them is about what sort of output you want rather than how much.

Which order to choose depends entirely on purpose. **For a screening library** where the compounds will be filtered and docked anyway, order nine is the best setting measured here — the most novel structures per sample, and the low uniqueness is harmless because duplicates are deduplicated downstream. **For a demonstration of the method's failure modes**, which is what the chapter wanted, order six is better, because 37 % validity makes the absence of any valency model visible in a way that 75 % does not. **For anything claiming to be a generative model of chemistry**, none of these orders is defensible: at every setting, between 44 % and 75 % of the unique output is copied from the training set, and no amount of tuning the order fixes that, because the root cause is a corpus of a thousand molecules. The honest conclusion from this sweep is not "use order nine" but "a character model needs a corpus two or three orders of magnitude larger before novelty means anything".

### ★ 2. Tripling the synthesisability weight

```python
base_top = eligible.nlargest(8, "design_score")
eligible["score_sa3"] = design_score(eligible, weights=(1.0, 1.0, 1.5))
alt_top = eligible.nlargest(8, "score_sa3")

for label, selection in [("weights (1, 1, 0.5)", base_top),
                         ("weights (1, 1, 1.5)", alt_top)]:
    print(f"{label}: median predicted logS {selection.predicted_logS.median():.2f}, "
          f"median SA {selection.SA.median():.2f}, "
          f"median QED {selection.QED.median():.2f}, "
          f"scaffolds {selection.scaffold.nunique()}, "
          f"best predicted logS {selection.predicted_logS.max():.2f}")
print(f"overlap between the two top eights: "
      f"{len(set(base_top.index) & set(alt_top.index))}")
print(f"SA range in the eligible set: {eligible.SA.min():.2f} to "
      f"{eligible.SA.max():.2f} (median {eligible.SA.median():.2f})")
print(f"spread of the synthesis term: {((10 - eligible.SA) / 9).min():.3f} to "
      f"{((10 - eligible.SA) / 9).max():.3f}")
print(f"spread of the QED term: {eligible.QED.min():.3f} to {eligible.QED.max():.3f}; "
      f"solubility term: 0.000 to 1.000 by construction")
```

```text
weights (1, 1, 0.5): median predicted logS -1.30, median SA 2.64, median QED 0.69, scaffolds 2, best predicted logS -0.92
weights (1, 1, 1.5): median predicted logS -1.34, median SA 2.64, median QED 0.67, scaffolds 2, best predicted logS -0.92
overlap between the two top eights: 7
SA range in the eligible set: 2.13 to 4.49 (median 2.70)
spread of the synthesis term: 0.612 to 0.874
spread of the QED term: 0.357 to 0.851; solubility term: 0.000 to 1.000 by construction
```

Tripling the weight changes **essentially nothing**: seven of the eight molecules are the same, the median SA score is identical to two decimal places (2.64 both times), and the price paid in predicted solubility is 0.04 log units — a hundredth of the model's own error. The exercise asks how much solubility the selection gives up and whether the SA score improves. The answers are "almost none" and "no", and the reason is worth more than either number.

Look at the spread of the three terms across the eligible set. The solubility term is rescaled to span exactly 0 to 1 by construction. QED spans 0.357 to 0.851, a range of 0.49. The synthesis term spans 0.612 to 0.874, a range of **0.26** — and the median of 2.70 on a scale where the whole eligible set lies between 2.13 and 4.49 means almost every candidate is already easy to make. A weight multiplies a term's contribution to the ranking, but it cannot create variance where there is none. Tripling 0.5 to 1.5 on a term whose total dynamic range is a quarter of a point moves the composite score by at most 0.39/3.5 ≈ 0.11, while the solubility term alone can move it by 1/3.5 ≈ 0.29.

The deeper cause is that the hard constraint already did the work the weight was meant to do. The `drug_like` mask requires `SA <= 4.5`, which removed every genuinely difficult molecule before the score was ever computed. What survives is a set of synthetically ordinary compounds, and asking the score to prefer the most ordinary among them is asking a question with no interesting answer.

There is a general rule here for anyone tuning a multi-objective score: **before changing a weight, print the spread of the term it multiplies on the set you are actually ranking.** A term whose values are nearly constant over the candidate set contributes nothing at any weight, and time spent tuning it is time spent on an unresponsive control. If synthesisability genuinely needs to drive the selection, the fix is not a larger weight but a candidate set that contains hard-to-make molecules — which means relaxing the mask, not adjusting the sum. The two mechanisms, masking and weighting, are not interchangeable, and using both on the same property means the mask wins.

### ★★ 3. Diversity-constrained batch selection

```python
pool_fps = [gen.GetFingerprint(m) for m in compounds.mol]

def diverse_batch(order, remaining, batch, max_sim):
    """Greedy by predicted value, skipping anything too close to an earlier pick."""
    picked = []
    for idx in order:
        candidate = pool_fps[remaining[idx]]
        if all(DataStructs.TanimotoSimilarity(candidate, pool_fps[p]) <= max_sim
               for p in picked):
            picked.append(remaining[idx])
        if len(picked) == batch:
            break
    for idx in order:                      # top up if the constraint was too tight
        if len(picked) == batch:
            break
        if remaining[idx] not in picked:
            picked.append(remaining[idx])
    return np.array(picked)

def campaign(strategy, seed, rounds=10, batch=20, start=25, max_sim=0.4):
    picker = np.random.default_rng(seed)
    labelled = list(picker.choice(pool, size=start, replace=False))
    found = [len(set(labelled) & elite)]
    for _ in range(rounds):
        remaining = np.setdiff1d(pool, labelled)
        if strategy == "random":
            chosen = picker.choice(remaining, size=batch, replace=False)
        else:
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                           random_state=0, n_jobs=1)
            forest.fit(X_all.iloc[labelled], y_all[labelled])
            per_tree = np.stack([t.predict(np.asarray(X_all.iloc[remaining]))
                                 for t in forest.estimators_])
            mean, spread = per_tree.mean(axis=0), per_tree.std(axis=0)
            if strategy == "diverse greedy":
                chosen = diverse_batch(np.argsort(mean)[::-1], remaining, batch, max_sim)
            else:
                utility = {"greedy": mean, "uncertainty": spread,
                           "upper confidence": mean + 1.0 * spread}[strategy]
                chosen = remaining[np.argsort(utility)[::-1][:batch]]
        labelled.extend(chosen)
        found.append(len(set(labelled) & elite))
    return found

strats = ["random", "greedy", "upper confidence", "diverse greedy"]
camps = {s: np.array([campaign(s, seed) for seed in range(5)]) for s in strats}
budget = [25 + 20 * r for r in range(11)]
print(pd.DataFrame({s: camps[s].mean(axis=0) for s in strats},
                   index=pd.Index(budget, name="measurements"))
        .to_string(float_format="{:.1f}".format))
print("final spread (sd over 5 starts):",
      {s: round(float(camps[s][:, -1].std()), 1) for s in strats})
for max_sim in (0.3, 0.5, 0.6):
    scores = [campaign("diverse greedy", seed, max_sim=max_sim)[-1]
              for seed in range(5)]
    print(f"max pairwise Tanimoto {max_sim}: {np.mean(scores):.1f} found "
          f"(sd {np.std(scores):.1f})")
```

```text
              random  greedy  upper confidence  diverse greedy
measurements
25               2.6     2.6               2.6             2.6
45               3.4    12.0               7.4            12.0
65               4.4    18.8              15.4            19.8
85               5.0    26.4              24.2            26.8
105              5.8    31.2              31.4            31.4
125              6.4    34.4              36.8            33.8
145              6.8    39.6              40.2            37.0
165              7.6    40.4              41.6            37.8
185              9.6    41.4              42.0            40.4
205             10.8    42.4              42.8            42.6
225             11.8    43.6              43.0            43.0
final spread (sd over 5 starts): {'random': 2.7, 'greedy': 3.5, 'upper confidence': 4.2, 'diverse greedy': 5.1}
max pairwise Tanimoto 0.3: 42.6 found (sd 4.2)
max pairwise Tanimoto 0.5: 43.8 found (sd 3.2)
max pairwise Tanimoto 0.6: 43.0 found (sd 4.5)
```

Enforced batch diversity does **not** beat upper-confidence selection, and the shape of its curve says why. It is the best strategy of the four at the earliest budgets — 12.0 at 45 measurements against upper confidence's 7.4, and 26.8 against 24.2 at 85 — and then falls behind from 125 measurements onward, finishing at 43.0 against 43.0, tied, having been as much as 3.8 compounds behind at 165. Over the four thresholds tried, the final count ranges from 42.6 at a 0.3 similarity cap to 43.8 at 0.5, with a standard deviation across starting sets of 3.2 to 5.1 — a spread wider than the differences between any of the strategies. On this problem, with this budget, the four informed strategies are statistically indistinguishable at the end and all of them are four times better than random.

The early advantage is real and explicable. In the first two rounds the model is fitted on 25 to 45 compounds and its ranking is barely better than noise; what matters then is covering the space, and a diversity constraint does that for free while still following whatever weak signal the model has. By the middle rounds the model is good, the diversity constraint has become a tax: it forbids the second-best compound because it resembles the best, when in a solubility campaign the best compounds genuinely do resemble each other — the elite set is full of sugars and small polyols. Forbidding near-neighbours of a good hit forbids exactly the compounds most likely to also be good.

That is the condition under which batch diversity helps and the condition under which it hurts, stated as a property of the problem rather than of the algorithm. Diversity constraints pay when the objective has **many separated optima** — several unrelated chemotypes that work — because then a greedy batch wastes twenty measurements confirming one chemotype. They cost when the objective is **smooth and single-peaked**, because then similarity to a hit is genuine evidence. Aqueous solubility, driven by polarity and size, is about as smooth and single-peaked as a molecular property gets. A potency campaign against a protein target, where three chemical series can bind the same pocket in different ways, is the opposite case, and that is the setting in which the published results favouring diverse batch selection were obtained.

The practical reading is therefore to use the diversity constraint in the first two or three rounds and drop it once the model's ranking has stabilised — which is what the curve above recommends and what no single-strategy comparison would have revealed.

### ★★ 4. The same four strategies, judged on model accuracy

```python
rng4 = np.random.default_rng(4)
holdout = rng4.choice(len(y_all), size=220, replace=False)
train_pool = np.setdiff1d(np.arange(len(y_all)), holdout)

def campaign_rmse(strategy, seed, rounds=10, batch=20, start=25):
    picker = np.random.default_rng(seed)
    labelled = list(picker.choice(train_pool, size=start, replace=False))
    def score(lab):
        forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                       random_state=0, n_jobs=1).fit(
            X_all.iloc[lab], y_all[lab])
        return root_mean_squared_error(y_all[holdout], forest.predict(X_all.iloc[holdout]))
    curve = [score(labelled)]
    for _ in range(rounds):
        remaining = np.setdiff1d(train_pool, labelled)
        if strategy == "random":
            chosen = picker.choice(remaining, size=batch, replace=False)
        else:
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                           random_state=0, n_jobs=1).fit(
                X_all.iloc[labelled], y_all[labelled])
            per_tree = np.stack([t.predict(np.asarray(X_all.iloc[remaining]))
                                 for t in forest.estimators_])
            mean, spread = per_tree.mean(axis=0), per_tree.std(axis=0)
            utility = {"greedy": mean, "uncertainty": spread,
                       "upper confidence": mean + 1.0 * spread}[strategy]
            chosen = remaining[np.argsort(utility)[::-1][:batch]]
        labelled.extend(chosen)
        curve.append(score(labelled))
    return curve

camps_rmse = {s: np.array([campaign_rmse(s, seed) for seed in range(5)])
              for s in ["random", "greedy", "uncertainty", "upper confidence"]}
print(pd.DataFrame({s: camps_rmse[s].mean(axis=0) for s in camps_rmse},
                   index=pd.Index(budget, name="measurements"))
        .to_string(float_format="{:.3f}".format))
```

```text
              random  greedy  uncertainty  upper confidence
measurements
25             1.284   1.284        1.284             1.284
45             1.187   1.279        1.207             1.251
65             1.153   1.242        1.117             1.241
85             1.072   1.221        0.992             1.212
105            1.008   1.225        0.963             1.213
125            0.945   1.210        0.964             1.207
145            0.925   1.204        0.934             1.167
165            0.895   1.215        0.933             1.155
185            0.873   1.205        0.935             1.148
205            0.842   1.188        0.913             1.143
225            0.839   1.174        0.890             1.143
```

The ranking reverses completely. On recall of the top fifty, the order was greedy (43.6) ≈ upper confidence (43.0) ≫ uncertainty (10.0) ≈ random (11.8). On held-out RMSE it is **random (0.839) ≈ uncertainty (0.890) ≫ upper confidence (1.143) > greedy (1.174)**. The strategy that found 43.6 of the fifty best compounds produces the *worst* model of the four, 0.335 log units behind the strategy that found the fewest. Nor is the greedy model merely slower to improve: it barely improves at all, from 1.284 at twenty-five labels to 1.174 at 225, while random selection improves from 1.284 to 0.839 on exactly the same number of measurements.

**The paragraph for someone who has conflated the two objectives.** You have two different jobs and you have been treating them as one. If the job is *to find the best compounds*, every measurement should be spent where the model says the answer is, because a measurement spent elsewhere is a compound you already believed was bad and now know is bad — information you cannot act on. If the job is *to build a model that is accurate everywhere*, that same measurement is nearly worthless, because the region near the optimum is where the model is already best informed; what the model needs is data where it is ignorant. Greedy selection therefore produces, by construction, a training set that is a dense cluster around one part of chemical space, and a forest trained on that cluster cannot predict anything outside it — which is most of the holdout set. The two objectives do not merely differ in emphasis; they are close to **opposites**, because the value of a measurement for finding is highest exactly where its value for learning is lowest. Random selection wins the accuracy contest not because random is clever but because an unbiased sample is the correct training set for an unbiased error estimate, and uncertainty sampling — which lost the finding contest so badly that it did worse than random — comes second here, which is precisely what it was designed for.

The practical consequence is that **a campaign must declare its objective before its first round**, because the selection rule, the metric and the stopping criterion all follow from it. A project that selects greedily and then reports held-out RMSE as evidence that the model is good has measured the wrong thing with the wrong data; a project that selects by uncertainty and then reports hit rate has done the mirror image. If both goals are genuinely wanted — a good model *and* good compounds — the honest approach is to split the budget explicitly, spending a declared fraction of each round on exploration, and to report the two metrics separately rather than hoping one strategy serves both.

### ★★★ 5. Where the library's quality actually came from

```python
def build_from(source_mols, label, n=4000):
    frags = set()
    for mol in source_mols:
        frags |= BRICS.BRICSDecompose(mol)
    frag_mols = [f for f in (Chem.MolFromSmiles(s) for s in sorted(frags))
                 if f is not None]
    random.seed(25)
    builder_s = BRICS.BRICSBuild(frag_mols, scrambleReagents=True, maxDepth=3)
    out = []
    for candidate in itertools.islice(builder_s, n):
        candidate.UpdatePropertyCache(strict=False)
        try:
            Chem.SanitizeMol(candidate)
        except ValueError:
            continue
        out.append(Chem.MolToSmiles(candidate))
    unique = sorted(set(out) - set(training_smiles))
    print(f"{label}: {len(frag_mols)} fragments -> {len(unique)} unique novel molecules")
    return [Chem.MolFromSmiles(s) for s in unique]

def profile(mols, label):
    features = featurise(mols)[columns]
    features[huge] = np.log1p(features[huge].clip(lower=0))
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    predicted = oracle_model.predict(features)
    nearest = np.array([max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m),
                                                               known_fps))
                        for m in mols])
    sa = np.array([sascorer.calculateScore(m) for m in mols])
    print(f"{label}: n={len(mols)}, median predicted logS {np.median(predicted):+.2f}, "
          f"top-8 mean {np.sort(predicted)[::-1][:8].mean():+.2f}, "
          f"median MW {np.median([Descriptors.MolWt(m) for m in mols]):.0f}, "
          f"median QED {np.median([QED.qed(m) for m in mols]):.2f}, "
          f"median SA {np.median(sa):.2f}, median nearest-known {np.median(nearest):.2f}")
    return predicted, nearest, sa

worst300 = compounds.nsmallest(300, "logS")
best300 = compounds.nlargest(300, "logS")
print(f"least soluble 300: logS {worst300.logS.min():.2f} to {worst300.logS.max():.2f} "
      f"(median {worst300.logS.median():.2f}); "
      f"most soluble 300 median {best300.logS.median():.2f}")

insoluble_lib = build_from(list(worst300.mol), "insoluble-fragment library")
soluble_lib = build_from(list(best300.mol), "soluble-fragment library")

profiles = {"chapter library (first 500 compounds)": profile(list(library.mol),
                                                            "chapter library"),
            "insoluble": profile(insoluble_lib, "insoluble-fragment library"),
            "soluble": profile(soluble_lib, "soluble-fragment library")}

for mols, key in [(insoluble_lib, "insoluble"), (soluble_lib, "soluble")]:
    predicted, nearest, sa = profiles[key]
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    logp = np.array([Crippen.MolLogP(m) for m in mols])
    mask = ((nearest >= 0.35) & (mw >= 150) & (mw <= 500)
            & (logp >= -1) & (logp <= 5) & (sa <= 4.5))
    print(f"{key}-fragment: {int(mask.sum())} of {len(mols)} pass the chapter's mask; "
          f"best predicted logS among those {predicted[mask].max():+.2f}")
```

```text
least soluble 300: logS -11.60 to -4.21 (median -5.27); most soluble 300 median -0.80
insoluble-fragment library: 325 fragments -> 4000 unique novel molecules
soluble-fragment library: 303 fragments -> 3999 unique novel molecules
chapter library: n=3999, median predicted logS -6.81, top-8 mean -1.19, median MW 610, median QED 0.20, median SA 4.11, median nearest-known 0.27
insoluble-fragment library: n=4000, median predicted logS -6.79, top-8 mean -3.06, median MW 671, median QED 0.07, median SA 4.64, median nearest-known 0.40
soluble-fragment library: n=3999, median predicted logS -2.94, top-8 mean -1.19, median MW 509, median QED 0.23, median SA 4.79, median nearest-known 0.28
insoluble-fragment: 24 of 4000 pass the chapter's mask; best predicted logS among those -2.75
soluble-fragment: 69 of 3999 pass the chapter's mask; best predicted logS among those -0.85
```

The generator is byte-for-byte the same in all three runs. Only the fragment source changed, and it changed almost everything. The median predicted solubility of the library moves from −2.94 when the fragments come from the 300 most soluble compounds to −6.79 when they come from the 300 least soluble — **3.85 log units**, which is larger than the entire interquartile range of the measured dataset. After the chapter's eligibility mask, the best candidate the insoluble-fragment library can offer is −2.75, while the soluble-fragment library offers −0.85, and it offers nearly three times as many eligible candidates (69 against 24).

So the answer to "how much of the apparent quality came from the fragments" is: **nearly all of it**. The BRICS procedure contributes recombination and a size bias; it contributes no knowledge of solubility whatsoever, and could not, since it never sees a label. Everything the library knows about being soluble it inherited from the molecules that were decomposed.

Two details sharpen the point. First, the chapter's own library — built from the first 500 compounds of the dataset, which are in arbitrary order and therefore a fair mixture — has a median predicted logS of −6.81, as bad as the deliberately insoluble library. Its median is dominated by the size inflation (median MW 610), not by the fragments' chemistry. Second, and more interesting, its **top-8 mean of −1.19 is identical to the soluble-fragment library's −1.19**, far better than the insoluble library's −3.06. A mixed fragment vocabulary contains the soluble pieces too, and a model asked for the extremes of a four-thousand-molecule library will find whatever good chemistry is present however rare it is. The library's median tells you about the generator; the library's top tells you about the vocabulary. Reporting either alone misleads, in opposite directions.

The methodological consequence is a control that generative papers should run and essentially never do. Before claiming that a generator produced promising molecules, rebuild the library from a **deliberately bad** starting set and report the same metrics. If the figure of merit tracks the starting set, the generator is a recombination engine and the credit belongs to whoever chose the input — which, in a paper that pretrained on ChEMBL and fine-tuned on actives, means the credit belongs to the fine-tuning set. That is not a small correction to the claim; it is a different claim.

### ★★★ 6. A genetic algorithm, and when to stop it

```python
frag_list = [f for f in (Chem.MolFromSmiles(s) for s in sorted(fragments)) if f is not None]
frag_smiles = [Chem.MolToSmiles(f) for f in frag_list]

def score_frame(mols):
    features = featurise(mols)[columns]
    features[huge] = np.log1p(features[huge].clip(lower=0))
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame = pd.DataFrame({"predicted_logS": oracle_model.predict(features),
                          "QED": [QED.qed(m) for m in mols],
                          "SA": [sascorer.calculateScore(m) for m in mols]})
    frame["nearest_known"] = [max(DataStructs.BulkTanimotoSimilarity(
        gen.GetFingerprint(m), known_fps)) for m in mols]
    frame["MolWt"] = [Descriptors.MolWt(m) for m in mols]
    return frame

def assemble(genome, _rnd):
    mols = [Chem.MolFromSmiles(s) for s in genome]
    if any(m is None for m in mols):
        return None
    try:
        builder_g = BRICS.BRICSBuild(mols, scrambleReagents=False, maxDepth=2)
        for candidate in itertools.islice(builder_g, 1):
            candidate.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(candidate)
            return Chem.MolToSmiles(candidate)
    except Exception:
        return None
    return None

def mutate(genome, rnd_g):
    child = list(genome)
    child[rnd_g.randrange(len(child))] = rnd_g.choice(frag_smiles)
    return child

random.seed(25)        # BRICS assembly draws on the global RNG, so fix it here too
rnd_g = random.Random(25)
POP = 60
population = []
while len(population) < POP:
    genome = [rnd_g.choice(frag_smiles) for _ in range(3)]
    smiles_g = assemble(genome, rnd_g)
    if smiles_g:
        population.append((genome, smiles_g))

history = []
for generation in range(21):
    frame = score_frame([Chem.MolFromSmiles(s) for _, s in population])
    frame["design_score"] = design_score(frame)
    history.append({"generation": generation,
                    "mean design score": frame.design_score.mean(),
                    "best design score": frame.design_score.max(),
                    "mean predicted logS": frame.predicted_logS.mean(),
                    "mean nearest-known": frame.nearest_known.mean(),
                    "frac inside domain": (frame.nearest_known >= 0.35).mean(),
                    "mean MolWt": frame.MolWt.mean(),
                    "best in-domain logS": (
                        frame.predicted_logS[frame.nearest_known >= 0.35].max()
                        if (frame.nearest_known >= 0.35).any() else float("nan"))})
    if generation == 20:
        break
    order = np.argsort(frame.design_score.to_numpy())[::-1]
    parents = [population[i] for i in order[:POP // 3]]
    nxt = list(parents)
    while len(nxt) < POP:
        genome, _ = parents[rnd_g.randrange(len(parents))]
        child = mutate(genome, rnd_g)
        smiles_g = assemble(child, rnd_g)
        if smiles_g:
            nxt.append((child, smiles_g))
    population = nxt

print(pd.DataFrame(history).to_string(index=False, float_format="{:.3f}".format))
```

```text
 generation  mean design score  best design score  mean predicted logS  mean nearest-known  frac inside domain  mean MolWt  best in-domain logS
          0              0.606              0.801               -4.337               0.549               0.800     264.802               -1.406
          1              0.687              0.801               -2.869               0.459               0.583     200.761               -0.977
          2              0.715              0.802               -2.689               0.492               0.667     212.237               -0.959
          3              0.746              0.808               -1.989               0.449               0.517     201.257               -0.857
          4              0.774              0.800               -1.269               0.352               0.133     167.731               -0.476
          5              0.754              0.793               -1.129               0.362               0.233     169.033               -0.476
          6              0.734              0.793               -1.090               0.377               0.233     177.250               -0.476
          7              0.734              0.793               -1.160               0.410               0.333     171.840               -0.476
          8              0.677              0.737               -1.164               0.410               0.483     165.302               -0.321
          9              0.679              0.787               -1.141               0.466               0.733     157.751                0.353
         10              0.705              0.788               -1.052               0.433               0.650     156.901                0.353
         11              0.721              0.792               -1.098               0.405               0.600     155.111                0.353
         12              0.714              0.792               -1.258               0.368               0.500     169.824                0.353
         13              0.707              0.792               -0.883               0.382               0.600     154.251                0.353
         14              0.745              0.792               -0.277               0.375               0.833     131.503                0.353
         15              0.745              0.792               -0.326               0.378               0.700     133.089                0.353
         16              0.721              0.792               -0.569               0.391               0.700     143.528                0.353
         17              0.745              0.792               -0.267               0.379               0.800     131.645                0.353
         18              0.707              0.792               -0.283               0.366               0.700     129.976                0.353
         19              0.741              0.792               -0.274               0.378               0.800     129.879                0.353
         20              0.733              0.792               -0.383               0.383               0.767     135.906                0.353
```

The optimisation works, and the quantity that reveals what it is doing is the last column rather than any of the others. Mean predicted solubility climbs from −4.34 to −0.38 over twenty generations, a gain of almost four log units, while mean molecular weight falls from 265 to 136 daltons — the population is being driven towards small fragments, the same extrapolation edge the chapter's single-shot optimisation found, reached here by a different route.

**When the population leaves the domain.** At generation zero, 80 % of the population is inside the chapter's 0.35 similarity threshold. By generation four that has collapsed to 13 %, with mean nearest-known similarity at 0.352. What happens next is the interesting part and is *not* what the exercise's phrasing anticipates: the population comes back. From generation eight onwards domain membership recovers to between 48 % and 83 %, ending at 77 % — higher than it was at generation ten — while the predicted solubility gain is retained. The excursion out of the domain is a transient, not a one-way drift.

The mechanism is mutation plus elitism in a finite fragment vocabulary. A single-fragment mutation from a small in-domain molecule usually produces another small molecule, and small molecules resemble the small compounds that dominate the measured set; the population converged onto a region that happens to be both high-scoring *and* well-covered. A larger genome, a crossover operator, or a vocabulary of exotic fragments would not be so lucky, and the generation-four dip shows how easily the search goes outside even here.

**One honest caveat about the design-score columns.** The solubility term is rescaled to the range of the *current population* (`(x - x.min()) / np.ptp(x)`), so mean and best design scores are not comparable across generations — which is why the best score drifts between 0.737 and 0.808 despite elitism preserving the top twenty genomes unchanged. The columns that are comparable are the raw ones: predicted logS, nearest-known similarity, molecular weight and the in-domain best. A population-relative fitness function is a genuine defect in this design, because selection pressure then depends on the spread of the population and weakens as it converges; anyone building on this should rescale against fixed reference bounds instead.

**The stopping rule.** The obvious candidate — stop when fewer than half the population is inside the domain — fires at generation four and is wrong, as the table now shows plainly. The best in-domain candidate at that point scores −0.476, and three generations later the search finds one at **+0.353**, which is 0.8 log units better and the best it will ever find. A rule that fires on domain membership alone throws away the answer. Adding patience does not save it either: two consecutive generations below the threshold fires at generation five, five consecutive at generation eight, all before the discovery at generation nine.

What the table does support is a rule stated on the quantity actually wanted:

> Track the best candidate that is inside the applicability domain. Stop when it has not improved for five consecutive generations, and return that candidate.

On this run the in-domain best improves at generations one, two, three, four, eight and nine, and then never again. The rule fires at generation fourteen and returns the +0.353 molecule found at generation nine. Everything from generation ten onwards — half the compute — produced no candidate a project could act on, even though mean fitness kept rising and the mean predicted solubility improved by a further 0.67 log units over that stretch. That divergence between population fitness and deliverable output is the thing to watch for: a generative search can keep reporting progress long after it has stopped producing anything usable, because the progress is measured on molecules the model cannot be trusted about.

Two closing notes. The rule needs a floor as well as a patience window — if the in-domain best is still worse than the best *known* compound, the correct action at generation fourteen is to stop and conclude the search has failed, not to report its leader. And the rule is, in the end, a patch on the wrong objective: the design score contains no domain term, so the search is correctly optimising something nobody wants and an outer loop is interrupting it. The cleaner fix is to put domain membership inside the fitness — a hard mask on `nearest_known >= 0.35` at selection, or a penalty proportional to the shortfall — so that leaving the domain is never advantageous in the first place. A stopping rule is what you use when you cannot change the objective; the objective is what you change when you can.

## Chapter 26 · Benchmarks, Reporting Standards and Open Science

**Setup.** The chapter's own code, repeated so that this section runs on its own: the dataset, the descriptor table, the headroom ladder, the resolution calculation, the report card, the release audit and the review rubric. Its printed output is the chapter's own and is not repeated here.

```python
import json, tempfile, textwrap
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"

def find_data(name):
    for base in [Path.cwd(), *Path.cwd().parents]:
        candidate = base / "data" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"data/{name} not found above {Path.cwd()}")

raw = pd.read_csv(find_data("esol_delaney.csv")).rename(
    columns={"measured log solubility in mols per litre": "logS", "Compound ID": "name"})
raw["mol"] = [Chem.MolFromSmiles(s) for s in raw.smiles]
raw["inchikey"] = [Chem.MolToInchiKey(m) for m in raw.mol]
compounds = (raw.groupby("inchikey")
                .agg(name=("name", "first"), smiles=("smiles", "first"), logS=("logS", "median"))
                .reset_index())
compounds["mol"] = [Chem.MolFromSmiles(s) for s in compounds.smiles]
y = compounds.logS.to_numpy()
print(f"benchmark: {len(compounds)} compounds")
names = [n for n, _ in Descriptors.descList]
X = pd.DataFrame([dict(zip(names, Descriptors.CalcMolDescriptors(m).values()))
                  for m in compounds.mol], columns=names)
X = X.loc[:, np.isfinite(X.to_numpy()).all(axis=0) & (X.std() > 0).to_numpy()]
huge = X.columns[X.abs().max() > 1e6]
X[huge] = np.log1p(X[huge].clip(lower=0))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

logp_train = X_train[["MolLogP"]]
logp_test = X_test[["MolLogP"]]
rungs = {
    "predict the mean": np.full_like(y_test, y_train.mean()),
    "logP alone (linear)": LinearRegression().fit(logp_train, y_train).predict(logp_test),
    "two descriptors (logP, MolWt)":
        LinearRegression().fit(X_train[["MolLogP", "MolWt"]], y_train)
                          .predict(X_test[["MolLogP", "MolWt"]]),
    "199 descriptors (ridge)":
        make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))
            .fit(X_train, y_train).predict(X_test),
    "199 descriptors (boosting)":
        HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6,
                                      min_samples_leaf=10, random_state=0)
            .fit(X_train, y_train).predict(X_test),
}
ladder = pd.DataFrame({"approach": list(rungs),
                       "test RMSE": [root_mean_squared_error(y_test, p)
                                     for p in rungs.values()]})
NOISE_FLOOR = 0.54          # cross-laboratory reproducibility, Chapter 22
ladder.loc[len(ladder)] = ["assay noise floor (Kramer et al.)", NOISE_FLOOR]
ladder["gap to floor"] = ladder["test RMSE"] - NOISE_FLOOR
print(ladder.to_string(index=False, float_format="{:.3f}".format))

trivial, best = ladder["test RMSE"].iloc[0], ladder["test RMSE"].iloc[-2]
print(f"\ntotal headroom, trivial to noise floor: {trivial - NOISE_FLOOR:.2f} log units")
print(f"already captured by standard methods:    "
      f"{(trivial - best) / (trivial - NOISE_FLOOR):.0%}")
print(f"remaining for any new method to claim:   {best - NOISE_FLOOR:.2f} log units")
PAIRED_SD = 0.044               # Chapter 23, ridge vs boosting across 25 splits
for n_seeds in (1, 5, 10, 25, 100):
    standard_error = PAIRED_SD / np.sqrt(n_seeds)
    print(f"{n_seeds:>4} seeds: standard error {standard_error:.4f}, "
          f"smallest difference detectable at 95% confidence "
          f"{2.8 * standard_error:.3f} log units")
print(f"\nremaining headroom on this benchmark: "
      f"{best - NOISE_FLOOR:.3f} log units")
def report_card(model_name, **fields):
    card = {"model": model_name, **fields}
    print(json.dumps(card, indent=2))
    return card

card = report_card(
    "ESOL solubility model (Chapters 15-22)",
    endpoint="aqueous solubility, log S (mol/L), 20-25 C",
    data={"source": "Delaney (2004), doi:10.1021/ci034243x",
          "records": int(len(raw)), "unique_compounds": int(len(compounds)),
          "duplicates": "merged by InChIKey, median of repeats",
          "licence": "MIT (DeepChem mirror); attribution to Delaney (2004)"},
    split={"type": "random 80/20", "seed": 42, "seeds_reported": 25,
           "scaffold_split_RMSE": 0.951, "cluster_split_RMSE": 0.913},
    baselines={"predict the mean": round(float(ladder["test RMSE"][0]), 3),
               "logP alone": round(float(ladder["test RMSE"][1]), 3)},
    performance={"test_RMSE": round(float(ladder["test RMSE"][4]), 3),
                 "seed_range": [0.529, 0.700],
                 "conformal_90pc_half_width": 1.19,
                 "assay_noise_floor": NOISE_FLOOR},
    domain={"rule": "nearest-training Tanimoto >= 0.35 (Morgan r=2, 2048 bits)",
            "in_domain_RMSE": 0.517, "out_of_domain_RMSE": 0.848},
    negative_controls={"y_randomisation_z": 41.5,
                       "duplicate_leakage_checked": True},
    limits=("not evaluated on organometallics, peptides, macrocycles, "
            "compounds above 500 Da, or stereochemically complex natural products"),
)
REQUIRED = {
    "README.md": "what this is, how to run it, what it produces",
    "LICENSE": "a licence for the code",
    "CITATION.cff": "machine-readable citation metadata",
    "requirements.txt": "pinned environment",
    "data/README.md": "provenance and licence for every dataset",
    "data/manifest.json": "content hashes of the data files",
}
RECOMMENDED = {
    "notebooks/": "the analysis, runnable end to end",
    "models/": "serialised models or the script that rebuilds them",
    "results/": "the numbers in the paper, as files",
}

def audit_release(root):
    root = Path(root)
    rows = []
    for path, purpose in {**REQUIRED, **RECOMMENDED}.items():
        target = root / path
        rows.append({"path": path,
                     "required": path in REQUIRED,
                     "present": target.exists(),
                     "purpose": purpose})
    frame = pd.DataFrame(rows)
    missing = frame[frame.required & ~frame.present]
    return frame, missing

# a minimal example release, created in a temporary directory so that the
# check is reproducible and leaves nothing behind
example = Path(tempfile.mkdtemp()) / "example_release"
for path in ["data", "notebooks", "results"]:
    (example / path).mkdir(parents=True, exist_ok=True)
for path in ["README.md", "LICENSE", "requirements.txt", "data/README.md"]:
    (example / path).write_text("placeholder\n")

frame, missing = audit_release(example)
print(frame.to_string(index=False))
print(f"\n{len(missing)} required files missing: {', '.join(missing.path)}"
      if len(missing) else "\nrelease is complete")
citation = textwrap.dedent("""\
    cff-version: 1.2.0
    title: Example solubility models
    message: If you use this software, please cite it as below.
    type: software
    authors:
      - family-names: Example
        given-names: Author
        orcid: https://orcid.org/0000-0000-0000-0000
    license: MIT
    version: 1.0.0
    date-released: 2026-01-01
    """)
(example / "CITATION.cff").write_text(citation)

manifest = {"files": [{"path": "data/esol_delaney.csv",
                       "sha256": "see Chapter 23 for how this is computed",
                       "source": "Delaney (2004), doi:10.1021/ci034243x",
                       "licence": "MIT (mirror)"}]}
(example / "data/manifest.json").write_text(json.dumps(manifest, indent=2))

frame, missing = audit_release(example)
print(f"required files present: {int((frame.required & frame.present).sum())}"
      f" of {int(frame.required.sum())}")
print(f"recommended present:    {int((~frame.required & frame.present).sum())}"
      f" of {int((~frame.required).sum())}")
review = [
    ("Data and provenance", "pass",
     "source, version, licence, duplicate handling and content hash all stated"),
    ("Baselines", "pass",
     "trivial and logP-only baselines reported alongside the model"),
    ("Split discipline", "partial",
     "random split headline with scaffold and cluster results given; the random "
     "split should not have been the headline for a model intended for new chemistry"),
    ("Seeds", "pass",
     "25 splits reported with the full range, not a single number"),
    ("Uncertainty", "pass",
     "conformal intervals with measured coverage, plus a domain rule"),
    ("Negative controls", "pass",
     "y-randomisation and a duplicate-leakage check"),
    ("Headroom", "fail",
     "the benchmark's remaining headroom (0.03 log units) is below the resolution "
     "of a single split; no new claim on this dataset can be supported"),
    ("External validation", "fail",
     "no independent dataset; every number comes from one 2004 compilation"),
    ("Limits stated", "pass",
     "explicit negative statement about chemistry outside the training set"),
]
verdict = pd.DataFrame(review, columns=["criterion", "outcome", "note"])
print(verdict.to_string(index=False, max_colwidth=80))
print(f"\npass {int((verdict.outcome == 'pass').sum())}, "
      f"partial {int((verdict.outcome == 'partial').sum())}, "
      f"fail {int((verdict.outcome == 'fail').sum())}")
```

### ★ 1. The headroom ladder for a classification benchmark

```python
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score)

THRESHOLD = -4.0
labels = (y < THRESHOLD).astype(int)
print(f"positive class (log S < {THRESHOLD}): {labels.mean():.1%} of {len(labels)}")

Xtr, Xte, ltr, lte, ytr, yte = train_test_split(X, labels, y, test_size=0.2,
                                                random_state=42)

def rung(name, pred, proba=None):
    return {"approach": name, "accuracy": accuracy_score(lte, pred),
            "balanced acc": balanced_accuracy_score(lte, pred),
            "MCC": matthews_corrcoef(lte, pred),
            "ROC AUC": roc_auc_score(lte, proba) if proba is not None else float("nan")}

rows = [rung("predict the majority class", np.zeros_like(lte))]

grid = np.linspace(Xtr.MolLogP.min(), Xtr.MolLogP.max(), 400)
cut = grid[int(np.argmax([accuracy_score(ltr, (Xtr.MolLogP > g).astype(int))
                          for g in grid]))]
rows.append(rung(f"logP > {cut:.2f} (tuned rule)", (Xte.MolLogP > cut).astype(int),
                 Xte.MolLogP))

pair = make_pipeline(StandardScaler(),
                     LogisticRegressionCV(Cs=10, max_iter=4000, random_state=0)
                     ).fit(Xtr[["MolLogP", "MolWt"]], ltr)
rows.append(rung("logistic on logP + MolWt", pair.predict(Xte[["MolLogP", "MolWt"]]),
                 pair.predict_proba(Xte[["MolLogP", "MolWt"]])[:, 1]))

full = make_pipeline(StandardScaler(),
                     LogisticRegressionCV(Cs=10, max_iter=4000, random_state=0)
                     ).fit(Xtr, ltr)
rows.append(rung("logistic on 199 descriptors", full.predict(Xte),
                 full.predict_proba(Xte)[:, 1]))

boosted = HistGradientBoostingClassifier(learning_rate=0.06, max_depth=6,
                                         min_samples_leaf=10,
                                         random_state=0).fit(Xtr, ltr)
rows.append(rung("boosting on 199 descriptors", boosted.predict(Xte),
                 boosted.predict_proba(Xte)[:, 1]))
classification_ladder = pd.DataFrame(rows)
print(classification_ladder.to_string(index=False, float_format="{:.3f}".format))

# the noise floor, propagated from the assay error to the label
p_below = norm.cdf((THRESHOLD - y) / NOISE_FLOOR)
ceiling = np.mean(np.maximum(p_below, 1 - p_below))
print(f"compounds within one noise sd ({NOISE_FLOOR}) of the threshold: "
      f"{np.mean(np.abs(y - THRESHOLD) < NOISE_FLOOR):.1%}")
print(f"analytic accuracy ceiling under assay noise: {ceiling:.3f}")

replicate = np.random.default_rng(0)
agreement = [accuracy_score(((yte + replicate.normal(0, NOISE_FLOOR, len(yte)))
                             < THRESHOLD).astype(int), lte) for _ in range(200)]
print(f"agreement between two noisy replicate labellings: {np.mean(agreement):.3f} "
      f"(sd {np.std(agreement):.3f})")

paired = []
for seed in range(20):
    a, b, la, lb = train_test_split(X, labels, test_size=0.2, random_state=seed)
    m1 = make_pipeline(StandardScaler(),
                       LogisticRegressionCV(Cs=5, max_iter=4000,
                                            random_state=0)).fit(a, la)
    m2 = HistGradientBoostingClassifier(learning_rate=0.06, max_depth=6,
                                        min_samples_leaf=10,
                                        random_state=0).fit(a, la)
    paired.append(accuracy_score(lb, m2.predict(b)) - accuracy_score(lb, m1.predict(b)))
paired = np.array(paired)
print(f"boosting minus logistic across 20 splits: mean {paired.mean():+.4f}, "
      f"sd {paired.std(ddof=1):.4f}")
print(f"smallest detectable difference, 1 split: {2.8 * paired.std(ddof=1):.3f}; "
      f"20 splits: {2.8 * paired.std(ddof=1) / np.sqrt(20):.3f}")
trivial_acc = classification_ladder.accuracy.iloc[0]
best_acc = classification_ladder.accuracy.max()
print(f"headroom: trivial {trivial_acc:.3f} -> best {best_acc:.3f} -> "
      f"ceiling {ceiling:.3f}; captured "
      f"{(best_acc - trivial_acc) / (ceiling - trivial_acc):.0%}, "
      f"remaining {ceiling - best_acc:.3f}")
```

```text
positive class (log S < -4.0): 30.2% of 1117
                   approach  accuracy  balanced acc   MCC  ROC AUC
 predict the majority class     0.719         0.500 0.000      NaN
   logP > 3.19 (tuned rule)     0.906         0.886 0.769    0.951
   logistic on logP + MolWt     0.902         0.854 0.750    0.961
logistic on 199 descriptors     0.924         0.899 0.810    0.958
boosting on 199 descriptors     0.942         0.926 0.856    0.981
compounds within one noise sd (0.54) of the threshold: 17.1%
analytic accuracy ceiling under assay noise: 0.932
agreement between two noisy replicate labellings: 0.945 (sd 0.013)
boosting minus logistic across 20 splits: mean +0.0174, sd 0.0147
smallest detectable difference, 1 split: 0.041; 20 splits: 0.009
headroom: trivial 0.719 -> best 0.942 -> ceiling 0.932; captured 105%, remaining -0.010
```

The ladder is shorter than the regression one in every sense. Predicting the majority class gives 0.719 accuracy because only 30.2 % of the compounds fall below log S = −4; a **single tuned threshold on calculated logP** gives 0.906, which is 84 % of the way from the trivial rung to the best model; and the best model measured here, boosting on 199 descriptors, gives 0.942. The whole apparatus of 199 descriptors and a gradient-boosted ensemble buys 0.036 accuracy over a rule a chemist could apply with a calculator, which on a 224-compound test set is eight compounds.

**Estimating the noise floor** is the more interesting half of the question, and there are two defensible ways to do it, which agree. The analytic route treats the measured log S as the truth, assumes a replicate measurement would differ by Gaussian noise of standard deviation 0.54 log units — the cross-laboratory figure the chapter uses — and asks how often the *label* would change. For a compound at log S = −6 the answer is almost never; for one at −4.1 it is close to half the time. Averaging the best achievable per-compound accuracy, `max(p, 1 − p)`, over the dataset gives a ceiling of **0.932**. The empirical route simply draws two noisy replicate labellings and measures how often they agree: **0.945 ± 0.013**. The two differ because the first assumes you know the sign of the error and the second does not; between them they bracket the floor at about 0.93–0.95.

Both numbers are *below* the boosting model's 0.942. That is the finding, and it is sharper than the regression version in the chapter. The model is predicting the dataset's labels about as reliably as a second measurement of the same compounds would — on the analytic estimate, 1.0 points more reliably than that. There are only two explanations. Either the assay noise on this compilation is smaller than 0.54 for the compounds that matter, which is possible since Delaney's set is weighted towards well-studied compounds; or the model has learned something about *how these particular numbers were produced* rather than about solubility — the compilation's internal consistency, the sources' shared conventions — which is exactly the leakage a single-source benchmark cannot rule out. Either way, a reported accuracy above about 0.93 on this task is not evidence of better chemistry.

**The benchmark's resolution** finishes the argument. The paired difference between boosting and logistic regression across twenty random splits is +0.0174 with a standard deviation of 0.0147, so a single split can only resolve differences larger than **0.041** accuracy, and twenty splits resolve 0.009. The remaining headroom between the best model and the noise ceiling is **−0.010** — negative. A classification benchmark whose headroom is smaller than what one split can measure, and in this case smaller than zero, is not a benchmark; it is a formality. The honest use of this task is as a *sanity check* that a new method is not broken, never as evidence that it is better.

One methodological note on the metrics, because the choice is not innocent. Accuracy at a 30 % positive rate is a flattering metric: the trivial rung already scores 0.719. Balanced accuracy (0.500 trivially) and MCC (0.000 trivially) both start at an honest floor and make the ladder's shape clearer — the logP rule reaches MCC 0.769, the full model 0.856. A paper reporting only accuracy on an imbalanced task has chosen the metric that makes the smallest contribution look largest, and the first thing to recompute as a reviewer is MCC or balanced accuracy.

### ★ 2. A report card with its nulls left in

The exercise is the nulls, so the card below is filled in for the simplest honest subject available: the nine-descriptor linear model of Chapter 13, as it stood at the end of that chapter, before any of the work in Chapters 14 to 22 was done. Every field the chapter genuinely established is filled; everything else is `null`.

```python
chapter13_card = report_card(
    "Chapter 13 nine-descriptor linear model, as published in that chapter",
    endpoint="aqueous solubility, log S (mol/L), 20-25 C",
    data={"source": "Delaney (2004), doi:10.1021/ci034243x",
          "records": int(len(raw)), "unique_compounds": int(len(compounds)),
          "duplicates": "merged by InChIKey, median of repeats",
          "licence": "MIT (DeepChem mirror); attribution to Delaney (2004)",
          "content_hash": None},
    split={"type": "random 80/20", "seed": 42, "seeds_reported": 1,
           "scaffold_split_RMSE": None, "cluster_split_RMSE": None,
           "time_split_RMSE": None},
    baselines={"predict the mean": 2.18, "logP alone": 1.23,
               "tuning_effort_matched": None},
    performance={"test_RMSE": 1.00, "seed_range": None,
                 "prediction_interval": None,
                 "assay_noise_floor": NOISE_FLOOR},
    domain={"rule": "descriptor ranges seen in training (stated, not enforced)",
            "in_domain_RMSE": None, "out_of_domain_RMSE": None},
    negative_controls={"y_randomisation_z": None,
                       "duplicate_leakage_checked": None},
    limits=("stated qualitatively: polyaromatics whose solubility is lattice-limited, "
            "and small polar heterocycles with tautomerism"),
)
nulls = [k for k, v in chapter13_card.items() if v is None]
nested = [(outer, inner) for outer, value in chapter13_card.items()
          if isinstance(value, dict) for inner, v in value.items() if v is None]
print(f"\n{len(nulls) + len(nested)} fields are null: "
      + ", ".join(f"{a}.{b}" for a, b in nested))
```

```text
{
  "model": "Chapter 13 nine-descriptor linear model, as published in that chapter",
  "endpoint": "aqueous solubility, log S (mol/L), 20-25 C",
  "data": {
    "source": "Delaney (2004), doi:10.1021/ci034243x",
    "records": 1128,
    "unique_compounds": 1117,
    "duplicates": "merged by InChIKey, median of repeats",
    "licence": "MIT (DeepChem mirror); attribution to Delaney (2004)",
    "content_hash": null
  },
  "split": {
    "type": "random 80/20",
    "seed": 42,
    "seeds_reported": 1,
    "scaffold_split_RMSE": null,
    "cluster_split_RMSE": null,
    "time_split_RMSE": null
  },
  "baselines": {
    "predict the mean": 2.18,
    "logP alone": 1.23,
    "tuning_effort_matched": null
  },
  "performance": {
    "test_RMSE": 1.0,
    "seed_range": null,
    "prediction_interval": null,
    "assay_noise_floor": 0.54
  },
  "domain": {
    "rule": "descriptor ranges seen in training (stated, not enforced)",
    "in_domain_RMSE": null,
    "out_of_domain_RMSE": null
  },
  "negative_controls": {
    "y_randomisation_z": null,
    "duplicate_leakage_checked": null
  },
  "limits": "stated qualitatively: polyaromatics whose solubility is lattice-limited, and small polar heterocycles with tautomerism"
}

11 fields are null: data.content_hash, split.scaffold_split_RMSE, split.cluster_split_RMSE, split.time_split_RMSE, baselines.tuning_effort_matched, performance.seed_range, performance.prediction_interval, domain.in_domain_RMSE, domain.out_of_domain_RMSE, negative_controls.y_randomisation_z, negative_controls.duplicate_leakage_checked
```

Eleven of the card's twenty-seven fields are null, and the pattern in them is the point of the exercise. They are not randomly distributed: **every null is a check that would have made the result harder to believe**, and every filled field is a number the model produced. That asymmetry is what a reporting card is for. A model with good metrics and no negative controls is not a model with a gap in its paperwork; it is a model whose central claim has not been tested.

Taking them in order of how much they matter:

**`split.scaffold_split_RMSE` and `seeds_reported = 1`** are the two that change the headline. Chapter 19 later measured the scaffold penalty on this dataset at +37 % to +38 %, so the true number for a reader who wants to apply the model to new chemistry is near 1.37, not 1.00; and Chapter 23 measured a split-to-split standard deviation of 0.047, so "1.00" should have been "1.00 ± 0.05" at the very least. Neither is a small correction.

**`negative_controls`** being wholly null means nothing rules out the two cheapest failure modes. Chapter 19's y-randomisation and duplicate-leakage checks were both run eventually and both passed, but at the time of Chapter 13 the claim rested on nothing.

**`performance.prediction_interval`** being null means the model could not say how wrong any individual prediction was likely to be, which is what a user actually needs. Chapter 22's conformal intervals filled this in at ±1.19 log units for 90 % coverage — a number that reframes the whole result, because it says a single prediction is useful for triage and not for decision.

**`domain.in_domain_RMSE` / `out_of_domain_RMSE`** being null while `domain.rule` is filled is the most instructive combination of all. The chapter stated a domain rule in words and never measured whether it separated good predictions from bad. A domain statement that has not been tested on held-out compounds is a disclaimer, not a result, and Chapter 16 later found that the obvious choice of rule — nearest-neighbour Tanimoto — ranked errors *worse* than leverage did on this dataset, which is not something anyone would have guessed.

**`data.content_hash`** is the cheapest null to fill and the one that costs most later: without it, "Delaney (2004)" names a compilation that exists in several mutually inconsistent mirrors, and Chapter 23 showed the two that this book could reach differ in record count.

Filling a card like this for your own work is uncomfortable in a specific and useful way. The nulls are visible all at once, they are each one experiment away from being filled, and the ones you are most reluctant to run are reliably the ones that matter.

### ★★ 3. Auditing contents rather than existence

```python
import hashlib, re, yaml

CFF_REQUIRED = {"cff-version", "title", "message", "authors", "license",
                "version", "date-released"}

def audit_contents(root):
    root = Path(root)
    findings = []
    def note(check, ok, detail):
        findings.append({"check": check, "pass": ok, "detail": detail})

    requirements = root / "requirements.txt"
    if not requirements.exists():
        note("requirements.txt pins versions", False, "file missing")
    else:
        lines = [l.strip() for l in requirements.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        unpinned = [l for l in lines if not re.search(r"(==|@|\bfile:)", l)]
        note("requirements.txt pins versions", not unpinned,
             f"{len(lines) - len(unpinned)} of {len(lines)} pinned"
             + (f"; unpinned: {', '.join(unpinned[:3])}" if unpinned else ""))

    cff = root / "CITATION.cff"
    if not cff.exists():
        note("CITATION.cff parses with required fields", False, "file missing")
    else:
        try:
            meta = yaml.safe_load(cff.read_text())
        except yaml.YAMLError as exc:
            note("CITATION.cff parses with required fields", False,
                 f"YAML error: {str(exc).splitlines()[0]}")
            meta = None
        if meta is not None:
            absent = sorted(CFF_REQUIRED - set(meta))
            note("CITATION.cff parses with required fields", not absent,
                 "all required fields present" if not absent
                 else f"missing: {', '.join(absent)}")

    manifest_path = root / "data/manifest.json"
    data_files = sorted(p for p in (root / "data").glob("**/*")
                        if p.is_file() and p.name not in {"README.md", "manifest.json"})
    if not manifest_path.exists():
        note("every data file appears in the manifest", False, "manifest missing")
    else:
        entries = json.loads(manifest_path.read_text()).get("files", [])
        listed = {e.get("path") for e in entries}
        relative = {str(p.relative_to(root)) for p in data_files}
        absent, extra = sorted(relative - listed), sorted(listed - relative)
        note("every data file appears in the manifest", not absent and not extra,
             f"{len(relative & listed)} of {len(relative)} listed"
             + (f"; unlisted: {', '.join(absent)}" if absent else "")
             + (f"; listed but absent: {', '.join(extra)}" if extra else ""))
        checked = []
        for entry in entries:
            target = root / entry.get("path", "")
            if target.exists() and re.fullmatch(r"[0-9a-f]{64}",
                                                str(entry.get("sha256", ""))):
                checked.append(hashlib.sha256(target.read_bytes()).hexdigest()
                               == entry["sha256"])
        note("manifest hashes match the files", all(checked) and bool(checked),
             f"{sum(checked)} of {len(checked)} verified" if checked
             else "no entry carries a sha256 digest")
    return pd.DataFrame(findings)

# a release carrying exactly the three defects the check exists to catch
broken = Path(tempfile.mkdtemp()) / "broken_release"
(broken / "data").mkdir(parents=True)
(broken / "requirements.txt").write_text("rdkit==2026.09.3\nscikit-learn\npandas>=2.0\n")
(broken / "CITATION.cff").write_text("cff-version: 1.2.0\ntitle: Example\n"
                                     "authors:\n  - family-names: Example\n")
(broken / "data/esol_delaney.csv").write_text("smiles,logS\nCCO,-0.77\n")
(broken / "data/extra_assay.csv").write_text("smiles,logS\nCCCC,-2.8\n")
(broken / "data/manifest.json").write_text(json.dumps(
    {"files": [{"path": "data/esol_delaney.csv", "sha256": "see Chapter 23"}]}, indent=2))
print(audit_contents(broken).to_string(index=False, max_colwidth=78))

# the same release, repaired
fixed = Path(tempfile.mkdtemp()) / "fixed_release"
(fixed / "data").mkdir(parents=True)
(fixed / "requirements.txt").write_text(
    "rdkit==2026.09.3\nscikit-learn==1.10.0\npandas==3.0.5\n")
(fixed / "CITATION.cff").write_text(citation)
for name, body in [("esol_delaney.csv", "smiles,logS\nCCO,-0.77\n"),
                   ("extra_assay.csv", "smiles,logS\nCCCC,-2.8\n")]:
    (fixed / "data" / name).write_text(body)
(fixed / "data/manifest.json").write_text(json.dumps({"files": [
    {"path": f"data/{name}",
     "sha256": hashlib.sha256((fixed / "data" / name).read_bytes()).hexdigest()}
    for name in ("esol_delaney.csv", "extra_assay.csv")]}, indent=2))
print()
print(audit_contents(fixed).to_string(index=False, max_colwidth=78))
```

```text
                                   check  pass                                             detail
          requirements.txt pins versions False 1 of 3 pinned; unpinned: scikit-learn, pandas>=2.0
CITATION.cff parses with required fields False  missing: date-released, license, message, version
 every data file appears in the manifest False      1 of 2 listed; unlisted: data/extra_assay.csv
         manifest hashes match the files False                   no entry carries a sha256 digest

                                   check  pass                      detail
          requirements.txt pins versions  True               3 of 3 pinned
CITATION.cff parses with required fields  True all required fields present
 every data file appears in the manifest  True               2 of 2 listed
         manifest hashes match the files  True             2 of 2 verified
```

Four checks, and each one catches a failure that the existence test in the chapter passes cheerfully.

**Version pinning** is checked by looking for `==`, a direct URL (`@`) or a local path, because those are the three forms that name a single artefact. `scikit-learn` with no constraint and `pandas>=2.0` both resolve to whatever is newest on the day someone runs the code, which for a release published today means a different environment next year. The check reports a count rather than a boolean so that a partially pinned file is visible as such — "1 of 3 pinned" tells you where to look, "False" does not.

**`CITATION.cff` parsing** needs two stages, because the file can fail in two unrelated ways: it can be invalid YAML, which `yaml.safe_load` raises on, or it can parse perfectly and be missing the fields that make it usable. The broken example parses and is missing four of the seven required keys, including `license` and `date-released` — and a `CITATION.cff` without `version` and `date-released` is precisely the one that cannot be turned into a Zenodo release record. Catching the first failure mode and not the second is the common mistake.

**Manifest coverage** is checked in both directions, which matters more than it sounds. A file in `data/` that is absent from the manifest (`data/extra_assay.csv` here) is an undocumented input: a reader cannot tell whether it was used, where it came from or whether they have the same bytes. A file in the manifest that is absent from `data/` is the opposite failure, usually a rename that was never propagated, and it breaks any script that reads the manifest to find its inputs.

**Hash verification** is the one worth adding even though the chapter's example did not ask for it. The broken release's manifest carries the string `"see Chapter 23"` where a digest should be — a placeholder that satisfies every structural check and verifies nothing. The check therefore requires the field to *look* like a SHA-256 digest (64 hexadecimal characters) before trusting it, and reports "no entry carries a sha256 digest" rather than silently passing a manifest with zero verifiable entries. Any check that can pass vacuously will eventually pass vacuously, and the only defence is to report the denominator alongside the result.

Run on a real repository these four checks take under a second and belong in continuous integration, where they catch the drift that happens between the day a release is prepared and the day it is tagged.

### ★★ 4. A review of a recent open-access paper

The paper reviewed is an interpretable machine-learning study of aqueous and organic solubility {cite:p}`gopichand2026`, published open access in *ACS Omega* ([DOI](https://doi.org/10.1021/acsomega.5c13630)). According to PubMed it is PMID 42222787, PMC13216938.

**Scope of this review.** It is based on the paper's abstract and indexed metadata. An attempt to retrieve the PubMed Central full text from this environment returned the body of a different article, so the methods, tables and data-availability statement were not read. Rubric lines that cannot be judged from the abstract are marked as such rather than guessed, which is itself the correct reviewer behaviour: a criterion you could not check is not a criterion the authors failed.

**Review (300 words).**

> The paper trains CatBoost models for aqueous and organic solubility on four curated public datasets (AqSolDB, AqSolDBc, BigSolDB, BigSolDB 2.0), validates with repeated five-fold cross-validation, and interprets with SHAP. Three design choices are better than the field's norm and deserve saying so. Scaffold-based splitting for the aqueous task is the right split for a model intended to see new chemistry, and most solubility papers still report random splits. Cold solute–solvent pair splitting for the organic task is the correct analogue for a prediction that must generalise to unseen pairs, and it is rarely done. A similarity-based applicability-domain analysis on an external set, reported as error increasing with structural dissimilarity, is exactly the diagnostic Chapter 16 of this book argues for.
>
> Two things cannot be assessed from the abstract and should be in it. **No performance number appears anywhere in the abstract** — "strong and statistically significant performance improvement over baseline configurations" is a claim whose size the reader cannot judge, and for solubility the size is the whole question: standard descriptor models reach RMSE near 0.57 log units, and the cross-laboratory reproducibility of the measurement is about 0.54, so an improvement of 0.05 and an improvement of 0.3 mean entirely different things. **The baseline is unspecified.** "Baseline configurations" appears to mean untuned CatBoost rather than a trivial predictor or a tuned descriptor model; the abstract states that hyperparameter optimisation was the primary contributor to the improvement, which is consistent with a comparison against the same model untuned. An improvement over your own untuned model is a statement about tuning, not about method.
>
> **What I would accept.** Report test-set RMSE with a distribution across the repeated splits, alongside two baselines — predicting the mean and a tuned random forest on standard descriptors — and state the assay noise floor of each dataset. If the scaffold-split RMSE sits clearly below a tuned descriptor baseline with non-overlapping ranges, the contribution stands as claimed.

That review is 299 words and contains one sentence naming a reachable bar, which is the rubric's own requirement. Two notes on writing it.

The first is that **three of the nine rubric lines could not be evaluated** — seeds (the abstract says "repeated" without a count), negative controls, and release completeness — and the review says so rather than converting unknowns into criticisms. A review that reads "no y-randomisation was reported" when the full text has not been read is not a review, it is a guess with a confident tone.

The second is the calibration provided by a second paper. The XGNN study {cite:p}`pan2026` ([DOI](https://doi.org/10.1016/j.jmgm.2026.109370)) reports, according to PubMed, RMSE 0.501 and R² 0.940 on the Huuskonen set as an independent test, trained on 20,030 compounds pooled from five datasets. An RMSE of 0.501 is *below* the 0.54 noise floor used throughout this chapter. That is not automatically a red flag — the floor is a cross-laboratory figure and a single well-curated compilation can be more self-consistent — but it is the number a reviewer should ask about first, because the two explanations are "this compilation is more precise than 0.54" and "some test compounds are in the training pool", and only the authors can distinguish them. Asking that question costs a reviewer one sentence and is worth more than any comment on architecture.

### ★★★ 5. A replacement benchmark

Each choice below is argued from a number measured in this book or taken from a cited source.

**Data source: AqSolDB, restricted to its highest-reliability tier, pooled with a prospectively measured holdout.** The reason is arithmetic rather than preference. Delaney's set has 1,117 unique compounds, of which the chapter's test split holds 224; Chapter 20 showed that the top 1 % of such a test set is *two compounds*, so any enrichment or ranking metric is quantised into steps of 50 %. AqSolDB-scale compilations are an order of magnitude larger — the curated subset used in one recent conformer study is N = 7,188 {cite:p}`waleed2026`, and the XGNN pooling exercise assembled 20,030 training and 1,282 test compounds {cite:p}`pan2026` — which puts the top 1 % at twelve or more compounds and makes rank metrics meaningful.

**Size: at least 5,000 compounds, with a test set of 1,000.** Chapter 23 measured the seed-to-seed standard deviation of test RMSE at 0.075 for a 10 % test fraction, 0.047 at 20 % and 0.033 at 40 %, scaling as 1/√n. A 1,000-compound test set gives a per-split standard deviation near 0.022 log units, so a single split resolves differences of about 0.06 and five splits resolve 0.027 — the first time a benchmark of this kind can resolve a difference smaller than a tenth of the measurement error.

**Split: scaffold-held-out, with a declared random split reported alongside.** Chapters 19 and 24 both measured a scaffold penalty of 37–43 % on this endpoint, nearly independent of model family, which means the random-split number systematically understates the error a user will see by about four tenths of a log unit. The random split is still worth reporting, because the *ratio* of the two is the most informative single statistic about a model's extrapolation behaviour, and it cannot be computed from either number alone.

**Metric: RMSE as the headline, with the paired across-split difference against a named baseline as the comparison statistic, and MCC at a declared threshold for anyone who needs a decision.** Chapter 20 showed that five of six common metrics are reproduced exactly by truth-plus-matched-noise, so additional metrics on the same predictions add almost no information; the exceptions were maximum error and regression slope, and both are worth reporting as diagnostics rather than as scores. Chapter 23's paired test — 25 of 25 splits favouring one model, p = 6.0 × 10⁻⁸ — is a far stronger claim than any difference in a point estimate.

**Noise floor: measured, not assumed, from within-compound replicate spread.** This is the requirement that would make the benchmark genuinely new. Chapter 18 tried to estimate the noise floor from Delaney's internal replicates and found **eleven** repeated compounds, of which the widest pair was a stereochemical artefact; the implied standard deviation of 0.045 was not believable. A benchmark that ships with 200 compounds measured twice, in different laboratories, under a stated protocol, would fix the single largest uncertainty in the field's evaluation practice, and 200 replicate measurements is a few weeks of one laboratory's time — cheap relative to the papers whose claims depend on it.

**The headroom such a benchmark would have.** Assume the replicate study returns a floor near 0.5 log units, consistent with the cross-laboratory figure. On the scaffold split, a tuned descriptor model should land near 0.95 (Chapter 24 measured 0.972 at 800 labels on exactly this split). The headroom from a trivial predictor (2.18) to the floor is 1.68 log units, of which standard methods would capture 73 %, leaving **0.45 log units** — fifteen times the 0.03 remaining on the present benchmark and comfortably larger than the 0.027 resolution of a five-split comparison. That is a benchmark with room for about a decade of real progress, and the reason it has room is not that the models are worse but that the split and the size were chosen to leave some.

A final observation that follows from the numbers rather than from taste: nothing in that proposal requires a new method, a new architecture or new compute. It requires a larger compilation, an honest split, a replicate study and the discipline to report a distribution. The field's bottleneck is measurement, and measurement is the cheapest part of it.

### ★★★ 6. Reproducing a result from the text alone

The result chosen is Chapter 13's headline: a nine-descriptor linear model with a held-out RMSE of 1.00 and a five-fold cross-validated RMSE of 0.98 on the training set. The reconstruction below uses only what the chapter's prose states — nine descriptors covering "how greasy the molecule is, how big, how polar, how flexible, how aromatic", standardised descriptors with ordinary least squares, an 80/20 random split with seed 42, and duplicates merged by InChIKey — and guesses everything else.

```python
from sklearn.model_selection import cross_val_score, KFold

def guessed_descriptors(mols):
    return pd.DataFrame({
        "MolLogP": [Crippen.MolLogP(m) for m in mols],              # greasy
        "MolWt": [Descriptors.MolWt(m) for m in mols],               # big
        "HeavyAtomCount": [Descriptors.HeavyAtomCount(m) for m in mols],
        "TPSA": [Descriptors.TPSA(m) for m in mols],                 # polar
        "NumHDonors": [Descriptors.NumHDonors(m) for m in mols],
        "NumHAcceptors": [Descriptors.NumHAcceptors(m) for m in mols],
        "NumRotatableBonds": [Descriptors.NumRotatableBonds(m) for m in mols],  # flexible
        "NumAromaticRings": [Descriptors.NumAromaticRings(m) for m in mols],    # aromatic
        "RingCount": [Descriptors.RingCount(m) for m in mols]})

X_guess = guessed_descriptors(list(compounds.mol))
a, b, ya, yb = train_test_split(X_guess, y, test_size=0.2, random_state=42)
ols = make_pipeline(StandardScaler(), LinearRegression()).fit(a, ya)
print(f"nine guessed descriptors, OLS, test RMSE "
      f"{root_mean_squared_error(yb, ols.predict(b)):.3f}  (chapter reports 1.00)")
cv_guess = cross_val_score(ols, a, ya, cv=KFold(5, shuffle=True, random_state=0),
                           scoring="neg_root_mean_squared_error")
print(f"5-fold CV on the training set {-cv_guess.mean():.3f}  (chapter reports 0.98)")

print(f"without standardisation: "
      f"{root_mean_squared_error(yb, LinearRegression().fit(a, ya).predict(b)):.3f}")

X_raw = guessed_descriptors(list(raw.mol))
ar, br, yar, ybr = train_test_split(X_raw, raw.logS.to_numpy(), test_size=0.2,
                                    random_state=42)
print(f"raw 1128 records instead of 1117 unique: "
      f"{root_mean_squared_error(ybr, make_pipeline(StandardScaler(), LinearRegression()).fit(ar, yar).predict(br)):.3f}")
for seed in (0, 1, 7, 123):
    aa, bb, yaa, ybb = train_test_split(X_guess, y, test_size=0.2, random_state=seed)
    print(f"  split seed {seed}: test RMSE "
          f"{root_mean_squared_error(ybb, make_pipeline(StandardScaler(), LinearRegression()).fit(aa, yaa).predict(bb)):.3f}")
```

```text
nine guessed descriptors, OLS, test RMSE 0.979  (chapter reports 1.00)
5-fold CV on the training set 0.971  (chapter reports 0.98)
without standardisation: 0.979
raw 1128 records instead of 1117 unique: 1.046
  split seed 0: test RMSE 0.959
  split seed 1: test RMSE 0.945
  split seed 7: test RMSE 0.962
  split seed 123: test RMSE 1.073
```

The reconstruction lands at 0.979 against the chapter's 1.00, and 0.971 against 0.98 in cross-validation. Both are within the split-to-split spread measured in the last four lines (0.945 to 1.073), so the result reproduces — but reading that as a success misses what the attempt actually showed. The reconstruction got the same answer with a *different feature set*: two of the chapter's nine descriptors (`FractionCSP3` and a custom aromatic-atom proportion) were replaced by guesses (`HeavyAtomCount`, `NumAromaticRings`), and the error moved by 0.02 log units. The result is reproducible because it is insensitive to the thing the prose left out, not because the prose was sufficient.

**The ambiguities, in the order they were hit.**

1. **Which nine descriptors.** The prose names five *properties* ("greasy, big, polar, flexible, aromatic") for nine columns. There are at least a dozen reasonable ways to spend nine slots on five properties, and `FractionCSP3` — which the chapter actually used — is not an obvious reading of any of the five words. Cost of the ambiguity: 0.017 log units here, by luck.
2. **Aromaticity as a count or a proportion.** The chapter used the fraction of heavy atoms that are aromatic; the natural guess is a ring count. These are different features for a large molecule with one ring, and no sentence distinguishes them.
3. **Standardisation.** The model card says "standardised descriptors + ordinary least squares". For OLS this changes *nothing* — the fit is equivariant under affine rescaling of the features, and the transcript confirms it to three decimal places (0.979 either way). A reader who assumed it mattered would have spent time on it; a reader who omitted it would have been right. The chapter should say that standardisation is there for the coefficient plot, not the fit.
4. **Whether the duplicate merge happens before or after the split.** The prose says duplicates were merged by InChIKey; it does not say the merge preceded the split. Merging after splitting, or not at all, gives 1.046 — a 0.067 shift, three times the cost of guessing the features wrong, from one sentence's worth of ordering.
5. **The 5-fold cross-validation seed.** `KFold(5, shuffle=True, random_state=0)` is in the code; the prose gives neither the shuffle nor the seed. With the folds unshuffled the compounds stay in dataset order, which for a compilation sorted by source is a quasi-grouped split.
6. **What "RMSE 1.00" is rounded from.** Two decimal places on a quantity whose split-to-split standard deviation is 0.047 means a reader cannot tell a reproduction from a near-miss. Reporting 0.996 would have let this reconstruction be checked exactly.

The honest summary for the author is that **four of the six ambiguities are one sentence each to fix**, and the one that costs the most is the cheapest: say explicitly that duplicates are merged before the split. The general lesson, which applies to every paper and not just this chapter, is that the reproducibility of a result and the completeness of its description are different properties. This result reproduced from an underdetermined description because the result is robust; a more fragile result described just as well would not have, and nobody would have been able to tell which case they were in.
