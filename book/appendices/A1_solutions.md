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
