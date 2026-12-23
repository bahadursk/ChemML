# Answers to the Exercises

Every exercise in the book is answered here. The code is written the way it would be written in a chapter, and every answer below was run before it was printed. Where an exercise is open-ended, the answer shows one reasonable route and says what else would have been acceptable.

## Chapter 1 · Molecules as Text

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
