---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Fingerprints and Similarity: ECFP, MACCS and Tanimoto

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 1–8. The most-used representation in cheminformatics, and the most misread number in it.
```

Ask a chemist whether two molecules are similar and you get a considered answer about scaffolds, functional groups and what the compound is for. Ask a computer and you get a number between 0 and 1, computed from two bit vectors by a formula from 1912. That number drives an enormous amount of practice: it finds analogues of a hit, selects a diverse subset of a library, clusters a screening deck, defines the applicability domain of a model, and decides whether a generated molecule is "novel". It is also routinely over-interpreted, because a Tanimoto coefficient has no absolute meaning — 0.4 is high for one fingerprint and unremarkable for another, and neither tells you the compounds do the same thing.

This chapter builds a fingerprint from the molecule up, so that the bits stop being magic; compares the main families; shows what a similarity score does and does not mean by measuring its distribution; and ends with activity cliffs, the cases where the whole idea quietly fails.

```{code-cell} ipython3
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Draw, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(1111)
```

## What a circular fingerprint actually contains

A Morgan or **ECFP** fingerprint describes a molecule by its atoms' neighbourhoods {cite:p}`rogers2010`. For each atom, the algorithm writes down an identifier for the atom itself (radius 0), then one for the atom plus its immediate neighbours (radius 1), then one for that plus the next shell (radius 2), and so on. Each of those circular environments is hashed to an integer, and the integers are folded into a bit vector of fixed length. A set bit therefore means "this molecule contains *some* environment that hashed to here".

```{code-cell} ipython3
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")

extra = rdFingerprintGenerator.AdditionalOutput()
extra.AllocateBitInfoMap()
fp = generator.GetFingerprint(aspirin, additionalOutput=extra)
info = extra.GetBitInfoMap()

print(f"{fp.GetNumBits()} bits, {fp.GetNumOnBits()} set "
      f"({fp.GetNumOnBits() / fp.GetNumBits():.1%} occupancy)")
counts = pd.Series([radius for hits in info.values() for _, radius in hits]).value_counts()
print("environments by radius:", counts.sort_index().to_dict())
```

Thirteen heavy atoms produce a few dozen environments across three radii, and each lands in one of 2048 slots. Because the bits are hashed, you cannot read a bit directly — but RDKit records which environment set which bit, so you can draw them.

```{code-cell} ipython3
chosen = sorted(info.items(), key=lambda kv: -max(r for _, r in kv[1]))[:6]
Draw.DrawMorganBits([(aspirin, bit, info) for bit, _ in chosen],
                    molsPerRow=3, legends=[f"bit {bit}" for bit, _ in chosen],
                    subImgSize=(200, 170))
```

Each picture is a substructure the molecule contains: the central atom in blue, the environment around it highlighted. This is the whole of what a circular fingerprint knows. It has no notion of a functional group's name, no 3D shape, no physics — only "these neighbourhoods are present". That is why it works so well for finding analogues and so poorly for predicting a property that depends on something else.

### Collisions

Folding an unbounded space of environments into a fixed number of bits means different environments can land on the same bit.

```{code-cell} ipython3
def collision_rate(mols, n_bits):
    """Distinct atom environments in a set, against the number of bits they occupy."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    environments, bits = set(), set()
    for m in mols:
        environments.update(gen.GetSparseFingerprint(m).GetOnBits())   # unfolded identifiers
        bits.update(gen.GetFingerprint(m).GetOnBits())                 # folded into n_bits
    return len(environments), len(bits)

sample = [Chem.MolFromSmiles(s) for s in
          ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
           "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O",
           "CN1CCC[C@H]1c1cccnc1", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"]]
for n_bits in [64, 256, 1024, 4096]:
    n_env, n_bits_used = collision_rate(sample, n_bits)
    print(f"{n_bits:>5} bits: {n_env} distinct environments -> {n_bits_used} bits "
          f"({1 - n_bits_used / n_env:.1%} lost to collisions)")
```

At 64 bits more than half the environments share a slot with something else, so two unrelated molecules can look similar for no reason at all. The loss falls to about a tenth at 1024 bits and to a couple of per cent at 4096. For a set of seven small molecules that is already the shape of the curve; a library of a hundred thousand compounds has many more distinct environments and needs the larger vectors. 2048 bits is the usual compromise between memory and fidelity, and the first setting to increase when a similarity result looks wrong.

## The main fingerprint families

```{code-cell} ipython3
library = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O", "salicylic acid": "OC(=O)c1ccccc1O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1", "phenacetin": "CCOc1ccc(NC(C)=O)cc1",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "naproxen": "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "theophylline": "Cn1c(=O)c2[nH]cnc2n(C)c1=O",
    "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "metformin": "CN(C)C(=N)NC(=N)N",
}
mols = {n: Chem.MolFromSmiles(s) for n, s in library.items()}

fingerprints = {
    "Morgan r2 (ECFP4)": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
    "Morgan r3 (ECFP6)": rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
    "RDKit path": rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048),
    "atom pairs": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
    "topological torsions": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
}
rows = []
for name, gen in fingerprints.items():
    on_bits = [gen.GetFingerprint(m).GetNumOnBits() for m in mols.values()]
    rows.append({"fingerprint": name, "bits set (mean)": np.mean(on_bits),
                 "occupancy": np.mean(on_bits) / 2048})
maccs = [MACCSkeys.GenMACCSKeys(m).GetNumOnBits() for m in mols.values()]
rows.append({"fingerprint": "MACCS keys (167)", "bits set (mean)": np.mean(maccs),
             "occupancy": np.mean(maccs) / 167})
pd.DataFrame(rows).set_index("fingerprint").round(3)
```

**Morgan/ECFP** encodes circular environments, and the radius sets how large a neighbourhood each bit represents. **RDKit path** fingerprints enumerate linear paths through the graph instead, so they set far more bits. **Atom pairs** encode pairs of atoms with the topological distance between them, and **topological torsions** encode four-atom paths — both capture longer-range arrangement than a small-radius circular fingerprint. **MACCS keys** are completely different in kind: 166 hand-written substructure questions ("is there a sulfur?", "are there two nitrogens three bonds apart?"), so every bit has a meaning you can look up, at the price of being far coarser.

## Tanimoto, and what a similarity score is worth

The Tanimoto coefficient is the number of bits two fingerprints share divided by the number set in either: an intersection over a union. Dice weights the intersection more heavily. Both run from 0 to 1 and neither has an absolute interpretation.

```{code-cell} ipython3
def similarity_matrix(generator, molecules, metric=DataStructs.TanimotoSimilarity):
    fps = [generator.GetFingerprint(m) for m in molecules.values()]
    n = len(fps)
    M = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = DataStructs.FingerprintSimilarity(fps[i], fps[j], metric=metric)
    return pd.DataFrame(M, index=molecules, columns=molecules)

morgan = fingerprints["Morgan r2 (ECFP4)"]
S = similarity_matrix(morgan, mols)
fig, ax = plt.subplots(figsize=(6.6, 5.4))
im = ax.imshow(S, cmap="BuPu", vmin=0, vmax=1)
ax.set_xticks(range(len(S)), S.columns, rotation=90, fontsize=8.5)
ax.set_yticks(range(len(S)), S.index, fontsize=8.5)
for i in range(len(S)):
    for j in range(len(S)):
        if i != j and S.values[i, j] > 0.35:
            ax.text(j, i, f"{S.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7.5, color="white")
ax.set_title("Tanimoto similarity, Morgan r2", color=PLUM, fontweight="bold")
plt.colorbar(im, ax=ax, shrink=0.82)
plt.tight_layout()
plt.show()
```

The pairs a chemist would call related do stand out: aspirin with salicylic acid, paracetamol with phenacetin, caffeine with theophylline, ibuprofen with naproxen. But look at the actual numbers. Caffeine and theophylline differ by a single methyl group and score well under 1; paracetamol and phenacetin, which differ by an ethyl, score lower still. A Tanimoto of 0.5 on ECFP4 is a *strong* similarity, not a middling one.

```{code-cell} ipython3
same_pairs = [("caffeine", "theophylline"), ("paracetamol", "phenacetin"),
              ("aspirin", "salicylic acid"), ("ibuprofen", "naproxen")]
rows = []
for a, b in same_pairs:
    row = {"pair": f"{a} / {b}"}
    for name, gen in fingerprints.items():
        row[name] = DataStructs.TanimotoSimilarity(gen.GetFingerprint(mols[a]),
                                                   gen.GetFingerprint(mols[b]))
    row["MACCS"] = DataStructs.TanimotoSimilarity(MACCSkeys.GenMACCSKeys(mols[a]),
                                                  MACCSkeys.GenMACCSKeys(mols[b]))
    rows.append(row)
pd.DataFrame(rows).set_index("pair").round(2)
```

The same four pairs, six fingerprints, and the numbers range from about 0.3 to about 0.9 for the *same chemistry*. MACCS gives the highest scores because it asks coarse questions that similar molecules both answer yes to; a larger Morgan radius gives the lowest because it demands that larger neighbourhoods match exactly. A threshold such as "0.7 means similar", repeated in a hundred papers, is meaningless unless the fingerprint and the metric are stated with it.

```{admonition} ⚠️ Calibrate your threshold, don't inherit it
:class: warning
Before using a similarity cut-off, compute the distribution of similarities among random pairs from your own library with your own fingerprint. A sensible cut-off is one far out in that distribution's tail — not a number from someone else's paper.
```

```{code-cell} ipython3
# Synthetic library: amides enumerated from building blocks, as in Chapters 9 and 10.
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
print(len(lib_mols), "compounds")

fig, ax = plt.subplots(figsize=(7.4, 4.0))
cutoffs = {}
for (name, gen), colour in zip(list(fingerprints.items())[:3] + [("MACCS", None)],
                               [OCEAN, CORAL, SAGE, PLUM]):
    if gen is None:
        fps = [MACCSkeys.GenMACCSKeys(m) for m in lib_mols]
    else:
        fps = [gen.GetFingerprint(m) for m in lib_mols]
    sims = np.array([s for i in range(len(fps))
                     for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])])
    cutoffs[name] = (np.median(sims), np.quantile(sims, 0.99))
    ax.hist(sims, bins=50, alpha=0.45, color=colour, label=f"{name} (median {np.median(sims):.2f})")
ax.set(xlabel="Tanimoto similarity between random pairs", ylabel="pairs",
       title="The same library, four fingerprints")
ax.legend(frameon=False, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
print(f"{'fingerprint':<20} {'median':>7} {'99th pct':>9}")
for k, (median, p99) in cutoffs.items():
    print(f"  {k:<18} {median:>7.2f} {p99:>9.2f}")
```

Four distributions, four different answers to "what counts as similar here". A typical unrelated pair in this library scores 0.44 on MACCS and 0.16 on Morgan r3 — so the much-quoted threshold of 0.5 would select a large slice of the library under MACCS and almost nothing under ECFP6. The 99th percentile of the random-pair distribution is a principled place to start instead, and it lands between 0.60 and 0.89 depending on which fingerprint you chose.

## The similar-property principle, and where it fails

Similarity is useful because of an empirical regularity: molecules with similar structures tend to have similar properties. "Tend to" is doing a lot of work. The exceptions — pairs that are structurally nearly identical and differ sharply in activity — are called **activity cliffs**, and they are both the hardest cases for a model and the most informative for a chemist {cite:p}`maggiora2006`.

```{code-cell} ipython3
# Synthetic SAR: activity generated from a rule this notebook defines, plus a planted cliff.
def pseudo_activity(mol):
    """A made-up potency: rewards an aromatic amide and fluorine, punishes high polarity."""
    from rdkit.Chem import Descriptors, rdMolDescriptors
    value = (4.0 + 0.45 * Descriptors.MolLogP(mol)
             + 0.8 * len(mol.GetSubstructMatches(Chem.MolFromSmarts("[F]")))
             - 0.02 * rdMolDescriptors.CalcTPSA(mol))
    return value

activity = np.array([pseudo_activity(m) for m in lib_mols])
activity += rng.normal(0, 0.12, len(activity))            # measurement noise
fps = [morgan.GetFingerprint(m) for m in lib_mols]

pairs = []
for i in range(len(fps)):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
    for k, s in enumerate(sims):
        j = i + 1 + k
        pairs.append((s, abs(activity[i] - activity[j]), i, j))
pairs = pd.DataFrame(pairs, columns=["similarity", "delta_activity", "i", "j"])
pairs["SALI"] = pairs.delta_activity / (1 - pairs.similarity + 1e-9)

fig, ax = plt.subplots(figsize=(7.0, 4.4))
ax.scatter(pairs.similarity, pairs.delta_activity, s=8, alpha=0.25, color=OCEAN)
cliffs = pairs[(pairs.similarity > 0.6) & (pairs.delta_activity > 1.0)]
ax.scatter(cliffs.similarity, cliffs.delta_activity, s=30, color=CORAL,
           label=f"{len(cliffs)} activity cliffs")
ax.axvline(0.6, color="#c9d4da", ls="--", lw=1.2)
ax.axhline(1.0, color="#c9d4da", ls="--", lw=1.2)
ax.set(xlabel="Tanimoto similarity (Morgan r2)", ylabel="|Δ activity| (synthetic log units)",
       title="Similar structures usually have similar activity — usually")
ax.legend(frameon=False, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
print(f"correlation between similarity and activity difference: "
      f"{pairs.similarity.corr(pairs.delta_activity):.2f}")
```

The cloud slopes the right way, but only just: the correlation between similarity and activity difference is about −0.15 here, which is the similar-property principle at its honest strength — a tendency, not a rule. And the top-right corner is populated, which is the real problem. A model learns the trend; the cliffs are what it gets wrong, and they are frequently the pairs a project most needs to understand.

```{code-cell} ipython3
top = pairs.sort_values("SALI", ascending=False).head(2)
to_draw, legends = [], []
for row in top.itertuples():
    to_draw += [lib_mols[int(row.i)], lib_mols[int(row.j)]]
    legends += [f"activity {activity[int(row.i)]:.2f}", f"activity {activity[int(row.j)]:.2f}"]
Draw.MolsToGridImage(to_draw, legends=legends, molsPerRow=2, subImgSize=(250, 200))
```

The **structure–activity landscape index** (SALI) — the activity difference divided by one minus the similarity — ranks pairs by how cliff-like they are, and the top of that ranking is where to look first in any real dataset. Here the planted rule rewards fluorine, so the sharpest pairs differ by exactly that; in a real series the cliff usually marks a specific interaction in the binding site, which is precisely the chemistry a project wants to find.

```{admonition} ⚗️ Chemistry note
:class: chem-note
A fingerprint cannot see why a cliff happens. Two compounds that differ by one methyl can be identical to ECFP4's eye in every bit but a few, while in the protein one fills a small hydrophobic pocket and the other clashes with it. Expecting a similarity model to predict the cliff is expecting it to know something that is not in its input.
```

```{admonition} Summary
:class: tip
- A Morgan/ECFP fingerprint hashes each atom's circular environments into a bit vector; a set bit means "some environment hashed here", and RDKit can show you which.
- Folding causes collisions: 64 bits is mostly collisions, 2048 is a reasonable default for drug-sized molecules.
- Morgan, RDKit path, atom-pair and torsion fingerprints encode different aspects of the graph; MACCS asks 166 interpretable substructure questions and is much coarser.
- Tanimoto has no absolute meaning. The same four chemically related pairs score from about 0.3 to about 0.9 depending on the fingerprint.
- Calibrate a similarity threshold on the random-pair distribution of your own library — the 99th percentile is a defensible starting point — and always report fingerprint, radius, bit count and metric.
- The similar-property principle holds on average. Activity cliffs are the exceptions; rank them with SALI, look at them, and expect models to fail on them.
```

## Exercises

**★ 1.** Draw six Morgan bits of caffeine at radius 1 and radius 2 and describe in words what each environment is.

**★ 2.** Compute the Tanimoto similarity between morphine-like and codeine-like structures of your choice using MACCS, ECFP4 and ECFP6. Explain the ordering of the three numbers.

**★★ 3.** Measure the collision rate of a 512-bit and a 4096-bit Morgan fingerprint across 200 molecules. Then find a pair of unrelated molecules whose 512-bit similarity is much higher than their 4096-bit similarity, and draw them.

**★★ 4.** For a library of your choice, compute the random-pair similarity distribution for count-based and binary Morgan fingerprints. Does using counts change the ranking of the ten most similar pairs?

**★★★ 5.** Implement a nearest-neighbour "model": predict a compound's activity as that of its most similar neighbour in the training set. Evaluate it on the chapter's synthetic activity data, then evaluate it separately on the pairs identified as activity cliffs. Report both numbers and explain the gap.

**★★★ 6.** Build a SALI ranking for a real public SAR dataset of your choice, inspect the top ten pairs, and write a short report on how many are genuine cliffs, how many are measurement disagreements, and how many are standardisation problems of the kind Chapter 4 describes.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Fingerprints are the input to most of Module 4's models and the basis of the clustering and diversity selection of Chapter 12. The random-pair distribution computed here reappears in Chapter 16 as the applicability domain and in Chapter 19 as the cluster split — three uses of one calculation.
```
