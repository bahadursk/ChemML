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

Ask a chemist whether two molecules are similar and you get a considered answer about scaffolds, functional groups and what each compound is for.

Ask a computer and you get a number between 0 and 1, worked out from two rows of bits.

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
fig, ax = cs.scheme(9.6, 4.6, 'How a molecule becomes a row of bits')
cs.molecule(ax, 12, 62, "CC(=O)Oc1ccccc1C(=O)O", w=22, h=26, label="one molecule")
cs.arrow(ax, (25, 62), (34, 62), label="look around\neach atom", label_offset=7)
for k, (r, text) in enumerate([(0, "the atom itself"), (1, "it and its neighbours"), (2, "one shell further out")]):
    cs.box(ax, 50, 82 - 16 * k, f"radius {r}: {text}", w=28, h=12, colour=[cs.OCEAN, cs.SAGE, cs.PLUM][k], wrap=28, fontsize=9)
cs.arrow(ax, (65, 62), (74, 62), label="hash", label_offset=5)
for k in range(14):
    on = k in (1, 4, 5, 9, 12)
    cs.box(ax, 80 + k * 1.6, 62, "", w=1.5, h=9, colour=cs.CORAL if on else "#c9d4da",
           fill=cs.CORAL if on else "white", radius=0.3)
cs.detail(ax, 90, 54, "2048 bits; a set bit means some environment landed here", colour=cs.CORAL, wrap=34)
cs.finish(fig, ax, 'Figure 11.1  A fingerprint is a record of which neighbourhoods a molecule contains.')
```

That number drives an enormous amount of practice. It finds analogues of a hit, picks a diverse subset of a library, clusters a screening deck, defines where a model can be trusted, and decides whether a generated molecule counts as novel.

It is also routinely over-read, because a similarity score has no absolute meaning. A value of 0.4 is high for one fingerprint and unremarkable for another, and neither value tells you the two compounds do the same thing.

So this chapter builds a fingerprint from the molecule up, until the bits stop being magic. Then it compares the main families, measures what a similarity score is worth by looking at its whole distribution, and ends with activity cliffs: the cases where the idea quietly fails.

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

A Morgan fingerprint, also called **ECFP**, describes a molecule by what each of its atoms can see around itself {cite:p}`rogers2010`.

Stand on one atom. At **radius 0** you note what the atom is. At **radius 1** you note the atom together with everything directly bonded to it. At **radius 2** you take in one more shell. Each of those little circular views gets converted to a number by a hash function, and each number decides which bit to switch on in a vector of fixed length.

So a set bit means: *this molecule contains some environment that hashed to here*. Note the "some". The bit does not name the environment, and more than one environment can land on the same bit.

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

Thirteen heavy atoms produced 35 environments: 13 at radius 0, one per atom; 13 more at radius 1; and 9 at radius 2, fewer because environments at the larger radius start to repeat. They set 24 of the 2048 bits, just over one per cent.

You cannot read a bit directly, because the hash runs one way only. But RDKit keeps a record of which environment set which bit, so the bits can be drawn.

```{code-cell} ipython3
chosen = sorted(info.items(), key=lambda kv: -max(r for _, r in kv[1]))[:6]
Draw.DrawMorganBits([(aspirin, bit, info) for bit, _ in chosen],
                    molsPerRow=3, legends=[f"bit {bit}" for bit, _ in chosen],
                    subImgSize=(200, 170))
```

Each picture is a piece of the molecule: the central atom in blue, its environment highlighted around it.

That is the whole of what a circular fingerprint knows. There is no name for a functional group in there, no three-dimensional shape, no physics. Only a list of neighbourhoods that are present.

Which explains both its successes and its failures. Two analogues share most of their neighbourhoods, so the fingerprint finds them easily. A property that depends on shape, on charge or on a specific interaction is not in the input at all, so no amount of modelling will recover it from these bits alone.

### Collisions

There are more possible atom environments than any fixed number of bits can hold, so sooner or later two different environments land on the same bit. That is a **collision**, and the molecule then looks as though it contains something it does not.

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

Read the numbers down the page. These seven small molecules contain 125 distinct environments between them.

At 64 bits those 125 environments crowd into 55 slots: 56 % of the distinctions are gone, and two unrelated molecules can look similar for no reason at all. At 1024 bits the loss is down to 9 %, and at 4096 bits to under 2 %.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'Why fingerprint length matters')
for k, (bits, lost, colour) in enumerate([(64, "56% of environments share a bit", cs.CORAL), (256, "23%", cs.CORAL),
                                          (1024, "9%", cs.SAGE), (4096, "under 2%", cs.SAGE)]):
    x = 15 + 24 * k
    cs.box(ax, x, 72, f"{bits} bits", w=18, h=12, colour=colour, bold=True, fontsize=11)
    cs.detail(ax, x, 62, lost, colour=colour, wrap=20)
cs.tip(ax, 50, 32, "2048 is the usual compromise, and the first thing to raise when a similarity result looks wrong.", w=88)
cs.finish(fig, ax, 'Figure 11.2  Collisions make unrelated molecules look alike. Longer vectors make them rarer.')
```

Seven molecules already show the shape of the curve. A library of a hundred thousand compounds contains far more distinct environments and needs the longer vectors. 2048 bits is the usual compromise between memory and fidelity.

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

Each family looks at the graph in a different way.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, 'Four ways of looking at the same molecule')
for k, (name, says, smarts, colour) in enumerate([("Morgan / ECFP", "circles around each atom", "CC(=O)N", cs.OCEAN),
                                                  ("RDKit path", "every linear path through the graph", "CC(=O)Nc", cs.SAGE),
                                                  ("atom pairs", "two atoms and the distance between them", "[OX1]~*~*~[NX3]", cs.PLUM),
                                                  ("MACCS keys", "166 hand-written yes/no questions", "[OX2H]", cs.CORAL)]):
    x = 14 + 24 * k
    cs.molecule(ax, x, 68, "CC(=O)Nc1ccc(O)cc1", w=20, h=22, highlight=smarts, highlight_colour=colour, labels=False)
    cs.box(ax, x, 46, name, w=21, h=12, colour=colour, bold=True, fontsize=9.5, wrap=20)
    cs.detail(ax, x, 36, says, colour=colour, wrap=24, fontsize=9)
cs.finish(fig, ax, 'Figure 11.3  Paracetamol, seen by four fingerprint families.')
```

**Morgan/ECFP** encodes the circular environments just described; the radius sets how big a neighbourhood each bit stands for.

**RDKit path** fingerprints enumerate linear paths through the graph instead, which is why they set 328 bits where Morgan sets 23. More bits is not more information; it is the same molecule described more verbosely.

**Atom pairs** record two atoms and how many bonds apart they are, and **topological torsions** record four-atom paths. Both capture longer-range arrangement than a small circular fingerprint does.

**MACCS keys** are different in kind. They are 166 hand-written questions: is there a sulfur? are there two nitrogens three bonds apart? Every bit has a meaning you can look up, which is a real advantage, at the price of being much coarser.

## Tanimoto, and what a similarity score is worth

The **Tanimoto coefficient** is the count of bits that both fingerprints have switched on, divided by the count that either has switched on. Shared bits over total bits; an intersection over a union.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'Tanimoto: shared bits over total bits')
from matplotlib import patches as mp
for cx, colour, name in [(40, cs.OCEAN, "molecule A"), (60, cs.CORAL, "molecule B")]:
    ax.add_patch(mp.Ellipse((cx, 62), 42, 42, facecolor=cs.TINT[colour], edgecolor=colour, lw=2, alpha=.75, zorder=2))
    ax.text(cx + (-16 if cx == 40 else 16), 62, "9", ha="center", va="center", fontsize=13, color=colour, fontweight="bold", zorder=5)
    ax.text(cx + (-18 if cx == 40 else 18), 42, name, ha="center", fontsize=9.5, color=colour, zorder=5)
ax.text(50, 62, "6", ha="center", va="center", fontsize=15, color=cs.INK, fontweight="bold", zorder=5)
ax.text(50, 30, "shared 6  /  total 24  =  0.25", ha="center", fontsize=11, color=cs.INK, fontweight="bold")
cs._used(ax, 30, 86)
cs.finish(fig, ax, 'Figure 11.4  Bits in both, over bits in either. Nothing more complicated than that.')
```

Dice is the same idea with the shared bits counted twice. Both run from 0 to 1, and neither has an absolute interpretation.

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

The pairs a chemist would call related do stand out: aspirin with salicylic acid, paracetamol with phenacetin, caffeine with theophylline, ibuprofen with naproxen.

But look at the actual numbers, because they are lower than intuition expects. Caffeine and theophylline differ by a single methyl group and score **0.46**. Paracetamol and phenacetin differ by an ethyl and score 0.53.

If one methyl group costs you half the score, then 0.5 on ECFP4 is a *strong* similarity, not a middling one. The reason is arithmetic: adding one methyl creates several new environments and destroys several old ones, and with only two dozen bits set to begin with, a handful of changes moves the fraction a long way.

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

Follow the caffeine and theophylline row across: 0.46 on ECFP4, 0.33 on ECFP6, 0.91 on RDKit paths, 0.96 on MACCS. The same two molecules, the same chemistry, and the number almost triples depending on which fingerprint you chose.

MACCS scores highest because it asks coarse questions that both molecules answer yes to. ECFP6 scores lowest because it demands that larger neighbourhoods match exactly, and a methyl group spoils several of them.

So a threshold like "0.7 means similar", repeated in a hundred papers, means nothing unless the fingerprint and the metric are stated beside it.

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

Four distributions, four different answers to the question "what counts as similar in this library?"

A typical unrelated pair here scores 0.21 on ECFP4 and 0.16 on ECFP6, but much higher on MACCS. So the familiar threshold of 0.5 would select a large slice of this library under MACCS and almost nothing under ECFP6. Same compounds, same question, opposite outcome.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'Calibrate the threshold on your own library')
import numpy as np
xs = np.linspace(0, 100, 220)
for shift, colour, name in [(26, cs.OCEAN, "ECFP4"), (52, cs.CORAL, "MACCS")]:
    ys = 34 * np.exp(-0.5 * ((xs - shift) / 11) ** 2)
    ax.fill_between(xs, 32, 32 + ys, color=cs.TINT[colour], zorder=2)
    ax.plot(xs, 32 + ys, color=colour, lw=2, zorder=3)
    ax.plot([shift + 24] * 2, [32, 74], color=colour, ls="--", lw=1.6, zorder=4)
    ax.text(shift + 24, 77, f"{name}: 99th percentile", ha="center", fontsize=9, color=colour)
ax.plot([0, 100], [32, 32], color="#b7c0c5", lw=1.5)
cs.detail(ax, 50, 28, "similarity between random pairs of your own compounds", wrap=60, fontsize=9.5)
cs._used(ax, 24, 84)
cs.finish(fig, ax, "Figure 11.5  A defensible cut-off sits far out in the tail of your own library's distribution.")
```

The 99th percentile of the random-pair distribution is a principled place to start, and here it lands between 0.60 and 0.89 depending on which fingerprint you chose. Pick a cut-off that your own library says is unusual, not one from somebody else's paper.

## The similar-property principle, and where it fails

Everything in this chapter rests on one empirical observation: molecules with similar structures tend to have similar properties.

"Tend to" is doing a great deal of work in that sentence. The exceptions are pairs that look nearly identical and behave completely differently, and they have a name: **activity cliffs** {cite:p}`maggiora2006`.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'An activity cliff')
cs.molecule(ax, 20, 64, "O=C(NCc1ccccc1)c1ccccc1", w=26, h=26, label="potent")
cs.molecule(ax, 60, 64, "O=C(NCc1ccccc1)c1ccc(F)cc1", w=26, h=26, highlight="[F]", label="ten times weaker")
ax.text(40, 64, "≈", ha="center", va="center", fontsize=20, color=cs.INK)
cs.detail(ax, 40, 48, "Tanimoto 0.74", colour=cs.INK, wrap=20, fontsize=10)
cs.icon(ax, 88, 64, "warning", size=7, colour=cs.CORAL, label="the model will get this pair wrong")
cs.finish(fig, ax, 'Figure 11.6  One atom apart by fingerprint, far apart in the assay.')
```

They are the hardest cases for a model and the most informative ones for a chemist, which is an awkward combination.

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

The cloud slopes the right way, but only just. The correlation between similarity and activity difference is about −0.15, which is the similar-property principle at its honest strength: a tendency, not a rule.

The top-right corner is the problem. Those points are pairs that are structurally close and far apart in activity, and no model trained on the trend will predict them. They are also, frequently, exactly the pairs a project most needs to understand, because a cliff marks the place where structure starts to matter.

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
