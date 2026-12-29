---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Learning on Molecular Graphs: Concepts and Mechanics

```{admonition} 🟣 Research level · builds on Modules 2–4
:class: track-3
Everything here runs in NumPy. No deep-learning framework is needed to understand what a graph neural network does — and understanding it is the point of this chapter.
```

Every model so far has been fed a fixed list of numbers: descriptors chosen by a chemist, or fingerprint bits produced by a fixed algorithm. Somebody decided in advance what about the molecule was worth counting.

A graph neural network removes that step. It takes the molecular graph itself — atoms, bonds, and a few properties of each — and *learns* what to compute from it, adjusting the featurisation to the property being predicted.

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
fig, ax = cs.scheme(9.6, 4.2, 'Two ways to turn a molecule into numbers')
cs.molecule(ax, 16, 66, "CC(=O)Nc1ccc(O)cc1", w=26, h=24, label="the molecule")
cs.arrow(ax, (31, 72), (41, 84), colour=cs.OCEAN)
cs.arrow(ax, (31, 60), (41, 48), colour=cs.CORAL)
cs.box(ax, 64, 84, "fixed recipe: descriptors or fingerprint bits, decided before any data", w=46, h=14, colour=cs.OCEAN, wrap=44, fontsize=9.5, bold=True)
cs.box(ax, 64, 48, "learned recipe: weights adjusted against the property you measured", w=46, h=14, colour=cs.CORAL, wrap=44, fontsize=9.5, bold=True)
cs.detail(ax, 64, 70, "the same numbers whatever you are predicting", colour=cs.OCEAN, wrap=52, fontsize=9)
cs.detail(ax, 64, 34, "different numbers for solubility and for toxicity", colour=cs.CORAL, wrap=52, fontsize=9)
cs.tip(ax, 50, 14, "Learned does not mean better. It means the choice has moved from you to the data.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 17.1  A graph network moves the featurisation inside the model.')
```

That is a genuinely different idea, and it deserves to be understood mechanically rather than accepted as magic. This chapter builds the machinery by hand: atom and bond features, message passing in a dozen lines of NumPy, the readout that turns atom vectors into a molecule vector.

Then it does the more useful thing and shows the limits — the molecules a message-passing network provably cannot tell apart, and the chemistry a graph does not contain at all.

```{code-cell} ipython3
from collections import Counter
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import IPythonConsole
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
rng = np.random.default_rng(11)
```

## Message passing in plain terms

Think of each atom as holding a short description of itself: *I am a carbon, aromatic, two heavy neighbours, no charge.*

One round of message passing has three steps.

1. Every atom **sends** its description along each of its bonds.
2. Every atom **collects** the descriptions arriving from its neighbours.
3. Every atom **updates** its own description to account for what arrived.

After one round an atom knows about its immediate neighbours. After two, about their neighbours. After three, about everything within three bonds.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'How far an atom can see, round by round')
import numpy as np
centres = [22, 50, 78]
nodes = [(0, 0, 0), (-9, 0, 1), (9, 0, 1), (-16, 7, 2), (16, 7, 2), (-16, -7, 3), (16, -7, 3)]
edges = [(0, 1), (0, 2), (1, 3), (1, 5), (2, 4), (2, 6)]
for k, cx in enumerate(centres):
    cs.box(ax, cx, 83, f"after {k + 1} round{'s' if k else ''}", w=24, h=10, colour=cs.PALETTE[k], fontsize=10, bold=True)
    for i, j in edges:
        ax.plot([cx + nodes[i][0] * 0.55, cx + nodes[j][0] * 0.55],
                [62 + nodes[i][1] * 1.3, 62 + nodes[j][1] * 1.3], color="#9aa7ad", lw=1.2, zorder=2)
    for nx, ny, depth in nodes:
        lit = depth <= k + 1
        ax.scatter([cx + nx * 0.55], [62 + ny * 1.3], s=150 if depth == 0 else (95 if lit else 60),
                   color=cs.PALETTE[k] if lit else "#d6dde1",
                   edgecolors=cs.INK if depth == 0 else "white", lw=1.4 if depth == 0 else 1.2, zorder=4)
    cs.detail(ax, cx, 44, ["its neighbours", "their neighbours too", "everything three bonds away"][k], colour=cs.PALETTE[k], wrap=24, fontsize=9.5)
cs.tip(ax, 50, 22, "Depth is a chemical choice: three rounds is roughly the reach of a Morgan radius-3 fingerprint.", w=92, wrap=84)
cs.finish(fig, ax, "Figure 17.2  Each round widens the neighbourhood an atom's vector summarises.")
```

If that sounds like the Morgan algorithm from Chapter 11, it is — they are the same procedure. The difference is what happens to the collected information. Morgan **hashes** it into a bit. A network **multiplies** it by a weight matrix that training adjusts, so it can learn to emphasise the parts of the neighbourhood that matter for this property and ignore the rest.

```{code-cell} ipython3
molecule = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")      # paracetamol
for atom in molecule.GetAtoms():
    atom.SetAtomMapNum(atom.GetIdx())
print("atom indices shown on the structure; "
      f"{molecule.GetNumAtoms()} heavy atoms, {molecule.GetNumBonds()} bonds")
molecule
```

```{code-cell} ipython3
molecule = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")
adjacency = Chem.GetAdjacencyMatrix(molecule).astype(float)
print("neighbours of each atom (adjacency matrix):")
print(pd.DataFrame(adjacency.astype(int),
                   index=[f"{a.GetSymbol()}{a.GetIdx()}" for a in molecule.GetAtoms()],
                   columns=[a.GetIdx() for a in molecule.GetAtoms()]).to_string())
```

## Atom and bond features a graph model consumes

Before any learning, each atom becomes a vector of numbers. What goes in is the same kind of decision as choosing descriptors, and just as consequential: **a graph network cannot learn from information you did not give it.**

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, "What one atom's vector is made of")
cs.box(ax, 50, 80, "one atom \u2192 a row of 30 numbers", w=66, h=11, colour=cs.PLUM, fontsize=10.5, bold=True)
for x, name, body, colour in [(14, "element", "C N O F S Cl Br I P", cs.OCEAN),
                              (38, "degree", "1 2 3 4 heavy neighbours", cs.SAGE),
                              (62, "charge and H count", "-1 0 +1; 0-3 hydrogens", cs.CORAL),
                              (86, "hybridisation, aromatic, in a ring", "sp sp2 sp3 + two flags", cs.PLUM)]:
    cs.box(ax, x, 62, name, w=21, h=14, colour=colour, wrap=20, fontsize=9.5, bold=True)
    cs.detail(ax, x, 46, body, colour=colour, wrap=22, fontsize=9)
cs.tip(ax, 50, 22, "Not in there: 3D shape, stereochemistry, protonation state, anything about the whole molecule.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 17.3  The atom feature vector, and what it leaves out.')
```


```{code-cell} ipython3
ELEMENTS = ["C", "N", "O", "F", "S", "Cl", "Br", "I", "P"]
HYBRIDISATIONS = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
                  Chem.HybridizationType.SP3]

def one_hot(value, choices):
    """One-hot encoding with a final 'anything else' slot."""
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

def bond_features(bond):
    return np.array(
        one_hot(bond.GetBondType(), [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
                                     Chem.BondType.TRIPLE, Chem.BondType.AROMATIC])
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())])

H0 = np.vstack([atom_features(a) for a in molecule.GetAtoms()])
print(f"atom feature matrix: {H0.shape[0]} atoms x {H0.shape[1]} features")
print("first three atoms:")
print(pd.DataFrame(H0[:3].astype(int)).to_string(header=False))
print(f"bond feature length: {len(bond_features(molecule.GetBondWithIdx(0)))}")
```

Notice what is *not* in there: no element of the molecule as a whole, no 3D coordinates, no stereochemistry, no charges beyond the formal ones. Each of those omissions has consequences, and the last section of this chapter is about them.

## A message-passing step, written out

```{code-cell} ipython3
def message_passing(H, A, W_self, W_neighbour, bias):
    """One round: combine each atom's own state with the sum of its neighbours' states."""
    messages = A @ H                              # sum over neighbours
    updated = H @ W_self + messages @ W_neighbour + bias
    return np.maximum(updated, 0.0)               # ReLU

width = 16
layers = []
dimension_in = H0.shape[1]
for _ in range(3):
    layers.append((rng.normal(scale=0.3, size=(dimension_in, width)),
                   rng.normal(scale=0.3, size=(dimension_in, width)),
                   np.zeros(width)))
    dimension_in = width

H = H0
states = [H0]
for W_self, W_neighbour, bias in layers:
    H = message_passing(H, adjacency, W_self, W_neighbour, bias)
    states.append(H)

for round_number, state in enumerate(states):
    distinct = len({tuple(np.round(row, 6)) for row in state})
    print(f"after {round_number} rounds: {distinct} distinguishable atoms "
          f"of {state.shape[0]}, vector width {state.shape[1]}")
symmetry_classes = len(set(Chem.CanonicalRankAtoms(molecule, breakTies=False)))
print(f"topologically distinct atoms in this molecule: {symmetry_classes}")
```

The weights here are random — nothing has been trained — and yet each round makes more atoms distinguishable, because each round mixes in information from one bond further away. Then it stops, at nine of eleven, which is exactly the number of topologically distinct atoms in paracetamol: the two pairs it still cannot separate are the symmetry-equivalent CH positions of the ring, and they *should* be indistinguishable. Saturation at the symmetry classes is the correct behaviour, and it is also the ceiling. Training changes *which* distinctions the network makes sharp and which it blurs; it cannot create distinctions the graph does not contain.

```{code-cell} ipython3
def readout(H, how="sum"):
    """Turn a set of atom vectors into one molecule vector."""
    return H.sum(axis=0) if how == "sum" else H.mean(axis=0)

def embed(smiles, layers, how="sum"):
    mol = Chem.MolFromSmiles(smiles)
    A = Chem.GetAdjacencyMatrix(mol).astype(float)
    H = np.vstack([atom_features(a) for a in mol.GetAtoms()])
    for W_self, W_neighbour, bias in layers:
        H = message_passing(H, A, W_self, W_neighbour, bias)
    return readout(H, how)

family = {"paracetamol": "CC(=O)Nc1ccc(O)cc1",
          "phenacetin": "CCOc1ccc(NC(C)=O)cc1",
          "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
          "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}
vectors = {name: embed(smiles, layers) for name, smiles in family.items()}
similarity = pd.DataFrame(
    {a: {b: float(np.dot(vectors[a], vectors[b]) /
                  (np.linalg.norm(vectors[a]) * np.linalg.norm(vectors[b])))
         for b in family} for a in family})
print("cosine similarity between untrained graph embeddings:")
print(similarity.round(3).to_string())
```

Paracetamol and phenacetin — an acetamidophenol and its ethyl ether — come out as the most similar pair at 0.994, which is chemically right and was obtained with random weights. Be suspicious rather than impressed. Every value in that table is between 0.89 and 0.99, so the ranking rests on the third decimal place: an untrained network's embedding mostly reflects size and composition, and a similarity table that looks sensible is not evidence that anything was learned. Compare it with the Tanimoto values of Chapter 11, which spread across the whole range.

```{admonition} ⚠️ This is the mechanism, not a working model
:class: warning
A real graph network is trained: the weights above would be adjusted by gradient descent against measured labels, bond features would enter the messages, and the readout would feed a small network that predicts the property. In PyTorch Geometric or DGL that is thirty lines. The point of writing it in NumPy is that nothing here is hidden, so when a trained model behaves strangely you know exactly which part to interrogate.
```

```python
# What the same thing looks like with a framework (not executed here).
import torch
from torch_geometric.nn import GCNConv, global_add_pool

class SmallGNN(torch.nn.Module):
    def __init__(self, in_features, width=64):
        super().__init__()
        self.conv1 = GCNConv(in_features, width)
        self.conv2 = GCNConv(width, width)
        self.head = torch.nn.Linear(width, 1)

    def forward(self, data):
        h = self.conv1(data.x, data.edge_index).relu()
        h = self.conv2(h, data.edge_index).relu()
        return self.head(global_add_pool(h, data.batch))
```

## Pretraining, transfer and molecular language models

Labelled chemistry is scarce; unlabelled chemistry is not. Pretraining exploits that asymmetry: train a model on a task for which labels are free — predict a masked atom, reconstruct a corrupted graph, predict one half of a molecule from the other — on millions of structures, then fine-tune the result on the few hundred compounds you actually measured.

The same idea produced molecular language models. Treat a SMILES string as text, train a transformer to fill in masked tokens across a large corpus, and the resulting representation can be fine-tuned for property prediction. Chemical language models have become capable enough to generate plausible new molecules as well as to predict properties {cite:p}`ozcelik2024`. For property prediction specifically, the published comparisons are less one-sided than the enthusiasm suggests: across eleven public datasets, descriptor-based models matched or beat graph-based ones on average, at a fraction of the computational cost {cite:p}`jiang2021`. Chapter 18 looks at that evidence properly, because it decides whether any of this belongs in your workflow.

```{code-cell} ipython3
# Why "predict the masked atom" is a learnable task at all: structure is highly redundant.
corpus = ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1", "CC(=O)Oc1ccccc1C(=O)O",
          "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
          "COc1ccc2cc(ccc2c1)C(C)C(=O)O", "CN1CCC[C@H]1c1cccnc1"]
neighbourhood_to_element = {}
for smiles in corpus:
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        context = (atom.GetTotalDegree(), atom.GetIsAromatic(), atom.GetTotalNumHs(),
                   tuple(sorted(n.GetSymbol() for n in atom.GetNeighbors())))
        neighbourhood_to_element.setdefault(context, Counter())[atom.GetSymbol()] += 1

decided = sum(1 for counts in neighbourhood_to_element.values() if len(counts) == 1)
print(f"{len(neighbourhood_to_element)} distinct local contexts in {len(corpus)} molecules; "
      f"{decided} of them determine the masked atom's element uniquely")
ambiguous = {k: dict(v) for k, v in neighbourhood_to_element.items() if len(v) > 1}
for context, counts in list(ambiguous.items())[:3]:
    print(f"  ambiguous: degree {context[0]}, aromatic {context[1]}, "
          f"{context[3]} -> {counts}")
```

A masked atom is usually determined by its surroundings, which is exactly why self-supervised pretraining works: the model is forced to learn the local grammar of chemistry before it ever sees a label. The cases where it is *not* determined are the interesting ones, and they are where a pretrained model's uncertainty is informative.

## What a graph model can and cannot see

Message passing has a precise theoretical limit. It is no more discriminating than the **Weisfeiler–Leman colour-refinement test**, an old graph-theory procedure that does exactly what message passing does with the labels instead of the numbers.

If two graphs end up with the same WL colouring, no amount of training, width or depth will let a standard message-passing network tell them apart. For molecules that is not an abstraction.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Two substances a message-passing network cannot separate')
cs.molecule(ax, 26, 66, "C1CCCCC1", w=30, h=28, label="cyclohexane: one ring of six")
cs.molecule(ax, 74, 66, "C1CC1.C1CC1", w=34, h=28, label="two cyclopropanes: two rings of three")
cs.box(ax, 50, 34, "every carbon has exactly two carbon neighbours, each with two carbon neighbours, for ever", w=80, h=13, colour=cs.CORAL, wrap=72, fontsize=9.5, bold=True)
cs.tip(ax, 50, 14, "Colour refinement never separates them, so neither does the network \u2014 yet a Morgan fingerprint does.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 17.4  The Weisfeiler–Leman ceiling, in chemistry a chemist would never confuse.')
```


```{code-cell} ipython3
def weisfeiler_leman(smiles, rounds=5):
    """Colour refinement: exactly what message passing can distinguish."""
    mol = Chem.MolFromSmiles(smiles)
    # Initial colours use the same information as atom_features above.
    colours = [f"{a.GetSymbol()}{a.GetTotalNumHs()}{a.GetFormalCharge()}{int(a.GetIsAromatic())}"
               for a in mol.GetAtoms()]
    for _ in range(rounds):
        colours = [hashlib.md5(
            (colours[atom.GetIdx()] + "|" +
             ",".join(sorted(colours[n.GetIdx()] for n in atom.GetNeighbors()))).encode()
        ).hexdigest()[:8] for atom in mol.GetAtoms()]
    return Counter(colours)

pair = {"cyclohexane": "C1CCCCC1", "two cyclopropanes": "C1CC1.C1CC1"}
for name, smiles in pair.items():
    mol = Chem.MolFromSmiles(smiles)
    print(f"{name:<18} {mol.GetNumAtoms()} carbons, colouring {dict(weisfeiler_leman(smiles))}")
print("\nidentical colourings:",
      weisfeiler_leman(pair["cyclohexane"]) == weisfeiler_leman(pair["two cyclopropanes"]))
print("identical sum-readout embeddings:",
      np.allclose(embed(pair["cyclohexane"], layers), embed(pair["two cyclopropanes"], layers)))
```

```{code-cell} ipython3
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in pair.values()],
                     legends=list(pair), molsPerRow=2, subImgSize=(260, 200))
```

Six carbons in a ring, or six carbons in two rings: every atom has exactly two carbon neighbours, each of which has two carbon neighbours, for ever. Colour refinement never separates them, so neither does the network. Chemically they are entirely different substances, and this is the standard example of why plain message passing is not enough — practical architectures add ring membership, substructure counts or distance information precisely to break such ties.

```{code-cell} ipython3
generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
counts = {name: generator.GetCountFingerprint(Chem.MolFromSmiles(smiles)).GetNonzeroElements()
          for name, smiles in pair.items()}
print("Morgan count fingerprints identical:",
      counts["cyclohexane"] == counts["two cyclopropanes"])
print("cyclohexane bits      :", counts["cyclohexane"])
print("two cyclopropanes bits:", counts["two cyclopropanes"])
```

And here is a satisfying twist. RDKit's Morgan fingerprint, the "dumb" fixed featuriser from Chapter 11, *does* separate them. It hashes the whole environment subgraph rather than a multiset of neighbour colours, so it notices that the ring closes at different distances. The learned representation is not uniformly more powerful than the hand-made one; it is differently powerful, which is an argument for giving a graph model fingerprint or descriptor features alongside the graph rather than instead of it.

```{code-cell} ipython3
invisible = {
    "cis/trans isomers": ("C/C=C/C", "C/C=C\\C"),
    "enantiomers": ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),
    "tautomers in equilibrium": ("O=c1cc[nH]cc1", "Oc1ccncc1"),
}
for label, (a, b) in invisible.items():
    same_graph = (weisfeiler_leman(a) == weisfeiler_leman(b))
    print(f"{label:<26} same WL colouring: {str(same_graph):<5} "
          f"same InChIKey: {Chem.MolToInchiKey(Chem.MolFromSmiles(a)) == Chem.MolToInchiKey(Chem.MolFromSmiles(b))}")
```

Read the two columns together, because they fail in opposite directions.

**Stereochemistry is invisible to a plain graph.** Cis- and trans-but-2-ene give identical colourings. So do the two enantiomers of alanine, although InChI knows they are different compounds with different biology.

**Tautomers are the opposite problem.** The two forms of 4-hydroxypyridine have *different* colourings, so a graph model treats them as two substances and may predict two different values — while standard InChI merges them into one key, because in solution they are one substance.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'The graph is not the molecule')
cs.box(ax, 27, 81, "different compounds, one graph", w=44, h=11, colour=cs.CORAL, wrap=40, fontsize=10, bold=True)
cs.box(ax, 75, 81, "one substance, two graphs", w=44, h=11, colour=cs.OCEAN, wrap=40, fontsize=10, bold=True)
cs.molecule(ax, 14, 58, "C/C=C/C", w=22, h=20, label="cis")
cs.molecule(ax, 40, 58, "C/C=C\\C", w=22, h=20, label="trans")
cs.molecule(ax, 62, 58, "O=c1cc[nH]cc1", w=24, h=20, label="keto")
cs.molecule(ax, 88, 58, "Oc1ccncc1", w=24, h=20, label="enol")
cs.detail(ax, 27, 32, "the model cannot tell them apart; biology can", colour=cs.CORAL, wrap=40, fontsize=9.5)
cs.detail(ax, 75, 32, "the model treats one compound as two", colour=cs.OCEAN, wrap=40, fontsize=9.5)
cs.tip(ax, 50, 14, "Write down what your property depends on, then check whether it survives into the graph.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 17.5  A graph model inherits every representation decision of Module 1, silently.')
```

A graph model inherits those decisions whether or not you made them deliberately.

```{admonition} ⚗️ Chemistry note
:class: chem-note
None of this makes graph models bad. It makes them *specific*: they model a labelled graph, and a labelled graph is not a molecule. Before using one, write down what your property actually depends on — conformation, protonation state, crystal form, stereochemistry — and check whether any of it survives into the representation. If it does not, no architecture will recover it.
```

```{admonition} Summary
:class: tip
- Message passing is the Morgan algorithm with learned weights: each round spreads information one bond further, and the readout pools atom vectors into a molecule vector.
- Atom and bond features are a modelling choice, not a technicality; a network cannot learn from what you did not encode.
- Three lines of NumPy are enough to reproduce the mechanism, which is the right level of understanding before using a framework.
- Pretraining exploits unlabelled structures because local chemical context is highly redundant; it tends to help most when labels are scarce.
- Message passing cannot exceed the Weisfeiler–Leman test: cyclohexane and two cyclopropanes are indistinguishable to it, while a Morgan fingerprint separates them.
- Stereochemistry, conformation, protonation and tautomerism are absent from a plain molecular graph, and no training recovers them.
```

## Exercises

**★ 1.** Add formal charge and ring size to `atom_features` and recount how many atoms are distinguishable after one, two and three rounds on paracetamol.

**★ 2.** Replace the sum readout with a mean and recompute the four-molecule similarity table. Explain which comparisons change and why size is involved.

**★★ 3.** Write a version of `message_passing` that includes bond features in the message (multiply each neighbour's state by a weight matrix chosen by bond type). Show a pair of molecules whose embeddings differ only once bonds are included.

**★★ 4.** Find a second pair of molecules with identical Weisfeiler–Leman colourings, and check whether Morgan fingerprints separate them. Hint: regular graphs with the same degree sequence are the place to look.

**★★★ 5.** Implement colour refinement that includes bond orders in the neighbour multiset, and determine whether it separates the cyclohexane pair. Explain your result in terms of what information refinement propagates.

**★★★ 6.** Take the untrained embedding of 200 compounds from the solubility dataset and fit a ridge regression on it. Compare with ridge on descriptors from Chapter 14. Random features sometimes work surprisingly well — report what you find and what it implies about attributing a graph model's performance to "learned representations".

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Now that the mechanism is clear, Chapter 18 asks the practical question: on datasets the size of the ones you have, does any of this beat a random forest on fingerprints? The published answer is less flattering to deep learning than the press release suggests, and the reasons are instructive.
```
