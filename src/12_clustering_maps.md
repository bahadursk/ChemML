---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Clustering, Diversity Selection and Maps of Chemical Space

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 9 and 11. The pictures in this chapter are the ones most often over-read.
```

A library is a list. "Chemical space" is a metaphor.

Turning the first into something like the second — a map you can point at, clusters you can name, a diverse subset you can afford to test — is one of the most useful things cheminformatics does. It is also one of the easiest to do badly, because every step involves a choice, and every choice changes the answer.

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
fig, ax = cs.scheme(9.6, 4.4, 'Four choices, and each one changes the picture')
for k, (name, options, colour) in enumerate([("fingerprint", "ECFP4? MACCS? paths?", cs.OCEAN),
                                             ("distance", "Tanimoto? Euclidean?", cs.SAGE),
                                             ("cut-off", "0.35? 0.5? 0.65?", cs.PLUM),
                                             ("projection", "PCA? t-SNE? UMAP?", cs.CORAL)]):
    x = 14 + 24 * k
    cs.box(ax, x, 74, name, w=20, h=13, colour=colour, bold=True, fontsize=10.5)
    cs.detail(ax, x, 64, options, colour=colour, wrap=22, fontsize=9)
    if k < 3:
        cs.arrow(ax, (x + 10, 74), (x + 14, 74), width=1.6)
cs.tip(ax, 50, 34, "A map drawn with different choices looks different, and neither map is the truth.", w=84)
cs.finish(fig, ax, 'Figure 12.1  There is no single map of chemical space, only maps made with stated choices.')
```

This chapter clusters one library three ways, picks a diverse subset and measures what that buys, then projects the same data with PCA, t-SNE and UMAP side by side, so you can see what each preserves and what each invents. It ends with an interactive map, which is how these results are actually used.

```{code-cell} ipython3
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters import rdSimDivPickers
from rdkit.Chem.Draw import IPythonConsole
from rdkit import RDLogger
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from IPython.display import HTML
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import umap
import warnings

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
PALETTE = [OCEAN, CORAL, SAGE, PLUM, "#b08a3e", "#7b8a94", "#2f6f6b", "#a4466d"]
rng = np.random.default_rng(7)
```

## A library with structure in it

To find out whether a clustering method works, you need data whose groups you already know. Real screening data never comes with that, so we build it.

The library below is enumerated from four deliberately different chemical series, each made by coupling one core to the same eighteen amines. We know which series every compound belongs to, so there is a right answer to compare against. As always, the data are synthetic.

```{code-cell} ipython3
# Synthetic library: four series enumerated from building blocks, written for this example.
AMINES = ["NCc1ccccc1", "Nc1ccccc1", "NC1CCCCC1", "CN", "NCCc1ccccc1", "NCCO",
          "C1COCCN1", "NCC(F)(F)F", "NC1CCOCC1", "Nc1ccc(Cl)cc1", "NCc1ccncc1", "CCCCN",
          "NC(C)(C)C", "NCC1CC1", "NCCN(C)C", "C1CCNC1", "NCc1cccs1", "NCC(=O)OC"]
series = {
    "benzamides": ("OC(=O)c1ccccc1", AMINES),
    "pyridine amides": ("OC(=O)c1cccnc1", AMINES),
    "aliphatic amides": ("OC(=O)C1CCCCC1", AMINES),
    "sulfonamides": ("O=S(=O)(O)c1ccccc1", AMINES),
}
templates = {
    "benzamides": "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]",
    "pyridine amides": "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]",
    "aliphatic amides": "[C:1](=[O:2])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]>>[C:1](=[O:2])[N:3]",
    "sulfonamides": "[S:1](=[O:2])(=[O:4])[OX2H1].[N;!$(N=*);!$(N[C]=[O,S,N]):3]"
                    ">>[S:1](=[O:2])(=[O:4])[N:3]",
}

records = []
for label, (core, partners) in series.items():
    reaction = AllChem.ReactionFromSmarts(templates[label])
    for partner in partners:
        for product_set in reaction.RunReactants((Chem.MolFromSmiles(core),
                                                  Chem.MolFromSmiles(partner))):
            p = product_set[0]
            if Chem.SanitizeMol(p, catchErrors=True):
                continue
            records.append({"series": label, "smiles": Chem.MolToSmiles(p)})
lib = pd.DataFrame(records).drop_duplicates("smiles").reset_index(drop=True)
lib["mol"] = [Chem.MolFromSmiles(s) for s in lib.smiles]
lib["scaffold"] = [Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) for m in lib.mol]
print(lib.series.value_counts().to_string())
print(f"\n{len(lib)} compounds, {lib.scaffold.nunique()} Bemis-Murcko scaffolds")
```

```{code-cell} ipython3
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [generator.GetFingerprint(m) for m in lib.mol]
descriptors = pd.DataFrame(
    [{k: f(m) for k, f in {"MolWt": Descriptors.MolWt, "cLogP": Descriptors.MolLogP,
                           "TPSA": Descriptors.TPSA, "RotB": Descriptors.NumRotatableBonds,
                           "Rings": Descriptors.RingCount,
                           "fsp3": Descriptors.FractionCSP3,
                           "HBD": Descriptors.NumHDonors,
                           "HBA": Descriptors.NumHAcceptors}.items()} for m in lib.mol])
X = StandardScaler().fit_transform(descriptors)
similarity = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
print("mean Tanimoto similarity over all pairs:",
      round(float(similarity[np.triu_indices_from(similarity, 1)].mean()), 2))
```

## Three ways to cluster the same compounds

**Butina clustering** works straight from fingerprint distances. Find the compound with the most neighbours within a cut-off distance; call that compound and its neighbours a cluster; remove them; repeat with what is left. This is the Taylor–Butina algorithm, still the workhorse of library analysis {cite:p}`lopezperez2025`.

Its appeal is that you do not have to say how many clusters you want. Its catch is that you have to say how close is close, and as Chapter 11 argued, that number should come from your own library's similarity distribution.

```{code-cell} ipython3
def butina_clusters(fps, cutoff):
    dists = []
    for i in range(1, len(fps)):
        dists.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)
    labels = np.empty(len(fps), dtype=int)
    for k, cluster in enumerate(clusters):
        for idx in cluster:
            labels[idx] = k
    return labels

for cutoff in [0.2, 0.35, 0.5, 0.65]:
    labels = butina_clusters(fps, cutoff)
    print(f"distance cut-off {cutoff:.2f} -> {len(set(labels)):>3} clusters, "
          f"largest {pd.Series(labels).value_counts().iloc[0]:>2}, "
          f"agreement with the true series (ARI) {adjusted_rand_score(lib.series, labels):.2f}")
```

The cut-off is the whole method. At 0.20 almost every compound is alone in its own cluster: 71 clusters for 72 compounds. At 0.65 half the library has fused into a single group of thirty.

The **adjusted Rand index** in that last column compares a clustering with the grouping we know is true. It scores 1 for a perfect match and 0 for a result no better than shuffling labels at random. Here it peaks at a cut-off of 0.50, which is also what the library's own similarity distribution suggests: with a mean pairwise Tanimoto of 0.25, related pairs sit above about 0.5.

The peak is 0.53, not 0.9, and that is honest rather than disappointing. Each series contains eighteen very different amines, so one series genuinely is several clusters, and no method should merge them.

In real work there is no answer key. That is exactly why the cut-off deserves to come from the similarity distribution rather than from habit.

```{code-cell} ipython3
k = lib.series.nunique()
kmeans = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
hier = AgglomerativeClustering(n_clusters=k).fit_predict(X)
butina = butina_clusters(fps, 0.5)

comparison = pd.DataFrame({
    "method": ["Butina on ECFP4 (0.5)", f"k-means on descriptors (k={k})",
               f"hierarchical on descriptors (k={k})", "Bemis–Murcko scaffold"],
    "clusters": [len(set(butina)), k, k, lib.scaffold.nunique()],
    "ARI vs series": [adjusted_rand_score(lib.series, butina),
                      adjusted_rand_score(lib.series, kmeans),
                      adjusted_rand_score(lib.series, hier),
                      adjusted_rand_score(lib.series, lib.scaffold)],
    "silhouette (descriptor space)": [silhouette_score(X, butina) if len(set(butina)) > 1 else np.nan,
                                      silhouette_score(X, kmeans), silhouette_score(X, hier),
                                      np.nan],
})
comparison.set_index("method").round(2)
```

Three methods, three different partitions of the same seventy-two molecules. None of them is wrong, because each answers a different question.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.6, "The method decides what 'similar' means")
for k, (name, basis, uses, ari, colour) in enumerate([("Butina on fingerprints", "shared substructure", "analogue series for medicinal chemistry", "0.53", cs.OCEAN),
                                                      ("k-means on descriptors", "size and polarity", "formulation, ADMET grouping", "0.05", cs.SAGE),
                                                      ("scaffolds", "ring system only", "novelty claims, split design", "0.16", cs.PLUM)]):
    y = 80 - 26 * k
    cs.box(ax, 20, y, name, w=32, h=15, colour=colour, bold=True, wrap=30, fontsize=10)
    ax.text(39, y + 3, f"groups by {basis}", va="center", fontsize=9.5, color=colour)
    ax.text(39, y - 3.5, f"use it for: {uses}", va="center", fontsize=9.5, color=cs.INK)
    ax.text(94, y, ari, ha="right", va="center", fontsize=12, color=colour, fontweight="bold")
ax.text(94, 92, "agreement with\nthe known series", ha="right", fontsize=8.5, color="#7b8a94")
cs.finish(fig, ax, 'Figure 12.2  Pick the clustering that matches the decision you are about to make.')
```

Butina on fingerprints groups by shared substructure, and recovers the synthetic series far better than anything else here. k-means on descriptors groups by physical properties, and scores almost nothing against the series, because it will happily put a benzamide and a sulfonamide in one cluster when they are the same size and polarity. Hierarchical clustering on those same descriptors does no better than chance. Scaffolds group by ring system alone, and because our amines bring rings of their own, 72 compounds yield 43 scaffolds.

```{admonition} ⚠️ Silhouette scores do not validate chemistry
:class: warning
Look at the last column. The Butina partition — the one that actually recovers the chemistry — scores −0.11, while the two descriptor partitions that recover almost nothing score 0.24 and 0.26. A silhouette score measures how tight and separated clusters are *in the space you measure it in*, and here that space is eight correlated descriptors, not the fingerprint space Butina worked in. It is a geometry check, not a chemistry check, and it will happily endorse a partition no chemist recognises.
```

## Picking a diverse subset

Suppose you can test twelve compounds out of seventy-two.

Picking at random gives you a fair sample of the library's bulk, which means you mostly get compounds from wherever the library is crowded. **MaxMin** picking does the opposite: it repeatedly chooses the compound that is furthest from everything already chosen, so it reaches the edges {cite:p}`schmuker2004`.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Random picks the crowd; MaxMin picks the edges')
import numpy as np
rngx = np.random.default_rng(4)
pts = np.vstack([rngx.normal([30, 60], 9, (26, 2)), rngx.normal([58, 72], 6, (12, 2)), rngx.normal([50, 42], 7, (12, 2))])
for ax_x, title, chosen in [(0, "random", [2, 5, 9, 14, 20, 31]), (48, "MaxMin", [int(np.argmax(pts[:, 0])), int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 1])), int(np.argmin(pts[:, 1])), 44, 38])]:
    ax.scatter(pts[:, 0] * .42 + ax_x + 8, pts[:, 1] * .55 + 22, s=26, color="#c9d4da", zorder=2)
    ax.scatter(pts[chosen, 0] * .42 + ax_x + 8, pts[chosen, 1] * .55 + 22, s=80,
               color=cs.OCEAN if ax_x == 0 else cs.CORAL, edgecolors="white", zorder=4)
    ax.text(ax_x + 22, 84, title, ha="center", fontsize=11, color=cs.OCEAN if ax_x == 0 else cs.CORAL, fontweight="bold")
cs._used(ax, 18, 88)
cs.finish(fig, ax, 'Figure 12.3  Twelve picks from the same library, two strategies.')
```

Which is better depends on what you are buying: a sense of the typical compound, or coverage of everything the library contains.

```{code-cell} ipython3
n_pick = 12
picker = rdSimDivPickers.MaxMinPicker()
maxmin_idx = list(picker.LazyBitVectorPick(fps, len(fps), n_pick, seed=0xa11ce))
random_idx = list(rng.choice(len(fps), n_pick, replace=False))

def coverage(selection):
    """How well a selection represents the library: distance from each compound to its nearest pick."""
    nearest = similarity[:, selection].max(axis=1)
    return 1 - nearest                     # distance to the closest selected compound

def describe(name, sel):
    d, sel = coverage(sel), list(sel)
    within = similarity[np.ix_(sel, sel)][np.triu_indices(len(sel), 1)]
    return {"selection": name, "series covered": lib.series[sel].nunique(),
            "mean distance to nearest pick": d.mean(), "worst case": d.max(),
            "similarity within the picks": within.mean()}

rows = [describe("MaxMin", maxmin_idx), describe("one random draw", random_idx)]
repeats = pd.DataFrame([describe("random", rng.choice(len(fps), n_pick, replace=False))
                        for _ in range(200)]).mean(numeric_only=True)
rows.append({"selection": "200 random draws (mean)", **repeats.to_dict()})
pd.DataFrame(rows).set_index("selection").round(3)
```

The gain is real but modest, and it appears in one column rather than all of them.

The **mean** distance to the nearest pick barely moves: 0.367 for MaxMin against 0.395 for random. Quote only that and MaxMin looks pointless.

The **worst case** is where it shows. Averaged over 200 draws, random selection leaves some compound 0.70 away in Tanimoto distance from everything you picked — a compound your screen will tell you nothing about. MaxMin brings that down to 0.58.

So report the worst case, not the mean. And keep one caution in mind: a MaxMin set leans towards the odd corners of a library, and compounds are sometimes odd for good reasons.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True, sharey=True)
for ax, (name, sel) in zip(axes, [("random", random_idx), ("MaxMin", maxmin_idx)]):
    ax.hist(coverage(sel), bins=24, color=OCEAN if name == "random" else CORAL, alpha=0.85)
    ax.set(xlabel="distance to nearest selected compound", title=f"{name} selection")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("compounds")
fig.suptitle("How well twelve picks represent the library", fontweight="bold", color=PLUM)
plt.tight_layout()
plt.show()
```

## Three projections, one dataset

A map takes points living in 2048 dimensions and draws them on a flat page. Something must be lost; the only question is what.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Three projections keep three different things')
for k, (name, keeps, loses, colour) in enumerate([("PCA", "distances, as well as two axes can", "detail in every other direction", cs.OCEAN),
                                                  ("t-SNE", "who is near whom", "how far apart the groups are", cs.PLUM),
                                                  ("UMAP", "neighbourhoods, some global shape", "exact distances either way", cs.SAGE)]):
    y = 80 - 26 * k
    cs.box(ax, 15, y, name, w=20, h=15, colour=colour, bold=True, fontsize=11)
    cs.icon(ax, 32, y, "tick", size=3.4, colour=cs.SAGE)
    ax.text(36, y, keeps, va="center", fontsize=9.5, color=cs.INK)
    cs.icon(ax, 70, y, "cross", size=3.4, colour=cs.CORAL)
    ax.text(74, y, loses, va="center", fontsize=9.5, color=cs.INK)
cs.finish(fig, ax, 'Figure 12.4  Read a map for what its method preserves, and nothing else.')
```

The three panels below are the same seventy-two compounds every time.

```{code-cell} ipython3
fp_matrix = np.array([np.array(fp) for fp in fps], dtype=float)

pca = PCA(n_components=2, random_state=0)
coords_pca = pca.fit_transform(fp_matrix)
coords_tsne = TSNE(n_components=2, perplexity=12, init="pca",
                   random_state=0).fit_transform(fp_matrix)
distance_matrix = 1 - similarity          # Tanimoto distance, from the matrix computed earlier
with warnings.catch_warnings():
    # UMAP notes that inverse_transform is unavailable for a precomputed metric; we never use it.
    warnings.simplefilter("ignore", UserWarning)
    coords_umap = umap.UMAP(n_components=2, n_neighbors=12, min_dist=0.2,
                            metric="precomputed", random_state=0, n_jobs=1,
                            compatibility_layout=True).fit_transform(distance_matrix)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
titles = [f"PCA ({pca.explained_variance_ratio_.sum():.0%} of variance in 2D)",
          "t-SNE (perplexity 12)", "UMAP (n_neighbors 12, Tanimoto)"]
for ax, coords, title in zip(axes, [coords_pca, coords_tsne, coords_umap], titles):
    for colour, (name, group) in zip(PALETTE, lib.groupby("series")):
        idx = group.index
        ax.scatter(coords[idx, 0], coords[idx, 1], s=38, alpha=0.85, color=colour, label=name)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(frameon=False, fontsize=8.5, loc="best")
fig.suptitle("The same 72 compounds, three projections", fontweight="bold", color=PLUM)
plt.tight_layout()
plt.show()
```

All three pull the sulfonamides and the aliphatic amides apart from the rest, and all three leave the benzamides and the pyridine amides overlapping — which is chemically right, since those two series differ by a single ring nitrogen. That is where the agreement ends.

**PCA** is a rotation: the axes are linear combinations of the original features, distances are preserved as well as any two dimensions can preserve them, and the percentage of variance explained tells you honestly how much was lost. On sparse fingerprint data that percentage is usually small, which is itself informative.

**t-SNE** preserves *neighbourhoods*, not distances. Points near each other in the plot were near each other in the original space; the distance *between* two clusters on a t-SNE plot means nothing at all, and neither does the size of a cluster. Changing the perplexity changes the picture substantially.

**UMAP** also preserves neighbourhoods and claims to keep more of the global arrangement than t-SNE, so between-cluster distances are a little more meaningful — but only a little, and the result still depends strongly on `n_neighbors` and `min_dist`. A careful comparison of PCA, t-SNE, UMAP and generative topographic mapping on ChEMBL subsets found that none of them preserves neighbourhoods as faithfully as their pictures suggest {cite:p}`orlov2025`, and a recent survey of published chemical-space pipelines shows how little the field agrees on any of these choices {cite:p}`alshammari2026`.

```{code-cell} ipython3
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

original = squareform(distance_matrix)     # Tanimoto distance between every pair
rows = []
for name, coords in [("PCA", coords_pca), ("t-SNE", coords_tsne), ("UMAP", coords_umap)]:
    rho = spearmanr(original, pdist(coords)).statistic
    rows.append({"projection": name, "rank correlation with true distances": rho})
pd.DataFrame(rows).set_index("projection").round(2)
```

There is the number that should accompany every chemical-space map and almost never does: how well distance on the page tracks distance in the real space.

PCA scores 0.85, because preserving distance is exactly what it optimises. t-SNE reaches 0.76 and UMAP 0.63, because neither was trying to preserve distance at all.

So a beautiful t-SNE plot with well-separated islands is a picture of *local neighbourhoods*. Reading "these two groups are far apart on the page, so they must be very different" off it is a mistake, and a common one.

```{admonition} ⚗️ Chemistry note
:class: chem-note
"Chemical space" is not a space with a metric that everyone agrees on. Change the fingerprint and you change the geometry; change the projection and you change the picture. Two papers' maps of the same compounds can look entirely different without either being wrong. Report the fingerprint, the metric, the method and its parameters, or the map cannot be reproduced.
```

## A map you can actually use

A static map is for a paper. For doing work, you want to hover over a point and see what the compound is.

```{code-cell} ipython3
plot_data = pd.DataFrame({
    "UMAP 1": coords_umap[:, 0], "UMAP 2": coords_umap[:, 1],
    "series": lib.series, "SMILES": lib.smiles,
    "MW": descriptors.MolWt.round(1), "cLogP": descriptors.cLogP.round(2),
    "TPSA": descriptors.TPSA.round(1),
    "selected": ["MaxMin pick" if i in maxmin_idx else "not picked" for i in range(len(lib))],
})
fig = px.scatter(plot_data, x="UMAP 1", y="UMAP 2", color="series", symbol="selected",
                 hover_data=["SMILES", "MW", "cLogP", "TPSA"],
                 color_discrete_sequence=PALETTE, width=760, height=480,
                 title="Chemical space of the synthetic library (hover for structures)")
fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
fig.update_layout(plot_bgcolor="white", legend_title_text="")
fig.update_xaxes(showgrid=True, gridcolor="#eef2f4")
fig.update_yaxes(showgrid=True, gridcolor="#eef2f4")
HTML(fig.to_html(include_plotlyjs="cdn", full_html=False))
```

Hover over any point to see its SMILES and properties; the diamonds are the MaxMin picks, and you can see at a glance whether the selection covered the map or clustered in one corner. This is the form in which a chemical-space map earns its keep: as a way of asking "what is that outlier?" and getting an answer in one second rather than one minute.

```{admonition} Summary
:class: tip
- Butina clustering needs only a distance cut-off, and the cut-off decides everything; take it from your own library's similarity distribution.
- Fingerprint clustering groups by substructure, descriptor clustering by properties, scaffolds by ring system. Pick the one that matches the decision you are making.
- The adjusted Rand index compares a clustering against a known grouping; a silhouette score only measures geometry in the space you clustered in.
- MaxMin picking covers a library's edges; report the worst-case distance from any compound to the nearest pick, not just the mean.
- PCA preserves distances and tells you how much variance it kept. t-SNE and UMAP preserve neighbourhoods; distances and cluster sizes on those plots do not mean what they appear to.
- Check how well a projection's distances track the real ones, and report fingerprint, metric, method and parameters with any map.
```

## Exercises

**★ 1.** Run Butina clustering at five cut-offs between 0.1 and 0.7 and plot the number of clusters against the cut-off. Where is the curve steepest, and what does that tell you?

**★ 2.** Cluster the library with k-means for k from 2 to 10 and plot the silhouette score. Does the best score correspond to the number of series we built?

**★★ 3.** Pick 12 compounds with MaxMin, with random selection, and by taking one compound from each of the 12 largest Butina clusters. Compare the three on worst-case coverage distance and on the number of series represented.

**★★ 4.** Project the library with t-SNE at perplexities 5, 15 and 30, and with UMAP at `n_neighbors` 5, 15 and 30. Present the six plots as a grid and write a paragraph on how much the apparent structure depends on the parameter.

**★★★ 5.** Build a library with one deliberate outlier series of five compounds unlike everything else. Show where the outliers land in PCA, t-SNE and UMAP, and work out which method would have let you find them if you did not already know they were there.

**★★★ 6.** Take the distance-preservation measure from this chapter and compute it for each projection as a function of the number of compounds (50, 200, 1000 molecules from a library of your choice). Report how the fidelity of a two-dimensional map changes as a library grows, and what that implies for maps of million-compound collections.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Clusters are not only for pictures. In Chapter 19 the clusters computed here become the basis of a cluster split, which gives a far more honest estimate of a model's performance on new chemistry than a random split does — and in Chapter 21 the diversity selection becomes the step that decides which hits get followed up.
```
