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

A library is a list; chemical space is a metaphor. Turning the first into something resembling the second — a map you can point at, a set of clusters you can name, a diverse subset you can afford to test — is one of the most useful things cheminformatics does, and one of the easiest to do badly. Every step involves a choice that changes the answer: which fingerprint, which distance, which cut-off, which projection. A map drawn with different choices looks different, and neither map is the truth.

This chapter clusters a library three ways, picks a diverse subset and shows what that buys, then projects the same data with PCA, t-SNE and UMAP side by side so that you can see exactly what each one preserves and what it invents. It ends with an interactive map, which is the form in which these results are actually used.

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

To see whether a clustering method works you need data whose groups you already know. The library below is enumerated from four deliberately different chemical series, so there is a right answer to compare against — and, as always, it is synthetic.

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

**Butina clustering** works directly on fingerprint distances: it finds the compound with the most neighbours within a cut-off, makes that a cluster, removes its members, and repeats — the Taylor–Butina algorithm, still the workhorse of library analysis {cite:p}`lopezperez2025`. It needs no number of clusters, only a distance threshold — which, as Chapter 11 argued, should come from the library's own similarity distribution.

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

The cut-off is the whole method. At 0.20 almost every compound is its own cluster; at 0.65 half the library has merged into one group of thirty. The **adjusted Rand index** compares a clustering with the known grouping, scoring 1 for a perfect match and 0 for chance, and here it peaks at a cut-off of 0.50 — which is also the value the library's own similarity distribution suggests, since a mean pairwise Tanimoto of 0.25 puts related pairs above roughly 0.5. The peak is 0.53, not 0.9, because each of our series contains eighteen very different amines, so a series is genuinely several clusters. In real work you have no answer key at all, which is exactly why the cut-off deserves to be chosen from the similarity distribution rather than from habit.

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

Three methods, three different partitions of the same molecules — and none of them is wrong, because each answers a different question. Butina on fingerprints groups by shared substructure and recovers the synthetic series far better than anything else here (ARI 0.53). k-means on descriptors groups by physical properties, and scores almost nothing against the series (0.05) because it will happily put a benzamide and a sulfonamide together when they are the same size and polarity. Hierarchical clustering on the same descriptors does no better than chance against the series (−0.03). Scaffolds group by ring system alone, and because our amines bring rings of their own there are 43 scaffolds for 72 compounds. Choose the method that matches the decision you are about to make: analogue series for medicinal chemistry, property clusters for formulation or ADMET, scaffolds for novelty claims.

```{admonition} ⚠️ Silhouette scores do not validate chemistry
:class: warning
Look at the last column. The Butina partition — the one that actually recovers the chemistry — scores −0.11, while the two descriptor partitions that recover almost nothing score 0.24 and 0.26. A silhouette score measures how tight and separated clusters are *in the space you measure it in*, and here that space is eight correlated descriptors, not the fingerprint space Butina worked in. It is a geometry check, not a chemistry check, and it will happily endorse a partition no chemist recognises.
```

## Picking a diverse subset

Suppose you can test twelve compounds. Picking at random gives a sample of the library's bulk; **MaxMin** picking instead chooses compounds that are as far as possible from the ones already chosen, which covers the edges {cite:p}`schmuker2004`.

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

The gain is real but modest, and it shows up where it matters. Averaged over 200 draws, random selection leaves some compound 0.70 in Tanimoto distance from everything picked; MaxMin brings that worst case down to 0.58, and its twelve compounds are slightly less similar to each other (0.22 against 0.25). Mean coverage barely moves, 0.367 against 0.395 — so if you quote only the mean, MaxMin looks like it does nothing. The worst case is the number to report, because it is the compound your screen will know least about. Random selection is not useless either, and it has one advantage worth remembering: a MaxMin set is biased towards the odd corners of a library, which are sometimes odd for good reasons.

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

A map takes points in a 2048-dimensional fingerprint space, or an 8-dimensional descriptor space, and draws them on a page. Something must be lost. What differs between the methods is *what*.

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

There is the number that should accompany every chemical-space map and never does: how well the distances on the page track the distances in the real space. PCA, which optimises exactly this, scores highest at 0.85; t-SNE reaches 0.76 and UMAP 0.63, because neither was trying to preserve distance in the first place. A beautiful t-SNE plot with well-separated islands is a picture of local neighbourhoods, and reading "these two groups are far apart, so they are very different" off it is a mistake.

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
