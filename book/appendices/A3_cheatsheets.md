# RDKit and scikit-learn Cheat Sheets

Every call below appears somewhere in this book, in the chapter named in the last column, and was executed in the version of the libraries pinned in `requirements.txt` (RDKit 2026.09.3, scikit-learn 1.10, NumPy 2.5, pandas 3.0). Where an API has changed recently the replacement is noted, because the older form is still what most search results show.

## Reading and writing structures

| Task | Call | Chapter |
|---|---|---|
| SMILES to molecule | `Chem.MolFromSmiles(s)` — returns `None` on failure, never raises | 1 |
| Molecule to canonical SMILES | `Chem.MolToSmiles(m)` | 1 |
| Drop stereochemistry (deliberately) | `Chem.MolToSmiles(m, isomericSmiles=False)` | 2 |
| Make hydrogens explicit | `Chem.AddHs(m)` / `Chem.RemoveHs(m)` | 1, 6 |
| Molecular formula | `rdMolDescriptors.CalcMolFormula(m)` | 1 |
| Stereocentres with labels | `Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)` | 1 |
| Split a multi-component record | `Chem.GetMolFrags(m, asMols=True)` | 1, 4 |
| Adjacency / topological distance | `Chem.GetAdjacencyMatrix(m)` / `Chem.GetDistanceMatrix(m)` | 1, 17 |
| InChI and InChIKey | `Chem.MolToInchi(m)` / `Chem.MolToInchiKey(m)` | 2 |
| MOL block out and in | `Chem.MolToMolBlock(m)` / `Chem.MolFromMolBlock(text)` | 3 |
| Read an SD file | `Chem.SDMolSupplier(path)` — iterate, and check each item for `None` | 3 |
| Write an SD file with properties | `Chem.SDWriter(path)`, after `m.SetProp("name", value)` | 3 |
| Sanitise, catching the error instead of raising | `Chem.SanitizeMol(m, catchErrors=True)` — returns a `SanitizeFlags` value, `0` on success | 3, 25 |
| Silence the parser's own messages | `RDLogger.DisableLog("rdApp.*")` | 1 |

## Standardising a structure

| Task | Call | Chapter |
|---|---|---|
| The standard cleanup pipeline | `rdMolStandardize.Cleanup(m)` | 4 |
| Keep the largest fragment (strip salts) | `rdMolStandardize.LargestFragmentChooser().choose(m)` | 4 |
| Neutralise charges | `rdMolStandardize.Uncharger().uncharge(m)` | 4 |
| Canonical tautomer | `rdMolStandardize.TautomerEnumerator().Canonicalize(m)` | 4 |

## Descriptors and shape

| Task | Call | Chapter |
|---|---|---|
| Every descriptor at once, as a dict | `Descriptors.CalcMolDescriptors(m)` — about 210 values | 6, 9 |
| The list of descriptor names | `[name for name, _ in Descriptors.descList]` | 9 |
| Individual descriptors | `Descriptors.MolWt(m)`, `Descriptors.TPSA(m)`, `Descriptors.FractionCSP3(m)`, `Descriptors.NumRotatableBonds(m)` | 6 |
| Calculated logP | `Crippen.MolLogP(m)` (same value as `Descriptors.MolLogP`) | 6 |
| Drug-likeness score | `QED.qed(m)` | 10 |
| Synthetic accessibility | `sascorer.calculateScore(m)` after `sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))` | 10, 21 |
| Embed one 3D conformer | `AllChem.EmbedMolecule(mh, AllChem.ETKDGv3())` on a hydrogen-added copy | 6 |
| Embed many and optimise | `AllChem.EmbedMultipleConfs(mh, numConfs=n, params=...)`, then `AllChem.MMFFOptimizeMoleculeConfs(mh)` | 6 |
| Shape descriptors from a conformer | `rdMolDescriptors.CalcNPR1(mh)`, `CalcNPR2(mh)`, `CalcRadiusOfGyration(mh)` | 6 |
| 2D coordinates for drawing | `AllChem.Compute2DCoords(m)` | 3 |

## Substructures, patterns and reactions

| Task | Call | Chapter |
|---|---|---|
| Compile a SMARTS pattern | `Chem.MolFromSmarts(p)` — returns `None` on a bad pattern | 2 |
| Does it match? | `m.HasSubstructMatch(pattern)` | 2, 7 |
| Where does it match? | `m.GetSubstructMatches(pattern)` — tuples of atom indices | 7 |
| Replace a matched group | `AllChem.ReplaceSubstructs(m, pattern, replacement)` | 7 |
| Define a reaction | `AllChem.ReactionFromSmarts("[C:1](=[O:2])[OX2H1].[N:3]>>[C:1](=[O:2])[N:3]")` | 7, 9 |
| Run it | `rxn.RunReactants((reactant1, reactant2))` — a tuple of product tuples | 7 |
| Murcko scaffold | `MurckoScaffold.GetScaffoldForMol(m)` or `MurckoScaffold.MurckoScaffoldSmiles(mol=m)` | 12, 19 |
| PAINS / BRENK alerts | `FilterCatalog.FilterCatalog(FilterCatalog.FilterCatalogParams())` after `params.AddCatalog(...PAINS)` | 10 |
| Fragment a molecule at synthesisable bonds | `BRICS.BRICSDecompose(m)` | 25 |
| Reassemble fragments | `BRICS.BRICSBuild(fragment_mols, scrambleReagents=True, maxDepth=3)` — an iterator | 25 |

## Fingerprints and similarity

| Task | Call | Chapter |
|---|---|---|
| Morgan generator (the current API) | `gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)` | 11 |
| Bit vector | `gen.GetFingerprint(m)` | 11 |
| NumPy array of bits | `gen.GetFingerprintAsNumPy(m)` | 8, 17 |
| Counts rather than bits | `gen.GetCountFingerprint(m)` / `gen.GetSparseCountFingerprint(m).GetNonzeroElements()` | 24 |
| Which substructures set which bits | `ao = rdFingerprintGenerator.AdditionalOutput(); ao.AllocateBitInfoMap()` then `gen.GetFingerprint(m, additionalOutput=ao)` | 11 |
| MACCS keys | `MACCSkeys.GenMACCSKeys(m)` — 167 bits, fixed definitions | 11 |
| One similarity | `DataStructs.TanimotoSimilarity(fp1, fp2)` | 11 |
| One against many (much faster) | `DataStructs.BulkTanimotoSimilarity(fp, list_of_fps)` | 11 |
| Diverse subset | `rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(fps, len(fps), n)` | 12 |
| Cluster by similarity | `Butina.ClusterData(distances, n, cutoff, isDistData=True)` | 12 |

> **Deprecated forms you will still find online.** `AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)` is the old spelling of the generator above and now warns; `Chem.RDKFingerprint` is unrelated to Morgan and is a path-based fingerprint. Prefer the generator API: it is faster for repeated calls because the generator object is reused.

## Drawing

| Task | Call | Chapter |
|---|---|---|
| A grid of structures with captions | `Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(240, 200), legends=[...])` | 1 |
| Highlight a matched substructure | `Draw.MolsToGridImage(mols, highlightAtomLists=[m.GetSubstructMatch(p) for m in mols])` | 7 |
| Crisp structures in a notebook | `IPythonConsole.ipython_useSVG = True` | 1 |
| A reaction scheme | Draw the reactants and the product side by side with `Draw.MolsToGridImage([acid, amine, product], legends=["acid", "amine", "amide"])` | 7 |

## Modelling: the patterns this book uses

| Task | Call | Chapter |
|---|---|---|
| Scale then fit, as one object | `make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 25)))` | 13 |
| Hold out a test set | `train_test_split(X, y, test_size=0.2, random_state=42)` | 13 |
| Cross-validated score | `cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="neg_root_mean_squared_error")` | 13 |
| Out-of-fold predictions (for plots and probes) | `cross_val_predict(model, X, y, cv=folds)` | 20, 24 |
| Gradient boosting | `HistGradientBoostingRegressor(learning_rate=0.06, max_depth=6, min_samples_leaf=10, random_state=0)` | 15 |
| Random forest with per-tree spread | `np.stack([t.predict(X) for t in forest.estimators_])`, then `.mean(0)` and `.std(0)` | 16, 25 |
| Univariate feature selection | `SelectKBest(f_regression, k=20)` | 14 |
| Recursive elimination with CV | `RFECV(estimator, step=1, cv=folds, scoring=...)` | 14 |
| Permutation importance | `permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)` | 20 |
| Probability calibration | `CalibratedClassifierCV(base, method="isotonic", cv=5)` | 20 |
| Calibration curve | `calibration_curve(y_true, y_prob, n_bins=10)` | 20 |
| Dimensionality reduction | `PCA(n_components=2)`, `TruncatedSVD(n_components=64)` (sparse input), `TSNE(perplexity=30, init="pca")` | 12, 24 |
| Regression metric | `root_mean_squared_error(y_true, y_pred)` — replaces `mean_squared_error(..., squared=False)` | 13 |
| Classification metrics | `roc_auc_score`, `average_precision_score`, `matthews_corrcoef`, `brier_score_loss` | 20, 26 |

## Things that bite

| Symptom | Cause and fix | Chapter |
|---|---|---|
| `MolFromSmiles` returns `None` and nothing is printed | Parse failures are silent by design. Always check for `None` before using the result, and count the failures rather than dropping them quietly | 1, 8 |
| Two "identical" compounds do not match | Compare canonical SMILES or InChIKeys, never raw input strings; and decide deliberately whether stereochemistry counts | 2, 4 |
| A descriptor column is `inf` or enormous | Some descriptors (`Ipc` especially) grow exponentially with size. Filter on `np.isfinite(...).all(axis=0)` and log-transform columns whose maximum exceeds about 10⁶ | 9 |
| `ndarray.ptp()` raises `AttributeError` | Removed in NumPy 2; use `np.ptp(array)` | — |
| A fingerprint comparison is suspiciously fast or slow | `BulkTanimotoSimilarity` is one C++ call; a Python loop over `TanimotoSimilarity` is not | 11 |
| Results change between runs with the same seed | Set iteration order varies between processes. Sort any set before it reaches something order-sensitive, and seed the global `random` module as well as NumPy's generator | 25 |
| A model scores far better than the assay's reproducibility | Check for duplicate or near-duplicate compounds across the split before celebrating | 19, 26 |
