---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Reproducibility, Regulation and the Ethics of In-Silico Decisions

```{admonition} 🟣 Research level · closes Module 6
:class: track-3
The obligations that come with a model someone else will act on: making it reproducible, making it defensible to a regulator, knowing whose chemistry it does not cover, and deciding what to publish.
```

A model that works is not yet a model anyone should use. Between a good cross-validation score and a decision that affects a patient, a worker or an ecosystem lie four questions that no metric answers. Can someone else obtain your numbers? Can a regulator follow your reasoning? Whose chemistry did your training data leave out? And should this particular model exist in public at all?

None of these are soft questions, and none of them are optional. Reproducibility is measurable. Regulatory expectations are written down. Dataset bias is quantifiable from the dataset itself. And the dual-use question has an answer in the literature that should make anyone building generative models uncomfortable.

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
fig, ax = cs.scheme(9.6, 4.2, 'Four obligations that come with a usable model')
cs.box(ax, 50, 80, "the model works. Four questions remain.", w=66, h=11, colour=cs.PLUM, wrap=56, fontsize=10.5, bold=True)
for x, name, body, colour, ic in [(16, "can anyone repeat it?", "data hash, library versions, seeds", cs.OCEAN, "lock"),
                                  (38, "can a regulator follow it?", "the five OECD principles, assembled", cs.SAGE, "document"),
                                  (62, "whose chemistry is missing?", "measurable from the training set itself", cs.CORAL, "magnifier"),
                                  (86, "should it be public?", "every scoring model inverts into a generator", cs.PLUM, "warning")]:
    cs.box(ax, x, 62, name, w=21, h=15, colour=colour, wrap=20, fontsize=9.5, bold=True)
    cs.icon(ax, x, 44, ic, size=7, colour=colour)
    cs.detail(ax, x, 30, body, colour=colour, wrap=24, fontsize=8.5)
cs.tip(ax, 50, 12, "All four are technical work, and all four are cheap while the work is fresh.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 23.1  The obligations that begin where the cross-validation ends.')
```

This chapter treats all four as technical work, because that is what they are.

```{code-cell} ipython3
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
```

## What it takes for someone else to get your number

"Reproducible" has a precise meaning: another person, given your inputs, obtains your outputs. Three things stand between a notebook and that property, and all three are cheap to fix once you know to look.

The first is **the data snapshot**. "We used ChEMBL" is not a snapshot: ChEMBL changes with every release, compounds are deprecated, activities are corrected. The fix is a content hash of the exact file you used, recorded beside the results.

The second is **the environment**. RDKit's descriptor list has grown across versions, scikit-learn has changed defaults more than once, and NumPy 2 removed methods NumPy 1 had. Code that ran last year may run today and give different numbers, which is worse than not running at all.

The third is **every source of randomness**: the split, the model's initialisation, the bootstrap, the shuffle inside the cross-validator. Each needs an explicit seed, recorded with the rest.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.0, 'The three things between a notebook and a reproduction')
for x, name, body, colour, ic in [(20, "the data snapshot", "a content hash of the exact file", cs.OCEAN, "database"),
                                  (50, "the environment", "every library version, pinned", cs.SAGE, "gear"),
                                  (80, "every seed", "split, model, bootstrap, shuffle", cs.CORAL, "tick")]:
    cs.box(ax, x, 80, name, w=27, h=12, colour=colour, wrap=25, fontsize=10, bold=True)
    cs.icon(ax, x, 62, ic, size=8, colour=colour)
    cs.detail(ax, x, 46, body, colour=colour, wrap=28, fontsize=9)
cs.tip(ax, 50, 22, "Seven lines of JSON, written while the work is fresh, replace a week of archaeology later.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 23.2  Reproducibility is three artefacts, not a virtue.')
```


```{code-cell} ipython3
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
```

That dictionary is the whole of reproducibility infrastructure for a chapter-sized piece of work. Write it to a JSON file beside every set of results, add the commit hash of the code and the time of the run, and a reader six months later can tell at a glance whether their mismatch comes from different data, a different library, or a different seed. These are the machine-readable minimum of what the FAIR principles call findable, accessible, interoperable and reusable — principles written for data, but the interesting half of the argument is that they apply to the analysis as well {cite:p}`wilkinson2016`.

```{admonition} The three-line test
:class: note
Can you say, in three lines, exactly which file, which library versions and which seeds produced the number in your abstract? If not, nobody else can reproduce it, including you in a year.
```

## The seed lottery

Seeds are usually treated as a formality. They are not, and the size of the effect is worth measuring once so that you never again report a single-split result without flinching.

```{code-cell} ipython3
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
```

Read those numbers twice.

The same model, the same data and the same hyperparameters produce test RMSEs spanning **0.529 to 0.700**, depending only on which twenty per cent of the compounds lands in the test set. That is a range of 0.17 log units — wider than most of the improvements reported between competing methods in the literature.

A paper quoting 0.53 and a paper quoting 0.70 can be describing identical work. An author who runs five splits and reports the best has manufactured an improvement out of nothing.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.8, 'The seed lottery')
import numpy as np
rs = np.random.default_rng(0)
xs = np.linspace(16, 84, 25)
ys = 56 + 18 * np.array([0.0, 0.5, 0.9, 0.2, 0.7, 1.0, 0.3, 0.6, 0.15, 0.45, 0.85, 0.35, 0.65, 0.05, 0.75, 0.25, 0.55, 0.95, 0.4, 0.1, 0.8, 0.6, 0.3, 0.5, 0.7])
ax.scatter(xs, ys, s=60, color=cs.OCEAN, edgecolors="white", lw=1, zorder=4)
ax.plot([12, 88], [56, 56], color=cs.SAGE, lw=1.6, ls="--")
ax.plot([12, 88], [74, 74], color=cs.CORAL, lw=1.6, ls="--")
ax.text(90, 56, "0.529", va="center", fontsize=9.5, color=cs.SAGE, fontweight="bold")
ax.text(90, 74, "0.700", va="center", fontsize=9.5, color=cs.CORAL, fontweight="bold")
ax.text(50, 44, "one model, one dataset, 25 random splits", ha="center", fontsize=9.5, color="#7b8a94")
cs.tip(ax, 50, 26, "Report the distribution over seeds, or a paired comparison with its spread. Never the best split.", w=92, wrap=86)
cs._used(ax, 26, 78)
cs.finish(fig, ax, 'Figure 23.3  Which compounds land in the test set moves the score more than most methods do.')
```


The comparison between the two models largely survives this, which is what makes it worth reporting: boosting beats ridge on 23 of the 25 splits, a sign test gives p = 1.9 × 10⁻⁵, and the mean advantage is 0.057 log units. But look at the standard deviation of that difference — 0.044, almost as large as the advantage itself — and at the two splits where ridge wins by up to 0.046. Even a paired comparison on this dataset cannot resolve a difference much below 0.05 log units. Any paper claiming a 0.02 improvement from a single split is reporting the seed, not the method.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]})
axes[0].plot(results.seed, results.ridge, "o-", color=OCEAN, label="ridge")
axes[0].plot(results.seed, results.boosting, "s-", color=PLUM, label="boosting")
axes[0].set(xlabel="split seed", ylabel="test RMSE / log units",
            title="the same two models, 25 different splits")
axes[0].legend(fontsize=9)
axes[1].hist(results.difference, bins=10, color=SAGE, edgecolor="white")
axes[1].axvline(0, color=CORAL, lw=1.2)
axes[1].set(xlabel="ridge RMSE − boosting RMSE", ylabel="splits",
            title="paired difference")
fig.tight_layout()
```

The left panel is the warning and the right panel is the partial remedy. The two lines in the left panel rise and fall together — most of the wander is the split, not the model — and pairing removes that shared component, which is why the histogram sits mostly to the right of zero rather than spread across it. Mostly, not entirely: two splits still fall on the wrong side. Report the distribution over seeds, or a paired comparison with its spread, and never report the best of several splits.

## What a regulator will ask you

The OECD principles for the validation of (Q)SAR models predate modern machine learning and have aged better than most things that old, because they are about evidence rather than about algorithms. A model submitted for regulatory use is expected to come with a defined endpoint, an unambiguous algorithm, a defined domain of applicability, appropriate measures of goodness-of-fit, robustness and predictivity, and — where possible — a mechanistic interpretation.

Everything on that list has been built somewhere in this book. The point of assembling it in one place is that a regulator, a reviewer or a colleague reads the assembly, not the chapters.

```{code-cell} ipython3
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
```

Principle 5 is the one people skip, and it is the one that most often catches an error. A model whose attributions disagree with the chemistry is either describing something genuinely new or, far more often, exploiting an artefact — and the sentence above is checkable by any physical chemist in about ten seconds, which is exactly the property you want.

### Where this becomes mandatory: ICH M7

For one application the use of (Q)SAR is not merely permitted but written into guidance. The ICH M7 guideline on mutagenic impurities in pharmaceuticals accepts computational prediction in place of a bacterial reverse mutation test, on conditions: two complementary methodologies must be applied — one expert rule-based, one statistical — and a negative prediction from both is sufficient to classify an impurity as non-mutagenic, with expert review available to overturn either {cite:p}`benigni2020`.

The rule-based half is simpler than its reputation. It is a list of structural alerts, each encoding a mechanism of DNA reactivity, applied as a substructure search. The alerts below are written for this chapter and are illustrative, not a validated system; a real implementation carries hundreds and each is backed by a documented mechanism and training set.

```{code-cell} ipython3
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
```

Twenty-two per cent of this dataset trips at least one alert, and the ranking is informative.

Alkyl halides lead with 90 compounds, Michael acceptors follow with 58 and aromatic nitro groups come third with 51 — all signatures of a solubility compilation heavy with pesticides and industrial intermediates, which is exactly the chemistry these alerts were written to catch.

Only nine compounds trip more than one. And the N-nitroso pattern matches nothing at all, which is a useful reminder: a zero count means "absent from this set", not "the SMARTS is correct and found nothing". Verify every alert against a molecule you build to match it before you trust a zero.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.2, 'Two methodologies, one decision')
cs.box(ax, 27, 80, "expert rules", w=42, h=11, colour=cs.OCEAN, fontsize=10.5, bold=True)
cs.box(ax, 75, 80, "a statistical model", w=42, h=11, colour=cs.SAGE, wrap=38, fontsize=10.5, bold=True)
cs.molecule(ax, 27, 60, "O=[N+]([O-])c1ccccc1", w=26, h=22, label="an aromatic nitro group: a known alert")
cs.detail(ax, 75, 60, "a trained classifier, with its own stated domain", colour=cs.SAGE, wrap=40, fontsize=9.5)
cs.arrow(ax, (33, 44), (45, 36), colour="#9aa7ad")
cs.arrow(ax, (69, 44), (57, 36), colour="#9aa7ad")
cs.box(ax, 51, 28, "both negative, both in domain \u2192 non-mutagenic. Anything else \u2192 a human writes down why.", w=76, h=14, colour=cs.CORAL, wrap=68, fontsize=10, bold=True)
cs.tip(ax, 50, 10, "A conflict is never resolved by averaging. ICH M7 escalates it to expert review.", w=92, wrap=84)
cs.finish(fig, ax, 'Figure 23.4  Why ICH M7 asks for two methods that fail in different ways.')
```


```{code-cell} ipython3
flagged = compounds[compounds.alerts.str.len() > 0].head(8)
Draw.MolsToGridImage(list(flagged.mol), molsPerRow=4, subImgSize=(250, 200),
                     legends=[f"{n[:22]}\n{', '.join(a)[:30]}"
                              for n, a in zip(flagged.name, flagged.alerts)])
```

The two-methodology requirement then combines the rule-based call with a statistical one. The logic below is the decision table, implemented literally; the statistical predictions here are placeholders so that the branching can be exercised, and nothing about this cell constitutes a mutagenicity assessment.

```{code-cell} ipython3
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
```

Two features of that table deserve attention. A negative is only a negative when both methods agree *and* the compound is inside both models' domains — which is why Chapter 22's domain machinery is not an academic nicety but a regulatory requirement. And a conflict is not resolved by averaging; it is escalated to a human who must write down why. In-silico methods entered regulation on the condition that their limits are stated, not hidden.

## Who the training data leaves out

A model inherits the chemistry of its training set, including the chemistry it never saw. That gap is usually invisible, because the test set is drawn from the same compilation and so shares the same blind spots. The honest move is to characterise the dataset directly and say out loud which chemistry the model cannot serve.

```{code-cell} ipython3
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
```

This is not a neutral sample of chemistry. The median compound weighs 182 daltons and fewer than one per cent exceed 500. Eighty-one per cent have no stereocentre at all, and 28 % have no ring. Nine elements appear in the entire dataset — carbon, oxygen, nitrogen, the four halogens, sulfur and phosphorus — so there are no metals, no boron, no silicon and no selenium. Two compounds contain three or more amide bonds and none contains a ring of twelve atoms or more: there is nothing resembling a peptide, a macrocycle or an oligonucleotide anywhere in it. The nine heaviest compounds are two cardiac glycosides, etoposide, raffinose and a handful of chlorinated pesticides, which tells you a good deal about where the measurements came from.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (col, label, cut) in zip(axes, [("MolWt", "molecular weight", 500),
                                        ("sp3", "fraction sp3 carbon", None),
                                        ("stereocentres", "stereocentres", None)]):
    ax.hist(prof[col], bins=30, color=OCEAN, edgecolor="white")
    if cut:
        ax.axvline(cut, color=CORAL, lw=1.4)
        ax.annotate("500 Da", (cut * 1.05, ax.get_ylim()[1] * 0.8), color=CORAL, fontsize=9)
    ax.set(xlabel=label, ylabel="compounds" if col == "MolWt" else "")
fig.suptitle("What this training set actually contains", y=1.02)
fig.tight_layout()
```

Each histogram says something different. Molecular weight falls away sharply past 300 daltons with a lone outlier near 780. Stereocentres are a spike at zero and almost nothing else. The sp3 fraction is the most revealing of the three: it is bimodal, piling up at 0.0 and at 1.0 — wholly aromatic compounds and wholly aliphatic ones — with the mixed, three-dimensional middle thinly populated. That middle is where most modern medicinal chemistry lives.

Now the part that matters. A solubility model trained here will be asked about compounds from modern discovery programmes, which are heavier, more three-dimensional and more stereochemically complex than almost anything in this distribution — and Chapter 22 measured exactly what happens then, with coverage falling from 90 % to 44 % under a shift in molecular weight alone. The model will not refuse. It will produce confident, systematically optimistic numbers for the chemistry it knows least.

The harm is not evenly distributed, and that is the uncomfortable part.

Public solubility, toxicity and activity data are dominated by compounds that Western pharmaceutical and agrochemical industries found worth measuring in the twentieth century. Natural products, traditional medicines, the metabolites of crops grown outside Europe and North America, industrial chemicals used mainly in developing economies: all are thin in the public record.

So models built on that record are least reliable exactly where independent toxicological capacity is scarcest.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'What this training set does not contain')
cs.box(ax, 50, 80, "1,117 compounds, 9 elements, a median weight of 182 daltons", w=82, h=11, colour=cs.PLUM, wrap=68, fontsize=10, bold=True)
cs.molecule(ax, 18, 62, "CC(=O)Oc1ccccc1C(=O)O", w=26, h=22, label="well covered: small, flat, no stereocentre")
cs.icon(ax, 44, 62, "cross", size=7, colour=cs.CORAL, label="no peptides")
cs.icon(ax, 60, 62, "cross", size=7, colour=cs.CORAL, label="no macrocycles")
cs.icon(ax, 76, 62, "cross", size=7, colour=cs.CORAL, label="no metals, B, Si, Se")
cs.icon(ax, 92, 62, "cross", size=7, colour=cs.CORAL, label="almost nothing over 500 Da")
cs.box(ax, 50, 32, "81 % have no stereocentre; the sp3 fraction piles up at 0 and 1, and the three-dimensional middle is thin", w=84, h=15, colour=cs.CORAL, wrap=76, fontsize=10, bold=True)
cs.tip(ax, 50, 10, "That thin middle is where most modern medicinal chemistry lives.", w=90, wrap=80)
cs.finish(fig, ax, 'Figure 23.5  Coverage is a fact about whose chemistry was funded, not about the code.')
```

A model is not neutral because its code is open.

```{admonition} Write the negative statement
:class: warning
Every model card should contain a sentence of the form: *this model has not been evaluated on, and should not be applied to, [the chemistry your dataset lacks]*. For the model in this chapter: organometallics, peptides and macrocycles, compounds above 500 daltons, and highly stereochemically complex natural products. Naming the gap is the only thing that stops a user from discovering it the expensive way.
```

## Data provenance and licensing

Three questions have to be answered before a dataset goes anywhere near a model that will be published.

**Where did it come from?** Not the download URL — the measurement. Our solubility data traces to a single 2004 compilation of literature values; that provenance is recorded in `data/README.md`, and it is why Chapter 22 could discuss assay variability honestly.

**What are you allowed to do with it?** Licences on chemical data are genuinely varied: ChEMBL is CC BY-SA, PubChem's own contributions are public domain but depositor records are not uniformly so, commercial databases prohibit redistribution of derived data entirely, and "freely available on the web" is not a licence. A model's weights can be a derivative work of its training data; a corpus assembled by scraping may not be redistributable even when every individual record was visible.

**Can a reader get the same data?** A result that depends on a dataset nobody else can obtain is a claim, not a finding. Where the data cannot be released, the obligation shifts to describing it well enough that someone with comparable access can rebuild it — size, sources, filters, dates and the exact exclusion criteria.

```{code-cell} ipython3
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

The pattern is deliberately mundane. Seven lines in a dictionary, written while the data is fresh in your mind, replace a week of archaeology later.

## Dual use and what not to publish

The last obligation is the one with no checklist, and it arrived in this field abruptly. In 2021 a group asked what would happen if a generative model built for drug design had its scoring function inverted — rewarding toxicity rather than penalising it. In under six hours of computation on ordinary hardware, the model generated tens of thousands of molecules predicted to be more toxic than VX, including VX itself and other known chemical warfare agents, along with many novel structures {cite:p}`urbina2022`. The authors deliberately published no structures, no model and no parameters, and wrote the paper as a warning rather than a method.

What makes this uncomfortable is how little was needed. The models were standard, the toxicity data were public, and the inversion was a sign change. Nothing in the generative machinery of Chapter 25 is different in kind. The capability is a property of the field, not of any one group's cleverness, and the response therefore has to be a norm rather than a technical control.

Workable norms for cheminformatics are narrow and specific:

- **Publish the method, withhold the payload.** A paper can describe an architecture, a training procedure and an evaluation without releasing generated structures for a hazardous endpoint, the trained weights, or a dataset assembled specifically to make a toxicity model better.
- **Ask what the inverted model does.** Every model that scores a property can be run as a generator for its opposite. If the inverted version of your model is dangerous, that is a fact about your model, and it belongs in your risk assessment before publication, not after.
- **Treat screening infrastructure as part of the system.** The practical choke point for most of this is synthesis, and commercial sequence and compound screening by suppliers is a real control. Supporting it — by not publishing structures that defeat it, and by designing tools that log rather than obscure what they produce — is a contribution.
- **Decide before you are invested.** The judgement is easier made at proposal stage than after eighteen months of work and a conference deadline.

None of this is a reason not to build models. It is a reason to notice that cheminformatics stopped being a purely academic activity some time ago, and that the people who build the tools are the only ones positioned to make these calls early.

```{admonition} Summary
:class: tip
- Reproducibility is three artefacts: a content hash of the data, the library versions, and every seed. Record them together, automatically, next to the results.
- Measure the seed lottery once. Here the same model spans 0.529–0.700 RMSE across 25 splits — wider than most published improvements. Report distributions or paired differences, never the best split.
- The OECD principles ask for a defined endpoint, an unambiguous algorithm, a stated domain, fit/robustness/predictivity, and a mechanistic reading. All five can be assembled from work you have already done.
- ICH M7 makes (Q)SAR admissible for mutagenic impurities on conditions: two complementary methodologies, agreement for a negative call, stated domains, and documented expert review of conflicts.
- Characterise your training set and state in writing what it does not cover. Public chemical data is historically biased, and models built on it fail hardest where independent testing capacity is weakest.
- Every scoring model can be inverted into a generator for the property's opposite. Decide what you will publish before the result exists.
```

## Exercises

**★ 1.** Extend `manifest()` to record the git commit hash of the code and the wall-clock time of the run, and write it to `results/manifest.json`. What should happen when the repository has uncommitted changes?

**★ 2.** Repeat the seed-lottery experiment with a test fraction of 0.1 and of 0.4. How does the spread change, and what does that tell you about how to report results from small datasets?

**★★ 3.** Add three further structural alerts of your own (aromatic N-oxide, acyl halide and quinone are reasonable choices), verify your SMARTS against molecules you construct to match and to narrowly miss, and recompute the alert table. Document each alert's mechanism in one sentence.

**★★ 4.** Write the model card for the Chapter 22 model as a Markdown file: endpoint, data, algorithm, domain, performance with intervals, known gaps, intended use and the explicit negative statement. Keep it under one page.

**★★★ 5.** Quantify the coverage gap. Take fifty marketed drugs approved since 2015 (structures from any open source), compute their nearest-training Tanimoto against our dataset, and report what fraction would be flagged out-of-domain. Then write the paragraph a methods section should contain.

**★★★ 6.** Take any model from Chapters 13–22 and write its dual-use assessment: what does the inverted model optimise for, is that capability already public, and what would you withhold if you published? One page, with a conclusion.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Module 6 closes with the obligations; Module 7 opens with the frontier. Chapter 24 turns to chemical foundation models — what pretraining on hundreds of millions of unlabelled structures actually buys, where the claimed advantages survive careful benchmarking, and how to evaluate one without the compute to train it.
```
