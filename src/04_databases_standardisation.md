---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  name: python3
  display_name: Python 3
---

# Chemical Databases and Standardising What They Give You

```{admonition} 🟠 Working chemist · builds on Modules 1–2
:class: track-2
Uses Chapters 1–3. This is the chapter that turns a download into a dataset.
```

There are now hundreds of millions of structures in public databases, and every one of them was deposited by somebody with their own conventions. The same compound appears as a free base in one record and a hydrochloride in another; as a neutral carboxylic acid here and a carboxylate there; drawn as the enol in one laboratory and the keto form in the next; with and without a water of crystallisation; sometimes as a mixture of two substances in a single record. None of this is error, exactly. It is the honest result of many people depositing what they actually had. It becomes error the moment you treat those records as interchangeable rows in a table and train a model on them.

**Standardisation** is the step that turns deposited records into comparable ones: strip the counter-ions, settle the charge state, apply a consistent tautomer convention, and only then decide what is a duplicate. It is the least glamorous part of cheminformatics and the one that most often decides whether a project produces a real result. This chapter looks first at what the main public sources are for and what their terms allow, then builds a standardisation pipeline step by step, applies it to a deliberately messy extract, and ends by de-duplicating on the identifier from Chapter 2 — with a warning about what happens to the measurements when two rows become one.

```{code-cell} ipython3
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from rdkit.Chem.Draw import IPythonConsole
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import RDLogger
import pandas as pd
import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.*")
IPythonConsole.ipython_useSVG = True
IPythonConsole.molSize = (300, 220)
OCEAN, CORAL, SAGE, PLUM = "#0b5d8a", "#ef6a4c", "#5a9e6f", "#7a3b6e"
```

## Where the molecules come from

Three sources cover most of what a molecular modelling project needs, and they are built for different purposes.

| | PubChem | ChEMBL | ZINC |
|---|---|---|---|
| Run by | NCBI (US National Library of Medicine) | EMBL-EBI | University of California, San Francisco |
| Holds | deposited compounds and bioassay results from many contributors | bioactivities curated from the medicinal-chemistry literature | commercially available compounds, prepared for screening |
| Typical use | look up a compound, its properties and any assays on it | assemble an activity dataset for a target | choose compounds to buy or to dock |
| Curation | depositor-driven, varies | curated, with assay descriptions and confidence scores | vendor-driven, standardised and protonated for docking |
| Scale | hundreds of millions of compounds | millions of activities on ~10⁶ compounds | billions of purchasable compounds |
| Terms | public domain for most records | CC BY-SA for the database | free for academic use; check the current terms |

{cite:p}`kim2023` describes PubChem's scale and structure; {cite:p}`zdrazil2024` describes ChEMBL's curation; {cite:p}`tingle2023` describes ZINC-22's construction. Read the current terms on each site before redistributing anything: a licence that allows you to analyse data does not always allow you to republish it, and ChEMBL's share-alike condition in particular travels with any database you derive from it.

Each has a Python interface. The calls below are shown rather than run, because this book must build without reaching the network, and because you should never put a live download inside a notebook that other people will execute — it will be slow, it will be different next week, and it will hammer somebody's free service.

```python
# PubChem, via the pubchempy package
import pubchempy as pcp
compounds = pcp.get_compounds("imatinib", "name")
print(compounds[0].isomeric_smiles, compounds[0].cid)

# ChEMBL, via the official client
from chembl_webresource_client.new_client import new_client
activities = new_client.activity.filter(target_chembl_id="CHEMBL203",      # EGFR
                                        standard_type="IC50").only(
    ["molecule_chembl_id", "canonical_smiles", "standard_value", "standard_units"])

# ZINC: tranches are downloaded as files rather than queried compound by compound
```

```{admonition} 📊 How to use a public service without being a nuisance
:class: data-note
Download once, save the raw file, and work from the file. Identify yourself in the user agent if the service asks for it. Respect the rate limits, which are published. Record the date and the version of the database with the data — ChEMBL releases are numbered, PubChem changes daily — because a result you cannot date is a result you cannot reproduce (Chapter 23).
```

## What a download actually looks like

Here is an extract in the shape that real ones arrive in. It is synthetic — written for this chapter — but every kind of mess in it is one you will meet in a genuine file.

```{code-cell} ipython3
# Synthetic data, written for this example: a deliberately messy extract.
raw = pd.DataFrame({
    "source_id": ["DB-01", "DB-02", "DB-03", "DB-04", "DB-05", "DB-06",
                  "DB-07", "DB-08", "DB-09", "DB-10"],
    "smiles": [
        "CC(=O)Oc1ccccc1C(=O)O",                       # aspirin, neutral
        "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]",              # the sodium salt of the same
        "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl",              # diphenhydramine hydrochloride
        "CN(C)CCOC(c1ccccc1)c1ccccc1",                 # diphenhydramine free base
        "Oc1ccccn1",                                   # 2-hydroxypyridine
        "O=c1cccc[nH]1",                               # its tautomer, 2-pyridone
        "CC(=O)Nc1ccc(O)cc1.O",                        # paracetamol monohydrate
        "[NH3+]CCc1ccc(O)cc1",                         # a protonated amine
        "CC(=O)Oc1ccccc1C(=O)O.CC(=O)Oc1ccccc1C(=O)O", # the same thing twice in one record
        "[Na+].[Cl-]",                                 # not a drug at all
    ],
    "activity_pIC50": [5.1, 5.3, 7.8, 7.6, 4.2, 4.4, 6.0, 6.2, 5.0, None],
})
raw["parsed"] = [Chem.MolFromSmiles(s) is not None for s in raw.smiles]
raw
```

Every row parses. That is the trap: syntactic validity (Chapter 1) says nothing about whether two rows describe the same substance. Rows 1 and 2 are aspirin and its sodium salt; 3 and 4 are one drug as a salt and as a free base; 5 and 6 are tautomers; 7 is a hydrate; 8 is drawn in its protonated form; 9 is a record that contains the same molecule twice; and 10 is sodium chloride, which has no business in a dataset of drug activities.

```{code-cell} ipython3
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in raw.smiles],
                     legends=list(raw.source_id), molsPerRow=5, subImgSize=(210, 170))
```

## Standardising, one step at a time

RDKit's `MolStandardize` module implements the steps that most published pipelines agree on {cite:p}`bento2020`. Take them one at a time, because each does something specific and each can be wrong for your purpose.

**Cleanup** is the basic pass: it re-sanitises the molecule, normalises functional groups drawn in unusual but equivalent ways, and disconnects metals that a depositor drew as covalently bonded. The last of those is the one you see most often, because drawing programs differ on whether sodium acetate has a bond in it.

```{code-cell} ipython3
for label, smi in [("sodium acetate, drawn covalently", "CC(=O)O[Na]"),
                   ("nitrobenzene, charge-separated", "O=[N+]([O-])c1ccccc1"),
                   ("nitrobenzene, pentavalent N", "O=N(=O)c1ccccc1")]:
    m = Chem.MolFromSmiles(smi)
    print(f"{label:<34} {Chem.MolToSmiles(m):<30} -> "
          f"{Chem.MolToSmiles(rdMolStandardize.Cleanup(m))}")
```

The sodium is pulled off and the pair becomes an ion pair, which is what the next step needs in order to recognise it as a salt. The two nitrobenzene spellings were already normalised on the way in — RDKit's SMILES parser does that one itself — which is a reminder that the division of labour between the parser and the standardiser is a toolkit's choice, not a law, and that a pipeline written for another toolkit may need steps that RDKit has already taken.

**Choosing the parent fragment** removes the counter-ions, solvents and other separate components, keeping the one you care about. `LargestFragmentChooser` keeps the biggest; `FragmentParent` applies the same idea with a built-in list of recognised salts and solvents.

```{code-cell} ipython3
chooser = rdMolStandardize.LargestFragmentChooser()
for label, smi in [("diphenhydramine·HCl", "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl"),
                   ("paracetamol·H2O", "CC(=O)Nc1ccc(O)cc1.O"),
                   ("aspirin twice", "CC(=O)Oc1ccccc1C(=O)O.CC(=O)Oc1ccccc1C(=O)O"),
                   ("sodium chloride", "[Na+].[Cl-]")]:
    m = Chem.MolFromSmiles(smi)
    kept = chooser.choose(m)
    print(f"{label:<22} {Chem.MolToSmiles(m):<46} -> {Chem.MolToSmiles(kept)}")
```

Three of the four do what you want. The fourth is the warning: sodium chloride has no organic fragment, so "the largest fragment" is just the chloride ion, and the record survives into your dataset as a meaningless row. Fragment selection removes salts; it does not decide what belongs in the dataset. That remains a chemical judgement, and it needs a filter of its own.

**Uncharging** puts a molecule into its neutral form where that is chemically reasonable, so that a carboxylate and its acid, or an ammonium and its amine, are not treated as different compounds.

```{code-cell} ipython3
uncharger = rdMolStandardize.Uncharger()
for label, smi in [("carboxylate", "CC(=O)[O-]"), ("ammonium", "[NH3+]CCc1ccc(O)cc1"),
                   ("zwitterion (glycine)", "[NH3+]CC(=O)[O-]"),
                   ("quaternary ammonium", "C[N+](C)(C)CCO")]:
    m = Chem.MolFromSmiles(smi)
    print(f"{label:<22} {Chem.MolToSmiles(m):<24} -> "
          f"{Chem.MolToSmiles(uncharger.uncharge(m))}")
```

Glycine stays a zwitterion, because neutralising it would require moving a proton that is genuinely there, and the quaternary ammonium keeps its permanent positive charge, because no neutral form of it exists. The uncharger is deliberately conservative, and that is the behaviour you want.

**Tautomer canonicalisation** picks one tautomer by a published set of scoring rules, so that two depositors' drawings converge. It is the most aggressive step and the one to think hardest about.

```{code-cell} ipython3
enumerator = rdMolStandardize.TautomerEnumerator()
for label, smi in [("2-hydroxypyridine", "Oc1ccccn1"), ("2-pyridone", "O=c1cccc[nH]1"),
                   ("enol acetylacetone", "CC(O)=CC(C)=O"), ("keto acetylacetone", "CC(=O)CC(C)=O"),
                   ("guanidine-like", "NC(=N)Nc1ccccc1")]:
    m = Chem.MolFromSmiles(smi)
    canon = enumerator.Canonicalize(m)
    n = len(enumerator.Enumerate(m))
    print(f"{label:<20} {Chem.MolToSmiles(m):<22} -> {Chem.MolToSmiles(canon):<22} "
          f"({n} tautomers found)")
```

The two pyridine forms converge on one structure, and so do the two acetylacetone forms — note that the tautomer rules here are more aggressive than the InChI's mobile-hydrogen rules of Chapter 2, which kept the acetylacetone pair apart. Converging them is right if your question is "are these the same compound?" and wrong if your question is about hydrogen bonding, acidity or a mechanism, because the canonical form chosen by a scoring rule is not necessarily the one that predominates in water.

```{admonition} ⚠️ Standardise for a purpose
:class: warning
There is no universally correct pipeline. Matching compounds across sources wants aggressive normalisation. Modelling a property that depends on charge or tautomer wants almost none, plus a deliberate decision about which form to use. Write down which you chose and why; it belongs in the model card of Chapter 13.
```

## A pipeline, and what it changed

Putting the steps in order gives a function you can apply to a column. Order matters: fragments first (so that you are not canonicalising a counter-ion), then charge, then tautomer, then a final cleanup.

```{code-cell} ipython3
_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()
_tautomers = rdMolStandardize.TautomerEnumerator()

def standardise(smiles, canonical_tautomer=True):
    """Return (standard SMILES, InChIKey, notes) or (None, None, reason)."""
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

out = [standardise(s) for s in raw.smiles]
clean = raw[["source_id", "smiles", "activity_pIC50"]].copy()
clean["standard_smiles"] = [o[0] for o in out]
clean["inchikey"] = [o[1] for o in out]
clean["what_changed"] = [o[2] for o in out]
clean[["source_id", "standard_smiles", "what_changed"]]
```

The `what_changed` column is the part to keep. A pipeline that silently transforms structures is impossible to debug six months later; one that records what it did to each row can be audited, and the audit is often where you discover that a step is firing on compounds you did not expect.

```{code-cell} ipython3
tally = clean.what_changed.str.split("; ").explode().value_counts()
fig, ax = plt.subplots(figsize=(6.6, 2.8))
ax.barh(tally.index, tally.values,
        color=[SAGE if i == "unchanged" else OCEAN for i in tally.index])
ax.bar_label(ax.containers[0], padding=3)
ax.set(xlabel="records", title="What standardisation did to 10 incoming records",
       xlim=(0, len(clean)))
ax.invert_yaxis()
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.show()
```

## De-duplicating, and what happens to the data

Now, and only now, is it safe to ask which rows are the same compound. Standardised InChIKey is the key.

```{code-cell} ipython3
kept = clean.dropna(subset=["inchikey"]).copy()
groups = kept.groupby("inchikey")
print(f"{len(raw)} incoming records -> {len(kept)} organic -> {groups.ngroups} distinct compounds\n")
for key, g in groups:
    if len(g) > 1:
        print(f"{key}  {list(g.source_id)}  pIC50 {list(g.activity_pIC50)}")
```

Ten records become nine organic ones and then five compounds. Aspirin accounts for three records — neutral, sodium salt and the record that contained it twice — while diphenhydramine and the pyridone pair account for two each; paracetamol and tyramine stand alone. That is the result you wanted, and it immediately raises the question that beginners skip. Each of those groups carries *more than one measurement*. What is the activity of the merged compound?

```{code-cell} ipython3
merged = (kept.groupby("inchikey")
          .agg(n_records=("source_id", "size"),
               sources=("source_id", lambda s: ",".join(s)),
               smiles=("standard_smiles", "first"),
               pIC50_median=("activity_pIC50", "median"),
               pIC50_spread=("activity_pIC50", lambda s: s.max() - s.min()))
          .reset_index(drop=True))
merged.round(2)
```

The median is the usual choice, because it does not move when one of several values is an outlier. The spread column is the one that should decide whether you keep the compound at all: a 0.2 log-unit disagreement between two measurements of the same substance is ordinary experimental variation, while a 2 log-unit disagreement means the two records are not measuring the same thing — different assay, different form, or an error — and averaging them manufactures a number that no experiment produced. Set a threshold, record it, and drop what exceeds it.

```{admonition} ⚗️ Chemistry note
:class: chem-note
Merging a salt with its free base assumes the counter-ion does not change the measurement. For a binding assay that is usually fair. For solubility, melting point, dissolution rate or formulation behaviour it is plainly false: the sodium salt of a drug exists precisely because it dissolves differently. Standardisation must respect what is being measured.
```

```{admonition} Summary
:class: tip
- PubChem, ChEMBL and ZINC serve different purposes and carry different licences; download once, record the version and the date, and work from the saved file.
- Records are valid and still not comparable: salts, hydrates, charge states, tautomers and duplicated components all describe the same substance differently.
- A standardisation pipeline runs in order: cleanup, parent fragment, uncharge, canonical tautomer — and records what it changed for every row.
- Fragment selection removes counter-ions; it does not remove records that do not belong. Filter inorganics explicitly.
- Tautomer canonicalisation is the most aggressive step and is more aggressive than the InChI's own rules. Use it for matching; think twice before using it for modelling.
- De-duplicate on the standardised InChIKey, then decide what to do with the measurements: median is a reasonable default, and the spread between duplicates tells you whether merging is honest at all.
```

## Exercises

**★ 1.** Run `standardise` on sodium diclofenac, diclofenac free acid and diclofenac potassium. Show that all three give the same InChIKey, and say what the `what_changed` column reports for each.

**★ 2.** Find three molecules whose standardised form differs from the input only because of `Cleanup`. Explain in one sentence each what was normalised.

**★★ 3.** Modify the pipeline so that it keeps the removed fragments in a column rather than discarding them, and run it on a list of five salts. Produce a table of drug, counter-ion and the mass fraction the counter-ion contributes.

**★★ 4.** Run the pipeline twice over the chapter's messy extract, once with `canonical_tautomer=True` and once with `False`, and report how the number of distinct compounds differs. Which answer would you use to assemble a binding dataset, and which to model aqueous solubility?

**★★★ 5.** Build a synthetic dataset of 30 records containing deliberate duplicates with measurement disagreements of 0.1, 0.5 and 2.5 log units. Write a merge function that keeps the median, records the spread, and drops any compound whose spread exceeds a threshold you choose. Plot the number of compounds retained as the threshold varies, and justify where you would set it.

**★★★ 6.** The `LargestFragmentChooser` keeps the biggest fragment. Find out what "biggest" actually means to it, then construct a case where its answer is wrong — a small active molecule with a large counter-ion — and write a chooser that selects by a rule you think is better. Explain what your rule would do to the cases where the simple one is right.

Worked answers are in [Appendix A1](../appendices/A1_solutions.md).

```{admonition} 🤖 Looking ahead
:class: ml-corner
Everything downstream assumes this step was done. Descriptors (Chapter 9) computed on a salt are wrong; a similarity search (Chapter 11) that treats tautomers as different compounds will miss hits; and a train/test split (Chapter 19) that does not know two rows are the same compound leaks the answer across the split, which is the most common way a published model is better on paper than in reality.
```
