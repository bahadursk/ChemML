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

There are now hundreds of millions of structures in public databases, and every one of them was put there by somebody with their own habits.

So the same compound turns up in many costumes. It is a free base in one record and a hydrochloride in another. It is a neutral carboxylic acid here and a charged carboxylate there. One laboratory draws the enol, the next draws the keto form. Some records include a water of crystallisation. Some hold two substances at once.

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
fig, ax = cs.scheme(9.6, 5.2, 'One drug, four records')
for x, y, smiles, name, colour in [(16, 74, "CC(=O)Oc1ccccc1C(=O)O", "neutral acid", cs.OCEAN), (16, 32, "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]", "sodium salt", cs.CORAL),
                                   (46, 74, "CC(=O)Oc1ccccc1C(=O)O.O", "with a water", cs.SAGE), (46, 32, "CC(=O)Oc1ccccc1C(=O)O.CC(=O)Oc1ccccc1C(=O)O", "written twice", cs.PLUM)]:
    cs.molecule(ax, x, y, smiles, w=24, h=26, label=name, colour=colour)
cs.arrow(ax, (61, 53), (74, 53), label="standardise", label_offset=5)
cs.molecule(ax, 87, 55, "CC(=O)Oc1ccccc1C(=O)O", w=23, h=32, label="aspirin, one row")
cs.finish(fig, ax, 'Figure 4.1  A computer sees four different strings. A chemist sees one drug.')
```

None of this is a mistake, exactly. People recorded what they actually had in the bottle. It becomes a mistake the moment you treat those records as separate, interchangeable rows and train a model on them.

**Standardisation** is the step that makes the records comparable. You strip off the counter-ions, settle the charge, choose one tautomer, and only then decide what counts as a duplicate. It is not glamorous work, but it often decides whether a project produces a real result.

The chapter has three parts. First we look at the main public sources and what their terms allow. Then we build a standardisation pipeline one step at a time and run it on a deliberately messy table. Finally we remove duplicates using the InChIKey from Chapter 2, and face the question that follows: when two rows become one, which measurement do you keep?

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

Three sources cover most of what a molecular modelling project needs. They look alike from a distance, but each was built to answer a different question.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.3, 'Three databases, three questions')
for x, picture, name, question, colour in [(18, "database", "PubChem", "“What is known about this compound?”", cs.OCEAN),
                                           (50, "target", "ChEMBL", "“What has been measured against this target?”", cs.PLUM),
                                           (82, "flask", "ZINC", "“What can I buy and test?”", cs.SAGE)]:
    cs.icon(ax, x, 74, picture, size=9, colour=colour)
    cs.box(ax, x, 48, name, w=24, h=12, colour=colour, bold=True, fontsize=12)
    cs.detail(ax, x, 38, question, colour=colour, wrap=28, fontsize=9.5)
cs.finish(fig, ax, 'Figure 4.2  Choose the source by the question you are asking.')
```

The table gives the practical details.

| | PubChem | ChEMBL | ZINC |
|---|---|---|---|
| Run by | NCBI (US National Library of Medicine) | EMBL-EBI | University of California, San Francisco |
| Holds | deposited compounds and bioassay results from many contributors | bioactivities curated from the medicinal-chemistry literature | commercially available compounds, prepared for screening |
| Typical use | look up a compound, its properties and any assays on it | assemble an activity dataset for a target | choose compounds to buy or to dock |
| Curation | depositor-driven, varies | curated, with assay descriptions and confidence scores | vendor-driven, standardised and protonated for docking |
| Scale | hundreds of millions of compounds | millions of activities on ~10⁶ compounds | billions of purchasable compounds |
| Terms | public domain for most records | CC BY-SA for the database | free for academic use; check the current terms |

{cite:p}`kim2023` describes PubChem's scale and structure; {cite:p}`zdrazil2024` describes ChEMBL's curation; {cite:p}`tingle2023` describes ZINC-22's construction. Read the current terms on each site before redistributing anything: a licence that allows you to analyse data does not always allow you to republish it, and ChEMBL's share-alike condition in particular travels with any database you derive from it.

Each has a way in from Python. The calls below are shown but not run, for two reasons. This book must build without the internet. And a live download does not belong in a notebook that other people will run: it is slow, the answer may be different next week, and every run puts load on a service somebody provides for free.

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

Every row parses, and that is the trap. As Chapter 1 showed, a valid string is not the same as a useful record. Go through the rows with a chemist's eye:

- rows 1 and 2 are aspirin and its sodium salt;
- rows 3 and 4 are one drug, as a salt and as a free base;
- rows 5 and 6 are two tautomers of one compound;
- row 7 is a hydrate, a drug with a water molecule beside it;
- row 8 is drawn with an extra proton;
- row 9 contains the same molecule twice;
- row 10 is table salt, which has no business in a list of drug activities.

The pictures make it plain.

```{code-cell} ipython3
Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in raw.smiles],
                     legends=list(raw.source_id), molsPerRow=5, subImgSize=(210, 170))
```

## Standardising, one step at a time

RDKit's `MolStandardize` module provides the steps that published pipelines commonly use {cite:p}`bento2020`. Think of them as a washing line with four pegs. We take them one at a time, because each does one specific job, and each can be the wrong choice for your purpose.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 5.0, 'Four steps, each with one job')
steps = [(13, "1  clean up", "CC(=O)O[Na]", "detach metals, tidy odd drawings", cs.INK), (38, "2  keep the parent", "CN(C)CCO.Cl", "drop counter-ions and solvents", cs.OCEAN),
         (63, "3  uncharge", "CC(=O)[O-]", "neutral where that makes sense", cs.CORAL), (88, "4  one tautomer", "O=c1cccc[nH]1", "one agreed drawing", cs.PLUM)]
for x, head, smiles, says, colour in steps:
    cs.box(ax, x, 80, head, w=21, h=12, colour=colour, bold=True, fontsize=10)
    cs.molecule(ax, x, 52, smiles, w=19, h=26)
    cs.detail(ax, x, 35, says, colour=colour, wrap=22, fontsize=9)
for x in (24, 49, 74):
    cs.arrow(ax, (x, 80), (x + 3, 80), width=1.6)
cs.tip(ax, 50, 14, "The order matters, and so does writing down what each step changed.", w=70)
cs.finish(fig, ax, 'Figure 4.3  The standardisation pipeline. Below each step is a molecule it would act on.')
```

### Step 1: clean up

**Cleanup** is the basic wash. It checks the molecule again, rewrites functional groups that were drawn in an unusual but equivalent way, and separates metals that somebody drew with an ordinary covalent bond. The last job is easy to picture: some people draw sodium acetate with a line between O and Na, and others draw two separate ions.

```{code-cell} ipython3
for label, smi in [("sodium acetate, drawn covalently", "CC(=O)O[Na]"),
                   ("nitrobenzene, charge-separated", "O=[N+]([O-])c1ccccc1"),
                   ("nitrobenzene, pentavalent N", "O=N(=O)c1ccccc1")]:
    m = Chem.MolFromSmiles(smi)
    print(f"{label:<34} {Chem.MolToSmiles(m):<30} -> "
          f"{Chem.MolToSmiles(rdMolStandardize.Cleanup(m))}")
```

Look at the first line. The sodium has been pulled off, leaving two separate ions. The next step needs exactly that, because it can only remove a counter-ion that is a separate piece.

The two nitrobenzene spellings look the same before and after. That is because RDKit had already fixed them while reading the SMILES. Other toolkits may divide the work differently, so a pipeline written for one may need an extra step in another.

### Step 2: keep the parent

**Choosing the parent fragment** removes everything that is not joined to the molecule you care about: counter-ions, waters, solvents. `LargestFragmentChooser` follows a simple rule and keeps the biggest piece. `FragmentParent` does a cleanup first and then applies the same kind of choice.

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

The first three do what you want. The fourth is a warning.

Sodium chloride has no drug in it at all. But the rule says "keep the largest piece", so it keeps the chloride ion, and a meaningless row survives into your dataset. The step removes counter-ions. It does not decide whether a record *belongs*. That is a chemical judgement and it needs its own filter, which we add below.

### Step 3: uncharge

An acid and its carboxylate, or an amine and its ammonium ion, differ only by a proton. **Uncharging** brings them to the same neutral form, wherever a neutral form makes chemical sense.

```{code-cell} ipython3
uncharger = rdMolStandardize.Uncharger()
for label, smi in [("carboxylate", "CC(=O)[O-]"), ("ammonium", "[NH3+]CCc1ccc(O)cc1"),
                   ("zwitterion (glycine)", "[NH3+]CC(=O)[O-]"),
                   ("quaternary ammonium", "C[N+](C)(C)CCO")]:
    m = Chem.MolFromSmiles(smi)
    print(f"{label:<22} {Chem.MolToSmiles(m):<24} -> "
          f"{Chem.MolToSmiles(uncharger.uncharge(m))}")
```

The first two lines behave as expected. The last two are more interesting.

Glycine came in as a zwitterion, with one positive and one negative charge, and went out as the plain neutral form, `NCC(=O)O`. That is good for matching records, because everybody's glycine now looks the same. But remember that glycine in water really is a zwitterion. The neutral drawing is a bookkeeping choice, not a picture of what is in the flask.

The quaternary ammonium keeps its charge. There is no proton to remove: that nitrogen is bonded to four carbons, and no neutral form exists.

### Step 4: choose one tautomer

Tautomers are forms of one compound that swap quickly by moving a hydrogen and a double bond.

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 3.9, 'A hydrogen moves, a double bond follows')
cs.molecule(ax, 25, 64, "Oc1ccccn1", w=26, h=36, highlight="[OH]c[n]", label="2-hydroxypyridine")
cs.molecule(ax, 75, 64, "O=c1cccc[nH]1", w=26, h=36, highlight="O=c[nH]", label="2-pyridone")
cs.arrow(ax, (41, 67), (59, 67), colour=cs.CORAL)
cs.arrow(ax, (59, 60), (41, 60), colour=cs.CORAL)
cs.tip(ax, 50, 26, "Same compound, two drawings: the hydrogen sits on O in one and on N in the other.", w=80)
cs.finish(fig, ax, 'Figure 4.4  Two tautomers. A database may hold either one, or both.')
```

**Tautomer canonicalisation** lists the possible forms, scores each with a fixed set of rules, and keeps the winner, so that two people's drawings end up the same. It changes structures more than any other step, so it is the one to think hardest about.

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

The two pyridine drawings now give one structure, and so do the two acetylacetone drawings.

Compare this with Chapter 2. The InChI also merged the pyridine pair, but it kept the acetylacetone pair apart. The rules here go further, because they also move hydrogens on and off carbon.

Is going further good? It depends on your question. If you are asking *"are these two records the same compound?"*, yes. If you are studying hydrogen bonding, acidity or a mechanism, be careful. The rules choose a form by a scoring system, not by measuring anything, so the winner is not always the form that dominates in water.

```{admonition} ⚠️ Standardise for a purpose
:class: warning
There is no universally correct pipeline. Matching compounds across sources wants aggressive normalisation. Modelling a property that depends on charge or tautomer wants almost none, plus a deliberate decision about which form to use. Write down which you chose and why; it belongs in the model card of Chapter 13.
```

## A pipeline, and what it changed

Now we put the pegs on one line: a single function you can apply to a whole column. The order is clean up, keep the parent, uncharge, choose the tautomer. Cleanup must come first, so that metals are already separate when we look for counter-ions. The parent comes before charge and tautomer, so that no effort is spent on a piece that is about to be thrown away.

The function also does two things beginners often leave out. It refuses records with no carbon, which deals with the table salt. And it writes down what it changed.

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

Keep the `what_changed` column. Six months from now, somebody will ask why a structure in your table does not match the one in the database, and this column is the answer. Reading it is also a good way to find a step that is acting on compounds you did not expect. The chart counts how often each step did something.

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

Only now is it safe to ask which rows are the same compound. We group the rows by the InChIKey of the *standardised* structure. Rows with the same key are the same compound.

```{code-cell} ipython3
kept = clean.dropna(subset=["inchikey"]).copy()
groups = kept.groupby("inchikey")
print(f"{len(raw)} incoming records -> {len(kept)} organic -> {groups.ngroups} distinct compounds\n")
for key, g in groups:
    if len(g) > 1:
        print(f"{key}  {list(g.source_id)}  pIC50 {list(g.activity_pIC50)}")
```

Ten records became nine organic ones, and those nine are really five compounds. Aspirin accounts for three records: the neutral form, the sodium salt and the record that held it twice. Diphenhydramine and the pyridone pair account for two each. Paracetamol and tyramine stand alone.

That is the result we wanted, but it raises a question that is easy to skip. Some groups now hold *more than one measurement*. What is the activity of the merged compound?

```{code-cell} ipython3
:tags: [remove-input]
fig, ax = cs.scheme(9.6, 4.4, 'Two measurements of one compound: merge or drop?')
for y, a, b, says, picture, colour in [(74, 38, 43, "0.2 log units apart: ordinary scatter, keep the median", "tick", cs.SAGE),
                                       (42, 17, 55, "2 log units apart: something differs, look before merging", "cross", cs.CORAL)]:
    ax.plot([8, 62], [y, y], color="#b7c0c5", lw=2, solid_capstyle="round")
    ax.scatter([a, b], [y, y], s=130, color=colour, edgecolors="white", zorder=4)
    ax.plot([(a + b) / 2] * 2, [y - 5, y + 5], color=cs.INK, lw=1.8, ls=":" if picture == "cross" else "-")
    ax.text((a + b) / 2, y + 7, "median", ha="center", fontsize=8.5, color=cs.INK)
    cs.icon(ax, 69, y, picture, size=4, colour=colour)
    ax.text(73, y, cs._wrap(says, 27), va="center", fontsize=9.5, color=colour)
cs.detail(ax, 35, 30, "weaker  ←  activity (log scale)  →  stronger", wrap=60, fontsize=9)
cs.finish(fig, ax, 'Figure 4.5  The gap between repeat measurements tells you whether merging them is honest.')
```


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

The **median** is a sensible default. With three or more values, one wild result hardly moves it. (With only two values it is simply their average, so it offers no protection at all.)

The **spread** column decides whether you should be merging in the first place. If two measurements differ by 0.2 log units, that is ordinary experimental scatter. If they differ by 2 log units, one says the compound is a hundred times stronger than the other. Something is different: the assay, the form of the compound, or a typing error. Averaging the two gives a number that no experiment ever produced.

So choose a threshold, write it down, and set aside whatever exceeds it.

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
