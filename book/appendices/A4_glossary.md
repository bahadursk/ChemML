# Glossary

Terms are defined as this book uses them, with the chapter that introduces each one. Where a word is used loosely in the literature, the entry says so, because several of the field's longest arguments are disagreements about definitions rather than about facts.

## Representing molecules

**Applicability domain** (Chapter 16) — the region of chemical space in which a model's error has actually been measured. A domain rule is a computable test for membership: leverage, nearest-neighbour similarity, ensemble disagreement. A rule that has not been checked against held-out errors is a disclaimer, not a domain.

**Canonical SMILES** (Chapter 1) — the single SMILES string a toolkit chooses for a structure, so that identical molecules always produce identical text. Canonical within one toolkit and version, not across toolkits.

**Connection table** (Chapter 3) — the atom-and-bond listing at the heart of a MOL or SDF file.

**Descriptor** (Chapter 6) — a number computed from a structure that captures one aspect of it, such as its size, polarity or flexibility.

**Fingerprint** (Chapter 11) — a vector, usually binary, recording which substructures a molecule contains. *Hashed* fingerprints such as Morgan map an unbounded set of substructures onto a fixed number of bits, so a set bit does not identify one substructure; *keyed* fingerprints such as MACCS have one fixed meaning per bit.

**InChI and InChIKey** (Chapter 2) — a layered canonical identifier and its fixed-length hash. The first block of an InChIKey encodes the skeleton, the second the stereochemistry and isotopes, so two compounds sharing the first block are stereoisomers of each other.

**Isomeric SMILES** (Chapter 1) — a SMILES string that records stereochemistry, using `@`/`@@` for tetrahedral centres and `/`/`\` for double-bond geometry.

**Molecular graph** (Chapter 1) — the representation underlying everything in this book: atoms as nodes with features, bonds as edges with features.

**Morgan / ECFP** (Chapter 11) — a circular fingerprint built by iteratively hashing each atom's environment out to a given radius. "ECFP4" and "Morgan radius 2" describe the same construction, counted in bonds and in iterations respectively.

**Sanitisation** (Chapter 1) — RDKit's set of checks and corrections applied when a molecule is read: valence checking, ring perception, aromaticity perception and more.

**Scaffold** (Chapter 12) — the ring systems of a molecule plus the linkers between them, with side chains removed. The Bemis–Murcko definition is the common one and is a convention, not a chemical truth.

**SMARTS** (Chapter 2) — a pattern language for querying molecular structure, as SMILES is a language for naming it.

**Standardisation** (Chapter 4) — the pipeline that makes two records of the same compound comparable: strip salts and solvents, neutralise charges, choose a canonical tautomer, normalise functional-group drawing.

**Tautomer** (Chapter 4) — one of several structures interconverting by the movement of a proton and a double bond. Which one a database stores is a recording convention; which one is present in water is chemistry, and the two are often different.

## Measuring and modelling

**Activity cliff** (Chapter 11) — a pair of compounds whose structures are very similar and whose activities are very different. Cliffs are where similarity-based prediction fails by construction, and a dataset's cliffs set a floor on achievable error.

**Baseline** (Chapter 13) — the simplest thing that could have been done instead: predicting the mean, or predicting from the single descriptor a chemist would have guessed. A score reported without one is uninterpretable.

**Calibration** (Chapter 20) — the agreement between predicted probabilities and observed frequencies. A model can rank perfectly (high ROC AUC) and be badly calibrated, and vice versa.

**Conformal prediction** (Chapter 22) — a procedure that converts a point prediction into an interval with a guaranteed average coverage, by calibrating on held-out residuals. The guarantee is *marginal*: coverage holds on average over the calibration distribution, not for every subgroup.

**Cross-validation** (Chapter 13) — repeated fitting on subsets of the training data to estimate error without touching the test set. Leaks if any preprocessing step is fitted outside the loop.

**Headroom** (Chapter 26) — the distance between a trivial baseline and the ceiling set by the data's own noise. A benchmark whose headroom is smaller than its resolution cannot distinguish methods, whatever the leaderboard shows.

**Leakage** (Chapter 19) — any route by which information about the test set reaches the model: duplicate compounds across the split, preprocessing fitted on all the data, hyperparameters chosen on the test set, or a near-duplicate series split across train and test.

**Noise floor** (Chapter 22) — the error a perfect model would still make, set by the reproducibility of the measurement. For aqueous solubility, cross-laboratory reproducibility is about 0.54 log units.

**QSAR / QSPR** (Chapter 13) — a quantitative structure–activity or structure–property relationship: a model mapping molecular structure onto a measured quantity.

**Resolution** (Chapter 26) — the smallest performance difference a benchmark can distinguish, computed from the standard deviation of the *paired* difference between two models across splits. On this book's solubility benchmark a single split resolves 0.12 log units.

**Scaffold split** (Chapter 19) — a split that puts whole scaffold families on one side or the other, so that the test compounds are structurally distinct from the training ones. Costs 37–43 % on this book's dataset, almost independently of model family.

**y-randomisation** (Chapter 19) — shuffling the labels and refitting, repeatedly, to measure how much apparent skill the modelling procedure manufactures from nothing. A model whose real score sits inside its own randomised distribution has not learned anything.

## Machine-learning machinery

**Active learning** (Chapter 25) — choosing which compounds to measure next using the current model. The right selection rule depends on the objective: greedy selection finds good compounds and makes a poor model; uncertainty sampling does the reverse.

**Embedding** (Chapter 24) — a fixed-length vector representation learned from data rather than computed from a formula. Its quality is measured by *probing* (can simple properties be read off it?) and by downstream performance at small label budgets.

**Ensemble spread** (Chapter 16) — the disagreement between the members of an ensemble, used as a cheap uncertainty estimate. Correlates with error when the error comes from model uncertainty and not when it comes from measurement noise.

**Graph neural network** (Chapter 17) — a model that passes messages between neighbouring atoms and reads out a molecule-level vector. Expressive power is bounded by the Weisfeiler–Leman test, which is why some structurally distinct molecules are indistinguishable to it.

**Mode collapse** (Chapter 25) — a generator or optimiser reporting many molecules from a single region of chemical space. Maximising a smooth score over a discrete space does this by default.

**Pretraining** (Chapter 24) — learning a representation from unlabelled structures before any labels are used. Helps most where labels are scarcest and least where a descriptor already encodes the physics.

**Pretext task** (Chapter 24) — the self-supervised objective used for pretraining, such as predicting a masked substructure. A pretext task that can be solved perfectly by a shortcut teaches the shortcut; the first diagnostic is always the accuracy on the task itself.

**Reward hacking** (Chapter 25) — an optimiser exploiting the difference between the score and the goal. In molecular design it usually appears as an excursion to the edge of the model's domain, where a learned monotone rule is extrapolated past anything it was tested on.

## Practice

**FAIR** (Chapter 26) — findable, accessible, interoperable, reusable. In practice: a DOI, an open licence, a machine-readable manifest and a repository someone else can clone and run.

**Enrichment factor** (Chapter 21) — how many times more actives a ranked list contains in its top *x* % than random selection would. Dominated by the decoy set: property-matched decoys cut it by a factor of two or more on the same model.

**Manifest** (Chapter 23) — a file listing every data file with its content hash, source and licence, so that "we used the public data" becomes a checkable statement.

**Model card** (Chapter 23) — a short structured record of what a model predicts, on what data, how well, within what domain, and where it should not be used. Its nulls are the informative part.

**Provenance** (Chapter 23) — the record of where each number came from: which data, which code, which versions, which seed. Reproducibility is a property of provenance, not of good intentions.
