# Preface

A molecule is a physical thing, and a model is a claim about it. Most of the trouble in computational chemistry happens in the space between the two: in a string that was spelled two different ways, a descriptor that quietly depended on how a structure was drawn, a split that let a compound sit in both the training and the test set, a prediction that was reported without saying how far outside the data it reached. The chemistry in those failures is ordinary. What makes them expensive is that nothing complains. The code runs, the figure looks fine, the correlation coefficient is high, and the decision that follows is wrong.

I wrote this book because I kept meeting that gap in my own work and in my students'. There is no shortage of material that shows how to call a toolkit, and no shortage of papers describing models that work. What is harder to find is a path that starts at a SMILES string and ends, without any step being skipped, at a model you would be willing to defend — including the parts that are tedious: standardising salts and tautomers, deciding what a descriptor really measures, choosing a split that is honest about the question you are asking, and saying out loud where your model should not be trusted.

The book assumes you can write basic Python: variables, lists, dictionaries, loops and functions. It assumes you know the chemistry of an undergraduate degree. It does not assume that you have used RDKit, scikit-learn or any machine-learning library before, and it does not assume any mathematics beyond what a chemistry course contains. Every page is a Jupyter notebook. You can read it on the website, or press the launch button at the top of any chapter and run it in your browser with nothing installed. Every number, table and figure you see was produced by running the code printed beside it.

## How the book is organised

Seven modules take you from text to research practice.

- **Module 1, Molecular Representation and Chemical Data,** teaches the languages molecules are written in — SMILES, InChI, SMARTS, connection tables — and what it takes to turn a column of structures from a public database into data you can trust.
- **Module 2, Cheminformatics Toolkits and Molecular Featurisation,** is RDKit in depth: sanitisation, descriptors in two and three dimensions, conformers, substructure search, reactions, and featurisation pipelines built so that they can be repeated.
- **Module 3, Descriptors, Fingerprints and Chemical Space,** covers the numbers themselves: what each descriptor family measures, how drug-likeness filters came about and how far they should be believed, how fingerprints and similarity work, and how to map and sample a chemical space.
- **Module 4, QSAR and QSPR Modelling,** builds models: baselines, linear models and regularisation, tree ensembles and kernels, and the discipline of training, validation and testing, ending with worked solubility and activity models and an explicit applicability domain.
- **Module 5, Modern ML and Validation for Molecules,** explains graph-based and pretrained models in concept and mechanics, asks honestly when they beat a descriptor baseline and when they do not, and then gives validation the long chapter it deserves: scaffold splits, leakage, y-randomisation, metrics and interpretability.
- **Module 6, Applied Cheminformatics, Reliability and Ethics,** puts it to work in virtual screening and hit triage and in ADMET prediction, then turns to reliability, reproducibility, regulatory expectations, data provenance, bias and the ethics of letting a model choose what gets made.
- **Module 7, Research Frontiers,** reaches current practice: foundation models for molecules, generative design and closed-loop discovery, and what the field is learning about benchmarks, reporting and open science, with worked examples and references to open-access papers.

Each chapter carries a track badge — 🔵 foundations, 🟠 working chemist, 🟣 research level — so you can see what it assumes before you start. Each one opens with why the topic matters, explains an idea, shows a small example, then a realistic one, and ends with a summary box and graded exercises. Worked answers are in Appendix A1.

## A word on honesty

Three habits run through every chapter, and they matter more than any particular method. Show the baseline you are beating. Say how the data were split and why. State where the model should not be used. A result reported without those three is not yet a result.

## Data, sources and reuse

All the text, code and figures here are mine and are openly licensed, so you may reuse them with attribution. Datasets are either generated in the notebook and labelled clearly as synthetic, or come from openly licensed public sources, credited where they are used and listed in Appendix A2. Research findings are described in my own words with citations to open-access papers wherever one exists, so that you can read the original rather than take my summary on trust.

I used an AI assistant to help draft text, code and illustrations. I checked every page, ran every program, and I am responsible for what is published here. If you find an error, please open an issue on the book's GitHub page so it can be corrected.

Then do the thing that actually teaches: change a number, break the code deliberately, and work out why the output moved.

*Dr. Bahadur Sk*<br>
*Koneru Lakshmaiah Education Foundation (KL Deemed to be University), 2026*
