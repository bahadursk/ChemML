# Glossary

*Terms are added as the chapters that use them are published.*

**Canonical SMILES** — the single SMILES string a toolkit chooses for a structure, so that identical molecules always produce identical text. Canonical within one toolkit and version, not across toolkits.

**Connection table** — the atom-and-bond listing at the heart of a MOL or SDF file.

**Descriptor** — a number computed from a structure that captures one aspect of it, such as its size, polarity or flexibility.

**Isomeric SMILES** — a SMILES string that records stereochemistry, using `@`/`@@` for tetrahedral centres and `/`/`\` for double-bond geometry.

**Molecular graph** — the representation underlying everything in this book: atoms as nodes with features, bonds as edges with features.

**Sanitisation** — RDKit's set of checks and corrections applied when a molecule is read: valence checking, ring perception, aromaticity perception and more.

**SMARTS** — a pattern language for querying molecular structure, as SMILES is a language for naming it.
