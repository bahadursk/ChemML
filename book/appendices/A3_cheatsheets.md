# RDKit and scikit-learn Cheat Sheets

*Built up as the chapters are published; each entry appears once the chapter that teaches it is written.*

## Reading and writing structures

| Task | Call |
|---|---|
| SMILES to molecule | `Chem.MolFromSmiles(s)` — returns `None` on failure |
| Molecule to canonical SMILES | `Chem.MolToSmiles(m)` |
| Drop stereochemistry (deliberately) | `Chem.MolToSmiles(m, isomericSmiles=False)` |
| Make hydrogens explicit | `Chem.AddHs(m)` / `Chem.RemoveHs(m)` |
| Molecular formula | `rdMolDescriptors.CalcMolFormula(m)` |
| Stereocentres with labels | `Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)` |
| Split a multi-component record | `Chem.GetMolFrags(m, asMols=True)` |
| Adjacency / topological distance | `Chem.GetAdjacencyMatrix(m)` / `Chem.GetDistanceMatrix(m)` |
| Silence the parser's own messages | `RDLogger.DisableLog("rdApp.*")` |
