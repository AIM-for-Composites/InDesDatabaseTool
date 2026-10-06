# AIM composites knowledge graph

Built 1 Oct 2026 from a snapshot of the AutonomousAgent Space's database (taken 20:15–21:15 UTC through the Space's read-only Database page).

> **The data files are not in this branch.** `snapshot_rows_20261001.csv`,
> the files `build_kg.py` writes from it (`nodes.csv`, `relationships.csv`,
> `graph.graphml`, `kg-data.json`) and the offline explorer page are database
> content and are kept out of the repository. `stats.json` has the counts of
> the 1 Oct build. Ask Mathias for the snapshot.

## What is in it

| | Count |
|---|---|
| Measured values (rows) | 34,768, of which 22,174 verified (`status = ok`) |
| Materials | 2,973 (1,500 composites, 1,016 polymers, 457 fibers) |
| Properties (after merging spelling variants) | 7,555 |
| Source documents | 594 |
| Manufacturers | 372 |
| Polymer families / fiber families | 45 / 24 |

The other 12,594 values are flagged: 9,766 graph-read estimates, 1,422 unit checks, 1,210 not found in the PDF text, 180 out of range and 16 empty. They are in the graph with their status, so they can be filtered out.

## Shape

```
(Material)-[:HAS_MATRIX]->(Polymer)        composites
(Material)-[:HAS_FIBER]->(Fiber)           composites
(Material)-[:IS_A]->(Polymer | Fiber)      neat polymers and bare fibers
(Material)-[:MADE_BY]->(Manufacturer)
(Material)-[:HAS_MEASUREMENT]->(Measurement)-[:OF_PROPERTY]->(Property)-[:IN_CATEGORY]->(Category)
                               (Measurement)-[:REPORTED_IN]->(Source)
```

Each `Measurement` keeps the value as printed, the unit, the SI value, the test condition, the status, whether it came from text or a figure, and the page. That is what makes every number traceable to a document and page.

## Files

| File | What it is |
|---|---|
| `nodes.csv`, `relationships.csv` | The full graph in Neo4j import format (also readable by pandas, NetworkX, Memgraph). |
| `load_neo4j.cypher` | Load script and three example queries. |
| `graph.graphml` | The graph without the individual measurements (edges carry counts). Opens in Gephi or Cytoscape. |
| `kg-data.json` | The data file behind the interactive explorer. |
| `snapshot_rows_20261001.csv` | The raw rows the graph was built from. |
| `build_kg.py` | Rebuilds everything from the rows. The family rules and property synonyms are at the top. |
| `export_from_space.py` | How the snapshot was pulled from the Space (Playwright, read-only). |

## What was inferred, and how far to trust it

- **Polymer and fiber families are assigned by rules, not by the agent.** `build_kg.py` matches the reported matrix and fiber text (then the material name) against a list of patterns: "PolyEtherEtherKetone (PEEK)", "peek" and "Victrex 450G" all become PEEK. 2,645 of 2,973 materials get at least one family. The rest (adhesive films, blends, vaguely named materials) stay in the graph without a family link. Expect some wrong assignments at the edges.
- **Property names are merged only for obvious variants**: case, British spelling, trailing abbreviations such as "(Tg)", and a short synonym list (Young's modulus = tensile modulus, UTS = tensile strength, strain at break = elongation at break…). There are still 7,555 distinct names, most used once or twice. A proper property vocabulary would cut that down a lot.
- **No DOIs.** The Space's tables expose only the PDF file name for each source, so a source's title is reconstructed from the file name.
- **Process conditions are not nodes.** The database stores them only as free text in `test_condition`, so the graph cannot tell two processing routes of the same material apart.
- **The snapshot is slightly short.** The agent was ingesting during the export; about 900 of the newest composite rows are missing.
