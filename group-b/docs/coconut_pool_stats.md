# COCONUT candidate pool statistics

Built 2026-11-23 by GPU_DEV with `members/nikhil/pool/build_coconut.py` (Nikhil private repo) (the version before resumable chunks; same filters).
Source: COCONUT, November 2026, `coconut_csv_lite-11-2026.zip`, followed as CC BY 4.0 (credit: COCONUT,
https://coconut.naturalproducts.net). Changes: desalted, neutralized, mass 80-2000 Da, deduplicated on InChIKey14,
tautomer keys added. **All keys made with RDKit 2026.03.3** (scorer pin). Aggregates only.

| Step | Count |
|---|---|
| Rows in the CSV | 738,793 |
| SMILES parse failed | 4 |
| Isotope-labelled, dropped | 217 |
| Element outside the mass table, dropped | 198 |
| Mass outside 80-2000 Da, dropped | 1,771 |
| Kept rows | 736,603 |
| of which salts or mixtures (reduced to the largest organic fragment) | 4,208 |
| of which still charged after neutralization | 9,847 |
| Unique InChIKey14 = pool size | 475,521 |
| Charged structures in the pool | 5,681 |
| Tautomer key differs from the plain key | 48,624 |
| Tautomer canonicalization failed (plain key kept) | 1 |
| Unique tautomer keys | 471,138 (0.92% of structures are tautomer duplicates) |

Pool file: 19,007,715 bytes (plan estimate was 50 to 100 MB). Build time 1,287 s with 28 workers.

Mass quantiles (Da): 5% 200.1, 25% 326.1, 50% 421.2, 75% 594.3, 95% 1018.9.

| Mass bin (Da) | Structures |
|---|---|
| 0-200 | 23,491 |
| 200-400 | 187,302 |
| 400-600 | 147,640 |
| 600-800 | 48,544 |
| 800-1000 | 42,329 |
| 1000-1200 | 15,010 |
| 1200-1400 | 6,206 |
| 1400-1600 | 3,130 |
| 1600-1800 | 1,097 |
| 1800-2000 | 772 |

Pool structures inside a +/- 10 ppm window centered on each pool structure: median 36, 90th percentile 206, max 1,761.
This is weighted by the pool's own masses, so it is not the window size for test or proxy molecules.
Pool recall, window size and MRR@25 on the NP proxy are not measured yet (they need the NK-02 model).
Charged structures are stored with the formula mass of the ion; how to treat them in the mass window is open.
