# External candidate pool plan: COCONUT and PubChem

Status: PLAN ONLY. Nothing has been downloaded. PM approves each download separately.
Author: GPU_DEV, 2026-11-23. Basis: charter rules 6 and 12, RULES_CHECK CORRECTION section.
"Verified" below means read from the source's own page on 2026-11-23. Everything else is marked ESTIMATE or UNVERIFIED.

## 1. Why
A train-only pool can only reach class 1 (structures with public reference spectra). Class 2 is "in PubChem/COCONUT
but no public spectra", so these two sources make class 2 reachable. Class 3 (not in PubChem) is mostly unreachable
with any lookup pool.

## 2. Sources

| | COCONUT | PubChem |
|---|---|---|
| Page | https://coconut.naturalproducts.net/download | https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/ |
| Version | November 2026 (verified) | files regenerated 2026-11-23 (verified); regenerated often, so record the date and checksum of our copy |
| File wanted | `coconut_csv_lite-11-2026.zip`, 191 MB (verified) | `CID-SMILES.gz`, 1.4 GB; `CID-Mass.gz`, 1.3 GB (verified, rounded sizes) |
| URL | https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip | listing URL above + file name |
| Content | CSV; docs list canonical_smiles, standard_inchi_key, formula among others. Header verified in our copy (40 columns) | CID-SMILES: CID, isomeric SMILES. CID-Mass: CID, formula, monoisotopic mass, exact mass (verified in README-Extras) |
| Molecules | 621,631 in the Aug 2024 release (verified); Nov 2026: 738,793 CSV rows in our copy | over 100 million (ESTIMATE) |
| Checksum | none on the page; we record our own SHA-256 | .md5 files not inspected; we record our own SHA-256 |

Not needed: COCONUT SDF files and the 31.91 GB SQL dump; `CID-InChI-Key.gz` (6.9 GB; we compute keys with RDKit for the
candidates we keep); PubChem titles and synonyms. Optional: `CID-Parent.gz` (521 MB) to map salts to parents.

## 3. Licenses

- **COCONUT: sources disagree, DECIDED 2026-11-23: follow CC BY 4.0.** The download page says CC0, no attribution required. The
  docs license page (https://steinbeck-lab.github.io/coconut/license.html) and the Zenodo record of the Aug 2024 release say
  CC BY 4.0. We credit COCONUT, name the license and state our changes in the report and the dataset description. Code is MIT
  (not used). The row is in docs/RULES_CHECK.md.
- **PubChem:** the terms were read by PM in a browser on 2026-11-23; see the PubChem row in docs/RULES_CHECK.md. (Our fetch tool
  could not render the pages.) In short, from PM: free to use, sources can carry their own license, NCBI itself places no
  restrictions but submitters may claim rights, and NLM should be acknowledged. The NLM web policies page (read by the fetch tool,
  last reviewed 2024-12-02) says the same on credit and third-party content. Download B is NOT approved yet.
- Both are free and public, which is what Kaggle rule 2.6 and the faculty answer need. Source rows are kept in RULES_CHECK.md.

## 4. Building the pools

Same conventions as the notebook core (`members/nikhil/kaggle/_core.py`): neutral monoisotopic mass, 10 ppm window, ten adducts.

1. **Mass range.** Read the neutral masses from `test.parquet` and train (local only) and pick one fixed range that covers
   them with margin. Starting guess 80 to 2,000 Da (ESTIMATE). The hidden test differs from the visible file, so the range
   must not be fitted tightly to the visible test.
2. **Cheap filters first, streaming.** Join CID-SMILES and CID-Mass on CID in chunks with polars; keep rows in range. Drop
   rows with elements outside the `MONO` table.
3. **RDKit normalization** (2026.3.3, pinned to the scorer), multiprocess: parse, drop failures, keep the largest organic
   fragment for salts, neutralize, recompute monoisotopic mass from the neutral structure, drop isotope-labelled
   structures. For PubChem run the same filters before the expensive steps.
4. **Deduplicate** on InChIKey14 (stereo does not count in the metric), keeping one SMILES per key.
   The scorer uses tautomer-canonicalized InChIKey14. Tautomer canonicalization of all PubChem is too slow to assume
   (ESTIMATE), so: full tautomer keys for COCONUT, and for PubChem only on the final candidates at inference, if runtime allows.
5. **Merge with the train pool**: train structure wins on a key collision; keep `source` flags (train / coconut / pubchem)
   so each source's contribution can be ablated and used as a ranking feature.

Order of work: COCONUT first (small, natural-product focus), measure, then decide about PubChem.

PubChem subset options, if COCONUT alone is not enough:
- P1: PubChem structures similar to natural products (NP-likeness score or COCONUT-scaffold match). Smallest pool.
- P2: full PubChem in the mass range with the elements filter. Highest reach, but a 10 ppm window may hold thousands of
  candidates per molecule (ESTIMATE), which hurts ranking and runtime.
Recommendation: P1 first. Decide on numbers, not in advance.

## 5. Storage format

`data/external/` (git-ignored through `data/*`): raw files in `raw/`, built pools in `pool/`, a `SOURCES.json` with URL,
size, SHA-256, download date and row counts at each filter step (aggregates only).

Pool file: Parquet, sorted by (mass, inchikey14), so `mass_window` works unchanged; columns `inchikey14` (string),
`smiles` (string), `mass` (float64), `formula` (string), `source` (uint8 bit flags); zstd, row groups of about 100k rows, so the notebook can
read only the mass ranges it needs. Read with pyarrow only (no polars on Kaggle). Fingerprints are not stored: they
are computed for the window candidates at inference, unless timing shows this is too slow.

Size: COCONUT pool roughly 50 to 100 MB; P2 roughly 5 to 10 GB (both ESTIMATE, to be replaced by measured values).
Local space: the two PubChem files are 2.7 GB compressed; 259 GB free on C: today.

## 6. Shipping as a private Kaggle dataset

- Contents: only our built pool files plus `SOURCES.json` and an attribution text. Built from public data only. No
  competition data: no train pool rows, no flags that reveal which structures are in train (`source` in the shipped file
  holds external sources only; the notebook builds the train pool itself and merges).
- GPU_DEV prepares the folder and `dataset-metadata.json` (id `khanejanikhil/casmi26-external-pool`, private). **PM creates
  the dataset and adds it to `dataset_sources`.** GPU_DEV does not run the Kaggle CLI.
- UNVERIFIED: current Kaggle per-dataset size limit, and read speed from `/kaggle/input`. Check before building P2.
- Runtime: notebook limit 9 h, about 400 molecules. Measure candidate loading and scoring time on the machine first;
  Kaggle CPU will be slower.
- The notebook must work without the dataset (train pool only), so a missing attachment cannot crash a submission.

## 7. How we measure it

On the NP proxy (`shared/proxy.py`, 250 enveda-np-examples molecules held out of training), same model, same seed:
train pool; train + COCONUT; train + COCONUT + PubChem subset. Report pool recall (is the answer in the window), median
window size, MRR@25 and recall@25, at removal shares 0 / 500 / 750.

Two cautions:
- **Removal must match the claim.** Today `make_pool_share` drops a molecule from the whole pool. With external pools, report
  two settings: removed from train pool only (class 2 reachable through COCONUT/PubChem) and removed everywhere (class 3).
- The 250 proxy molecules are common natural products, so COCONUT probably contains nearly all of them. The proxy is
  therefore optimistic about class 2; treat its gain as an upper bound.
A larger pool also adds wrong candidates, so class 1 can get worse. Always report the train-only result next to it.

## 8. Approvals requested from PM

| # | Request | Size | Depends on |
|---|---|---|---|
| A | Download COCONUT CSV lite (Nov 2026) | 191 MB | license row in RULES_CHECK |
| B | Download PubChem `CID-SMILES.gz` and `CID-Mass.gz` | 2.7 GB | result of A |
| C | Optional `CID-Parent.gz` | 521 MB | need shown while building B |
| D | Kaggle dataset creation (PM only) | measured after build | proxy result |

Also needed from PM: COCONUT license decision (section 3), and whether pool code goes in `members/nikhil/` or `shared/`.
