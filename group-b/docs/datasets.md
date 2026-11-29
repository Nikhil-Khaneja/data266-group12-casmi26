# Private Kaggle datasets (register)

Every private Kaggle dataset the team uses, with its frozen version and checksums. Rules (TEAM_PLAN 4.2):
- A registered version is never re-versioned. New content goes into a **new dataset**, registered here first.
- In `kernel-metadata.json`, list datasets by slug. Before a notebook uses a dataset, check it against the SHA-256s here.
- Contents are public structures or our own derived files only. Nothing from the competition data, and no flag that reveals train membership (Kaggle 2.4b).

| Slug | Version | Owner | Who may use it | Contents | Status |
|---|---|---|---|---|---|
| `khanejanikhil/casmi26-external-pool` | v1 | Nikhil | everyone (Nikhil shares it with each Kaggle account) | COCONUT kept structures for the team pool (train 275,810 + COCONUT 445,103 = 720,913) | frozen |
| `khanejanikhil/casmi26-nk03-weights` | current | Nikhil | Track 1 | NK-04b weights (3 seeds) + `nk03_config.json` | in use (NK-04b, NK-05, NK-06) |
| `khanejanikhil/casmi26-wheels` | current | Nikhil | Track 1 | pinned wheels for the notebooks | in use |
| `khanejanikhil/casmi26-pubchem-doc` | v1 | Nikhil (PM) | Track 1 only, until Nikhil and the manager decide otherwise | PubChem-derived only: documentation-count table + PubChem-side structure list (T = 3) | **on hold** 2026-11-29: being rebuilt to pass the train-membership check (below) |

## casmi26-pubchem-doc v1
Source: NCBI PubChem FTP (CID-PMID, CID-Mass, CID-SMILES), downloaded 2026-11-28/29 on the GPU machine. Licence and NLM attribution: `docs/RULES_CHECK.md` (PubChem row). Build code: Nikhil's private repo, `gpu-dev` 6981248.

| File | Rows | Bytes | SHA-256 |
|---|---|---|---|
| `doc.parquet` (all PubChem CIDs with at least 1 PMID: 2,590,686 CIDs -> 2,423,307 inchikey14; no join to train, GPU_DEV confirming) | 2,423,307 | 42,498,729 | `e05390b438aba86581b8f829dc2642a521153fcffc331f53cff5b654d862fe82` |
| `add_T3_all.parquet` | about 540,716 (PubChem-side filters only, no flag columns) | pending | pending (GPU_DEV rebuild) |
| `SOURCES.json` | | | `f4f1fa4275f8ead5831726fcc1a87f8c1163742d2b98b5452e2c37013a441a93` |
| `README.md` | | | `5f2ccb9d755cae42987db69729b09f60c942f8b1c8c5cd2fa1b0ca090bc51c0d` |

**Withdrawn before upload (2026-11-29):** the first `add_T3.parquet` (480,592 rows) excluded train and COCONUT keys. Subtracting it from the PubChem-side list would reveal which documented structures are in train, so it failed Kaggle 2.4b. It is not registered and must not be uploaded. The rebuild keeps only PubChem-side filters; the notebook drops keys already in the pool at run time. `SOURCES.json` and `README.md` hashes stand unless the rebuild changes them.

With the rebuilt list, the Track 1 pool still grows from 720,913 to 1,201,505 structures (NK-07). The team pool stays at 720,913.
