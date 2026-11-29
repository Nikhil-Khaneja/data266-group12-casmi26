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
| `khanejanikhil/casmi26-pubchem-doc` | v1 | Nikhil (PM) | Track 1 only, until Nikhil and the manager decide otherwise | PubChem-derived only: documentation-count table + structures added to the pool (T = 3) | registered 2026-11-29; upload pending a train-membership check |

## casmi26-pubchem-doc v1
Source: NCBI PubChem FTP (CID-PMID, CID-Mass, CID-SMILES), downloaded 2026-11-28/29 on the GPU machine. Licence and NLM attribution: `docs/RULES_CHECK.md` (PubChem row). Build code: Nikhil's private repo, `gpu-dev` 6981248.

| File | Rows | Bytes | SHA-256 |
|---|---|---|---|
| `doc.parquet` | 2,423,307 | 42,498,729 | `e05390b438aba86581b8f829dc2642a521153fcffc331f53cff5b654d862fe82` |
| `add_T3.parquet` | 480,592 | 17,486,686 | `3a898903fc31e2a8b59ed0920169fff341482d50e589c29c0906668f58d599b7` |
| `SOURCES.json` | | | `f4f1fa4275f8ead5831726fcc1a87f8c1163742d2b98b5452e2c37013a441a93` |
| `README.md` | | | `5f2ccb9d755cae42987db69729b09f60c942f8b1c8c5cd2fa1b0ca090bc51c0d` |

With `add_T3`, the Track 1 pool grows from 720,913 to 1,201,505 structures (NK-07). The team pool stays at 720,913.
