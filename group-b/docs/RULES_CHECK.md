# Rules Check (PM)

Every design rule or change is checked against two sources before it is accepted:
- **Course:** `DATA_266_Group_Project_Fall_2026.pdf` (and the group proposal PDF)
- **Kaggle:** the competition rules text for Enveda CASMI 2026 (rule numbers as in that text)

Status: OK = matches the source. TODO = not done yet. BLOCKER = must be fixed before work continues.
Last checked: 2026-11-20.

## Kaggle rules
| Rule | Source | Our status |
|---|---|---|
| Team max size 5 | Kaggle 2.1a | OK. Group B is 4. |
| Team must be officially merged before sharing code | Kaggle 3.5d, 3.6a | OK. Merge done (confirmed by Nikhil, 2026-11-20). Teammates may now be given repo access. |
| 5 submissions/day per team, 2 final submissions | Kaggle 2.2 | OK. In charter. Cadence still to plan. |
| One Kaggle account per person | Kaggle 3.5a | OK. Each member submits only under their own account. |
| No private code or data sharing with other teams | Kaggle 3.6a, 3.5d | OK. Group A is excluded. Repo is private. |
| Competition data is CC BY-NC, no redistribution | Kaggle 2.4 | OK. `data/` is git-ignored (checked with `git check-ignore`). |
| External data allowed if public and low-cost | Kaggle 2.6 | OK. Faculty confirmed 2026-11-23 (PubChem, COCONUT). Code Requirements page also allows external public data. Each source needs license, version and download date recorded here before use. TODO: PubChem, COCONUT entries. |
| External source: COCONUT (Nov 2026, `coconut_csv_lite-11-2026.zip`, about 191 MB, from coconut.s3.uni-jena.de) | Kaggle 2.6a/2.6b (free, public, equally accessible) | OK, download A approved by Nikhil 2026-11-23. License sources disagree (download page CC0; docs page and Zenodo CC BY 4.0). Decision: comply with CC BY 4.0 (credit COCONUT, name the license, state our changes, in report and dataset description). Record SHA-256 and download date in data/external/SOURCES.json. |
| External source: PubChem (CID-SMILES.gz, CID-Mass.gz, about 2.7 GB) | Kaggle 2.6a/2.6b | License wording READ by PM in a browser on 2026-11-23. PubChem Downloads page (updated 2026-03-26): "PubChem is a free to use database with most of the data readily available for download"; some contributors may restrict bulk download of some data sets; data sources can carry their own license, check provenance. NCBI Policies page: NCBI itself places no restrictions on use or distribution of the data, but some submitters may claim rights in part of it and NCBI cannot grant unrestricted permission; asks that NLM be acknowledged. Our use (structure and mass lists, non-commercial course project) fits; acknowledge PubChem/NLM in the report. Free and public, so Kaggle 2.6 is met. STILL NOT APPROVED to download: wait for COCONUT results and Nikhil's yes. |
| Pool dataset contents | Kaggle 2.4b | Only public structures. No competition data (no train rows, no flags that reveal train membership). Private dataset, PM creates it. |
| Open-source code used needs an OSI license that allows commercial use | Kaggle 3.6c, 2.5 | TODO. Check each pinned package. |
| Winner must provide reproducible code (MIT license) | Kaggle 2.5, 2.8 | Noted. Only matters if we win a prize. |

## Course requirements (DATA 266)
| Requirement | Source | Our status |
|---|---|---|
| Every member builds 2-3 architectures and submits to the leaderboard | PDF, Team Size | Planned in each member README. TODO per member. |
| Experiment log with baseline, changes, at least one failed approach | PDF G.3 | Template exists. Empty. |
| Valid baseline submitted, score documented | PDF G.1, G.2 | TODO. Nothing submitted yet. |
| Multiple submissions spread over the period, tracked, with evidence | PDF G.4 | TODO. Need a cadence. |
| Best result and improvement over our own baseline | PDF G.6 | TODO. Needs the baseline first. |
| Final report with contribution table | PDF, Team Size | TODO. |
| Final presentation, every member participates | PDF G.5 | TODO. |
| Peer review form from every member | PDF, Team Size | TODO. |
| Use the competition performance at the instructor's cutoff date | PDF G.4 | TODO. Cutoff date unknown. |

## Where to train and how to submit
- The rules text contains **no restriction on where models are trained** (laptop, Kaggle notebook, other). It only says a submission is "a model, notebook, prediction file, or other format as determined by the Sponsor" (Kaggle 3.18h); the format is set on the competition page.
- **CONFIRMED 2026-11-21: submissions are notebook-only.** A plain CSV upload is rejected (`400 Bad Request`, tried 3 times). Submit with: `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -f submission.csv -k <user>/<notebook> -v <version> -m "<experiment ID>"`. Each member's model therefore needs an inference notebook that reads `test.parquet`, runs the model, and writes `submission.csv`. Training can stay local. Still to learn from the first notebook run: internet on/off, runtime limit, how model weights get in (private Kaggle dataset), and whether the exclusion filter is rebuilt inside the notebook (plan: yes, from the competition train.parquet).
- Kaggle notebook compute limits are not in the rules text. Team plan: train locally, use a Kaggle notebook once if needed. Rule 2.4b still applies: competition data must not go to places outside the competition.

## Other facts
- **Competition final deadline: 2026-12-14 23:59** (from Kaggle's own competition listing; time zone not shown). Team merger deadline not seen.
- Course counting: the course counts 8 per group, and the instructor split the group into two Kaggle teams (Nikhil). The course cutoff is managed by Nikhil.
- Weights & Biases: allowed for metric numbers only. No competition data may be uploaded (Kaggle 2.4b).

## Facts confirmed from the real files (2026-11-20)
Source: `test.parquet` and `sample_submission.csv`, downloaded with the Kaggle CLI.
- Test set: 1,213 spectra from 400 molecules.
- Test `molecule_id` values are anonymous (like `m_005e53`), not InChIKeys.
- The adduct is given for every spectrum (7 distinct values).
- Submission: CSV with `molecule_id,smiles`, one row per molecule, 400 rows. The `smiles` cell holds 25 SMILES joined by `;` in the sample.

## CORRECTION 2026-11-22 (read from the competition Data and Overview pages)
- **The visible test.parquet is a placeholder drawn from train.parquet.** The Data page says: "the file you see is comprised of examples from the training dataset; it will be replaced by the hidden test set during re-run, and will be approximately the same size." So the overlap we called a "leak" is documented and intended. Option B, the exclusion list, the 106 missing structures and the 73.5% ceiling below were built on a wrong reading and need rework (see open decisions with Nikhil).
- **Code competition.** Submissions are notebooks that are RE-RUN on the hidden test. Requirements: CPU or GPU notebook up to 9 h, internet disabled, file named `submission.csv`. External public data and pretrained models are allowed.
- **Hidden test:** about 1,500 spectra of about 400 molecules, 1-16 spectra per molecule (median 3), all Bruker timsTOF. Ten adducts: [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Na]+, [M+K]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-, [M+Cl]-. Three classes: 1 = structure has public reference spectra, 2 = in PubChem/COCONUT but no public spectra, 3 = novel (not in PubChem). Class mix hidden. A pool built only from train structures can reach class 1 only.
- **Metric confirmed: MRR@25.** A guess is correct when RDKit tautomer-canonicalized (pinned 2026.03.3) InChIKey14 equals the answer's. Fewer than 25 guesses is allowed. A submission is rejected if a column is missing, it is empty, has nulls, repeats a molecule_id, or has more than 25 guesses for any molecule. Duplicates inside a row and line endings are not mentioned.
- Dates (all 23:59 UTC): entry and team merger deadline 2026-12-07, final submission 2026-12-14.
- Train library facts: enveda-180 (1.15M spectra, same timsTOF, synthetic drug-like), enveda-np-examples (1,151 spectra, 250 common natural products, same instrument and pipeline as the test), pluskal_ms2, riken, gnps, massbank, mona, spectraverse, msdial, drug_plus, masaryk. Use `collision_energy_ev` for collision energy.
- PM-00 (sanity notebook v1) got "Submission Scoring Error: incorrect format". Cause still unknown: it may be the file (CRLF, duplicate padding) or the notebook failing on the hidden test during the re-run.

## Test-spectra overlap (found 2026-11-20, decided 2026-11-21) - SUPERSEDED by the correction above
- Finding: all 1,213 test spectra appear exactly in `train.parquet` with structures (Dev's check; PM verified 20/20 sampled). The 400 test molecules have 2,536 train spectra, so 1,323 other spectra of the same molecules are also in train.
- Decision (Nikhil): option B. Do not exploit. Exclude the exact-match spectra from training. Reporting to the host/instructor is postponed until after the first models (Nikhil decides when).
- Check: Kaggle 3.8d (sponsor may disqualify for unfair practices) is the reason not to use a lookup. Course: a lookup would not be a model, so it would not meet G.3 or the 2-3 architectures requirement.
- OPEN: whether the 1,323 other spectra of the same molecules and the training structures as the candidate pool are intended. Ask the host when reporting.
- Public leaderboard on 2026-11-21: best 0.552, top 20 within 0.509-0.552, so nobody is near 1.0.

## Still unverified (needs the Kaggle Overview or Data tab, or `train.parquet`)
- The exact metric and the structure-matching rule (the proposal says MRR@25 on the first InChIKey block; not confirmed).
- Whether the order inside the `smiles` cell is the rank, and whether fewer than 25 is accepted.
- Whether hidden molecules appear in the training structures (decides the candidate approach).
- Training set size (the proposal says about 2.5M spectra, 275k molecules).
- Course cutoff, competition final deadline, team merger deadline.
