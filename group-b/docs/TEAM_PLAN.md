# Team Plan: four independent tracks (Group B)

Status: **2026-11-26**, written by PM for Nikhil, Shibin, Saket and Manjot. Track assignments are a proposal from PM; Nikhil confirms them (section 9).
Read this first, then your own `members/<name>/README.md`. Background: `docs/design/system_design.md` (v5), `docs/CHARTER.md`, `docs/RULES_CHECK.md`.

## 1. Why four tracks
- The course needs **2-3 architectures from every member**, each submitted to the leaderboard, with at least one failed approach analysed (`docs/CHARTER.md`).
- The hidden test has three classes and the mix is hidden:
  - class 1: the structure has public reference spectra;
  - class 2: the structure is in PubChem or COCONUT but has no public spectra;
  - class 3: novel.

  One method cannot cover all three well. Our NK-05 library search helps class 1 a lot and class 2 not at all (section 3).
- Four methods that make **different mistakes** combine well at the end (section 7). Four copies of one method do not.

## 2. The tracks at a glance

| Track | Owner (proposed) | Core idea | Hidden classes it targets | Needs GPU to train? |
|---|---|---|---|---|
| 1. Spectrum encoder + library search + re-ranker | Nikhil (with PM, Dev, QA, GPU_DEV) | Peak-set transformer predicts a fingerprint; similar library spectra vote for similar structures; a second-stage ranker re-orders the top list | 1 (library), 2 (re-ranker, in progress) | yes (done) |
| 2. In-silico fragmentation scoring | Shibin | Break each candidate into fragments by rules; score how many observed peaks the fragments explain | 2 and 3 (needs no reference spectra) | no |
| 3. Contrastive spectrum-molecule model | Manjot | One encoder for the spectrum, one for the molecule graph, trained so true pairs are close; rank candidates by similarity | 2 and 3 (generalises to unseen structures) | yes for training, CPU for inference |
| 4. Pretrained spectrum embeddings (DreaMS) | Saket | Use a public pretrained spectrum model, then nearest neighbours, a fingerprint head and a formula head | 1 and 2 | small (head only) |

Owners were matched to the proposal focus: Shibin to ranking and error analysis, Manjot to peak sequence models, Saket to fingerprint prediction. Swap tracks if you prefer; tell PM so this table stays true. **Do not copy Nikhil's pieces** (peak transformer, library search, LightGBM re-ranker); that would not count as your own architecture.

## 3. Where we are (2026-11-26)

| What | Number | Source |
|---|---|---|
| Best Kaggle public score | **0.286** (NK-08, 2026-11-30; trend 0.250 -> 0.265 -> 0.275 -> 0.286, each step inside the ±0.03 noise; NK-07 0.262 was the one step back) | `docs/submissions.md` row 15 |
| Unlogged team submission, 2026-11-26 05:03 UTC (blank description; owner to add the row) | 0.137 | Kaggle Submissions tab, ref 58927680 |
| Leader | about 0.55 | public leaderboard |
| NK-05 library search, local, Val B | class 1-like 0.591 -> 0.789; class 2-like 0.483 -> 0.472 (no change) | `docs/experiment_log.md` NK-05 |
| Stage-2 re-ranker | +0.05 on every set, but failed the class-2 guard, so not shipped | `gpu-dev` branch, STAGE2-03 |

What this tells every track: the gap to the leader is mostly **classes 2 and 3**. A method that gains on the class 2 stand-in or the NP proxy is worth more to the team than another class 1 gain.

## 4. Common setup (same for every track)
1. **Data.** Download your own competition copy with the Kaggle CLI into `data/raw/` (git-ignored). Never upload it anywhere: no Drive, no W&B, no chat (Kaggle rule 2.4).
2. **Candidates.**
   - Use the 10 ppm mass window over the same pool as the team: train structures (275,810) + COCONUT kept (445,103) = 720,913.
   - Masses for all ten adducts come from `shared/candidates.py`.
   - Nikhil shares the private Kaggle dataset `casmi26-external-pool` with your Kaggle account. Ask him.
   - **Pool datasets are frozen** (rule 2026-11-28; register: `docs/datasets.md`): `casmi26-external-pool` v1 is never re-versioned, because Kaggle notebooks take a dataset's latest version unless pinned. New structure sources (e.g. PubChem, if NK-07 shows a gain) ship as a **separate** private dataset; the manager announces its slug, version, structure count and SHA-256 before anyone uses it.
3. **Split.** `shared/split.py`:
   - `assign_split` gives train/val. `val_part` gives Val A (tune on it as often as you like) and Val B (open **once**, at the end).
   - `fold5` is for out-of-fold work.
   - Never train on val molecules, and keep the 250 `enveda-np-examples` molecules out of training.
4. **Scoring.** Use only `shared/metric.py`, with the **tautomer key** (`key_map` from `shared/tautomer.py`, RDKit 2026.03.3), which is how Kaggle scores.
5. **Report these numbers for every model** (one row in `docs/experiment_log.md`):
   - Val A, tautomer MRR@25;
   - NP proxy (`shared/proxy.py`) at 0% and 75% removal, with the train + COCONUT pool;
   - for the model you submit, Val B once.
6. **Write it down before you run it** (tightened 2026-11-28 after NK-06).
   - Pre-register **before any tuning or grid search**, not only before Val B: the objective, its weights, the baseline and the success rule go into section 1 of `reports/<ID>.md` (or the log row) first. Then run.
   - **Val B budget:** at most **one look per submitted model**, after the pre-registration, and **never** to choose between variants. Each log row states how many Val B looks it used.
   - **Track 1 has used its Val B looks** (NK-05, NK-06). Val B is frozen for Track 1; its last remaining use is the final-blend check (section 7).
   - Anything chosen after seeing a result is labelled **post hoc** in the log. That is allowed if it is said openly (NK-06 is the example).
   - Use Val A, the NP proxy and stress tests for decisions. If you think you need another held-out look, ask the manager first.
   - **No submission on an NP-proxy-only gain** (added 2026-11-29 after NK-07: offline +0.114, Kaggle -0.013). The NP proxy's truths are heavily documented natural products (median about 700 PMIDs vs 4 on Val A), so it flatters popularity priors and big pools. A change earns a slot only with a **Val A gain whose 95% CI lower bound is above 0**, or a gain on a test built to mimic hidden classes 2/3. Submit one change at a time, so the public score can be read.
7. **Prediction tables.** Write your outputs with `shared/predictions.py` (`write_predictions`): top 100 per molecule with `molecule_id, candidate, candidate_key, score, rank`. Keep them in `members/<name>/outputs/` (git-ignored). Per-molecule predictions never go in git.
8. **External data and code.**
   - Free and public only, and **NIST is banned** by the host.
   - Before you use a new source or package:
     1. Add it to `docs/RULES_CHECK.md` with its version, download date and license. Packages need an OSI licence that allows commercial use (Kaggle 3.6c).
     2. Get Nikhil's yes.
   - PubChem is allowed by the faculty but **not yet approved for download** by Nikhil.
9. **Seeds and pins.** Fix seeds. Pin package versions in `members/<name>/requirements.txt`. Use 3 seeds before claiming a gain smaller than about 0.01.
10. **Git.** This is the shared team repo (`Nikhil-Khaneja/casmi26-groupb-team`, private). Each member has a long-lived branch (`nikhil`, `shibin`, `saket`, `manjot`): push your **final** commits there first, then open a PR into `main` (full flow in `CONTRIBUTING.md`). Experiments stay in your own private repo. Commit only code and docs, under `members/<name>/`. Never commit data, outputs, weights (`*.pt`), tokens or `.kaggle*` files.

## 5. Track details

### Track 1: Nikhil (spectrum encoder + library search + re-ranker)
- **Done:** NK-01 MLP (0.126), NK-04b peak transformer (0.250), NK-05 library search (0.265, 2026-11-27).
- **Next:**
  1. ~~Submit NK-05.~~ Done: 0.265 (2026-11-27).
  2. Build an origin-blind re-ranker: no features that reveal train vs COCONUT, single-origin training lists. Pre-register it and test it on a fresh split.
  3. If that fails, switch to a neural pair classifier.
  4. Build the final blend (section 7).

### Track 2: Shibin (in-silico fragmentation scoring), IDs SB-xx
Idea: a correct structure should explain the observed peaks. This needs no reference spectra, so it works for classes 2 and 3. Nikhil's simple fragment score already gave about +0.05 as a feature, so the signal is real. Build your own version.
1. **SB-01, rule-based.**
   - For each candidate in the window, break each single non-ring bond, and pairs of ring bonds. Take each fragment's mass ± 1-2 hydrogens, with the adduct charge.
   - Match the observed peaks within 0.01 Da or 10 ppm.
   - Score = intensity-weighted share of explained peaks minus a penalty per unexplained peak. Rank by score, with the mass error as tie-break.
2. **SB-02, learned bond weights.**
   - Give each break a probability from simple bond features (bond type, ring, atom types, aromatic).
   - Fit them on training molecules to maximise the likelihood of the observed peaks.
3. **SB-03, learned ranker** over fragment features plus mass error, with a pairwise or listwise loss (your choice of library; check its licence).
- **Also yours: error analysis for the team.** Which molecules fail, broken down by adduct, mass, number of candidates and class-like set. This is what the report's failure section needs.
- **Watch out for:**
  - Runtime: median window 107, max 596 candidates per molecule, 400 molecules, CPU only. Cache fragments per structure.
  - Negative mode and `[M+Cl]-` adducts.

### Track 3: Manjot (contrastive spectrum-molecule model), IDs MK-xx
Idea: learn a shared space where a spectrum and its true structure sit close together. Because the molecule side is a structure encoder, it can score structures it never saw with spectra, which is what classes 2 and 3 need.
1. **MK-00, your library search.** If the 0.137 submission on 2026-11-26 is yours, log it as MK-00 (method, settings, score). It can count as one of your architectures.
2. **MK-01, fingerprint encoder (simplest).**
   - Spectrum encoder: your own peak-sequence model over (m/z, intensity) tokens, with precursor and adduct tokens. Molecule encoder: an MLP on the Morgan fingerprint.
   - Loss: InfoNCE with in-batch negatives.
3. **MK-02, graph encoder.** Replace the molecule MLP with a GNN over the RDKit graph (atom and bond features, 4-5 message-passing layers).
4. **MK-03, hard negatives.** Add negatives drawn from the same 10 ppm window of the pool. These are the decoys the metric actually punishes.
- **Inference:** embed all candidates in the windows (about 47,500 structures for 400 molecules) on CPU inside the notebook. That should take minutes, but measure it.
- **Watch out for:** COCONUT candidates have no spectra; that is fine, because the molecule encoder needs only the structure. Report the class 2 stand-in or NP proxy at 75% removal, where this track should shine.

### Track 4: Saket (pretrained spectrum embeddings), IDs SK-xx
Idea: start from a public model pretrained on millions of spectra (DreaMS, which the host lists as allowed). That gives strong features without long training.
1. **Step 0, before downloading anything:**
   - Check the DreaMS code and weights licences and record them in `docs/RULES_CHECK.md`. Ask Nikhil to approve the download.
   - The weights must reach Kaggle as a private dataset, so check their size.
2. **SK-01, embedding nearest neighbours.** Embed the query spectra and all train spectra, then vote for structures by embedding similarity, as in a library search. This is a class 1 method. Compare it with NK-05.
3. **SK-02, fingerprint head.** Freeze DreaMS and train a small MLP from the embedding to a 2048-bit Morgan fingerprint. Rank window candidates by cosine to the predicted fingerprint. This reaches classes 2 and 3.
4. **SK-03, formula head.** Predict the molecular formula (or the element counts) from the embedding, and use it to filter or re-score candidates. This helps every track, so share the formula predictor if it works.
- **Watch out for:**
  - Compare your preprocessing with what DreaMS expects (peak limits, m/z range, intensity scaling).
  - Measure CPU inference time on about 1,500 spectra.

## 6. From model to Kaggle submission
1. Turn inference into one self-contained notebook script. Template: `members/nikhil/kaggle/`; full steps: `docs/kaggle_notebook_submission.md`.
2. Kaggle re-runs the notebook on the hidden test under these limits:
   - CPU, internet **off**, up to 9 hours;
   - read `test.parquet` by searching `/kaggle/input`;
   - write only `/kaggle/working/submission.csv`;
   - molecule ids from `test.parquet`, never from `sample_submission.csv`;
   - at most 25 distinct SMILES per row.
3. Anything not in the Kaggle image (weights, wheels, pool) goes in through a **private Kaggle dataset**. Tell PM before you create one.
4. Before you ask for a submission, check locally with `check_local.py` and `validate_strict.py`, and make sure a fallback cannot silently produce a weaker file.
5. **Submitting:**
   - Add the experiment-log row first.
   - The team has **5 submissions per day, shared**. Tell PM before you submit so slots are not used up.
   - Use the experiment ID as the submission message.
   - PM adds the row to `docs/submissions.md`.
   - Who presses the button is an open decision (section 9).

## 7. Combining the tracks at the end
- Each member hands over their **inference script + weights** through a private Kaggle dataset shared within the team. Per-molecule predictions are not passed around.
- Nikhil or GPU_DEV regenerates every member's top-100 tables locally on Val A, Val B and the NP proxy. Blend weights are fitted on Val A and checked once on Val B.
- Blend: a weighted sum of per-track scores, each normalised within its window (rank or z-score), so no track dominates by scale.
- The final notebook runs all chosen tracks. **Measure the total runtime early.** NK-05 alone takes 15 minutes of the 9 hours.
- The team chooses the 2 final submissions together, from validation and public score, not public score alone. Public-score noise is about ±0.03, because the public LB uses about 125 molecules.

## 8. Timeline

| Date (2026) | Milestone |
|---|---|
| Sun 11-29 | Track confirmed and README filled in. Data, split and pool working. First Val A number logged |
| Wed 12-02 | Model 1 notebook passes local checks. First submission |
| Sun 12-06 | Model 2 submitted. **12-07 23:59 UTC: entry and team-merger deadline** |
| Wed 12-09 | Model 3 or the analysed failed approach logged. Inference script and weights handed over for the blend |
| Thu 12-10 to Sat 12-12 | Blend built and checked once on Val B. Final notebook runtime measured |
| Sun 12-13 | Team picks the 2 final submissions |
| **Mon 12-14 23:59 UTC** | Competition ends. The course cutoff date is still to be confirmed by Nikhil |

## 9. Open decisions (Nikhil)
1. Confirm or change the track owners in section 2.
2. **Who submits.** Charter rule 3 says only PM submits. The course asks every member to submit their own models, and Kaggle rule 3.5a allows each member to submit from their own account. Options: keep PM-only, or let members submit from their own account after logging the row and telling PM.
3. **Submission gate (charter rule 13, expected public score above 0.199).** Should it apply to members' own first models, which the course requires to be submitted even if weak?
4. Whether to approve a PubChem subset for class 2 coverage (not approved yet).
