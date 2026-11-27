# Validation Checklist

Updated 2026-11-22. Sources: `docs/RULES_CHECK.md` (CORRECTION), `docs/CHARTER.md`, `docs/design/system_design.md` (note: parts of it predate the correction).

## 1. Leakage checks (run before trusting any local score)
Spectra of one molecule are near-duplicates, so any split by spectrum inflates scores.

| # | Check | Pass condition |
|---|---|---|
| L1 | Split is by molecule, group id = tautomer-canonical InChIKey14 (never spectrum id); use `shared/split.py` if you want to be blended | Each key lives in exactly one of train/val |
| L2 | No molecule on both sides: `set(train_keys) & set(val_keys)` | Empty |
| L3 | No duplicate structures across the split (same key after the same canonicalization; stereoisomers share InChIKey14 so they stay together) | Empty |
| L4 | No validation molecule used to fit anything: weights, scalers, vocab, stacker inputs, spectrum library | Fit on train only |
| L5 | Spectrum-library models exclude the query molecule's own spectra from the library | Verified in code |
| L6 | Stacker trained on out-of-fold base predictions only | No in-sample base predictions |
| L7 | Candidate pool built with `make_pool(pool, val_keys, "V-sim")`, the standard setting (answer removed from the pool with probability 106/400). V-in (always in pool) is optimistic, V-out gives 0 by construction | Setting named next to every reported number |
| L8 | Same mass tolerance and adduct handling in local validation and in the notebook (one shared function) | Same function used |
| L9 | Seeds fixed, split rule version recorded (`casmi26-split-v1`) | In the log row |
| L10 | Near-duplicate report: share of val molecules with a train molecule at Morgan Tanimoto >= 0.9 | Number reported |

**REMOVED / CHANGED by the 2026-11-22 correction:** the earlier idea that test spectra "leak" from train is wrong: the visible `test.parquet` is a documented placeholder. The 73.5% ceiling (294/400) and the exclusion list were built on that wrong reading. Do not cite the 73.5% ceiling as a fact until Nikhil/PM re-derive it. The hidden test has three classes (1 = public reference spectra, 2 = in PubChem/COCONUT only, 3 = novel); class mix hidden; a pool of train structures reaches class 1 only. So expect the public score to sit far below V-sim (NK-01: 0.415 local V-sim vs 0.126 public).

Gap rule: a local-vs-public gap is expected here because of the class mix. Report it per experiment and do not tune on local V-in. Investigate only a gap that differs from the one NK-01 showed.

Distribution caveat: validation includes other libraries, but the test is Enveda timsTOF only. Report the Enveda-180-only subset next to the overall number (NK-01's log row already does).

## 2. MRR@25 definition (confirmed on the Data/Overview pages; reference: `tests/reference_mrr.py`)
MRR@25 = (1/N) * sum_i [r_i <= 25] / r_i, where r_i is the 1-based rank of the correct structure. Outside the top 25 or absent = 0. N counts every hidden molecule, including any with no usable prediction.

| Molecule | Rank of truth | Contribution |
|---|---|---|
| m1 | 1 | 1.000 |
| m2 | 4 | 0.250 |
| m3 | absent | 0 |
| m4 | 2 | 0.500 |

MRR@25 = (1 + 0.25 + 0 + 0.5) / 4 = **0.4375**; recall@25 = 3/4. Rank 25 scores 0.04, rank 26 scores 0. The order inside the `smiles` cell is read as the rank order (A8: still to be confirmed; the 0.126 score for NK-01 is consistent with it).

Still ambiguous: duplicates inside a row (we count positionally, first occurrence wins; Kaggle does not say); public vs private leaderboard split.

## 3. Tautomer and InChIKey14 comparison
- Kaggle's match: RDKit tautomer-canonicalized (version **2026.03.3**) InChIKey14 equal to the answer's. First block ignores stereo, so stereoisomers match.
- Local metric must use the same pipeline (`shared/tautomer.py`) on truth and candidates, with the RDKit version recorded. `shared/tautomer.py` itself says to check that the local version agrees with the pinned one. The notebook wheel on Kaggle is a different version (2026.9.2 as written in the notebook doc): this matters only if a notebook computes keys for ranking, not for the scorer. Check and record both.
- Charges, salts, mixtures, isotopes: strip/neutralize by one documented rule; count RDKit parse failures and log them, never drop silently.
- Different molecules can share an InChIKey14: count collisions in train as a sanity check.
- Canonicalization is slow; cache keys (git-ignored).

## 4. Local validation protocol
- Hold-out by molecule, V-sim as the standard, V-in as an optimistic reference only.
- Report MRR@25, recall@25 and pool recall@all together; MRR cannot exceed pool recall.
- Bootstrap interval over molecules (the test has about 400).
- Do not tune on the public score alone (5/day, hidden test is small).
- Controlled comparison for G.3: every strategy on the same split file and metric.

## 5. Claims: status after the correction
| # | Claim | Status | Source |
|---|---|---|---|
| C1 | About 400 hidden molecules | CONFIRMED (about 1,500 spectra, 1-16 per molecule, median 3) | Data page |
| C2 | Up to 25 ranked structures; fewer allowed | CONFIRMED | Overview |
| C3 | No candidate list | OPEN: pool must come from train unless external data is allowed; faculty question pending | proposal; charter rule 12 |
| C4 | Metric MRR@25, 0 beyond 25 | CONFIRMED | Overview |
| C5 | Match on tautomer-canonical InChIKey14, RDKit 2026.03.3 | CONFIRMED | Overview |
| C6 | Format: `molecule_id,smiles`, one row per id, up to 25 SMILES joined by `;` | CONFIRMED; rejected if column missing, empty, nulls, repeated id, more than 25 | Overview + sample file |
| C7 | About 2.5M train spectra, about 275k molecules | PARTLY: Enveda-180 is 1.15M; total not rechecked | Data page |
| C8 | Only competition data | NOT a rule: external public data and pretrained models are allowed; our charter rule 6 is a team choice, paused pending Nikhil's faculty question | Data page |
| C9 | 5 submissions/day, 2 final | Charter says verified | charter |
| C10 | Deadlines | Entry/merge 2026-12-07, final 2026-12-14 (23:59 UTC). Course cutoff UNKNOWN | RULES_CHECK |
| C11 | Notebook-only, re-run on hidden test, internet off, 9 h, `submission.csv` | CONFIRMED (CSV upload = 400) | Overview + PM |
| C12 | Duplicates within a row, line endings | NOT mentioned by Kaggle | Overview |
| C13 | Does a scoring-error submission count toward 5/day | UNKNOWN | - |
| C14 | Why PM-00 scored "incorrect format" | UNKNOWN (CRLF, duplicate padding, or a failed rerun are only candidates) | RULES_CHECK |
| C15 | Whether the hidden test overlaps train structures (class 1 share) | UNKNOWN: class mix hidden | Data page |
| C16 | Public/private leaderboard split | UNKNOWN | - |
