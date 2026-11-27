# Data Check (design section 4, item 1)

Date: 2026-11-20. Script: `shared/data_check.py` (read-only, aggregates only). Full printed output: `docs/data_check_output.md`.
Run: `uv run --with polars --with pyarrow --with numpy --with rdkit python -I shared/data_check.py data/raw/train.parquet data/raw/test.parquet`
Files were treated as untrusted data. Nothing from them is stored here except aggregate numbers. Competition dataset only, no external data.

## Headline: every test spectrum is also in train.parquet, with its structure

This needs a decision from the user before anyone builds on it.

- All **1213 of 1213 test spectra** have a row in `train.parquet` with an identical full m/z list, identical normalized intensities, identical collision energy, and the same precursor m/z and adduct. One match per test spectrum.
- All matched rows are labelled `ingest_lib = enveda-180`.
- For each of the **400 test molecules, all its matched spectra map to exactly one `inchikey14`** (400 of 400, none ambiguous), and the 400 structures are distinct.
- Those 400 molecules have 2536 train spectra in total; 1213 of them are the test spectra, so test spectra are not held out from train: the training file contains the test rows.

So the answer for each test molecule can be looked up by exact spectrum match to `train.parquet`. This is not a modelling result; it is a property of the files. It is why, in item 3 below, A7 is answered "yes, present" for the test set.

What I did not do: I did not write the test-to-structure mapping anywhere, I did not build a submission from it, and I did not submit. Whether to use this (it looks like a data leak, and may be treated as one by Kaggle or the instructor), report it to the competition, or deliberately avoid it (for example by removing exactly matching spectra from every pipeline's library) is the user's decision. It also changes what every local validation number means: a normal held-out molecule split does not look like the test set, where the molecule's own spectra are in train.

## 1. Train schema

- 2,539,608 rows, 18 columns: `ingest_lib` (str), `normalized_smiles` (str), `inchikey` (str), `inchikey14` (str), `molecular_formula` (str), `ionization_mode` (str), `instrument_type` (str), `adduct` (str), `adduct_orig` (str), `precursor_mz` (f64), `precursor_error_ppm` (f64), `ms2_mzs` (list f64), `ms2_normalized_intensities` (list f64), `num_peaks` (i64), `base_peak_intensity` (f64), `collision_energy_ev` (list f64), `collision_energy_orig` (str), `collision_energy_orig_units` (str).
- Test: 1,213 rows, 12 columns: `molecule_id, spectrum_id, ms2_mzs, ms2_normalized_intensities, base_peak_intensity, adduct, ionization_mode, instrument_type, precursor_mz, collision_energy_orig, collision_energy_ev, collision_energy_orig_units`. Test has no structure column.
- Distinct molecules in train: **275,810** (`inchikey14`); 275,950 full `inchikey`; 277,566 distinct `normalized_smiles`; 51,291 formulas. 1,612 `inchikey14` have more than one SMILES (stereo/tautomer variants).
- Spectra per train molecule: min 1, p25 4, median 6, mean 9.2, p75 9, max 1468.
- Test: 400 molecules, 3.0 spectra on average (min 1, median 3, max 9).
- **Structure column: `normalized_smiles`** (SMILES). `inchikey` and `inchikey14` are also given.
- **Key relation:** train has no `molecule_id` and no `spectrum_id`; test has only anonymous IDs. IDs cannot be joined. The only link is the spectrum itself (see headline). The molecule key for the shared split is therefore `inchikey14`.

## 2. Test molecules in train?

By ID: not testable (no IDs in train). By spectrum content: yes, all of them, as in the headline.

## 3. A7 (are hidden molecules among the training structures?)

- **Direct answer: yes.** The test spectra, with their structures, are in `train.parquet` (headline). No structure is given in test itself, but the exact-match join identifies it.
- **Independent indirect check (no spectrum matching, mass only).** Using the learned adduct shifts (`precursor_mz` minus formula mass, medians: [M+H]+ 1.00756, [M-H]- -1.00725, [M+Na]+ 22.98921, [M+CH2O2-H]- 44.99821, [M+NH4]+ 18.03383, [M+Cl]- 34.96940, [M+K]+ 38.96315) and a +/-10 ppm window against all 275,810 train molecules:
  - test molecules with zero candidates: **0 of 400 (0.00%)**
  - held-out train molecules (shared split rule, n=9,579, adducts limited to those in test), answer in pool (V-in): 0.80% zero
  - same, answer removed from the pool (V-out): **3.99% zero**
  - At V-out rates about 16 of the 400 test molecules would have no candidate; we see 0. This is consistent with test molecules being in the pool. Same pattern at 5 ppm (0.00% vs 6.50% V-out) and 20 ppm (0.00% vs 2.40%).
  - Candidates per molecule at 10 ppm: test median 79.5 (p90 276, max 485); V-in median 44, V-out median 41. Test is heavier on candidates, probably because its masses sit in a denser range (precursor median 329 vs 350 in train, test max 460).
  - Neutral mass is consistent across spectra of one test molecule (median spread 0 ppm, max 4.7 ppm), so one mass per molecule is safe.
- **Cheapest valid check going forward:** the mass-window recall test above (already in `shared/data_check.py`), plus recomputing it for each member's own candidate generation. It cannot tell the user what Kaggle intends, only that candidates exist.

## 4. Adducts, ionization, precursor m/z, peaks

| | train | test |
|---|---|---|
| Spectra | 2,539,608 | 1,213 |
| Ionization | positive 1,899,640; negative 639,968 | positive 987; negative 226 |
| Adduct (top) | [M+H]+ 1,324,585; [M-H]- 465,688; [2M+Na]+ 190,033; [M+Na]+ 178,092; [2M+H]+ 92,041; [M+CH2O2-H]- 83,188; [2M-H]- 56,172; [M+NH4]+ 53,452; [M+Cl]- 27,511; others (70+ more) | [M+H]+ 959; [M-H]- 193; [M+CH2O2-H]- 31; [M+Na]+ 22; [M+NH4]+ 4; [M+Cl]- 2; [M+K]+ 2 |
| Instrument | timsTOF 1,154,969; Orbitrap 745,562; QTOF, LC-ESI-*, others | timsTOF 1,213 (all) |
| Collision energy units | eV 1,368,908; NCE 789,066; unknown 325,078; V 56,556 | eV 1,213 (all) |
| Precursor m/z | min 2, median 350.1, p75 489.2, max 2.43e6 | min 245.1, median 329.2, max 460.2 |
| Peaks per spectrum | min 1, median 42, mean 158, p75 164, max 73,318 | min 4, median 230, mean 330, max 3,259 |

Test is single-instrument (timsTOF), eV only, and all rows are Enveda-180. Train mixes 11 libraries, so test is a narrow slice of train's distribution; test spectra have many more peaks than the typical train spectrum.

## 5. Structure validity

- RDKit installs with uv (version 2026.09.2).
- **0 of 275,810 molecule SMILES fail to parse.**
- Recomputing the InChIKey first block from `normalized_smiles` on every 10th molecule (27,581) equals the given `inchikey14` in **27,581 of 27,581**. So `inchikey14` can be computed and trusted as the key (assumption A2's match rule itself still unverified on the Kaggle page).

## 6. Anomalies

- Nulls in train: `base_peak_intensity` 1,163,138; `collision_energy_orig` 320,464; `instrument_type` 33,053; `precursor_error_ppm` 4,286. Test has no nulls.
- Extreme values: `precursor_mz` as small as 2 and as large as 2.43e6; `precursor_error_ppm` up to 4.7e8; `num_peaks` up to 73,318. Filter before using.
- Near-duplicate train spectra (same molecule, adduct, precursor, collision energy, number of peaks, base peak): 168,401.
- 28,113 molecules appear in more than one `ingest_lib`.
- Source flag: `ingest_lib` marks the library. Spectra: enveda-180 1,153,785; pluskal_ms2 527,581; riken 347,171; gnps 220,849; massbank 101,727; mona 92,416; spectraverse 50,933; msdial 40,765; drug_plus 2,545; enveda-np-examples 1,184; masaryk 652. Molecules by first library: enveda-180 182,938; gnps 42,761; pluskal_ms2 29,068; spectraverse 9,537; others fewer. Median spectra per molecule: enveda-180 6, pluskal_ms2 10, gnps 2.
- The multimer and multi-charge adducts (e.g. [2M+Na]+) are very common in train but absent from test.

## Consequences for the design (for the user to confirm)

1. The leak finding changes the plan. Design section 4 item 1 says to revisit with the user if hidden molecules are not in training; here the opposite holds, with an exact lookup possible. The user must decide the policy first (use, avoid, or report).
2. If the leak is avoided, each pipeline should drop train spectra that exactly match a test spectrum from its library; otherwise its val score and any leaderboard score are not about modelling. If it is allowed, the task reduces to the lookup and the team's models matter little.
3. The V-in setting in the design matches the test situation (answer in the candidate pool), V-out does not. Report V-in as primary.
4. Shared split: 9,579 held-out molecules in the check are only those whose first adduct is in the test adduct set; the full val share is the 5% rule on 275,810 molecules (about 14k).
5. Test is timsTOF/Enveda-180 only: consider reporting validation on Enveda-180 timsTOF spectra separately.
