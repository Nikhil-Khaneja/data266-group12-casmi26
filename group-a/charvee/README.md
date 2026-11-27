# Charvee Saraiya — CASMI 2026 submissions

Kaggle competition: [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
Team: `GROUP_PROGRAMMING_12_a` · Kaggle user: `charveesaraiya`

**Task.** Each test molecule comes with one or more MS/MS spectra (precursor m/z, adduct, fragment peaks). For each molecule we
submit up to 25 candidate structures (SMILES), ranked. The metric rewards putting the true structure (matched on the
InChIKey first block) as high in the list as possible.

This folder contains only the submissions made from this account. Each sub-folder is one Kaggle submission. It holds the
exact notebook that was submitted and, for the GPU pipelines, the `kernel-metadata.json` that lists the Kaggle datasets it
was attached to.

## Submission log

| # | Folder | Kaggle submit time (UTC) | Public LB | What changed |
|---|--------|--------------------------|-----------|--------------|
| 01 | `01_library_search_baseline` | 2026-11-13 07:21 | 0.126 | Own spectral-library search baseline |
| 02 | `02_library_analog_formula` | 2026-11-14 22:48 | 0.088 | Own v2: neutral-mass windows, analogs, formula isomers |
| 03 | `03_public_stack_reproduction` | 2026-11-22 12:09 | 0.500 | Reproduced the public multi-stage stack |
| 04 | `04_stack_aprior_v2_e180x` | 2026-11-22 13:47 | 0.501 | APRIOR v2 + lossless finishing + E180X demotion |
| 05 | `05_e180x_nnet_anchors10` | 2026-11-22 20:23 | 0.501 | Ablation: network anchors 5 → 10 (no change) |
| 06 | `06_e180x_tierb_off` | 2026-11-22 21:58 | 0.501 | Ablation: E180X tier B off (no change) |
| 07 | `07_vnp_finishing` | 2026-11-27 03:11 | **0.509** | Virtual-NP stack + lossless finishing |
| 08 | `08_vnp_finishing_npf` | 2026-11-27 03:11 | **0.509** | Same as 07 + NPF natural-product family prior |
| 09 | `09_offline_pubchem_rescorer` | not submitted | offline | Learned PubChem-channel scorer: benchmark leak found, no gain after controlling it |

## Architecture

The work went through two designs. The first was our own CPU library-search model (01–02). The second was a multi-stage
GPU re-ranking pipeline (03–08), built on the public competition stack. On top of it we tested combinations of stages that
no public notebook had combined.

### Design 1: spectral library search (01, 02)

```
test.parquet ──► precursor / neutral-mass filter ──► candidate library spectra (train.parquet)
                                                         │
                       peak cleaning (floor, top-K, sqrt/entropy weighting, L2-norm)
                                                         │
             similarity = w·modified cosine + (1−w)·spectral entropy similarity
                                                         │
             per-spectrum ranking ──► reciprocal-rank fusion over all spectra of a molecule
                                                         │
                         dedup (InChIKey-14) ──► top-25 SMILES ──► submission.csv
```

- **Candidate retrieval.** Training spectra are streamed row-group by row-group. Only those whose precursor
  (01) or adduct-corrected neutral mass (02) falls inside a ppm window of a test molecule are kept.
- **Scoring.** We use a fused similarity: modified cosine (allows a precursor-mass shift) plus spectral entropy similarity.
  The candidates from all of a molecule's spectra are combined with reciprocal-rank fusion (RRF).
- **02 additions.** Tighter timsTOF ppm windows, entropy-weighted peaks, Morgan-fingerprint analog propagation
  (structures similar to strong hits get a share of their score), formula-isomer candidates, and InChIKey-14
  de-duplication.
- **Lesson.** Pure library search tops out low (0.088–0.126). Most test structures are not in the training library, so
  this design needs a model that can rank structures it has never seen a spectrum for.

### Design 2: multi-stage re-ranking pipeline (03–08)

A GPU notebook (Kaggle T4, internet off, ≤ 9 h). A first stage builds a candidate list, and a chain of re-rankers then
reorders it. Every later stage is *fail-closed*: if it errors or runs out of time, it keeps the file it received
unchanged.

```
1. Candidate pool        competition library + natural-product tables (COCONUT/LOTUS/NPAtlas)
                         + PubChem popularity prior  [+ 47.7M virtual natural products in 07–08]
2. Neural scoring        spectrum → fingerprint model (fold-safe FPNet, spectrum model v1)
                         + learned candidate scorer trained on the competition data (scorer-train-v80)
3. Physical check        MetFrag-lite fragment re-scorer: how much MS/MS intensity a candidate's
                         ≤2-bond-cleavage fragments explain; decides rank 1 on the V2 order
4. Mass rules            timsTOF mass prior + mass rank-1 rule + learned isomer re-ranker
5. N-1c network          re-ranks with a molecular network built from the test set itself (similar
                         spectra ⇒ similar structures), anchored on known training structures
6. External libraries    dual-band rank-1 promotion from measured MS/MS libraries (MassBank, GNPS)
7. P5 tail               recall expansion: generated candidates inserted on ranks 3–25 only
8. FR 3-25               learned fragment re-ranker on ranks 3–25 (ranks 1–2 locked)
9. APRIOR v2             adduct-pattern prior: which adducts a molecule was observed with
10. UNIQ                 every test molecule is a different structure, so the same structure is not
                         ranked high for two molecules
11. Lossless finishing   removes guesses that can never score (unparseable, duplicate under the metric
                         key, salts, mass-impossible) and refills the freed slots from earlier snapshots
12. E180X                moves synthetic-library (enveda-180) structures that are not natural products
                         to the end of each list: the hidden test comes from biological extracts
```

Notebooks 07–08 also include the virtual natural-product tier with adduct evidence, NPX (learned
natural-product likeness) and, in 08, NPF (a prior on which biosynthetic families the test's natural products come from).

### What we contributed

- **04 (best so far, 0.501).** We took the public 0.500 APRIOR-v2 + finishing notebook and appended the E180X
  synthetic-library demotion from a different public notebook (goodpjw2008, LB 0.498). It moved the score from 0.500 to
  0.501.
- **05, 06.** One-change-at-a-time ablations. Both scored 0.501, so the network anchor count and the E180X
  tier B do not change the public score.
- **07, 08.** We added the lossless-finishing stage (with its snapshot refill pool) and the NPF prior to the 0.509
  virtual-natural-product notebook. No public notebook had combined these. Both scored 0.509, the same as the base, so
  these stages do not move the public score once the virtual tier is in.

- **09 (offline, negative result).** We tried replacing the PubChem channel's hand-set prior with a learned scorer,
  validated on the 250-molecule natural-product panel with fold-safe fingerprint scores and molecule-grouped CV. The
  apparent +0.037 gain came from a leak in the benchmark's "answer not in the pool" replay. Removing pool structures
  removes almost every natural product except the answer, so natural-product flags give the answer away. Without those
  features the gain is +0.018 with a CI that includes zero, so we did not submit it. Details are in
  `09_offline_pubchem_rescorer/`.

## Credits

Design 2 reuses public Kaggle notebooks and datasets. The base pipeline and its stages come from notebooks by
**omerfarukmerey**, **kozykappa**, **goodpjw2008**, **mathleteutd**, **ishankarnick**, **romanrozen**, **heliosli** and
**busyaprime**. The models and datasets come from **sanpier**, **dmitriigluzdov**, **taeyangg4**, **samartalwar**,
**popwenman**, **bgunshui** and **ishankarnick**. Each notebook's `kernel-metadata.json` lists the exact datasets it uses.

## Running a notebook

These are Kaggle code-competition notebooks. To run one, upload the folder with
`kaggle kernels push -p <folder>`, after changing the `id` in `kernel-metadata.json` to your own user. Let the run
finish, then submit with:

```bash
kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k <user>/<slug> -v <version> -f submission.csv
```

On a normal "Save & Run" the GPU notebooks only write a placeholder file. The full pipeline runs when Kaggle reruns
the notebook on the hidden test set after it is submitted.
