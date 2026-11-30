# Sree Datta Bachampally — DATA 266 Group Project

## Group 12 | Enveda CASMI 2026

### Assigned Responsibilities
- Feature engineering (FS1 and FS2)
- LightGBM boosted ranking
- Experiment tracking and analysis
- Integration with the team prediction pipeline

### Experimental Results

| Experiment | Approach | Validation MRR@25 | Kaggle Score |
|---|---|---:|---:|
| A | LambdaRank FS1 | 0.8160 | 0.139 |
| B | LambdaRank FS1+FS2 | 0.8312 | 0.146 |
| C | Binary FS1+FS2 | 0.8306 | 0.146 |
| D | Selective reference masking | 0.9375* | N/A |
| D2 | Source-holdout validation | 0.8144 | N/A |
| D2 | Random-mask validation | 0.6374 | N/A |
| E | Fixed-weight team integration | 0.8220 | 0.509 |
| F | Adaptive team integration | 0.8124 | 0.509 |

*Experiment D contained a validation-design flaw.
Its score is not a reliable generalization estimate.
E and F validation scores refer to the standalone ranker.

### Key Contributions
- Developed 37 engineered features.
- Compared LambdaRank and binary classification.
- Investigated validation leakage.
- Conducted corrected validation and feature ablation.
- Implemented fixed and adaptive ranking integration.
- Completed five successful Kaggle submissions.

### Limitations
Experiments E and F matched the existing team score
of 0.509 but did not demonstrate further improvement.
Hidden-test reranking execution could not be verified.

### Credits
The integrated pipeline builds on Charvee's VNP509
notebook and its credited third-party components.
Original author credits are retained.
