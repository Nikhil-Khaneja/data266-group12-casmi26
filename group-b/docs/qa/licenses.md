# Package license check (Kaggle rules 2.5 / 3.6c)

Date: 2026-11-25. Rule as paraphrased in `docs/RULES_CHECK.md`: open-source code we use needs an OSI-approved license that allows commercial use. I have NOT read the Kaggle rules text itself; check the exact wording of 2.5 and 3.6c before relying on this table.
Method: license fields read from the installed package metadata (`importlib.metadata`) for the exact pinned versions in `members/nikhil/requirements.txt`. This is a metadata check, not a legal review.
Third-party imports found in `members/`, `shared/`, `tests/`, `qa/`: only numpy, polars, pyarrow, rdkit, torch, all pinned. Everything else is the standard library or our own modules.

| Package (pinned) | License in metadata | OSI-approved, commercial use OK | Note |
|---|---|---|---|
| polars 2.1.0 | MIT (classifier; license text also carries an NVIDIA portions notice) | yes | |
| pyarrow 26.0.1 | Apache-2.0 | yes | |
| numpy 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | yes for the code; see flag 1 | |
| rdkit 2026.9.2 | BSD-3-Clause | yes | The Kaggle wheel dataset and local installs use this version |
| torch 2.15.0 | expression lists Apache-2.0, BSD-2/3-Clause, BSL-1.0, ISC (and others) | yes for the open-source parts; see flag 2 | |

First-level torch dependencies (metadata of the versions resolved on 2026-11-25): sympy 1.14.0 BSD, networkx 3.7 BSD-3-Clause, jinja2 3.1.6 BSD, fsspec 2026.9.0 BSD-3-Clause, filelock 4.3.1 MIT, typing-extensions 4.16.0 PSF-2.0, setuptools 84.2.1 MIT. All OSI-approved. triton and the CUDA wheels are only pulled on Linux (see flag 2). Deeper transitive dependencies were not checked.

## Flags
1. LOW: numpy's expression includes CC0-1.0 (for some bundled files). CC0 is a public-domain dedication and is not on the OSI-approved list. It does not restrict commercial use, but it is not literally "OSI-approved". Unlikely to matter; note it if the rule is read strictly.
2. LOW / INFO: GPU installs of torch (the training machine runs `torch 2.14.1+cu126`) pull NVIDIA CUDA runtime wheels (`nvidia-*`, `cuda-toolkit`) under NVIDIA's own license, which is proprietary and not OSI-approved. They are used only for local training and are not uploaded or redistributed. The Kaggle notebook uses the CPU torch from the Kaggle image. Check how Kaggle 2.5 / 3.6c treat free but non-OSI runtime libraries.
3. INFO: `requirements.txt` pins torch 2.15.0, but the weights were trained with 2.14.1+cu126 (`nk03_config.json`) and the Kaggle run used torch 2.11.0+cpu. All three are covered by the same license family, but the requirements file does not describe what trained the weights.
4. INFO: the Kaggle notebook image packages themselves (torch 2.11.0+cpu, Python 3.13.18) are Kaggle's and were not checked.
5. INFO: not packages, but part of the same rule family: COCONUT data is CC BY 4.0 (attribution done), the competition data is CC BY-NC.
