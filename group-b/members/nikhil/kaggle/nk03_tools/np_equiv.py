"""NK-05 notebook equivalence on the NP set: MRR@25 of the notebook's submission.csv (test = NP spectra, molecule_id = inchikey14, source library
dropped from the library = setting S1) vs the local nk05_search result for the frozen config (0.8610) and NK-04b only (0.5761). Aggregates only.
    uv run --with polars --with rdkit python -I np_equiv.py <submission.csv>
Truth match = plain inchikey14 of the submitted SMILES (the local numbers also accept the tautomer key, so a small difference is expected)."""
import sys
import numpy as np, polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
RDLogger.DisableLog("rdApp.*")
sub = pl.read_csv(sys.argv[1])
rr = []
for mid, smi in sub.iter_rows():
    r = 0.0
    for i, s in enumerate(smi.split(";")[:25]):
        m = Chem.MolFromSmiles(s)
        if m is not None and inchi.MolToInchiKey(m).split("-")[0] == mid:
            r = 1.0 / (i + 1); break
    rr.append(r)
print("molecules %d, MRR@25 %.4f" % (len(rr), np.mean(rr)))
