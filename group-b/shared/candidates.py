"""Candidate generation: neutral mass from precursor m/z + adduct, 10 ppm window,
over the structures of the filtered train (charter rules 11 and 12).

Pool = unique structures (inchikey14 -> SMILES, formula mass) in train WITHOUT the
rows excluded by shared/make_exclusion.py. A member may use this as a starting
point or write their own.

Assumptions (unverified on the Kaggle page): adduct shifts below are theoretical
monoisotopic values for the ten adducts of the hidden test (7 in the placeholder); other adducts get no
candidates. The pool mass comes from the `molecular_formula` column. 10 ppm is a
starting guess (design doc A10).
"""
import os
import re
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_exclusion import load_train_filtered  # noqa: E402

PPM = 10.0
ADDUCT_SHIFT_7 = {  # LEGACY (NK-01 era): the 7 adducts of the placeholder test. Fixes the old validation membership.
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823, "[M+K]+": 38.963158, "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
}
# All TEN adducts of the hidden test (Data page). Monoisotopic, electron mass 0.000548580 Da per charge.
# Verified against train residuals (docs/experiment_log.md, 2026-11-22). Same numbers as the Kaggle notebooks.
_H, _E, _H2O = 1.00782503207, 0.000548579909, 2 * 1.00782503207 + 15.99491461956
ADDUCT_SHIFT = {  # neutral mass M -> precursor m/z shift, Da
    "[M+H]+": _H - _E, "[M+NH4]+": 14.0030740048 + 4 * _H - _E,
    "[M-H2O+H]+": _H - _E - _H2O, "[M-2H2O+H]+": _H - _E - 2 * _H2O,
    "[M+Na]+": 22.9897692809 - _E, "[M+K]+": 38.96370668 - _E,
    "[M-H]-": -_H + _E, "[M-H2O-H]-": -_H + _E - _H2O,
    "[M+CH2O2-H]-": 12.0 + 2 * _H + 2 * 15.99491461956 - (_H - _E), "[M+Cl]-": 34.96885268 + _E,
}
MONO = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956,
        "F": 18.99840322, "P": 30.97376163, "S": 31.972071, "Cl": 34.96885268,
        "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
        "B": 11.0093054, "Si": 27.9769265325, "Se": 79.9165213, "As": 74.9215965,
        "Fe": 55.9349375, "Li": 7.016004, "Mg": 23.9850417, "Ca": 39.96259098,
        "Zn": 63.9291422, "Cu": 62.9295975, "Sn": 119.9021947, "Hg": 201.970643}


def formula_mass(formula):
    """Monoisotopic mass of a formula like C6H12O6; None if an element is unknown."""
    total = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        if el not in MONO:
            return None
        total += MONO[el] * (int(n) if n else 1)
    return total


def load_pool(train_path, exclusion_path):
    """Unique structures of the filtered train, sorted by mass: key, smiles, mass."""
    mol = (load_train_filtered(train_path, exclusion_path,
                               ["inchikey14", "normalized_smiles", "molecular_formula"])
           .group_by("inchikey14", maintain_order=True)  # first = first row in file order
           .agg(pl.col("normalized_smiles").first().alias("smiles"),
                pl.col("molecular_formula").first().alias("formula"))
           .collect())
    fm = {f: formula_mass(f) for f in mol["formula"].unique().to_list()}
    mol = mol.with_columns(
        pl.col("formula").replace_strict(fm, default=None, return_dtype=pl.Float64).alias("mass"))
    return (mol.filter(pl.col("mass").is_not_null())
            .select(["inchikey14", "smiles", "mass"]).sort(["mass", "inchikey14"]))


def molecule_masses(spectra, shifts=None):
    """spectra: columns molecule_id, adduct, precursor_mz.
    Returns molecule_id, neutral_mass (median over its spectra with a supported adduct).
    Molecules with no supported adduct are missing from the result.
    shifts: adduct -> shift table (default: all ten adducts; pass ADDUCT_SHIFT_7 for the legacy rule)."""
    shift = pl.col("adduct").replace_strict(shifts or ADDUCT_SHIFT, default=None, return_dtype=pl.Float64)
    return (spectra.with_columns((pl.col("precursor_mz") - shift).alias("neutral"))
            .filter(pl.col("neutral").is_not_null())
            .group_by("molecule_id").agg(pl.col("neutral").median().alias("neutral_mass"))
            .sort("molecule_id"))


def candidates(pool, masses, ppm=PPM):
    """One row per (molecule, candidate within +/- ppm of its neutral mass):
    molecule_id, candidate (SMILES), candidate_key (inchikey14), mass_error_ppm."""
    pm = pool["mass"].to_numpy()
    nm = masses["neutral_mass"].to_numpy()
    tol = nm * ppm * 1e-6
    lo = np.searchsorted(pm, nm - tol, "left")
    hi = np.searchsorted(pm, nm + tol, "right")
    cnt = hi - lo
    start = np.cumsum(cnt) - cnt
    idx = np.arange(cnt.sum()) - np.repeat(start, cnt) + np.repeat(lo, cnt)
    mol_pos = np.repeat(np.arange(len(nm)), cnt)
    return pl.DataFrame({
        "molecule_id": masses["molecule_id"].to_numpy()[mol_pos],
        "candidate": pool["smiles"].to_numpy()[idx],
        "candidate_key": pool["inchikey14"].to_numpy()[idx],
        "mass_error_ppm": (nm[mol_pos] - pm[idx]) / pm[idx] * 1e6,
    })
