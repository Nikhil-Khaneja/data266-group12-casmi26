"""Shared constants and peak preprocessing (no RDKit needed, so it also runs on Kaggle)."""
import numpy as np

TOPK = 64            # peaks kept per spectrum
MIN_REL_INT = 0.001  # drop peaks below 0.1% of base peak
MASS_PPM_TOL = 10.0  # candidate mass window

# Neutral mass M = precursor_mz - shift  (all singly charged, one M)
ADDUCT_SHIFT = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": 1.007276 - 18.010565,
    "[M-2H2O+H]+": 1.007276 - 36.021129,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -1.007276 - 18.010565,
    "[M+CH2O2-H]-": 44.998203,
    "[M+Cl]-": 34.969402,
}
ADDUCTS = list(ADDUCT_SHIFT)
ADDUCT_ID = {a: i for i, a in enumerate(ADDUCTS)}


def neutral_mass(precursor_mz, adduct_ids):
    shifts = np.array([ADDUCT_SHIFT[a] for a in ADDUCTS])
    return precursor_mz - shifts[adduct_ids]


def topk_peaks(offsets, flat_mz, flat_int, precursor_mz, k=TOPK):
    """Vectorised per-spectrum cleaning: drop peaks above precursor+2 Da and below
    MIN_REL_INT, keep the k most intense. Returns (n,k) mz float32 and (n,k) int float16
    (zero-padded), plus the number of kept peaks per spectrum."""
    n = len(offsets) - 1
    lengths = np.diff(offsets)
    row = np.repeat(np.arange(n), lengths)
    keep = (flat_mz <= precursor_mz[row] + 2.0) & (flat_int >= MIN_REL_INT) & np.isfinite(flat_mz)
    row, mz, it = row[keep], flat_mz[keep], flat_int[keep]
    order = np.lexsort((-it, row))
    row, mz, it = row[order], mz[order], it[order]
    starts = np.searchsorted(row, np.arange(n))
    rank = np.arange(len(row)) - starts[row]
    sel = rank < k
    out_mz = np.zeros((n, k), np.float32)
    out_it = np.zeros((n, k), np.float16)
    out_mz[row[sel], rank[sel]] = mz[sel]
    out_it[row[sel], rank[sel]] = it[sel]
    npk = np.bincount(row[sel], minlength=n)
    return out_mz, out_it, npk


def ce_mean(ce_lists):
    """collision_energy_ev list -> mean (NaN when missing)."""
    out = np.full(len(ce_lists), np.nan, np.float32)
    for i, v in enumerate(ce_lists):
        if v is not None and len(v):
            out[i] = float(np.mean(v))
    return out
