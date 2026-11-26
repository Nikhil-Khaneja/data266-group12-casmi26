# ======================= shared core (inlined into every notebook by build.py) =======================
# Needs only numpy and pyarrow. Aggregates only in printed output. No competition data leaves Kaggle.
import csv
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

T0 = time.time()
PPM = 10.0
EXCLUDE = os.environ.get("CASMI_EXCLUDE", "0") == "1"  # exact-match exclusion of test spectra from train: default OFF
PAD = os.environ.get("CASMI_PAD", "fill")  # dup | fill | none: how a list shorter than 25 is completed
if PAD not in ("dup", "fill", "none"):
    raise ValueError("CASMI_PAD must be dup, fill or none, got %r" % PAD)
MONO = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956,
        "F": 18.99840322, "P": 30.97376163, "S": 31.972071, "Cl": 34.96885268,
        "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
        "B": 11.0093054, "Si": 27.9769265325, "Se": 79.9165213, "As": 74.9215965,
        "Fe": 55.9349375, "Li": 7.016004, "Mg": 23.9850417, "Ca": 39.96259098,
        "Zn": 63.9291422, "Cu": 62.9295975, "Sn": 119.9021947, "Hg": 201.970643}


def peak_rss_gb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1e9 if sys.platform == "darwin" else 1e6)  # bytes on macOS, KB on Linux
    except Exception:
        return float("nan")


# Neutral mass M -> precursor m/z shift (Da) for the TEN test adducts, from monoisotopic masses
# (ion = neutral adduct group, minus/plus one electron mass per charge). Checked against train:
# median residual of (precursor_mz - shift - formula mass) is within 0.1 ppm for 9 adducts and 0.8 ppm for [M+H]+.
E_MASS = 0.000548579909
H2O = 2 * MONO["H"] + MONO["O"]
ADDUCT_SHIFT = {
    "[M+H]+": MONO["H"] - E_MASS,
    "[M+NH4]+": MONO["N"] + 4 * MONO["H"] - E_MASS,
    "[M-H2O+H]+": MONO["H"] - E_MASS - H2O,
    "[M-2H2O+H]+": MONO["H"] - E_MASS - 2 * H2O,
    "[M+Na]+": MONO["Na"] - E_MASS,
    "[M+K]+": MONO["K"] - E_MASS,
    "[M-H]-": -MONO["H"] + E_MASS,
    "[M-H2O-H]-": -MONO["H"] + E_MASS - H2O,
    "[M+CH2O2-H]-": (MONO["C"] + 2 * MONO["H"] + 2 * MONO["O"]) - (MONO["H"] - E_MASS),
    "[M+Cl]-": MONO["Cl"] + E_MASS,
}
PROTON = ADDUCT_SHIFT["[M+H]+"]


def log(*a):
    print("[%5.0fs, peak RSS %.1f GB]" % (time.time() - T0, peak_rss_gb()), *a, flush=True)


def find_one(name, roots):
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError("%s not found under %s (inputs attached? see docs/kaggle_notebook_submission.md)" % (name, roots))


KAGGLE = os.path.isdir("/kaggle/input")
IN_ROOT = os.environ.get("CASMI_INPUT", "/kaggle/input")
WORK = os.environ.get("CASMI_WORKING", "/kaggle/working")
TRAIN = find_one("train.parquet", [IN_ROOT])
TEST = find_one("test.parquet", [IN_ROOT])
os.makedirs(WORK, exist_ok=True)
log("python", sys.version.split()[0], "| inputs:", os.path.dirname(TRAIN), "| working:", WORK,
    "| exclusion:", "ON" if EXCLUDE else "off", "| pad:", PAD)


def formula_mass(formula):
    total = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        if el not in MONO:
            return None
        total += MONO[el] * (int(n) if n else 1)
    return total


def exclusion_rows(train_path, test_path):
    """Row positions in train whose spectrum exactly matches a test spectrum (charter rule 11).
    Exact = same adduct, precursor_mz within 1e-4, identical m/z list, intensities and collision_energy_orig."""
    te = pq.read_table(test_path, columns=["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                                           "collision_energy_orig"])
    t_add = te["adduct"].to_numpy(zero_copy_only=False)
    t_p = te["precursor_mz"].to_numpy()
    t_mz = te["ms2_mzs"].to_pylist()
    t_it = te["ms2_normalized_intensities"].to_pylist()
    t_ce = te["collision_energy_orig"].to_pylist()
    by_adduct = {}
    for i, a in enumerate(t_add):
        by_adduct.setdefault(a, []).append(i)
    sp = np.sort(t_p)
    pf = pq.ParquetFile(train_path)
    starts = np.concatenate([[0], np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])])
    cand = {}  # row group -> candidate local row numbers
    off = 0
    for g in range(pf.num_row_groups):  # pass 1: cheap prefilter on precursor m/z + adduct only
        b = pf.read_row_group(g, columns=["adduct", "precursor_mz"])
        p = b["precursor_mz"].to_numpy(zero_copy_only=False)
        ad = b["adduct"].to_numpy(zero_copy_only=False)
        j = np.searchsorted(sp, p)
        near = np.minimum(np.abs(sp[np.clip(j, 0, len(sp) - 1)] - p), np.abs(sp[np.clip(j - 1, 0, len(sp) - 1)] - p)) < 1e-3
        rows = np.flatnonzero(near & np.isin(ad, list(by_adduct)))
        if len(rows):
            cand[g] = rows
    log("exclusion prefilter: %d candidate rows" % sum(len(v) for v in cand.values()))
    excluded = []
    for g, rows in cand.items():  # pass 2: exact check on the candidates only
        b = pf.read_row_group(g, columns=["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                                          "collision_energy_orig"])
        for r in rows:
            a, p = b["adduct"][int(r)].as_py(), b["precursor_mz"][int(r)].as_py()
            mz = b["ms2_mzs"][int(r)].values.to_numpy(zero_copy_only=False)
            it = b["ms2_normalized_intensities"][int(r)].values.to_numpy(zero_copy_only=False)
            ce = b["collision_energy_orig"][int(r)].as_py()
            for i in by_adduct.get(a, []):
                if (abs(t_p[i] - p) < 1e-4 and ce == t_ce[i] and len(mz) == len(t_mz[i])
                        and np.array_equal(mz, np.asarray(t_mz[i])) and np.array_equal(it, np.asarray(t_it[i]))):
                    excluded.append(int(starts[g] + r))
                    break
    excluded = np.array(sorted(set(excluded)), dtype=np.int64)
    log("exclusion list: %d train rows match a test spectrum (expected 1213)" % len(excluded))
    return excluded


def load_pool(train_path, excluded):
    """Unique structures of the filtered train, sorted by (mass, inchikey14): keys, smiles, mass arrays.
    smiles = the first one in file order for each inchikey14."""
    ex = set(excluded.tolist())
    pf = pq.ParquetFile(train_path)
    first = {}
    pos = 0
    for b in pf.iter_batches(batch_size=200000, columns=["inchikey14", "normalized_smiles", "molecular_formula"]):
        k, s, f = b["inchikey14"].to_pylist(), b["normalized_smiles"].to_pylist(), b["molecular_formula"].to_pylist()
        for i in range(len(k)):
            if (pos + i) not in ex and k[i] not in first:
                first[k[i]] = (s[i], f[i])
        pos += len(k)
    fm = {}
    keys, smiles, mass = [], [], []
    for k, (s, f) in first.items():
        if f not in fm:
            fm[f] = formula_mass(f)
        if fm[f] is not None:
            keys.append(k), smiles.append(s), mass.append(fm[f])
    mass = np.array(mass)
    order = np.lexsort((np.array(keys), mass))  # mass first, then key
    return (np.array(keys)[order], np.array(smiles, dtype=object)[order], mass[order])


def test_neutral_masses(test_path):
    """molecule_id -> neutral mass: median over its spectra with a supported adduct. A molecule with none
    falls back to [M+H]+ (positive mode) or [M-H]- (negative) so a different hidden test set cannot crash it."""
    t = pq.read_table(test_path, columns=["molecule_id", "adduct", "precursor_mz", "ionization_mode"])
    mid = t["molecule_id"].to_numpy(zero_copy_only=False)
    adducts, modes = t["adduct"].to_pylist(), t["ionization_mode"].to_pylist()
    shift = np.array([ADDUCT_SHIFT.get(a, np.nan) for a in adducts])
    fallback = np.array([PROTON if m == "positive" else -PROTON for m in modes])
    prec = t["precursor_mz"].to_numpy(zero_copy_only=False)
    out = {}
    for m in np.unique(mid):
        sel = mid == m
        v = (prec - shift)[sel & np.isfinite(shift) & np.isfinite(prec)]
        if not len(v):
            v = (prec - fallback)[sel & np.isfinite(prec)]
        if len(v):
            out[m] = float(np.median(v))
    return out


def mass_window(pool_mass, neutral, ppm=PPM):
    """(lo, hi) index range into the mass-sorted pool for one neutral mass."""
    tol = neutral * ppm * 1e-6
    return (int(np.searchsorted(pool_mass, neutral - tol, "left")), int(np.searchsorted(pool_mass, neutral + tol, "right")))


def test_ids(test_path):
    """Unique molecule_ids of the (hidden) test.parquet in first-seen order: the rows of the submission."""
    seen, out = set(), []
    for m in pq.read_table(test_path, columns=["molecule_id"])["molecule_id"].to_pylist():
        if m is not None and m not in seen:
            seen.add(m)
            out.append(m)
    return out


def write_kaggle_csv(info, ids, pool_smiles, pool_mass, out_path):
    """info: molecule_id -> (ranked pool indices best first, lo, hi, neutral mass) = the real mass-window candidates.
    One row per id in `ids` (taken from test.parquet itself), each id once, at most 25 SMILES joined by ';',
    '\\n' line ends like the sample, a header 'molecule_id,smiles'. A cell is never empty (Kaggle rejects nulls).
    CASMI_PAD: fill (default) = complete a short row to 25 DISTINCT structures with the nearest-mass pool structures
    outside the window, below all real candidates; none = leave short (fewer than 25 is allowed) but an empty row
    still gets 1 filler; dup = repeat the last SMILES (old behavior, not recommended)."""
    stats = {"molecules": len(ids), "empty_before_fill": 0, "short_of_25": 0, "full": 0, "filled_rows": 0}
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["molecule_id", "smiles"])
        for m in ids:
            idx, lo, hi, nm = info.get(m, ([], 0, 0, None))
            c = [pool_smiles[i] for i in list(idx)[:25]]
            stats["empty_before_fill" if not c else "short_of_25" if len(c) < 25 else "full"] += 1
            need = 25 - len(c) if PAD == "fill" else (1 if not c else 0)
            if need > 0 and PAD != "dup":
                if nm is None:  # no mass at all: any distinct structures (still a valid row)
                    extra = fill_indices(pool_mass, pool_smiles, 0, 0, 0.0, c, need)
                else:
                    extra = fill_indices(pool_mass, pool_smiles, lo, hi, nm, c, need)
                c += [pool_smiles[i] for i in extra]
                stats["filled_rows"] += 1
            elif len(c) < 25 and PAD == "dup":
                c = (c or ["CCO"]) + [(c or ["CCO"])[-1]] * (25 - len(c))
            w.writerow([m, ";".join(c)])
    return stats
# ===================================== end of shared core ============================================
