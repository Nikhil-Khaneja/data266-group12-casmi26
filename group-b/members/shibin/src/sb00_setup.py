# =====================================================================================
# CASMI 2026 - SB-00 SETUP (Shibin). Kaggle settings: Internet ON, CPU.
# 1) downloads the RDKit wheel (scorer version 2026.03.3) so the submission notebook can run with internet OFF
# 2) optional: builds YOUR OWN external candidate pool from the public COCONUT natural-product database
#    (external public data is allowed by the competition rules).
#    Get the current CSV link at https://coconut.naturalproducts.net/download and set COCONUT_URL below,
#    or upload the CSV as a Kaggle dataset and attach it (any *.csv / *.csv.zip with a SMILES column).
# Output: rdkit-*.whl and sb_coconut_pool.parquet -> "New Dataset" from this notebook's output (e.g. casmi26-sb-setup)
# =====================================================================================
import glob, os, subprocess, sys, time
import multiprocessing as mp

COCONUT_URL = os.environ.get("COCONUT_URL", "https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip")
# (same file the team used, docs/external_data_plan.md; COCONUT, CC BY 4.0 - credit it in the report)
WORK = os.environ.get("CASMI_WORKING", "/kaggle/working")
IN_ROOT = os.environ.get("CASMI_INPUT", "/kaggle/input")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%6.0fs]" % (time.time() - T0), *a, flush=True)


# ---- 1. rdkit wheel for offline use (same Python as the Kaggle image, so the right wheel is picked)
if os.environ.get("SB_SKIP_WHEEL") != "1":
    subprocess.check_call([sys.executable, "-m", "pip", "download", "rdkit==2026.3.3", "--no-deps", "-d", WORK, "-q"])
    log("wheel:", [os.path.basename(p) for p in glob.glob(os.path.join(WORK, "rdkit*.whl"))])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps"] + glob.glob(os.path.join(WORK, "rdkit*.whl")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import inchi, rdMolDescriptors  # noqa: E402
RDLogger.DisableLog("rdApp.*")

# ---- 2. COCONUT -> sb_coconut_pool.parquet (inchikey14, smiles, mass)
src = None
if COCONUT_URL:
    src = os.path.join(WORK, "coconut_download" + (".zip" if ".zip" in COCONUT_URL else ".csv"))
    subprocess.check_call(["wget", "-q", "-O", src, COCONUT_URL])
else:
    hits = [p for p in glob.glob(os.path.join(IN_ROOT, "**", "*.csv*"), recursive=True) if "coconut" in p.lower()]
    src = hits[0] if hits else None


MONO_EL = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Na", "K", "B", "Si", "Se", "As",
           "Fe", "Li", "Mg", "Ca", "Zn", "Cu", "Sn", "Hg"}  # elements of the team mass table (shared/candidates.py)
_STD = None


def unit(smis):
    """Same filters as the team pool (docs/coconut_pool_stats.md): parse, drop isotope-labelled, keep the largest
    organic fragment of salts/mixtures, neutralize, drop elements outside the mass table, keep mass 80-2000 Da."""
    global _STD
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _STD = _STD or (rdMolStandardize.LargestFragmentChooser(preferOrganic=True), rdMolStandardize.Uncharger())
    out, stats = [], np.zeros(6, int)  # parse_fail, isotope, element, mass, salt, charged
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            if m is None:
                stats[0] += 1
                continue
            if any(a.GetIsotope() for a in m.GetAtoms()):
                stats[1] += 1
                continue
            if len(Chem.GetMolFrags(m)) > 1:
                m = _STD[0].choose(m)
                stats[4] += 1
            m = _STD[1].uncharge(m)
            if any(a.GetSymbol() not in MONO_EL for a in m.GetAtoms()):
                stats[2] += 1
                continue
            mass = rdMolDescriptors.CalcExactMolWt(m)
            if not 80.0 <= mass <= 2000.0:
                stats[3] += 1
                continue
            stats[5] += any(a.GetFormalCharge() for a in m.GetAtoms())
            out.append((inchi.MolToInchiKey(m).split("-")[0], Chem.MolToSmiles(m), mass))
        except Exception:
            stats[0] += 1
    return out, stats


if src:
    df = pd.read_csv(src, low_memory=False)
    col = next((c for c in df.columns if c.lower() in ("canonical_smiles", "smiles")), None) or \
        next(c for c in df.columns if "smiles" in c.lower())
    smi = df[col].dropna().astype(str).tolist()
    log("COCONUT file %s: %d rows, SMILES column '%s'" % (src, len(smi), col))
    res, st = [], np.zeros(6, int)
    with mp.Pool(os.cpu_count()) as p:
        for part, stats in p.imap(unit, [smi[i:i + 2000] for i in range(0, len(smi), 2000)]):
            res += part
            st += stats
    log("filters: parse failed %d, isotope-labelled %d, element outside table %d, mass outside 80-2000 %d; "
        "salts reduced %d, still charged %d" % tuple(st))
    pool = pd.DataFrame(res, columns=["inchikey14", "smiles", "mass"]).drop_duplicates("inchikey14")
    pool = pool.sort_values("mass").reset_index(drop=True)
    pool.to_parquet(os.path.join(WORK, "sb_coconut_pool.parquet"), index=False)
    log("sb_coconut_pool.parquet: %d unique InChIKey14 structures (from %d rows; team pool: 475,521)" % (len(pool), len(smi)))
    if src.startswith(WORK):
        os.remove(src)  # keep the output dataset small
else:
    log("no COCONUT source given: the pool will be train structures only (that is fine for the first submission)")
log("done. Now: Output -> New Dataset")
