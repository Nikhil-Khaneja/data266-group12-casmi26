"""NK-06: structure-prior rescoring of the NK-05 dumps (offline, aggregates only).

Score = NK-05 score - P * [candidate is a train structure seen ONLY in enveda-180 (synthetic library)]
                    + C * [candidate structure is in COCONUT (natural product)]
NK-05 score = NK-04b cosine - 0.3*ppm/10 + 3.2*analog (frozen config).
Why: the hidden test is natural-product-like (same pipeline as enveda-np-examples); enveda-180 is a synthetic
library with almost no natural products, but its 183k structures sit in our pool as decoys.
    uv run --with numpy --with polars python -I nk06_prior.py flags            (build data/derived/nk06/flags.npz once)
    uv run --with numpy --with polars python -I nk06_prior.py grid <dump.pkl>  (Val A + NP sets in the dump)
"""
import importlib.util, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(ROOT, "data", "derived", "nk06")
sp = importlib.util.spec_from_file_location("f", os.path.join(HERE, "nk05_fit.py")); f = importlib.util.module_from_spec(sp); sp.loader.exec_module(f)
E180 = "enveda-180"


def build_flags():
    import polars as pl
    t = pl.scan_parquet(os.path.join(ROOT, "data", "raw", "train.parquet")).select(["inchikey14", "ingest_lib"]).collect()
    g = t.group_by("inchikey14").agg((pl.col("ingest_lib") == E180).all().alias("e180_only"))
    c = pl.read_parquet(os.path.join(ROOT, "data", "artifacts", "pool", "coconut_pool.parquet"), columns=["inchikey14", "tkey"])
    coco = set(c["inchikey14"].to_list()) | set(c["tkey"].to_list())
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "flags.npz"), keys=np.array(g["inchikey14"].to_list()), e180_only=g["e180_only"].to_numpy(),
             coco=np.array(sorted(coco)))
    print("train structures %d, enveda-180 only %d; COCONUT keys %d" % (len(g), int(g["e180_only"].sum()), len(coco)))


def load_flags():
    z = np.load(os.path.join(OUT, "flags.npz"))
    return set(z["keys"][z["e180_only"]].tolist()), set(z["coco"].tolist())


def attach(R, e180, coco):
    for r in R:
        k = r["d"]["keys"].astype(str)
        r["e180"] = np.array([x in e180 for x in k], dtype=bool); r["coco"] = np.array([x in coco for x in k], dtype=bool) | np.asarray(r["d"]["ext"]).astype(bool)
    return R


def mrr(R, P, C, B=3.2):
    return np.array([f.rr(r["base"] + B * r["an"] - P * r["e180"] + C * r["coco"], r) for r in R])


def groups(d):
    M = d["mol"]; s1, s2 = f.pops(d); npm = [m for m, x in M.items() if "NP" in x["sets"]]
    g = {"ValA S1": ("S1", s1), "ValA S2": ("S2", s2),
         "ValA S1 no-e180": ("S1", [m for m in s1 if not M[m]["has_e180"]]), "ValA S2 no-e180": ("S2", [m for m in s2 if not M[m]["has_e180"]]),
         "NP S1": ("S1", npm), "NP S2 reach": ("S2", [m for m in npm if M[m]["in_coco"]])}
    if any("ValB" in x["sets"] for x in M.values()):
        b1 = [m for m, x in M.items() if ({"ValB", "ValB1"} & set(x["sets"])) and x["n_libs"] > 1]; b2 = [m for m, x in M.items() if "ValB" in x["sets"]]
        g = {"ValB S1": ("S1", b1), "ValB S2": ("S2", b2),
             "ValB S1 no-e180": ("S1", [m for m in b1 if not M[m]["has_e180"]]), "ValB S2 no-e180": ("S2", [m for m in b2 if not M[m]["has_e180"]])}
    return g


def main():
    if sys.argv[1] == "flags":
        build_flags(); return
    d = pickle.load(open(sys.argv[2], "rb")); e180, coco = load_flags()
    G = {n: attach(f.prep(d, st, ms), e180, coco) for n, (st, ms) in groups(d).items()}
    for n, R in G.items():
        print("%-16s n=%4d  share of window candidates enveda-180-only %.2f, COCONUT %.2f; truth enveda-180-only in %d" % (
            n, len(R), np.mean([r["e180"].mean() for r in R]), np.mean([r["coco"].mean() for r in R]),
            sum(bool((r["e180"] & r["correct"]).any()) for r in R)))
    grid = [(P, C) for P in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 100) for C in (0, 0.05, 0.1, 0.2, 0.4)]
    if len(sys.argv) > 3:
        grid = [tuple(json.loads(sys.argv[3]))]
    base = {n: mrr(R, 0, 0) for n, R in G.items()}
    print("P     C     " + " ".join("%16s" % n for n in G))
    for P, C in grid:
        row = []
        for n, R in G.items():
            x = mrr(R, P, C); row.append("%7.4f(%+.3f)" % (x.mean(), x.mean() - base[n].mean()))
        print("%-5g %-5g " % (P, C) + " ".join("%16s" % s for s in row))
    if len(sys.argv) > 3:
        P, C = grid[0]
        for n, R in G.items():
            print("%-16s paired gain %.4f (95%% CI %.4f..%.4f)" % ((n,) + f.boot(mrr(R, P, C) - base[n])))


if __name__ == "__main__":
    main()
