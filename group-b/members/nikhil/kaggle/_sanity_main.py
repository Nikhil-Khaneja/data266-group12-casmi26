# ============ CHANNEL TEST (NOT a model): mass-window candidates ranked by mass error ============
excluded = exclusion_rows(TRAIN, TEST) if EXCLUDE else np.zeros(0, dtype=np.int64)
log("stage: exclusion done (%s)" % ("ON" if EXCLUDE else "skipped"))
pool_keys, pool_smiles, pool_mass = load_pool(TRAIN, excluded)
log("stage: pool built, %d structures" % len(pool_keys))
nm = test_neutral_masses(TEST)
ranked, sizes = {}, []
for m, mass in nm.items():
    lo, hi = mass_window(pool_mass, mass)
    sizes.append(hi - lo)
    err = np.abs((mass - pool_mass[lo:hi]) / pool_mass[lo:hi] * 1e6)
    order = np.lexsort((pool_keys[lo:hi], err))  # closest first, ties by key
    ranked[m] = (lo + order, lo, hi, mass)
sizes = np.array(sizes if sizes else [0])
log("test molecules with a mass: %d; pool size median %g, mean %.1f, empty %d" % (
    len(nm), np.median(sizes), sizes.mean(), (sizes == 0).sum()))
out = os.path.join(WORK, "submission.csv")
log("submission counts:", write_kaggle_csv(ranked, test_ids(TEST), pool_smiles, pool_mass, out), "->", out)
