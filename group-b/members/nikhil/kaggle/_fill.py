# ---- fill short candidate lists with DISTINCT structures (pure numpy/python, also imported by eval_fill.py)
def fill_indices(pool_mass, pool_smiles, lo, hi, neutral, used_smiles, need):
    """Up to `need` pool indices just OUTSIDE the mass window [lo, hi), nearest mass first.
    Pool structures are unique by key; SMILES already in `used_smiles` are skipped too."""
    out, used = [], set(used_smiles)
    left, right, n = lo - 1, hi, len(pool_mass)
    while len(out) < need and (left >= 0 or right < n):
        dl = neutral - pool_mass[left] if left >= 0 else float("inf")
        dr = pool_mass[right] - neutral if right < n else float("inf")
        if dl <= dr:
            i, left = left, left - 1
        else:
            i, right = right, right + 1
        if pool_smiles[i] not in used:
            used.add(pool_smiles[i])
            out.append(i)
    return out
