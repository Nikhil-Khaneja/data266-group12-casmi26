# ── G12 overrides (Experiment A) ────────────────────────────────────────────
# Paste as a NEW cell directly BELOW the "Configuration" cell (the first code cell).
# Unmodified notebook = 0.509 public LB (reference).
#
# Exp A: turn on the cross-adduct external spectral library (ExtLib2 / Source C).
# The notebook ships with these gates off. A query measured as [M+Na]+ can then
# match library spectra of the same compound recorded as [M+H]+, [M+NH4]+, etc.
ENABLE_EXTLIB2 = True
EXTLIB_CROSS_ADDUCT = True

print('G12 overrides:', dict(ENABLE_EXTLIB2=ENABLE_EXTLIB2,
                             EXTLIB_CROSS_ADDUCT=EXTLIB_CROSS_ADDUCT))
