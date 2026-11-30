# ── G12 overrides (Experiment B) ────────────────────────────────────────────
# Paste as a NEW cell directly BELOW the "Configuration" cell of the 0.509 notebook.
# Exp B: give the neural scorer more weight on ranks 2-25 (default w_mid = 0.75).
CUSTOM = dict(w_top=0.25, w_mid=1.0, rescue=0)
print('G12 overrides: Exp B', CUSTOM)
