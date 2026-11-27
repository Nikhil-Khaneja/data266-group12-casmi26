"""Molecule-level train/validation split rule (shared).

Shared only so everyone's validation predictions cover the same molecules,
which the blending needs. Call it on your own molecule key (the InChIKey
first block). A member who does not want to be blended may use any split.

Split by molecule, never by spectrum, so near-duplicate spectra of one
molecule never sit on both sides. Deterministic: no seed, no file order.
Source: docs/design/system_design.md section 2.
"""
import hashlib

SALT = "casmi26-split-v1:"  # changing it makes a new split; PM announces it
VAL_PERCENT = 5


def _h(key):
    return int(hashlib.sha256((SALT + key).encode("utf-8")).hexdigest()[:8], 16)


def assign_split(key):
    """Return "val" (about 5% of molecules) or "train" for a molecule key."""
    return "val" if _h(key) % 100 < VAL_PERCENT else "train"


def fold5(key):
    """Optional 0-4 fold for out-of-fold work, independent of the val split."""
    return (_h(key) // 100) % 5


VALAB_SALT = "casmi26-valab-v1:"  # separate salt: does not touch train/val membership or fold5


def val_part(key):
    """"A" or "B" (about 50/50) for a validation molecule, None for a training molecule.

    Val A is for tuning. Val B is used once, when picking finals (final models are retrained on
    everything but Val B and checked once on Val B). Uses its own salt, so assign_split and
    fold5 are exactly as before.
    """
    if assign_split(key) != "val":
        return None
    h = int(hashlib.sha256((VALAB_SALT + key).encode("utf-8")).hexdigest()[:8], 16)
    return "A" if h % 100 < 50 else "B"
