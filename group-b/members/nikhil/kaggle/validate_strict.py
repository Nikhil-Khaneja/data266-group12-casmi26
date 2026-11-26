"""Strict local validator for a Kaggle submission.csv (aggregates only). Uses RDKit (local check only).

    uv run --with rdkit --with pyarrow python -I members/nikhil/kaggle/validate_strict.py submission.csv test.parquet [--full]
The second argument is the test.parquet the notebook ran on (ids are taken from it, as Kaggle's re-run does) or a
sample_submission.csv. Checks: header exactly molecule_id,smiles; the ids are exactly the unique test molecule_ids, each
once, none extra or missing; '\\n' line ends (like the sample), no quotes, final newline; every row has 1 to 25
';'-separated SMILES (exactly 25 with --full), all distinct, none empty/NaN, all parse in RDKit.
Exit code 0 = valid.
"""
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
full = "--full" in sys.argv
sub_p, ids_p = args[:2]
if ids_p.endswith(".parquet"):
    import pyarrow.parquet as pq
    want = list(dict.fromkeys(m for m in pq.read_table(ids_p, columns=["molecule_id"])["molecule_id"].to_pylist() if m))
else:
    want = [ln.split(",", 1)[0] for ln in open(ids_p).read().split("\n")[1:] if ln]
raw = open(sub_p, "rb").read()
bad = []
if not raw:
    bad.append("empty file")
if b"\r" in raw:
    bad.append("contains \\r (the sample uses \\n only)")
if not raw.endswith(b"\n"):
    bad.append("no final newline")
if b'"' in raw:
    bad.append("contains quote characters")
lines = raw.decode("utf-8").split("\n")[:-1]
if not lines or lines[0] != "molecule_id,smiles":
    bad.append("header %r" % (lines[:1],))
ids = [x.split(",", 1)[0] for x in lines[1:]]
if len(set(ids)) != len(ids):
    bad.append("repeated molecule_id: %d rows, %d distinct" % (len(ids), len(set(ids))))
if set(ids) != set(want):
    bad.append("ids differ from the test: %d missing, %d extra" % (len(set(want) - set(ids)), len(set(ids) - set(want))))
n_ok = n_parse = 0
sizes = []
for i, ln in enumerate(lines[1:], 1):
    if ln.count(",") != 1:
        bad.append("row %d: expected exactly one comma" % i)
        continue
    cells = ln.split(",")[1].split(";")
    sizes.append(len(cells))
    if len(cells) > 25 or len(cells) < (25 if full else 1):
        bad.append("row %d has %d SMILES" % (i, len(cells)))
    if len(set(cells)) != len(cells):
        bad.append("row %d has duplicate SMILES (%d distinct)" % (i, len(set(cells))))
    if any(c == "" or c.lower() in ("nan", "none", "null") for c in cells):
        bad.append("row %d has an empty or null cell" % i)
    unparsed = sum(Chem.MolFromSmiles(c) is None for c in cells if c)
    if unparsed:
        bad.append("row %d: %d SMILES do not parse" % (i, unparsed))
        n_parse += unparsed
    n_ok += not unparsed
print("rows %d (test molecules %d); rows with all SMILES parsing: %d; unparsable SMILES: %d; SMILES per row min %d max %d" % (
    len(lines) - 1, len(want), n_ok, n_parse, min(sizes or [0]), max(sizes or [0])))
print("problems: %d" % len(bad))
for b in bad[:10]:
    print(" -", b)
sys.exit(1 if bad else 0)
