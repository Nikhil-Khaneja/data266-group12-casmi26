"""Submission format validator (stdlib only, no RDKit).

Format (docs/RULES_CHECK.md, CORRECTION 2026-11-22; current notebook rules, 2026-11-25):
file named submission.csv, header exactly `molecule_id,smiles`, LF line endings,
one row per molecule, each molecule_id once, no nulls, and the smiles cell holds
1 to 25 DISTINCT SMILES joined by ';'. Fewer than 25 is allowed by Kaggle.
Kaggle itself rejects: a missing column, an empty file, nulls, a repeated
molecule_id, more than 25 guesses. Our own stricter rules (fail here): CR
characters, duplicate SMILES inside a row.
Warning only: rows with fewer than 25 SMILES (allowed).
Chemistry (do the SMILES parse) is NOT checked here; use
tools/kaggle/validate_strict.py for that (needs RDKit).

Usage:
    python3 tests/validate_submission.py path/to/submission.csv [--ids ids.txt | --test-parquet test.parquet]
--ids: text file, one expected molecule_id per line.
--test-parquet: read the unique molecule_id values from a test.parquet (needs pyarrow).
The ids must come from the test.parquet the notebook saw, never from sample_submission.csv.
Exit code 0 = no failures, 1 = at least one failure.
"""
import argparse
import csv
import io
import os
import sys

HEADER = ["molecule_id", "smiles"]
FILENAME = "submission.csv"
MAX_GUESSES = 25


def validate(text, expected_ids=None, filename=FILENAME):
    """Return (errors, warnings) for the raw file text."""
    errors, warnings = [], []
    if os.path.basename(filename) != FILENAME:
        errors.append("file must be named %s, got %s" % (FILENAME, os.path.basename(filename)))
    if not text.strip():
        return errors + ["file is empty"], warnings
    if "\r" in text:
        errors.append("file contains CR characters; LF line endings only")

    rows = list(csv.reader(io.StringIO(text, newline="")))
    if rows[0] != HEADER:
        return errors + ["header must be %s, got %s" % (",".join(HEADER), rows[0])], warnings
    data = rows[1:]
    if not data:
        errors.append("no data rows")

    seen = set()
    short = 0
    for line_no, row in enumerate(data, start=2):
        if len(row) != 2:
            errors.append("line %d: %d columns, expected 2" % (line_no, len(row)))
            continue
        mol, cell = row[0].strip(), row[1].strip()
        if not mol:
            errors.append("line %d: empty molecule_id" % line_no)
        elif mol in seen:
            errors.append("line %d: molecule_id %s repeated" % (line_no, mol))
        seen.add(mol)
        if not cell:
            errors.append("line %d: %s has an empty smiles cell" % (line_no, mol))
            continue
        guesses = [g.strip() for g in cell.split(";")]
        if any(not g for g in guesses):
            errors.append("line %d: %s has an empty SMILES between ';'" % (line_no, mol))
        if len(guesses) > MAX_GUESSES:
            errors.append("line %d: %s has %d SMILES, max %d" % (line_no, mol, len(guesses), MAX_GUESSES))
        if len(set(guesses)) < len(guesses):
            errors.append("line %d: %s has duplicate SMILES in its row" % (line_no, mol))
        if len(guesses) < MAX_GUESSES:
            short += 1
    if short:
        warnings.append("%d row(s) have fewer than %d SMILES (allowed)" % (short, MAX_GUESSES))

    if expected_ids is not None:
        for label, diff in (("missing molecule_ids", expected_ids - seen),
                            ("unexpected molecule_ids", seen - expected_ids)):
            if diff:
                errors.append("%s (%d): %s" % (label, len(diff), sorted(diff)[:5]))
    return errors, warnings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv_path")
    ap.add_argument("--ids", help="text file with one expected molecule_id per line")
    ap.add_argument("--test-parquet", help="read the expected molecule_ids from this test.parquet (needs pyarrow)")
    args = ap.parse_args(argv)
    with open(args.csv_path, newline="") as f:
        text = f.read()
    expected = None
    if args.ids:
        with open(args.ids) as f:
            expected = {ln.strip() for ln in f if ln.strip()}
    if args.test_parquet:
        import pyarrow.parquet as pq  # imported only when asked, keeps the default run stdlib-only
        expected = set(pq.read_table(args.test_parquet, columns=["molecule_id"])["molecule_id"].to_pylist())
    errors, warnings = validate(text, expected, args.csv_path)
    for w in warnings:
        print("WARN:", w)
    for e in errors:
        print("FAIL:", e)
    print("%d failure(s), %d warning(s)" % (len(errors), len(warnings)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
