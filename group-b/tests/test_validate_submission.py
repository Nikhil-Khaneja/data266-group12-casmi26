"""Tests for validate_submission.py using synthetic text (no competition data)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from validate_submission import validate  # noqa: E402

GOOD = "molecule_id,smiles\nm_1,CCO;CCC\nm_2,CCN\n"


def fails(text, ids=None, name="submission.csv"):
    return validate(text, ids, name)[0]


class ValidatorTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(fails(GOOD, {"m_1", "m_2"}), [])

    def test_exactly_25_ok_26_fails(self):
        ok = "molecule_id,smiles\nm_1," + ";".join("C%d" % i for i in range(25)) + "\n"
        bad = "molecule_id,smiles\nm_1," + ";".join("C%d" % i for i in range(26)) + "\n"
        self.assertEqual(fails(ok), [])
        self.assertTrue(any("max 25" in e for e in fails(bad)))

    def test_fewer_than_25_is_warning_only(self):
        errors, warnings = validate(GOOD)
        self.assertEqual(errors, [])
        self.assertTrue(any("fewer than 25" in w for w in warnings))

    def test_wrong_filename(self):
        self.assertTrue(any("named" in e for e in fails(GOOD, name="out.csv")))

    def test_path_with_directory_is_fine(self):
        self.assertEqual(fails(GOOD, name="/kaggle/working/submission.csv"), [])

    def test_empty_file(self):
        self.assertTrue(fails(""))

    def test_wrong_header(self):
        self.assertTrue(any("header" in e for e in fails("id,smiles\nm_1,CCO\n")))
        self.assertTrue(any("header" in e for e in fails("molecule_id\nm_1\n")))

    def test_header_only(self):
        self.assertTrue(any("no data" in e for e in fails("molecule_id,smiles\n")))

    def test_repeated_molecule_id(self):
        self.assertTrue(any("repeated" in e for e in fails(GOOD + "m_1,CCC\n")))

    def test_nulls(self):
        self.assertTrue(any("empty smiles" in e for e in fails("molecule_id,smiles\nm_1,\n")))
        self.assertTrue(any("empty molecule_id" in e for e in fails("molecule_id,smiles\n,CCO\n")))
        self.assertTrue(any("empty SMILES" in e for e in fails("molecule_id,smiles\nm_1,CCO;;CCC\n")))
        self.assertTrue(any("empty SMILES" in e for e in fails("molecule_id,smiles\nm_1,CCO;\n")))

    def test_wrong_column_count(self):
        self.assertTrue(any("columns" in e for e in fails("molecule_id,smiles\nm_1,CCO,x\n")))

    def test_duplicate_in_row_fails(self):
        self.assertTrue(any("duplicate" in e for e in fails("molecule_id,smiles\nm_1,CCO;CCO\n")))

    def test_crlf_fails(self):
        self.assertTrue(any("CR" in e for e in fails(GOOD.replace("\n", "\r\n"))))

    def test_single_smiles_row_is_valid(self):
        self.assertEqual(fails("molecule_id,smiles\nm_1,CCO\n"), [])

    def test_expected_ids(self):
        errs = fails(GOOD, {"m_2", "m_3"})
        self.assertEqual(len(errs), 2)
        self.assertTrue(any("missing" in e for e in errs))
        self.assertTrue(any("unexpected" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
