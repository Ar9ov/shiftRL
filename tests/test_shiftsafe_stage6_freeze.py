"""No project imports, no test/final access. Run via unittest discovery."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / 'audits/v1g/scripts/shiftsafe_stage6_freeze_evidence.py'
spec = importlib.util.spec_from_file_location('shiftsafe_stage6_freeze_evidence', TOOL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Stage6FreezeGuardrails(unittest.TestCase):
    def test_sha256(self):
        self.assertEqual(mod.digest_bytes(b'abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')

    def test_no_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            with self.assertRaises(ValueError):
                mod.safe_path(p, '../escape.txt')
            with self.assertRaises(ValueError):
                mod.safe_path(p, '/tmp/file')

    def test_allowlist_development_only(self):
        for rel in mod.DEVELOPMENT_DATA:
            self.assertNotIn('final', rel.lower())
            self.assertNotIn('holdout', rel.lower())
            self.assertNotIn('/test', rel.lower())
        self.assertEqual(len(set(mod.DEVELOPMENT_DATA)), len(mod.DEVELOPMENT_DATA))

    def test_expected_failures(self):
        self.assertEqual(mod.RESULT_EXPECTED[('overreported_25pct', 'interval25_gate')], 9)
        self.assertEqual(mod.RESULT_EXPECTED[('accurate', 'interval25_gate')], 0)

    def test_no_archive_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / 'freeze.zip'
            existing.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                mod.create_freeze(root, existing, {'status':'PASS_DEVELOPMENT_EVIDENCE_FREEZE'})
            self.assertEqual(existing.read_bytes(), b'keep')


if __name__ == '__main__':
    unittest.main()
