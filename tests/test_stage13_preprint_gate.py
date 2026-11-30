import importlib.util
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / 'audits/v1g/scripts/stage13_preprint_gate.py'
SPEC = importlib.util.spec_from_file_location('stage13', PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

class Stage13Tests(unittest.TestCase):
    def test_empty_repo_does_not_pass(self):
        with tempfile.TemporaryDirectory() as td:
            result = MOD.inspect(td)
            self.assertEqual(result['status'], 'HOLD_MISSING_PREPRINT_FILES')
            self.assertFalse(result['submission_authorized'])
    def test_no_final_data_inspected(self):
        with tempfile.TemporaryDirectory() as td:
            result = MOD.inspect(td)
            self.assertFalse(result['final_or_test_results_read'])
            self.assertFalse(result['controller_or_simulator_executed'])
    def test_no_submission_authorization(self):
        with tempfile.TemporaryDirectory() as td:
            result = MOD.inspect(td)
            self.assertFalse(result['submission_authorized'])

if __name__ == '__main__':
    unittest.main()
