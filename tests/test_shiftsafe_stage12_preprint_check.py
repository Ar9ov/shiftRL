"""Test the standalone Stage 12 development-only preprint checker."""
import importlib.util
import pathlib
import unittest

S=pathlib.Path(__file__).resolve().parents[1]/'audits/v1g/scripts/shiftsafe_stage12_preprint_check.py'
spec=importlib.util.spec_from_file_location('stage12',S)
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

class Stage12Tests(unittest.TestCase):
    def test_gate_strict_boundary(self):
        self.assertEqual(audit.gate('original_v1g_gate',4000),0)
        self.assertEqual(audit.gate('original_v1g_gate',4000.01),1)
        self.assertEqual(audit.gate('interval25_gate',5000),0)
        self.assertEqual(audit.gate('interval25_gate',5125),1)

    def test_baselines(self):
        for p in (0,4000,5125,8000):
            self.assertEqual(audit.gate('anchor_d0',p),0)
            self.assertEqual(audit.gate('fixed_d1',p),1)

    def test_reference_fail_counts(self):
        self.assertEqual(audit.EXPECTED_FAILS['accurate'],(0,21,9,0))
        self.assertEqual(audit.EXPECTED_FAILS['overreported_25pct'],(0,21,21,9))
        self.assertEqual(audit.EXPECTED_FAILS['overreported_35pct'],(0,21,21,21))

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError): audit.gate('unknown',4000)

if __name__=='__main__': unittest.main()
