"""Unit tests for the metadata-router; no project models or simulator imported."""
import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'audits/v1g/scripts/shiftsafe_stage4_capacity_metadata_counterfactual.py'
spec = importlib.util.spec_from_file_location('shiftsafe_s4', SCRIPT)
s4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s4)


class TestMetadataCounterfactual(unittest.TestCase):
    def test_boundary_and_overestimate(self):
        self.assertEqual(s4.choose_deadband('v1g_nominal_gate', 4000.0), 0.0)
        self.assertEqual(s4.choose_deadband('v1g_nominal_gate', 4400.0), 1.0)
        self.assertEqual(s4.choose_deadband('interval_gate_bound10pct', 4400.0), 0.0)
        self.assertEqual(s4.choose_deadband('interval_gate_bound25pct', 5000.0), 0.0)
        self.assertEqual(s4.choose_deadband('interval_gate_bound25pct', 5000.01), 1.0)

    def test_fixed_policies_ignore_report(self):
        for v in (0.0, 4000.0, 8000.0):
            self.assertEqual(s4.choose_deadband('anchor_d0', v), 0.0)
            self.assertEqual(s4.choose_deadband('fixed_d1', v), 1.0)

    def test_reports_and_invalid(self):
        self.assertEqual(s4.reported_capacity(4000.0, 'scale', 1.25), 5000.0)
        self.assertEqual(s4.reported_capacity(6000.0, 'fixed', 8000.0), 8000.0)
        for invalid in (-1.0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                s4.choose_deadband('v1g_nominal_gate', invalid)

    def test_guard_mitigates_bounded_low_capacity_overreports(self):
        for true_w in (1000.0, 2000.0, 3000.0, 4000.0):
            for eps in (0.10, 0.25):
                policy = 'interval_gate_bound10pct' if eps == 0.10 else 'interval_gate_bound25pct'
                self.assertEqual(s4.choose_deadband(policy, true_w * (1.0 + eps)), 0.0)


if __name__ == '__main__':
    unittest.main()
