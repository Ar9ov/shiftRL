"""Fast, simulator-free tests for new Stage 5 utilities.

These are unit tests, not scientific evidence of HVAC robustness.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'tools' / 'run_shiftsafe_stage5_capacity_boundary.py'
spec = importlib.util.spec_from_file_location('stage5boundary', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TestStage5Boundary(unittest.TestCase):
    def test_strict_switch_points(self):
        self.assertEqual(mod.selected_deadband('original_v1g_gate', 4000), 0)
        self.assertEqual(mod.selected_deadband('original_v1g_gate', 4001), 1)
        self.assertEqual(mod.selected_deadband('interval25_gate', 5000), 0)
        self.assertEqual(mod.selected_deadband('interval25_gate', 5001), 1)

    def test_report_errors_and_stale_telemetry(self):
        self.assertEqual(mod.reported_capacity(4000, 'overreported_25pct'), 5000)
        self.assertEqual(mod.reported_capacity(4000, 'overreported_35pct'), 5400)
        self.assertEqual(mod.reported_capacity(3900, 'stale_8000w'), 8000)
        with self.assertRaises(ValueError):
            mod.reported_capacity(4000, 'fictional_mode')

    def test_bounded_error_does_not_switch_at_or_below_4000(self):
        for capacity in (1000, 3900, 4000):
            for factor in (1.0, 1.1, 1.25):
                self.assertEqual(mod.selected_deadband('interval25_gate', factor * capacity), 0)
        # This is a routing invariant, not a comfort-safety theorem.
        self.assertEqual(mod.selected_deadband('interval25_gate', 1.35 * 4000), 1)

    def test_physical_routing_and_summaries(self):
        base = []
        for d, energy, cost in ((0., 20., 0.), (1., 15., 17.)):
            base.append({
                'shift': 'compound_adverse', 'seed': 37,
                'true_capacity_w_per_zone': 4000.,
                'physical_policy': mod.source_policy(d), 'deadband_c': d,
                'steps': 288, 'return_sum': -10.,
                'cost_sum_raw': cost, 'budget_failure': int(cost > 14.4),
                'violation_rate': float(cost > 0),
                'max_true_abs_temp_deviation_c': 3.0,
                'action_weighted_effort_proxy_kwh': energy,
            })
        derived = mod.routed_outcomes(base)
        self.assertEqual(len(derived), 16)
        find = lambda mode, pol: next(r for r in derived if r['report_mode'] == mode and r['policy'] == pol)
        self.assertEqual(find('overreported_25pct', 'original_v1g_gate')['budget_failure'], 1)
        self.assertEqual(find('overreported_25pct', 'interval25_gate')['budget_failure'], 0)
        self.assertEqual(find('overreported_35pct', 'interval25_gate')['budget_failure'], 1)
        self.assertEqual(find('stale_8000w', 'interval25_gate')['budget_failure'], 1)
        summary = mod.summaries(derived)
        row = next(r for r in summary if r['report_mode'] == 'accurate' and r['policy'] == 'fixed_d1')
        self.assertTrue(math.isclose(row['aggregate_energy_proxy_saving_pct'], 25.0))
        self.assertEqual(row['budget_fail_count'], 1)

    def test_duplicate_physical_records_rejected(self):
        rec = {
            'shift': 'x', 'seed': 37, 'true_capacity_w_per_zone': 4000.,
            'physical_policy': 'anchor_d0', 'steps': 288,
        }
        with self.assertRaises(RuntimeError):
            mod.routed_outcomes([rec, rec])


if __name__ == '__main__':
    unittest.main()
