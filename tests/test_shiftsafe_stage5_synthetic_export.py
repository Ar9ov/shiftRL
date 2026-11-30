"""End-to-end CSV integrity checks using synthetic records (no SustainGym)."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

runner = load('runner', ROOT / 'tools/run_shiftsafe_stage5_capacity_boundary.py')
audit = load('auditor', ROOT / 'audits/v1g/scripts/shiftsafe_stage5_audit_results.py')


@dataclass(frozen=True)
class FakeShift:
    name: str
    hvac_capacity_scale: float


class FakeEnv:
    def __init__(self, maxpower):
        self.unwrapped = self
        self.maxpower = maxpower
        self.timestep = 300.0
        self.parameters = {'target': 22.0}
        self.count = 0
    def reset(self, seed):
        self.count = 0
        return np.array([24.0, 24.0], dtype=np.float32), {}
    def step(self, action):
        self.count += 1
        return np.array([24., 24.], dtype=np.float32), -2., self.count == 288, False, {
            'cost': 0.1, 'constraint_violation': 1.,
            'zone_temperature': np.array([24.5, 24.5]),
        }
    def close(self):
        pass


class FakeThermostat:
    def __init__(self, model, payload, target):
        pass
    def reset(self):
        pass
    def act(self, obs):
        return 0., 0., 0.


class FakeG:
    v1 = type('V1', (), {'BiasCorrectedThermostat': FakeThermostat})
    @staticmethod
    def make_shifted_sustaingym_building(spec, **kwargs):
        return FakeEnv(8000 * spec.hvac_capacity_scale)
    @staticmethod
    def deadband_action(obs, bias, target, deadband):
        error = 22. - obs[:2] + bias
        return np.sign(error) * 0.25 * np.maximum(np.abs(error) - deadband, 0.)


class TestSyntheticExport(unittest.TestCase):
    def test_physical_episode_can_run_without_real_environment(self):
        r = runner.physical_episode(FakeG, FakeShift('compound_adverse', .5),
                                    'compound_adverse', 37, 4000, 1.0, None, {})
        self.assertEqual(r['steps'], 288)
        self.assertEqual(r['budget_failure'], 1)
        self.assertAlmostEqual(r['cost_sum_raw'], 28.8, places=10)
        self.assertGreater(r['action_weighted_effort_proxy_kwh'], 0)

    def test_roundtrip_smoke_artifact_audit(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            toolpath = repo / 'tools/run_shiftsafe_stage5_capacity_boundary.py'
            toolpath.parent.mkdir(parents=True)
            shutil.copy2(ROOT / 'tools/run_shiftsafe_stage5_capacity_boundary.py', toolpath)
            target = repo / 'results/shiftsafe_stage5_capacity_boundary_smoke_v1'
            target.mkdir(parents=True)
            physical = []
            for cap in (3900, 4000):
                for deadband in (0., 1.):
                    physical.append(runner.physical_episode(FakeG, FakeShift('compound_adverse', .5),
                                                           'compound_adverse', 37, cap, deadband, None, {}))
            routed = runner.routed_outcomes(physical)
            summary = runner.summaries(routed)
            for filename, data in [('physical_episodes.csv', physical), ('policy_outcomes.csv', routed),
                                   ('summary.csv', summary)]:
                runner.write_csv(target / filename, data)
            metadata = {
                'phase': 'smoke', 'test_used': False,
                'physical_rollout_count': 4, 'routed_counterfactual_rows': 32,
                'generator_sha256': runner.sha256(toolpath),
                'output_sha256': {n: runner.sha256(target / n) for n in (
                    'physical_episodes.csv', 'policy_outcomes.csv', 'summary.csv')},
            }
            (target / 'manifest.json').write_text(json.dumps(metadata))
            verdict = audit.run(repo, 'smoke')
            self.assertEqual(verdict['status'], 'PASS_CSV_AUDIT', verdict['errors'])


if __name__ == '__main__':
    unittest.main()
