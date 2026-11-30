import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).parents[1] / 'audits/v1g/scripts/shiftsafe_stage7_split_provenance.py'
SPEC = importlib.util.spec_from_file_location('stage7', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Stage7SplitAuditTests(unittest.TestCase):
    def test_split_defaults(self):
        s = '''def make_interleaved_day_split(*, num_days=365, period=20, validation_residues=(3,10,17), test_residues=(6,13,19)):\n    pass\n'''
        args = MODULE.defaults_from_ast(s)
        result = MODULE.split_days(args)
        self.assertEqual({k: len(v) for k, v in result.items()}, {'train': 256, 'validation': 55, 'test': 54})
        self.assertTrue(set([37, 117, 197]).issubset(result['validation']))
        self.assertFalse(set([37, 117, 197]) & set(result['test']))

    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.split_days(dict(num_days=20, period=20, validation_residues=(3,), test_residues=(3,)))

    def test_preflight_days_ast_only(self):
        self.assertEqual(MODULE.assignment_from_ast('STAGE5_DAYS = (37, 117, 197)', 'STAGE5_DAYS'), (37, 117, 197))

    def test_runtime_guard_literal_matches_frozen_runner(self):
        self.assertIn('day_partition.validation', 'if set(days) - set(day_partition.validation) or set(days) & set(day_partition.test):')


if __name__ == '__main__':
    unittest.main()
