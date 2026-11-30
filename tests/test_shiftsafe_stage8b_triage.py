import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'audits/v1g/scripts/shiftsafe_stage8b_provenance_triage.py'
spec = importlib.util.spec_from_file_location('stage8b', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Stage8BTriageTests(unittest.TestCase):
    def test_no_parent_escape(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                mod.allowed_file(Path(d), '../other/manifest.json')

    def test_relevant_fields_do_not_expand_outcomes(self):
        with tempfile.TemporaryDirectory() as d:
            repo=Path(d)
            p=repo/'results/shifts_v1_smoke/manifest.json'
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({'test_day_seeds':[6,13,19], 'score':123, 'outcomes':[1,2,3]}))
            x=mod.inspect_manifest(repo,'results/shifts_v1_smoke/manifest.json')
            self.assertEqual(x['relevant_metadata']['test_day_seeds'],[6,13,19])
            self.assertNotIn('score',x['relevant_metadata'])
            self.assertNotIn('outcomes',x['relevant_metadata'])

    def test_manifest_missing(self):
        with tempfile.TemporaryDirectory() as d:
            x=mod.inspect_manifest(Path(d),'results/shifts_v1_smoke/manifest.json')
            self.assertFalse(x['exists'])

    def test_summary_status_is_hold(self):
        with tempfile.TemporaryDirectory() as d:
            repo=Path(d)
            stage8=repo/'stage8.json'
            stage8.write_text(json.dumps({'status':'HISTORICAL_INDEPENDENCE_STILL_UNVERIFIED','candidate_test_days_from_stage7_proposal':[6,13,19]}))
            x=mod.build(repo,stage8)
            self.assertEqual(x['verdict'],'HOLD_CONFIRMATORY_EVALUATION')
            self.assertEqual(x['status'],'TRIAGE_COMPLETE_MANUAL_REVIEW_REQUIRED')

if __name__=='__main__':
    unittest.main()
