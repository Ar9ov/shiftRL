import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audits'/'external'/'scripts'))
import shiftsafe_stage11_boptest_preflight as probe

class Stage11Tests(unittest.TestCase):
    def test_base_allowed(self):
        self.assertEqual(probe.allowed_url('http://127.0.0.1:80/',False),'http://127.0.0.1:80')
    def test_remote_blocked(self):
        with self.assertRaises(ValueError):
            probe.allowed_url('https://api.boptest.net',False)
    def test_bad_case(self):
        with self.assertRaises(ValueError):
            probe.validate_case('../final_test')
    def test_api_payload(self):
        self.assertEqual(probe.payload({'status':200,'payload':{'testid':'abc'}}),{'testid':'abc'})
    def test_unauthorized_session_blocked(self):
        old=probe.request_json
        try:
            probe.request_json=lambda *a,**k: {'status':200,'payload':{}}
            with self.assertRaises(ValueError):
                probe.probe('http://localhost:80','caseA',False,False)
        finally:
            probe.request_json=old

if __name__ == '__main__': unittest.main()
