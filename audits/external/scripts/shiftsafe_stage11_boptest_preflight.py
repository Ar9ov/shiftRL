#!/usr/bin/env python3
"""Stage 11 BOPTEST metadata-only probe. No simulation, controller, or final tests."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def allowed_url(base: str, allow_remote: bool) -> str:
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('Expected http(s) URL with hostname')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('URL must not contain credentials, query, or fragment')
    if not allow_remote and parsed.hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('Only localhost is allowed by default; pass --allow-remote explicitly')
    if parsed.path.strip('/'):
        raise ValueError('Base URL must not contain a path')
    return base.rstrip('/')


def validate_case(name: str) -> str:
    if not name or not all(c.isalnum() or c in '_-' for c in name):
        raise ValueError('Case ID must contain only letters, digits, underscore, or dash')
    return name


def endpoint(base: str, suffix: str) -> str:
    return base + '/' + suffix.lstrip('/')


def request_json(method: str, url: str, timeout: float = 15):
    req = urllib.request.Request(url, method=method, headers={'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('Response too large')
        result = json.loads(raw)
    if isinstance(result, dict) and 'status' in result and result['status'] != 200:
        raise ValueError(f'BOPTEST API returned status {result["status"]}')
    return result


def payload(d):
    return d.get('payload', d) if isinstance(d, dict) else d


def probe(base, selected_case, select_confirmed, allow_remote, timeout=15):
    base = allowed_url(base, allow_remote)
    result = {
        'status': 'UNVERIFIED',
        'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'scope': 'BOPTEST metadata only; no PUT /initialize, POST /advance, trained model use, or simulator rollouts',
        'url': base,
        'selected_case': selected_case,
        'independent_evaluation': 'NOT RUN',
        'policy_compatibility': 'UNVERIFIED',
        'units_compatibility': 'UNVERIFIED',
    }
    result['version_api'] = request_json('GET', endpoint(base, 'version'), timeout)
    result['testcases_api'] = request_json('GET', endpoint(base, 'testcases'), timeout)
    result['status'] = 'BOPTEST_DISCOVERY_COMPLETE_NOT_EVALUATION'
    if selected_case:
        if not select_confirmed:
            raise ValueError('Case selection requires --confirm-select; this starts a test-case session (but no simulation)')
        case = validate_case(selected_case)
        testid = None
        try:
            selected = payload(request_json('POST', endpoint(base,'testcases/'+case+'/select'),timeout))
            if not isinstance(selected,dict) or not isinstance(selected.get('testid'),str):
                raise ValueError('Cannot parse testid from response')
            testid = selected['testid']
            sid = urllib.parse.quote(testid,safe='')
            # Intentionally do not save testid: sensitive session-like identifier.
            result['selected_testcase_response'] = {'testid_present': True}
            for field in ('name','measurements','inputs','step','scenario','forecast_points'):
                result[field] = payload(request_json('GET', endpoint(base,field+'/'+sid),timeout))
            result['status'] = 'BOPTEST_CASE_METADATA_CAPTURED_NOT_EVALUATION'
        finally:
            if testid:
                try:
                    sid=urllib.parse.quote(testid,safe='')
                    request_json('PUT',endpoint(base,'stop/'+sid),timeout)
                    result['selected_case_stopped'] = True
                except Exception as exc:
                    result['selected_case_stopped'] = False
                    result['stop_error'] = str(exc)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:80')
    p.add_argument('--out', required=True)
    p.add_argument('--case', help='Actual case ID as shown by GET /testcases')
    p.add_argument('--confirm-select',action='store_true',help='Explicitly create and immediately stop a BOPTEST test case session')
    p.add_argument('--allow-remote', action='store_true', help='Permit explicit non-local BOPTEST service')
    p.add_argument('--timeout', type=float,default=15)
    args=p.parse_args(argv)
    out = Path(args.out).resolve()
    if out.exists():
        p.error('Output exists: choose a different filename; no overwrite')
    if not out.parent.exists():
        p.error('Output directory does not exist: create it within the project first')
    try:
        data=probe(args.url,args.case,args.confirm_select,args.allow_remote,args.timeout)
    except (ValueError,urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        data={
            'status':'BOPTEST_PREFLIGHT_INCOMPLETE',
            'error':str(exc),
            'independent_evaluation':'NOT RUN',
            'simulation':'NOT RUN',
            'generated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        code=2
    else:
        code=0
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':data['status'],'report':str(out)}))
    return code


if __name__=='__main__':
    sys.exit(main())
