#!/usr/bin/env python3
"""Stage 12 READ-ONLY audit of frozen Stage 5 DEVELOPMENT metrics.

Only the allowlisted Stage 5 development files are opened; no imports from
ShiftSafe, controller execution, model loads, or access to reserved test files.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

REL = Path('results/shiftsafe_stage5_capacity_boundary_full_v1')
FILES = ('physical_episodes.csv', 'policy_outcomes.csv', 'summary.csv')
MODES = ('accurate','overreported_25pct','overreported_35pct','stale_8000w')
POLICIES = ('anchor_d0','fixed_d1','original_v1g_gate','interval25_gate')
EXPECTED_FAILS = {
  'accurate': (0,21,9,0),
  'overreported_25pct': (0,21,21,9),
  'overreported_35pct': (0,21,21,21),
  'stale_8000w': (0,21,21,21),
}
EXPECTED_EFFORT_ACCURATE = (6423.462165665627,5945.879359,6080.829567,6285.288879)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def gate(policy, reported):
    if policy == 'anchor_d0': return 0.0
    if policy == 'fixed_d1': return 1.0
    if policy == 'original_v1g_gate': return float(reported > 4000.0)
    if policy == 'interval25_gate': return float(reported > 5000.0)
    raise ValueError('unknown policy')


def load_csv(path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check(root):
    base = root / REL
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
    failures = []
    if manifest.get('test_used') is not False or manifest.get('development_only') is not True:
        failures.append('manifest does not label this evidence development-only/test unused')
    if manifest.get('phase') != 'full': failures.append('not the full Stage 5 phase')
    for name in FILES:
        measured = digest((base/name).read_bytes())
        if measured != manifest['output_sha256'].get(name):
            failures.append('SHA-256 mismatch: '+name)
    if failures: return {'status':'FAIL_STAGE12_READ_ONLY_CHECK','failures':failures}
    phys = load_csv(base/FILES[0]); routed = load_csv(base/FILES[1]); summary = load_csv(base/FILES[2])
    if len(phys)!=84 or len(routed)!=672 or len(summary)!=16:
        failures.append('unexpected physical/routed/summary row count')
    phys_map={}
    for r in phys:
        key=(r['shift'],r['seed'],r['true_capacity_w_per_zone'],r['physical_policy'])
        if key in phys_map: failures.append('duplicate physical key')
        phys_map[key]=r
        if int(r['steps'])!=288: failures.append('unexpected physical episode length')
        if int(r['budget_failure'])!=int(float(r['cost_sum_raw'])>14.4+1e-12):
            failures.append('invalid physical budget-failure flag')
    counts=Counter(); n=Counter(); energy=defaultdict(float)
    for r in routed:
        mode,policy=r['report_mode'],r['policy']
        if mode not in MODES or policy not in POLICIES:
            failures.append('unknown mode/policy in routed record');continue
        try:
            expected_deadband=gate(policy,float(r['reported_capacity_w_per_zone']))
            selected=float(r['selected_deadband_c'])
            if not math.isclose(expected_deadband,selected,abs_tol=1e-9):
                failures.append('gate mismatch in routed record')
            physical='fixed_d1' if expected_deadband else 'anchor_d0'
            if r['physical_policy'] != physical:
                failures.append('physical-policy routing mismatch')
            key=(r['shift'],r['seed'],r['true_capacity_w_per_zone'],physical)
            source=phys_map.get(key)
            if source is None:
                failures.append('no physical source for routed record')
            else:
                for field in ('cost_sum_raw','action_weighted_effort_proxy_kwh','return_sum'):
                    if not math.isclose(float(r[field]),float(source[field]),rel_tol=1e-10,abs_tol=1e-10):
                        failures.append('routed physical metric mismatch: '+field)
            fail=int(r['budget_failure'])
            if fail!=int(float(r['cost_sum_raw'])>14.4+1e-12):
                failures.append('invalid routed budget flag')
            counts[(mode,policy)]+=fail
            n[(mode,policy)]+=1
            energy[(mode,policy)]+=float(r['action_weighted_effort_proxy_kwh'])
        except (KeyError,ValueError) as e:
            failures.append('malformed routed row: '+str(e))
    for mode in MODES:
        for idx,policy in enumerate(POLICIES):
            if n[(mode,policy)]!=42 or counts[(mode,policy)]!=EXPECTED_FAILS[mode][idx]:
                failures.append('failure count discrepancy: '+mode+'/'+policy)
    for idx,policy in enumerate(POLICIES):
        if not math.isclose(energy[('accurate',policy)],EXPECTED_EFFORT_ACCURATE[idx], rel_tol=1e-8,abs_tol=1e-5):
            failures.append('energy proxy discrepancy: '+policy)
    boundary=[r for r in phys if r['physical_policy']=='fixed_d1' and float(r['true_capacity_w_per_zone'])==4100.0]
    if len(boundary)!=6 or any(int(r['budget_failure'])!=1 for r in boundary):
        failures.append('4100 W physical counterexample did not reproduce')
    else:
        for r in boundary:
            if float(r['cost_sum_raw'])<=14.4: failures.append('4100 W cost <= budget')
    return {
      'status': 'PASS_STAGE12_DEVELOPMENT_CLAIM_RECHECK' if not failures else 'FAIL_STAGE12_READ_ONLY_CHECK',
      'failures': sorted(set(failures)),
      'provenance':'frozen Stage 5 DEVELOPMENT archive, not independent confirmation',
      'physical_rollouts':len(phys), 'routed_records':len(routed),
      'unique_physical_scenarios':len({(x['shift'],x['seed'],x['true_capacity_w_per_zone']) for x in phys}),
      'budget_failures':{mode:{p:counts[(mode,p)] for p in POLICIES} for mode in MODES},
      'at_4100_w_fixed_deadband':{'cases':len(boundary), 'failures':sum(int(x['budget_failure']) for x in boundary),
        'cost_min':min((float(x['cost_sum_raw']) for x in boundary),default=None),
        'cost_max':max((float(x['cost_sum_raw']) for x in boundary),default=None)},
      'actual_report_25pct_example':{'true_capacity_w':4100, 'reported_capacity_w':5125,
        'interval_gate_deadband_c':gate('interval25_gate',5125)},
      'energy_proxy_totals_accurate':{p:energy[('accurate',p)] for p in POLICIES},
      'note':'No simulator, model training, final-test access or frozen file modification.'
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True,type=Path)
    args=parser.parse_args()
    try:
        out=check(args.repo.resolve())
    except (OSError,KeyError,TypeError,ValueError,json.JSONDecodeError) as e:
        out={'status':'FAIL_STAGE12_READ_ONLY_CHECK','failures':[type(e).__name__+': '+str(e)]}
    print(json.dumps(out,sort_keys=True,indent=2))
    return 0 if out['status']=='PASS_STAGE12_DEVELOPMENT_CLAIM_RECHECK' else 1

if __name__=='__main__': sys.exit(main())
