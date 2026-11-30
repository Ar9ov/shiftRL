#!/usr/bin/env python3
"""Read-only Stage 5 packet audit (stdlib only). Does not run project code or a simulator.

Usage:
 python -B audits/v1g/scripts/recheck_stage5_packet_independent.py \
   audits/v1g/evidence/SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip

Checks the three CSV digests per phase, paired physical records, exact gate
routing (including the 25% boundary), all copied rollout metrics, and summary
statistics. This audits the packet, NOT the runner's undistributed source.
"""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

FIELDS = ('steps','return_sum','cost_sum_raw','budget_failure','violation_rate',
          'max_true_abs_temp_deviation_c','action_weighted_effort_proxy_kwh')
MODES = ('accurate','overreported_25pct','overreported_35pct','stale_8000w')
POLICIES = ('anchor_d0','fixed_d1','original_v1g_gate','interval25_gate')


def close(a,b,eps=1e-8):
    return math.isclose(float(a),float(b),rel_tol=eps,abs_tol=eps)


def audit(archive):
    errors=[]
    output={}
    with zipfile.ZipFile(archive) as z:
        for phase,count in [('smoke',4),('full',84)]:
            base=f'results/shiftsafe_stage5_capacity_boundary_{phase}_v1/'
            m=json.loads(z.read(base+'manifest.json'))
            files={}
            for name,digest in m['output_sha256'].items():
                blob=z.read(base+name)
                found=hashlib.sha256(blob).hexdigest()
                if found!=digest: errors.append(f'{phase} checksum mismatch: {name}')
                files[name]=list(csv.DictReader(io.StringIO(blob.decode('utf-8'))))
            p,o,s=(files[x] for x in ['physical_episodes.csv','policy_outcomes.csv','summary.csv'])
            if len(p)!=count: errors.append(f'{phase} expected {count} physical rollouts, got {len(p)}')
            if len(o)!=count*8: errors.append(f'{phase} expected {count*8} routed rows, got {len(o)}')
            if len(s)!=16: errors.append(f'{phase} expected 16 summary rows, got {len(s)}')
            physical={}
            for x in p:
                key=(x['shift'],x['seed'],float(x['true_capacity_w_per_zone']),x['physical_policy'])
                if key in physical: errors.append(f'{phase} duplicate physical key {key}')
                physical[key]=x
                if int(x['steps'])!=288: errors.append(f'{phase} non-288 steps {key}')
                if int(x['budget_failure'])!=int(float(x['cost_sum_raw'])>14.4+1e-12):
                    errors.append(f'{phase} budget failure disagreement {key}')
            observed=set()
            groups=defaultdict(list)
            for x in o:
                mode,policy=x['report_mode'],x['policy']
                t=float(x['true_capacity_w_per_zone'])
                reported={'accurate':t,'overreported_25pct':t*1.25,
                          'overreported_35pct':t*1.35,'stale_8000w':8000.0}.get(mode)
                if reported is None: errors.append(f'{phase} unknown mode: {mode}');continue
                if not close(x['reported_capacity_w_per_zone'],reported):
                    errors.append(f'{phase} wrong report for {mode}, {t}')
                if policy=='anchor_d0': expected_deadband=0
                elif policy=='fixed_d1': expected_deadband=1
                elif policy=='original_v1g_gate': expected_deadband=int(reported>4000.0)
                elif policy=='interval25_gate': expected_deadband=int(reported>5000.0)
                else: errors.append(f'{phase} unknown policy {policy}');continue
                if not close(x['selected_deadband_c'],expected_deadband):
                    errors.append(f'{phase} wrong gate {mode} {policy} {t}')
                expected_source='fixed_d1' if expected_deadband else 'anchor_d0'
                if x['physical_policy']!=expected_source:
                    errors.append(f'{phase} wrong routed source {mode} {policy} {t}')
                physkey=(x['shift'],x['seed'],t,expected_source)
                if physkey not in physical:
                    errors.append(f'{phase} missing physical source {physkey}')
                else:
                    for field in FIELDS:
                        if not close(x[field],physical[physkey][field]):
                            errors.append(f'{phase} routing mismatched {field}: {physkey} {mode} {policy}')
                key=(x['shift'],x['seed'],t,mode,policy)
                if key in observed: errors.append(f'{phase} duplicated routed key {key}')
                observed.add(key)
                groups[(mode,policy)].append(x)
            by_summary={(x['report_mode'],x['policy']):x for x in s}
            anchor={}
            for row in groups.get(('accurate','anchor_d0'),[]):
                anchor[(row['shift'],row['seed'],float(row['true_capacity_w_per_zone']))]=float(row['action_weighted_effort_proxy_kwh'])
            anchor_total=sum(anchor.values())
            for key,rows in groups.items():
                if key not in by_summary:
                    errors.append(f'{phase} missing summary {key}');continue
                raw=by_summary[key]
                e=sum(float(x['action_weighted_effort_proxy_kwh']) for x in rows)
                avg=sum(100*(1-float(x['action_weighted_effort_proxy_kwh'])/anchor[(x['shift'],x['seed'],float(x['true_capacity_w_per_zone']))]) for x in rows)/len(rows)
                checks={
                    'episodes':len(rows),
                    'budget_fail_count':sum(int(x['budget_failure']) for x in rows),
                    'max_cost_sum_raw':max(float(x['cost_sum_raw']) for x in rows),
                    'total_effort_proxy_kwh':e,
                    'anchor_total_effort_proxy_kwh':anchor_total,
                    'aggregate_energy_proxy_saving_pct':100*(1-e/anchor_total),
                    'mean_paired_energy_proxy_saving_pct':avg,
                    'deadband_1_episode_count':sum(float(x['selected_deadband_c'])==1 for x in rows)
                }
                for field,value in checks.items():
                    if not close(raw[field],value):
                        errors.append(f'{phase} mismatched summary {key} {field}: recorded {raw[field]}, recomputed {value}')
            output[phase]={
                'manifest_status':m.get('role',''),
                'checksums_match':all(hashlib.sha256(z.read(base+n)).hexdigest()==h for n,h in m['output_sha256'].items()),
                'physical_rollouts':len(p),'routed_outcomes':len(o),'distinct_scenarios':len(p)//2,
                'results':{mode:{policy:{
                    'failures':sum(int(x['budget_failure']) for x in groups[(mode,policy)]),
                    'denominator':len(groups[(mode,policy)]),
                    'aggregate_energy_saving_pct':round(float(by_summary[(mode,policy)]['aggregate_energy_proxy_saving_pct']),6),
                    'max_cost':round(float(by_summary[(mode,policy)]['max_cost_sum_raw']),6),
                    'active_deadband_count':int(by_summary[(mode,policy)]['deadband_1_episode_count'])
                } for policy in POLICIES} for mode in MODES},
                'fixed_deadband_failures_by_capacity':{
                    str(int(t)):sum(int(x['budget_failure']) for x in p if x['physical_policy']=='fixed_d1' and float(x['true_capacity_w_per_zone'])==t)
                    for t in sorted({float(x['true_capacity_w_per_zone']) for x in p})
                }
            }
    return {'status':'PASS_PACKET_CSV_AND_ROUTING_AUDIT' if not errors else 'FAIL',
            'errors':errors,'scope':'Uploaded ZIP only; source code and historical split reuse not independently verified',
            'phases':output}


if __name__=='__main__':
    if len(sys.argv)!=2:
        print(__doc__,file=sys.stderr);sys.exit(2)
    report=audit(Path(sys.argv[1]))
    print(json.dumps(report,indent=2,sort_keys=True))
    sys.exit(0 if report['status'].startswith('PASS_') else 1)
