#!/usr/bin/env python3
"""Freeze selected ShiftSafe development evidence (read-only on project sources).

Only explicitly listed development files are read. Does not import ShiftSafe,
run the simulator, open final/holdout data, or overwrite an existing archive.
Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

STAGE4B = 'results/shiftsafe_stage4b_capacity_metadata_full_v1'
STAGE5 = 'results/shiftsafe_stage5_capacity_boundary_full_v1'
STAGE5_SMOKE = 'results/shiftsafe_stage5_capacity_boundary_smoke_v1'
CHECKS = {
    'tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py': 'e78be2135502b1d8c1bf5ee5bcbd52e9f8709603d8a10dab5b474ac90683e138',
    'tools/run_shiftsafe_stage4b_capacity_metadata_validation.py': 'd54a43a2d530ff46f992f7fc8f9daf5865ea19ed57bb734a71393a7925cdf7c2',
    'tools/run_shiftsafe_stage5_capacity_boundary.py': '7bcd02dd745a281737fae28ff0f2c023cfebf172b1654f3402fc317173feb82e',
    'src/shiftsafe/shift_envs.py': '6c79514768dd10f23a906048909767b830293cc00b28ce5b8552b0f3a0f47284',
    'src/shiftsafe/splits.py': 'd4a28e0978fbaede9f43b1e182e4486d4203987a45154ce6a1b5316137c5c546',
    'results/shiftsafe_v1b_broad_validation_v1/bias_estimator_best.pt': 'd7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648',
    'results/SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS': 'f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2',
    f'{STAGE4B}/manifest.json': 'ba93d6415f83f2f56f04ac6546cb4afbe10e0669412de6cde36457756870094f',
    f'{STAGE4B}/episode_metrics.csv': 'b3a94b575707478ebf5bbfaeba245f7415bb986a838e2efacb5dde7f48531f59',
    f'{STAGE4B}/summary.csv': '7f65c3539eaddf6c8f21cf62cdcfb792e74bf08c09ce608ecf0daee78377ac71',
    f'{STAGE5}/physical_episodes.csv': 'a45287f1ac3f17f6372e561c67b8b091901876dd5d651dfd8ab319e7c38be23d',
    f'{STAGE5}/policy_outcomes.csv': 'f35319deff2e6dbb61d72e501ac024ca79a6272dff6ead65c38c14291e9855dc',
    f'{STAGE5}/summary.csv': 'c253a3202ac6db7a426a7f302e8e07f8d2f4138cb690758a0cc9d0a25c8e523d',
}
FREEZE = 'results/SHIFTSAFE_V1G_CANDIDATE_FREEZE_SHA256SUMS'
DEVELOPMENT_DATA = [
    f'{STAGE4B}/manifest.json', f'{STAGE4B}/episode_metrics.csv', f'{STAGE4B}/summary.csv',
    f'{STAGE5}/manifest.json', f'{STAGE5}/physical_episodes.csv',
    f'{STAGE5}/policy_outcomes.csv', f'{STAGE5}/summary.csv',
    'audits/v1g/reports/SHIFTSAFE_STAGE5_LOCAL_RECHECK.json',
]
RESULT_EXPECTED = {
    ('accurate', 'original_v1g_gate'): 9,
    ('accurate', 'interval25_gate'): 0,
    ('overreported_25pct', 'original_v1g_gate'): 21,
    ('overreported_25pct', 'interval25_gate'): 9,
    ('overreported_35pct', 'original_v1g_gate'): 21,
    ('overreported_35pct', 'interval25_gate'): 21,
    ('stale_8000w', 'original_v1g_gate'): 21,
    ('stale_8000w', 'interval25_gate'): 21,
}


def digest_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_path(root: Path, rel: str) -> Path:
    path = Path(rel)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Unsafe relative path: {rel}')
    full = (root / path).resolve()
    if not full.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes repo: {rel}')
    return full


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as fd:
        return list(csv.DictReader(fd))


def check_manifest(repo: Path, rel: str, errors: list[str]) -> dict:
    manifest = json.loads(safe_path(repo, rel).read_text('utf-8'))
    for name, expected in manifest.get('output_sha256', manifest.get('outputs_sha256', {})).items():
        path = safe_path(repo, str(Path(rel).parent / name))
        got = digest(path) if path.is_file() else 'MISSING'
        if got != expected:
            errors.append(f'OUTPUT SHA FAIL: {path.relative_to(repo)}')
    if manifest.get('test_used') is not False:
        errors.append(f'Expected test_used=false: {rel}')
    return manifest


def evaluate(repo: Path) -> tuple[dict, list[str]]:
    errors = []
    verified = {}
    for rel, expected in CHECKS.items():
        p = safe_path(repo, rel)
        observed = digest(p) if p.is_file() else 'MISSING'
        verified[rel] = observed
        if observed != expected:
            errors.append(f'SHA FAIL {rel}: {observed} != {expected}')

    fpath = safe_path(repo, FREEZE)
    if not fpath.is_file():
        errors.append(f'MISSING {FREEZE}')
    else:
        entries = []
        for line in fpath.read_text('utf-8').splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r'([a-fA-F0-9]{64})  (.+)', line)
            if not match:
                errors.append('Malformed V1-G freeze entry')
                continue
            sha, rel = match.groups()
            entries.append(rel)
            try:
                path = safe_path(repo, rel)
                if not path.is_file() or digest(path).lower() != sha.lower():
                    errors.append(f'V1-G freeze mismatch {rel}')
            except ValueError as exc:
                errors.append(str(exc))
        if len(entries) != 8:
            errors.append(f'V1-G freeze manifest expected 8 entries, observed {len(entries)}')
        verified[FREEZE] = digest(fpath)

    m4 = check_manifest(repo, f'{STAGE4B}/manifest.json', errors)
    m5 = check_manifest(repo, f'{STAGE5}/manifest.json', errors)
    if m4.get('phase') != 'full' or m5.get('phase') != 'full':
        errors.append('Expected full manifests')
    if m5.get('days') != [37, 117, 197]:
        errors.append('Unexpected Stage5 development days')
    if m5.get('generator_sha256') != CHECKS['tools/run_shiftsafe_stage5_capacity_boundary.py']:
        errors.append('Stage5 generator SHA mismatch with manifest')
    if m4.get('new_runner_sha256') != CHECKS['tools/run_shiftsafe_stage4b_capacity_metadata_validation.py']:
        errors.append('Stage4B generator SHA mismatch with manifest')
    if m5.get('budget') != 14.4 or m4.get('budget') != 14.4:
        errors.append('Budget mismatch')

    p4 = read_csv(safe_path(repo, f'{STAGE4B}/episode_metrics.csv'))
    p5 = read_csv(safe_path(repo, f'{STAGE5}/physical_episodes.csv'))
    r5 = read_csv(safe_path(repo, f'{STAGE5}/policy_outcomes.csv'))
    if len(p4) != 192 or len(p5) != 84 or len(r5) != 672:
        errors.append(f'Unexpected counts: Stage4B={len(p4)}, Stage5 physical={len(p5)}, routed={len(r5)}')
    if len({(r['shift'], r['seed'], r['true_capacity_w_per_zone'], r['physical_policy']) for r in p5}) != len(p5):
        errors.append('Stage5 physical episodes have duplicate keys')
    group = defaultdict(list)
    for r in r5:
        group[(r['report_mode'], r['policy'])].append(r)
    for key, fail_expected in RESULT_EXPECTED.items():
        rows = group.get(key, [])
        if len(rows) != 42:
            errors.append(f'Expected 42 routed scenarios for {key}, got {len(rows)}')
        elif sum(int(x['budget_failure']) for x in rows) != fail_expected:
            errors.append(f'Unexpected budget failures for {key}')
    phys_fail = {}
    for cap in [3900, 4000, 4100, 4800, 5000, 5200, 6000]:
        rows = [r for r in p5 if float(r['true_capacity_w_per_zone']) == cap and r['physical_policy'] == 'fixed_d1']
        phys_fail[str(cap)] = sum(int(r['budget_failure']) for r in rows)
        if len(rows) != 6:
            errors.append(f'Expected 6 fixed deadband physical episodes at {cap}, got {len(rows)}')
    if phys_fail != {'3900': 6, '4000': 6, '4100': 6, '4800': 2, '5000': 1, '5200': 0, '6000': 0}:
        errors.append(f'Stage5 failure pattern changed: {phys_fail}')
    for rel in DEVELOPMENT_DATA:
        if not safe_path(repo, rel).is_file():
            errors.append(f'MISSING EVIDENCE {rel}')
    recheck = safe_path(repo, 'audits/v1g/reports/SHIFTSAFE_STAGE5_LOCAL_RECHECK.json')
    if recheck.is_file():
        payload = json.loads(recheck.read_text('utf-8'))
        if payload.get('status') != 'PASS_PACKET_CSV_AND_ROUTING_AUDIT' or payload.get('errors'):
            errors.append('Local independent Stage5 recheck is not PASS')

    report = {
        'status': 'PASS_DEVELOPMENT_EVIDENCE_FREEZE' if not errors else 'STOP',
        'source_and_manifest_hashes': verified,
        'stage4b_development_records': len(p4),
        'stage5_physical_rollouts': len(p5),
        'stage5_routed_rows': len(r5),
        'stage5_distinct_scenarios': len(p5)//2,
        'stage5_fixed_deadband_failures_by_capacity': phys_fail,
        'stage5_25pct_gate_failures': {f'{k[0]}:{k[1]}': sum(int(x['budget_failure']) for x in group[k]) for k in RESULT_EXPECTED},
        'limits': [
            'Evidence is development-only; not independent confirmation.',
            'Stage5 routed outcomes are selections of 84 physical trajectories, not independent rollouts.',
            'Historical development day reuse outside enumerated cohorts is UNVERIFIED.',
            'Historical final-test access outside these provided source/logs is UNVERIFIED.',
            'Action-weighted HVAC proxy is NOT measured electrical energy.',
            'The capacity-interval gate has NO formal comfort-safety guarantee.',
        ],
        'errors': errors,
    }
    return report, errors


def create_freeze(repo: Path, out: Path, report: dict) -> None:
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    # Write a complete archive to a temporary path, then publish atomically.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.shiftsafe_stage6_', suffix='.zip', dir=out.parent, delete=False) as f:
            tmp = Path(f.name)
        files = DEVELOPMENT_DATA + [
            'tools/run_shiftsafe_stage5_capacity_boundary.py',
            'tools/run_shiftsafe_stage4b_capacity_metadata_validation.py',
            'tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py',
            'src/shiftsafe/splits.py', 'src/shiftsafe/shift_envs.py',
            FREEZE,
        ]
        sha_records = {}
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for rel in files:
                source = safe_path(repo, rel)
                blob = source.read_bytes()
                z.writestr(rel, blob)
                sha_records[rel] = digest_bytes(blob)
            meta = {
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'role': 'SELECTED DEVELOPMENT EVIDENCE ONLY, NOT INDEPENDENT CONFIRMATION',
                'included_file_sha256': sha_records,
                'audit': report,
                'freeze_script_sha256': digest(Path(__file__)),
                'final_test_read': False,
            }
            z.writestr('STAGE6_DEVELOPMENT_FREEZE_MANIFEST.json', json.dumps(meta, indent=2, sort_keys=True)+'\n')
        # Catch corrupted generated zip before publishing.
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise RuntimeError('Corrupt ZIP')
        if out.exists():
            raise FileExistsError(f'Output already exists: {out}')
        os.rename(tmp, out)
        tmp = None
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.out or (repo / 'research/publication/evidence/SHIFTSAFE_STAGE6_EVIDENCE_FREEZE_v1.zip')
    out = out.expanduser().absolute()
    if not out.is_relative_to(repo):
        print('STOP: output must stay inside project repository', file=sys.stderr)
        return 2
    try:
        report, errors = evaluate(repo)
        if errors:
            print(json.dumps(report, indent=2, sort_keys=True))
            return 2
        create_freeze(repo, out, report)
        report['archive'] = str(out)
        report['archive_sha256'] = digest(out)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, AssertionError, zipfile.BadZipFile) as exc:
        print(f'STOP: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
