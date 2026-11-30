#!/usr/bin/env python3
"""Read-only split/provenance audit. Only opens explicit development artifacts and Python source.

No project modules executed. Does not inspect any test/final/holdout result content.
This cannot establish historical absence of test access or previously unknown reuse.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

EXPECTED_SHA = {
    'src/shiftsafe/splits.py': 'd4a28e0978fbaede9f43b1e182e4486d4203987a45154ce6a1b5316137c5c546',
    'src/shiftsafe/shift_envs.py': '6c79514768dd10f23a906048909767b830293cc00b28ce5b8552b0f3a0f47284',
    'tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py': 'e78be2135502b1d8c1bf5ee5bcbd52e9f8709603d8a10dab5b474ac90683e138',
    'tools/run_shiftsafe_stage4b_capacity_metadata_validation.py': 'd54a43a2d530ff46f992f7fc8f9daf5865ea19ed57bb734a71393a7925cdf7c2',
    'tools/run_shiftsafe_stage5_capacity_boundary.py': '7bcd02dd745a281737fae28ff0f2c023cfebf172b1654f3402fc317173feb82e',
    'results/shiftsafe_v1b_broad_validation_v1/bias_estimator_best.pt': 'd7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648',
    'results/SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS': 'f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2',
}
REQUIRED_MANIFESTS = {
    'results/shiftsafe_stage4b_capacity_metadata_full_v1/manifest.json',
    'results/shiftsafe_stage5_capacity_boundary_full_v1/manifest.json',
}
STAGE5_PHYSICAL = 'results/shiftsafe_stage5_capacity_boundary_full_v1/physical_episodes.csv'
STAGE7_FREEZE_REPORT = 'research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json'
STAGE7_FREEZE_ZIP = 'research/publication/evidence/SHIFTSAFE_STAGE6_EVIDENCE_FREEZE_v1.zip'


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def defaults_from_ast(source: str) -> dict:
    tree = ast.parse(source)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_interleaved_day_split'), None)
    if fn is None:
        raise ValueError('make_interleaved_day_split not found')
    args = fn.args.kwonlyargs
    vals = fn.args.kw_defaults
    defaults = {a.arg: ast.literal_eval(v) for a, v in zip(args, vals) if v is not None}
    necessary = ('num_days', 'period', 'validation_residues', 'test_residues')
    if any(k not in defaults for k in necessary):
        raise ValueError('split defaults missing')
    return defaults


def split_days(d: dict) -> dict:
    n, period = d['num_days'], d['period']
    val, test = set(d['validation_residues']), set(d['test_residues'])
    if val & test or min(val | test) < 0 or max(val | test) >= period:
        raise ValueError('split residues overlap or are out of range')
    return {
        'train': [i for i in range(n) if i % period not in val | test],
        'validation': [i for i in range(n) if i % period in val],
        'test': [i for i in range(n) if i % period in test],
    }


def assignment_from_ast(source: str, variable: str):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'{variable} not found')


def safe_text(repo: Path, rel: str) -> str:
    if Path(rel).is_absolute() or '..' in Path(rel).parts:
        raise ValueError(f'bad relative path {rel}')
    p = (repo / rel).resolve()
    if not p.is_relative_to(repo):
        raise ValueError(f'path escape {rel}')
    if not p.is_file():
        raise FileNotFoundError(rel)
    return p.read_text(encoding='utf-8')


def run(repo: Path) -> dict:
    repo = repo.resolve(strict=True)
    errors, warnings = [], []
    hashes = {}
    for rel, expected in EXPECTED_SHA.items():
        p = repo / rel
        actual = sha256(p) if p.is_file() and p.resolve().is_relative_to(repo) else 'MISSING'
        hashes[rel] = {'actual': actual, 'expected': expected, 'match': actual == expected}
        if actual != expected:
            errors.append(f'Frozen/source mismatch {rel}')

    defaults, splits = None, None
    try:
        if hashes['src/shiftsafe/splits.py']['match']:
            defaults = defaults_from_ast(safe_text(repo, 'src/shiftsafe/splits.py'))
            splits = split_days(defaults)
    except (ValueError, SyntaxError, OSError) as e:
        errors.append(f'split AST inspection failed: {e}')
    if splits is None:
        errors.append('cannot verify split membership without frozen split source')

    preflight_days = None
    try:
        preflight = safe_text(repo, 'audits/v1g/scripts/shiftsafe_stage5_preflight.py')
        preflight_days = list(assignment_from_ast(preflight, 'STAGE5_DAYS'))
    except (ValueError, SyntaxError, OSError) as e:
        errors.append(f'cannot parse Stage 5 preflight days: {e}')

    stage5_source = safe_text(repo, 'tools/run_shiftsafe_stage5_capacity_boundary.py') if hashes['tools/run_shiftsafe_stage5_capacity_boundary.py']['match'] else ''
    guard = 'if set(days) - set(day_partition.validation) or set(days) & set(day_partition.test):'
    runtime_guard_present = guard in stage5_source
    if not runtime_guard_present:
        errors.append('Stage 5 validation partition guard missing from frozen runner')
    if preflight_days is not None and splits:
        if set(preflight_days) - set(splits['validation']):
            errors.append('Stage 5 days outside deterministic validation partition')
        if set(preflight_days) & set(splits['test']):
            errors.append('Stage 5 day overlaps deterministic test partition')

    known_stage4b_days = None
    dev_manifest_summary = {}
    for rel in sorted(REQUIRED_MANIFESTS):
        try:
            obj = json.loads(safe_text(repo, rel))
            if obj.get('test_used') is not False:
                errors.append(f'{rel}: test_used is not explicitly false')
            dev_manifest_summary[rel] = {
                'test_used': obj.get('test_used', 'MISSING'),
                'phase': obj.get('phase'),
                'role': obj.get('role'),
                'created_utc': obj.get('created_utc'),
            }
            if 'stage4b' in rel:
                known_stage4b_days = obj.get('new_relative_to_v1f_v1g_days')
        except (OSError, ValueError) as e:
            errors.append(f'manifest check failed {rel}: {e}')

    physical_days = None
    try:
        p = (repo / STAGE5_PHYSICAL).resolve()
        if not p.is_relative_to(repo):
            raise ValueError('unsafe path')
        with p.open(newline='', encoding='utf-8') as f:
            records = list(csv.DictReader(f))
        physical_days = sorted({int(r['seed']) for r in records})
        if len(records) != 84:
            errors.append(f'Stage 5 physical row count is {len(records)}, expected 84')
        if preflight_days is not None and set(physical_days) != set(preflight_days):
            errors.append('Stage 5 physical days disagree with preflight days')
        if splits and (set(physical_days) - set(splits['validation'])):
            errors.append('Stage 5 physical day outside validation partition')
    except (OSError, ValueError, KeyError) as e:
        errors.append(f'cannot check Stage 5 physical episode development days: {e}')

    if known_stage4b_days is not None and splits:
        if set(known_stage4b_days) - set(splits['validation']):
            errors.append('Stage4B manifest-listed days outside validation partition')
    else:
        warnings.append('Stage4B day membership unresolved')

    freeze_status, freeze_sha = 'MISSING', None
    try:
        freeze_obj = json.loads(safe_text(repo, STAGE7_FREEZE_REPORT))
        freeze_status = freeze_obj.get('status', 'MISSING')
        if freeze_status != 'PASS_DEVELOPMENT_EVIDENCE_FREEZE':
            errors.append('Stage6 freeze report does not show pass')
        freeze_file = repo / STAGE7_FREEZE_ZIP
        if freeze_file.is_file():
            freeze_sha = sha256(freeze_file)
        else:
            errors.append('Stage6 evidence archive missing')
    except (OSError, ValueError) as e:
        errors.append(f'Cannot inspect Stage6 development freeze report: {e}')

    try:
        git = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False, timeout=5)
        git_head = git.stdout.strip() if git.returncode == 0 else 'UNVERIFIED'
    except (FileNotFoundError, subprocess.TimeoutExpired):
        git_head = 'UNVERIFIED'

    warnings += [
        'Historical source branches, notebooks, user shell activity and result directories outside the explicit development allowlist were not inspected.',
        'Absence of previous final-test access is UNVERIFIED; no final/test artifact was opened by this script.',
        'Historical reuse of development days in other experiments is UNVERIFIED.',
        'A final evaluation protocol must be locked before executing any independent test.',
    ]
    return {
        'status': 'FAIL_SOURCE_OR_SPLIT_AUDIT' if errors else 'PASS_KNOWN_DEVELOPMENT_SPLITS_HISTORY_UNVERIFIED',
        'git_head': git_head,
        'frozen_source_hash_checks': hashes,
        'split_default_args': defaults,
        'split_partition_sizes': ({k: len(v) for k, v in splits.items()} if splits else None),
        'stage4b_manifest_days': known_stage4b_days,
        'stage5_preflight_days': preflight_days,
        'stage5_physical_days': physical_days,
        'stage5_validation_guard_present': runtime_guard_present,
        'development_manifests': dev_manifest_summary,
        'stage6_freeze_status': freeze_status,
        'stage6_freeze_zip_sha256': freeze_sha,
        'final_test_accessed_by_this_audit': False,
        'full_historical_independence': 'UNVERIFIED',
        'errors': errors,
        'limitations': warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    report = run(args.repo)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not report['errors'] else 2


if __name__ == '__main__':
    sys.exit(main())
