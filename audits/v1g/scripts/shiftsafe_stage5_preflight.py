#!/usr/bin/env python3
"""Read-only Stage 5 preflight. Does not import project code or access test artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

# Values checked against independently supplied Stage 3/4 packages.
REQUIRED_SHA = {
    'tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py':
        'e78be2135502b1d8c1bf5ee5bcbd52e9f8709603d8a10dab5b474ac90683e138',
    'tools/run_shiftsafe_stage4b_capacity_metadata_validation.py':
        'd54a43a2d530ff46f992f7fc8f9daf5865ea19ed57bb734a71393a7925cdf7c2',
    'results/shiftsafe_v1b_broad_validation_v1/bias_estimator_best.pt':
        'd7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648',
    'results/SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS':
        'f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2',
    'src/shiftsafe/shift_envs.py':
        '6c79514768dd10f23a906048909767b830293cc00b28ce5b8552b0f3a0f47284',
    'src/shiftsafe/splits.py':
        'd4a28e0978fbaede9f43b1e182e4486d4203987a45154ce6a1b5316137c5c546',
}
STAGE4B_DIR = 'results/shiftsafe_stage4b_capacity_metadata_full_v1'
STAGE4B_CSV_SHA = {
    'episode_metrics.csv': 'b3a94b575707478ebf5bbfaeba245f7415bb986a838e2efacb5dde7f48531f59',
    'summary.csv': '7f65c3539eaddf6c8f21cf62cdcfb792e74bf08c09ce608ecf0daee78377ac71',
}
STAGE4B_MANIFEST_SHA = 'ba93d6415f83f2f56f04ac6546cb4afbe10e0669412de6cde36457756870094f'
V1G_FREEZE_FILE = 'results/SHIFTSAFE_V1G_CANDIDATE_FREEZE_SHA256SUMS'
PREVIOUS_DEV = {3, 77, 150, 217, 290, 363, 10, 30, 50, 70, 90, 110}
STAGE5_DAYS = (37, 117, 197)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fd:
        for chunk in iter(lambda: fd.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_day_split_without_importing_code() -> None:
    # The SHA-verified src/shiftsafe/splits.py defines the defaults below.
    assert all(0 <= day < 365 for day in STAGE5_DAYS)
    assert all(day % 20 in (3, 10, 17) for day in STAGE5_DAYS)
    assert all(day % 20 not in (6, 13, 19) for day in STAGE5_DAYS)
    assert not (set(STAGE5_DAYS) & PREVIOUS_DEV)


def run(repo: Path) -> dict:
    repo = repo.resolve(strict=True)
    errors: list[str] = []
    checked: dict[str, str] = {}
    for rel, expected in REQUIRED_SHA.items():
        p = repo / rel
        observed = sha256(p) if p.is_file() else 'MISSING'
        checked[rel] = observed
        if observed != expected:
            errors.append(f'SHA FAIL {rel}: got {observed}, expected {expected}')

    # Check the complete frozen V1-G manifest without changing its bytes.
    manifest = repo / V1G_FREEZE_FILE
    if not manifest.is_file():
        errors.append(f'MISSING {V1G_FREEZE_FILE}')
    else:
        entries = []
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            if '  ' not in line:
                errors.append('BAD SHA freeze manifest line')
                continue
            digest, rel = line.split('  ', 1)
            rel = rel.strip()
            if len(digest) != 64 or Path(rel).is_absolute() or '..' in Path(rel).parts:
                errors.append('BAD SHA freeze manifest entry')
                continue
            entries.append(rel)
            file = repo / rel
            observed = sha256(file) if file.is_file() else 'MISSING'
            if observed != digest:
                errors.append(f'V1-G MANIFEST FAIL: {rel}')
        checked[V1G_FREEZE_FILE] = f'{len(entries)} entries verified if no manifest failures'
        if len(entries) != 8:
            errors.append(f'Unexpected V1-G freeze manifest entry count: {len(entries)}')

    result_dir = repo / STAGE4B_DIR
    manifest_file = result_dir / 'manifest.json'
    if not manifest_file.is_file():
        errors.append(f'MISSING {STAGE4B_DIR}/manifest.json')
    else:
        msha = sha256(manifest_file)
        checked[f'{STAGE4B_DIR}/manifest.json'] = msha
        if msha != STAGE4B_MANIFEST_SHA:
            errors.append('Stage 4B manifest SHA mismatch')
        try:
            payload = json.loads(manifest_file.read_text(encoding='utf-8'))
        except (ValueError, OSError) as exc:
            errors.append(f'Cannot parse Stage 4B manifest: {exc}')
        else:
            if payload.get('phase') != 'full' or payload.get('test_used') is not False:
                errors.append('Stage 4B manifest does not declare full, development-only')
            if payload.get('new_runner_sha256') != REQUIRED_SHA['tools/run_shiftsafe_stage4b_capacity_metadata_validation.py']:
                errors.append('Stage 4B manifest runner digest differs from archived runner')
            if payload.get('outputs_sha256') != STAGE4B_CSV_SHA:
                errors.append('Stage 4B manifest output checksums differ')
    for name, expected in STAGE4B_CSV_SHA.items():
        path = result_dir / name
        got = sha256(path) if path.is_file() else 'MISSING'
        checked[f'{STAGE4B_DIR}/{name}'] = got
        if got != expected:
            errors.append(f'Stage 4B CSV SHA mismatch: {name}')

    episodes = result_dir / 'episode_metrics.csv'
    if episodes.is_file():
        with episodes.open(newline='', encoding='utf-8') as fd:
            rows = list(csv.DictReader(fd))
        if len(rows) != 192:
            errors.append(f'Stage 4B expected 192 rows: {len(rows)}')
        keys = [(r['shift'], r['seed'], r['report_mode'], r['policy']) for r in rows]
        if len(set(keys)) != len(keys):
            errors.append('Stage 4B episode duplicate keys')
    verify_day_split_without_importing_code()
    return {
        'status': 'PASS_LOCAL_PRECHECK' if not errors else 'STOP',
        'checked_hashes': checked,
        'stage5_development_days': list(STAGE5_DAYS),
        'day_split_note': 'Days checked against hash-verified deterministic split defaults; no test files accessed',
        'historical_dataset_reuse': 'UNVERIFIED beyond enumerated development days',
        'warnings': ['No proof of never having used the final/test split in other historical experiments',
                     'Manifest declared test_used=false is not full historical non-access proof'],
        'errors': errors,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    args = p.parse_args()
    report = run(args.repo)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report['errors']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
