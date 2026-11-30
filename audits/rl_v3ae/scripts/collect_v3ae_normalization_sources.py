#!/usr/bin/env python3
"""Read-only, allowlisted ShiftSafe V3-AE source/provenance exporter.

Does not import project modules, load model checkpoints, train, simulate,
read final-test results, or include raw datasets/checkpoints in the archive.
Review the archive contents before sharing externally.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import pathlib
import zipfile

ALLOW = [
    'tools/run_ccac_v3m_cost_lr_actor_pilot.py',
    'tools/run_ccac_v3ae*.py',
    'tools/run_ccac_v3a*.py',
    'scripts/evaluate_ccac_v3ae*.py',
    'scripts/evaluate_bc_input_scale_ablation.py',
    'src/shiftsafe/ccac*.py',
    'src/shiftsafe/bc.py',
    'src/shiftsafe/policies.py',
    'src/shiftsafe/shift_envs.py',
    'results/bc_v1/high_seed0/metadata.json',
    'results/bc_v1/high_seed0/history.csv',
    'results/bc_v1/high_seed0/normalization.npz',
    'results/bc_input_scale_ablation_v1/summary.json',
    'results/bc_input_scale_ablation_v1/episode_metrics.csv',
    'results/bc_input_scale_ablation_v1/norm/metadata.json',
    'results/bc_input_scale_ablation_v1/norm/history.csv',
    'results/bc_input_scale_ablation_v1/norm/normalization.npz',
    'results/bc_input_scale_ablation_v1/raw/metadata.json',
    'results/bc_input_scale_ablation_v1/raw/history.csv',
    'results/bc_input_scale_ablation_v1/raw/normalization.npz',
    'results/ccac_v3ae_delta_blend_v1/summary.json',
    'results/ccac_v3ae_delta_blend_v1/episode_metrics.csv',
    'results/ccac_v3ae_delta_blend_fine_v1/summary.json',
    'results/ccac_v3ae_delta_blend_fine_v1/episode_metrics.csv',
    'results/ccac_v3ae_anchored_integrated_candidate_v1/candidate_report.json',
]
BLOCK_COMPONENTS = {'final_test', 'final-test', 'reserved_test', 'reserved-test', '__pycache__'}
EXTENSIONS = {'.py', '.json', '.csv', '.npz'}
MAX_FILE = 2 * 1024 * 1024
MAX_TOTAL = 14 * 1024 * 1024
MAX_FILES = 100


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def eligible(relative: pathlib.PurePosixPath) -> bool:
    parts = relative.parts
    if relative.is_absolute() or '..' in parts or any(c in BLOCK_COMPONENTS for c in parts):
        return False
    if any('final_test' in x or 'final-test' in x for x in parts):
        return False
    if relative.suffix not in EXTENSIONS:
        return False
    if relative.suffix == '.npz' and relative.name != 'normalization.npz':
        return False
    return any(fnmatch.fnmatchcase(relative.as_posix(), pattern) for pattern in ALLOW)


def collect(repo: pathlib.Path) -> list[tuple[str, bytes]]:
    repo = repo.resolve(strict=True)
    matches = []
    # Expand only named top-level folders; no scan of data/ or external/.
    for folder in ('tools', 'scripts', 'src/shiftsafe',
                   'results/bc_v1/high_seed0',
                   'results/bc_input_scale_ablation_v1',
                   'results/ccac_v3ae_delta_blend_v1',
                   'results/ccac_v3ae_delta_blend_fine_v1',
                   'results/ccac_v3ae_anchored_integrated_candidate_v1'):
        root = repo / folder
        if not root.is_dir() or root.is_symlink():
            continue
        for path in root.rglob('*'):
            if not path.is_file() or path.is_symlink():
                continue
            relative = pathlib.PurePosixPath(path.relative_to(repo).as_posix())
            if not eligible(relative):
                continue
            try:
                if not path.resolve(strict=True).is_relative_to(repo):
                    continue
            except (FileNotFoundError, OSError):
                continue
            if path.stat().st_size > MAX_FILE:
                raise RuntimeError(f'Allowlisted file unexpectedly large: {relative}')
            matches.append((relative.as_posix(), path.read_bytes()))
    matches.sort()
    if len(matches) > MAX_FILES:
        raise RuntimeError(f'Unexpected file count: {len(matches)}')
    if sum(map(lambda p: len(p[1]), matches)) > MAX_TOTAL:
        raise RuntimeError('Allowlisted source packet exceeds size cap')
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.out.expanduser().absolute()
    if out.exists():
        raise SystemExit(f'REFUSING TO OVERWRITE: {out}')
    if not (repo / 'src/shiftsafe/bc.py').is_file():
        raise SystemExit('Not a recognized ShiftSafe repository: missing src/shiftsafe/bc.py')
    payload = collect(repo)
    if not payload:
        raise SystemExit('No allowlisted files located; no archive written.')
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        'status': 'SOURCE_PACKET_READ_ONLY_CREATED_NOT_AN_EXPERIMENT',
        'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'repo': str(repo),
        'notes': [
            'Contains only explicitly allowlisted sources and lightweight summaries.',
            'No checkpoints, raw datasets, final-test outcomes, or external third-party repositories included.',
            'Review contents before external sharing; source may contain local information.',
        ],
        'files': [{'path': name, 'size_bytes': len(data), 'sha256': sha256(data)} for name, data in payload]
    }
    try:
        with zipfile.ZipFile(out, mode='x', compression=zipfile.ZIP_DEFLATED) as zf:
            for name, data in payload:
                zf.writestr(name, data)
            zf.writestr('SOURCE_PACKET_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
    except Exception:
        if out.exists():
            out.unlink()
        raise
    print(json.dumps({'status': manifest['status'], 'file_count': len(payload), 'out': str(out)}, indent=2))


if __name__ == '__main__':
    main()
