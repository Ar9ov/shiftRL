#!/usr/bin/env python3
"""Stage 8: read-only historical source/metadata provenance scan.

Never reads reserved test/final/holdout *results*, CSVs, checkpoints, datasets,
or simulator output. Reading source and development metadata is allowed.
Not capable of proving that historical test data were never accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CANDIDATE_TEST_DAYS = {6, 13, 19, 86, 93, 99, 166, 173, 179, 266, 273, 279}
EXCLUDE_PARTS = {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache', 'node_modules'}
RESERVED_NAME = re.compile(r'(^|[_.\-/])(final|holdout|test)([_.\-/]|$)', re.I)
META_NAME = re.compile(r'(manifest|protocol|selection|config|split|status|run_info).*\.json$', re.I)
SOURCE_PATTERNS = {
    'test_split_reference': re.compile(r'\btest_days\b|\btest_residues\b|\bsplit\.test\b|\bpartition\.test\b|\bday_partition\.test\b', re.I),
    'test_execution_reference': re.compile(r'\btest_used\b|\bfinal_test\b|\bholdout\b|\btest_evaluation\b', re.I),
    'test_days_literal': re.compile(r'\b(?:6|13|19|86|93|99|166|173|179|266|273|279)\b'),
}
MAX_METADATA_BYTES = 2_000_000
MAX_SOURCE_BYTES = 1_000_000
MAX_GIT_PATHS = 60
MAX_MATCH_FILES = 120


def safe_under_root(repo: Path, path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(repo)
    except (OSError, RuntimeError):
        return False


def is_reserved_results_path(repo: Path, path: Path) -> bool:
    rel = path.relative_to(repo)
    return 'results' in rel.parts and bool(RESERVED_NAME.search(str(rel)))


def scan_json(obj, path=''):
    """Return metadata *signals*, not claims of actual test access."""
    findings = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f'{path}.{key}' if path else key
            k = key.lower()
            if k in {'test_used', 'final_test_used', 'holdout_used'}:
                findings.append({'type': 'declared_test_usage', 'field': here, 'value': value})
            if k in {'split', 'data_split', 'partition', 'role', 'phase'} and isinstance(value, str):
                if re.search(r'\b(test|final|holdout)\b', value, re.I):
                    findings.append({'type': 'reserved_split_or_role', 'field': here, 'value': value[:100]})
            if any(t in k for t in ('day', 'seed', 'index', 'indices')) and isinstance(value, list):
                hits = sorted(set(v for v in value if type(v) is int) & CANDIDATE_TEST_DAYS)
                if hits:
                    findings.append({'type': 'candidate_day_overlap_in_metadata', 'field': here, 'days': hits})
            findings.extend(scan_json(value, here))
    elif isinstance(obj, list):
        for i, child in enumerate(obj[:2000]):
            findings.extend(scan_json(child, f'{path}[{i}]'))
    return findings


def run_cmd(args, timeout=15):
    try:
        cp = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return cp.stdout.strip() if cp.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def scan(repo: Path) -> dict:
    repo = repo.resolve(strict=True)
    if not repo.is_dir():
        raise ValueError('repo must be a directory')
    report = {
        'tool': 'ShiftSafe Stage 8 historical provenance scan v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'repo': str(repo),
        'scope': 'source plus non-reserved JSON metadata; all other paths inspected by name only',
        'candidate_test_days_from_stage7_proposal': sorted(CANDIDATE_TEST_DAYS),
        'test_or_final_result_contents_opened': False,
        'independent_confirmation_run': 'NOT RUN',
        'historical_no_access_proof': 'UNVERIFIED',
        'known_limitations': [
            'Git/history file names and metadata do not prove a file was or was not read.',
            'Untracked/deleted files, remote jobs, interactive sessions, outside-repo experiments, and shell history are not exhaustively audited.',
            'The proposed candidate days may have appeared in earlier studies not captured here.',
            'Review flagged signals manually before locking or running any confirmatory evaluation.',
        ],
    }
    stage7 = repo / 'research/publication/SHIFTSAFE_STAGE7_SPLIT_PROVENANCE.json'
    if stage7.is_file() and safe_under_root(repo, stage7):
        try:
            o = json.loads(stage7.read_text('utf-8'))
            report['stage7_report_status'] = o.get('status', 'MISSING')
            report['stage7_report_sha256'] = hashlib.sha256(stage7.read_bytes()).hexdigest()
        except (OSError, ValueError):
            report['stage7_report_status'] = 'UNREADABLE'
    else:
        report['stage7_report_status'] = 'MISSING'

    suffix_counts = Counter()
    suspicious_paths = []
    meta_checked, meta_flagged, meta_skipped = 0, [], []
    source_files, source_hits = 0, []
    source_roots = {'src', 'tools', 'tests'}
    metadata_roots = {'results', 'research', 'audits'}

    for path in repo.rglob('*'):
        if not path.is_file() or any(x in EXCLUDE_PARTS for x in path.relative_to(repo).parts):
            continue
        rel = path.relative_to(repo)
        if not safe_under_root(repo, path):
            continue
        suffix_counts[path.suffix.lower() or '(none)'] += 1
        if RESERVED_NAME.search(rel.as_posix()):
            if len(suspicious_paths) < 200:
                suspicious_paths.append(rel.as_posix())
        # Absolutely never open a reserved final/test/holdout artifact anywhere under results.
        if is_reserved_results_path(repo, path):
            continue
        # Read only Python source in the named source directories.
        if rel.parts[0] in source_roots and path.suffix == '.py':
            try:
                if path.stat().st_size > MAX_SOURCE_BYTES:
                    continue
                data = path.read_text(encoding='utf-8')
            except (OSError, UnicodeError):
                continue
            source_files += 1
            hit_counts = {k: sum(bool(r.search(line)) for line in data.splitlines()) for k, r in SOURCE_PATTERNS.items()}
            hit_counts = {k: n for k, n in hit_counts.items() if n}
            if hit_counts and len(source_hits) < MAX_MATCH_FILES:
                source_hits.append({'path': rel.as_posix(), 'pattern_counts': hit_counts})
        # Metadata scope: explicitly excludes results reserved by path and any reserved-path JSON.
        if rel.parts[0] in metadata_roots and META_NAME.fullmatch(path.name) and not RESERVED_NAME.search(rel.as_posix()):
            try:
                size = path.stat().st_size
                if size > MAX_METADATA_BYTES:
                    meta_skipped.append({'path': rel.as_posix(), 'reason': 'large'})
                    continue
                data = json.loads(path.read_text(encoding='utf-8'))
                signals = scan_json(data)
                meta_checked += 1
                if signals and len(meta_flagged) < MAX_MATCH_FILES:
                    meta_flagged.append({'path': rel.as_posix(), 'signals': signals[:30]})
            except (OSError, UnicodeError, ValueError):
                meta_skipped.append({'path': rel.as_posix(), 'reason': 'unreadable/invalid json'})

    report['inventory'] = {
        'extension_counts': dict(sorted(suffix_counts.items())),
        'reserved_name_paths_name_only_count_or_more': len(suspicious_paths),
        'reserved_name_paths_sample': suspicious_paths,
        'metadata_json_files_read': meta_checked,
        'metadata_json_skipped': meta_skipped[:30],
        'source_py_files_read': source_files,
    }
    report['source_pattern_hits'] = source_hits
    report['metadata_review_signals'] = meta_flagged
    report['declared_positive_test_used'] = [
        x['path'] for x in meta_flagged
        if any(s.get('type') == 'declared_test_usage' and s.get('value') is True for s in x['signals'])
    ]

    report['git_head'] = run_cmd(['git', '-C', str(repo), 'rev-parse', 'HEAD']) or 'UNVERIFIED'
    report['git_status_porcelain'] = (run_cmd(['git', '-C', str(repo), 'status', '--porcelain'], 20) or '')[:1500]
    git_names = run_cmd(['git', '-C', str(repo), 'log', '--all', '--name-only', '--pretty=format:', '-n', '3000'], 25)
    if git_names is None:
        report['git_history'] = {'available': False}
    else:
        lines = set(s.strip() for s in git_names.splitlines() if s.strip())
        match = sorted(s for s in lines if RESERVED_NAME.search(s))
        report['git_history'] = {
            'available': True,
            'git_commit_limit': 3000,
            'distinct_paths_in_sample': len(lines),
            'reserved_name_path_count': len(match),
            'reserved_name_paths_sample': match[:MAX_GIT_PATHS],
        }
    report['status'] = (
        'REVIEW_POSSIBLE_HISTORICAL_TEST_USE' if report['declared_positive_test_used']
        else 'HISTORICAL_INDEPENDENCE_STILL_UNVERIFIED'
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(scan(args.repo), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
