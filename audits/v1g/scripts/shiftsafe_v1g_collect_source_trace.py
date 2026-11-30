#!/usr/bin/env python3
"""Export only ShiftSafe source needed for a no-run cost/split semantic audit.

No imports from the project, no simulator interaction, and no final-test files.
The archive is created inside the repository and never overwrites a file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ALLOWLIST = (
    'src/shiftsafe/shift_envs.py',
    'src/shiftsafe/splits.py',
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('audits/v1g/evidence/shiftsafe_v1g_source_trace.zip'))
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.out if args.out.is_absolute() else repo / args.out
    if out.exists():
        raise SystemExit(f'Refusing to overwrite existing artifact: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    inventory = []
    for rel in ALLOWLIST:
        file = repo / rel
        if not file.is_file() or file.is_symlink():
            raise SystemExit(f'Required source missing or symlinked: {file}')
        if file.stat().st_size > 1_000_000:
            raise SystemExit(f'Refusing unusually large source: {file}')
        inventory.append((rel, file.read_bytes()))
    index = {
        'description': 'Static ShiftSafe V1-G cost and split source-trace subset',
        'scope': 'No simulator calls or final-test files',
        'files': [
            {'path': path, 'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}
            for path,data in inventory
        ]
    }
    try:
        with ZipFile(out, mode='x', compression=ZIP_DEFLATED) as z:
            for path, data in inventory:
                z.writestr(path, data)
            z.writestr('SOURCE_TRACE_INDEX.json', json.dumps(index, indent=2) + '\n')
    except Exception:
        if out.exists():
            out.unlink()
        raise
    print(f'Created {out} with {len(inventory)} allowlisted source files')


if __name__ == '__main__':
    main()
