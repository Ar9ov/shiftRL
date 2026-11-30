#!/usr/bin/env python3
"""Read-only source-supplement collector for ShiftSafe V3-AE normalization audit.

Reads pinned source files; writes ONLY the requested new evidence ZIP.
Does not import/execute training or third-party code; does not load datasets/models.
Refuses overwriting evidence. Review archive before external sharing.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

EXPECTED_V3O = "8c0ecab5d7362f6b098a34b98fd479bbfae881b4de7a7195e1e73fa63f8aa35f"
EXPECTED_V3M = "43a41f5f91a4dd0543056c2b6de2d8ca4787b5bd7c7a635dc5d23faf7096be1b"
EXPECTED_V3AD = "a739b494800f2e9906a2942611ec86efd6ee938e3991778a51db94e8ce4ecd82"
EXPECTED_DATA_SHA_IN_METADATA = "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
MAX_SOURCE_FILES = 45
MAX_SOURCE_FILE_BYTES = 700_000
MAX_TOTAL_SOURCE_BYTES = 3_000_000


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    repo = args.repo.resolve(strict=True)
    if not (repo / "tools" / "run_ccac_v3ae_anchored_integrated_candidate.py").is_file():
        print("ERROR: Not a ShiftSafe repository (V3-AE runner missing)", file=sys.stderr)
        return 2

    required = {
        "tools/run_ccac_v3o_ongoing_bc_actor_pilot.py": EXPECTED_V3O,
        "tools/run_ccac_v3m_cost_lr_actor_pilot.py": EXPECTED_V3M,
        "tools/run_ccac_v3ad_boundary_calibrated_candidate.py": EXPECTED_V3AD,
    }
    included: list[tuple[str, bytes]] = []
    for rel, expected in required.items():
        path = repo / rel
        if not path.is_file():
            print(f"ERROR: required source missing: {rel}", file=sys.stderr)
            return 2
        content = path.read_bytes()
        observed = digest(content)
        if observed != expected:
            print(f"ERROR: pinned source mismatch: {rel}\n  expected={expected}\n  actual={observed}", file=sys.stderr)
            return 2
        # The prior packet already included V3M, V3AD. Only include missing V3O.
        if "v3o" in path.name:
            included.append((rel, content))

    reference = repo / "references/shiftsafe_v1/CCAC/OSRL/osrl"
    upstream = reference / "algorithms/ccac.py"
    if not upstream.is_file():
        print("ERROR: pinned upstream CCAC source missing: " + str(upstream), file=sys.stderr)
        return 2

    # Include the CCAC implementation and small, local osrl.common Python modules
    # to resolve actor/critic/CVAE/classifier interfaces without importing code.
    third_party = [upstream]
    common = reference / "common"
    if common.is_dir():
        third_party.extend(sorted(common.rglob("*.py")))

    for path in third_party:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(reference.resolve(strict=True)):
            print(f"ERROR: source symlink escapes pinned tree: {path}", file=sys.stderr)
            return 2
        content = resolved.read_bytes()
        rel = resolved.relative_to(repo).as_posix()
        included.append((rel, content))

    if len(included) > MAX_SOURCE_FILES:
        print(f"ERROR: too many files ({len(included)}); review source tree manually", file=sys.stderr)
        return 2
    if any(len(b) > MAX_SOURCE_FILE_BYTES for _, b in included):
        print("ERROR: source file exceeds conservative size limit", file=sys.stderr)
        return 2
    if sum(len(b) for _, b in included) > MAX_TOTAL_SOURCE_BYTES:
        print("ERROR: source bundle exceeds conservative size limit", file=sys.stderr)
        return 2

    bc_meta = repo / "results/bc_v1/high_seed0/metadata.json"
    if bc_meta.exists():
        meta = json.loads(bc_meta.read_text())
        if meta.get("dataset_sha256") != EXPECTED_DATA_SHA_IN_METADATA:
            print("ERROR: BC dataset SHA provenance differs from expected", file=sys.stderr)
            return 2

    manifest = {
        "status": "SOURCE_SUPPLEMENT_COLLECTED_NO_TRAINING",
        "repository": str(repo),
        "purpose": "Missing V3-O and pinned upstream CCAC interfaces for normalization design",
        "limitations": [
            "No retraining, simulation, or checkpoint loading was performed",
            "Source contains third-party code; check license before redistributing",
            "This does not establish generalization or causality of input scaling in CCAC",
        ],
        "files": [{"path": rel, "bytes": len(content), "sha256": digest(content)} for rel, content in included],
    }
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("xb") as handle:
            with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as zf:
                for rel, content in included:
                    zf.writestr(rel, content)
                zf.writestr("SOURCE_SUPPLEMENT_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    except FileExistsError:
        print(f"REFUSING TO OVERWRITE: {out}", file=sys.stderr)
        return 2
    except BaseException:
        # Do not leave a partial misleading ZIP if writing fails.
        try:
            out.unlink()
        except OSError:
            pass
        raise

    print("SUCCESS: SOURCE_SUPPLEMENT_COLLECTED_NO_TRAINING")
    print(f"Included {len(included)} source files, {sum(len(v) for _,v in included)} source bytes")
    print(f"ZIP: {out}")
    print(f"ZIP SHA256: {digest(out.read_bytes())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
