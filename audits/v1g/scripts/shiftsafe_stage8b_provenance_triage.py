#!/usr/bin/env python3
"""Stage 8B: read-only metadata/source triage, with no reserved outcomes opened.

This is an evidence collector, NOT a proof of historical test independence.
Never imports or runs repository code, reads metrics, or opens final-test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

MANIFESTS = (
    "results/shifts_v1_smoke/manifest.json",
    "results/shifts_v1_1_calibration/manifest.json",
    "results/shifts_v1_2_calibration/manifest.json",
    "results/shift_benchmark_v1/manifest.json",
)
SOURCE_ROOTS = ("src", "tools", "scripts")
RUN_IDENTIFIERS = (
    "shifts_v1_smoke", "shifts_v1_1_calibration", "shifts_v1_2_calibration",
    "test_day_seeds", "test_days", "test_split", "final_test_used",
)
RELEVANT_KEY_PATTERN = re.compile(r"(?:test|split|day|seed|calibrat|role|purpose|validation)", re.I)
MAX_SOURCE_MATCHES = 180
MAX_FILES_PER_DIR = 100


def allowed_file(repo: Path, relative: str) -> Path:
    """Resolve an explicitly allowlisted path inside repo; reject symlink escape."""
    base = repo.resolve(strict=True)
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"unsafe relative path: {relative!r}")
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"path escapes repository: {relative!r}")
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_field(value: Any) -> Any:
    """Store safe provenance metadata only, not diagnostic outcome records."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value if not isinstance(value, str) or len(value) <= 240 else value[:240] + " [TRUNCATED]"
    if isinstance(value, list):
        if len(value) <= 30 and all(isinstance(x, (str, int, float, bool)) for x in value):
            return value
        return {"kind": "list", "length": len(value), "not_expanded": True}
    if isinstance(value, dict):
        return {"kind": "object", "keys": sorted(map(str, value.keys()))[:50], "not_expanded": True}
    return {"kind": type(value).__name__, "not_expanded": True}


def inspect_manifest(repo: Path, relative: str) -> dict:
    p = allowed_file(repo, relative)
    info = {"path": relative, "exists": p.is_file()}
    if not p.is_file():
        return info
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        info["error"] = "JSON root is not an object"
        return info
    info["sha256"] = sha256_file(p)
    info["top_level_keys"] = sorted(map(str, obj.keys()))
    info["relevant_metadata"] = {str(k): summarize_field(v)
                                 for k, v in obj.items() if RELEVANT_KEY_PATTERN.search(str(k))}
    # Fields named 'test_day_seeds' are declarations until the generating code
    # and run logs establish whether episodes were simulated or inspected.
    info["test_day_seeds_are_execution_proof"] = False
    return info


def inspect_source(repo: Path) -> list[dict]:
    output = []
    for folder in SOURCE_ROOTS:
        root = allowed_file(repo, folder)
        if not root.is_dir():
            continue
        for file in sorted(root.rglob("*.py")):
            if file.is_symlink() or not file.is_file():
                continue
            rel = file.relative_to(repo.resolve()).as_posix()
            # Only source files inside repo, never external symlink targets.
            if allowed_file(repo, rel) != file.resolve():
                continue
            try:
                lines = file.read_text(encoding="utf-8").splitlines()
            except (UnicodeError, OSError):
                continue
            for i, line in enumerate(lines):
                hits = [s for s in RUN_IDENTIFIERS if s in line]
                if not hits:
                    continue
                output.append({"path": rel, "line": i + 1, "patterns": hits,
                               "context": [f"{j+1}: {lines[j][:240]}"
                                           for j in range(max(0, i-2), min(len(lines), i+3))]})
                if len(output) >= MAX_SOURCE_MATCHES:
                    return output
    return output


def inventory_path_names(repo: Path, relative: str) -> dict:
    folder = allowed_file(repo, relative)
    if not folder.is_dir():
        return {"path": relative, "exists": False}
    names = []
    for f in sorted(folder.rglob("*")):
        if f.is_file() and not f.is_symlink():
            names.append(f.relative_to(repo.resolve()).as_posix())
            if len(names) >= MAX_FILES_PER_DIR:
                break
    return {"path": relative, "exists": True, "file_names_only": names,
            "listing_limited_to": MAX_FILES_PER_DIR}


def build(repo: Path, stage8: Path) -> dict:
    repo = repo.resolve(strict=True)
    prior = json.loads(stage8.read_text(encoding="utf-8"))
    days = prior.get("candidate_test_days_from_stage7_proposal", [])
    return {
        "status": "TRIAGE_COMPLETE_MANUAL_REVIEW_REQUIRED",
        "verdict": "HOLD_CONFIRMATORY_EVALUATION",
        "prior_stage8_status": prior.get("status", "UNVERIFIED"),
        "candidate_test_days_from_stage8": days,
        "scope": "read only: four allowlisted manifests; Python source; filenames in three development directories",
        "excluded": "never read final/test outcome files, metrics CSV, .pt or .npz; no simulator execution",
        "manifests": [inspect_manifest(repo, m) for m in MANIFESTS],
        "source_matches": inspect_source(repo),
        "artifact_names": [inventory_path_names(repo, d) for d in (
            "results/shifts_v1_smoke", "results/shifts_v1_1_calibration",
            "results/shifts_v1_2_calibration")],
        "git_metadata_dir_present": (repo / ".git").exists(),
        "questions_for_manual_review": [
            "Were any test_day_seeds actually simulated in smoke/calibration runs?",
            "Were outputs for those days inspected or used to tune any shift benchmark configuration?",
            "Do prior BC/IQL/CQL test folders represent evaluations on this same reserved cohort?",
            "Can historical commands, archived scripts and execution logs establish no selection on reserved days?",
            "If not, should confirmation use a freshly registered cohort or independent benchmark?",
        ],
        "limitations": [
            "Presence of reserved day IDs in metadata does not establish execution.",
            "Absence of positive declarations cannot establish historical non-use.",
            "Source text matching cannot establish which paths actually executed.",
            "Do not reclassify development outcomes as independent confirmation.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--stage8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    repo = args.repo.resolve(strict=True)
    stage8 = args.stage8.resolve(strict=True)
    out = args.out
    if out.exists():
        ap.error(f"Output exists; choose a new file: {out}")
    if out.is_symlink():
        ap.error("Output must not be symlink")
    report = build(repo, stage8)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental overwriting even under races.
    with out.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
        fp.write("\n")
    print(f"Status: {report['status']}")
    print(f"Manifest count: {len(report['manifests'])}")
    print(f"Source match lines: {len(report['source_matches'])}")
    print(f"Result: {out}")
    print("CONFIRMATORY TEST: HOLD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
