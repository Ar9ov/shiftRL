#!/usr/bin/env python3
"""Stage-3 static evidence export for ShiftSafe-Energy.

Read-only with respect to existing project files. It never executes project or
simulator modules, never opens final/holdout/test results, and refuses to
replace any existing archive. It only creates the nominated ZIP.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

REQUIRED_SOURCE = (
    "src/shiftsafe/shift_envs.py",
    "src/shiftsafe/splits.py",
)
ALLOWED_EXTENSIONS = {".py", ".csv", ".json", ".md", ".txt"}
MAX_FILE_BYTES = 1_000_000
MAX_ARCHIVE_BYTES = 12_000_000
MAX_FILES = 150
BLOCKED_TOKENS = ("final", "holdout", "test", "confirmatory")


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def blocked(path: Path) -> bool:
    # Intentionally strict: test splits are inspected only via code (splits.py),
    # not by reading test/holdout outcome artifacts.
    return any(any(token in part.lower() for token in BLOCKED_TOKENS)
               for part in path.parts)


def safe_read(root: Path, path: Path) -> bytes | None:
    if not path.is_file() or path.is_symlink() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return None
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (ValueError, OSError):
        return None
    if path.stat().st_size > MAX_FILE_BYTES:
        return None
    return path.read_bytes()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("audits/v1g/evidence/v1g_stage3_source_and_v1f.zip"))
    args = ap.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.out if args.out.is_absolute() else repo / args.out
    out = out.absolute()
    if out.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {out}")
    if not (repo / "tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py").is_file():
        raise SystemExit("Repository doesn't contain expected frozen V1-G controller source")
    if not (repo / "results/SHIFTSAFE_V1G_CANDIDATE_FREEZE_SHA256SUMS").is_file():
        raise SystemExit("Repository doesn't contain the frozen V1-G provenance manifest")

    selected: dict[str, bytes] = {}
    missing: list[str] = []
    skipped: list[str] = []
    total_bytes = 0

    def add(path: Path, *, required: bool = False) -> None:
        nonlocal total_bytes
        if blocked(path.relative_to(repo)) and path.relative_to(repo).as_posix() not in REQUIRED_SOURCE:
            skipped.append(str(path.relative_to(repo)) + " (blocked path)")
            return
        content = safe_read(repo, path)
        if content is None:
            (missing if required else skipped).append(str(path.relative_to(repo)))
            return
        if len(selected) >= MAX_FILES or total_bytes + len(content) > MAX_ARCHIVE_BYTES:
            skipped.append(str(path.relative_to(repo)) + " (size/count cap)")
            return
        name = path.relative_to(repo).as_posix()
        if name not in selected:
            selected[name] = content
            total_bytes += len(content)

    for rel in REQUIRED_SOURCE:
        add(repo / rel, required=True)
    if missing:
        raise SystemExit(f"Missing required wrapper/split sources: {missing}")

    # Source and existing development-only records for V1-F fixed deadbands.
    tools_dir = repo / "tools"
    for path in sorted(tools_dir.glob("*v1f*.py")):
        add(path)

    results_dir = repo / "results"
    for folder in sorted(results_dir.glob("*v1f*")):
        if blocked(folder.relative_to(repo)):
            continue
        if folder.is_dir() and not folder.is_symlink():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md", ".txt"}:
                    add(path)
        elif folder.is_file():
            add(folder)

    # Optional installed SustainGym Python implementation: no imports of it,
    # no sim runs. Search only the repository's own virtual environment.
    venv = repo / ".venv"
    for site in sorted(set(venv.glob("lib/python*/site-packages")) |
                       set(venv.glob("lib64/python*/site-packages"))):
        for candidate in (site / "sustaingym/envs/building.py",
                          site / "sustaingym/envs/building"):
            if candidate.is_file():
                add(candidate)
            elif candidate.is_dir() and not candidate.is_symlink():
                for path in sorted(candidate.rglob("*.py")):
                    add(path)

    versions: dict[str, str] = {}
    for package in ("sustaingym", "gymnasium", "torch", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not found in current Python environment"

    index = {
        "stage": "V1-G stage 3 source semantics + V1-F historical development comparators",
        "mode": "static copy only; project modules not executed",
        "final_test_outcomes_accessed": False,
        "read_only_existing_project_files": True,
        "files": [
            {"path": key, "bytes": len(value), "sha256": sha256(value)}
            for key, value in selected.items()
        ],
        "missing_required": missing,
        "skipped_or_unavailable": skipped,
        "observed_package_versions": versions,
        "notes": [
            "V1-F folders are included only if development result path names contain v1f.",
            "An absent V1-F log is not evidence that the experiment did not occur.",
            "Any results with final/test/holdout/confirmatory in their path are excluded.",
            "Local source and recorded results are preserved without modification.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(out, mode="x", compression=ZIP_DEFLATED) as archive:
            for name, value in sorted(selected.items()):
                archive.writestr(name, value)
            archive.writestr("STAGE3_EVIDENCE_INDEX.json", json.dumps(index, indent=2) + "\n")
    except Exception:
        if out.exists():
            out.unlink()
        raise

    print(f"Created: {out}")
    print(f"Included {len(selected)} source/development files ({total_bytes:,} bytes before compression)")
    print("Read-only audit; no experiment or final-test outcomes were run or opened.")
    if not any("v1f" in item for item in selected):
        print("NOTE: No V1-F files found with the safe development-only filename filters.")
    if not any("sustaingym" in item for item in selected):
        print("NOTE: Installed SustainGym building environment source not found in repo virtualenv.")


if __name__ == "__main__":
    main()
