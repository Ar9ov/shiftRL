#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_EVALUATOR_SHA256 = "99e99076231d434a661d9b634fd4fdb62789313ad9fd45fda72aedc0559c76ef"
EXPECTED_VALIDATION_PROTOCOL_SHA256 = (
    "ddb6c0a82ea0873455267cce35d849b021b0f05cbafb1b5b12d1331ab641b8d0"
)
EXPECTED_VALIDATION_INPUTS_SHA256 = (
    "e697167e9fdbf8b80c987066e9bf5779b698f93e5207fff73ea80f9289c052fc"
)

QUALITIES = ["high", "medium", "low"]
SEEDS = [0, 1, 2, 3, 4]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_existing_model_dir(out: Path, quality: str, seed: int) -> bool:
    expected = {
        "episode_metrics.csv",
        "summary.csv",
        "manifest.json",
        "SHA256SUMS",
    }
    if not out.exists():
        return False
    if not out.is_dir():
        raise RuntimeError(f"output path exists but is not directory: {out}")

    files = {p.name for p in out.iterdir() if p.is_file()}
    if files != expected:
        raise RuntimeError(
            f"partial/unexpected validation output for {quality}_seed{seed}: "
            f"{sorted(files)}"
        )

    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        if sha256(out / name) != digest:
            raise RuntimeError(f"checksum mismatch in existing {out}: {name}")

    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["quality"] != quality or int(manifest["seed"]) != seed:
        raise RuntimeError(f"identity mismatch in existing {out}")
    if int(manifest["episode_count"]) != 55:
        raise RuntimeError(f"episode count mismatch in existing {out}")
    if manifest["split"] != "validation" or manifest["shifts"] != ["iid"]:
        raise RuntimeError(f"condition mismatch in existing {out}")
    if manifest["checkpoint_selection"] is not False:
        raise RuntimeError(f"checkpoint selection unexpectedly true in {out}")
    return True


def main() -> None:
    evaluator = ROOT / "scripts" / "evaluate_cpq_v1.py"
    if sha256(evaluator) != EXPECTED_EVALUATOR_SHA256:
        raise RuntimeError("CPQ evaluator hash mismatch")

    protocol = ROOT / "results" / "cpq_v1_validation_protocol_v1.json"
    inputs = ROOT / "results" / "CPQ_V1_VALIDATION_INPUTS_SHA256SUMS"
    if sha256(protocol) != EXPECTED_VALIDATION_PROTOCOL_SHA256:
        raise RuntimeError("validation protocol hash mismatch")
    if sha256(inputs) != EXPECTED_VALIDATION_INPUTS_SHA256:
        raise RuntimeError("validation inputs hash mismatch")

    base = ROOT / "results" / "cpq_v1_validation_v1"
    base.mkdir(parents=True, exist_ok=True)

    completed = 0

    for quality in QUALITIES:
        for seed in SEEDS:
            name = f"{quality}_seed{seed}"
            out = base / name

            if verify_existing_model_dir(out, quality, seed):
                print(f"VERIFIED EXISTING: {name}", flush=True)
                completed += 1
                continue

            print()
            print("=" * 70)
            print("VALIDATING", name)
            print("=" * 70)

            subprocess.run(
                [
                    sys.executable,
                    str(evaluator),
                    "--quality", quality,
                    "--seed", str(seed),
                    "--output-dir", str(out),
                ],
                cwd=str(ROOT),
                check=True,
            )

            if not verify_existing_model_dir(out, quality, seed):
                raise RuntimeError(f"post-run validation verification failed: {name}")

            completed += 1
            print(f"PASS: {name}", flush=True)

    if completed != 15:
        raise RuntimeError(f"completed {completed}, expected 15")

    print()
    print("=" * 70)
    print("CPQ-V1 IID VALIDATION ALL MODELS COMPLETE")
    print("models   : 15 / 15")
    print("episodes :", 15 * 55)
    print("condition: IID validation only")
    print("=" * 70)


if __name__ == "__main__":
    main()
