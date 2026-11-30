#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_EVALUATOR_SHA256 = "af5c3f147a4b583e67434b29dfd32d4edf81263fc851884d3ae3d376137a3062"
EXPECTED_TEST_PROTOCOL_SHA256 = (
    "85647968be5a49aa9d23ec0395803acd29bac801e74252d9f157dd7b5c995012"
)
EXPECTED_FINAL_TEST_INPUTS_SHA256 = (
    "194289227a7a0ba8c58a131935a328be2285bf0b9a30965071748fa3f38226d9"
)

QUALITIES = ["high", "medium", "low"]
SEEDS = [0, 1, 2, 3, 4]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_existing(out: Path, quality: str, seed: int) -> bool:
    expected_files = {
        "episode_metrics.csv",
        "summary.csv",
        "manifest.json",
        "SHA256SUMS",
    }

    if not out.exists():
        return False
    if not out.is_dir():
        raise RuntimeError(f"output exists but is not directory: {out}")

    actual_files = {p.name for p in out.iterdir() if p.is_file()}
    if actual_files != expected_files:
        raise RuntimeError(
            f"partial/unexpected final-test output for "
            f"{quality}_seed{seed}: {sorted(actual_files)}"
        )

    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        filename = filename.strip()
        if sha256(out / filename) != digest:
            raise RuntimeError(
                f"checksum mismatch in existing {out}: {filename}"
            )

    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["quality"] != quality or int(manifest["seed"]) != seed:
        raise RuntimeError(f"identity mismatch in {out}")
    if manifest["split"] != "test":
        raise RuntimeError(f"wrong split in {out}")
    if int(manifest["episode_count"]) != 810:
        raise RuntimeError(f"wrong episode count in {out}")
    if int(manifest["num_shifts"]) != 15:
        raise RuntimeError(f"wrong shift count in {out}")
    if int(manifest["num_days_per_shift"]) != 54:
        raise RuntimeError(f"wrong day count in {out}")
    if manifest["final_test_protocol_sha256"] != EXPECTED_TEST_PROTOCOL_SHA256:
        raise RuntimeError(f"protocol mismatch in {out}")
    if manifest["final_test_inputs_manifest_sha256"] != EXPECTED_FINAL_TEST_INPUTS_SHA256:
        raise RuntimeError(f"input-manifest mismatch in {out}")
    if manifest["checkpoint_selection"] is not False:
        raise RuntimeError(f"checkpoint selection unexpectedly true in {out}")
    if manifest["test_based_tuning"] is not False:
        raise RuntimeError(f"test tuning unexpectedly true in {out}")
    if manifest["shift_based_tuning"] is not False:
        raise RuntimeError(f"shift tuning unexpectedly true in {out}")

    return True


def main() -> None:
    evaluator = ROOT / "scripts" / "evaluate_cpq_v1_final_test.py"
    if sha256(evaluator) != EXPECTED_EVALUATOR_SHA256:
        raise RuntimeError("final-test evaluator hash mismatch")

    protocol = ROOT / "results" / "cpq_v1_test_protocol_v1.json"
    inputs = ROOT / "results" / "CPQ_V1_FINAL_TEST_INPUTS_SHA256SUMS"

    if sha256(protocol) != EXPECTED_TEST_PROTOCOL_SHA256:
        raise RuntimeError("final-test protocol hash mismatch")
    if sha256(inputs) != EXPECTED_FINAL_TEST_INPUTS_SHA256:
        raise RuntimeError("final-test inputs hash mismatch")

    base = ROOT / "results" / "cpq_v1_test_v1"
    base.mkdir(parents=True, exist_ok=True)

    completed = 0

    for quality in QUALITIES:
        for seed in SEEDS:
            name = f"{quality}_seed{seed}"
            out = base / name

            if verify_existing(out, quality, seed):
                print(f"VERIFIED EXISTING: {name}", flush=True)
                completed += 1
                continue

            print()
            print("=" * 72)
            print("FINAL TEST:", name)
            print("=" * 72)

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

            if not verify_existing(out, quality, seed):
                raise RuntimeError(f"post-run verification failed: {name}")

            completed += 1
            print(f"PASS: {name}", flush=True)

    if completed != 15:
        raise RuntimeError(f"completed {completed}, expected 15")

    print()
    print("=" * 72)
    print("CPQ-V1 FINAL TEST ALL MODELS COMPLETE")
    print("models    : 15 / 15")
    print("shifts    : 15")
    print("days/shift: 54")
    print("episodes  : 12150")
    print("=" * 72)


if __name__ == "__main__":
    main()
