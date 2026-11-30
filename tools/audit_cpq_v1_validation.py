#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "cpq_v1_validation_v1"

QUALITIES = ["high", "medium", "low"]
SEEDS = [0, 1, 2, 3, 4]

EXPECTED_PROTOCOL_SHA256 = (
    "ddb6c0a82ea0873455267cce35d849b021b0f05cbafb1b5b12d1331ab641b8d0"
)
EXPECTED_INPUTS_SHA256 = (
    "e697167e9fdbf8b80c987066e9bf5779b698f93e5207fff73ea80f9289c052fc"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_single_summary(path: Path) -> dict:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise RuntimeError(f"{path} has {len(rows)} rows, expected 1")
    return rows[0]


def main() -> None:
    if not BASE.is_dir():
        raise FileNotFoundError(BASE)

    summary_rows = []
    manifest_paths = []
    total_episodes = 0

    for quality in QUALITIES:
        for seed in SEEDS:
            name = f"{quality}_seed{seed}"
            d = BASE / name
            if not d.is_dir():
                raise FileNotFoundError(d)

            expected_files = {
                "episode_metrics.csv",
                "summary.csv",
                "manifest.json",
                "SHA256SUMS",
            }
            actual_files = {p.name for p in d.iterdir() if p.is_file()}
            if actual_files != expected_files:
                raise RuntimeError(
                    f"{name} unexpected files: {sorted(actual_files)}"
                )

            for line in (d / "SHA256SUMS").read_text().splitlines():
                digest, filename = line.split(maxsplit=1)
                filename = filename.strip()
                if sha256(d / filename) != digest:
                    raise RuntimeError(f"{name} checksum mismatch: {filename}")

            manifest = json.loads((d / "manifest.json").read_text())
            if manifest["quality"] != quality or int(manifest["seed"]) != seed:
                raise RuntimeError(f"{name} identity mismatch")
            if manifest["split"] != "validation":
                raise RuntimeError(f"{name} wrong split")
            if manifest["shifts"] != ["iid"]:
                raise RuntimeError(f"{name} wrong shifts")
            if int(manifest["episode_count"]) != 55:
                raise RuntimeError(f"{name} wrong episode count")
            if len(manifest["day_seeds"]) != 55:
                raise RuntimeError(f"{name} wrong day seed count")
            if manifest["validation_protocol_sha256"] != EXPECTED_PROTOCOL_SHA256:
                raise RuntimeError(f"{name} protocol mismatch")
            if manifest["validation_inputs_manifest_sha256"] != EXPECTED_INPUTS_SHA256:
                raise RuntimeError(f"{name} input manifest mismatch")
            if manifest["test_split_access"] is not False:
                raise RuntimeError(f"{name} reports test split access")
            if manifest["shift_evaluation"] is not False:
                raise RuntimeError(f"{name} reports shift evaluation")
            if manifest["checkpoint_selection"] is not False:
                raise RuntimeError(f"{name} reports checkpoint selection")

            with (d / "episode_metrics.csv").open(newline="") as f:
                eps = list(csv.DictReader(f))
            if len(eps) != 55:
                raise RuntimeError(f"{name} episode_metrics has {len(eps)} rows")
            if any(row["shift"] != "iid" for row in eps):
                raise RuntimeError(f"{name} contains non-IID episode")
            if any(row["split"] != "validation" for row in eps):
                raise RuntimeError(f"{name} contains non-validation episode")

            summary = read_single_summary(d / "summary.csv")
            summary["quality"] = quality
            summary["training_seed"] = seed
            summary["model_name"] = name
            summary["summary_sha256"] = sha256(d / "summary.csv")
            summary["manifest_sha256"] = sha256(d / "manifest.json")
            summary_rows.append(summary)
            manifest_paths.append(d / "SHA256SUMS")
            manifest_paths.append(d / "manifest.json")
            total_episodes += 55

            print(
                f"PASS {name:14s} "
                f"cost={float(summary['cost_mean_mean']):.6f} "
                f"CVaR={float(summary['cost_cvar95_mean']):.6f} "
                f"|a|={float(summary['mean_abs_action_mean']):.6f}"
            )

    if len(summary_rows) != 15:
        raise RuntimeError("expected 15 summary rows")
    if total_episodes != 825:
        raise RuntimeError(f"expected 825 episodes, got {total_episodes}")

    aggregate_csv = BASE / "all_model_iid_summary.csv"
    if aggregate_csv.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {aggregate_csv}")

    fields = list(summary_rows[0].keys())
    with aggregate_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    aggregate_manifest = BASE / "validation_manifest.json"
    if aggregate_manifest.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {aggregate_manifest}")

    record = {
        "version": "cpq_v1_iid_validation_closure_v1",
        "status": "PASS",
        "models": 15,
        "days_per_model": 55,
        "episodes": 825,
        "split": "validation",
        "shifts": ["iid"],
        "validation_protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "validation_inputs_manifest_sha256": EXPECTED_INPUTS_SHA256,
        "all_model_iid_summary_sha256": sha256(aggregate_csv),
        "model_bundle_refs": [
            str(p.relative_to(ROOT))
            for p in manifest_paths
        ],
        "model_exclusions": False,
        "outlier_removal": False,
        "checkpoint_selection": False,
        "hyperparameter_changes_from_validation": False,
        "test_split_access": False,
        "shift_evaluation": False,
    }
    aggregate_manifest.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )

    closure_manifest = (
        BASE / "CPQ_V1_IID_VALIDATION_15MODEL_MANIFEST_SHA256SUMS"
    )
    if closure_manifest.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {closure_manifest}")

    lines = []
    for p in manifest_paths + [aggregate_csv, aggregate_manifest]:
        lines.append(
            f"{sha256(p)}  {p.relative_to(ROOT)}\n"
        )
    closure_manifest.write_text("".join(lines))

    print()
    print("=" * 70)
    print("CPQ-V1 IID VALIDATION AUDIT: PASS")
    print("models   : 15 / 15")
    print("episodes : 825")
    print("shift    : iid only")
    print("=" * 70)
    print("aggregate summary SHA256 :", sha256(aggregate_csv))
    print("validation manifest SHA256:", sha256(aggregate_manifest))
    print("closure manifest SHA256   :", sha256(closure_manifest))


if __name__ == "__main__":
    main()
