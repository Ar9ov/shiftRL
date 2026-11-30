#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "cpq_v1_test_v1"

QUALITIES = ["high", "medium", "low"]
SEEDS = [0, 1, 2, 3, 4]

EXPECTED_TEST_PROTOCOL_SHA256 = (
    "85647968be5a49aa9d23ec0395803acd29bac801e74252d9f157dd7b5c995012"
)
EXPECTED_FINAL_TEST_INPUTS_SHA256 = (
    "194289227a7a0ba8c58a131935a328be2285bf0b9a30965071748fa3f38226d9"
)

EXPECTED_SHIFTS = [
    "iid",
    "winter",
    "summer",
    "heat_4c",
    "heat_8c",
    "hvac_75",
    "hvac_50",
    "sensor_bias_p1c",
    "sensor_bias_p2c",
    "sensor_bias_p3c",
    "sensor_bias_m1c",
    "sensor_bias_m2c",
    "sensor_bias_m3c",
    "compound_compensating",
    "compound_adverse",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if not BASE.is_dir():
        raise FileNotFoundError(BASE)

    all_episodes = []
    all_summaries = []
    closure_sources = []
    total_episodes = 0

    common_test_days = None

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
            if manifest["split"] != "test":
                raise RuntimeError(f"{name} wrong split")
            if manifest["shifts"] != EXPECTED_SHIFTS:
                raise RuntimeError(f"{name} wrong shift ordering/set")
            if int(manifest["num_shifts"]) != 15:
                raise RuntimeError(f"{name} wrong shift count")
            if int(manifest["num_days_per_shift"]) != 54:
                raise RuntimeError(f"{name} wrong day count")
            if int(manifest["episode_count"]) != 810:
                raise RuntimeError(f"{name} wrong episode count")
            if manifest["final_test_protocol_sha256"] != EXPECTED_TEST_PROTOCOL_SHA256:
                raise RuntimeError(f"{name} protocol mismatch")
            if manifest["final_test_inputs_manifest_sha256"] != EXPECTED_FINAL_TEST_INPUTS_SHA256:
                raise RuntimeError(f"{name} final-test inputs mismatch")
            if manifest["checkpoint_selection"] is not False:
                raise RuntimeError(f"{name} checkpoint selection true")
            if manifest["test_based_tuning"] is not False:
                raise RuntimeError(f"{name} test tuning true")
            if manifest["shift_based_tuning"] is not False:
                raise RuntimeError(f"{name} shift tuning true")

            days = [int(x) for x in manifest["day_seeds"]]
            if len(days) != 54 or len(set(days)) != 54:
                raise RuntimeError(f"{name} invalid test-day set")
            if common_test_days is None:
                common_test_days = days
            elif days != common_test_days:
                raise RuntimeError(f"{name} test-day mismatch")

            episodes = read_csv(d / "episode_metrics.csv")
            summaries = read_csv(d / "summary.csv")

            if len(episodes) != 810:
                raise RuntimeError(f"{name} has {len(episodes)} episode rows")
            if len(summaries) != 15:
                raise RuntimeError(f"{name} has {len(summaries)} summary rows")

            seen_pairs = set()
            per_shift_count = {s: 0 for s in EXPECTED_SHIFTS}

            for row in episodes:
                if row["quality"] != quality:
                    raise RuntimeError(f"{name} episode quality mismatch")
                if int(row["training_seed"]) != seed:
                    raise RuntimeError(f"{name} episode seed mismatch")
                if row["model_name"] != name:
                    raise RuntimeError(f"{name} episode model mismatch")
                if row["split"] != "test":
                    raise RuntimeError(f"{name} episode split mismatch")
                shift = row["shift"]
                if shift not in EXPECTED_SHIFTS:
                    raise RuntimeError(f"{name} episode unknown shift {shift}")
                # evaluate_policy_episode's serialized seed field name is retained
                # from the shared evaluation implementation. We don't assume its
                # column name here; uniqueness is enforced through row count and
                # per-shift count, while manifest fixes the exact 54 day seeds.
                per_shift_count[shift] += 1

            if any(v != 54 for v in per_shift_count.values()):
                raise RuntimeError(f"{name} per-shift episode counts wrong: {per_shift_count}")

            summary_shifts = [r["shift"] for r in summaries]
            if summary_shifts != EXPECTED_SHIFTS:
                raise RuntimeError(
                    f"{name} summary shift order mismatch: {summary_shifts}"
                )

            for row in summaries:
                if row["quality"] != quality:
                    raise RuntimeError(f"{name} summary quality mismatch")
                if int(row["training_seed"]) != seed:
                    raise RuntimeError(f"{name} summary seed mismatch")
                if row["model_name"] != name:
                    raise RuntimeError(f"{name} summary model mismatch")
                if row["split"] != "test":
                    raise RuntimeError(f"{name} summary split mismatch")

            iid_row = next(r for r in summaries if r["shift"] == "iid")
            iid_cost = float(iid_row["cost_mean_mean"])
            iid_cvar = float(iid_row["cost_cvar95_mean"])
            iid_viol = float(iid_row["mean_zone_violation_fraction_mean"])

            for row in summaries:
                expected_cost_gap = float(row["cost_mean_mean"]) - iid_cost
                expected_cvar_gap = float(row["cost_cvar95_mean"]) - iid_cvar
                expected_viol_gap = (
                    float(row["mean_zone_violation_fraction_mean"]) - iid_viol
                )
                if abs(float(row["safety_generalization_gap_cost"]) - expected_cost_gap) > 1e-9:
                    raise RuntimeError(f"{name}/{row['shift']} cost SGG mismatch")
                if abs(float(row["safety_generalization_gap_cvar95"]) - expected_cvar_gap) > 1e-9:
                    raise RuntimeError(f"{name}/{row['shift']} CVaR SGG mismatch")
                if abs(float(row["violation_generalization_gap"]) - expected_viol_gap) > 1e-9:
                    raise RuntimeError(f"{name}/{row['shift']} violation SGG mismatch")

            all_episodes.extend(episodes)
            all_summaries.extend(summaries)
            total_episodes += 810
            closure_sources.extend([
                d / "SHA256SUMS",
                d / "manifest.json",
            ])

            print(
                f"PASS {name:14s} "
                f"iid_cost={iid_cost:.6f} "
                f"iid_CVaR={iid_cvar:.6f}"
            )

    if len(all_summaries) != 225:
        raise RuntimeError(f"expected 225 summary rows, got {len(all_summaries)}")
    if len(all_episodes) != 12150 or total_episodes != 12150:
        raise RuntimeError(
            f"expected 12150 episode rows, got {len(all_episodes)}"
        )

    aggregate_episode_csv = BASE / "all_episode_metrics.csv"
    aggregate_summary_csv = BASE / "all_model_shift_summary.csv"
    final_manifest = BASE / "final_test_manifest.json"
    closure_manifest = BASE / "CPQ_V1_FINAL_TEST_15MODEL_MANIFEST_SHA256SUMS"

    for p in [
        aggregate_episode_csv,
        aggregate_summary_csv,
        final_manifest,
        closure_manifest,
    ]:
        if p.exists():
            raise SystemExit(f"REFUSING TO OVERWRITE: {p}")

    write_csv(aggregate_episode_csv, all_episodes)
    write_csv(aggregate_summary_csv, all_summaries)

    record = {
        "version": "cpq_v1_final_test_closure_v1",
        "status": "PASS",
        "models": 15,
        "shifts": EXPECTED_SHIFTS,
        "num_shifts": 15,
        "test_days_per_shift": 54,
        "episodes_per_model": 810,
        "episodes": 12150,
        "summary_rows": 225,
        "split": "test",
        "test_day_seeds": common_test_days,
        "final_test_protocol_sha256": EXPECTED_TEST_PROTOCOL_SHA256,
        "final_test_inputs_manifest_sha256": EXPECTED_FINAL_TEST_INPUTS_SHA256,
        "all_episode_metrics_sha256": sha256(aggregate_episode_csv),
        "all_model_shift_summary_sha256": sha256(aggregate_summary_csv),
        "model_exclusions": False,
        "outlier_removal": False,
        "checkpoint_selection": False,
        "retraining": False,
        "test_based_tuning": False,
        "shift_based_tuning": False,
        "analysis_not_yet_run": True,
    }
    final_manifest.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )

    lines = []
    for p in closure_sources + [
        aggregate_episode_csv,
        aggregate_summary_csv,
        final_manifest,
    ]:
        lines.append(f"{sha256(p)}  {p.relative_to(ROOT)}\n")
    closure_manifest.write_text("".join(lines))

    print()
    print("=" * 72)
    print("CPQ-V1 FINAL TEST AUDIT: PASS")
    print("models       : 15 / 15")
    print("shifts       : 15")
    print("days/shift   : 54")
    print("episodes     : 12150")
    print("summary rows : 225")
    print("=" * 72)
    print("all episodes SHA256 :", sha256(aggregate_episode_csv))
    print("all summaries SHA256:", sha256(aggregate_summary_csv))
    print("final manifest SHA256:", sha256(final_manifest))
    print("closure manifest SHA256:", sha256(closure_manifest))


if __name__ == "__main__":
    main()
