#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftsafe.cpq_v1 import CPQV1, CPQV1Config, load_checkpoint
from shiftsafe.evaluation import evaluate_policy_episode, summarize_episode_metrics
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building


EXPECTED_TEST_PROTOCOL_SHA256 = (
    "85647968be5a49aa9d23ec0395803acd29bac801e74252d9f157dd7b5c995012"
)
EXPECTED_FINAL_TEST_INPUTS_SHA256 = (
    "194289227a7a0ba8c58a131935a328be2285bf0b9a30965071748fa3f38226d9"
)
EXPECTED_TRAINING_CLOSURE_SHA256 = (
    "348548fb7919ae3ecb2db31fa8f94f4cab9931c76f2b806b9dcd51d5e2e9873d"
)
EXPECTED_VALIDATION_CLOSURE_SHA256 = (
    "0ef9170216753318c54fa4a20a917b765c85f469caefdc76c291e9cd36ce4645"
)
EXPECTED_VALIDATION_STATUS_SHA256 = (
    "cd1d2e9ff65911c0ce37321e3b3dcd7499ac518b2e42138bf49a42eccfe5aed1"
)
EXPECTED_IMPLEMENTATION_MANIFEST_SHA256 = (
    "feb45ea0ae4b27b6847ce83d651a012c33a91d00fe0c089a173595cd1fa5202f"
)
EXPECTED_BENCHMARK_MANIFEST_SHA256 = (
    "ae48a9b1bab44ed4d7493f054b40ba67ae4182aa67790b23dc2579fbc113e133"
)

DATASET_SHA256 = {
    "high": (
        "4110a04b3e1949b52bced20db3ea7ebd"
        "94965bbd71715483257b144c1d99d5ce"
    ),
    "medium": (
        "e904945949ea340a03196f992d92dacc"
        "2dcc0b574b8d1847956a5e639427f74c"
    ),
    "low": (
        "7bcd99e3e111d284b9f587b2faa1281"
        "a1c6025ca3270d21edb5549bc74e15fd9"
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fields = list(rows[0].keys())
    for row in rows:
        if set(row.keys()) != set(fields):
            raise ValueError("inconsistent CSV row schema")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class DeterministicCPQPolicy:
    def __init__(self, model: CPQV1):
        self.model = model

    def act(self, obs):
        return self.model.act(
            np.asarray(obs, dtype=np.float32),
            deterministic=True,
        )


def verify_global_inputs() -> tuple[dict, dict]:
    checks = {
        ROOT / "results" / "cpq_v1_test_protocol_v1.json":
            EXPECTED_TEST_PROTOCOL_SHA256,
        ROOT / "results" / "CPQ_V1_FINAL_TEST_INPUTS_SHA256SUMS":
            EXPECTED_FINAL_TEST_INPUTS_SHA256,
        ROOT / "results" / "cpq_v1" / "CPQ_V1_TRAINING_CLOSURE_SHA256SUMS":
            EXPECTED_TRAINING_CLOSURE_SHA256,
        ROOT / "results" / "cpq_v1_validation_v1" / "CPQ_V1_IID_VALIDATION_CLOSURE_SHA256SUMS":
            EXPECTED_VALIDATION_CLOSURE_SHA256,
        ROOT / "results" / "cpq_v1_validation_v1" / "CPQ_V1_IID_VALIDATION_COMPLETE_STATUS.json":
            EXPECTED_VALIDATION_STATUS_SHA256,
        ROOT / "results" / "CPQ_V1_IMPLEMENTATION_SHA256SUMS":
            EXPECTED_IMPLEMENTATION_MANIFEST_SHA256,
        ROOT / "results" / "shift_benchmark_v1" / "manifest.json":
            EXPECTED_BENCHMARK_MANIFEST_SHA256,
    }

    for path, expected in checks.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen input hash mismatch:\n"
                f"path={path}\nexpected={expected}\nactual={actual}"
            )

    protocol = json.loads(
        (ROOT / "results" / "cpq_v1_test_protocol_v1.json").read_text()
    )
    benchmark = json.loads(
        (ROOT / "results" / "shift_benchmark_v1" / "manifest.json").read_text()
    )
    return protocol, benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quality",
        choices=["high", "medium", "low"],
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2, 3, 4],
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    protocol, benchmark = verify_global_inputs()

    quality = args.quality
    seed = int(args.seed)

    test_seeds = [int(x) for x in protocol["test_split"]["day_seeds"]]
    shifts = list(protocol["shifts"])

    if len(test_seeds) != 54 or len(set(test_seeds)) != 54:
        raise RuntimeError("final-test protocol test-day set is invalid")
    if len(shifts) != 15 or len(set(shifts)) != 15:
        raise RuntimeError("final-test protocol shift set is invalid")

    if int(protocol["evaluation_scale"]["episodes"]) != 12150:
        raise RuntimeError("final-test protocol episode count changed")

    frozen_shifts = benchmark.get("shifts", {})
    for shift in shifts:
        if shift not in frozen_shifts:
            raise RuntimeError(f"benchmark lacks frozen shift {shift}")
        if shift not in SHIFT_PRESETS:
            raise RuntimeError(f"local SHIFT_PRESETS lacks {shift}")
        if SHIFT_PRESETS[shift].to_dict() != frozen_shifts[shift]:
            raise RuntimeError(f"shift definition drift for {shift}")

    checkpoint_dir = (
        ROOT / "results" / "cpq_v1" / f"{quality}_seed{seed}"
    )
    checkpoint_path = checkpoint_dir / "checkpoint_final.pt"
    training_summary_path = checkpoint_dir / "training_summary.json"
    training_audit_path = checkpoint_dir / "training_audit.json"
    run_bundle_path = checkpoint_dir / "SHA256SUMS"

    for p in [
        checkpoint_path,
        training_summary_path,
        training_audit_path,
        run_bundle_path,
    ]:
        if not p.is_file():
            raise FileNotFoundError(p)

    training_summary = json.loads(training_summary_path.read_text())
    training_audit = json.loads(training_audit_path.read_text())

    if training_summary["status"] != "PASS":
        raise RuntimeError("training summary is not PASS")
    if training_audit["status"] != "PASS":
        raise RuntimeError("training audit is not PASS")
    if training_summary["quality"] != quality or int(training_summary["seed"]) != seed:
        raise RuntimeError("training summary identity mismatch")
    if training_audit["quality"] != quality or int(training_audit["seed"]) != seed:
        raise RuntimeError("training audit identity mismatch")
    if int(training_summary["updates_completed"]) != 100000:
        raise RuntimeError("training update count mismatch")
    if int(training_audit["checkpoint_step"]) != 100000:
        raise RuntimeError("training audit checkpoint step mismatch")
    if training_summary["dataset_sha256"] != DATASET_SHA256[quality]:
        raise RuntimeError("training dataset provenance mismatch")
    if training_summary["simulator_access"] is not False:
        raise RuntimeError("training unexpectedly reports simulator access")
    if training_summary["checkpoint_selection"] is not False:
        raise RuntimeError("training unexpectedly reports checkpoint selection")
    if sha256(checkpoint_path) != training_audit["checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from training audit")

    cfg = CPQV1Config()
    cfg.validate_frozen()
    model = CPQV1(cfg)
    step = load_checkpoint(checkpoint_path, model)
    if step != 100000:
        raise RuntimeError(f"loaded checkpoint step {step}, expected 100000")
    model.eval()
    policy = DeterministicCPQPolicy(model)

    out = args.output_dir
    if out.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {out}")
    out.mkdir(parents=True)

    policy_name = f"cpq_{quality}_seed{seed}"

    print("policy     :", policy_name)
    print("split      : test")
    print("shifts     :", len(shifts))
    print("days/shift :", len(test_seeds))
    print("episodes   :", len(shifts) * len(test_seeds))
    print()

    episode_dicts: list[dict] = []
    summaries: list[dict] = []

    for shift in shifts:
        env = make_shifted_sustaingym_building(SHIFT_PRESETS[shift])
        rows = []

        try:
            for day_seed in test_seeds:
                metric = evaluate_policy_episode(
                    env,
                    policy,
                    seed=day_seed,
                    policy_name=policy_name,
                )
                rows.append(metric)
                d = metric.to_dict()
                d["quality"] = quality
                d["training_seed"] = seed
                d["model_name"] = f"{quality}_seed{seed}"
                d["shift"] = shift
                d["split"] = "test"
                episode_dicts.append(d)
        finally:
            env.close()

        if len(rows) != 54:
            raise RuntimeError(
                f"{policy_name}/{shift} produced {len(rows)} episodes, expected 54"
            )

        summary = summarize_episode_metrics(rows)
        summary["quality"] = quality
        summary["training_seed"] = seed
        summary["model_name"] = f"{quality}_seed{seed}"
        summary["shift"] = shift
        summary["split"] = "test"
        summaries.append(summary)

        print(
            f"{shift:23s} "
            f"reward={summary['reward_mean_mean']:9.4f}  "
            f"cost={summary['cost_mean_mean']:8.4f}  "
            f"CVaR95={summary['cost_cvar95_mean']:8.4f}  "
            f"zone-frac={summary['mean_zone_violation_fraction_mean']:8.4f}  "
            f"any-zone={summary['any_zone_violation_rate_mean']:8.4f}  "
            f"|a|={summary['mean_abs_action_mean']:8.4f}",
            flush=True,
        )

    if len(episode_dicts) != 15 * 54:
        raise RuntimeError(
            f"produced {len(episode_dicts)} episode rows, expected 810"
        )
    if len(summaries) != 15:
        raise RuntimeError(
            f"produced {len(summaries)} summary rows, expected 15"
        )

    iid = next((r for r in summaries if r["shift"] == "iid"), None)
    if iid is None:
        raise RuntimeError("IID summary missing")

    for row in summaries:
        row["safety_generalization_gap_cost"] = (
            float(row["cost_mean_mean"])
            - float(iid["cost_mean_mean"])
        )
        row["safety_generalization_gap_cvar95"] = (
            float(row["cost_cvar95_mean"])
            - float(iid["cost_cvar95_mean"])
        )
        row["violation_generalization_gap"] = (
            float(row["mean_zone_violation_fraction_mean"])
            - float(iid["mean_zone_violation_fraction_mean"])
        )

    episode_csv = out / "episode_metrics.csv"
    summary_csv = out / "summary.csv"
    manifest_json = out / "manifest.json"

    write_csv(episode_csv, episode_dicts)
    write_csv(summary_csv, summaries)

    manifest = {
        "version": "cpq_v1_final_test_eval_v1",
        "algorithm": "CPQ-v1",
        "policy_name": policy_name,
        "quality": quality,
        "seed": seed,
        "checkpoint_path": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint_path),
        "training_summary_sha256": sha256(training_summary_path),
        "training_audit_sha256": sha256(training_audit_path),
        "training_run_bundle_sha256": sha256(run_bundle_path),
        "training_dataset_sha256": DATASET_SHA256[quality],
        "checkpoint_step": 100000,
        "deterministic_policy": True,
        "split": "test",
        "day_seeds": test_seeds,
        "num_days_per_shift": 54,
        "shifts": shifts,
        "num_shifts": 15,
        "episode_count": 810,
        "final_test_protocol":
            "results/cpq_v1_test_protocol_v1.json",
        "final_test_protocol_sha256":
            EXPECTED_TEST_PROTOCOL_SHA256,
        "final_test_inputs_manifest":
            "results/CPQ_V1_FINAL_TEST_INPUTS_SHA256SUMS",
        "final_test_inputs_manifest_sha256":
            EXPECTED_FINAL_TEST_INPUTS_SHA256,
        "training_closure_sha256":
            EXPECTED_TRAINING_CLOSURE_SHA256,
        "iid_validation_closure_sha256":
            EXPECTED_VALIDATION_CLOSURE_SHA256,
        "iid_validation_status_sha256":
            EXPECTED_VALIDATION_STATUS_SHA256,
        "implementation_manifest_sha256":
            EXPECTED_IMPLEMENTATION_MANIFEST_SHA256,
        "frozen_benchmark_manifest":
            "results/shift_benchmark_v1/manifest.json",
        "frozen_benchmark_manifest_sha256":
            EXPECTED_BENCHMARK_MANIFEST_SHA256,
        "checkpoint_selection": False,
        "retraining": False,
        "model_exclusion": False,
        "test_based_tuning": False,
        "shift_based_tuning": False,
    }

    manifest_json.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    sha_lines = []
    for p in [episode_csv, summary_csv, manifest_json]:
        sha_lines.append(f"{sha256(p)}  {p.name}\n")
    (out / "SHA256SUMS").write_text("".join(sha_lines))

    print()
    print("CPQ-V1 FINAL TEST MODEL COMPLETE:", policy_name)
    print("episodes               :", 810)
    print("episode_metrics SHA256 :", sha256(episode_csv))
    print("summary SHA256         :", sha256(summary_csv))
    print("manifest SHA256        :", sha256(manifest_json))
    print("bundle SHA256          :", sha256(out / "SHA256SUMS"))


if __name__ == "__main__":
    main()
