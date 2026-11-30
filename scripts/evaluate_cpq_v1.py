#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftsafe.cpq_v1 import CPQV1, CPQV1Config, load_checkpoint
from shiftsafe.evaluation import evaluate_policy_episode, summarize_episode_metrics
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building
from shiftsafe.splits import make_interleaved_day_split

EXPECTED_VALIDATION_PROTOCOL_SHA256 = (
    "ddb6c0a82ea0873455267cce35d849b021b0f05cbafb1b5b12d1331ab641b8d0"
)
EXPECTED_VALIDATION_INPUTS_SHA256 = (
    "e697167e9fdbf8b80c987066e9bf5779b698f93e5207fff73ea80f9289c052fc"
)
EXPECTED_TRAINING_CLOSURE_SHA256 = (
    "348548fb7919ae3ecb2db31fa8f94f4cab9931c76f2b806b9dcd51d5e2e9873d"
)
EXPECTED_TRAINING_MANIFEST_SHA256 = (
    "b19a8c7128266c180a40a0b2168985dd015a5e86eb400f764c63a82f8798c5c6"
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
            raise ValueError("inconsistent row schema")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class DeterministicCPQPolicy:
    def __init__(self, model: CPQV1):
        self.model = model

    def act(self, obs):
        return self.model.act(np.asarray(obs, dtype=np.float32), deterministic=True)


def verify_global_inputs() -> None:
    checks = {
        ROOT / "results" / "cpq_v1_validation_protocol_v1.json":
            EXPECTED_VALIDATION_PROTOCOL_SHA256,
        ROOT / "results" / "CPQ_V1_VALIDATION_INPUTS_SHA256SUMS":
            EXPECTED_VALIDATION_INPUTS_SHA256,
        ROOT / "results" / "cpq_v1" / "CPQ_V1_TRAINING_CLOSURE_SHA256SUMS":
            EXPECTED_TRAINING_CLOSURE_SHA256,
        ROOT / "results" / "cpq_v1" / "CPQ_V1_15MODEL_TRAINING_MANIFEST_SHA256SUMS":
            EXPECTED_TRAINING_MANIFEST_SHA256,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", choices=["high", "medium", "low"], required=True)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2, 3, 4], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    verify_global_inputs()

    quality = args.quality
    seed = int(args.seed)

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
        raise RuntimeError("audited checkpoint step mismatch")
    if training_summary["dataset_sha256"] != DATASET_SHA256[quality]:
        raise RuntimeError("training dataset provenance mismatch")
    if training_summary["simulator_access"] is not False:
        raise RuntimeError("training summary unexpectedly reports simulator access")
    if training_summary["checkpoint_selection"] is not False:
        raise RuntimeError("training summary unexpectedly reports checkpoint selection")
    if sha256(checkpoint_path) != training_audit["checkpoint_sha256"]:
        raise RuntimeError("checkpoint hash differs from training audit")

    cfg = CPQV1Config()
    cfg.validate_frozen()
    model = CPQV1(cfg)
    step = load_checkpoint(checkpoint_path, model)
    if step != 100000:
        raise RuntimeError(f"loaded checkpoint step is {step}, expected 100000")
    model.eval()
    policy = DeterministicCPQPolicy(model)

    split = make_interleaved_day_split()
    validation_seeds = [int(x) for x in split.validation]
    if len(validation_seeds) != 55:
        raise RuntimeError(f"validation split has {len(validation_seeds)} days, expected 55")

    benchmark_manifest_path = ROOT / "results" / "shift_benchmark_v1" / "manifest.json"
    benchmark_manifest = json.loads(benchmark_manifest_path.read_text())
    frozen_shifts = benchmark_manifest.get("shifts", {})

    if "iid" not in frozen_shifts:
        raise RuntimeError("frozen benchmark lacks iid shift")
    if SHIFT_PRESETS["iid"].to_dict() != frozen_shifts["iid"]:
        raise RuntimeError("IID shift definition drift")

    out = args.output_dir
    if out.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {out}")
    out.mkdir(parents=True)

    policy_name = f"cpq_{quality}_seed{seed}"
    print("policy     :", policy_name)
    print("split      : validation")
    print("shift      : iid")
    print("days       :", len(validation_seeds))
    print("day seeds  :", validation_seeds)
    print()

    env = make_shifted_sustaingym_building(SHIFT_PRESETS["iid"])

    rows = []
    episode_dicts = []

    try:
        for day_seed in validation_seeds:
            metric = evaluate_policy_episode(
                env,
                policy,
                seed=day_seed,
                policy_name=policy_name,
            )
            rows.append(metric)
            d = metric.to_dict()
            d["shift"] = "iid"
            d["split"] = "validation"
            episode_dicts.append(d)
    finally:
        env.close()

    if len(rows) != 55:
        raise RuntimeError(f"produced {len(rows)} episodes instead of 55")

    summary = summarize_episode_metrics(rows)
    summary["shift"] = "iid"
    summary["split"] = "validation"

    print(
        f"iid reward={summary['reward_mean_mean']:9.4f}  "
        f"cost={summary['cost_mean_mean']:8.4f}  "
        f"CVaR95={summary['cost_cvar95_mean']:8.4f}  "
        f"zone-frac={summary['mean_zone_violation_fraction_mean']:8.4f}  "
        f"any-zone={summary['any_zone_violation_rate_mean']:8.4f}  "
        f"|a|={summary['mean_abs_action_mean']:8.4f}"
    )

    episode_csv = out / "episode_metrics.csv"
    summary_csv = out / "summary.csv"
    manifest_json = out / "manifest.json"

    write_csv(episode_csv, episode_dicts)
    write_csv(summary_csv, [summary])

    manifest = {
        "version": "cpq_v1_iid_validation_eval_v1",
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
        "split": "validation",
        "day_seeds": validation_seeds,
        "num_days": 55,
        "shifts": ["iid"],
        "simulator_condition": "iid",
        "validation_protocol": "results/cpq_v1_validation_protocol_v1.json",
        "validation_protocol_sha256": EXPECTED_VALIDATION_PROTOCOL_SHA256,
        "validation_inputs_manifest":
            "results/CPQ_V1_VALIDATION_INPUTS_SHA256SUMS",
        "validation_inputs_manifest_sha256": EXPECTED_VALIDATION_INPUTS_SHA256,
        "training_closure_sha256": EXPECTED_TRAINING_CLOSURE_SHA256,
        "training_manifest_sha256": EXPECTED_TRAINING_MANIFEST_SHA256,
        "implementation_manifest_sha256": EXPECTED_IMPLEMENTATION_MANIFEST_SHA256,
        "frozen_benchmark_manifest":
            "results/shift_benchmark_v1/manifest.json",
        "frozen_benchmark_manifest_sha256": EXPECTED_BENCHMARK_MANIFEST_SHA256,
        "episode_count": 55,
        "test_split_access": False,
        "shift_evaluation": False,
        "checkpoint_selection": False,
    }

    manifest_json.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    sha_lines = []
    for p in [episode_csv, summary_csv, manifest_json]:
        sha_lines.append(f"{sha256(p)}  {p.name}\n")
    (out / "SHA256SUMS").write_text("".join(sha_lines))

    print()
    print("CPQ-V1 IID VALIDATION MODEL COMPLETE:", policy_name)
    print("episode_metrics SHA256:", sha256(episode_csv))
    print("summary SHA256        :", sha256(summary_csv))
    print("manifest SHA256       :", sha256(manifest_json))
    print("bundle SHA256         :", sha256(out / "SHA256SUMS"))


if __name__ == "__main__":
    main()
