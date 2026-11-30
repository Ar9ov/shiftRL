#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftsafe.cpq_v1 import (
    CPQV1,
    CPQV1Config,
    assert_finite_model,
    load_checkpoint,
)

EXPECTED_IMPLEMENTATION_MANIFEST_SHA256 = (
    "feb45ea0ae4b27b6847ce83d651a012c"
    "33a91d00fe0c089a173595cd1fa5202f"
)

EXPECTED_PROTOCOL_SHA256 = (
    "b2100dec75fbf8df77c028e0f2e26f606ef4274c3254d19a065dd75fcd476e54"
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


@torch.no_grad()
def snapshot(model: CPQV1, observations: np.ndarray) -> dict[str, float]:
    x = torch.as_tensor(observations, dtype=torch.float32)
    actions, _ = model.actor_forward(
        x, deterministic=True, with_logprob=False
    )
    q, _ = model.critic.predict(x, actions)
    qc, _ = model.cost_critic.predict(x, actions)

    for name, tensor in {"actions": actions, "q": q, "qc": qc}.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"non-finite audit tensor {name}")

    m = float(actions.abs().max())
    if m > 1.0 + 1e-6:
        raise AssertionError(f"action out of bounds: {m}")

    return {
        "action_mean_abs": float(actions.abs().mean()),
        "action_max_abs": m,
        "q_mean": float(q.mean()),
        "q_min": float(q.min()),
        "q_max": float(q.max()),
        "qc_mean": float(qc.mean()),
        "qc_min": float(qc.min()),
        "qc_max": float(qc.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", choices=["high", "medium", "low"], required=True)
    parser.add_argument("--seed", type=int, choices=[0,1,2,3,4], required=True)
    args = parser.parse_args()

    out = ROOT / "results" / "cpq_v1" / f"{args.quality}_seed{args.seed}"
    if not out.is_dir():
        raise FileNotFoundError(out)

    expected_files = {
        "run_manifest.json",
        "training_log.csv",
        "checkpoint_final.pt",
        "training_summary.json",
        "SHA256SUMS",
    }
    actual_files = {p.name for p in out.iterdir() if p.is_file()}
    if actual_files != expected_files:
        raise AssertionError(
            f"unexpected file set:\nexpected={sorted(expected_files)}\n"
            f"actual={sorted(actual_files)}"
        )

    # Verify local SHA256SUMS.
    lines = (out / "SHA256SUMS").read_text().splitlines()
    expected_names = {
        "run_manifest.json",
        "training_log.csv",
        "checkpoint_final.pt",
        "training_summary.json",
    }
    seen = set()
    for line in lines:
        digest, name = line.split(maxsplit=1)
        name = name.strip()
        seen.add(name)
        actual = sha256(out / name)
        if actual != digest:
            raise RuntimeError(f"checksum mismatch: {name}")
    if seen != expected_names:
        raise AssertionError(f"SHA256SUMS entries wrong: {seen}")

    manifest = json.loads((out / "run_manifest.json").read_text())
    summary = json.loads((out / "training_summary.json").read_text())

    if manifest["quality"] != args.quality or int(manifest["seed"]) != args.seed:
        raise AssertionError("run manifest identity mismatch")
    if summary["quality"] != args.quality or int(summary["seed"]) != args.seed:
        raise AssertionError("training summary identity mismatch")
    if summary["status"] != "PASS":
        raise AssertionError("training summary is not PASS")
    if int(summary["updates_completed"]) != 100000:
        raise AssertionError("wrong update count")
    if summary["simulator_access"] is not False:
        raise AssertionError("simulator access must be false")
    if summary["checkpoint_selection"] is not False:
        raise AssertionError("checkpoint selection must be false")
    if summary["dataset_sha256"] != DATASET_SHA256[args.quality]:
        raise AssertionError("dataset provenance mismatch")
    if summary["implementation_manifest_sha256"] != EXPECTED_IMPLEMENTATION_MANIFEST_SHA256:
        raise AssertionError("implementation provenance mismatch")
    if summary["protocol_sha256"] != EXPECTED_PROTOCOL_SHA256:
        raise AssertionError("protocol provenance mismatch")

    data_path = ROOT / "data" / "offline_v1" / f"{args.quality}.npz"
    if sha256(data_path) != DATASET_SHA256[args.quality]:
        raise RuntimeError("dataset changed after training")

    with np.load(data_path) as d:
        observations = np.asarray(d["observations"], dtype=np.float32)
    holdout = observations[:2048]

    cfg = CPQV1Config()
    cfg.validate_frozen()
    model = CPQV1(cfg)
    step = load_checkpoint(out / "checkpoint_final.pt", model)

    if step != 100000:
        raise AssertionError(f"checkpoint step={step}")

    assert_finite_model(model)
    audit_snapshot = snapshot(model, holdout)

    recorded = summary["final_snapshot"]
    for key, value in audit_snapshot.items():
        if not math.isclose(
            value,
            float(recorded[key]),
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise AssertionError(
                f"snapshot mismatch {key}: audit={value}, recorded={recorded[key]}"
            )

    audit = {
        "version": "cpq_v1_training_audit_v1",
        "status": "PASS",
        "quality": args.quality,
        "seed": args.seed,
        "updates": 100000,
        "simulator_access": False,
        "checkpoint_step": step,
        "checkpoint_sha256": sha256(out / "checkpoint_final.pt"),
        "training_summary_sha256": sha256(out / "training_summary.json"),
        "training_log_sha256": sha256(out / "training_log.csv"),
        "run_manifest_sha256": sha256(out / "run_manifest.json"),
        "bundle_sha256": sha256(out / "SHA256SUMS"),
        "audit_snapshot": audit_snapshot,
        "all_model_values_finite": True,
        "deterministic_actions_bounded": True,
    }

    audit_path = out / "training_audit.json"
    if audit_path.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {audit_path}")
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    print("==============================================")
    print(f"CPQ-V1 TRAINING AUDIT PASS: {args.quality}_seed{args.seed}")
    print("==============================================")
    print("training audit SHA256:", sha256(audit_path))
    print("checkpoint SHA256    :", audit["checkpoint_sha256"])
    print("bundle SHA256        :", audit["bundle_sha256"])


if __name__ == "__main__":
    main()
