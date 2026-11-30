#!/usr/bin/env python3
"""
Read-only audit: determine whether the V3-A final checkpoint contains
usable pretrained CVAE/classifier weights for a controlled CCAC OOD-penalty
experiment.

This script:
- does not train anything;
- does not modify or overwrite any checkpoint;
- does not load the dataset;
- writes one NEW JSON audit report under results/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "results/ccac_hvac_v3a/high_seed0/final_model.pt"
TRAIN_LOG = ROOT / "results/ccac_hvac_v3a/high_seed0/training_log.jsonl"
POSTMORTEM = ROOT / "results/ccac_hvac_v3a/high_seed0/checkpoint_postmortem_v1.json"
OUT = ROOT / "results/ccac_v3a_generator_reuse_audit.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_tensor(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSONL at {path}:{line_no}: {exc}"
                ) from exc
    return rows


def main() -> None:
    print("=" * 88)
    print("CCAC V3-A GENERATOR / CLASSIFIER REUSE AUDIT")
    print("=" * 88)

    report: dict = {
        "audit": "ccac_v3a_generator_reuse_read_only_v1",
        "training_performed": False,
        "checkpoint_modified": False,
        "dataset_loaded": False,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "training_log": str(TRAIN_LOG.relative_to(ROOT)),
    }

    if not CHECKPOINT.is_file():
        report["checkpoint_exists"] = False
        report["reuse_candidate"] = False
        report["reason"] = "V3-A final checkpoint is missing"
    else:
        report["checkpoint_exists"] = True
        report["checkpoint_bytes"] = CHECKPOINT.stat().st_size
        report["checkpoint_sha256"] = sha256(CHECKPOINT)

        # weights_only=True prevents arbitrary Python object loading.
        ckpt = torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True,
        )

        report["checkpoint_top_level_keys"] = sorted(ckpt.keys())
        state = ckpt.get("model_state")

        if not isinstance(state, dict):
            report["model_state_present"] = False
            report["reuse_candidate"] = False
            report["reason"] = "checkpoint has no model_state dictionary"
        else:
            report["model_state_present"] = True
            report["model_state_tensor_count"] = len(state)

            module_results = {}
            all_finite = True

            for prefix in ("cvae.", "classifier."):
                items = {
                    k: v for k, v in state.items()
                    if k.startswith(prefix)
                }
                tensor_items = {
                    k: v for k, v in items.items()
                    if torch.is_tensor(v)
                }
                module_finite = all(
                    finite_tensor(v) for v in tensor_items.values()
                )
                all_finite = all_finite and module_finite

                module_results[prefix[:-1]] = {
                    "state_entries": len(items),
                    "tensor_entries": len(tensor_items),
                    "all_tensors_finite": module_finite,
                    "parameter_shapes": {
                        k: list(v.shape)
                        for k, v in tensor_items.items()
                    },
                }

            report["pretrained_modules"] = module_results
            report["all_pretrained_module_tensors_finite"] = all_finite

            complete = all(
                module_results[name]["tensor_entries"] > 0
                and module_results[name]["all_tensors_finite"]
                for name in ("cvae", "classifier")
            )

            report["reuse_candidate"] = bool(complete)
            if not complete:
                report["reason"] = (
                    "CVAE/classifier weights are missing or contain "
                    "non-finite tensors"
                )

        report["checkpoint_metadata"] = {
            key: ckpt.get(key)
            for key in (
                "version",
                "quality",
                "seed",
                "reference_commit",
                "protocol_sha256",
                "dataset_sha256",
                "warmup_updates",
                "joint_updates",
                "checkpoint_role",
            )
        }

    rows = read_jsonl(TRAIN_LOG)
    report["training_log_exists"] = TRAIN_LOG.is_file()
    report["training_log_records"] = len(rows)

    if TRAIN_LOG.is_file():
        report["training_log_sha256"] = sha256(TRAIN_LOG)

    warm = [
        r for r in rows
        if r.get("phase") == "cvae_warmup"
    ]
    joint = [
        r for r in rows
        if r.get("phase") == "joint_ccac"
    ]

    report["warmup_records"] = len(warm)
    report["joint_records"] = len(joint)

    if warm:
        report["last_warmup_record"] = warm[-1]
    if joint:
        report["first_joint_record"] = joint[0]
        report["last_joint_record"] = joint[-1]

    if POSTMORTEM.is_file():
        report["postmortem_exists"] = True
        report["postmortem_sha256"] = sha256(POSTMORTEM)
        pm = json.loads(POSTMORTEM.read_text(encoding="utf-8"))
        report["postmortem_final_vae_metrics"] = (
            pm.get("training_log_trajectory", {})
              .get("final_metrics", {})
        )
    else:
        report["postmortem_exists"] = False

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("checkpoint exists:", report.get("checkpoint_exists"))
    print("checkpoint SHA256:", report.get("checkpoint_sha256"))
    print("CVAE/classifier reuse candidate:", report.get("reuse_candidate"))
    print("warmup log records:", report.get("warmup_records"))
    print("joint log records:", report.get("joint_records"))
    print("report:", OUT)
    print("report SHA256:", sha256(OUT))
    print("READ-ONLY AUDIT COMPLETE")


if __name__ == "__main__":
    main()
