#!/usr/bin/env python3
"""
Export only the pretrained CVAE and OOD classifier from the verified
CCAC-HVAC V3-A final checkpoint.

READ-ONLY with respect to existing artifacts:
- does not train;
- does not modify the source checkpoint;
- does not load the dataset;
- refuses to overwrite either output;
- writes a new generator/classifier-only checkpoint and JSON manifest.

IMPORTANT:
The source is the V3-A FINAL checkpoint, not a warmup-end checkpoint.
The V3-A runner continued calling vae_loss() during all 200,000 joint
updates. Therefore these weights represent a post-joint snapshot.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "results/ccac_hvac_v3a/high_seed0/final_model.pt"
OUTPUT = ROOT / "results/ccac_hvac_v3a/generator_classifier_pretrained_v1.pt"
REPORT = ROOT / "results/ccac_v3a_generator_classifier_export_v1.json"

EXPECTED_SOURCE_SHA256 = (
    "9d3e429b03db29d620fa85c3a65ea3042ca74db25b066d7ba00362ad25f0cc3f"
)
EXPECTED_DATASET_SHA256 = (
    "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
)
EXPECTED_PROTOCOL_SHA256 = (
    "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("ascii"))
        h.update(json.dumps(list(tensor.shape)).encode("ascii"))
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    print("=" * 88)
    print("CCAC V3-A CVAE / CLASSIFIER EXPORT")
    print("=" * 88)

    if not SOURCE.is_file():
        raise SystemExit(f"Missing source checkpoint: {SOURCE}")

    if OUTPUT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing output: {OUTPUT}"
        )

    if REPORT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing report: {REPORT}"
        )

    source_hash = file_sha256(SOURCE)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise SystemExit(
            "Source checkpoint SHA256 mismatch.\n"
            f"Expected: {EXPECTED_SOURCE_SHA256}\n"
            f"Actual:   {source_hash}\n"
            "No output was written."
        )

    checkpoint = torch.load(
        SOURCE,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("dataset_sha256") != EXPECTED_DATASET_SHA256:
        raise SystemExit("Checkpoint dataset SHA256 mismatch.")

    if checkpoint.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
        raise SystemExit("Checkpoint protocol SHA256 mismatch.")

    if int(checkpoint.get("warmup_updates", -1)) != 200000:
        raise SystemExit("Unexpected CVAE warmup update count.")

    if int(checkpoint.get("joint_updates", -1)) != 200000:
        raise SystemExit("Unexpected joint update count.")

    model_state = checkpoint.get("model_state")
    if not isinstance(model_state, dict):
        raise SystemExit("Checkpoint has no model_state dictionary.")

    selected = {
        key: value.detach().cpu().contiguous()
        for key, value in model_state.items()
        if key.startswith("cvae.") or key.startswith("classifier.")
    }

    cvae = {
        key: value for key, value in selected.items()
        if key.startswith("cvae.")
    }
    classifier = {
        key: value for key, value in selected.items()
        if key.startswith("classifier.")
    }

    if not cvae or not classifier:
        raise SystemExit(
            "CVAE or classifier state is missing; no output was written."
        )

    non_tensor = [
        key for key, value in selected.items()
        if not torch.is_tensor(value)
    ]
    if non_tensor:
        raise SystemExit(
            f"Non-tensor state entries found: {non_tensor}"
        )

    non_finite = [
        key for key, value in selected.items()
        if not torch.isfinite(value).all().item()
    ]
    if non_finite:
        raise SystemExit(
            "Non-finite tensors found; no output was written:\n"
            + "\n".join(non_finite)
        )

    weights_hash = state_sha256(selected)

    payload = {
        "artifact_version": "ccac_hvac_v3a_generator_classifier_v1",
        "scientific_role": (
            "pretrained CVAE and OOD classifier initialization "
            "for a matched controlled experiment"
        ),
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_checkpoint_sha256": source_hash,
        "source_checkpoint_role": checkpoint.get("checkpoint_role"),
        "dataset_sha256": EXPECTED_DATASET_SHA256,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "source_training_updates": {
            "cvae_warmup": 200000,
            "joint_ccac": 200000,
        },
        "weight_provenance_warning": (
            "These are post-joint weights, NOT the exact warmup-end "
            "weights. The V3-A runner called model.vae_loss() on every "
            "joint update, so CVAE/classifier training continued during "
            "all 200,000 joint updates."
        ),
        "cvae_tensor_count": len(cvae),
        "classifier_tensor_count": len(classifier),
        "total_tensor_count": len(selected),
        "state_dict_sha256": weights_hash,
        "state_dict": selected,
    }

    tmp = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(OUTPUT)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    # Re-open the new artifact and verify exact tensor content.
    exported = torch.load(
        OUTPUT,
        map_location="cpu",
        weights_only=True,
    )
    exported_state = exported.get("state_dict", {})
    exported_hash = state_sha256(exported_state)

    if exported_hash != weights_hash:
        OUTPUT.unlink(missing_ok=True)
        raise SystemExit(
            "Export verification failed; incomplete output removed."
        )

    if set(exported_state) != set(selected):
        OUTPUT.unlink(missing_ok=True)
        raise SystemExit(
            "Export key verification failed; output removed."
        )

    report = {
        "status": "VERIFIED",
        "training_performed": False,
        "source_checkpoint_modified": False,
        "dataset_loaded": False,
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_checkpoint_sha256": source_hash,
        "output_checkpoint": str(OUTPUT.relative_to(ROOT)),
        "output_checkpoint_bytes": OUTPUT.stat().st_size,
        "output_checkpoint_sha256": file_sha256(OUTPUT),
        "state_dict_sha256": weights_hash,
        "cvae_tensor_count": len(cvae),
        "classifier_tensor_count": len(classifier),
        "total_tensor_count": len(selected),
        "source_training_updates": {
            "cvae_warmup": 200000,
            "joint_ccac": 200000,
        },
        "weights_are_warmup_endpoint": False,
        "weights_are_post_joint_endpoint": True,
        "all_tensors_finite": True,
    }

    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("SOURCE SHA256:", source_hash)
    print("CVAE tensors:", len(cvae))
    print("Classifier tensors:", len(classifier))
    print("State dict SHA256:", weights_hash)
    print("EXPORTED:", OUTPUT)
    print("OUTPUT SHA256:", file_sha256(OUTPUT))
    print("REPORT:", REPORT)
    print("REPORT SHA256:", file_sha256(REPORT))
    print("VERIFIED: generator/classifier artifact created")
    print("No training or existing-checkpoint modification performed.")


if __name__ == "__main__":
    main()
