#!/usr/bin/env python3
"""
Read-only CCAC V3-D cost-critic aggregation ablation.

Compares OOD regularizer gradients under:
  1. min across cost-critic heads (reference implementation path)
  2. mean across heads (headwise equal-weight regularization)
  3. max across heads (upper-envelope diagnostic)
  4. mean + 1 standard deviation (UCB-style diagnostic)

Uses the same dataset, frozen CVAE/classifier artifact, seed, and 32-batch
sampling protocol as the preceding V3-C multibatch audit.

No optimizer is constructed or stepped. No checkpoint or existing report
is modified. The script refuses to overwrite its output JSON.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/offline_v1/high.npz"
PROTOCOL_PATH = ROOT / "results/ccac_hvac_v3a_protocol.json"
ARTIFACT_PATH = (
    ROOT / "results/ccac_hvac_v3a/generator_classifier_pretrained_v1.pt"
)
OUT_PATH = ROOT / "results/ccac_v3d_aggregation_ablation_v1.json"

EXPECTED_DATASET_SHA256 = (
    "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
)
EXPECTED_PROTOCOL_SHA256 = (
    "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
)
EXPECTED_ARTIFACT_SHA256 = (
    "2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9"
)
EXPECTED_SOURCE_CHECKPOINT_SHA256 = (
    "9d3e429b03db29d620fa85c3a65ea3042ca74db25b066d7ba00362ad25f0cc3f"
)
EXPECTED_STATE_DICT_SHA256 = (
    "679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed"
)

BATCH_SIZE = 512
NUM_BATCHES = 32
COST_SCALE = 1.0 / 288.0
SEED = 20261103
OOD_THRESHOLD = 0.5
MAX_LAG = 5.0
NUM_HEADS = 4
UCB_BETA = 1.0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_state_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("ascii"))
        h.update(json.dumps(list(tensor.shape)).encode("ascii"))
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def summarize(values) -> dict:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "p10": float(np.quantile(x, 0.10)),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.90)),
        "max": float(x.max()),
    }


def grad_l2(grads) -> float:
    total = 0.0
    found = False
    for grad in grads:
        if grad is None:
            continue
        found = True
        if not torch.isfinite(grad).all().item():
            return float("inf")
        total += float(torch.sum(grad.detach().double() ** 2).item())
    return float(total ** 0.5) if found else 0.0


def main() -> None:
    print("=" * 88)
    print("CCAC V3-D COST-CRITIC AGGREGATION ABLATION (READ ONLY)")
    print("=" * 88)

    if OUT_PATH.exists():
        raise SystemExit(f"Refusing to overwrite existing report: {OUT_PATH}")

    for path in (DATA_PATH, PROTOCOL_PATH, ARTIFACT_PATH):
        if not path.is_file():
            raise SystemExit(f"Required file missing: {path}")

    data_hash = file_sha256(DATA_PATH)
    protocol_hash = file_sha256(PROTOCOL_PATH)
    artifact_hash = file_sha256(ARTIFACT_PATH)

    if data_hash != EXPECTED_DATASET_SHA256:
        raise SystemExit("Dataset SHA256 mismatch.")
    if protocol_hash != EXPECTED_PROTOCOL_SHA256:
        raise SystemExit("Protocol SHA256 mismatch.")
    if artifact_hash != EXPECTED_ARTIFACT_SHA256:
        raise SystemExit("Generator/classifier artifact SHA256 mismatch.")

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)

    ds = load_ccac_dataset(DATA_PATH)
    if ds.n_transitions != 73728 or ds.obs_dim != 10 or ds.action_dim != 6:
        raise SystemExit("Unexpected dataset dimensions/count.")
    if int(np.asarray(ds.done).sum()) != 256:
        raise SystemExit("Unexpected episode/done count.")

    state_min = ds.observations.min(axis=0).astype(np.float32)
    state_max = ds.observations.max(axis=0).astype(np.float32)

    CCAC = load_reference_ccac(ROOT / "references/shiftsafe_v1/CCAC/OSRL")
    model = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,
        state_min=state_min,
        state_max=state_max,
        a_hidden_sizes=[256, 256],
        c_hidden_sizes=[256, 256],
        vae_hidden_sizes=512,
        vae_latent_sizes=64,
        cost_conditioned=True,
        gamma=0.99,
        tau=0.005,
        beta=0.5,
        num_q=4,
        num_qc=4,
        ood_threshold=OOD_THRESHOLD,
        max_lag=MAX_LAG,
        episode_len=288,
        device="cpu",
    )
    model = adapt_ccac_signed_reward(model)
    model = adapt_ccac_separate_cost_gamma(model, gamma_c=1.0)
    model.eval()

    artifact = torch.load(
        ARTIFACT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    if artifact.get("source_checkpoint_sha256") != EXPECTED_SOURCE_CHECKPOINT_SHA256:
        raise SystemExit("Source checkpoint provenance mismatch.")
    if artifact.get("dataset_sha256") != EXPECTED_DATASET_SHA256:
        raise SystemExit("Artifact dataset provenance mismatch.")
    if artifact.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
        raise SystemExit("Artifact protocol provenance mismatch.")

    state = artifact.get("state_dict")
    if not isinstance(state, dict):
        raise SystemExit("Missing artifact state_dict.")
    state_hash = tensor_state_sha256(state)
    if state_hash != EXPECTED_STATE_DICT_SHA256:
        raise SystemExit("Extracted state_dict SHA256 mismatch.")
    if artifact.get("state_dict_sha256") != state_hash:
        raise SystemExit("Artifact manifest SHA256 mismatch.")

    cvae_state = {
        k.removeprefix("cvae."): v
        for k, v in state.items()
        if k.startswith("cvae.")
    }
    classifier_state = {
        k.removeprefix("classifier."): v
        for k, v in state.items()
        if k.startswith("classifier.")
    }
    model.cvae.load_state_dict(cvae_state, strict=True)
    model.classifier.load_state_dict(classifier_state, strict=True)

    for module in (model.cvae, model.classifier):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    model.cost_critic.eval()
    for parameter in model.cost_critic.parameters():
        parameter.requires_grad_(True)

    obs_all = torch.as_tensor(ds.observations, dtype=torch.float32)
    kappa_all = torch.as_tensor(
        ds.cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )

    named_cost_params = list(model.cost_critic.named_parameters())
    head_param_groups = []
    for head_idx in range(NUM_HEADS):
        params = tuple(
            parameter
            for name, parameter in named_cost_params
            if name.startswith(f"q_nets.{head_idx}.")
        )
        if not params:
            raise SystemExit(
                f"Could not find cost critic parameters for q_nets.{head_idx}"
            )
        head_param_groups.append(params)

    all_head_params = tuple(
        parameter
        for group in head_param_groups
        for parameter in group
    )

    variants = ("min", "mean", "max", "mean_plus_1std")
    q_values = {name: [] for name in variants}
    grad_norms = {name: [[] for _ in range(NUM_HEADS)] for name in variants}
    min_winner_counts = np.zeros(NUM_HEADS, dtype=np.int64)
    max_winner_counts = np.zeros(NUM_HEADS, dtype=np.int64)
    batch_ood_counts = []
    total_generated = 0
    total_ood = 0
    lambda_values = []

    for batch_no in range(NUM_BATCHES):
        idx_np = rng.choice(
            ds.n_transitions,
            size=BATCH_SIZE,
            replace=True,
        )
        idx = torch.as_tensor(idx_np, dtype=torch.long)
        obs = obs_all[idx]
        kappa = kappa_all[idx]
        kappa_col = kappa[:, None]

        noise = torch.randn(BATCH_SIZE, model.cvae.latent_dim)
        noise.clamp_(-1.0, 1.0)

        with torch.no_grad():
            generated_sa = model.cvae.decode(obs, kappa_col, noise)
            generated_sac = torch.cat([generated_sa, kappa_col], dim=1)
            classifier_scores = model.classifier.forward(generated_sac)
            mask = classifier_scores > OOD_THRESHOLD

        count = int(mask.sum().item())
        batch_ood_counts.append(count)
        total_generated += BATCH_SIZE
        total_ood += count
        if count == 0:
            continue

        ood_sa = generated_sa[mask]
        ood_kappa = kappa[mask]
        ood_state = ood_sa[:, : model.state_dim]
        ood_action = ood_sa[:, model.state_dim :]
        ood_sc = torch.cat([ood_state, ood_kappa[:, None]], dim=1)

        # Online cost-critic heads, preserving the reference model's
        # softplus outputs. No optimizer step is performed.
        q_list = model.cost_critic.forward(ood_sc, ood_action)
        q_heads = torch.stack(q_list, dim=0)  # [heads, OOD samples]

        # Use detached tensors only to record which heads win. The
        # aggregation values themselves must retain the autograd graph.
        min_idx = torch.argmin(q_heads.detach(), dim=0)
        max_idx = torch.argmax(q_heads.detach(), dim=0)
        min_winner_counts += np.bincount(
            min_idx.cpu().numpy(), minlength=NUM_HEADS
        )
        max_winner_counts += np.bincount(
            max_idx.cpu().numpy(), minlength=NUM_HEADS
        )

        min_q = torch.min(q_heads, dim=0).values
        max_value = torch.max(q_heads, dim=0).values

        mean_q = q_heads.mean(dim=0)
        std_q = q_heads.std(dim=0, unbiased=False)
        aggregates = {
            "min": min_q,
            "mean": mean_q,
            "max": max_value,
            "mean_plus_1std": mean_q + UCB_BETA * std_q,
        }

        # Match CCAC's detached dual multiplier in the cost-critic penalty.
        with torch.no_grad():
            log_lambda = model.qc_lag.forward(
                ood_kappa[:, None]
            ).squeeze()
            log_lambda = log_lambda.clamp(min=-20.0, max=MAX_LAG)
            lambda_detached = log_lambda.exp()
        if lambda_detached.ndim == 0:
            lambda_detached = lambda_detached.expand_as(ood_kappa)
        lambda_values.append(lambda_detached.cpu().numpy().reshape(-1))

        for name, aggregate in aggregates.items():
            q_values[name].append(aggregate.detach().cpu().numpy().reshape(-1))
            penalty = -(
                lambda_detached * (aggregate - ood_kappa)
            ).mean()

            grads = torch.autograd.grad(
                penalty,
                all_head_params,
                retain_graph=True,
                allow_unused=True,
            )

            offset = 0
            for head_idx, group in enumerate(head_param_groups):
                group_grads = grads[offset : offset + len(group)]
                grad_norms[name][head_idx].append(grad_l2(group_grads))
                offset += len(group)

        if (batch_no + 1) % 8 == 0:
            print(
                f"processed batches: {batch_no + 1}/{NUM_BATCHES}; "
                f"OOD samples so far: {total_ood}"
            )

    if total_ood == 0:
        raise SystemExit("No OOD samples were generated; audit is inconclusive.")

    report = {
        "audit": "CCAC V3-D cost-critic aggregation ablation",
        "read_only": True,
        "optimizer_constructed": False,
        "optimizer_step_performed": False,
        "dataset_sha256": data_hash,
        "protocol_sha256": protocol_hash,
        "artifact_sha256": artifact_hash,
        "state_dict_sha256": state_hash,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_batches": NUM_BATCHES,
        "total_generated": total_generated,
        "total_ood": total_ood,
        "ood_fraction": total_ood / total_generated,
        "batches_with_ood": int(sum(x > 0 for x in batch_ood_counts)),
        "min_head_winner_fraction": (
            min_winner_counts / max(1, min_winner_counts.sum())
        ).tolist(),
        "max_head_winner_fraction": (
            max_winner_counts / max(1, max_winner_counts.sum())
        ).tolist(),
        "lambda_summary": summarize(
            np.concatenate(lambda_values) if lambda_values else []
        ),
        "aggregations": {},
    }

    for name in variants:
        q_all = np.concatenate(q_values[name]) if q_values[name] else np.array([])
        per_head = []
        for head_idx in range(NUM_HEADS):
            per_head.append({
                "head": head_idx,
                "gradient_l2_per_ood_batch": summarize(
                    grad_norms[name][head_idx]
                ),
                "nonzero_gradient_batches": int(
                    sum(value > 1e-12 for value in grad_norms[name][head_idx])
                ),
            })
        report["aggregations"][name] = {
            "q_ood_summary": summarize(q_all),
            "gradient_by_head": per_head,
        }

    OUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    report_hash = file_sha256(OUT_PATH)

    print("=" * 88)
    print("MIN-HEAD WINNER FRACTION:", report["min_head_winner_fraction"])
    print("MAX-HEAD WINNER FRACTION:", report["max_head_winner_fraction"])
    print("OOD FRACTION:", report["ood_fraction"])
    for name in variants:
        print(f"\n{name}:")
        print("  OOD Q:", report["aggregations"][name]["q_ood_summary"])
        print("  per-head gradient diagnostics:")
        for item in report["aggregations"][name]["gradient_by_head"]:
            print(
                f"    head {item['head']}: "
                f"grad={item['gradient_l2_per_ood_batch']}; "
                f"nonzero_batches={item['nonzero_gradient_batches']}/{NUM_BATCHES}"
            )

    print("\nREPORT:", OUT_PATH)
    print("REPORT SHA256:", report_hash)
    print("READ-ONLY AGGREGATION ABLATION COMPLETE")


if __name__ == "__main__":
    main()
