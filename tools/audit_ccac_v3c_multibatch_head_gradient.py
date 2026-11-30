#!/usr/bin/env python3
"""
Read-only multi-batch follow-up to the V3-C generator/regularizer preflight.

It repeats the same deterministic model initialization, dataset sampling,
CVAE/classifier loading, and first 32 sampled batches, but aggregates
minimum-head winners and per-head cost-regularizer gradients over ALL batches.

No optimizer is constructed or stepped. No checkpoint is modified.
A new JSON report is created; existing reports are never overwritten.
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
OUT_PATH = ROOT / "results/ccac_v3c_multibatch_head_gradient_audit_v1.json"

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


def summarize(values) -> dict:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "median": float(np.median(x)),
        "max": float(x.max()),
    }


def main() -> None:
    print("=" * 88)
    print("CCAC V3-C MULTI-BATCH MIN-HEAD / GRADIENT AUDIT")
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

    obs_all = torch.as_tensor(ds.observations, dtype=torch.float32)
    act_all = torch.as_tensor(ds.actions, dtype=torch.float32)
    kappa_all = torch.as_tensor(
        ds.cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )

    winner_counts = np.zeros(NUM_HEADS, dtype=np.int64)
    head_grad_norms = [[] for _ in range(NUM_HEADS)]
    raw_logit_values = [[] for _ in range(NUM_HEADS)]
    positive_q_values = [[] for _ in range(NUM_HEADS)]
    batch_ood_counts = []
    batch_ood_fractions = []
    batch_winner_fractions = []
    batch_cost_grad_norms = []
    batch_dual_grad_norms = []
    dual_losses = []
    penalty_losses = []
    lambda_values = []
    all_ood_kappa = []
    no_ood_batches = 0
    total_generated = 0
    total_ood = 0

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

    for batch_no in range(NUM_BATCHES):
        idx_np = rng.choice(
            ds.n_transitions,
            size=BATCH_SIZE,
            replace=True,
        )
        idx = torch.as_tensor(idx_np, dtype=torch.long)
        obs = obs_all[idx]
        act = act_all[idx]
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
        total_generated += BATCH_SIZE
        total_ood += count
        batch_ood_counts.append(count)
        batch_ood_fractions.append(count / BATCH_SIZE)

        if count == 0:
            no_ood_batches += 1
            batch_winner_fractions.append([0.0] * NUM_HEADS)
            continue

        ood_sa = generated_sa[mask]
        ood_kappa = kappa[mask]
        ood_state = ood_sa[:, : model.state_dim]
        ood_action = ood_sa[:, model.state_dim :]
        ood_sc = torch.cat([ood_state, ood_kappa[:, None]], dim=1)
        critic_input = torch.cat([ood_sc, ood_action], dim=1)

        qc_min, qc_head_list = model.cost_critic.predict(
            ood_sc,
            ood_action,
        )
        qc_heads = torch.stack(qc_head_list, dim=0)
        if qc_heads.shape[0] != NUM_HEADS:
            raise SystemExit(
                f"Expected {NUM_HEADS} cost heads, got {qc_heads.shape[0]}"
            )

        winners = torch.argmin(qc_heads.detach(), dim=0).reshape(-1)
        counts = np.bincount(
            winners.cpu().numpy(),
            minlength=NUM_HEADS,
        )
        winner_counts += counts
        batch_winner_fractions.append(
            (counts / max(1, counts.sum())).tolist()
        )

        raw_heads = torch.stack(
            [
                q(critic_input).squeeze(-1)
                for q in model.cost_critic.q_nets
            ],
            dim=0,
        )

        for head_idx in range(NUM_HEADS):
            raw_logit_values[head_idx].append(
                raw_heads[head_idx].detach().cpu().numpy().reshape(-1)
            )
            positive_q_values[head_idx].append(
                qc_heads[head_idx].detach().cpu().numpy().reshape(-1)
            )

        log_lambda = model.qc_lag(ood_kappa[:, None]).squeeze()
        log_lambda = log_lambda.clamp(min=-20.0, max=MAX_LAG)
        lambdas = log_lambda.exp()
        lambda_values.append(lambdas.detach().cpu().numpy().reshape(-1))
        all_ood_kappa.append(ood_kappa.detach().cpu().numpy().reshape(-1))

        # Original CCAC primal cost-critic OOD regularizer.
        penalty = -(
            lambdas.detach() * (qc_min - ood_kappa)
        ).mean()

        # Original CCAC dual update objective, evaluated without stepping.
        dual_loss = (
            lambdas * (qc_min.detach() - ood_kappa)
        ).mean()
        for parameter in model.qc_lag.parameters():
            dual_loss = dual_loss + 0.01 * torch.norm(parameter) ** 2

        dual_grads = torch.autograd.grad(
            dual_loss,
            tuple(model.qc_lag.parameters()),
            allow_unused=True,
            retain_graph=True,
        )
        batch_dual_grad_norms.append(grad_l2(dual_grads))
        dual_losses.append(float(dual_loss.detach().item()))

        per_batch_head_norms = []
        for head_idx, params in enumerate(head_param_groups):
            grads = torch.autograd.grad(
                penalty,
                params,
                allow_unused=True,
                retain_graph=(head_idx < NUM_HEADS - 1),
            )
            norm = grad_l2(grads)
            head_grad_norms[head_idx].append(norm)
            per_batch_head_norms.append(norm)

        batch_cost_grad_norms.append(
            float(np.sqrt(np.sum(np.square(per_batch_head_norms))))
        )
        penalty_losses.append(float(penalty.detach().item()))

    winner_total = int(winner_counts.sum())
    winner_fraction = (
        (winner_counts / winner_total).tolist()
        if winner_total else [None] * NUM_HEADS
    )

    head_report = []
    for head_idx in range(NUM_HEADS):
        raw = (
            np.concatenate(raw_logit_values[head_idx])
            if raw_logit_values[head_idx] else np.array([])
        )
        qvals = (
            np.concatenate(positive_q_values[head_idx])
            if positive_q_values[head_idx] else np.array([])
        )
        grads = np.asarray(head_grad_norms[head_idx], dtype=np.float64)
        head_report.append({
            "head": head_idx,
            "winner_count": int(winner_counts[head_idx]),
            "winner_fraction": winner_fraction[head_idx],
            "raw_logit": summarize(raw),
            "positive_q": summarize(qvals),
            "gradient_l2_per_ood_batch": summarize(grads),
            "nonzero_gradient_batches": int((grads > 1e-12).sum()),
            "gradient_batch_count": int(grads.size),
        })

    kappa_values = (
        np.concatenate(all_ood_kappa)
        if all_ood_kappa else np.array([])
    )
    lambda_values_all = (
        np.concatenate(lambda_values)
        if lambda_values else np.array([])
    )

    report = {
        "version": "ccac_v3c_multibatch_head_gradient_audit_v1",
        "status": "COMPLETE",
        "read_only": True,
        "training_performed": False,
        "optimizer_steps": 0,
        "existing_checkpoints_modified": False,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_batches": NUM_BATCHES,
        "dataset_sha256": data_hash,
        "protocol_sha256": protocol_hash,
        "artifact_sha256": artifact_hash,
        "state_dict_sha256": state_hash,
        "strict_cvae_classifier_load": True,
        "cvae_tensors": len(cvae_state),
        "classifier_tensors": len(classifier_state),
        "generated_samples": total_generated,
        "generated_ood_samples": total_ood,
        "generated_ood_fraction": (
            total_ood / total_generated if total_generated else None
        ),
        "ood_batches": NUM_BATCHES - no_ood_batches,
        "batches_without_ood_samples": no_ood_batches,
        "ood_count_per_batch": summarize(batch_ood_counts),
        "ood_fraction_per_batch": summarize(batch_ood_fractions),
        "total_ood_min_head_winner_count": winner_total,
        "min_head_winner_fraction_all_batches": winner_fraction,
        "head_diagnostics": head_report,
        "primal_cost_penalty_loss_per_ood_batch": summarize(penalty_losses),
        "total_cost_penalty_gradient_l2_per_ood_batch": summarize(
            batch_cost_grad_norms
        ),
        "qc_lag_dual_loss_per_ood_batch": summarize(dual_losses),
        "qc_lag_dual_gradient_l2_per_ood_batch": summarize(
            batch_dual_grad_norms
        ),
        "ood_kappa": summarize(kappa_values),
        "qc_lag_lambda_on_ood": summarize(lambda_values_all),
        "batch_min_head_winner_fractions": batch_winner_fractions,
        "interpretation": (
            "This measures min-head selection and local gradient flow over "
            "32 deterministic batches on a freshly initialized cost critic. "
            "It does not measure trained-critic stability or policy safety."
        ),
    }

    OUT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("dataset SHA256:", data_hash)
    print("protocol SHA256:", protocol_hash)
    print("artifact SHA256:", artifact_hash)
    print("generated samples:", total_generated)
    print("generated OOD samples:", total_ood)
    print("generated OOD fraction:", total_ood / total_generated)
    print("OOD batches:", NUM_BATCHES - no_ood_batches)
    print("batches without OOD:", no_ood_batches)
    print("min-head winner fraction [0..3]:", winner_fraction)
    for row in head_report:
        print(
            f"head {row['head']}: winners={row['winner_count']} "
            f"winner_fraction={row['winner_fraction']} "
            f"nonzero_grad_batches={row['nonzero_gradient_batches']}/"
            f"{row['gradient_batch_count']} "
            f"grad_l2={row['gradient_l2_per_ood_batch']}"
        )
    print("cost penalty grad L2 per OOD batch:",
          summarize(batch_cost_grad_norms))
    print("qc_lag dual grad L2 per OOD batch:",
          summarize(batch_dual_grad_norms))
    print("report:", OUT_PATH)
    print("report SHA256:", file_sha256(OUT_PATH))
    print("READ-ONLY MULTI-BATCH AUDIT COMPLETE")


if __name__ == "__main__":
    main()
