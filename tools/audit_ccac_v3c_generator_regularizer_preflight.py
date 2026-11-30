#!/usr/bin/env python3
"""
Read-only V3-C preflight for the exported CCAC CVAE/classifier.

Purpose:
1. Verify dataset, protocol, and exported artifact hashes.
2. Strict-load the extracted CVAE/classifier into a freshly initialized
   V3-A-compatible CCAC model.
3. Freeze CVAE/classifier and measure generated OOD fractions.
4. Measure whether the original CCAC OOD cost penalty has finite,
   non-zero gradients on the current fresh cost critic and qc_lag.
5. Do not perform optimizer steps or modify any existing checkpoint.

This is a PRE-FLIGHT only. It is not a training run and does not establish
that the algorithm is stable.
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
    ROOT
    / "results/ccac_hvac_v3a/generator_classifier_pretrained_v1.pt"
)
OUT_PATH = ROOT / "results/ccac_v3c_generator_regularizer_preflight_v1.json"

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


def finite_tensor(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def describe(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {"n": 0}
    q = np.quantile(values, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(q[0]),
        "p01": float(q[1]),
        "p05": float(q[2]),
        "p25": float(q[3]),
        "median": float(q[4]),
        "p75": float(q[5]),
        "p95": float(q[6]),
        "p99": float(q[7]),
        "max": float(q[8]),
    }


def grad_norm(grads) -> float:
    total = 0.0
    for grad in grads:
        if grad is None:
            continue
        if not torch.isfinite(grad).all().item():
            return float("inf")
        total += float(torch.sum(grad.detach().double() ** 2).item())
    return float(total ** 0.5)


def main() -> None:
    print("=" * 88)
    print("CCAC V3-C FROZEN GENERATOR / OOD REGULARIZER PREFLIGHT")
    print("=" * 88)

    if OUT_PATH.exists():
        raise SystemExit(
            f"Refusing to overwrite existing report: {OUT_PATH}"
        )

    for path in (DATA_PATH, PROTOCOL_PATH, ARTIFACT_PATH):
        if not path.is_file():
            raise SystemExit(f"Required file missing: {path}")

    dataset_hash = file_sha256(DATA_PATH)
    protocol_hash = file_sha256(PROTOCOL_PATH)
    artifact_hash = file_sha256(ARTIFACT_PATH)

    if dataset_hash != EXPECTED_DATASET_SHA256:
        raise SystemExit("Dataset SHA256 mismatch.")
    if protocol_hash != EXPECTED_PROTOCOL_SHA256:
        raise SystemExit("V3-A protocol SHA256 mismatch.")
    if artifact_hash != EXPECTED_ARTIFACT_SHA256:
        raise SystemExit("Generator/classifier artifact SHA256 mismatch.")

    torch.set_num_threads(4)
    np_rng = np.random.RandomState(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cpu")

    ds = load_ccac_dataset(DATA_PATH)

    if ds.n_transitions != 73728:
        raise SystemExit(f"Unexpected transition count: {ds.n_transitions}")
    if ds.obs_dim != 10 or ds.action_dim != 6:
        raise SystemExit(
            f"Unexpected dimensions: obs={ds.obs_dim}, action={ds.action_dim}"
        )
    if int(np.asarray(ds.done).sum()) != 256:
        raise SystemExit("Unexpected done/episode count.")

    state_min = ds.observations.min(axis=0).astype(np.float32)
    state_max = ds.observations.max(axis=0).astype(np.float32)

    reference_root = (
        ROOT / "references/shiftsafe_v1/CCAC/OSRL"
    )
    CCAC = load_reference_ccac(reference_root)

    # Match the V3-A architecture before loading generator/classifier.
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
        device=str(device),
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
        raise SystemExit("Artifact source-checkpoint provenance mismatch.")
    if artifact.get("dataset_sha256") != EXPECTED_DATASET_SHA256:
        raise SystemExit("Artifact dataset provenance mismatch.")
    if artifact.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
        raise SystemExit("Artifact protocol provenance mismatch.")

    state = artifact.get("state_dict")
    if not isinstance(state, dict):
        raise SystemExit("Artifact state_dict missing.")

    state_hash = tensor_state_sha256(state)
    if state_hash != EXPECTED_STATE_DICT_SHA256:
        raise SystemExit("Extracted state_dict SHA256 mismatch.")
    if artifact.get("state_dict_sha256") != state_hash:
        raise SystemExit("Artifact manifest state_dict hash mismatch.")

    cvae_state = {
        key.removeprefix("cvae."): value
        for key, value in state.items()
        if key.startswith("cvae.")
    }
    classifier_state = {
        key.removeprefix("classifier."): value
        for key, value in state.items()
        if key.startswith("classifier.")
    }

    # strict=True is essential: no missing or unexpected parameter keys.
    model.cvae.load_state_dict(cvae_state, strict=True)
    model.classifier.load_state_dict(classifier_state, strict=True)

    for module in (model.cvae, model.classifier):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    # Freeze critic/actor weights too: this script only measures gradients.
    # Gradients are obtained with autograd.grad; no optimizer is constructed
    # and no parameter update is performed.
    for module in (
        model.actor,
        model.critic,
        model.cost_critic,
        model.actor_lag,
        model.qc_lag,
        model.critic_old,
        model.cost_critic_old,
        model.actor_old,
    ):
        module.eval()

    obs_all = torch.as_tensor(ds.observations, dtype=torch.float32)
    act_all = torch.as_tensor(ds.actions, dtype=torch.float32)
    kappa_all = torch.as_tensor(
        ds.cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )

    generated_scores = []
    behavior_scores = []
    generated_ood = []
    generated_kappas = []
    batch_fractions = []
    behavior_q_values = []
    ood_q_values = []
    ood_raw_logits = []
    ood_lambda_values = []
    winner_counts = np.zeros(4, dtype=np.int64)

    representative_penalty = None
    representative_dual = None
    representative_cost_grad = None
    representative_dual_grad = None
    representative_head_grad_norms = None
    representative_ood_count = 0

    with torch.no_grad():
        behavior_score_batches = []

    for batch_no in range(NUM_BATCHES):
        idx_np = np_rng.choice(
            ds.n_transitions,
            size=BATCH_SIZE,
            replace=True,
        )
        idx = torch.as_tensor(idx_np, dtype=torch.long)

        obs = obs_all[idx]
        act = act_all[idx]
        kappa = kappa_all[idx]
        kappa_col = kappa[:, None]

        # Exact reference random-latent path: N(0, I), then clamp to [-1, 1].
        noise = torch.randn(BATCH_SIZE, model.cvae.latent_dim)
        noise.clamp_(-1.0, 1.0)

        with torch.no_grad():
            generated_sa = model.cvae.decode(
                obs,
                kappa_col,
                noise,
            )
            generated_sac = torch.cat(
                [generated_sa, kappa_col],
                dim=1,
            )
            generated_score = model.classifier.forward(generated_sac)

            behavior_sac = torch.cat([obs, act, kappa_col], dim=1)
            behavior_score = model.classifier.forward(behavior_sac)

        if not finite_tensor(generated_sa):
            raise SystemExit("Non-finite CVAE generated samples.")
        if not finite_tensor(generated_score):
            raise SystemExit("Non-finite classifier scores.")
        if not finite_tensor(behavior_score):
            raise SystemExit("Non-finite behavior classifier scores.")

        mask = generated_score > OOD_THRESHOLD
        generated_scores.append(generated_score.cpu().numpy())
        behavior_scores.append(behavior_score.cpu().numpy())
        generated_ood.append(mask.cpu().numpy())
        generated_kappas.append(kappa.cpu().numpy())
        batch_fractions.append(float(mask.float().mean().item()))

        sc = torch.cat([obs, kappa_col], dim=1)
        with torch.no_grad():
            behavior_q, _ = model.cost_critic.predict(sc, act)
            behavior_q_values.append(behavior_q.cpu().numpy())

        if batch_no == 0 and bool(mask.any().item()):
            ood_sa = generated_sa[mask]
            ood_kappa = kappa[mask]
            ood_state = ood_sa[:, : model.state_dim]
            ood_action = ood_sa[:, model.state_dim :]
            ood_sc = torch.cat([ood_state, ood_kappa[:, None]], dim=1)

            # Match reference implementation: cost critic's min ensemble
            # prediction is regularized against the per-sample budget kappa.
            qc_ood, qc_heads_list = model.cost_critic.predict(
                ood_sc,
                ood_action,
            )
            qc_heads = torch.stack(qc_heads_list, dim=0)

            data = torch.cat([ood_sc, ood_action], dim=1)
            raw_heads = torch.stack(
                [q(data).squeeze(-1) for q in model.cost_critic.q_nets],
                dim=0,
            )

            winner = torch.argmin(qc_heads.detach(), dim=0)
            winner_counts += np.bincount(
                winner.cpu().numpy(),
                minlength=4,
            )

            ood_q_values.append(qc_ood.detach().cpu().numpy())
            ood_raw_logits.append(raw_heads.detach().cpu().numpy())

            log_lambda = model.qc_lag(ood_kappa[:, None]).squeeze()
            log_lambda = log_lambda.clamp(min=-20.0, max=MAX_LAG)
            lambdas = log_lambda.exp()
            ood_lambda_values.append(lambdas.detach().cpu().numpy())

            # Cost-critic primal gradient, with lambda detached exactly as
            # in the reference code. No optimizer step is taken.
            penalty = -(
                lambdas.detach() * (qc_ood - ood_kappa)
            ).mean()

            cost_params = tuple(model.cost_critic.parameters())
            cost_grads = torch.autograd.grad(
                penalty,
                cost_params,
                allow_unused=True,
                retain_graph=True,
            )
            representative_penalty = float(penalty.detach().item())
            representative_cost_grad = grad_norm(cost_grads)

            named_cost_params = list(model.cost_critic.named_parameters())
            per_head = []
            for head_idx in range(4):
                head_params = tuple(
                    parameter
                    for name, parameter in named_cost_params
                    if name.startswith(f"q_nets.{head_idx}.")
                )
                head_grads = torch.autograd.grad(
                    penalty,
                    head_params,
                    allow_unused=True,
                    retain_graph=True,
                )
                per_head.append(grad_norm(head_grads))
            representative_head_grad_norms = per_head

            # Lagrange-dual gradient, with Qc detached exactly as in
            # the reference code. Again, no optimizer step is taken.
            dual_loss = (
                lambdas * (qc_ood.detach() - ood_kappa)
            ).mean()
            for parameter in model.qc_lag.parameters():
                dual_loss = dual_loss + 0.01 * torch.norm(parameter) ** 2

            dual_grads = torch.autograd.grad(
                dual_loss,
                tuple(model.qc_lag.parameters()),
                allow_unused=True,
            )
            representative_dual = float(dual_loss.detach().item())
            representative_dual_grad = grad_norm(dual_grads)
            representative_ood_count = int(mask.sum().item())

    scores = np.concatenate(generated_scores)
    behavior_score_values = np.concatenate(behavior_scores)
    masks = np.concatenate(generated_ood).astype(bool)
    kappas = np.concatenate(generated_kappas)
    behavior_q = np.concatenate(behavior_q_values)

    positive = kappas > 1e-12
    positive_kappa = kappas[positive]

    by_kappa = {
        "zero_kappa": {
            "n": int((~positive).sum()),
            "ood_fraction": (
                float(masks[~positive].mean())
                if (~positive).any() else None
            ),
        },
        "positive_kappa": {
            "n": int(positive.sum()),
            "ood_fraction": (
                float(masks[positive].mean())
                if positive.any() else None
            ),
        },
    }

    if positive_kappa.size:
        q25, q50, q75 = np.quantile(
            positive_kappa,
            [0.25, 0.50, 0.75],
        )
        bins = [
            ("positive_p0_p25", positive & (kappas <= q25)),
            ("positive_p25_p50", positive & (kappas > q25) & (kappas <= q50)),
            ("positive_p50_p75", positive & (kappas > q50) & (kappas <= q75)),
            ("positive_p75_p100", positive & (kappas > q75)),
        ]
        for name, bin_mask in bins:
            by_kappa[name] = {
                "n": int(bin_mask.sum()),
                "ood_fraction": (
                    float(masks[bin_mask].mean())
                    if bin_mask.any() else None
                ),
            }

    raw_all = (
        np.concatenate(ood_raw_logits, axis=1)
        if ood_raw_logits else np.empty((4, 0))
    )
    q_ood_all = (
        np.concatenate(ood_q_values)
        if ood_q_values else np.empty((0,))
    )
    lambda_all = (
        np.concatenate(ood_lambda_values)
        if ood_lambda_values else np.empty((0,))
    )

    report = {
        "version": "ccac_v3c_generator_regularizer_preflight_v1",
        "status": "COMPLETE",
        "training_performed": False,
        "optimizer_steps": 0,
        "existing_checkpoints_modified": False,
        "dataset_loaded": True,
        "device": "cpu",
        "seed": SEED,
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "dataset_sha256": dataset_hash,
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": protocol_hash,
        "generator_classifier_artifact": str(
            ARTIFACT_PATH.relative_to(ROOT)
        ),
        "artifact_sha256": artifact_hash,
        "source_checkpoint_sha256": EXPECTED_SOURCE_CHECKPOINT_SHA256,
        "state_dict_sha256": state_hash,
        "strict_load": True,
        "cvae_tensors": len(cvae_state),
        "classifier_tensors": len(classifier_state),
        "generator_classifier_frozen": True,
        "generator_provenance": (
            "post-joint V3-A endpoint; not the exact warmup-end snapshot"
        ),
        "sampling": {
            "batch_size": BATCH_SIZE,
            "num_batches": NUM_BATCHES,
            "generated_samples": int(scores.size),
            "latent_noise": "torch.randn then clamp to [-1, 1]",
            "ood_threshold": OOD_THRESHOLD,
        },
        "kappa_scaled": describe(kappas),
        "generated_classifier_scores": describe(scores),
        "behavior_action_classifier_scores": describe(
            behavior_score_values
        ),
        "generated_ood_fraction": float(masks.mean()),
        "generated_ood_count": int(masks.sum()),
        "generated_ood_fraction_by_kappa": by_kappa,
        "batch_ood_fraction": {
            "min": float(np.min(batch_fractions)),
            "median": float(np.median(batch_fractions)),
            "mean": float(np.mean(batch_fractions)),
            "max": float(np.max(batch_fractions)),
        },
        "fresh_random_cost_critic_behavior_q": describe(behavior_q),
        "fresh_random_cost_critic_ood_q": describe(q_ood_all),
        "fresh_random_cost_critic_ood_raw_logits_by_head": [
            describe(raw_all[i]) for i in range(4)
        ],
        "fresh_random_cost_critic_ood_raw_fraction_below_minus_20": [
            float((raw_all[i] < -20.0).mean())
            if raw_all.shape[1] else None
            for i in range(4)
        ],
        "fresh_random_cost_critic_min_head_winner_fraction": (
            (winner_counts / winner_counts.sum()).tolist()
            if winner_counts.sum() else None
        ),
        "initial_qc_lag_lambda_on_generated_ood": describe(lambda_all),
        "representative_batch_ood_count": representative_ood_count,
        "representative_cost_penalty_loss": representative_penalty,
        "representative_cost_critic_penalty_gradient_l2": (
            representative_cost_grad
        ),
        "representative_cost_critic_penalty_gradient_l2_by_head": (
            representative_head_grad_norms
        ),
        "representative_qc_lag_dual_loss": representative_dual,
        "representative_qc_lag_dual_gradient_l2": (
            representative_dual_grad
        ),
        "interpretation_guard": (
            "This preflight tests artifact compatibility, generated OOD "
            "sample availability, and local gradient flow only. It does "
            "not establish critic learning, policy stability, safety, or "
            "HVAC performance."
        ),
    }

    OUT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("dataset SHA256:", dataset_hash)
    print("protocol SHA256:", protocol_hash)
    print("artifact SHA256:", artifact_hash)
    print("strict CVAE/classifier load: PASS")
    print("CVAE tensors:", len(cvae_state))
    print("classifier tensors:", len(classifier_state))
    print("generated samples:", int(scores.size))
    print("generated OOD fraction:", float(masks.mean()))
    print("OOD fraction by kappa:", json.dumps(by_kappa, sort_keys=True))
    print("batch OOD fraction min/median/max:",
          min(batch_fractions),
          float(np.median(batch_fractions)),
          max(batch_fractions))
    print("representative OOD count:", representative_ood_count)
    print("cost penalty gradient L2:", representative_cost_grad)
    print("cost penalty gradient L2 by head:",
          representative_head_grad_norms)
    print("qc_lag dual gradient L2:", representative_dual_grad)
    print("report:", OUT_PATH)
    print("report SHA256:", file_sha256(OUT_PATH))
    print("READ-ONLY PREFLIGHT COMPLETE")


if __name__ == "__main__":
    main()
