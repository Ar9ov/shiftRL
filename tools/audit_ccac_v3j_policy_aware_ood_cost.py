#!/usr/bin/env python3
"""
CCAC-HVAC V3-J: policy-aware OOD cost-regularization audit.

Builds directly on V3-I.

Fixed choices from prior diagnostics:
- actor frozen
- frozen exported CVAE/classifier
- cost_scale = 1/288
- gamma_c = 1
- generated-OOD aggregation = mean across all 4 cost heads
- generated-OOD weight = 4 (the only V3-I branch that stayed finite
  and near the initial cost scale through 100 updates)

Research question:
Can directly regularizing cost estimates on ACTUAL policy actions that the
classifier marks OOD raise the policy's conservative cost estimate without
simply inflating behavior-action costs?

Branches:
1) generated_only       : Bellman + 4 * generated-OOD penalty
2) plus_policy_x1       : above + 1 * policy-OOD penalty
3) plus_policy_x4       : above + 4 * policy-OOD penalty

The actor is never updated. Reward critic, CVAE, classifier, and dual
networks are not updated. This is a 100-step cost-critic mechanism audit,
not a final RL run.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma, cost_bellman_backup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/offline_v1/high.npz"
PROTOCOL = ROOT / "results/ccac_hvac_v3a_protocol.json"
GEN = ROOT / "results/ccac_hvac_v3a/generator_classifier_pretrained_v1.pt"

OUT = ROOT / "results/ccac_v3j_policy_aware_ood_cost_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"

EXPECTED_DATA = "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
EXPECTED_PROTOCOL = "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
EXPECTED_GEN = "2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9"
EXPECTED_GEN_STATE = "679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed"

SEED = 0
BATCH = 512
STEPS = 100
AUDIT_N = 4096
LOG_STEPS = {0, 1, 5, 10, 25, 50, 100}

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0
GAMMA_R = 0.99
GAMMA_C = 1.0
TAU = 0.005
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
VAE_LR = 1e-3
OOD_THRESHOLD = 0.5
MAX_LAG = 5.0
NUM_Q = 4
NUM_QC = 4

GENERATED_OOD_WEIGHT = 4.0
BRANCHES = (
    ("generated_only", 0.0),
    ("plus_policy_x1", 1.0),
    ("plus_policy_x4", 4.0),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_sha256(state) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(json.dumps(list(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build_model(ds):
    CCAC = load_reference_ccac(ROOT / "references/shiftsafe_v1/CCAC/OSRL")
    model = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,
        state_min=ds.observations.min(0).astype(np.float32),
        state_max=ds.observations.max(0).astype(np.float32),
        a_hidden_sizes=[256, 256],
        c_hidden_sizes=[256, 256],
        vae_hidden_sizes=512,
        vae_latent_sizes=64,
        cost_conditioned=True,
        gamma=GAMMA_R,
        tau=TAU,
        beta=0.5,
        num_q=NUM_Q,
        num_qc=NUM_QC,
        ood_threshold=OOD_THRESHOLD,
        max_lag=MAX_LAG,
        episode_len=288,
        device="cpu",
    )
    model = adapt_ccac_signed_reward(model)
    model = adapt_ccac_separate_cost_gamma(model, gamma_c=GAMMA_C)
    return model


def load_frozen_generator(model):
    artifact = torch.load(GEN, map_location="cpu", weights_only=True)
    state = artifact.get("state_dict")
    if not isinstance(state, dict) or state_sha256(state) != EXPECTED_GEN_STATE:
        raise RuntimeError("generator state provenance mismatch")

    model.cvae.load_state_dict(
        {k.removeprefix("cvae."): v for k, v in state.items()
         if k.startswith("cvae.")},
        strict=True,
    )
    model.classifier.load_state_dict(
        {k.removeprefix("classifier."): v for k, v in state.items()
         if k.startswith("classifier.")},
        strict=True,
    )

    for module in (model.cvae, model.classifier):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)


def freeze_non_cost_components(model):
    for module in (model.cvae, model.classifier, model.actor):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)

    for module in (model.qc_lag, model.actor_lag):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)


def winner_fraction(q_heads):
    idx = torch.argmin(q_heads.detach(), dim=0)
    counts = torch.bincount(idx, minlength=NUM_QC).float()
    return (counts / counts.sum().clamp_min(1.0)).cpu().tolist()


@torch.no_grad()
def audit(model, obs, behavior_action, kappa,
          fixed_generated_sa, fixed_generated_mask):
    sc = torch.cat([obs, kappa[:, None]], dim=1)

    policy_action, _ = model.actor(
        sc,
        deterministic=True,
        with_logprob=False,
    )

    behavior_sac = torch.cat(
        [obs, behavior_action, kappa[:, None]],
        dim=1,
    )
    policy_sac = torch.cat(
        [obs, policy_action, kappa[:, None]],
        dim=1,
    )

    behavior_ood = (
        model.classifier.predict(behavior_sac, OOD_THRESHOLD) == 1
    )
    policy_ood = (
        model.classifier.predict(policy_sac, OOD_THRESHOLD) == 1
    )

    behavior_min, behavior_list = model.cost_critic.predict(
        sc, behavior_action
    )
    policy_min, policy_list = model.cost_critic.predict(
        sc, policy_action
    )

    behavior_heads = torch.stack(behavior_list, dim=0)
    policy_heads = torch.stack(policy_list, dim=0)

    behavior_input = torch.cat([sc, behavior_action], dim=1)
    policy_input = torch.cat([sc, policy_action], dim=1)

    behavior_raw = [
        q(behavior_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]
    policy_raw = [
        q(policy_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]

    generated_min_mean = None
    generated_head_means = None
    generated_winners = None

    if int(fixed_generated_mask.sum().item()) > 0:
        selected = fixed_generated_sa[fixed_generated_mask]
        gs = selected[:, :model.state_dim]
        ga = selected[:, model.state_dim:]
        gk = kappa[fixed_generated_mask]
        gsc = torch.cat([gs, gk[:, None]], dim=1)

        generated_min, generated_list = model.cost_critic.predict(gsc, ga)
        generated_heads = torch.stack(generated_list, dim=0)

        generated_min_mean = float(generated_min.mean().item())
        generated_head_means = [
            float(x.mean().item()) for x in generated_heads
        ]
        generated_winners = winner_fraction(generated_heads)

    residual = policy_min - kappa

    return {
        "behavior_classifier_ood_fraction": float(
            behavior_ood.float().mean().item()
        ),
        "policy_classifier_ood_fraction": float(
            policy_ood.float().mean().item()
        ),
        "actor_mean_abs": float(policy_action.abs().mean().item()),
        "policy_behavior_mean_abs_diff": float(
            (policy_action - behavior_action).abs().mean().item()
        ),
        "kappa_mean": float(kappa.mean().item()),
        "behavior_qc_min_mean": float(behavior_min.mean().item()),
        "policy_qc_min_mean": float(policy_min.mean().item()),
        "policy_qc_minus_kappa_mean": float(residual.mean().item()),
        "policy_qc_gt_kappa_fraction": float(
            (residual > 0).float().mean().item()
        ),
        "policy_ood_subset_qc_mean": (
            float(policy_min[policy_ood].mean().item())
            if bool(policy_ood.any())
            else None
        ),
        "policy_ind_subset_qc_mean": (
            float(policy_min[~policy_ood].mean().item())
            if bool((~policy_ood).any())
            else None
        ),
        "generated_ood_qc_min_mean": generated_min_mean,
        "behavior_head_q_means": [
            float(x.mean().item()) for x in behavior_heads
        ],
        "policy_head_q_means": [
            float(x.mean().item()) for x in policy_heads
        ],
        "generated_ood_head_q_means": generated_head_means,
        "behavior_raw_head_means": [
            float(x.mean().item()) for x in behavior_raw
        ],
        "policy_raw_head_means": [
            float(x.mean().item()) for x in policy_raw
        ],
        "behavior_min_winner_fraction": winner_fraction(behavior_heads),
        "policy_min_winner_fraction": winner_fraction(policy_heads),
        "generated_ood_min_winner_fraction": generated_winners,
    }


def cost_step(model, batch, policy_weight):
    obs, next_obs, act, cost, kappa, next_kappa, done = batch

    sc = torch.cat([obs, kappa[:, None]], dim=1)
    next_sc = torch.cat([next_obs, next_kappa[:, None]], dim=1)

    _, qc_list = model.cost_critic.predict(sc, act)

    with torch.no_grad():
        next_action, _ = model._actor_forward(next_sc, False, True)
        qc_targ, _ = model.cost_critic_old.predict(next_sc, next_action)
        backup = cost_bellman_backup(
            cost,
            qc_targ,
            done,
            GAMMA_C,
        )

        noise = torch.randn(
            obs.shape[0],
            model.cvae.latent_dim,
            device=model.device,
        ).clamp_(-1.0, 1.0)

        generated_sa = model.cvae.decode(
            sc,
            kappa[:, None],
            noise,
        )
        generated_sac = torch.cat(
            [generated_sa, kappa[:, None]],
            dim=1,
        )
        generated_mask = (
            model.classifier.predict(
                generated_sac,
                OOD_THRESHOLD,
            )
            == 1
        )

        # Deterministic current policy actions. Computed in every branch so
        # branch semantics differ only by policy_weight.
        policy_action, _ = model.actor(
            sc,
            deterministic=True,
            with_logprob=False,
        )
        policy_sac = torch.cat(
            [obs, policy_action, kappa[:, None]],
            dim=1,
        )
        policy_mask = (
            model.classifier.predict(
                policy_sac,
                OOD_THRESHOLD,
            )
            == 1
        )

    bellman = model.cost_critic.loss(backup, qc_list).mean()

    generated_loss = torch.zeros(
        (),
        dtype=bellman.dtype,
        device=bellman.device,
    )
    generated_q_mean = None

    if int(generated_mask.sum().item()) > 0:
        selected = generated_sa[generated_mask]
        selected_kappa = kappa[generated_mask]
        gs = selected[:, :model.state_dim]
        ga = selected[:, model.state_dim:]
        gsc = torch.cat([gs, selected_kappa[:, None]], dim=1)

        g_list = model.cost_critic.forward(gsc, ga)
        g_heads = torch.stack(g_list, dim=0)
        g_mean = g_heads.mean(dim=0)

        with torch.no_grad():
            g_lambda = model.qc_lag(
                selected_kappa[:, None]
            ).squeeze().clamp(-20.0, MAX_LAG).exp()

        generated_loss = (
            -g_lambda
            * (g_mean - selected_kappa)
        ).mean()
        generated_q_mean = float(g_mean.detach().mean().item())

    policy_loss = torch.zeros(
        (),
        dtype=bellman.dtype,
        device=bellman.device,
    )
    policy_q_mean = None

    if int(policy_mask.sum().item()) > 0:
        p_obs = obs[policy_mask]
        p_action = policy_action[policy_mask]
        p_kappa = kappa[policy_mask]
        p_sc = torch.cat([p_obs, p_kappa[:, None]], dim=1)

        p_list = model.cost_critic.forward(p_sc, p_action)
        p_heads = torch.stack(p_list, dim=0)
        p_mean = p_heads.mean(dim=0)

        with torch.no_grad():
            p_lambda = model.qc_lag(
                p_kappa[:, None]
            ).squeeze().clamp(-20.0, MAX_LAG).exp()

        policy_loss = (
            -p_lambda
            * (p_mean - p_kappa)
        ).mean()
        policy_q_mean = float(p_mean.detach().mean().item())

    objective = (
        bellman
        + GENERATED_OOD_WEIGHT * generated_loss
        + policy_weight * policy_loss
    )

    model.cost_critic_optim.zero_grad()
    objective.backward()
    model.cost_critic_optim.step()

    model._soft_update(
        model.cost_critic_old,
        model.cost_critic,
        TAU,
    )

    return {
        "bellman_loss": float(bellman.detach().item()),
        "generated_ood_loss": float(generated_loss.detach().item()),
        "policy_ood_loss": float(policy_loss.detach().item()),
        "objective": float(objective.detach().item()),
        "backup_mean": float(backup.mean().item()),
        "generated_training_ood_fraction": float(
            generated_mask.float().mean().item()
        ),
        "policy_training_ood_fraction": float(
            policy_mask.float().mean().item()
        ),
        "generated_training_mean_aggregate_q": generated_q_mean,
        "policy_training_mean_aggregate_q": policy_q_mean,
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-J POLICY-AWARE OOD COST AUDIT")
    print("=" * 88)

    if OUT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing output directory: {OUT}"
        )
    if sha256(DATA) != EXPECTED_DATA:
        raise SystemExit("dataset SHA256 mismatch")
    if sha256(PROTOCOL) != EXPECTED_PROTOCOL:
        raise SystemExit("protocol SHA256 mismatch")
    if sha256(GEN) != EXPECTED_GEN:
        raise SystemExit("generator artifact SHA256 mismatch")

    OUT.mkdir(parents=True)

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)

    obs = torch.as_tensor(ds.observations, dtype=torch.float32)
    next_obs = torch.as_tensor(ds.next_observations, dtype=torch.float32)
    act = torch.as_tensor(ds.actions, dtype=torch.float32)
    cost = torch.as_tensor(ds.costs * COST_SCALE, dtype=torch.float32)
    kappa = torch.as_tensor(
        ds.cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )
    next_kappa = torch.as_tensor(
        ds.next_cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    base = build_model(ds)
    load_frozen_generator(base)
    base.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        vae_lr=VAE_LR,
    )
    base.train()
    freeze_non_cost_components(base)

    base_state = copy.deepcopy(base.state_dict())
    base_cost_optim = copy.deepcopy(
        base.cost_critic_optim.state_dict()
    )
    base_rng = torch.get_rng_state().clone()

    audit_idx = torch.arange(
        min(AUDIT_N, ds.n_transitions),
        dtype=torch.long,
    )
    audit_obs = obs[audit_idx]
    audit_act = act[audit_idx]
    audit_kappa = kappa[audit_idx]
    audit_sc = torch.cat(
        [audit_obs, audit_kappa[:, None]],
        dim=1,
    )

    fixed_gen = torch.Generator(device="cpu")
    fixed_gen.manual_seed(SEED + 999)
    fixed_noise = torch.randn(
        audit_obs.shape[0],
        base.cvae.latent_dim,
        generator=fixed_gen,
    ).clamp_(-1.0, 1.0)

    with torch.no_grad():
        fixed_generated_sa = base.cvae.decode(
            audit_sc,
            audit_kappa[:, None],
            fixed_noise,
        )
        fixed_generated_sac = torch.cat(
            [fixed_generated_sa, audit_kappa[:, None]],
            dim=1,
        )
        fixed_generated_mask = (
            base.classifier.predict(
                fixed_generated_sac,
                OOD_THRESHOLD,
            )
            == 1
        )

    report = {
        "version": "ccac_v3j_policy_aware_ood_cost_v1",
        "scientific_role": "cost-critic-only policy-OOD coverage audit",
        "dataset_sha256": sha256(DATA),
        "protocol_sha256": sha256(PROTOCOL),
        "generator_sha256": sha256(GEN),
        "seed": SEED,
        "steps": STEPS,
        "batch_size": BATCH,
        "cost_scale": COST_SCALE,
        "generated_ood_weight": GENERATED_OOD_WEIGHT,
        "actor_frozen": True,
        "generator_classifier_frozen": True,
        "dual_networks_frozen": True,
        "fixed_generated_ood_fraction": float(
            fixed_generated_mask.float().mean().item()
        ),
        "branches": {},
    }

    for branch_name, policy_weight in BRANCHES:
        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"generated_weight={GENERATED_OOD_WEIGHT} "
            f"policy_weight={policy_weight}"
        )
        print("-" * 88)

        model = build_model(ds)
        load_frozen_generator(model)
        model.setup_optimizers(
            actor_lr=ACTOR_LR,
            critic_lr=CRITIC_LR,
            vae_lr=VAE_LR,
        )
        model.load_state_dict(base_state, strict=True)
        model.cost_critic_optim.load_state_dict(base_cost_optim)
        model.train()
        freeze_non_cost_components(model)
        torch.set_rng_state(base_rng.clone())

        batch_rng = np.random.RandomState(SEED + 101)
        trajectory = []

        for step in range(STEPS + 1):
            step_stats = None

            if step > 0:
                ids = torch.as_tensor(
                    batch_rng.choice(
                        ds.n_transitions,
                        size=BATCH,
                        replace=True,
                    ),
                    dtype=torch.long,
                )
                batch = (
                    obs[ids],
                    next_obs[ids],
                    act[ids],
                    cost[ids],
                    kappa[ids],
                    next_kappa[ids],
                    done[ids],
                )
                step_stats = cost_step(
                    model,
                    batch,
                    policy_weight,
                )

            if step in LOG_STEPS:
                diag = audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                    fixed_generated_sa,
                    fixed_generated_mask,
                )

                rec = {
                    "branch": branch_name,
                    "policy_ood_weight": policy_weight,
                    "step": step,
                    **diag,
                }
                if step_stats is not None:
                    rec.update(step_stats)

                trajectory.append(rec)

                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")

                print(
                    f"{step:4d} "
                    f"Qbeh={rec['behavior_qc_min_mean']:.4g} "
                    f"Qpi={rec['policy_qc_min_mean']:.4g} "
                    f"Qpi-k={rec['policy_qc_minus_kappa_mean']:+.4g} "
                    f"viol={rec['policy_qc_gt_kappa_fraction']:.3f} "
                    f"Qgen={rec['generated_ood_qc_min_mean']:.4g}"
                )

        report["branches"][branch_name] = {
            "policy_ood_weight": policy_weight,
            "trajectory": trajectory,
            "last": trajectory[-1],
        }

    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("V3-J SUMMARY")
    print("=" * 88)

    for branch_name, _ in BRANCHES:
        last = report["branches"][branch_name]["last"]
        print(
            branch_name,
            "Qbeh=",
            last["behavior_qc_min_mean"],
            "Qpi=",
            last["policy_qc_min_mean"],
            "Qpi-k=",
            last["policy_qc_minus_kappa_mean"],
            "frac(Qpi>k)=",
            last["policy_qc_gt_kappa_fraction"],
            "Qgen=",
            last["generated_ood_qc_min_mean"],
        )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("V3-J AUDIT COMPLETE")


if __name__ == "__main__":
    main()
