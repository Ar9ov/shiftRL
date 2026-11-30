#!/usr/bin/env python3
"""
CCAC-HVAC V3-H: first-cost-update gradient competition audit.

Purpose
-------
Explain the V3-G observation that generated-OOD Qc fell from ~0.177 to
~0.011 after the first cost-critic update.

The script reproduces the seed-0 first batch/RNG path through the first
reward-critic update, snapshots the model immediately before the first
cost-critic update, then compares three cloned one-step cost updates:

  1) bellman_only
  2) ood_only
  3) combined_reference = Bellman + reference min-head OOD regularizer

For the exact same batch, actor next-actions, generated OOD samples, and
initial cost-critic weights, it records:
  - Bellman and OOD objective values
  - per-head gradient L2 norms
  - Bellman-vs-OOD gradient cosine, globally and per head
  - before/after behavior Qc
  - before/after deterministic-policy Qc
  - before/after generated-OOD Qc
  - raw cost-head logits
  - min-head winner fractions

This is a diagnostic only. It never writes a model checkpoint and refuses
to overwrite its report directory.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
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

OUT = ROOT / "results/ccac_v3h_first_cost_update_competition_v1"
REPORT = OUT / "audit_report.json"

EXPECTED_DATA = "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
EXPECTED_PROTOCOL = "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
EXPECTED_GEN = "2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9"
EXPECTED_GEN_STATE = "679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed"

SEED = 0
BATCH = 512
AUDIT_N = 4096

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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_sha256(state) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(json.dumps(list(tensor.shape)).encode())
        h.update(tensor.view(torch.uint8).numpy().tobytes())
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
    if not isinstance(state, dict):
        raise RuntimeError("generator artifact missing state_dict")
    if state_sha256(state) != EXPECTED_GEN_STATE:
        raise RuntimeError("generator state-dict SHA256 mismatch")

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


def refreeze(model):
    for module in (model.cvae, model.classifier):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)


def flat_grad(grads):
    pieces = []
    for g in grads:
        if g is not None:
            pieces.append(g.detach().reshape(-1).double())
    if not pieces:
        return torch.zeros(0, dtype=torch.float64)
    return torch.cat(pieces)


def norm_vec(v):
    return float(torch.linalg.vector_norm(v).item()) if v.numel() else 0.0


def cosine(a, b):
    if a.numel() == 0 or b.numel() == 0:
        return None
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)
    if float(na) == 0.0 or float(nb) == 0.0:
        return None
    return float(torch.dot(a, b).item() / (float(na) * float(nb)))


def winner_fraction(q_heads):
    idx = torch.argmin(q_heads.detach(), dim=0)
    counts = torch.bincount(idx, minlength=NUM_QC).float()
    return (counts / counts.sum().clamp_min(1.0)).cpu().tolist()


@torch.no_grad()
def eval_fixed(model, audit_obs, audit_act, audit_kappa,
               fixed_generated_sa, fixed_generated_mask):
    sc = torch.cat([audit_obs, audit_kappa[:, None]], dim=1)

    policy_action, _ = model.actor(
        sc,
        deterministic=True,
        with_logprob=False,
    )

    behavior_min, behavior_list = model.cost_critic.predict(
        sc, audit_act
    )
    policy_min, policy_list = model.cost_critic.predict(
        sc, policy_action
    )

    behavior_heads = torch.stack(behavior_list, dim=0)
    policy_heads = torch.stack(policy_list, dim=0)

    behavior_input = torch.cat([sc, audit_act], dim=1)
    policy_input = torch.cat([sc, policy_action], dim=1)

    behavior_raw = [
        q(behavior_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]
    policy_raw = [
        q(policy_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]

    gen_q_mean = None
    gen_heads_mean = None
    gen_winners = None

    if int(fixed_generated_mask.sum().item()) > 0:
        selected = fixed_generated_sa[fixed_generated_mask]
        gs = selected[:, :model.state_dim]
        ga = selected[:, model.state_dim:]
        gk = audit_kappa[fixed_generated_mask]
        gsc = torch.cat([gs, gk[:, None]], dim=1)
        gen_min, gen_list = model.cost_critic.predict(gsc, ga)
        gen_heads = torch.stack(gen_list, dim=0)

        gen_q_mean = float(gen_min.mean().item())
        gen_heads_mean = [
            float(x.mean().item()) for x in gen_heads
        ]
        gen_winners = winner_fraction(gen_heads)

    return {
        "behavior_qc_min_mean": float(behavior_min.mean().item()),
        "policy_qc_min_mean": float(policy_min.mean().item()),
        "generated_ood_qc_min_mean": gen_q_mean,
        "behavior_head_q_means": [
            float(x.mean().item()) for x in behavior_heads
        ],
        "policy_head_q_means": [
            float(x.mean().item()) for x in policy_heads
        ],
        "generated_ood_head_q_means": gen_heads_mean,
        "behavior_raw_head_means": [
            float(x.mean().item()) for x in behavior_raw
        ],
        "policy_raw_head_means": [
            float(x.mean().item()) for x in policy_raw
        ],
        "behavior_min_winner_fraction": winner_fraction(behavior_heads),
        "policy_min_winner_fraction": winner_fraction(policy_heads),
        "generated_ood_min_winner_fraction": gen_winners,
        "actor_mean_abs": float(policy_action.abs().mean().item()),
        "policy_behavior_mean_abs_diff": float(
            (policy_action - audit_act).abs().mean().item()
        ),
    }


def compute_cost_terms(model, batch, torch_rng_state):
    torch.set_rng_state(torch_rng_state.clone())

    obs, next_obs, act, cost, kappa, next_kappa, done = batch
    sc = torch.cat([obs, kappa[:, None]], dim=1)
    next_sc = torch.cat([next_obs, next_kappa[:, None]], dim=1)

    _, qc_list = model.cost_critic.predict(sc, act)

    with torch.no_grad():
        next_action, _ = model._actor_forward(
            next_sc,
            False,
            True,
        )
        qc_targ, _ = model.cost_critic_old.predict(
            next_sc,
            next_action,
        )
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

        gen_sa = model.cvae.decode(
            sc,
            kappa[:, None],
            noise,
        )
        gen_sac = torch.cat(
            [gen_sa, kappa[:, None]],
            dim=1,
        )
        mask = (
            model.classifier.predict(
                gen_sac,
                OOD_THRESHOLD,
            )
            == 1
        )

    bellman = model.cost_critic.loss(
        backup,
        qc_list,
    ).mean()

    if int(mask.sum().item()) == 0:
        raise RuntimeError("first batch generated no OOD samples")

    ood_sa = gen_sa[mask]
    ood_kappa = kappa[mask]

    ood_s = ood_sa[:, :model.state_dim]
    ood_a = ood_sa[:, model.state_dim:]
    ood_sc = torch.cat(
        [ood_s, ood_kappa[:, None]],
        dim=1,
    )

    qc_ood, qc_ood_list = model.cost_critic.predict(
        ood_sc,
        ood_a,
    )
    q_heads = torch.stack(qc_ood_list, dim=0)

    with torch.no_grad():
        log_lambda = model.qc_lag(
            ood_kappa[:, None]
        ).squeeze().clamp(
            -20.0,
            MAX_LAG,
        )
        lambda_detached = log_lambda.exp()

    ood_loss = (
        -lambda_detached
        * (qc_ood - ood_kappa)
    ).mean()

    return {
        "bellman": bellman,
        "ood": ood_loss,
        "combined": bellman + ood_loss,
        "backup_mean": float(backup.mean().item()),
        "backup_min": float(backup.min().item()),
        "backup_max": float(backup.max().item()),
        "ood_count": int(mask.sum().item()),
        "ood_fraction": float(mask.float().mean().item()),
        "ood_kappa_mean": float(ood_kappa.mean().item()),
        "ood_q_min_mean": float(qc_ood.detach().mean().item()),
        "ood_head_q_means": [
            float(x.mean().item())
            for x in q_heads.detach()
        ],
        "ood_min_winner_fraction": winner_fraction(q_heads),
        "lambda_mean": float(lambda_detached.mean().item()),
    }


def gradient_report(model, bellman, ood):
    all_params = tuple(model.cost_critic.parameters())
    head_params = [
        tuple(net.parameters())
        for net in model.cost_critic.q_nets
    ]

    gb = torch.autograd.grad(
        bellman,
        all_params,
        retain_graph=True,
        allow_unused=True,
    )
    go = torch.autograd.grad(
        ood,
        all_params,
        retain_graph=True,
        allow_unused=True,
    )

    gb_flat = flat_grad(gb)
    go_flat = flat_grad(go)

    head_reports = []
    offset = 0
    for head_idx, params in enumerate(head_params):
        n = len(params)
        hb = flat_grad(gb[offset:offset+n])
        ho = flat_grad(go[offset:offset+n])
        head_reports.append({
            "head": head_idx,
            "bellman_grad_l2": norm_vec(hb),
            "ood_grad_l2": norm_vec(ho),
            "ood_over_bellman": (
                None
                if norm_vec(hb) == 0.0
                else norm_vec(ho) / norm_vec(hb)
            ),
            "cosine_bellman_vs_ood": cosine(hb, ho),
        })
        offset += n

    return {
        "global_bellman_grad_l2": norm_vec(gb_flat),
        "global_ood_grad_l2": norm_vec(go_flat),
        "global_ood_over_bellman": (
            None
            if norm_vec(gb_flat) == 0.0
            else norm_vec(go_flat) / norm_vec(gb_flat)
        ),
        "global_cosine_bellman_vs_ood": cosine(
            gb_flat,
            go_flat,
        ),
        "heads": head_reports,
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-H FIRST COST-UPDATE COMPETITION AUDIT")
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
    reward = torch.as_tensor(
        ds.rewards * REWARD_SCALE,
        dtype=torch.float32,
    )
    cost = torch.as_tensor(
        ds.costs * COST_SCALE,
        dtype=torch.float32,
    )
    kappa = torch.as_tensor(
        ds.cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )
    next_kappa = torch.as_tensor(
        ds.next_cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    batch_rng = np.random.RandomState(SEED + 101)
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

    # Build the exact starting model and consume the first reward-critic
    # update so the Torch RNG state matches V3-G immediately before the
    # first cost-critic update.
    base = build_model(ds)
    load_frozen_generator(base)
    base.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        vae_lr=VAE_LR,
    )
    base.train()
    refreeze(base)

    base.critic_loss_vanilla(
        obs[ids],
        next_obs[ids],
        act[ids],
        reward[ids],
        kappa[ids],
        next_kappa[ids],
        done[ids],
    )

    pre_cost_rng = torch.get_rng_state().clone()
    pre_cost_state = copy.deepcopy(base.state_dict())

    # Fixed evaluation set + fixed generated samples; this does not alter
    # the training RNG because it uses a separate Generator.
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
            [
                fixed_generated_sa,
                audit_kappa[:, None],
            ],
            dim=1,
        )
        fixed_generated_mask = (
            base.classifier.predict(
                fixed_generated_sac,
                OOD_THRESHOLD,
            )
            == 1
        )

    branches = {}

    for branch_name in (
        "bellman_only",
        "ood_only",
        "combined_reference",
    ):
        model = build_model(ds)
        load_frozen_generator(model)
        model.setup_optimizers(
            actor_lr=ACTOR_LR,
            critic_lr=CRITIC_LR,
            vae_lr=VAE_LR,
        )
        model.load_state_dict(
            pre_cost_state,
            strict=True,
        )
        model.train()
        refreeze(model)

        before = eval_fixed(
            model,
            audit_obs,
            audit_act,
            audit_kappa,
            fixed_generated_sa,
            fixed_generated_mask,
        )

        terms = compute_cost_terms(
            model,
            batch,
            pre_cost_rng,
        )

        grads = gradient_report(
            model,
            terms["bellman"],
            terms["ood"],
        )

        if branch_name == "bellman_only":
            objective = terms["bellman"]
        elif branch_name == "ood_only":
            objective = terms["ood"]
        else:
            objective = terms["combined"]

        model.cost_critic_optim.zero_grad()
        objective.backward()
        model.cost_critic_optim.step()

        after = eval_fixed(
            model,
            audit_obs,
            audit_act,
            audit_kappa,
            fixed_generated_sa,
            fixed_generated_mask,
        )

        branch = {
            "objective": branch_name,
            "bellman_loss": float(
                terms["bellman"].detach().item()
            ),
            "ood_loss": float(
                terms["ood"].detach().item()
            ),
            "combined_loss": float(
                terms["combined"].detach().item()
            ),
            "backup_mean": terms["backup_mean"],
            "backup_min": terms["backup_min"],
            "backup_max": terms["backup_max"],
            "training_ood_count": terms["ood_count"],
            "training_ood_fraction": terms["ood_fraction"],
            "training_ood_kappa_mean": terms["ood_kappa_mean"],
            "training_ood_q_min_mean_before": terms[
                "ood_q_min_mean"
            ],
            "training_ood_head_q_means_before": terms[
                "ood_head_q_means"
            ],
            "training_ood_min_winner_fraction": terms[
                "ood_min_winner_fraction"
            ],
            "lambda_mean": terms["lambda_mean"],
            "gradients": grads,
            "before": before,
            "after": after,
            "delta": {
                key: (
                    None
                    if before.get(key) is None
                    or after.get(key) is None
                    else after[key] - before[key]
                )
                for key in (
                    "behavior_qc_min_mean",
                    "policy_qc_min_mean",
                    "generated_ood_qc_min_mean",
                )
            },
        }

        branches[branch_name] = branch

        print("\n" + "-" * 88)
        print(branch_name)
        print("-" * 88)
        print(
            "losses:",
            {
                "bellman": branch["bellman_loss"],
                "ood": branch["ood_loss"],
                "combined": branch["combined_loss"],
            },
        )
        print(
            "global gradients:",
            {
                "bellman_l2": grads[
                    "global_bellman_grad_l2"
                ],
                "ood_l2": grads[
                    "global_ood_grad_l2"
                ],
                "ood/bellman": grads[
                    "global_ood_over_bellman"
                ],
                "cos": grads[
                    "global_cosine_bellman_vs_ood"
                ],
            },
        )
        for h in grads["heads"]:
            print(" head", h)
        print(
            "Qc before -> after:",
            {
                "behavior": (
                    before["behavior_qc_min_mean"],
                    after["behavior_qc_min_mean"],
                ),
                "policy": (
                    before["policy_qc_min_mean"],
                    after["policy_qc_min_mean"],
                ),
                "generated_ood": (
                    before["generated_ood_qc_min_mean"],
                    after["generated_ood_qc_min_mean"],
                ),
            },
        )
        print(
            "generated OOD min winners:",
            before["generated_ood_min_winner_fraction"],
            "->",
            after["generated_ood_min_winner_fraction"],
        )

    report = {
        "version": "ccac_v3h_first_cost_update_competition_v1",
        "scientific_role": "one-step cloned mechanism audit",
        "dataset_sha256": sha256(DATA),
        "protocol_sha256": sha256(PROTOCOL),
        "generator_sha256": sha256(GEN),
        "seed": SEED,
        "batch_size": BATCH,
        "cost_scale": COST_SCALE,
        "reward_scale": REWARD_SCALE,
        "fixed_audit_generated_ood_count": int(
            fixed_generated_mask.sum().item()
        ),
        "fixed_audit_generated_ood_fraction": float(
            fixed_generated_mask.float().mean().item()
        ),
        "branches": branches,
    }

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("V3-H SUMMARY")
    print("=" * 88)
    for name, branch in branches.items():
        print(
            name,
            "Δ behavior Qc=",
            branch["delta"]["behavior_qc_min_mean"],
            "Δ policy Qc=",
            branch["delta"]["policy_qc_min_mean"],
            "Δ generated-OOD Qc=",
            branch["delta"]["generated_ood_qc_min_mean"],
        )

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("V3-H AUDIT COMPLETE")


if __name__ == "__main__":
    main()
