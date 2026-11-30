#!/usr/bin/env python3
"""
CCAC-HVAC V3-M: paired actor pilot for cost-critic learning rate.

Question
--------
Does the V3-L cost-critic stability result at lr=1e-4 restore enough
actor-side safety pressure to prevent the rapid saturation seen with
cost-critic lr=1e-3?

Paired branches
---------------
1) cost_lr_1e-3_control
2) cost_lr_1e-4_treatment

Only the ONLINE COST-CRITIC optimizer learning rate differs.

Held fixed
----------
- same verified dataset/protocol/generator artifact
- same fresh model initialization
- same optimizer initialization for actor/reward critic/dual networks
- same Python/NumPy/Torch RNG state at branch start
- same sampled batches
- signed reward critic
- reward critic lr = 1e-3
- actor lr = 1e-4
- cost scale = 1/288
- reward scale = 0.1
- gamma_r = 0.99
- gamma_c = 1.0
- tau = 0.005
- reference hard-min generated-OOD cost objective
- reference actor objective
- reference actor-lag and qc-lag regularizer = 0.01
- current actor for Bellman next actions
- frozen exported CVAE/classifier

This is a short mechanism pilot, not final training.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from types import MethodType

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

OUT = ROOT / "results/ccac_v3m_cost_lr_actor_pilot_v1"
REPORT = OUT / "pilot_report.json"
LOG = OUT / "pilot_log.jsonl"

EXPECTED_DATA = "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
EXPECTED_PROTOCOL = "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
EXPECTED_GEN = "2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9"
EXPECTED_GEN_STATE = "679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed"

SEED = 0
BATCH = 512
STEPS = 500
AUDIT_N = 4096
LOG_STEPS = {0, 1, 5, 10, 25, 50, 100, 200, 300, 400, 500}

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0
GAMMA_R = 0.99
GAMMA_C = 1.0
TAU = 0.005
ACTOR_LR = 1e-4
REWARD_CRITIC_LR = 1e-3
VAE_LR = 1e-3
OOD_THRESHOLD = 0.5
MAX_LAG = 5.0
NUM_Q = 4
NUM_QC = 4
QC_LAG_REG = 0.01
ACTOR_LAG_REG = 0.01

BRANCHES = (
    ("cost_lr_1e-3_control", 1e-3),
    ("cost_lr_1e-4_treatment", 1e-4),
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


def grad_l2_from_tensors(grads) -> float:
    total = 0.0
    found = False
    for g in grads:
        if g is None:
            continue
        found = True
        gd = g.detach().double()
        if not torch.isfinite(gd).all():
            return float("inf")
        total += float(torch.sum(gd * gd).item())
    return math.sqrt(total) if found else 0.0


def grad_l2(params) -> float:
    return grad_l2_from_tensors([p.grad for p in params])


def grad_cosine(g1, g2):
    dot = 0.0
    n1 = 0.0
    n2 = 0.0
    found = False
    for a, b in zip(g1, g2):
        if a is None or b is None:
            continue
        found = True
        ad = a.detach().double().reshape(-1)
        bd = b.detach().double().reshape(-1)
        dot += float(torch.dot(ad, bd).item())
        n1 += float(torch.dot(ad, ad).item())
        n2 += float(torch.dot(bd, bd).item())
    if not found or n1 <= 0.0 or n2 <= 0.0:
        return None
    return dot / math.sqrt(n1 * n2)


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
        {
            k.removeprefix("cvae."): v
            for k, v in state.items()
            if k.startswith("cvae.")
        },
        strict=True,
    )
    model.classifier.load_state_dict(
        {
            k.removeprefix("classifier."): v
            for k, v in state.items()
            if k.startswith("classifier.")
        },
        strict=True,
    )


def refreeze_generator(model):
    for module in (model.cvae, model.classifier):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)


def make_reference_min_cost_update():
    def update(
        self,
        observations,
        next_observations,
        actions,
        costs,
        cost_thresholds,
        next_cost_thresholds,
        done,
    ):
        sc = torch.cat([observations, cost_thresholds[:, None]], dim=1)
        next_sc = torch.cat(
            [next_observations, next_cost_thresholds[:, None]],
            dim=1,
        )

        _, qc_list = self.cost_critic.predict(sc, actions)

        with torch.no_grad():
            next_action, _ = self._actor_forward(
                next_sc,
                False,
                True,
            )
            qc_targ, _ = self.cost_critic_old.predict(
                next_sc,
                next_action,
            )
            backup = cost_bellman_backup(
                costs,
                qc_targ,
                done,
                self.gamma_c,
            )

            noise = torch.randn(
                observations.shape[0],
                self.cvae.latent_dim,
                device=self.device,
            ).clamp_(-1.0, 1.0)

            generated_sa = self.cvae.decode(
                sc,
                cost_thresholds[:, None],
                noise,
            )
            generated_sac = torch.cat(
                [generated_sa, cost_thresholds[:, None]],
                dim=1,
            )
            mask = (
                self.classifier.predict(
                    generated_sac,
                    self.ood_threshold,
                )
                == 1
            )

            ood_fraction = float(mask.float().mean().item())
            ood_sa = generated_sa[mask]
            ood_cost = cost_thresholds[mask]

        bellman = self.cost_critic.loss(
            backup,
            qc_list,
        ).mean()

        ood_count = int(mask.sum().item())
        ood_q_mean = None
        min_winner_fraction = [0.0] * NUM_QC

        if ood_count > 0:
            ood_s = ood_sa[:, :self.state_dim]
            ood_a = ood_sa[:, self.state_dim:]
            ood_sc = torch.cat(
                [ood_s, ood_cost[:, None]],
                dim=1,
            )

            q_list = self.cost_critic.forward(
                ood_sc,
                ood_a,
            )
            q_heads = torch.stack(q_list, dim=0)
            qc_ood = q_heads.min(dim=0).values
            qc_ood_detached = qc_ood.detach()

            with torch.no_grad():
                winners = torch.argmin(
                    q_heads.detach(),
                    dim=0,
                )
                counts = torch.bincount(
                    winners,
                    minlength=NUM_QC,
                ).float()
                min_winner_fraction = (
                    counts / counts.sum().clamp_min(1.0)
                ).cpu().tolist()

            log_lambda = self.qc_lag(
                ood_cost[:, None]
            ).squeeze().clamp(
                -20.0,
                self.max_lag,
            )
            lambda1 = log_lambda.exp()

            ood_term = (
                -lambda1.detach()
                * (qc_ood - ood_cost)
            ).mean()

            total = bellman + ood_term

            self.cost_critic_optim.zero_grad()
            total.backward()
            self.cost_critic_optim.step()

            dual_constraint = (
                lambda1
                * (qc_ood_detached - ood_cost)
            ).mean()
            dual_reg = sum(
                QC_LAG_REG * torch.norm(p) ** 2
                for p in self.qc_lag.parameters()
            )
            dual = dual_constraint + dual_reg

            self.lagrangian_optim.zero_grad()
            dual.backward()
            self.lagrangian_optim.step()

            ood_q_mean = float(
                qc_ood_detached.mean().item()
            )
            dual_value = float(
                dual.detach().item()
            )
        else:
            total = bellman
            self.cost_critic_optim.zero_grad()
            total.backward()
            self.cost_critic_optim.step()
            dual_value = 0.0

        return total, {
            "loss/cost_critic_loss": float(
                total.detach().item()
            ),
            "loss/qc": float(
                qc_targ.mean().item()
            ),
            "loss/loss_qc_lag": dual_value,
            "loss/ood_fraction": ood_fraction,
            "diag/ood_count": ood_count,
            "diag/ood_q_mean": ood_q_mean,
            "diag/ood_min_winner_fraction": min_winner_fraction,
        }

    return update


def make_actor_update():
    def actor_loss(
        self,
        observations,
        cost_thresholds,
    ):
        for p in self.critic.parameters():
            p.requires_grad_(False)
        for p in self.cost_critic.parameters():
            p.requires_grad_(False)

        sc = torch.cat(
            [observations, cost_thresholds[:, None]],
            dim=1,
        )

        actions, _ = self._actor_forward(
            sc,
            False,
            True,
        )
        qr_pi, _ = self.critic.predict(
            sc,
            actions,
        )
        qc_pi, _ = self.cost_critic.predict(
            sc,
            actions,
        )
        qc_detached = qc_pi.detach()

        log_lambda = self.actor_lag(
            cost_thresholds[:, None]
        ).squeeze().clamp(
            -20.0,
            self.max_lag,
        )
        lambda3 = log_lambda.exp()
        lambda_detached = lambda3.detach()

        residual = qc_pi - cost_thresholds

        reward_obj = (-qr_pi).mean()
        safety_obj = (
            lambda_detached * residual
        ).mean()
        total_actor = reward_obj + safety_obj

        actor_params = tuple(
            self.actor.parameters()
        )

        reward_grads = torch.autograd.grad(
            reward_obj,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )
        safety_grads = torch.autograd.grad(
            safety_obj,
            actor_params,
            retain_graph=True,
            allow_unused=True,
        )

        reward_grad = grad_l2_from_tensors(
            reward_grads
        )
        safety_grad = grad_l2_from_tensors(
            safety_grads
        )
        gradient_cos = grad_cosine(
            reward_grads,
            safety_grads,
        )

        self.actor_optim.zero_grad()
        total_actor.backward()
        total_grad = grad_l2(
            self.actor.parameters()
        )
        self.actor_optim.step()

        dual_constraint = (
            -lambda3
            * (
                qc_detached
                - cost_thresholds
            )
        ).mean()

        dual_reg = sum(
            ACTOR_LAG_REG * torch.norm(p) ** 2
            for p in self.actor_lag.parameters()
        )

        dual = dual_constraint + dual_reg

        self.lagrangian_optim.zero_grad()
        dual.backward()
        self.lagrangian_optim.step()

        for p in self.critic.parameters():
            p.requires_grad_(True)
        for p in self.cost_critic.parameters():
            p.requires_grad_(True)

        with torch.no_grad():
            residual_det = residual.detach()
            lam_det = lambda3.detach()

            stats = {
                "loss/actor_loss": float(
                    total_actor.detach().item()
                ),
                "loss/loss_actor_lag": float(
                    dual.detach().item()
                ),
                "diag/actor_reward_objective": float(
                    reward_obj.detach().item()
                ),
                "diag/actor_safety_objective": float(
                    safety_obj.detach().item()
                ),
                "diag/actor_reward_grad_l2": reward_grad,
                "diag/actor_safety_grad_l2": safety_grad,
                "diag/actor_total_grad_l2": total_grad,
                "diag/actor_reward_safety_grad_cosine": gradient_cos,
                "diag/actor_safety_to_reward_grad_ratio": (
                    safety_grad / reward_grad
                    if reward_grad > 0
                    else None
                ),
                "diag/qc_pi_mean": float(
                    qc_detached.mean().item()
                ),
                "diag/kappa_mean": float(
                    cost_thresholds.mean().item()
                ),
                "diag/residual_mean": float(
                    residual_det.mean().item()
                ),
                "diag/residual_positive_fraction": float(
                    (residual_det > 0).float().mean().item()
                ),
                "diag/lambda_mean": float(
                    lam_det.mean().item()
                ),
                "diag/lambda_min": float(
                    lam_det.min().item()
                ),
                "diag/lambda_max": float(
                    lam_det.max().item()
                ),
            }

        return total_actor, stats

    return actor_loss


def optimizer_state(model):
    return {
        "actor": copy.deepcopy(
            model.actor_optim.state_dict()
        ),
        "lag": copy.deepcopy(
            model.lagrangian_optim.state_dict()
        ),
        "critic": copy.deepcopy(
            model.critic_optim.state_dict()
        ),
        "cvae": copy.deepcopy(
            model.cvae_optim.state_dict()
        ),
        "classifier": copy.deepcopy(
            model.classifier_optim.state_dict()
        ),
    }


def restore_shared_optimizer_state(
    model,
    states,
):
    model.actor_optim.load_state_dict(
        states["actor"]
    )
    model.lagrangian_optim.load_state_dict(
        states["lag"]
    )
    model.critic_optim.load_state_dict(
        states["critic"]
    )
    model.cvae_optim.load_state_dict(
        states["cvae"]
    )
    model.classifier_optim.load_state_dict(
        states["classifier"]
    )


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }


def set_rng_state(state):
    random.setstate(
        state["python"]
    )
    np.random.set_state(
        state["numpy"]
    )
    torch.set_rng_state(
        state["torch"].clone()
    )


@torch.no_grad()
def audit_model(
    model,
    obs,
    behavior_action,
    kappa,
):
    sc = torch.cat(
        [obs, kappa[:, None]],
        dim=1,
    )

    policy_action, _ = model.actor(
        sc,
        deterministic=True,
        with_logprob=False,
    )

    reward_behavior, _ = model.critic.predict(
        sc,
        behavior_action,
    )
    reward_policy, _ = model.critic.predict(
        sc,
        policy_action,
    )

    cost_behavior, behavior_list = (
        model.cost_critic.predict(
            sc,
            behavior_action,
        )
    )
    cost_policy, policy_list = (
        model.cost_critic.predict(
            sc,
            policy_action,
        )
    )

    behavior_heads = torch.stack(
        behavior_list,
        dim=0,
    )
    policy_heads = torch.stack(
        policy_list,
        dim=0,
    )

    behavior_input = torch.cat(
        [sc, behavior_action],
        dim=1,
    )
    policy_input = torch.cat(
        [sc, policy_action],
        dim=1,
    )

    raw_behavior = [
        q(behavior_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]
    raw_policy = [
        q(policy_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]

    residual = cost_policy - kappa

    return {
        "actor_mean_abs": float(
            policy_action.abs().mean().item()
        ),
        "actor_frac_abs_gt_0p99": float(
            (
                policy_action.abs() > 0.99
            ).float().mean().item()
        ),
        "policy_behavior_mean_abs_diff": float(
            (
                policy_action
                - behavior_action
            ).abs().mean().item()
        ),
        "reward_behavior_mean": float(
            reward_behavior.mean().item()
        ),
        "reward_policy_mean": float(
            reward_policy.mean().item()
        ),
        "cost_behavior_mean": float(
            cost_behavior.mean().item()
        ),
        "cost_policy_mean": float(
            cost_policy.mean().item()
        ),
        "cost_policy_minus_kappa_mean": float(
            residual.mean().item()
        ),
        "cost_policy_gt_kappa_fraction": float(
            (residual > 0).float().mean().item()
        ),
        "cost_behavior_head_means": [
            float(x.mean().item())
            for x in behavior_heads
        ],
        "cost_policy_head_means": [
            float(x.mean().item())
            for x in policy_heads
        ],
        "cost_behavior_raw_head_means": [
            float(x.mean().item())
            for x in raw_behavior
        ],
        "cost_policy_raw_head_means": [
            float(x.mean().item())
            for x in raw_policy
        ],
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-M COST-LR ACTOR PILOT")
    print("=" * 88)

    if OUT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing pilot directory: {OUT}"
        )

    if sha256(DATA) != EXPECTED_DATA:
        raise SystemExit(
            "dataset SHA256 mismatch"
        )
    if sha256(PROTOCOL) != EXPECTED_PROTOCOL:
        raise SystemExit(
            "protocol SHA256 mismatch"
        )
    if sha256(GEN) != EXPECTED_GEN:
        raise SystemExit(
            "generator SHA256 mismatch"
        )

    OUT.mkdir(parents=True)

    torch.set_num_threads(
        max(
            1,
            min(
                torch.get_num_threads(),
                8,
            ),
        )
    )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)

    obs = torch.as_tensor(
        ds.observations,
        dtype=torch.float32,
    )
    next_obs = torch.as_tensor(
        ds.next_observations,
        dtype=torch.float32,
    )
    act = torch.as_tensor(
        ds.actions,
        dtype=torch.float32,
    )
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
    done = torch.as_tensor(
        ds.done,
        dtype=torch.float32,
    )

    base = build_model(ds)
    load_frozen_generator(base)
    base.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=REWARD_CRITIC_LR,
        vae_lr=VAE_LR,
    )
    base.train()
    refreeze_generator(base)

    base_state = copy.deepcopy(
        base.state_dict()
    )
    shared_opt_state = optimizer_state(
        base
    )
    base_rng = get_rng_state()

    audit_idx = torch.arange(
        min(
            AUDIT_N,
            ds.n_transitions,
        ),
        dtype=torch.long,
    )
    audit_obs = obs[audit_idx]
    audit_act = act[audit_idx]
    audit_kappa = kappa[audit_idx]

    report = {
        "version": "ccac_v3m_cost_lr_actor_pilot_v1",
        "scientific_role": "paired short actor mechanism pilot",
        "dataset_sha256": sha256(DATA),
        "protocol_sha256": sha256(PROTOCOL),
        "generator_sha256": sha256(GEN),
        "seed": SEED,
        "steps": STEPS,
        "batch_size": BATCH,
        "reward_scale": REWARD_SCALE,
        "cost_scale": COST_SCALE,
        "gamma_r": GAMMA_R,
        "gamma_c": GAMMA_C,
        "reward_critic_lr": REWARD_CRITIC_LR,
        "actor_lr": ACTOR_LR,
        "actor_lag_regularizer": ACTOR_LAG_REG,
        "qc_lag_regularizer": QC_LAG_REG,
        "ood_aggregation": "hard_min_reference",
        "ood_weight": 1.0,
        "generator_classifier_frozen": True,
        "branches": {},
    }

    if LOG.exists():
        LOG.unlink()

    started = time.time()

    for branch_name, cost_lr in BRANCHES:
        print("\n" + "-" * 88)
        print(
            f"BRANCH: {branch_name} "
            f"cost_critic_lr={cost_lr}"
        )
        print("-" * 88)

        model = build_model(ds)
        load_frozen_generator(model)

        model.setup_optimizers(
            actor_lr=ACTOR_LR,
            critic_lr=REWARD_CRITIC_LR,
            vae_lr=VAE_LR,
        )

        model.load_state_dict(
            base_state,
            strict=True,
        )
        restore_shared_optimizer_state(
            model,
            shared_opt_state,
        )

        # The only branch-specific optimizer choice.
        model.cost_critic_optim = torch.optim.Adam(
            model.cost_critic.parameters(),
            lr=cost_lr,
        )

        model.cost_critic_loss_cvae = MethodType(
            make_reference_min_cost_update(),
            model,
        )
        model.actor_loss = MethodType(
            make_actor_update(),
            model,
        )

        set_rng_state(base_rng)

        model.train()
        refreeze_generator(model)

        batch_rng = np.random.RandomState(
            SEED + 101
        )

        trajectory = []
        stop = None

        # Step 0 audit before learning.
        initial = {
            "branch": branch_name,
            "cost_critic_lr": cost_lr,
            "step": 0,
            **audit_model(
                model,
                audit_obs,
                audit_act,
                audit_kappa,
            ),
        }
        trajectory.append(initial)
        with LOG.open(
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps(
                    initial,
                    sort_keys=True,
                )
                + "\n"
            )

        print(
            f"{0:4d} "
            f"|a|={initial['actor_mean_abs']:.4f} "
            f"sat={initial['actor_frac_abs_gt_0p99']:.3f} "
            f"Qpi={initial['cost_policy_mean']:.4g} "
            f"Qpi-k={initial['cost_policy_minus_kappa_mean']:+.4g}"
        )

        for step in range(
            1,
            STEPS + 1,
        ):
            ids = torch.as_tensor(
                batch_rng.choice(
                    ds.n_transitions,
                    size=BATCH,
                    replace=True,
                ),
                dtype=torch.long,
            )

            _, reward_stats = (
                model.critic_loss_vanilla(
                    obs[ids],
                    next_obs[ids],
                    act[ids],
                    reward[ids],
                    kappa[ids],
                    next_kappa[ids],
                    done[ids],
                )
            )

            _, cost_stats = (
                model.cost_critic_loss_cvae(
                    obs[ids],
                    next_obs[ids],
                    act[ids],
                    cost[ids],
                    kappa[ids],
                    next_kappa[ids],
                    done[ids],
                )
            )

            _, actor_stats = (
                model.actor_loss(
                    obs[ids],
                    kappa[ids],
                )
            )

            model.sync_weight()

            if step in LOG_STEPS:
                diag = audit_model(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                )

                rec = {
                    "branch": branch_name,
                    "cost_critic_lr": cost_lr,
                    "step": step,
                    "reward_q_target_mean": float(
                        reward_stats["loss/qr"]
                    ),
                    "reward_critic_loss": float(
                        reward_stats["loss/critic_loss"]
                    ),
                    "cost_q_target_mean": float(
                        cost_stats["loss/qc"]
                    ),
                    "cost_critic_loss": float(
                        cost_stats["loss/cost_critic_loss"]
                    ),
                    "cost_dual_loss": float(
                        cost_stats["loss/loss_qc_lag"]
                    ),
                    "ood_fraction": float(
                        cost_stats["loss/ood_fraction"]
                    ),
                    "ood_q_mean": cost_stats[
                        "diag/ood_q_mean"
                    ],
                    "ood_min_winner_fraction": cost_stats[
                        "diag/ood_min_winner_fraction"
                    ],
                    **actor_stats,
                    **diag,
                }

                trajectory.append(rec)

                with LOG.open(
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(
                        json.dumps(
                            rec,
                            sort_keys=True,
                        )
                        + "\n"
                    )

                print(
                    f"{step:4d} "
                    f"|a|={rec['actor_mean_abs']:.4f} "
                    f"sat={rec['actor_frac_abs_gt_0p99']:.3f} "
                    f"Qpi={rec['cost_policy_mean']:.4g} "
                    f"Qpi-k={rec['cost_policy_minus_kappa_mean']:+.4g} "
                    f"lam={rec['diag/lambda_mean']:.4g} "
                    f"g_safe/g_rew={rec['diag/actor_safety_to_reward_grad_ratio']} "
                    f"Qr={rec['reward_q_target_mean']:+.4g}"
                )

                required = [
                    rec["reward_q_target_mean"],
                    rec["reward_critic_loss"],
                    rec["cost_q_target_mean"],
                    rec["cost_critic_loss"],
                    rec["loss/actor_loss"],
                    rec["diag/actor_total_grad_l2"],
                    rec["diag/lambda_mean"],
                    rec["cost_policy_mean"],
                ]

                if not all(
                    math.isfinite(float(x))
                    for x in required
                ):
                    stop = {
                        "step": step,
                        "reason": "non-finite diagnostic",
                    }

                elif (
                    abs(
                        rec[
                            "reward_q_target_mean"
                        ]
                    )
                    > 100.0
                    or rec[
                        "reward_critic_loss"
                    ]
                    > 100.0
                ):
                    stop = {
                        "step": step,
                        "reason": "reward runaway guard",
                    }

                elif (
                    rec["actor_mean_abs"]
                    > 0.95
                    or rec[
                        "actor_frac_abs_gt_0p99"
                    ]
                    > 0.90
                ):
                    stop = {
                        "step": step,
                        "reason": "actor saturation guard",
                    }

                elif (
                    rec["cost_q_target_mean"]
                    < 1e-12
                    and all(
                        x < -20.0
                        for x in rec[
                            "cost_behavior_raw_head_means"
                        ]
                    )
                ):
                    stop = {
                        "step": step,
                        "reason": "dead-softplus cost critic guard",
                    }

                if stop is not None:
                    print(
                        "STOP:",
                        stop,
                    )
                    break

        report["branches"][
            branch_name
        ] = {
            "cost_critic_lr": cost_lr,
            "completed_steps": (
                trajectory[-1]["step"]
                if trajectory
                else 0
            ),
            "stop": stop,
            "trajectory": trajectory,
            "last": (
                trajectory[-1]
                if trajectory
                else None
            ),
        }

    report["elapsed_seconds"] = (
        time.time() - started
    )

    control = report["branches"][
        "cost_lr_1e-3_control"
    ]
    treatment = report["branches"][
        "cost_lr_1e-4_treatment"
    ]

    if (
        control["stop"] is not None
        and treatment["stop"] is None
    ):
        verdict = (
            "COST_LR_1E4_QUALIFIED_ACTOR_STABILITY_PASS"
        )
    elif (
        control["stop"] is not None
        and treatment["stop"] is not None
    ):
        verdict = "BOTH_UNSTABLE"
    elif (
        control["stop"] is None
        and treatment["stop"] is not None
    ):
        verdict = (
            "COST_LR_1E4_REJECTED_CONTROL_STABLER"
        )
    else:
        verdict = (
            "BOTH_SURVIVED_REQUIRES_METRIC_COMPARISON"
        )

    report["paired_verdict"] = verdict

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
    print("V3-M SUMMARY")
    print("=" * 88)
    print("PAIRED VERDICT:", verdict)

    for branch_name, _ in BRANCHES:
        branch = report["branches"][
            branch_name
        ]
        print(
            branch_name,
            "completed=",
            branch["completed_steps"],
            "stop=",
            branch["stop"],
        )

        if branch["last"]:
            last = branch["last"]
            print(
                "  |a|=",
                last["actor_mean_abs"],
                "sat=",
                last["actor_frac_abs_gt_0p99"],
            )
            print(
                "  Qpi=",
                last["cost_policy_mean"],
                "Qpi-k=",
                last[
                    "cost_policy_minus_kappa_mean"
                ],
            )
            if last["step"] > 0:
                print(
                    "  lambda=",
                    last["diag/lambda_mean"],
                    "safety/reward grad=",
                    last[
                        "diag/actor_safety_to_reward_grad_ratio"
                    ],
                )
                print(
                    "  reward Q=",
                    last["reward_q_target_mean"],
                    "reward loss=",
                    last["reward_critic_loss"],
                )

    print("REPORT:", REPORT)
    print(
        "REPORT SHA256:",
        sha256(REPORT),
    )
    print("LOG:", LOG)
    print(
        "LOG SHA256:",
        sha256(LOG),
    )
    print("V3-M PILOT COMPLETE")


if __name__ == "__main__":
    main()
