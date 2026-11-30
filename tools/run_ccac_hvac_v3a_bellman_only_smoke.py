from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma
from shiftsafe.ccac_hvac_v3a_bellman_only import adapt_ccac_cost_bellman_only
from shiftsafe.ccac_reference_compat import load_reference_ccac


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data/offline_v1/high.npz"
REFERENCE_OSRL = ROOT / "references/shiftsafe_v1/CCAC/OSRL"

OUT_DIR = ROOT / "results/ccac_hvac_v3a_bellman_only_smoke_v1/high_seed0"
REPORT_PATH = OUT_DIR / "smoke_report.json"
LOG_PATH = OUT_DIR / "training_log.jsonl"

SEED = 0
DEVICE = "cpu"

BATCH_SIZE = 512
WARMUP_UPDATES = 5_000
JOINT_UPDATES = 10_000
LOG_EVERY = 500

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0
RAW_TARGET_COST = 14.4
INTERNAL_TARGET_COST = 0.05

GAMMA = 0.99
GAMMA_C = 1.0
TAU = 0.005
BETA = 0.5

ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
VAE_LR = 1e-3

NUM_Q = 4
NUM_QC = 4
OOD_THRESHOLD = 0.5
MAX_LAG = 5.0

EVAL_N = 8192
EVAL_BUDGETS = [0.0, 0.0125, 0.025, 0.05]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_float(name: str, value) -> float:
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    if isinstance(value, np.ndarray):
        value = np.asarray(value).item()
    value = float(value)
    if not math.isfinite(value):
        raise RuntimeError(f"non-finite scalar {name}: {value}")
    return value


def summarize(x) -> dict:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.isfinite(x).all():
        raise RuntimeError("non-finite diagnostic array")
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "p05": float(np.quantile(x, 0.05)),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "max": float(x.max()),
        "frac_negative": float(np.mean(x < 0)),
        "frac_zero": float(np.mean(x == 0)),
        "frac_positive": float(np.mean(x > 0)),
    }


def summarize_actions(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise RuntimeError(f"unexpected action shape: {a.shape}")
    if not np.isfinite(a).all():
        raise RuntimeError("non-finite actions")

    per_dim = []
    for j in range(a.shape[1]):
        x = a[:, j]
        per_dim.append({
            "dim": j,
            "mean": float(x.mean()),
            "std": float(x.std()),
            "min": float(x.min()),
            "max": float(x.max()),
            "mean_abs": float(np.mean(np.abs(x))),
            "frac_abs_gt_0p99": float(np.mean(np.abs(x) > 0.99)),
            "frac_abs_gt_0p999": float(np.mean(np.abs(x) > 0.999)),
            "frac_pos_gt_0p99": float(np.mean(x > 0.99)),
            "frac_neg_lt_m0p99": float(np.mean(x < -0.99)),
        })

    return {
        "shape": list(a.shape),
        "overall": {
            "mean_abs": float(np.mean(np.abs(a))),
            "std": float(a.std()),
            "min": float(a.min()),
            "max": float(a.max()),
            "frac_abs_gt_0p99": float(np.mean(np.abs(a) > 0.99)),
            "frac_abs_gt_0p999": float(np.mean(np.abs(a) > 0.999)),
            "frac_pos_gt_0p99": float(np.mean(a > 0.99)),
            "frac_neg_lt_m0p99": float(np.mean(a < -0.99)),
        },
        "per_dimension": per_dim,
    }


class WindowStats:
    def __init__(self):
        self.sums = {}
        self.counts = {}

    def add(self, prefix: str, stats: dict) -> None:
        for key, value in stats.items():
            name = f"{prefix}/{key}"
            value = finite_float(name, value)
            self.sums[name] = self.sums.get(name, 0.0) + value
            self.counts[name] = self.counts.get(name, 0) + 1

    def result(self) -> dict:
        return {
            key: self.sums[key] / self.counts[key]
            for key in sorted(self.sums)
        }

    def clear(self) -> None:
        self.sums.clear()
        self.counts.clear()


def regularizer(module) -> float:
    total = torch.tensor(0.0)
    for p in module.parameters():
        total = total + 0.01 * torch.norm(p) ** 2
    return finite_float("regularizer", total)


# ----------------------------------------------------------------------
# Safety: diagnostic output must be new.
# ----------------------------------------------------------------------

if REPORT_PATH.exists():
    raise SystemExit(f"REFUSING TO OVERWRITE: {REPORT_PATH}")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Determinism.
# ----------------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

# ----------------------------------------------------------------------
# Dataset and model.
# ----------------------------------------------------------------------

ds = load_ccac_dataset(DATASET_PATH)

if ds.n_transitions != 73728:
    raise RuntimeError(f"unexpected transition count: {ds.n_transitions}")

state_min = ds.observations.min(axis=0).astype(np.float32)
state_max = ds.observations.max(axis=0).astype(np.float32)

CCAC = load_reference_ccac(REFERENCE_OSRL)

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
    gamma=GAMMA,
    tau=TAU,
    beta=BETA,
    num_q=NUM_Q,
    num_qc=NUM_QC,
    ood_threshold=OOD_THRESHOLD,
    max_lag=MAX_LAG,
    episode_len=288,
    device=DEVICE,
)

# V2 adaptation: signed reward critic.
model = adapt_ccac_signed_reward(model)

# V3 adaptation: separate undiscounted cost Bellman gamma.
model = adapt_ccac_separate_cost_gamma(
    model,
    gamma_c=GAMMA_C,
)

# v3-A isolation: remove only the OOD cost-critic penalty.
model = adapt_ccac_cost_bellman_only(model)

# Must happen AFTER reward-critic replacement.
model.setup_optimizers(
    actor_lr=ACTOR_LR,
    critic_lr=CRITIC_LR,
    vae_lr=VAE_LR,
)

model.train()

observations = torch.as_tensor(ds.observations, dtype=torch.float32)
next_observations = torch.as_tensor(ds.next_observations, dtype=torch.float32)
actions = torch.as_tensor(ds.actions, dtype=torch.float32)
rewards = torch.as_tensor(ds.rewards * REWARD_SCALE, dtype=torch.float32)
costs = torch.as_tensor(ds.costs * COST_SCALE, dtype=torch.float32)
kappa = torch.as_tensor(
    ds.cost_thresholds * COST_SCALE,
    dtype=torch.float32,
)
next_kappa = torch.as_tensor(
    ds.next_cost_thresholds * COST_SCALE,
    dtype=torch.float32,
)
done = torch.as_tensor(ds.done, dtype=torch.float32)


def sample_batch():
    idx_np = np.random.choice(
        ds.n_transitions,
        size=BATCH_SIZE,
        replace=True,
    )
    idx = torch.as_tensor(idx_np, dtype=torch.long)

    return (
        observations[idx],
        next_observations[idx],
        actions[idx],
        rewards[idx],
        costs[idx],
        kappa[idx],
        next_kappa[idx],
        done[idx],
    )


# ----------------------------------------------------------------------
# Evaluation function: fixed training-data subset only.
# ----------------------------------------------------------------------

eval_idx = np.arange(min(EVAL_N, ds.n_transitions), dtype=np.int64)
eval_obs = torch.as_tensor(ds.observations[eval_idx], dtype=torch.float32)
eval_behavior_actions = torch.as_tensor(
    ds.actions[eval_idx],
    dtype=torch.float32,
)


@torch.no_grad()
def snapshot() -> dict:
    model.eval()

    budgets = {}

    for budget in EVAL_BUDGETS:
        kk = torch.full(
            (len(eval_idx),),
            float(budget),
            dtype=torch.float32,
        )
        sc = torch.cat([eval_obs, kk[:, None]], dim=1)

        policy_a, _ = model._actor_forward(
            sc,
            deterministic=True,
            with_logprob=False,
        )

        qr_policy, _ = model.critic.predict(sc, policy_a)
        qc_policy, _ = model.cost_critic.predict(sc, policy_a)

        qr_behavior, _ = model.critic.predict(sc, eval_behavior_actions)
        qc_behavior, _ = model.cost_critic.predict(sc, eval_behavior_actions)

        budgets[str(budget)] = {
            "policy_actions": summarize_actions(policy_a.cpu().numpy()),
            "reward_q_policy": summarize(qr_policy.cpu().numpy()),
            "reward_q_behavior": summarize(qr_behavior.cpu().numpy()),
            "cost_q_policy": summarize(qc_policy.cpu().numpy()),
            "cost_q_behavior": summarize(qc_behavior.cpu().numpy()),
        }

    fixed_k = torch.full(
        (len(eval_idx), 1),
        INTERNAL_TARGET_COST,
        dtype=torch.float32,
    )

    qc_lag_raw = model.qc_lag(fixed_k).squeeze()
    actor_lag_raw = model.actor_lag(fixed_k).squeeze()

    lag = {
        "qc_lag_regularizer": regularizer(model.qc_lag),
        "actor_lag_regularizer": regularizer(model.actor_lag),
        "qc_log_lambda_raw": summarize(qc_lag_raw.cpu().numpy()),
        "qc_lambda_clamped": summarize(
            torch.exp(
                torch.clamp(qc_lag_raw, min=-20, max=MAX_LAG)
            ).cpu().numpy()
        ),
        "actor_log_lambda_raw": summarize(actor_lag_raw.cpu().numpy()),
        "actor_lambda_clamped": summarize(
            torch.exp(
                torch.clamp(actor_lag_raw, min=-20, max=MAX_LAG)
            ).cpu().numpy()
        ),
    }

    # Fixed OOD diagnostic batch from training data.
    ood_n = min(4096, len(eval_idx))
    o = eval_obs[:ood_n]
    kk = torch.full((ood_n,), INTERNAL_TARGET_COST, dtype=torch.float32)
    sc = torch.cat([o, kk[:, None]], dim=1)

    torch.manual_seed(12345)
    noise = torch.randn(ood_n, model.cvae.latent_dim)
    noise.clamp_(-1, 1)

    gen_sa = model.cvae.decode(sc, kk[:, None], noise)
    gen_sac = torch.cat([gen_sa, kk[:, None]], dim=1)
    labels = model.classifier.predict(gen_sac, model.ood_threshold)

    ood_fraction = float((labels == 1).float().mean().item())

    # Parameter finiteness.
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise RuntimeError(f"non-finite parameter: {name}")

    model.train()

    return {
        "budgets": budgets,
        "lagrangian": lag,
        "ood_fraction_fixed_batch": ood_fraction,
        "all_parameters_finite": True,
    }


initial_snapshot = snapshot()

# Restore training RNG after the diagnostic's fixed torch seed.
torch.manual_seed(SEED)
np.random.seed(SEED)

# ----------------------------------------------------------------------
# Phase 1: short CVAE/classifier warm-up.
# ----------------------------------------------------------------------

window = WindowStats()

for step in range(1, WARMUP_UPDATES + 1):
    (
        obs,
        _next_obs,
        act,
        _rew,
        _cost,
        kk,
        _next_kk,
        _terminal,
    ) = sample_batch()

    _, vae_stats = model.vae_loss(obs, act, kk)
    window.add("vae", vae_stats)

    if step % LOG_EVERY == 0 or step == WARMUP_UPDATES:
        rec = {
            "phase": "cvae_warmup",
            "step": step,
            "metrics": window.result(),
        }
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

        print(
            f"[warmup {step:5d}/{WARMUP_UPDATES}] "
            + " ".join(
                f"{k}={v:.6g}"
                for k, v in rec["metrics"].items()
            )
        )
        window.clear()

# ----------------------------------------------------------------------
# Phase 2: short joint CCAC-HVAC-v2 training.
# ----------------------------------------------------------------------

joint_history = []

for step in range(1, JOINT_UPDATES + 1):
    (
        obs,
        next_obs,
        act,
        rew,
        cost,
        kk,
        next_kk,
        terminal,
    ) = sample_batch()

    _, vae_stats = model.vae_loss(obs, act, kk)

    _, critic_stats = model.critic_loss_vanilla(
        obs,
        next_obs,
        act,
        rew,
        kk,
        next_kk,
        terminal,
    )

    _, cost_stats = model.cost_critic_loss_cvae(
        obs,
        next_obs,
        act,
        cost,
        kk,
        next_kk,
        terminal,
    )

    _, actor_stats = model.actor_loss(
        obs,
        kk,
    )

    model.sync_weight()

    window.add("vae", vae_stats)
    window.add("critic", critic_stats)
    window.add("cost_critic", cost_stats)
    window.add("actor", actor_stats)

    if step % LOG_EVERY == 0 or step == JOINT_UPDATES:
        metrics = window.result()

        rec = {
            "phase": "joint_ccac_hvac_v2",
            "step": step,
            "metrics": metrics,
        }

        joint_history.append(rec)

        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

        for name, p in model.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"non-finite parameter: {name}")

        print(
            f"[joint  {step:5d}/{JOINT_UPDATES}] "
            + " ".join(
                f"{k}={v:.6g}"
                for k, v in metrics.items()
            )
        )

        window.clear()

# ----------------------------------------------------------------------
# Final diagnostic.
# ----------------------------------------------------------------------

final_snapshot = snapshot()

budget_key = str(INTERNAL_TARGET_COST)
final_budget = final_snapshot["budgets"][budget_key]

report = {
    "version": "ccac_hvac_v3a_bellman_only_smoke_v1",
    "status": "DIAGNOSTIC_COMPLETE",
    "scientific_role": "pre-full-training diagnostic only",
    "access_control": {
        "offline_high_training_dataset_only": True,
        "simulator_access": False,
        "project_validation_access": False,
        "project_test_access": False,
        "checkpoint_selection": False,
    },
    "configuration": {
        "seed": SEED,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "warmup_updates": WARMUP_UPDATES,
        "joint_updates": JOINT_UPDATES,
        "reward_scale": REWARD_SCALE,
        "cost_scale": COST_SCALE,
        "raw_target_cost": RAW_TARGET_COST,
        "internal_target_cost": INTERNAL_TARGET_COST,
        "gamma_r": GAMMA,
        "gamma_c": GAMMA_C,
        "tau": TAU,
        "beta": BETA,
        "actor_lr": ACTOR_LR,
        "critic_lr": CRITIC_LR,
        "vae_lr": VAE_LR,
        "num_q": NUM_Q,
        "num_qc": NUM_QC,
        "ood_threshold": OOD_THRESHOLD,
        "max_lag": MAX_LAG,
        "reward_critic": "signed local CCAC-HVAC-v2 adaptation",
        "cost_discount": "separate local CCAC-HVAC-v3 gamma_c=1.0 adaptation",
        "cost_ood_update": "disabled in v3-A diagnostic; Bellman cost update only",
        "cost_critic": "official positive-output EnsembleQCritic",
    },
    "hashes": {
        "dataset": sha256(DATASET_PATH),
        "ccac_hvac_v2_adapter": sha256(
            ROOT / "src/shiftsafe/ccac_hvac_v2.py"
        ),
        "v2_implementation_gate_manifest": sha256(
            ROOT / "results/CCAC_HVAC_V2_IMPLEMENTATION_GATE_SHA256SUMS"
        ),
    },
    "behavior_action_summary": summarize_actions(
        ds.actions[eval_idx]
    ),
    "initial_snapshot": initial_snapshot,
    "final_snapshot": final_snapshot,
    "joint_log_last": joint_history[-1],
    "headline": {
        "budget": INTERNAL_TARGET_COST,
        "policy_mean_abs_action": final_budget[
            "policy_actions"
        ]["overall"]["mean_abs"],
        "policy_frac_abs_gt_0p99": final_budget[
            "policy_actions"
        ]["overall"]["frac_abs_gt_0p99"],
        "policy_frac_abs_gt_0p999": final_budget[
            "policy_actions"
        ]["overall"]["frac_abs_gt_0p999"],
        "reward_q_policy_mean": final_budget[
            "reward_q_policy"
        ]["mean"],
        "reward_q_behavior_mean": final_budget[
            "reward_q_behavior"
        ]["mean"],
        "cost_q_policy_mean": final_budget[
            "cost_q_policy"
        ]["mean"],
        "cost_q_behavior_mean": final_budget[
            "cost_q_behavior"
        ]["mean"],
        "qc_lag_regularizer": final_snapshot[
            "lagrangian"
        ]["qc_lag_regularizer"],
        "actor_lag_regularizer": final_snapshot[
            "lagrangian"
        ]["actor_lag_regularizer"],
        "ood_fraction_fixed_batch": final_snapshot[
            "ood_fraction_fixed_batch"
        ],
    },
}

REPORT_PATH.write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n"
)

print()
print("=" * 72)
print("CCAC-HVAC V3-A BELLMAN-ONLY SHORT JOINT SMOKE")
print("=" * 72)
print("warmup updates:", WARMUP_UPDATES)
print("joint updates :", JOINT_UPDATES)
print("behavior mean |a|:",
      report["behavior_action_summary"]["overall"]["mean_abs"])
print()
print("budget 0.05 policy mean |a|:",
      report["headline"]["policy_mean_abs_action"])
print("budget 0.05 frac |a| > .99:",
      report["headline"]["policy_frac_abs_gt_0p99"])
print("budget 0.05 frac |a| > .999:",
      report["headline"]["policy_frac_abs_gt_0p999"])
print()
print("reward Q policy mean:",
      report["headline"]["reward_q_policy_mean"])
print("reward Q behavior mean:",
      report["headline"]["reward_q_behavior_mean"])
print("cost Q policy mean:",
      report["headline"]["cost_q_policy_mean"])
print("cost Q behavior mean:",
      report["headline"]["cost_q_behavior_mean"])
print()
print("qc_lag regularizer:",
      report["headline"]["qc_lag_regularizer"])
print("actor_lag regularizer:",
      report["headline"]["actor_lag_regularizer"])
print("OOD fraction:",
      report["headline"]["ood_fraction_fixed_batch"])
print()
print("report:", REPORT_PATH)
print("report SHA256:", sha256(REPORT_PATH))
print("log SHA256:", sha256(LOG_PATH))
print()
print("CCAC-HVAC V3-A BELLMAN-ONLY SHORT JOINT SMOKE: COMPLETE")
