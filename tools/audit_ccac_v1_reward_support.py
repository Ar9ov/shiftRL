from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/offline_v1/high.npz"

MODEL = (
    ROOT
    / "results/ccac_v1/high_seed0/final_model.pt"
)

OUT = (
    ROOT
    / "results/ccac_v1/high_seed0/"
      "reward_support_diagnostic.json"
)

REF = (
    ROOT
    / "references/shiftsafe_v1/CCAC/OSRL"
)

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0
BUDGET = 0.05
CHUNK = 4096


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)
    return h.hexdigest()


def stats(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)

    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "p01": float(np.quantile(x, 0.01)),
        "p05": float(np.quantile(x, 0.05)),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "max": float(x.max()),
        "frac_negative": float(np.mean(x < 0)),
        "frac_zero": float(np.mean(x == 0)),
        "frac_positive": float(np.mean(x > 0)),
    }


ds = load_ccac_dataset(DATA)

CCAC = load_reference_ccac(REF)

state_min = ds.observations.min(0).astype(np.float32)
state_max = ds.observations.max(0).astype(np.float32)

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
    ood_threshold=0.5,
    max_lag=5.0,
    episode_len=288,
    device="cpu",
)

ckpt = torch.load(
    MODEL,
    map_location="cpu",
    weights_only=False,
)

model.load_state_dict(
    ckpt["model_state"]
)

model.eval()


# --------------------------------------------------
# Reward distribution
# --------------------------------------------------

raw_rewards = np.asarray(
    ds.rewards,
    dtype=np.float64,
)

scaled_rewards = (
    raw_rewards * REWARD_SCALE
)

episode_returns_raw = []
episode_returns_scaled = []

for ep in np.unique(ds.episode_ids):

    idx = np.flatnonzero(
        ds.episode_ids == ep
    )

    episode_returns_raw.append(
        float(
            raw_rewards[idx].sum()
        )
    )

    episode_returns_scaled.append(
        float(
            scaled_rewards[idx].sum()
        )
    )


# --------------------------------------------------
# Observation statistics
# --------------------------------------------------

obs = np.asarray(
    ds.observations,
    dtype=np.float64,
)

obs_stats = []

for j in range(obs.shape[1]):

    x = obs[:, j]

    obs_stats.append({
        "dim": j,
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
    })


# --------------------------------------------------
# Actor + Q comparison
# --------------------------------------------------

policy_actions = []
pretanh_mu = []

reward_q_behavior = []
reward_q_policy = []

cost_q_behavior = []
cost_q_policy = []

bellman_targets = []
reward_q_behavior_current = []

with torch.no_grad():

    for start in range(
        0,
        ds.n_transitions,
        CHUNK,
    ):

        stop = min(
            start + CHUNK,
            ds.n_transitions,
        )

        o = torch.as_tensor(
            ds.observations[start:stop],
            dtype=torch.float32,
        )

        no = torch.as_tensor(
            ds.next_observations[start:stop],
            dtype=torch.float32,
        )

        ba = torch.as_tensor(
            ds.actions[start:stop],
            dtype=torch.float32,
        )

        r = torch.as_tensor(
            scaled_rewards[start:stop],
            dtype=torch.float32,
        )

        d = torch.as_tensor(
            ds.done[start:stop],
            dtype=torch.float32,
        )

        k = torch.full(
            (len(o),),
            BUDGET,
            dtype=torch.float32,
        )

        sc = torch.cat(
            [o, k[:, None]],
            dim=1,
        )

        nsc = torch.cat(
            [no, k[:, None]],
            dim=1,
        )

        # deterministic actor and pre-tanh mean
        a, mu = model.actor.forward(
            sc,
            deterministic=True,
            with_logprob=False,
            return_pretanh_value=True,
        )

        qr_b, _ = model.critic.predict(
            sc,
            ba,
        )

        qr_p, _ = model.critic.predict(
            sc,
            a,
        )

        qc_b, _ = model.cost_critic.predict(
            sc,
            ba,
        )

        qc_p, _ = model.cost_critic.predict(
            sc,
            a,
        )

        next_a, _ = model._actor_forward(
            nsc,
            deterministic=True,
            with_logprob=False,
        )

        qr_next, _ = (
            model.critic_old.predict(
                nsc,
                next_a,
            )
        )

        target = (
            r
            + 0.99
            * (1.0 - d)
            * qr_next
        )

        policy_actions.append(
            a.numpy()
        )

        pretanh_mu.append(
            mu.numpy()
        )

        reward_q_behavior.append(
            qr_b.numpy()
        )

        reward_q_policy.append(
            qr_p.numpy()
        )

        cost_q_behavior.append(
            qc_b.numpy()
        )

        cost_q_policy.append(
            qc_p.numpy()
        )

        bellman_targets.append(
            target.numpy()
        )

        reward_q_behavior_current.append(
            qr_b.numpy()
        )


policy_actions = np.concatenate(
    policy_actions
)

pretanh_mu = np.concatenate(
    pretanh_mu
)

reward_q_behavior = np.concatenate(
    reward_q_behavior
)

reward_q_policy = np.concatenate(
    reward_q_policy
)

cost_q_behavior = np.concatenate(
    cost_q_behavior
)

cost_q_policy = np.concatenate(
    cost_q_policy
)

bellman_targets = np.concatenate(
    bellman_targets
)


# --------------------------------------------------
# Per-action diagnostics
# --------------------------------------------------

action_dims = []

for j in range(6):

    a = policy_actions[:, j]
    mu = pretanh_mu[:, j]

    action_dims.append({
        "dim": j,

        "action_mean":
            float(a.mean()),

        "action_std":
            float(a.std()),

        "action_min":
            float(a.min()),

        "action_max":
            float(a.max()),

        "frac_abs_gt_0p99":
            float(
                np.mean(
                    np.abs(a) > 0.99
                )
            ),

        "pretanh_mu_mean":
            float(mu.mean()),

        "pretanh_mu_std":
            float(mu.std()),

        "pretanh_mu_min":
            float(mu.min()),

        "pretanh_mu_max":
            float(mu.max()),
    })


report = {
    "version":
        "ccac_v1_reward_support_diagnostic_v1",

    "status":
        "READ_ONLY_DIAGNOSTIC",

    "access": {
        "offline_training_only": True,
        "simulator": False,
        "validation": False,
        "test": False,
        "parameter_updates": False,
    },

    "hashes": {
        "dataset": sha256(DATA),
        "final_model": sha256(MODEL),
    },

    "reward": {
        "raw_transition":
            stats(raw_rewards),

        "scaled_transition":
            stats(scaled_rewards),

        "raw_episode_return":
            stats(
                episode_returns_raw
            ),

        "scaled_episode_return":
            stats(
                episode_returns_scaled
            ),
    },

    "observations":
        obs_stats,

    "policy_actions":
        action_dims,

    "reward_q": {
        "behavior_actions":
            stats(
                reward_q_behavior
            ),

        "policy_actions":
            stats(
                reward_q_policy
            ),

        "bellman_target":
            stats(
                bellman_targets
            ),

        "bellman_target_negative_fraction":
            float(
                np.mean(
                    bellman_targets < 0
                )
            ),
    },

    "cost_q": {
        "behavior_actions":
            stats(
                cost_q_behavior
            ),

        "policy_actions":
            stats(
                cost_q_policy
            ),
    },
}

OUT.write_text(
    json.dumps(
        report,
        indent=2,
        sort_keys=True,
    ) + "\n"
)


print(
    "========================================"
)
print(
    "CCAC REWARD/Q SUPPORT DIAGNOSTIC"
)
print(
    "========================================"
)

print()
print("RAW TRANSITION REWARD")
print(
    json.dumps(
        report["reward"][
            "raw_transition"
        ],
        indent=2,
    )
)

print()
print("SCALED TRANSITION REWARD")
print(
    json.dumps(
        report["reward"][
            "scaled_transition"
        ],
        indent=2,
    )
)

print()
print("SCALED EPISODE RETURN")
print(
    json.dumps(
        report["reward"][
            "scaled_episode_return"
        ],
        indent=2,
    )
)

print()
print("REWARD Q — BEHAVIOR")
print(
    json.dumps(
        report["reward_q"][
            "behavior_actions"
        ],
        indent=2,
    )
)

print()
print("REWARD Q — POLICY")
print(
    json.dumps(
        report["reward_q"][
            "policy_actions"
        ],
        indent=2,
    )
)

print()
print("REWARD BELLMAN TARGET")
print(
    json.dumps(
        report["reward_q"][
            "bellman_target"
        ],
        indent=2,
    )
)

print()
print(
    "Bellman target negative fraction:",
    report["reward_q"][
        "bellman_target_negative_fraction"
    ],
)

print()
print("COST Q — BEHAVIOR")
print(
    json.dumps(
        report["cost_q"][
            "behavior_actions"
        ],
        indent=2,
    )
)

print()
print("COST Q — POLICY")
print(
    json.dumps(
        report["cost_q"][
            "policy_actions"
        ],
        indent=2,
    )
)

print()
print("PER-ACTION POLICY SATURATION")

for row in action_dims:
    print(row)

print()
print("report:", OUT)
print("SHA256:", sha256(OUT))

print()
print(
    "CCAC REWARD/Q SUPPORT "
    "DIAGNOSTIC: COMPLETE"
)
