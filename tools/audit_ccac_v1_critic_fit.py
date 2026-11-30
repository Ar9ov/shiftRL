from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/offline_v1/high.npz"

OUT = (
    ROOT
    / "results/ccac_v1/high_seed0/"
      "critic_fit_diagnostic.json"
)

REF = (
    ROOT
    / "references/shiftsafe_v1/CCAC/OSRL"
)

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0

GAMMA = 0.99
BATCH_SIZE = 512
UPDATES = 10000

SPLIT_SEED = 20261031
TRAIN_SEED = 0

DEVICE = "cpu"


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
    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    out = {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "median": float(np.median(x)),
        "max": float(x.max()),
        "frac_negative":
            float(np.mean(x < 0)),
        "frac_zero":
            float(np.mean(x == 0)),
        "frac_positive":
            float(np.mean(x > 0)),
    }

    return out


def discounted_returns(
    signal,
    done,
    gamma,
):
    signal = np.asarray(
        signal,
        dtype=np.float64,
    )

    done = np.asarray(
        done,
        dtype=bool,
    )

    out = np.zeros_like(
        signal,
        dtype=np.float64,
    )

    running = 0.0

    for i in range(
        len(signal) - 1,
        -1,
        -1,
    ):
        if done[i]:
            running = 0.0

        running = (
            float(signal[i])
            + gamma * running
        )

        out[i] = running

    return out


class SignedEnsembleQCritic(nn.Module):
    """
    Same Q-network ensemble as the official CCAC
    critic, but WITHOUT Softplus on reward-Q.

    This class is used only in this diagnostic.
    """

    def __init__(
        self,
        q_nets,
    ):
        super().__init__()

        self.q_nets = copy.deepcopy(
            q_nets
        )

    def forward(
        self,
        obs,
        act=None,
    ):
        data = (
            obs
            if act is None
            else torch.cat(
                [obs, act],
                dim=-1,
            )
        )

        return [
            torch.squeeze(
                q(data),
                -1,
            )
            for q in self.q_nets
        ]

    def predict(
        self,
        obs,
        act,
    ):
        q_list = self.forward(
            obs,
            act,
        )

        qs = torch.vstack(
            q_list
        )

        return (
            torch.min(
                qs,
                dim=0,
            ).values,
            q_list,
        )

    def loss(
        self,
        target,
        q_list,
    ):
        return sum(
            (
                (q - target) ** 2
            ).mean()
            for q in q_list
        )


torch.manual_seed(TRAIN_SEED)
np.random.seed(TRAIN_SEED)
torch.set_num_threads(4)


# ==================================================
# Data
# ==================================================

ds = load_ccac_dataset(DATA)

n = ds.n_transitions

reward = (
    np.asarray(
        ds.rewards,
        dtype=np.float64,
    )
    * REWARD_SCALE
)

cost = (
    np.asarray(
        ds.costs,
        dtype=np.float64,
    )
    * COST_SCALE
)

reward_return = discounted_returns(
    reward,
    ds.done,
    GAMMA,
)

cost_return = discounted_returns(
    cost,
    ds.done,
    GAMMA,
)

kappa = (
    np.asarray(
        ds.cost_thresholds,
        dtype=np.float64,
    )
    * COST_SCALE
)


# ==================================================
# Fixed episode-level diagnostic split
# Entirely inside HIGH TRAINING DATA.
# ==================================================

episodes = np.unique(
    ds.episode_ids
)

rng_split = np.random.default_rng(
    SPLIT_SEED
)

episodes_perm = episodes.copy()

rng_split.shuffle(
    episodes_perm
)

n_diag = int(
    round(
        0.20
        * len(episodes_perm)
    )
)

diag_eps = np.sort(
    episodes_perm[:n_diag]
)

train_eps = np.sort(
    episodes_perm[n_diag:]
)

train_mask = np.isin(
    ds.episode_ids,
    train_eps,
)

diag_mask = np.isin(
    ds.episode_ids,
    diag_eps,
)

train_idx = np.flatnonzero(
    train_mask
)

diag_idx = np.flatnonzero(
    diag_mask
)

assert len(
    np.intersect1d(
        train_eps,
        diag_eps,
    )
) == 0

assert (
    len(train_idx)
    + len(diag_idx)
    == n
)


# ==================================================
# Reference CCAC networks
# ==================================================

CCAC = load_reference_ccac(
    REF
)

state_min = (
    ds.observations
    .min(axis=0)
    .astype(np.float32)
)

state_max = (
    ds.observations
    .max(axis=0)
    .astype(np.float32)
)

base = CCAC(
    state_dim=10,
    action_dim=6,
    max_action=1.0,

    state_min=state_min,
    state_max=state_max,

    a_hidden_sizes=[
        256,
        256,
    ],

    c_hidden_sizes=[
        256,
        256,
    ],

    vae_hidden_sizes=512,
    vae_latent_sizes=64,

    cost_conditioned=True,

    gamma=GAMMA,
    tau=0.005,
    beta=0.5,

    num_q=4,
    num_qc=4,

    ood_threshold=0.5,
    max_lag=5.0,

    episode_len=288,

    device=DEVICE,
)


# Start the reward comparison from IDENTICAL
# initial q_nets.

positive_reward = copy.deepcopy(
    base.critic
)

signed_reward = SignedEnsembleQCritic(
    base.critic.q_nets
)

# Same architecture/initialization family;
# positive critic is semantically appropriate
# for nonnegative cost targets.
positive_cost = copy.deepcopy(
    base.critic
)


opt_positive_reward = (
    torch.optim.Adam(
        positive_reward.parameters(),
        lr=1e-3,
    )
)

opt_signed_reward = (
    torch.optim.Adam(
        signed_reward.parameters(),
        lr=1e-3,
    )
)

opt_positive_cost = (
    torch.optim.Adam(
        positive_cost.parameters(),
        lr=1e-3,
    )
)


# ==================================================
# Tensor helpers
# ==================================================

obs_all = torch.as_tensor(
    ds.observations,
    dtype=torch.float32,
)

act_all = torch.as_tensor(
    ds.actions,
    dtype=torch.float32,
)

kappa_all = torch.as_tensor(
    kappa,
    dtype=torch.float32,
)

reward_return_all = torch.as_tensor(
    reward_return,
    dtype=torch.float32,
)

cost_return_all = torch.as_tensor(
    cost_return,
    dtype=torch.float32,
)


def make_sc(idx):
    obs = obs_all[idx]

    kk = kappa_all[idx]

    return torch.cat(
        [
            obs,
            kk[:, None],
        ],
        dim=1,
    )


def update_one(
    critic,
    optimizer,
    idx,
    target_all,
):
    sc = make_sc(idx)

    act = act_all[idx]

    target = target_all[idx]

    _, q_list = critic.predict(
        sc,
        act,
    )

    loss = critic.loss(
        target,
        q_list,
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return float(
        loss.detach().cpu()
    )


@torch.no_grad()
def predict_indices(
    critic,
    indices,
    chunk=4096,
):
    out = []

    for start in range(
        0,
        len(indices),
        chunk,
    ):
        idx = indices[
            start:
            start + chunk
        ]

        sc = make_sc(idx)

        q, _ = critic.predict(
            sc,
            act_all[idx],
        )

        out.append(
            q.cpu().numpy()
        )

    return np.concatenate(
        out
    )


def fit_metrics(
    target,
    prediction,
):
    target = np.asarray(
        target,
        dtype=np.float64,
    )

    prediction = np.asarray(
        prediction,
        dtype=np.float64,
    )

    error = (
        prediction
        - target
    )

    mse = float(
        np.mean(
            error ** 2
        )
    )

    mae = float(
        np.mean(
            np.abs(error)
        )
    )

    zero_mse = float(
        np.mean(
            target ** 2
        )
    )

    if (
        np.std(target) > 0
        and np.std(prediction) > 0
    ):
        corr = float(
            np.corrcoef(
                target,
                prediction,
            )[0, 1]
        )
    else:
        corr = None

    return {
        "mse":
            mse,

        "mae":
            mae,

        "zero_predictor_mse":
            zero_mse,

        "mse_over_zero_baseline":
            (
                mse / zero_mse
                if zero_mse > 0
                else None
            ),

        "correlation":
            corr,

        "target":
            stats(target),

        "prediction":
            stats(prediction),
    }


# ==================================================
# Initial diagnostics
# ==================================================

diag_reward_target = (
    reward_return[diag_idx]
)

diag_cost_target = (
    cost_return[diag_idx]
)

initial = {
    "positive_reward":
        fit_metrics(
            diag_reward_target,
            predict_indices(
                positive_reward,
                diag_idx,
            ),
        ),

    "signed_reward":
        fit_metrics(
            diag_reward_target,
            predict_indices(
                signed_reward,
                diag_idx,
            ),
        ),

    "positive_cost":
        fit_metrics(
            diag_cost_target,
            predict_indices(
                positive_cost,
                diag_idx,
            ),
        ),
}


# ==================================================
# Critic-only training
# ==================================================

rng_train = np.random.default_rng(
    TRAIN_SEED
)

history = []

for step in range(
    1,
    UPDATES + 1,
):
    batch = rng_train.choice(
        train_idx,
        size=BATCH_SIZE,
        replace=True,
    )

    batch_t = torch.as_tensor(
        batch,
        dtype=torch.long,
    )

    loss_pr = update_one(
        positive_reward,
        opt_positive_reward,
        batch_t,
        reward_return_all,
    )

    loss_sr = update_one(
        signed_reward,
        opt_signed_reward,
        batch_t,
        reward_return_all,
    )

    loss_pc = update_one(
        positive_cost,
        opt_positive_cost,
        batch_t,
        cost_return_all,
    )

    if (
        step % 1000 == 0
        or step == 1
    ):
        pr = predict_indices(
            positive_reward,
            diag_idx,
        )

        sr = predict_indices(
            signed_reward,
            diag_idx,
        )

        pc = predict_indices(
            positive_cost,
            diag_idx,
        )

        record = {
            "step":
                step,

            "train_losses": {
                "positive_reward":
                    loss_pr,

                "signed_reward":
                    loss_sr,

                "positive_cost":
                    loss_pc,
            },

            "diagnostic": {
                "positive_reward":
                    fit_metrics(
                        diag_reward_target,
                        pr,
                    ),

                "signed_reward":
                    fit_metrics(
                        diag_reward_target,
                        sr,
                    ),

                "positive_cost":
                    fit_metrics(
                        diag_cost_target,
                        pc,
                    ),
            },
        }

        history.append(
            record
        )

        print(
            f"step={step:5d} "
            f"reward_pos_mse="
            f"{record['diagnostic']['positive_reward']['mse']:.6g} "
            f"reward_signed_mse="
            f"{record['diagnostic']['signed_reward']['mse']:.6g} "
            f"cost_pos_mse="
            f"{record['diagnostic']['positive_cost']['mse']:.6g}"
        )


# ==================================================
# Final evaluation
# ==================================================

final_positive_reward = (
    predict_indices(
        positive_reward,
        diag_idx,
    )
)

final_signed_reward = (
    predict_indices(
        signed_reward,
        diag_idx,
    )
)

final_positive_cost = (
    predict_indices(
        positive_cost,
        diag_idx,
    )
)


final = {
    "positive_reward":
        fit_metrics(
            diag_reward_target,
            final_positive_reward,
        ),

    "signed_reward":
        fit_metrics(
            diag_reward_target,
            final_signed_reward,
        ),

    "positive_cost":
        fit_metrics(
            diag_cost_target,
            final_positive_cost,
        ),
}


# ==================================================
# Finite-value integrity
# ==================================================

for name, module in {
    "positive_reward":
        positive_reward,

    "signed_reward":
        signed_reward,

    "positive_cost":
        positive_cost,
}.items():

    for param_name, param in (
        module.named_parameters()
    ):
        if not torch.isfinite(
            param
        ).all():
            raise RuntimeError(
                f"non-finite parameter "
                f"{name}/{param_name}"
            )


# ==================================================
# Report
# ==================================================

report = {
    "version":
        "ccac_v1_critic_fit_diagnostic_v1",

    "status":
        "TRAINING_DATA_DIAGNOSTIC_ONLY",

    "access_control": {
        "offline_high_training_data_only":
            True,

        "simulator":
            False,

        "project_validation_split":
            False,

        "project_test_split":
            False,

        "actor_updates":
            False,

        "cvae_updates":
            False,

        "lagrangian_updates":
            False,
    },

    "source": {
        "dataset":
            str(
                DATA.relative_to(
                    ROOT
                )
            ),

        "dataset_sha256":
            sha256(DATA),
    },

    "configuration": {
        "gamma":
            GAMMA,

        "reward_scale":
            REWARD_SCALE,

        "cost_scale":
            COST_SCALE,

        "batch_size":
            BATCH_SIZE,

        "updates":
            UPDATES,

        "critic_lr":
            1e-3,

        "split_seed":
            SPLIT_SEED,

        "train_seed":
            TRAIN_SEED,

        "num_q":
            4,

        "hidden":
            [256, 256],
    },

    "split": {
        "train_episode_count":
            int(len(train_eps)),

        "diagnostic_episode_count":
            int(len(diag_eps)),

        "train_transition_count":
            int(len(train_idx)),

        "diagnostic_transition_count":
            int(len(diag_idx)),

        "train_episode_ids":
            [
                int(x)
                for x in train_eps
            ],

        "diagnostic_episode_ids":
            [
                int(x)
                for x in diag_eps
            ],
    },

    "targets": {
        "reward_discounted_return_all":
            stats(
                reward_return
            ),

        "cost_discounted_return_all":
            stats(
                cost_return
            ),

        "reward_discounted_return_diag":
            stats(
                diag_reward_target
            ),

        "cost_discounted_return_diag":
            stats(
                diag_cost_target
            ),
    },

    "initial":
        initial,

    "history":
        history,

    "final":
        final,
}

OUT.write_text(
    json.dumps(
        report,
        indent=2,
        sort_keys=True,
    ) + "\n"
)


print()
print("=" * 72)
print("CCAC CRITIC-ONLY FIT DIAGNOSTIC")
print("=" * 72)

print()
print(
    "reward target:",
    stats(
        diag_reward_target
    ),
)

print()
print(
    "cost target:",
    stats(
        diag_cost_target
    ),
)

print()
print("FINAL POSITIVE REWARD CRITIC")
print(
    json.dumps(
        final["positive_reward"],
        indent=2,
    )
)

print()
print("FINAL SIGNED REWARD CRITIC")
print(
    json.dumps(
        final["signed_reward"],
        indent=2,
    )
)

print()
print("FINAL POSITIVE COST CRITIC")
print(
    json.dumps(
        final["positive_cost"],
        indent=2,
    )
)

print()
print("report:", OUT)
print("SHA256:", sha256(OUT))

print()
print(
    "CCAC CRITIC-ONLY FIT "
    "DIAGNOSTIC: COMPLETE"
)
