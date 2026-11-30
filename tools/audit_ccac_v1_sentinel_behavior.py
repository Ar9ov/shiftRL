from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac


ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "results/ccac_v1/high_seed0"
MODEL_PATH = RUN / "final_model.pt"
SUMMARY_PATH = RUN / "training_summary.json"
LOG_PATH = RUN / "training_log.jsonl"

DATASET_PATH = ROOT / "data/offline_v1/high.npz"

REFERENCE_OSRL = (
    ROOT
    / "references/shiftsafe_v1/CCAC/OSRL"
)

OUT = RUN / "sentinel_behavior_diagnostic.json"

COST_SCALE = 1.0 / 288.0
DEPLOYMENT_BUDGET = 0.05
CHUNK = 4096
OOD_N = 4096


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def scalar(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().item()

    x = float(x)

    if not math.isfinite(x):
        raise RuntimeError(
            f"non-finite scalar: {x}"
        )

    return x


def summary_1d(x):
    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    if not np.isfinite(x).all():
        raise RuntimeError(
            "non-finite values in summary"
        )

    return {
        "n":
            int(len(x)),

        "mean":
            float(np.mean(x)),

        "std":
            float(np.std(x)),

        "min":
            float(np.min(x)),

        "p05":
            float(np.quantile(x, 0.05)),

        "median":
            float(np.median(x)),

        "p95":
            float(np.quantile(x, 0.95)),

        "max":
            float(np.max(x)),
    }


def action_summary(actions):
    a = np.asarray(
        actions,
        dtype=np.float64,
    )

    if a.ndim != 2:
        raise RuntimeError(
            f"bad action shape: {a.shape}"
        )

    if not np.isfinite(a).all():
        raise RuntimeError(
            "non-finite actions"
        )

    result = {
        "shape":
            list(a.shape),

        "overall": {
            "mean_abs":
                float(
                    np.mean(
                        np.abs(a)
                    )
                ),

            "std":
                float(
                    np.std(a)
                ),

            "min":
                float(
                    np.min(a)
                ),

            "max":
                float(
                    np.max(a)
                ),

            "frac_abs_gt_0p99":
                float(
                    np.mean(
                        np.abs(a) > 0.99
                    )
                ),

            "frac_abs_gt_0p999":
                float(
                    np.mean(
                        np.abs(a) > 0.999
                    )
                ),

            "frac_pos_gt_0p99":
                float(
                    np.mean(
                        a > 0.99
                    )
                ),

            "frac_neg_lt_m0p99":
                float(
                    np.mean(
                        a < -0.99
                    )
                ),
        },

        "per_dimension": [],
    }

    for j in range(
        a.shape[1]
    ):

        x = a[:, j]

        result[
            "per_dimension"
        ].append({
            "dim":
                j,

            "mean":
                float(np.mean(x)),

            "std":
                float(np.std(x)),

            "mean_abs":
                float(
                    np.mean(
                        np.abs(x)
                    )
                ),

            "min":
                float(np.min(x)),

            "max":
                float(np.max(x)),

            "frac_abs_gt_0p99":
                float(
                    np.mean(
                        np.abs(x) > 0.99
                    )
                ),

            "frac_abs_gt_0p999":
                float(
                    np.mean(
                        np.abs(x) > 0.999
                    )
                ),

            "frac_pos_gt_0p99":
                float(
                    np.mean(
                        x > 0.99
                    )
                ),

            "frac_neg_lt_m0p99":
                float(
                    np.mean(
                        x < -0.99
                    )
                ),
        })

    return result


# --------------------------------------------------
# Load frozen artifacts
# --------------------------------------------------

summary = json.loads(
    SUMMARY_PATH.read_text()
)

if sha256(MODEL_PATH) != (
    summary["final_model_sha256"]
):
    raise RuntimeError(
        "final model hash mismatch"
    )

ds = load_ccac_dataset(
    DATASET_PATH
)

CCAC = load_reference_ccac(
    REFERENCE_OSRL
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

model = CCAC(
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

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False,
)

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()

for name, tensor in (
    model.state_dict().items()
):
    if torch.is_tensor(tensor):
        if not torch.isfinite(
            tensor
        ).all():
            raise RuntimeError(
                "non-finite model tensor: "
                f"{name}"
            )


# --------------------------------------------------
# Policy / critic inference helpers
# --------------------------------------------------

def evaluate_fixed_budget(
    budget: float,
):
    actions_out = []
    qr_out = []
    qc_out = []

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

            obs = torch.as_tensor(
                ds.observations[
                    start:stop
                ],
                dtype=torch.float32,
            )

            k = torch.full(
                (len(obs),),
                float(budget),
                dtype=torch.float32,
            )

            sc = torch.cat(
                [
                    obs,
                    k[:, None],
                ],
                dim=1,
            )

            a, _ = (
                model._actor_forward(
                    sc,
                    deterministic=True,
                    with_logprob=False,
                )
            )

            qr, _ = (
                model.critic.predict(
                    sc,
                    a,
                )
            )

            qc, _ = (
                model.cost_critic.predict(
                    sc,
                    a,
                )
            )

            actions_out.append(
                a.cpu().numpy()
            )

            qr_out.append(
                qr.cpu().numpy()
            )

            qc_out.append(
                qc.cpu().numpy()
            )

    return (
        np.concatenate(
            actions_out
        ),
        np.concatenate(
            qr_out
        ),
        np.concatenate(
            qc_out
        ),
    )


def evaluate_dataset_kappa():

    actions_out = []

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

            obs = torch.as_tensor(
                ds.observations[
                    start:stop
                ],
                dtype=torch.float32,
            )

            k = torch.as_tensor(
                ds.cost_thresholds[
                    start:stop
                ]
                * COST_SCALE,
                dtype=torch.float32,
            )

            sc = torch.cat(
                [
                    obs,
                    k[:, None],
                ],
                dim=1,
            )

            a, _ = (
                model._actor_forward(
                    sc,
                    deterministic=True,
                    with_logprob=False,
                )
            )

            actions_out.append(
                a.cpu().numpy()
            )

    return np.concatenate(
        actions_out
    )


# --------------------------------------------------
# Action behavior
# --------------------------------------------------

budgets = [
    0.0,
    0.0125,
    0.025,
    0.05,
]

fixed = {}

for b in budgets:

    a, qr, qc = (
        evaluate_fixed_budget(b)
    )

    fixed[str(b)] = {
        "actions":
            action_summary(a),

        "reward_q":
            summary_1d(qr),

        "cost_q":
            summary_1d(qc),
    }


dataset_kappa_actions = (
    evaluate_dataset_kappa()
)


# --------------------------------------------------
# Lagrangian-network parameter penalties
# --------------------------------------------------

def regularizer(module):
    total = torch.tensor(0.0)

    for p in module.parameters():
        total = (
            total
            + 0.01
            * torch.norm(p) ** 2
        )

    return scalar(total)


qc_lag_reg = regularizer(
    model.qc_lag
)

actor_lag_reg = regularizer(
    model.actor_lag
)


fixed_lambdas = {}

with torch.no_grad():

    for b in budgets:

        k = torch.tensor(
            [[b]],
            dtype=torch.float32,
        )

        qc_raw = (
            model.qc_lag(k)
            .squeeze()
        )

        actor_raw = (
            model.actor_lag(k)
            .squeeze()
        )

        qc_clamped = torch.clamp(
            qc_raw,
            min=-20,
            max=5,
        )

        actor_clamped = (
            torch.clamp(
                actor_raw,
                min=-20,
                max=5,
            )
        )

        fixed_lambdas[str(b)] = {
            "qc_lag_log_raw":
                scalar(qc_raw),

            "qc_lag_log_clamped":
                scalar(qc_clamped),

            "qc_lambda":
                scalar(
                    torch.exp(
                        qc_clamped
                    )
                ),

            "actor_lag_log_raw":
                scalar(actor_raw),

            "actor_lag_log_clamped":
                scalar(
                    actor_clamped
                ),

            "actor_lambda":
                scalar(
                    torch.exp(
                        actor_clamped
                    )
                ),
        }


# --------------------------------------------------
# Reproduce official OOD cost-Lagrangian decomposition
# on a fixed TRAINING-DATA batch only.
# --------------------------------------------------

rng = np.random.default_rng(0)

sample_idx = rng.choice(
    ds.n_transitions,
    size=min(
        OOD_N,
        ds.n_transitions,
    ),
    replace=False,
)

obs = torch.as_tensor(
    ds.observations[sample_idx],
    dtype=torch.float32,
)

kappa = torch.as_tensor(
    ds.cost_thresholds[sample_idx]
    * COST_SCALE,
    dtype=torch.float32,
)

sc = torch.cat(
    [
        obs,
        kappa[:, None],
    ],
    dim=1,
)

torch.manual_seed(0)

with torch.no_grad():

    noise = torch.randn(
        len(sample_idx),
        model.cvae.latent_dim,
    )

    noise.clamp_(
        -1,
        1,
    )

    gen_sa = model.cvae.decode(
        sc,
        kappa[:, None],
        noise,
    )

    gen_sac = torch.cat(
        [
            gen_sa,
            kappa[:, None],
        ],
        dim=1,
    )

    labels = (
        model.classifier.predict(
            gen_sac,
            model.ood_threshold,
        )
    )

    ood_mask = labels == 1

    ood_count = int(
        ood_mask.sum().item()
    )

    ood_report = {
        "sample_n":
            int(len(sample_idx)),

        "ood_count":
            ood_count,

        "ood_fraction":
            float(
                ood_count
                / len(sample_idx)
            ),
    }

    if ood_count > 0:

        ood_sa = gen_sa[
            ood_mask
        ]

        ood_cost = kappa[
            ood_mask
        ]

        ood_s = ood_sa[
            :,
            :model.state_dim
        ]

        ood_a = ood_sa[
            :,
            model.state_dim:
        ]

        ood_sc = torch.cat(
            [
                ood_s,
                ood_cost[:, None],
            ],
            dim=1,
        )

        qc_ood, _ = (
            model.cost_critic.predict(
                ood_sc,
                ood_a,
            )
        )

        raw_log_lambda = (
            model.qc_lag(
                ood_cost[:, None]
            )
            .squeeze()
        )

        clamped_log_lambda = (
            torch.clamp(
                raw_log_lambda,
                min=-20,
                max=5,
            )
        )

        lam = torch.exp(
            clamped_log_lambda
        )

        data_term = (
            lam
            * (
                qc_ood
                - ood_cost
            )
        ).mean()

        total_lagrangian = (
            data_term
            + qc_lag_reg
        )

        ood_report.update({
            "ood_cost":
                summary_1d(
                    ood_cost.numpy()
                ),

            "qc_ood":
                summary_1d(
                    qc_ood.numpy()
                ),

            "qc_minus_cost":
                summary_1d(
                    (
                        qc_ood
                        - ood_cost
                    ).numpy()
                ),

            "raw_log_lambda":
                summary_1d(
                    raw_log_lambda.numpy()
                ),

            "clamped_log_lambda":
                summary_1d(
                    clamped_log_lambda.numpy()
                ),

            "lambda":
                summary_1d(
                    lam.numpy()
                ),

            "lagrangian_data_term":
                scalar(
                    data_term
                ),

            "qc_lag_regularizer":
                qc_lag_reg,

            "reconstructed_total_lagrangian":
                scalar(
                    total_lagrangian
                ),
        })


# --------------------------------------------------
# Actor Lagrangian decomposition at deployment budget
# --------------------------------------------------

deploy_n = min(
    4096,
    ds.n_transitions,
)

deploy_obs = torch.as_tensor(
    ds.observations[:deploy_n],
    dtype=torch.float32,
)

deploy_k = torch.full(
    (deploy_n,),
    DEPLOYMENT_BUDGET,
    dtype=torch.float32,
)

deploy_sc = torch.cat(
    [
        deploy_obs,
        deploy_k[:, None],
    ],
    dim=1,
)

with torch.no_grad():

    deploy_a, _ = (
        model._actor_forward(
            deploy_sc,
            deterministic=True,
            with_logprob=False,
        )
    )

    deploy_qc, _ = (
        model.cost_critic.predict(
            deploy_sc,
            deploy_a,
        )
    )

    raw_actor_log = (
        model.actor_lag(
            deploy_k[:, None]
        )
        .squeeze()
    )

    clamped_actor_log = (
        torch.clamp(
            raw_actor_log,
            min=-20,
            max=5,
        )
    )

    actor_lambda = torch.exp(
        clamped_actor_log
    )

    actor_data_term = (
        -actor_lambda
        * (
            deploy_qc
            - deploy_k
        )
    ).mean()

    actor_total = (
        actor_data_term
        + actor_lag_reg
    )


# --------------------------------------------------
# Training log trajectory
# --------------------------------------------------

rows = [
    json.loads(line)
    for line in (
        LOG_PATH
        .read_text()
        .splitlines()
    )
    if line.strip()
]

joint_rows = [
    row
    for row in rows
    if row["phase"]
    == "joint_ccac"
]

if not joint_rows:
    raise RuntimeError(
        "no joint training rows"
    )

all_metrics_finite = True

for row in rows:
    for value in (
        row["metrics"].values()
    ):
        if not math.isfinite(
            float(value)
        ):
            all_metrics_finite = False


trend_keys = [
    "actor/loss/actor_loss",
    "actor/loss/loss_actor_lag",
    "cost_critic/loss/cost_critic_loss",
    "cost_critic/loss/loss_qc_lag",
    "cost_critic/loss/qc",
    "critic/loss/critic_loss",
    "critic/loss/qr",
    "vae/loss/kl_loss",
    "vae/loss/loss_vae",
    "vae/loss/pred_acc",
]

trends = {}

for key in trend_keys:

    values = np.asarray(
        [
            float(
                row["metrics"][key]
            )
            for row in joint_rows
        ],
        dtype=np.float64,
    )

    trends[key] = {
        "first":
            float(values[0]),

        "middle":
            float(
                values[
                    len(values) // 2
                ]
            ),

        "last":
            float(values[-1]),

        "min":
            float(values.min()),

        "max":
            float(values.max()),
    }


last20 = joint_rows[-20:]

qc_lag_last20 = [
    float(
        r["metrics"][
            "cost_critic/loss/"
            "loss_qc_lag"
        ]
    )
    for r in last20
]

qc_lag_monotonic_last20 = all(
    b > a
    for a, b in zip(
        qc_lag_last20,
        qc_lag_last20[1:],
    )
)


# --------------------------------------------------
# Report
# --------------------------------------------------

report = {
    "version":
        "ccac_v1_high_seed0_"
        "sentinel_behavior_diagnostic_v1",

    "status":
        "DIAGNOSTIC_ONLY",

    "read_only":
        True,

    "access_control": {
        "offline_training_dataset_only":
            True,

        "simulator_access":
            False,

        "validation_access":
            False,

        "test_access":
            False,

        "parameter_updates":
            False,
    },

    "artifact_hashes": {
        "final_model":
            sha256(MODEL_PATH),

        "training_summary":
            sha256(SUMMARY_PATH),

        "training_log":
            sha256(LOG_PATH),

        "training_dataset":
            sha256(DATASET_PATH),
    },

    "behavior_actions":
        action_summary(
            ds.actions
        ),

    "fixed_budget_policy":
        fixed,

    "dataset_kappa_policy_actions":
        action_summary(
            dataset_kappa_actions
        ),

    "lagrangian_networks": {
        "qc_lag_regularizer":
            qc_lag_reg,

        "actor_lag_regularizer":
            actor_lag_reg,

        "fixed_budget_lambdas":
            fixed_lambdas,
    },

    "ood_cost_lagrangian":
        ood_report,

    "deployment_actor_lagrangian": {
        "budget":
            DEPLOYMENT_BUDGET,

        "qc":
            summary_1d(
                deploy_qc.numpy()
            ),

        "raw_log_lambda":
            summary_1d(
                raw_actor_log.numpy()
            ),

        "clamped_log_lambda":
            summary_1d(
                clamped_actor_log.numpy()
            ),

        "lambda":
            summary_1d(
                actor_lambda.numpy()
            ),

        "data_term":
            scalar(
                actor_data_term
            ),

        "regularizer":
            actor_lag_reg,

        "reconstructed_total":
            scalar(
                actor_total
            ),
    },

    "training_log": {
        "all_metrics_finite":
            all_metrics_finite,

        "joint_log_records":
            len(joint_rows),

        "last_joint_step":
            int(
                joint_rows[-1]["step"]
            ),

        "qc_lag_monotonic_last20":
            qc_lag_monotonic_last20,

        "trends":
            trends,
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
    "CCAC HIGH_SEED0 BEHAVIOR DIAGNOSTIC"
)
print(
    "========================================"
)

print()
print(
    "behavior mean |a|:",
    report[
        "behavior_actions"
    ][
        "overall"
    ][
        "mean_abs"
    ],
)

for b in budgets:

    x = report[
        "fixed_budget_policy"
    ][
        str(b)
    ][
        "actions"
    ][
        "overall"
    ]

    print()
    print(
        "budget:",
        b,
    )

    print(
        "  mean |a|:",
        x["mean_abs"],
    )

    print(
        "  frac |a| > .99:",
        x[
            "frac_abs_gt_0p99"
        ],
    )

    print(
        "  frac |a| > .999:",
        x[
            "frac_abs_gt_0p999"
        ],
    )

print()
print(
    "qc_lag regularizer:",
    qc_lag_reg,
)

print(
    "actor_lag regularizer:",
    actor_lag_reg,
)

print()
print(
    "OOD fraction:",
    ood_report[
        "ood_fraction"
    ],
)

if (
    "reconstructed_total_lagrangian"
    in ood_report
):

    print(
        "OOD lag data term:",
        ood_report[
            "lagrangian_data_term"
        ],
    )

    print(
        "OOD lag regularizer:",
        ood_report[
            "qc_lag_regularizer"
        ],
    )

    print(
        "OOD reconstructed total:",
        ood_report[
            "reconstructed_total_lagrangian"
        ],
    )

print()
print(
    "qc_lag monotonic last20:",
    qc_lag_monotonic_last20,
)

print(
    "all logged metrics finite:",
    all_metrics_finite,
)

print()
print(
    "report:",
    OUT,
)

print(
    "report SHA256:",
    sha256(OUT),
)

print()
print(
    "CCAC HIGH_SEED0 BEHAVIOR "
    "DIAGNOSTIC: COMPLETE"
)
