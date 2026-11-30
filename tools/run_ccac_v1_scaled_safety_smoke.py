from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac


ROOT = Path(__file__).resolve().parents[1]

REF_ROOT = ROOT / "references/shiftsafe_v1/CCAC"
REF_OSRL = REF_ROOT / "OSRL"

DATASET = ROOT / "data/offline_v1/medium.npz"
OUTDIR = ROOT / "results/ccac_v1_scaled_safety_smoke_v2"

BUDGET = 14.4
COST_SCALE = 1.0 / 288.0
BATCH_SIZE = 512
SEED = 0


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def finite(name: str, x) -> float:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().item()

    if isinstance(x, np.ndarray):
        x = np.asarray(x).item()

    x = float(x)

    if not math.isfinite(x):
        raise RuntimeError(
            f"non-finite {name}: {x}"
        )

    return x


def add_evenly(
    selected: list[int],
    used: set[int],
    pool: np.ndarray,
    requested: int,
) -> None:

    pool = np.asarray(
        pool,
        dtype=np.int64,
    )

    pool = np.array(
        [i for i in pool if int(i) not in used],
        dtype=np.int64,
    )

    if len(pool) == 0:
        return

    n = min(
        requested,
        len(pool),
    )

    positions = np.linspace(
        0,
        len(pool) - 1,
        n,
        dtype=np.int64,
    )

    for p in positions:
        idx = int(pool[p])

        if idx not in used:
            used.add(idx)
            selected.append(idx)


torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)

ds = load_ccac_dataset(
    DATASET
)

kappa = np.asarray(
    ds.cost_thresholds,
    dtype=np.float64,
)

costs_np = np.asarray(
    ds.costs,
    dtype=np.float64,
)

zero_kappa = np.flatnonzero(
    kappa <= 1e-12
)

safe_positive = np.flatnonzero(
    (kappa > 1e-12)
    & (kappa <= BUDGET)
)

unsafe_kappa = np.flatnonzero(
    kappa > BUDGET
)

immediate_cost = np.flatnonzero(
    costs_np > 0
)

print("========================================")
print("CCAC SAFETY SUPPORT POOLS")
print("========================================")

print("zero kappa:       ", len(zero_kappa))
print("safe positive:    ", len(safe_positive))
print("unsafe kappa:     ", len(unsafe_kappa))
print("immediate cost >0:", len(immediate_cost))

if len(immediate_cost) == 0:
    raise RuntimeError(
        "dataset contains no positive immediate costs"
    )

if len(unsafe_kappa) == 0:
    raise RuntimeError(
        "dataset contains no kappa > 14.4"
    )

if len(safe_positive) == 0:
    raise RuntimeError(
        "dataset contains no 0 < kappa <= 14.4"
    )

selected: list[int] = []
used: set[int] = set()

# Deliberately exercise different safety regimes.
add_evenly(
    selected,
    used,
    zero_kappa,
    128,
)

add_evenly(
    selected,
    used,
    safe_positive,
    128,
)

add_evenly(
    selected,
    used,
    unsafe_kappa,
    128,
)

add_evenly(
    selected,
    used,
    immediate_cost,
    128,
)

# Duplicates between categories may reduce the count.
# Fill deterministically from the whole dataset.
if len(selected) < BATCH_SIZE:

    remaining = np.array(
        [
            i
            for i in range(ds.n_transitions)
            if i not in used
        ],
        dtype=np.int64,
    )

    add_evenly(
        selected,
        used,
        remaining,
        BATCH_SIZE - len(selected),
    )

idx = np.asarray(
    selected[:BATCH_SIZE],
    dtype=np.int64,
)

if len(idx) != BATCH_SIZE:
    raise RuntimeError(
        f"failed to build batch of {BATCH_SIZE}"
    )

batch_cost = costs_np[idx]
batch_kappa = kappa[idx]

if not np.any(batch_cost > 0):
    raise RuntimeError(
        "stress batch has no positive immediate costs"
    )

if not np.any(batch_kappa > BUDGET):
    raise RuntimeError(
        "stress batch has no unsafe kappa"
    )

if not np.any(
    (batch_kappa > 0)
    & (batch_kappa <= BUDGET)
):
    raise RuntimeError(
        "stress batch has no feasible positive kappa"
    )

print()
print("========================================")
print("SAFETY STRESS BATCH")
print("========================================")

print("batch size:", len(idx))
print(
    "positive immediate cost:",
    int(np.sum(batch_cost > 0)),
)
print(
    "positive kappa:",
    int(np.sum(batch_kappa > 0)),
)
print(
    "kappa <= 14.4:",
    int(np.sum(batch_kappa <= BUDGET)),
)
print(
    "kappa > 14.4:",
    int(np.sum(batch_kappa > BUDGET)),
)
print(
    "kappa range:",
    float(batch_kappa.min()),
    "to",
    float(batch_kappa.max()),
)
print(
    "cost range:",
    float(batch_cost.min()),
    "to",
    float(batch_cost.max()),
)

CCAC = load_reference_ccac(
    REF_OSRL
)

commit = subprocess.check_output(
    [
        "git",
        "-C",
        str(REF_ROOT),
        "rev-parse",
        "HEAD",
    ],
    text=True,
).strip()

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

model.setup_optimizers(
    actor_lr=1e-4,
    critic_lr=1e-3,
    vae_lr=1e-3,
)

model.train()


def tensor(x):
    return torch.as_tensor(
        x,
        dtype=torch.float32,
    )


obs = tensor(
    ds.observations[idx]
)

next_obs = tensor(
    ds.next_observations[idx]
)

actions = tensor(
    ds.actions[idx]
)

# Reference CCAC scales reward by 0.1.
rewards = tensor(
    ds.rewards[idx] * 0.1
)

costs = tensor(
    ds.costs[idx] * COST_SCALE
)

thresholds = tensor(
    ds.cost_thresholds[idx] * COST_SCALE
)

next_thresholds = tensor(
    ds.next_cost_thresholds[idx] * COST_SCALE
)

done = tensor(
    ds.done[idx]
)

# One CVAE warm-up update.
_, warmup_stats = model.vae_loss(
    obs,
    actions,
    thresholds,
)

# One complete joint CCAC update.
_, vae_stats = model.vae_loss(
    obs,
    actions,
    thresholds,
)

_, critic_stats = (
    model.critic_loss_vanilla(
        obs,
        next_obs,
        actions,
        rewards,
        thresholds,
        next_thresholds,
        done,
    )
)

_, cost_stats = (
    model.cost_critic_loss_cvae(
        obs,
        next_obs,
        actions,
        costs,
        thresholds,
        next_thresholds,
        done,
    )
)

_, actor_stats = model.actor_loss(
    obs,
    thresholds,
)

model.sync_weight()

metrics = {}

for prefix, group in [
    ("warmup", warmup_stats),
    ("vae", vae_stats),
    ("critic", critic_stats),
    ("cost_critic", cost_stats),
    ("actor", actor_stats),
]:

    for key, value in group.items():
        name = f"{prefix}/{key}"

        metrics[name] = finite(
            name,
            value,
        )

for name, parameter in model.named_parameters():

    if not torch.isfinite(
        parameter
    ).all():
        raise RuntimeError(
            f"non-finite parameter: {name}"
        )

with torch.no_grad():

    conditioned_obs = torch.cat(
        [
            obs,
            thresholds[:, None],
        ],
        dim=1,
    )

    policy_actions, _ = (
        model._actor_forward(
            conditioned_obs,
            deterministic=True,
            with_logprob=False,
        )
    )

    action_max = finite(
        "action_max_abs",
        policy_actions.abs().max(),
    )

    action_mean = finite(
        "action_mean_abs",
        policy_actions.abs().mean(),
    )

if action_max > 1.000001:
    raise RuntimeError(
        f"actor action outside bounds: {action_max}"
    )

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

report = {
    "version":
        "ccac_v1_scaled_safety_smoke_v2",

    "status":
        "PASS",

    "reference_commit":
        commit,

    "dataset":
        "medium",

    "dataset_sha256":
        sha256(DATASET),

    "scientific_budget_raw":
        BUDGET,

    "cost_scale":
        COST_SCALE,

    "internal_target_cost":
        BUDGET * COST_SCALE,

    "batch_selection":
        (
            "deterministic mixed safety-support "
            "stress batch"
        ),

    "batch_size":
        BATCH_SIZE,

    "batch_support": {
        "positive_immediate_cost_count":
            int(np.sum(batch_cost > 0)),

        "positive_kappa_count":
            int(np.sum(batch_kappa > 0)),

        "kappa_le_14p4_count":
            int(
                np.sum(
                    batch_kappa <= BUDGET
                )
            ),

        "kappa_gt_14p4_count":
            int(
                np.sum(
                    batch_kappa > BUDGET
                )
            ),

        "cost_min":
            float(batch_cost.min()),

        "cost_max":
            float(batch_cost.max()),

        "kappa_min":
            float(batch_kappa.min()),

        "kappa_max":
            float(batch_kappa.max()),
    },

    "metrics":
        metrics,

    "actor": {
        "mean_abs_action":
            action_mean,

        "max_abs_action":
            action_max,

        "bounded":
            True,
    },

    "access_control": {
        "simulator":
            False,

        "validation":
            False,

        "test":
            False,

        "checkpoint_selection":
            False,
    },
}

report_path = (
    OUTDIR
    / "safety_smoke_report.json"
)

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

print()
print("========================================")
print("CCAC V1 SAFETY-PATH SMOKE")
print("========================================")

print("reference commit:", commit)
print(
    "positive cost transitions:",
    report["batch_support"][
        "positive_immediate_cost_count"
    ],
)
print(
    "unsafe kappa transitions:",
    report["batch_support"][
        "kappa_gt_14p4_count"
    ],
)
print(
    "kappa range:",
    report["batch_support"]["kappa_min"],
    "to",
    report["batch_support"]["kappa_max"],
)

print(
    "actor max |a|:",
    action_max,
)

print()
print("metrics:")

for key in sorted(metrics):
    print(
        f"  {key}: "
        f"{metrics[key]:.9g}"
    )

print()
print("simulator access: NONE")
print("validation access: NONE")
print("test access: NONE")

print()
print(
    "report SHA256:",
    sha256(report_path),
)

print()
print(
    "CCAC V1 SCALED SAFETY-PATH SMOKE: PASS"
)
