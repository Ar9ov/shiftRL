from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OUT = RESULTS / "ccac_hvac_v3a_protocol.json"

FILES_TO_HASH = {
    "dataset_high":
        ROOT / "data/offline_v1/high.npz",

    "signed_reward_adapter":
        ROOT / "src/shiftsafe/ccac_hvac_v2.py",

    "separate_cost_gamma_adapter":
        ROOT / "src/shiftsafe/ccac_hvac_v3.py",

    "bellman_only_cost_adapter":
        ROOT / "src/shiftsafe/ccac_hvac_v3a_bellman_only.py",

    "v3a_smoke_report":
        ROOT / (
            "results/"
            "ccac_hvac_v3a_bellman_only_smoke_v1/"
            "high_seed0/smoke_report.json"
        ),

    "v3a_smoke_log":
        ROOT / (
            "results/"
            "ccac_hvac_v3a_bellman_only_smoke_v1/"
            "high_seed0/training_log.jsonl"
        ),

    "reference_manifest":
        ROOT / "results/CCAC_V1_TRACKED_SHA256SUMS",

    "adapter_manifest":
        ROOT / "results/CCAC_ADAPTER_V1_SHA256SUMS",

    "v3a_smoke_manifest":
        ROOT / (
            "results/"
            "CCAC_HVAC_V3A_BELLMAN_ONLY_SMOKE_V1_SHA256SUMS"
        ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)
    return h.hexdigest()


if OUT.exists():
    raise SystemExit(
        f"REFUSING TO OVERWRITE EXISTING PROTOCOL: {OUT}"
    )


missing = [
    str(path)
    for path in FILES_TO_HASH.values()
    if not path.exists()
]

if missing:
    raise SystemExit(
        "MISSING REQUIRED FILES:\n"
        + "\n".join(missing)
    )


smoke = json.loads(
    FILES_TO_HASH[
        "v3a_smoke_report"
    ].read_text()
)


budgets = smoke[
    "final_snapshot"
][
    "budgets"
]


budget_audit = {}

for key in [
    "0.0",
    "0.0125",
    "0.025",
    "0.05",
]:
    x = budgets[key]

    budget_audit[key] = {
        "policy_mean_abs_action":
            x[
                "policy_actions"
            ][
                "overall"
            ][
                "mean_abs"
            ],

        "policy_frac_abs_gt_0p99":
            x[
                "policy_actions"
            ][
                "overall"
            ][
                "frac_abs_gt_0p99"
            ],

        "policy_frac_abs_gt_0p999":
            x[
                "policy_actions"
            ][
                "overall"
            ][
                "frac_abs_gt_0p999"
            ],

        "reward_q_policy_mean":
            x[
                "reward_q_policy"
            ][
                "mean"
            ],

        "cost_q_policy_mean":
            x[
                "cost_q_policy"
            ][
                "mean"
            ],

        "reward_q_behavior_mean":
            x[
                "reward_q_behavior"
            ][
                "mean"
            ],

        "cost_q_behavior_mean":
            x[
                "cost_q_behavior"
            ][
                "mean"
            ],

        "per_action_policy_means":
            [
                row["mean"]
                for row in x[
                    "policy_actions"
                ][
                    "per_dimension"
                ]
            ],
    }


report = {
    "version":
        "ccac_hvac_v3a_full_training_protocol_v1",

    "status":
        "FROZEN_BEFORE_FULL_TRAINING",

    "scientific_role":
        "HVAC-specific adapted CCAC baseline; not source-faithful CCAC",

    "reference_identity": {
        "source_faithful_ccac":
            "preserved separately as CCAC-v1 failed direct-transfer baseline",

        "adaptation_lineage": [
            "v2: signed reward critic",
            "v3: separate gamma_c=1.0",
            "v3-A: Bellman-only cost critic update; OOD cost penalty disabled",
        ],
    },

    "training_matrix": {
        "authorized_now":
            [
                {
                    "quality": "high",
                    "seed": 0,
                }
            ],

        "remaining_cells_blocked":
            14,
    },

    "training": {
        "batch_size":
            512,

        "cvae_warmup_updates":
            200000,

        "joint_updates":
            200000,

        "actor_lr":
            1e-4,

        "critic_lr":
            1e-3,

        "vae_lr":
            1e-3,

        "reward_scale":
            0.1,

        "cost_scale":
            1.0 / 288.0,

        "gamma_r":
            0.99,

        "gamma_c":
            1.0,

        "tau":
            0.005,

        "beta":
            0.5,

        "num_q":
            4,

        "num_qc":
            4,

        "ood_threshold":
            0.5,

        "max_lag":
            5.0,

        "episode_len":
            288,

        "raw_target_cost":
            14.4,

        "internal_target_cost":
            0.05,
    },

    "architecture": {
        "actor":
            "reference CCAC actor unchanged",

        "reward_critic":
            "signed ensemble; reference Softplus removed only for reward-Q",

        "cost_critic":
            "reference positive-output EnsembleQCritic",

        "cost_critic_update":
            "Bellman-only",

        "cost_ood_penalty":
            False,

        "qc_lag_optimizer_update":
            False,

        "actor_constraint":
            "reference actor-side lambda(kappa)*(Qc-kappa) retained",

        "actor_lagrangian_update":
            True,

        "cvae":
            "reference architecture/training retained",

        "classifier":
            "reference architecture/training retained",
    },

    "sampling": {
        "transition_sampling":
            "uniform random with replacement",

        "batch_size":
            512,
    },

    "checkpoint_policy": {
        "scientific_checkpoint":
            "final endpoint only",

        "resume_checkpoints":
            "fault recovery only",

        "no_intermediate_model_selection":
            True,
    },

    "data_access_policy": {
        "offline_training_dataset":
            True,

        "simulator_during_training":
            False,

        "project_validation_during_training":
            False,

        "project_test_during_training":
            False,
    },

    "pre_full_training_evidence": {
        "v3a_short_smoke_manifest_sha256":
            sha256(
                FILES_TO_HASH[
                    "v3a_smoke_manifest"
                ]
            ),

        "budget_conditioning_gate":
            "QUALIFIED_PASS",

        "budget_audit":
            budget_audit,
    },

    "required_post_sentinel_audit": [
        "artifact and provenance hashes",
        "all logged metrics finite",
        "reward-Q trajectory",
        "on-support cost-Q trajectory",
        "pure Bellman cost-loss trajectory",
        "actor saturation at budgets 0, 0.0125, 0.025, 0.05",
        "budget-conditioning sweep",
        "actor-lag behavior across budget",
        "dataset-derived-kappa critic audit",
        "behavior-vs-policy action distribution",
        "verify no simulator/validation/test access",
    ],

    "hashes": {
        name:
            sha256(path)

        for name, path
        in FILES_TO_HASH.items()
    },
}


OUT.write_text(
    json.dumps(
        report,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


print(
    "CCAC-HVAC V3-A FULL TRAINING PROTOCOL FROZEN"
)

print(
    "protocol:",
    OUT,
)

print(
    "SHA256:",
    sha256(OUT),
)

print(
    "authorized full run: high_seed0 only"
)

print(
    "remaining cells blocked: 14"
)
