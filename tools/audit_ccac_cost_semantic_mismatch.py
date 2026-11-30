from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from shiftsafe.ccac_adapter import load_ccac_dataset


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/offline_v1/high.npz"

OUT = (
    ROOT
    / "results"
    / "ccac_hvac_v2_cost_semantic_mismatch.json"
)

COST_SCALE = 1.0 / 288.0
GAMMA_C_REFERENCE = 0.99


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


def stats(x) -> dict:
    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    if x.size == 0:
        return {"n": 0}

    if not np.isfinite(x).all():
        raise RuntimeError(
            "non-finite values"
        )

    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "p01": float(np.quantile(x, 0.01)),
        "p05": float(np.quantile(x, 0.05)),
        "p25": float(np.quantile(x, 0.25)),
        "median": float(np.median(x)),
        "p75": float(np.quantile(x, 0.75)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "max": float(x.max()),
    }


def reverse_return(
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

    out = np.empty_like(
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


if OUT.exists():
    raise SystemExit(
        f"REFUSING TO OVERWRITE: {OUT}"
    )


ds = load_ccac_dataset(DATA)

scaled_cost = (
    np.asarray(
        ds.costs,
        dtype=np.float64,
    )
    * COST_SCALE
)

kappa = (
    np.asarray(
        ds.cost_thresholds,
        dtype=np.float64,
    )
    * COST_SCALE
)

g1 = reverse_return(
    scaled_cost,
    ds.done,
    gamma=1.0,
)

g99 = reverse_return(
    scaled_cost,
    ds.done,
    gamma=GAMMA_C_REFERENCE,
)


# ----------------------------------------------------------------------
# Semantic verification:
# adapter kappa must be exactly the undiscounted cost-to-go,
# within float conversion tolerance.
# ----------------------------------------------------------------------

max_kappa_g1_error = float(
    np.max(
        np.abs(
            kappa - g1
        )
    )
)

if max_kappa_g1_error > 1e-5:
    raise RuntimeError(
        "adapter kappa does not match "
        "gamma=1 cost-to-go: "
        f"{max_kappa_g1_error}"
    )


# ----------------------------------------------------------------------
# Compare reference discounted Qc target semantics to kappa.
# ----------------------------------------------------------------------

gap = kappa - g99

positive_g99 = g99 > 1e-12
positive_kappa = kappa > 1e-12

both_positive = (
    positive_g99
    & positive_kappa
)

ratio = (
    kappa[both_positive]
    / g99[both_positive]
)

relative_gap_to_kappa = (
    gap[positive_kappa]
    / kappa[positive_kappa]
)


def fraction_ratio_above(
    threshold,
) -> float:
    if ratio.size == 0:
        return float("nan")

    return float(
        np.mean(
            ratio > threshold
        )
    )


# ----------------------------------------------------------------------
# Episode-initial comparisons.
# ----------------------------------------------------------------------

episode_ids = np.asarray(
    ds.episode_ids
)

unique_eps = np.unique(
    episode_ids
)

initial_idx = []

for ep in unique_eps:
    idx = np.flatnonzero(
        episode_ids == ep
    )

    if len(idx) == 0:
        raise RuntimeError(
            f"empty episode {ep}"
        )

    initial_idx.append(
        int(idx[0])
    )

initial_idx = np.asarray(
    initial_idx,
    dtype=np.int64,
)

initial_kappa = kappa[
    initial_idx
]

initial_g99 = g99[
    initial_idx
]

initial_gap = (
    initial_kappa
    - initial_g99
)

initial_positive = (
    initial_g99 > 1e-12
)

initial_ratio = (
    initial_kappa[
        initial_positive
    ]
    / initial_g99[
        initial_positive
    ]
)


# ----------------------------------------------------------------------
# Horizon-position effect.
# ----------------------------------------------------------------------

position = np.empty(
    ds.n_transitions,
    dtype=np.int32,
)

remaining_steps = np.empty(
    ds.n_transitions,
    dtype=np.int32,
)

for ep in unique_eps:
    idx = np.flatnonzero(
        episode_ids == ep
    )

    n = len(idx)

    position[idx] = np.arange(
        n,
        dtype=np.int32,
    )

    remaining_steps[idx] = np.arange(
        n,
        0,
        -1,
        dtype=np.int32,
    )


# Coarse bins make it easy to see whether mismatch
# grows earlier in the episode.
bins = [
    (0, 47),
    (48, 95),
    (96, 143),
    (144, 191),
    (192, 239),
    (240, 287),
]

position_bins = []

for lo, hi in bins:
    mask = (
        (position >= lo)
        & (position <= hi)
        & both_positive
    )

    position_bins.append({
        "position_lo":
            lo,

        "position_hi":
            hi,

        "positive_transition_count":
            int(mask.sum()),

        "kappa":
            stats(
                kappa[mask]
            ),

        "discounted_g99":
            stats(
                g99[mask]
            ),

        "kappa_over_g99":
            stats(
                kappa[mask]
                / g99[mask]
            ),
    })


# ----------------------------------------------------------------------
# Correlations.
# ----------------------------------------------------------------------

if (
    np.std(kappa) > 0
    and np.std(g99) > 0
):
    correlation_all = float(
        np.corrcoef(
            kappa,
            g99,
        )[0, 1]
    )
else:
    correlation_all = None


# ----------------------------------------------------------------------
# Report.
# ----------------------------------------------------------------------

report = {
    "version":
        "ccac_hvac_v2_cost_semantic_mismatch_v1",

    "status":
        "READ_ONLY_TRAINING_DATA_DIAGNOSTIC",

    "access_control": {
        "offline_high_training_dataset_only":
            True,

        "simulator":
            False,

        "project_validation":
            False,

        "project_test":
            False,

        "parameter_updates":
            False,
    },

    "dataset": {
        "path":
            str(
                DATA.relative_to(
                    ROOT
                )
            ),

        "sha256":
            sha256(DATA),

        "transitions":
            int(
                ds.n_transitions
            ),

        "episodes":
            int(
                len(unique_eps)
            ),

        "episode_length_expected":
            288,
    },

    "semantics": {
        "cost_scale":
            COST_SCALE,

        "reference_cost_critic_gamma":
            GAMMA_C_REFERENCE,

        "kappa_definition":
            "undiscounted remaining scaled cost",

        "reference_cost_q_definition":
            "gamma=0.99 discounted scaled cost-to-go",

        "max_abs_kappa_minus_gamma1_return":
            max_kappa_g1_error,
    },

    "all_transitions": {
        "kappa_undiscounted":
            stats(kappa),

        "cost_return_gamma99":
            stats(g99),

        "kappa_minus_gamma99":
            stats(gap),

        "correlation":
            correlation_all,

        "positive_kappa_fraction":
            float(
                np.mean(
                    positive_kappa
                )
            ),

        "positive_gamma99_fraction":
            float(
                np.mean(
                    positive_g99
                )
            ),
    },

    "positive_cost_to_go_subset": {
        "count":
            int(
                both_positive.sum()
            ),

        "kappa_over_gamma99":
            stats(ratio),

        "relative_gap_to_kappa":
            stats(
                relative_gap_to_kappa
            ),

        "fraction_ratio_gt_1p01":
            fraction_ratio_above(
                1.01
            ),

        "fraction_ratio_gt_1p05":
            fraction_ratio_above(
                1.05
            ),

        "fraction_ratio_gt_1p10":
            fraction_ratio_above(
                1.10
            ),

        "fraction_ratio_gt_1p25":
            fraction_ratio_above(
                1.25
            ),

        "fraction_ratio_gt_1p50":
            fraction_ratio_above(
                1.50
            ),

        "fraction_ratio_gt_2":
            fraction_ratio_above(
                2.0
            ),

        "fraction_ratio_gt_5":
            fraction_ratio_above(
                5.0
            ),

        "fraction_ratio_gt_10":
            fraction_ratio_above(
                10.0
            ),
    },

    "episode_initial": {
        "kappa_undiscounted":
            stats(
                initial_kappa
            ),

        "cost_return_gamma99":
            stats(
                initial_g99
            ),

        "kappa_minus_gamma99":
            stats(
                initial_gap
            ),

        "kappa_over_gamma99_positive":
            stats(
                initial_ratio
            ),
    },

    "position_bins":
        position_bins,
}


OUT.write_text(
    json.dumps(
        report,
        indent=2,
        sort_keys=True,
    ) + "\n"
)


print(
    "=" * 72
)
print(
    "CCAC COST SEMANTIC MISMATCH AUDIT"
)
print(
    "=" * 72
)

print()
print(
    "max |kappa - G_c(gamma=1)|:",
    max_kappa_g1_error,
)

print()
print(
    "KAPPA (UNDISCOUNTED)"
)
print(
    json.dumps(
        report[
            "all_transitions"
        ][
            "kappa_undiscounted"
        ],
        indent=2,
    )
)

print()
print(
    "G_C GAMMA=.99"
)
print(
    json.dumps(
        report[
            "all_transitions"
        ][
            "cost_return_gamma99"
        ],
        indent=2,
    )
)

print()
print(
    "KAPPA / G_C(.99), POSITIVE SUBSET"
)
print(
    json.dumps(
        report[
            "positive_cost_to_go_subset"
        ][
            "kappa_over_gamma99"
        ],
        indent=2,
    )
)

print()
print(
    "RATIO EXCEEDANCE FRACTIONS"
)

for key in [
    "fraction_ratio_gt_1p01",
    "fraction_ratio_gt_1p05",
    "fraction_ratio_gt_1p10",
    "fraction_ratio_gt_1p25",
    "fraction_ratio_gt_1p50",
    "fraction_ratio_gt_2",
    "fraction_ratio_gt_5",
    "fraction_ratio_gt_10",
]:
    print(
        f"{key}:",
        report[
            "positive_cost_to_go_subset"
        ][key],
    )

print()
print(
    "EPISODE-INITIAL RATIO"
)
print(
    json.dumps(
        report[
            "episode_initial"
        ][
            "kappa_over_gamma99_positive"
        ],
        indent=2,
    )
)

print()
print(
    "POSITION-BIN MEDIAN RATIOS"
)

for row in position_bins:
    ratio_stats = row[
        "kappa_over_g99"
    ]

    print(
        f"{row['position_lo']:3d}"
        f"-{row['position_hi']:3d}: "
        f"n={row['positive_transition_count']:5d} "
        f"median="
        f"{ratio_stats.get('median')} "
        f"p95="
        f"{ratio_stats.get('p95')} "
        f"max="
        f"{ratio_stats.get('max')}"
    )

print()
print(
    "report:",
    OUT,
)

print(
    "SHA256:",
    sha256(OUT),
)

print()
print(
    "CCAC COST SEMANTIC "
    "MISMATCH AUDIT: COMPLETE"
)
