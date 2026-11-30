# Stage 10 — Claim / evidence / permissible wording ledger

**Date:** 2026-11-04. Status: manuscript evidence audit, not confirmation.

| Claim in manuscript | Exact archival basis | Status | Language that MUST be avoided |
|---|---|---|---|
| 90-scenario comparison (0/90 anchor, 11/90 V1-F, 0/90 V1-G) | `results/shiftsafe_v1f_broad_deadband_validation_v1/episode_metrics.csv` and `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv`, uploaded frozen Stage 3 archives; earlier independent recomputation | DEVELOPMENT VERIFIED | Randomized prospective trial; statistically proven safe |
| V1-G reduced mean paired action-weighted proxy 15.33%, aggregate 12.93% | Same 90-scenario episode rows, paired by `(shift,seed)`; earlier Stage 3 audit | DEVELOPMENT VERIFIED | Actual electrical-meter savings |
| Stage 4B: +25% report induces 11/24 failures for original gate and 0/24 for interval25 | `results/shiftsafe_stage4b_capacity_metadata_full_v1/{episode_metrics.csv,summary.csv,manifest.json}`; archived checksum of CSVs; 24 distinct scenarios, 192 controller/report records | DEVELOPMENT VERIFIED | 192 independent physical trials; robust to arbitrary faults |
| Stage 5 84 physical rollouts and 672 routed rows | Stage 5 full `manifest.json`, `physical_episodes.csv`, `policy_outcomes.csv` | FILE HASH VERIFIED | 672 independent rollouts |
| Stage 5 fixed-deadband fails 6/6 at 4,100 W/zone | Stage 5 `physical_episodes.csv` exact true-capacity group | FILE HASH VERIFIED | Universal unsafe capacity boundary |
| Stage 5 original gate accurate 9/42 and interval25 +25% 9/42 | Stage 5 `policy_outcomes.csv`, cross-check with summary | FILE HASH VERIFIED | Independent holdout failure estimate |
| Under 25% overreport at true 4,100 W, report 5,125 W passes 5,000 W gate and fails comfort in six selected scenarios | Deterministic routing of physical fixed trajectories and `cost_sum_raw > 14.4` | DEVELOPMENT VERIFIED | Formal impossibility result or universal theorem |
| Stage 5 accurate original gate 5.334% aggregate proxy reduction / interval25 2.151% | Stage 5 `summary.csv` | FILE HASH VERIFIED | Metered electrical savings |
| Source-level action uses corrected observation; true temperature used after step for scoring | Previously inspected archived runner/wrapper and Stage 3 audit | SOURCE-PATH REVIEWED | Repository-wide formal no-leakage proof |
| Original 54-day test split is demonstrably untouched | Stage 8/8B scan found test-day references and results artifacts, incomplete Git and execution provenance | **NOT SUPPORTED** | Untouched final-test confirmation |
| Independent building transfer, BOPTEST, confidence bounds, robust-MPC comparison | No such result provided | **NOT RUN** | Any numerical performance or safety claim on these |
| Reference selection is exhaustive 100–150 peer-reviewed Q1/A* studies | Targeted 13 publisher/institutional references only | **NOT COMPLETED** | Comprehensive review / undisputed novelty |

## Exactly verified Stage 5 full data hashes

- `physical_episodes.csv`: `a45287f1ac3f17f6372e561c67b8b091901876dd5d651dfd8ab319e7c38be23d`
- `policy_outcomes.csv`: `f35319deff2e6dbb61d72e501ac024ca79a6272dff6ead65c38c14291e9855dc`
- `summary.csv`: `c253a3202ac6db7a426a7f302e8e07f8d2f4138cb690758a0cc9d0a25c8e523d`

These fingerprints were matched against the received archive, *not* against the user's current workstation filesystem in this Stage 10 authoring session.

## Key limitation to preserve in all versions

`HISTORICAL_INDEPENDENCE_STILL_UNVERIFIED` and `TRIAGE_COMPLETE_MANUAL_REVIEW_REQUIRED` do not mean that ShiftSafe training is proven to have leaked final outcomes; they mean an independent claim cannot be certified from available evidence. The historical test split must not be reused as an untouched holdout.
