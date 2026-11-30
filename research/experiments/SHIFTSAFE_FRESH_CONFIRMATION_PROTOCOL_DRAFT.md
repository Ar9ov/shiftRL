# Stage 9 — Fresh independent confirmation: pre-registration DRAFT

Status: **NOT LOCKED / NOT RUN**. This document is a proposal, not an authorization to use any reserved test set.

## Scientific question

Does a gate correcting for bounded capacity-reporting error nonetheless fail to ensure cumulative comfort-budget feasibility under compound observation/weather/actuator shifts?

## Evaluated frozen policies

- `anchor_d0`: deadband 0°C (frozen proportional anchor with frozen V1-B estimator)
- `fixed_d1`: deadband 1°C at all times
- `original_v1g_gate`: 1°C if reported capacity `>4000 W/zone`, else 0°C
- `interval25_gate`: 1°C if reported capacity `>5000 W/zone`, else 0°C

Do not change policy thresholds, estimator weights, budgets, or action laws after lock. Any alternative method becomes a separate study with a fresh data split.

## Independent-source requirements — resolve BEFORE locking

- New weather file/year and/or independent building model (ideally a standardized external benchmark) not used in previous training, calibration, split construction, baseline selection, or Stage 1–8 tuning.
- Record source/version/hash/license, number of days, HVAC power convention, comfort-cost compatibility, and scenario-generation mechanism.
- Choose all test scenarios and days once, *before* evaluating any policy. Maintain disjoint calibration and confirmation. Historical prior access must be documented.
- Archive input hashes, source commit/version, dependency lockfile, protocol hash, command line, and execution log.
- Do not use the legacy 54 frozen test days as a claimed untouched confirmation set.

## Controlled factors

- At least the two historically challenging compound shift families.
- Physical-capacity conditions spanning below, near, and above the previously problematic boundary; the exact independent grid must be preregistered **before** results are read.
- Capacity-report conditions: accurate, +25%, +35%, and stale-report stress, if implementable without policy-interface changes.
- Evaluate both physical action laws once per physical scenario; derive deterministic gate routing only if equivalence is formally checked with unit tests and replay-identical inputs. Treat derived gate rows as paired *outcomes*, not independent physical rollouts.

## Primary outcomes (locked definitions)

1. Episode cumulative cost: `C = sum_t c_t`; failure indicator `1[C > 14.4]`, only if the new benchmark faithfully implements the same cost semantics. If not, report that the test is *external generalization under a new metric*, not directly comparable.
2. Per-episode effort proxy `sum_t sum_i |a_it| P_max,it delta_t` (do not call electrical consumption).
3. Pairwise difference in failures and relative effort proxy, with episode/seed as the pairing unit. Never count duplicate reporting modes or derived outcomes as independent trials.
4. Temperature deviations and worst-case per-scenario budget exceedances.

## Mandatory negative-control and validity checks

- Anchor trajectories independent of capacity metadata when metadata is policy-only.
- Deterministic gate routing consistency with physical action law.
- Physical HVAC capacity and reported capacity are separate variables.
- Confirm simulator true temperatures are used for scorekeeping only, not policy input.
- Reject non-finite metrics and any scenario where cost or action units drift without documented conversion.

## Hypotheses and no-tuning decision rules

- H1: At near-boundary physical capacity, a 1°C deadband may exceed budget even with accurate reported capacity.
- H2: A bound-robust reporting threshold only protects against *misrouting due to overreporting*; it cannot generally guarantee thermal feasibility.
- Comparison is descriptive and paired; report all failures with denominators and uncertainty intervals and refrain from unconditional safety claims.
- If any source/split independence criterion fails: **HOLD** and report as development replication only.
- If units or cost semantics cannot be aligned: **HOLD** cross-benchmark quantitative comparisons, still report raw benchmark-specific outcomes.
- If the pre-registered confirmatory experiment contradicts the development hypothesis, report that contradiction and do not tune on the confirmatory set.

## Execution status

- New confirmation dataset/benchmark selected: **NOT YET**.
- Final cohort locked: **NOT RUN / NOT LOCKED**.
- Confirmatory simulator runs: **NOT RUN**.
- Final test outcomes opened by this Stage 9 document: **NO**.
