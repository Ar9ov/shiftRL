# ShiftSafe-Energy — Stage 5 Capacity-Boundary Protocol

**Status:** SPECIFIED AND UNIT-TESTED; **SIMULATOR SMOKE NOT RUN; SIMULATOR FULL NOT RUN** (as delivered).  
**Date:** 2026-11-04.  
**Scope:** Development-only sensitivity analysis. This document records decisions before seeing Stage 5 simulator outcomes.

## Motivation and prior evidence

Stage 4B has 24 unique `(shift, seed)` cases per reporting mode and 192 controller–metadata rows in total. Under +25% overreported capacity, original V1-G recorded 11/24 cumulative-budget exceedances; a 25%-robust interval gate recorded 0/24. Aggregate commanded HVAC effort proxy savings relative to the anchor in that setting were 10.927480% for original V1-G and 2.965246% for interval25. All observations were development results; they do **not** prove general reliability.

Stage 4B evaluated physical capacities only at 4,000 and 6,000 W/zone. The gate's decision threshold is empirically chosen from development data, not a demonstrated physical safety boundary.

## Hypotheses (development-only; falsifiable)

- **H1 (deterministic routing, guaranteed by code under the declared bound):** Given `reported <= 1.25 * true_capacity`, interval25 never activates `d=1°C` if `true_capacity <= 4,000 W/zone`.
- **H2 (empirical outcome, not guaranteed):** The interval25 rule may avoid some cumulative-budget failures that nominal V1-G experiences when capacity information is overstated, but it may fail at true capacity above 4,000 W/zone or under errors beyond 25%.
- **H3 (efficiency trade-off):** Interval25 may forgo savings under accurate or conservatively biased metadata when the fixed deadband would have remained inside budget.

**Do not equate H1 with thermal safety.** A 4,100 W/zone plant can activate the interval25 deadband when reported capacity is 5,125 W/zone, and might still exceed the comfort budget.

## Locked development configuration

| Dimension | Setting |
|---|---|
| True capacity per zone | `[3900, 4000, 4100, 4800, 5000, 5200, 6000]` W |
| Frozen compound contexts | `compound_adverse`, `compound_compensating` |
| Day seeds | `37`, `117`, `197` (validation days by SHA-verified split; do not claim unused by **all** older experiments) |
| Metadata cases | `accurate` (1×), `overreported_25pct` (1.25×), `overreported_35pct` (1.35×), `stale_8000w` (constant 8,000 W) |
| Policies | `anchor_d0`, `fixed_d1`, `original_v1g_gate`, `interval25_gate` |
| Thresholds | original activates iff `P_report > 4000 + 1e-9 W`; interval25 iff `P_report > 5000 + 1e-9 W` |
| Actions | Frozen `deadband_action` on frozen V1-B-corrected temperature; `d=0/1°C` |
| Budget/comfort | `B=14.4`, per-step mean-zone excess beyond ±2°C, 288 steps |
| Energy measure | `sum_t sum_i abs(a_{it}) * true_capacity_W * timestep_s / 3.6e6` (actuation proxy, **not metered electricity**) |
| New results | `results/shiftsafe_stage5_capacity_boundary_{smoke,full}_v1/` |

## Efficient physical experiment design

Because controller-selection metadata does not enter the environment dynamics and policy is selected **once at episode start**, for each `(compound context, capacity, seed)` simulate exactly two physical control laws: `d=0` and `d=1`.

Then route the four controller decisions in four metadata conditions to these recorded physical trajectories. All routed outcomes must carry `trajectory_source=ROUTED_FROM_PHYSICAL_ANCHOR_OR_FIXED`.

Full: **84 actual simulated episodes** (`2 shifts × 7 capacities × 3 days × 2 action laws`) and **672 derived routed outcome rows** (`42 physical scenario pairs × 4 metadata conditions × 4 controllers`). These 672 are **not independent trials**. Smoke: 4 physical rollouts and 32 routed outcome records.

## Primary reporting

- Cumulative comfort-budget failure count, stratified by true capacity, compound shift, metadata condition, and controller.
- Overall and per-capacity *aggregate* command-effort-proxy reduction vs anchor (sum energy across matched scenarios), distinguished from mean paired percentage reduction.
- Number of episodes where the 1°C deadband was selected; maximum cumulative cost and maximum absolute true temperature deviation.
- Independent analytical check of the switching invariant under `P_report <= 1.25 P_true`, not a formal comfort guarantee.
- Explicit negative cases: overreport +35%, stale 8,000 W, capacities near or above the threshold.

## Mandatory stop conditions

1. Local source/checkpoint/CSV SHA mismatch, missing freeze manifest entry, or Stage 4B provenance mismatch: **STOP BEFORE SIMULATION**.
2. Any requested day not in development validation or in test: **STOP**.
3. Nonfinite metric, horizon other than 288, mismatch between constructed and actual plant `maxpower`, unexpected action law, duplicate key: **STOP**.
4. Smoke local audit fails: **DO NOT RUN FULL**.
5. Full-run audit fails: **DO NOT DISCARD FAILED ROWS OR TUNE THE THRESHOLD**; troubleshoot only computational errors and preserve original artifacts.
6. If interval25 exceeds budget in any tested setting where the advertised 25% bound holds, explicitly abandon the proposed broad empirical safety claim. Do not retune on the future confirmatory cohort.

## Provenance and claim limits

The preflight uses source hashes supplied in Stage 3 and the Stage 4B packet. It independently checks Stage 4B result hashes and verifies the V1-G freeze manifest. Passing does not establish all historical experiments avoided the final split; it only enforces this runner's new development-day selection and source/record consistency.

No final/holdout outcomes are opened; no new V3 actor–critic training; no modification to frozen V1-B/V1-G.

## Publication decision

- **If interval25 fails near the threshold:** strongest paper becomes *a documented failure mechanism and limitations of capacity-only robust gating*; a predictive risk-aware gate would be separate future research.
- **If interval25 succeeds on these development cases:** preregister and execute an independent confirmatory evaluation before asserting out-of-development generalization. Supplement with another building/test case if aiming for a stronger journal paper.
- **In all cases:** no claimed formal safety guarantee, metered energy savings, new safe offline-RL optimizer, or novel fallback architecture.
