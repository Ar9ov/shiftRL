# ShiftSafe-Energy — Stage 3, Fixed-Deadband Mechanism Audit

**Status:** Pre-comparison protocol for historical *development-only* evidence.  
**Design freeze:** V1-G candidate stays immutable. Final-test outcomes remain unopened.  
**Source basis:** V1-G freeze packet and 2026-11-04 development-scientific-verification report.

## Question and falsifiable hypothesis

**RQ:** Across the *same* scenario/day pairs, does the V1-G episode-initialized capacity gate improve comfort-budget compliance relative to a fixed, always-on deadband while retaining actuation-effort benefits where capacity is sufficient?

**Hypothesis H1 (requires evidence):** The fixed 1°C deadband creates additional violations in one or more lower-capacity regimes, whereas the gate reverts to the frozen anchor in those regimes; the gate preserves the same effort savings as a fixed 1°C deadband in higher-capacity regimes.

**Null/alternative explanation:** The gate adds no relevant trade-off advantage over a fixed 1°C deadband. A feasible fixed deadband or simpler tuned policy achieves equivalent or better cost/energy performance on the same cases.

## Frozen reported baseline (development cohort only)

- 15 shifts × 6 validation day seeds = 90 paired scenarios; 180 V1-G package rows for anchor/gate.
- Mean-of-paired relative change in commanded actuation-energy proxy = **−15.329934466%**.
- Ratio-of-total-energy-proxy change = **−12.926655548%**.
- Frozen controller and gate each had 0/90 episode comfort-budget exceedances at budget 14.4.
- Gate selects 1°C deadband in 72 episodes; selects 0°C in 18 episodes (50%-capacity regimes).
- Comfort costs were identical anchor/gate at episode level; not evidence of safety superiority.
- Development cohort was used for controller design, so cannot be independent confirmation.

## Evidence retrieval

Read the exact implementation of `src/shiftsafe/shift_envs.py` and `src/shiftsafe/splits.py`, and the installed SustainGym building environment source when available. Export existing V1-F development-only `.csv/.json` files and V1-F source files. Do **not** execute experiments or read any final, test, holdout or confirmatory outcome files.

Use `audits/v1g/scripts/shiftsafe_v1g_stage3_export.py`; it writes a new ZIP inside `audits/v1g/evidence/` and refuses to overwrite an existing file.

## Comparison gates

1. **Comparable cases:** Verify same scenario definitions, day seeds, episode length, comfort band, comfort-cost aggregation, frozen estimator checkpoint, action power model, and environment version. Do not compare unlike cohorts as matched evidence.
2. **Controller definitions:** Identify exactly which V1-F records represent fixed 1°C (or 1.5°C) control; verify `P_max` gate is absent for fixed controller and that its estimator/target and proportional gain are identical.
3. **Primary safety outcome:** Number of episodes with cumulative step cost above `B=14.4`, and maximum cumulative cost; display by shift and policy. Treat the observed zero count descriptively, not as a formal guarantee.
4. **Primary actuation-effort outcome:** Define both mean of paired percent changes and ratio of total proxy sums; maintain the commanded-HVAC proxy label and do not call it metered electrical consumption.
5. **Additional outcomes:** mean/max true zone deviation, comfort violation rate, environment return, effective deadband/plant capacity, and failures by compound-shift family.
6. **Estimator information boundary:** Verify that `info['zone_temperature']` and `info['cost']` enter only the post-action evaluation path; inspect the wrapper to ensure no privileged observation channel enters the estimator or controller.
7. **Measurement semantics:** Trace `info['cost']`, `constraint_violation`, `maxpower`, `timestep`, and any shift wrapper transformations back to actual source implementations. Report whether costs are raw threshold excess, normalized/averaged, discounted, or differ by zone aggregation.
8. **Selection bias:** V1-G was selected using the six development days. No confidence interval derived from these days should be presented as independent confirmatory evidence. Same day seeds used across shifts imply dependence; do not treat 90 rows as 90 independent buildings or draws.

## Required results table once original V1-F files are checked

| Shift | Anchor budget failures | Fixed d=1°C budget failures | V1-G gate budget failures | Anchor proxy | Fixed proxy | Gate proxy | Comparable? |
|---|---:|---:|---:|---:|---:|---:|---|
| IID | pending | pending | pending | pending | pending | pending | verify |
| HVAC 75% | pending | pending | pending | pending | pending | pending | verify |
| HVAC 50% | pending | pending | pending | pending | pending | pending | verify |
| Compound adverse | pending | pending | pending | pending | pending | pending | verify |
| Compound compensating | pending | pending | pending | pending | pending | pending | verify |
| Remaining shift families | pending | pending | pending | pending | pending | pending | verify |

## Next decision

- **If fixed 1°C violates budget on matched low-capacity development cases and the gate avoids those violations:** Mechanistic support for capacity-gated fallback relative to *this* fixed comparator, requiring independent confirmation and stronger safety alternatives before publication.
- **If fixed 1°C is already safe on all matched cases:** No demonstrated budget-safety advantage from the gate on this cohort; revise the novelty claim.
- **If V1-F records are absent or not matched:** Report evidence gap; preregister a development-only rerun on a newly segregated development cohort before accessing final-test outcomes. Avoid using the final holdout for model selection.

**Publication rule:** No claim of formal runtime assurance, online actuator degradation detection, physical electricity savings, or novel safe offline-RL optimization without additional direct evidence.
