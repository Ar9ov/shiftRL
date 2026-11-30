# ShiftSafe-Energy — V1-G Scientific Evidence Verification

**Audit date:** 2026-11-04 (Asia/Dhaka)  
**Input:** Frozen V1-G/V1-B development evidence ZIP supplied by the researcher  
**Scope:** Static source inspection, manifest/hash consistency, independent CSV-level paired recomputation. **No project code, simulator runs, final-test outcomes, or holdout artifacts were executed or opened.**

## Executive verdict

- **PASS — File and episode-level evidence consistency.** The included source/CSV artifacts agree with the freeze manifests for all entries physically present in the packet. The previously conducted on-workstation audit reported all 16 manifest checks passing, including the model and dataset excluded from the ZIP.
- **PASS — Summary recomputation.** There are 180 records across 15 shift families and 6 selected development seeds: 90 anchor and 90 gate records. All 90 `(shift, seed)` pairs are complete. The 15.3299345% figure is reproducible as the mean of paired percentage changes.
- **PASS — Backbone baseline continuity.** V1-G `anchor_d0` records match frozen V1-B validation records by shift and seed, to floating-point numerical precision for return, comfort cost, budget margin, violation rate, and final bias estimate.
- **OPEN — Physical and comfort-cost semantics.** Stepwise action traces, raw `info["cost"]` traces, and the source code implementing the environment's cost computation were not included. The energy and cost totals are corroborated at **episode-summary level**, not independently integrated from raw environment steps.
- **OPEN — Safety/novelty/publication proof.** No formal guarantee, no independent final evaluation, no fixed-deadband counterfactual in this packet, and no evidence that an online comfort-budget monitor intervenes at runtime.

## Exact summary reproduction

| Quantity | Anchor (`anchor_d0`) | Gate (`capacity_gate`) |
|---|---:|---:|
| Matched episodes | 90 | 90 |
| Mean commanded-HVAC actuation-energy proxy, kWh-equivalent/episode | 84.815754943 | 73.851914452 |
| Mean paired energy-proxy change vs anchor | 0% | **−15.329934466%** |
| Change based on ratio of total energy proxies | — | **−12.926655548%** |
| Mean cumulative episode comfort cost | 0.007709881 | 0.007709881 |
| Maximum cumulative episode comfort cost | 0.598868502 | 0.598868502 |
| Comfort-budget failures (`B=14.4`) | 0/90 | 0/90 |
| Mean reported true-temperature absolute deviation (°C) | 0.382322 | 1.035679 |
| Mean environment return | −281.057017 | −737.397014 |

**Interpretation:** 15.33% is the **unweighted average of within-pair percentage changes**. The aggregate change, 12.93%, gives proportionally greater influence to higher-consumption episodes. State both metrics, or explicitly define the primary estimand before independent confirmation. The quantities are **actuation-energy proxies, not metered electrical energy savings**.

## Control intervention and where savings originate

Frozen V1-G source (`tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py`):

- Lines 149–165: `action = clip(KP * sign(error) * max(|error| − deadband, 0), −1, 1)`, with `error = target − (observed_zone_temp − smoothed_estimated_bias)`.
- Lines 178–189: reads `env.unwrapped.maxpower` **once at environment reset** and selects `deadband=0` if power ≤4000 W/zone, otherwise `deadband=1°C`.
- Lines 215–225: the selected deadband is applied to all subsequent steps in that episode.
- Lines 227–250: true temperature and `info["cost"]` are accessed **after** `env.step` for metrics; no visible path sends either back to the action computation.
- Lines 259–276: episode energy proxy and budget pass/fail are calculated **after accumulating** step-level results.

**Findings:**

1. **72/90 pairs** use a 1°C deadband and show mean within-pair proxy reduction of **19.162418%**. **18/90 pairs** (50%-capacity HVAC and the two compound 50%-capacity shifts) revert to `deadband=0`; their energy and comfort results exactly match the anchor.
2. All **72 active-deadband** episodes have **zero recorded comfort cost**. The observed maximum true-temperature deviation in these episodes is **1.983587°C**, below the configured 2°C comfort band.
3. Only **3 of the 90 gated episodes** record nonzero cost, all when `deadband=0`: compound adverse / seed 363 (0.085417); compound compensating / seed 77 (0.009603); compound compensating / seed 290 (0.598869).
4. Episode-level comfort cost and violation rate are **exactly identical** between the two policies for all 90 pairs. This shows **no observed degradation under this metric on development data**, not a safety improvement or a guarantee.
5. The environment return is much worse for V1-G, even though actuation effort is lower and the benchmark cost remains unchanged. This is evidence of **objective/ranking misalignment for this cohort**, not proof the original reward is universally wrong.

### By scenario family

| Condition | Deadband | Mean paired proxy change | Comfort note |
|---|---:|---:|---|
| IID | 1°C | −20.08% | Zero cost |
| Heat +4°C | 1°C | −19.13% | Zero cost |
| Heat +8°C | 1°C | −17.59% | Zero cost |
| HVAC at 75% capacity | 1°C | −19.92% | Zero cost |
| HVAC at 50% capacity | 0°C | 0% | Unchanged from anchor |
| Compound adverse | 0°C | 0% | Unchanged from anchor |
| Compound compensating | 0°C | 0% | Unchanged from anchor |
| Summer | 1°C | −12.43% | Zero cost |
| Winter | 1°C | −20.30% | Zero cost |
| Six single additive common-bias shifts (±1, ±2, ±3°C) | 1°C | Approximately −20.08% each | Numerically almost identical to IID |

**Correlated scenario caution:** The six bias-shift families have action-energy outcomes within around 0.00002 proxy kWh of IID for the same day seed. These nominally separate families do not represent independent pieces of evidence; repeated day seeds also induce dependence. Do **not** use naive independent-binomial confidence bounds based on N=90 for deployment failure probability.

## Most important research-claim corrections

1. **Not an online comfort-budget-aware controller:** `BUDGET=14.4` is used by the evaluation/selection code to score episodes; the runtime policy does not consume or monitor remaining episode budget.
2. **Not runtime detection of unknown actuator faults:** the gate reads a simulator plant capacity attribute `env.unwrapped.maxpower` at episode initialization. This is a capacity-configuration-aware policy, not a demonstrated actuator fault estimator or a continuously adapting fault-tolerant controller.
3. **Not formal runtime assurance:** the code has no online violation predictor or safety shield that intervenes on impending violation; the anchor is empirically selected, but no mathematical guarantee is supplied.
4. **Not an offline-RL actuation optimizer:** the performed actuation is a hand-designed proportional deadband policy. The frozen bias estimator is learned offline; the action law itself is not a newly trained RL policy.
5. **Not independent confirmation:** the broad-validation cases were used for design and model selection, so statistical and generalization claims need a locked, untouched cohort.
6. **Not verified true-energy savings:** stepwise electrical input/power measurement or a calibrated power model has not been established.
7. **No documented control-level ground-truth leakage in visible sources:** `info["zone_temperature"]` follows action selection and is used only to aggregate metrics. The package does not include the imported shift wrapper or simulator source, so full source-level exclusion of privileged channels remains incomplete.

## Publishable contribution candidate (revised)

**Working title:** *When Is Comfort Slack Available? Empirical Evaluation of Capacity-Gated HVAC Deadbands Under Observation and Actuation Shift.*

**Current defendable empirical observation:** On a fixed 15-shift × 6-day development matrix, a simple episode-initialized capacity gate enabled a 1°C control deadband in 72 cases, yielding a mean paired reduction of 15.33% across all 90 cases (12.93% aggregate proxy reduction), while the recorded comfort-cost outcomes did not change. Under the 50%-capacity scenarios, it reverted entirely to the anchor. Conventional environment returns substantially disfavored the energy-saving controller, demonstrating a reward/constraint ranking divergence on this benchmark.

**To become a publishable scientific contribution**, establish whether the gate offers a meaningful safety/energy advantage over an always-on 1°C deadband and whether the effect survives narrowed comfort bands and independently sampled building/shift conditions. If not, a transparent empirical methodology / negative-results paper may be preferable to a new-algorithm claim.

## Next gate — read-only source and metric semantics

Export **only these two local source files** (if present) to `audits/v1g/evidence/source_trace/`:

- `src/shiftsafe/shift_envs.py` — defines shift application and likely comfort-cost wrapper.
- `src/shiftsafe/splits.py` — defines interleaved day splits and verifies validation/test separation.

Then trace the implementation of `info["cost"]`, `info["constraint_violation"]`, `maxpower`, observation construction, and physical action semantics. This may require the exact installed SustainGym building-environment source and dependency version if the local wrapper delegates these calculations.

**Keep `results/` frozen, leave the final-test set untouched, and do not train additional controllers before checking the cost semantics and fixed-deadband development results.**
