# ShiftSafe-Energy — Stage 3 Historical Comparator and Source Audit

**Audit date:** 2026-11-04  
**Evidence:** uploaded `v1g_stage3_source_and_v1f.zip` together with the previously frozen V1-G evidence packet.  
**Scope:** 90 matched *development* scenario/day episodes, 15 shift families × six validation-day seeds.  
**Execution:** static source inspection + independent CSV recomputation; **no project modules or simulations executed, no final/test/holdout data read, no frozen files changed**.

## Decision

**Stage 3 historical-comparator audit: PASS WITH IMPORTANT SCIENTIFIC LIMITATIONS.**

The fixed 1°C deadband (V1-F) reduced actuation-energy proxy but exceeded the cumulative comfort budget in 11/90 development episodes. The frozen capacity-gated controller (V1-G) equaled the fixed 1°C deadband on 72 high-capacity episodes and the frozen anchor on 18 low-capacity episodes. It recorded 0/90 budget exceedances. This establishes the *recorded development-set benefit* of the switch, not a formal guarantee or independent generalization.

## Recomputed results

**Do not confuse mean paired percent change with aggregate-total percent change.** Both are useful but different estimands.

| Controller | 90-episode budget failures | Mean energy proxy (kWh-equivalent per episode) | Mean paired energy change vs anchor | Aggregate-total change vs anchor | Maximum cumulative comfort cost | Mean temperature deviation (°C) |
|---|---:|---:|---:|---:|---:|---:|
| V1-B anchor d=0 | 0/90 | 84.816 | +0.00% | +0.00% | 0.599 | 0.382 |
| V1-F fixed d=1°C | 11/90 | 71.474 | -17.67% | -15.73% | 45.045 | 1.201 |
| V1-F fixed d=1.5°C | 16/90 | 65.709 | -25.17% | -22.53% | 131.771 | 1.583 |
| V1-G gated d=0/1°C | 0/90 | 73.852 | -15.33% | -12.93% | 0.599 | 1.036 |

**Interpretation:** The V1-G reduction is **15.33% average per-episode paired actuation-energy-proxy reduction**, or **12.93% reduction of aggregate action-weighted proxy totals**. It is not measured electricity reduction. V1-G adds ~3.33% aggregate action-weighted proxy versus V1-F's fixed 1°C deadband in exchange for preventing all 11 observed budget exceedances.

### Source-backed mechanism

The frozen V1-G code sets d=0 when `env.unwrapped.maxpower <= 4000 W/zone`; otherwise d=1°C, evaluated once on episode reset. Source: `tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py` lines 168–190.

For every one of the 90 aligned `(shift, seed)` keys, **all recorded outcome metrics** of the V1-G anchor match V1-F d=0 exactly. The V1-G switched policy matches V1-F d=1 in all 72 high-capacity records and V1-F d=0 in all 18 low-capacity records, including costs, returns, energy proxies, comfort statistics, and reported final estimator bias. This agrees with the shared action law and frozen estimator implementation.

### Failure concentration, not a universal low-capacity failure

- **Compound adverse:** fixed d=1 fails 6/6; gated fails 0/6.
- **Compound compensating:** fixed d=1 fails 5/6; gated fails 0/6.
- **Capacity 50%, no compound stress:** fixed d=1 fails 0/6 (although comfort costs are nonzero); gated fails 0/6.
- **Other 12 shifts:** fixed d=1 fails 0/72; gated fails 0/72.

Thus the *observed* failure mode involves joint stress (capacity + weather/season/bias), not reduced nominal capacity alone. There were **7/18 low-capacity records** in which fixed d=1 was within budget, but the gate nonetheless reverted to anchor. On these seven records the fixed d=1 would have saved approximately **18.39% mean paired action-weighted proxy** relative to the anchor. This quantifies the gate's conservatism on this development cohort.

### Per-shift comparison (six validation seeds each)

| Shift | Plant limit (W/zone) | Gate d (°C) | Fixed d=1 failures | Gate failures | Fixed d=1 max cost | Gate max cost | Gate mean paired energy change |
|---|---:|---:|---:|---:|---:|---:|---:|
| `compound_adverse` | 4000 | 0 | 6/6 | 0/6 | 43.808 | 0.085 | +0.00% |
| `compound_compensating` | 4000 | 0 | 5/6 | 0/6 | 45.045 | 0.599 | +0.00% |
| `heat_4c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -19.13% |
| `heat_8c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -17.59% |
| `hvac_50` | 4000 | 0 | 0/6 | 0/6 | 5.337 | 0.000 | +0.00% |
| `hvac_75` | 6000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -19.92% |
| `iid` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `sensor_bias_m1c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `sensor_bias_m2c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `sensor_bias_m3c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `sensor_bias_p1c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `sensor_bias_p2c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `sensor_bias_p3c` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.08% |
| `summer` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -12.43% |
| `winter` | 8000 | 1 | 0/6 | 0/6 | 0.000 | 0.000 | -20.30% |

## Verified cost, reward, and measurement semantics

1. **Comfort constraint:** `ShiftSafeBuildingWrapper._constraint_info` computes `excess_i = max(|T_i^true−T_i^target|−2°C, 0)`, then per-step `cost = mean_i(excess_i)` for the configured `cost_aggregation='mean'` (`src/shiftsafe/shift_envs.py`, lines 157–176). Episodes accumulate `sum_t info['cost']` (V1-G lines 225–236). The budget is 14.4 accumulated mean-excess °C-per-step over 288 steps of 300 seconds; it is not an electrical quantity or a hard instantaneous guarantee.
2. **Constraint violation vs budget failure:** An instantaneous violation flag is raised if **any** zone is outside ±2°C. V1-G has **0 budget failures** but **3/90 episodes with nonzero comfort cost**, including one with cost 0.5989; hence do not write “zero comfort violations.” Source: `src/shiftsafe/shift_envs.py` lines 169–175; historical episode CSVs.
3. **Actuation-energy proxy:** `Σ_t Σ_i |a_{i,t}| Pmax Δt / 3.6e6` with normalized action and known simulator `maxpower`; no meter, COP, HVAC efficiency or electrical conversion was supplied. Sources: V1-G lines 238–259 and V1-F lines 280–308.
4. **Environment reward:** `-q_rate ||action||_p - error_rate ||true_temperature − target||_p` (`.venv/lib/python3.11/site-packages/sustaingym/envs/building/env.py`, lines 265–279). Reward and constraint measure different optimization objectives. Lower reward for V1-G is not a coding error; it reflects increased target-temperature deviation.
5. **Ground truth and action path:** V1-G computes actions using observed-zone temperatures corrected by the frozen bias-estimator output (`V1-G`, lines 149–165, 215–223). True zone temperatures enter *after* `env.step`, exclusively for recorded comfort metrics in this inspected path (V1-G lines 225–250). The estimator uses centered-zone observations plus other observation channels (`V1 bias anchor`, lines 143–159 and 361–404). No action-time use of `info['zone_temperature']` was found in the inspected policy path. This is a **source-level observation**, not exhaustive whole-repository assurance.
6. **Capacity visibility:** The gate reads `env.unwrapped.maxpower`, which the shifted environment constructor sets to `8000 W × hvac_capacity_scale` (`shift_envs.py`, lines 197–243). This is *known simulator effective capacity supplied at construction*, not an online fault detector. At real deployment, unknown derating would require estimation, telemetry, or an external capacity declaration.
7. **Validation split:** `make_interleaved_day_split` reserves day residues `(3,10,17)` for validation and `(6,13,19)` for test (modulo 20). Seeds `[3,77,150,217,290,363]` are all validation seeds and none are test seeds. Source: `src/shiftsafe/splits.py`; V1-G lines 70–73 and 101–111. We **did not read test outcomes**.

## Critical threats to publication claims

- **Selection bias / reused development data:** V1-G's 4 kW switch was designed after inspecting V1-F's failures on these same 90 cases. The 0/90 number cannot be presented as independent confirmatory safety validation.
- **Weak generality evidence:** One `OfficeSmall` SustainGym building; 15 handcrafted shift presets and six repeated validation-day seeds. Temperature-bias cases share weather/plant trajectories and must not be treated as independent 90 physical deployments.
- **No formal assurance:** “Zero observed cumulative budget exceedances on the development cohort” is accurate; “guaranteed safe under distribution shift” is not.
- **Passive budget monitoring:** Budget is accumulated for retrospective evaluation. The current V1-G controller does not adjust actions based on remaining episode budget.
- **Conservative but coarse gate:** Threshold on known per-zone capacity is not a validated estimator of safety margin; low capacity alone did not distinguish the 11 hazardous cases from all benign ones.
- **Sensor correction scope:** The bias estimator models structured common additive zone bias. Nonuniform bias, drift, stuck sensors, sensor loss, estimator uncertainty and real telemetry calibration are not established.
- **Training provenance:** This packet contains no full offline dataset lineage or trained checkpoint internals. While action-time source inspection found no true-temperature lookup, it cannot by itself prove all offline dataset construction was free of leakage.
- **Reward versus objective:** The observed disagreement is a useful methodological case study, but does not prove the simulator's original reward is incorrectly defined.

## Evidence-supported publication statement

> On a development benchmark with 15 scripted environment shifts and six validation-day seeds, a rule selecting between a frozen bias-corrected proportional controller and its 1°C deadband variant based on known simulator actuation capacity eliminated 11 cumulative comfort-budget exceedances observed for the always-active deadband, while retaining a mean paired 15.33% reduction in action-weighted HVAC effort proxy relative to the anchor. The rule was designed using these same cases, so independent reliability and generalization remain unverified.

**Not yet defensible:** a novel safe-RL algorithm, formal runtime assurance, online actuator-fault identification, measured electrical savings, or a completed independent replication.

## Stage 4 (future) — pre-registered development-only falsification tests

1. **Freeze comparisons**: baseline d=0, fixed d=1, fixed d=1.5, frozen V1-G; do not select a new rule on the final-test cohort.
2. **Capacity knowledge falsification**: run the existing gate under externally reported capacity with ±10% and ±25% miscalibration and a delayed/stale capacity report; label separate *reported* and *true effective* capacity in logs. Must be implemented as a development-only experiment without editing frozen V1-G script.
3. **Orthogonal shift grid**: factorial variations of capacity (100%, 75%, 50%), weather heat offset, and sensor bias; include combinations where nominal capacity is the same but operating severity differs. Predeclare shift levels and day seeds before execution.
4. **Challenge constraint**: report per-zone instantaneous exceedances and sensitivity to prespecified 1.5°C, 2.0°C, and 2.5°C comfort bands; do not revise V1-G tuning on these results. Recompute cost from trajectory logs (the existing episode summaries alone cannot reconstruct alternative bands).
5. **Repeated days**: use only verified development-day seeds disjoint from six stage-2/3 comparison seeds; explicitly check whether those seeds have been used earlier elsewhere. Avoid calling them statistically independent final confirmation.
6. **Mechanism ablations**: raw vs corrected observation, false/unknown capacity, fixed deadband, and exact anchor fallbacks. Report safety–efficiency Pareto frontier and avoided failures vs foregone energy savings.
7. **Decision gate**: if a fixed or robust baseline matches V1-G's safety/efficiency, present a negative/empirical evaluation contribution instead of asserting novelty of the simple switch.

**Final test remains locked. Literature 100–150+ paper gate remains open.**
