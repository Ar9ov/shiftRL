# When Capacity Information Is Not Enough: Comfort-Budget Feasibility Under Compound Distribution Shifts in HVAC Control

**ShiftSafe-Energy — Stage 6 evidence-limited manuscript draft (4 November 2026)**  
**Status: INTERNAL PREPRINT DRAFT — NOT INDEPENDENTLY CONFIRMED; NOT READY FOR PEER-REVIEW SUBMISSION.**  
*Author list, affiliations, reproducibility URL, ethics statement, and target venue: TO BE COMPLETED. Do not list unpublished results as external facts.*

## Abstract

Building-control performance governors may reduce HVAC actuation effort by allowing temperatures to deviate from an exact setpoint, but eligibility decisions based on reported actuator capacity can be misleading. We study a capacity-gated 1°C deadband applied to a proportional controller with a frozen offline-trained observation-bias estimator. The cumulative comfort cost measures temperature exceedance beyond a ±2°C tolerance, with an episode budget of 14.4. We compare a zero-deadband anchor, a fixed 1°C deadband, a 4,000 W/zone capacity gate, and a capacity gate adjusted for an assumed 25% reporting overestimate. In a prior 90-scenario development cohort, the fixed deadband exceeded the budget in 11 scenarios whereas the capacity-gated controller exceeded it in none, with a mean paired reduction of 15.33% in an action-weighted HVAC-effort proxy against the anchor. However, an expanded development boundary study reveals limitations: among 42 distinct shift–day–capacity scenarios, the original gate exceeds the budget in 9 scenarios even with accurate capacity reports; the adjusted gate exceeds it in 9 scenarios with 25% capacity overreporting. At actual capacity 4,100 W/zone, the fixed deadband exceeds budget in all 6 tested compound-shift/day scenarios. These findings distinguish *accuracy or bounded uncertainty of capacity information* from *feasibility of a comfort-saving control action*. All analyses are exploratory, simulated, and development-only; no formal safety guarantee, independent generalization result, or measured electrical-energy saving is established.

**Keywords:** HVAC control; distribution shift; capacity metadata; comfort budgets; runtime gating; negative results; building control.

## 1. Introduction

A simple HVAC energy-efficiency intervention is to introduce a temperature deadband around a reference setpoint. Such interventions change the trade-off between exact setpoint tracking and commanded actuation effort. When deployment conditions change, the deadband may also change whether a cumulative comfort requirement is satisfied.

A switch based on available capacity appears natural: disable the deadband at low actuation power, and use it at higher power. But two distinct questions arise: (i) is the capacity report accurate enough to trigger the intended policy and (ii) is the energy-saving policy actually feasible in the current thermal state, loads and remaining horizon? The present work examines a documented mismatch between these two questions.

The goals are to report a reproducible empirical failure mechanism, quantify its energy/comfort trade-off and identify the limits of capacity-threshold interventions. **We do not claim that controller switching, safety filters, deadbands, or offline reinforcement learning are newly invented.**

### Research questions

- **RQ1:** In which recorded compound-shift scenarios does a fixed 1°C deadband violate the cumulative comfort budget relative to a zero-deadband anchor?
- **RQ2:** Does a 4 kW/zone capacity gate avoid these failures across the tested development scenarios and intermediate capacities?
- **RQ3:** Does correcting the gate for a bounded 25% overestimate of actuator capacity ensure comfort feasibility?
- **RQ4:** What actuation-effort proxy reduction is traded for a lower observed failure count?

## 2. Closely related work (selected verified sources, not a systematic review)

Hsu, Hu and Fisac (2024) synthesize existing modular safety-filter patterns, including performance-policy intervention and fallback. The general architecture is therefore not a novel element of this study [1]. A 2025 *Applied Energy* paper combines safe DRL with MPC action filtering for building energy management, demonstrating the relevance of stronger model-based safety baselines [2]. For independent cross-building benchmark evaluation, BOPTEST provides standardized building-control interfaces and performance indicators [3].

**Literature gate OPEN:** these three sources are background and not the requested 100–150+ paper-by-paper quality and novelty analysis. No claim of exhaustive priority is made.

## 3. System, objectives and controllers

### 3.1 Simulated control setting

The archived ShiftSafe-Energy development runs use a multizone SustainGym building simulation with a frozen learned estimator for a structured common-mode temperature-observation bias. The proportional anchor uses corrected measured temperatures and the reference 22°C. The evaluated policy family is:

\[
  e_{i,t} = 22 - \widetilde T_{i,t}, \qquad
  a_{i,t}=0.25\,\operatorname{sign}(e_{i,t})\max(|e_{i,t}|-d,0).
\]

The four choices of \(d\) are: anchor \(d=0\); fixed \(d=1^\circ\mathrm C\); original gate \(d=1^\circ\mathrm C\) only when reported capacity \(\widehat P>4000\,\mathrm W/zone\); interval-25 gate \(d=1^\circ\mathrm C\) only when \(\widehat P>5000\,\mathrm W/zone\). The two gates are deterministic selectors between the same two physical action laws, **not new trained RL actors**.

### 3.2 Comfort constraint

For \(N\) zones, per-step cost is the mean excess outside a ±2°C temperature band:

\[
 c_t=\frac{1}{N}\sum_{i=1}^{N}\max(|T_{i,t}-T_i^{target}|-2,0).
\]

Each episode comprises 288 time steps. The recorded exceedance criterion is \(\sum_{t=1}^{288}c_t>14.4\). The budget is an **evaluation metric**; the tested capacity gates do not track remaining comfort budget online. The zero-deadband anchor is an empirically safe *reference within the tested cohorts*, not a formally certified safety controller.

### 3.3 Effort metric

\[
 E_{\mathrm{proxy}}=\sum_t\sum_i |a_{i,t}|P_{\mathrm{max},t}\Delta t.
\]

Recorded values are scaled into an energy-like unit and describe integrated commanded actuation magnitude. They **are not measured electrical energy consumption**. We distinguish aggregate reductions computed from summed effort from the unweighted mean of per-episode paired percentage reductions.

## 4. Experimental protocols

**Historical broad development validation:** fixed deadband V1-F, anchor V1-B and capacity-gated V1-G were evaluated across 90 matched shift/seed scenarios. Those results informed design and **cannot** be called untouched confirmation data.

**Stage 4B:** 24 shift/day scenarios with four controllers under accurate and 25% overreported capacity; 192 controller/report records. Policy comparisons are paired, not independent across report modes. The simulator's physical capacity is held fixed when the externally reported capacity is perturbed.

**Stage 5:** seven actual capacities \(\{3900,4000,4100,4800,5000,5200,6000\}\) W/zone, two compound-shift families and three development days \(\{37,117,197\}\), yielding 42 distinct physical scenarios. Two physical action laws (anchor and fixed deadband) were simulated for each scenario, yielding 84 physical rollouts. Gate/report-mode outcomes were deterministically routed from those physical trajectories, yielding 672 records across four modes and four policies. These **routed records are not independent simulator experiments**.

In Stage 5, report modes were accurate, 25% overreported, 35% overreported, and stale at 8000 W/zone. Dataset/split manifests designate these development-only; broad historical reuse is **UNVERIFIED**, and independent final evaluation is **NOT RUN**.

## 5. Results

### 5.1 Original 90-scenario development comparison

| Metric | Anchor V1-B | Fixed 1°C V1-F | Capacity-gated V1-G |
|---|---:|---:|---:|
| Cumulative-budget exceedances | 0/90 | 11/90 | 0/90 |
| Mean actuation-effort proxy per episode | 84.816 | 71.474 | 73.852 |
| Mean paired effort-proxy reduction vs anchor | — | 17.67% | 15.33% |

The V1-G aggregate reduction from summed proxy totals is **12.93%**, not 15.33%. In that development cohort the capacity gate fell back to the anchor on the 18 lower-capacity cases and used the fixed deadband for 72 other cases. The 11 fixed-deadband failures occurred only in the two tested compound-shift families (6 adverse and 5 compensating).

### 5.2 Stage 4B: capacity-report errors at previously tested capacities

| Reporting mode | Anchor failures | Fixed deadband | Original gate | Interval-25 gate |
|---|---:|---:|---:|---:|
| Accurate | 0/24 | 11/24 | 0/24 | 0/24 |
| +25% | 0/24 | 11/24 | 11/24 | 0/24 |

The 25%-interval gate retains 0/24 failures under +25% overreporting, but this result alone is insufficient to establish a general comfort-safety guarantee.

### 5.3 Stage 5: capacity-boundary stress test

| Report mode | Anchor | Fixed 1°C | Original 4 kW gate | Interval-25 5 kW gate |
|---|---:|---:|---:|---:|
| Accurate | 0/42 | 21/42 | **9/42** | **0/42** |
| +25% | 0/42 | 21/42 | **21/42** | **9/42** |
| +35% | 0/42 | 21/42 | 21/42 | 21/42 |
| Stale 8,000 W | 0/42 | 21/42 | 21/42 | 21/42 |

At true capacities 3900, 4000, 4100, 4800, 5000, 5200 and 6000 W/zone, fixed 1°C deadband failures were respectively **6/6, 6/6, 6/6, 2/6, 1/6, 0/6, 0/6**. In particular, the fixed deadband failed in **all six** 4100 W/zone cases, despite that capacity being greater than the original 4000 W switching point.

Under accurate capacity information, the original gate yielded an aggregate effort-proxy reduction of **5.334%** and the interval-25 gate **2.151%** versus the aggregate anchor proxy of **6423.462**. Under +25% capacity overreporting, interval-25 yielded **5.334%** aggregate reduction but failed the budget in **9/42** scenarios. These are action-weighted effort proxy reductions, not metered electrical-energy improvements.

### 5.4 Interpretation

Under a stipulated 25% multiplicative overreporting bound, a threshold of 5000 W on reported capacity implies actual capacity above 4000 W. **That implication concerns the true capacity**, not the feasibility of a deadband. Stage 5 demonstrates failures at true 4100 W and several intermediate capacities. Consequently, even a gate correctly compensating for its assumed metadata-error bound can activate an unsafe deadband.

The results illustrate an **observed mismatch between capacity-report robustness and thermal-budget feasibility**. They do not establish a universal capacity-safe threshold, and they do not prove that the anchor will always satisfy the budget in another building or shift family.

## 6. Limitations and threats to validity

1. **No independent confirmation.** Stage 5 remains exploratory development evaluation. There is no untouched confirmatory result.
2. **Sample clustering.** Three development days and two shift families generate 42 physical conditions; not 672 independent realizations. The proportion 9/42 should not be interpreted as a population failure probability.
3. **Simulator-dependent comfort cost.** Cost is an environment-defined excess beyond ±2°C, not a comprehensive occupant-comfort or health evaluation.
4. **No measured electrical energy.** Only action-weighted actuation proxy is available.
5. **Capacity-report assumptions.** Report errors were injected externally; no deployed diagnostic or estimator for actual faulted capacity was validated.
6. **No formal safety theorem.** A conservative metadata gate is not a calibrated runtime comfort-feasibility monitor.
7. **Baseline/novelty gap.** Strong model-based safety filters, robust MPC, and additional building models remain untested here. The requested full literature audit is incomplete.
8. **Historical provenance.** Source and output SHA checks cover explicitly frozen artifacts; full repository-wide historical final-test access and validation-day reuse are not established.

## 7. Conclusion and next evidence requirement

A capacity gate may prevent known fixed-deadband failures in a selected HVAC development cohort yet fail at intermediate true capacities and under bounded metadata-reporting error. The observed error is conceptual: *reported actuator capacity* is not a certificate of *cumulative comfort-budget feasibility*. Reporting this negative result transparently provides a useful empirical case study and motivates future controllers that explicitly evaluate thermal risk and remaining budget.

**Before stronger publication claims:** freeze the empirical question and analysis, verify the historical data split, conduct independent confirmatory evaluation with no post-hoc tuning, and benchmark against other safety-filter or robust-control methods and ideally another building simulator.

## References (individually verified; not exhaustive)

1. Hsu, K.-C., Hu, H., and Fisac, J. F. (2024). *The Safety Filter: A Unified View of Safety-Critical Control in Autonomous Systems.* Annual Review of Control, Robotics, and Autonomous Systems, 7, 47–72. https://doi.org/10.1146/annurev-control-071723-102940
2. *Safe deep reinforcement learning for building energy management.* (2025). *Applied Energy*, 377, 124328. https://doi.org/10.1016/j.apenergy.2024.124328
3. U.S. Department of Energy. *BOPTEST: Building Operations Testing Framework*. https://www.energy.gov/cmei/buildings/boptest-building-operations-testing-framework

---

**Evidence locations:** `results/shiftsafe_stage4b_capacity_metadata_full_v1/` and `results/shiftsafe_stage5_capacity_boundary_full_v1/`; SHA256 manifests embedded in those result directories. Source-level independent recheck: `audits/v1g/reports/SHIFTSAFE_STAGE5_LOCAL_RECHECK.json` (reported PASS on workstation 2026-11-04). This manuscript is intentionally provisional and may be revised if independent data contradict development results.
