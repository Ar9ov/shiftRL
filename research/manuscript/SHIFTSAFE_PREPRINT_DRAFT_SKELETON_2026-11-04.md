# When Capacity Reports Mislead: Comfort-Slack Gating Under Compound HVAC Shifts

**Working manuscript. NOT READY FOR SUBMISSION. All Stage 5 results and independent confirmation are pending.**

## Abstract — evidence-limited draft

Actuation-limited building control must trade thermal comfort against commanded HVAC effort under changing environmental and observation conditions. We study an offline-trained temperature-bias estimator paired with a fixed proportional fallback and a 1°C deadband performance law. In a matched development evaluation, a fixed deadband exceeded an explicit cumulative comfort budget in 11 of 90 scenarios, concentrated in compound weather, sensor, and capacity shifts, while a simple capacity-gated switch recorded no exceedances and lowered the mean paired actuation-effort proxy by 15.33% relative to the zero-deadband anchor. However, the capacity gate relies on correctly reported equipment capacity. In a subsequent development experiment with 24 unique shift–day cases and a +25% capacity overreport, the original gate recorded 11 budget exceedances whereas a conservative interval-based gate recorded none. The interval gate's aggregate actuation-effort-proxy saving was 2.97% relative to the anchor in that cohort, compared with 10.93% for the overreport-triggered original gate, illustrating a robustness–efficiency trade-off. These development findings motivate threshold-boundary analysis and independent validation. The reported energy measure is an action-weighted proxy, not electrical-meter consumption; neither a formal safety guarantee nor a novel offline-RL optimizer is claimed.

## 1. Introduction

Problem: setpoint-tracking reward, explicit cumulative comfort budget, actuator reporting uncertainty, and compound distribution shift. State the key question: what can capacity-only routing guarantee **algebraically**, and what does it **not** guarantee about physical comfort?

## 2. Related work — verified anchors only; review NOT COMPLETE

1. Hsu, Hu & Fisac (2024), *The Safety Filter: A Unified View of Safety-Critical Control in Autonomous Systems*, Annual Review of Control, Robotics, and Autonomous Systems. https://doi.org/10.1146/annurev-control-071723-102940 — safety-monitor/intervention/fallback separation already exists; cannot claim novel switching.
2. IBPSA BOPTEST project: https://ibpsa.github.io/project1-boptest/ — standardized external benchmark for future transfer assessment.

**Complete the requested 100–150+ screened-paper literature gate before making a novelty claim.**

## 3. Benchmark and methods

- SustainGym OfficeSmall, Hot_Dry Tucson environment as configured by the frozen local wrapper. Need version provenance and weather source in final manuscript.
- Frozen V1-B observation-correction model, `BiasCorrectedThermostat` with no online training in these tests.
- Comfort per-step cost is mean-zone positive excess beyond ±2°C; sum over 288 steps, budget 14.4.
- Anchor `a_i = clip(0.25*(T_target_i - T_corrected_i), -1,1)`; fixed deadband `0.25*sign(e_i)*max(|e_i|-1,0)` (clip).
- Nominal gate `d=1` iff `P_report > 4000 W/zone`; interval25 gate `d=1` iff `P_report > 5000 W/zone` under an assumed +25% upper reporting error.
- Reported capacity is exogenous metadata; there is no demonstrated online capacity fault detector.

## 4. Development evidence already verified

| Study | Finding | Meaning |
|---|---|---|
| V1-F vs V1-G broad | Fixed d=1: 11/90 budget failures; V1-G: 0/90; V1-G mean paired effort-proxy reduction 15.33% vs anchor | Tuning/development evidence, not independent confirmation |
| Stage 4B accurate metadata | Anchor 0/24; fixed deadband 11/24; nominal and interval25 0/24 | Limited 4 kW/6 kW sample |
| Stage 4B +25% overreport | Nominal 11/24; interval25 0/24; aggregate effort-proxy savings 10.927% vs 2.965% | Countermeasure to **specific** capacity-reporting error; fails if bound violated |
| Stage 5 boundary | **NOT RUN** | Reserve for measured results only |
| Independent final test | **NOT RUN** | Do not state or imply final generalization |

## 5. Planned analysis: results must be populated only from audited Stage 5 run

- Stratify by true capacity, metadata scenario, and compound shift; display any failures under +25% assumption.
- Do not count routed outcomes as independently simulated trajectories.
- Report commanded-effort proxy, not electricity savings.
- Explain why a strict inequality at 5000 W is not a thermal safety certificate.

## 6. Discussion, limitations, conclusion

Limitations: prior validation used to design gate; capacity upper error bound assumed; no online adaptation of actuator availability; 2°C comfort band; no measured electrical energy; no real-building deployment; no comprehensive sensor fault classes; no cross-building confirmation yet; careful transparency about all exploratory/confirmatory splits.

## Required before preprint release

- [ ] Stage 5 simulator smoke passes, independent CSV audit passes.
- [ ] Stage 5 full development experiment run, audited, and results reported including negatives.
- [ ] Runner and environment source hashes retained in manuscript supplementary material.
- [ ] Independent confirmation design locked (or document clearly that manuscript is exploratory only).
- [ ] Complete recent related-work screen; resolve closest control under capacity uncertainty.
- [ ] Check figure/table generation from exact CSV; attach code and reproducibility instructions.
