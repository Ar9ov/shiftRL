# When Capacity Information Is Not Enough: Empirical Failure Modes of Comfort-Slack Gating Under Compound HVAC Distribution Shifts

**ShiftSafe-Energy — Stage 12 revised exploratory manuscript, 2026-11-04**  
**Authors:** [ADD VERIFIED AUTHOR NAMES AND AFFILIATIONS]  
**Status:** INTERNAL DRAFT FOR HUMAN AUTHOR REVIEW; NOT APPROVED FOR PUBLIC SUBMISSION.  
**Evidence scope:** Previously frozen development experiments. **NO independent confirmatory evaluation; NO formal safety certificate; NO measured electricity savings.**

## Abstract

Energy-saving HVAC control can exploit temperature deadbands, but selecting a deadband from reported actuator capacity does not establish whether its cumulative thermal-comfort constraint will be met. This empirical study examines that distinction using a simulated multizone building environment and a proportional controller coupled to a frozen, offline-trained temperature-observation bias estimator. We compare a zero-deadband anchor, a fixed 1°C deadband, an original capacity gate that enables the deadband above 4,000 W/zone, and an uncertainty-adjusted gate that enables it above 5,000 W/zone under an assumed maximum 25% capacity overreport. The episode comfort budget penalizes mean zone-temperature exceedance beyond ±2°C over 288 time steps, with a cumulative threshold of 14.4. In 90 historical development scenarios, the fixed deadband exceeded this budget 11 times whereas the original gate did not; the latter reduced the mean paired commanded-HVAC effort proxy by 15.33% relative to the anchor. In a subsequent boundary study with 84 physical rollouts across seven actual capacities and six compound-shift/day conditions, the fixed deadband exceeded budget in all six conditions at 4,100 W/zone. Among 42 distinct physical scenarios, the original gate produced 9 failures with accurate capacity reports; the uncertainty-adjusted gate produced 9 failures under a 25% overreport. The latter result occurs **within** the stipulated reporting-error model: accurate reasoning about a capacity threshold does not imply correct assessment of thermal feasibility. The experiments use one simulator and development-selected scenarios; outcome routing shares underlying trajectories and does not constitute additional independent trials. We report a reproducible counterexample to capacity-only comfort-feasibility reasoning and describe its implications for runtime performance governors, without claiming a novel safe-RL algorithm, deployment guarantee, or electrical-meter energy benefit.

**Keywords:** HVAC; thermal comfort; actuator-capacity uncertainty; safety filters; distribution shift; deadband control; reproducible negative results.

## 1. Introduction

Comfort constraints and energy optimization impose different engineering objectives on building controllers. Exact temperature tracking around a setpoint can consume avoidable HVAC actuation effort, while a wider thermal tolerance creates the possibility of reducing that effort. Yet the availability of a comfort margin depends on exogenous loads, observation quality, actuation authority, and the remaining control horizon—not simply the nameplate or reported power of the HVAC plant.

A common engineering response to degraded capacity is supervisory switching: use an energy-saving action law when capacity is sufficiently high and otherwise revert to a more conservative reference controller. Such switching must be distinguished from rigorous runtime safety filtering. Safety-filter architectures, safety monitors and fallback controllers are well-established [2], including in energy and building systems [3, 9]. Here the capacity gate has neither a predictive feasibility monitor nor a formal invariant-set certificate. It therefore cannot inherit the safety guarantees of genuine safety filters.

The ShiftSafe-Energy development history generated a focused falsifiable question. An initial 4 kW/zone gate prevented all fixed-deadband cumulative-budget failures observed in a selected 90-scenario cohort, but a 25%-overreport correction later failed at intermediate true actuator capacities. The apparent contradiction disappears when we distinguish (i) **metadata correctness** (a condition on how reported capacity relates to true capacity) from (ii) **thermal feasibility** (a property of the actual future temperature trajectory relative to the cumulative comfort budget).

We make three **empirical** contributions, not claims of algorithmic invention:

1. Reproduce the development-set energy/comfort trade-off for a fixed deadband and a deterministic capacity gate, while distinguishing mean paired and aggregate effort changes.
2. Construct and report a capacity-boundary counterexample in which the gate uses capacity data consistent with its presumed error bound yet selects a comfort-budget-violating action law.
3. Expose sample dependence and provenance limitations: 672 routed outcome rows are derived from 84 physical rollouts, and the legacy reserved test cohort cannot be certified historically untouched.

### Research questions

**RQ1:** Where does the 1°C deadband exceed the cumulative comfort budget under compound shifts?  
**RQ2:** Does a reported-capacity threshold at 4,000 W/zone prevent these violations across intermediate actual capacities?  
**RQ3:** Is compensating the threshold for a 25% capacity overreport sufficient for comfort feasibility?  
**RQ4:** What commanded-actuation effort is traded against empirical comfort-budget failures?

We use *exceeded budget* in the precise sense of the simulator-defined episode metric. We avoid using *safe* as a universal or formally guaranteed property.

## 2. Related work and positioning

### 2.1 Safety filtering and building control

Hsu, Hu, and Fisac survey modular performance policies, safety monitors, interventions and fallbacks [2]. Therefore, policy switching and a fallback do not constitute novelty. Wang et al. describe DRL combined with an MPC safety filter in a building-energy setting [3]. Paesschesoone et al. investigate predictive filtering and online policy adaptation in an energy-flexibility controller, with a **PV–battery–load system**, not an equivalent HVAC experiment [9]. Our simpler deterministic gates are compared to an ordinary anchor and deadband; no MPC-filter superiority is claimed.

### 2.2 HVAC reward and comfort trade-offs

A 2025 systematic review identifies substantial heterogeneity in reward designs in HVAC reinforcement learning, including comfort deadbands and empirical energy/comfort weighting [4]. The current study treats the comfort requirement explicitly as a cumulative constraint and reports the action-effort quantity separately, rather than equating environment return with electrical savings. We do not claim that either comfort-band control or reward/constraint separation is newly discovered.

### 2.3 Offline learning, measurement faults and compound shifts

The source simulator is SustainGym, designed to support sustainable-energy RL benchmarks including distribution shifts [1]. Safe offline RL already contains budget-conditioned techniques, including TREBI [10] and C2IQL [11]. Our *learned component* here is a previously frozen observation-bias estimator; the deadband gates are deterministic and **are not offline-RL actors**. A review of sensor FDD and calibration demonstrates the breadth of pre-existing measurement-integrity methods [12]. Recent physics-aware adaptive MPC for building cyber-resilience combines sensor anomaly mitigation and control optimization [5]. Offline HVAC RL and digital-twin systems have also been evaluated in 2026 [6, 13]. These studies limit any claim that combining learned sensing, supervisory logic and HVAC optimization is unprecedented.

### 2.4 External benchmark context

BOPTEST provides a documented standardized platform for comparative building-control evaluation [7]. It is a candidate independent benchmark, **not one used in the experiments reported here**. A real-office deployment of deep RL illustrates that field evidence exists in the literature, but our work has no deployment measurements [8].

**Literature status.** References [1]–[13] are a targeted, source-verified selection, not the requested exhaustive 100–150-paper, venue-ranked literature review. We do not claim comprehensive novelty priority or journal-quartile verification.

## 3. Simulated system, information, objective, and policies

### 3.1 Temperature and observation model

The investigated ShiftSafe-Energy implementation uses a multizone building simulator based on SustainGym [1]. A previously trained and frozen V1-B estimator predicts structured common-mode bias in zone-temperature observations. For observed temperatures \(T_{i,t}^{obs}\), the corrected input is

\[
\widetilde{T}_{i,t}=T_{i,t}^{obs}-\widehat b_t.
\]

The report does not demonstrate correction of arbitrary sensor faults, unbiasedness on independent data, or identifiability of common-mode offsets without auxiliary assumptions. Source inspection from the earlier audit found true temperature accessed for evaluation after the environment step, not in the inspected action-selection path; no repository-wide nonleakage proof is claimed.

The corrected-temperature reference error is

\[
e_{i,t}=22-\widetilde T_{i,t}.\]

With deadband \(d\in\{0,1\}\) °C, the normalized proportional controller is

\[
a_{i,t}(d)=0.25\,\mathrm{sign}(e_{i,t})\max(|e_{i,t}|-d,0),\]

with the simulator's action bounds applied by its interface. The gain and setpoint are fixed across the reported comparisons; no policy learning is performed during Stage 4B/Stage 5.

### 3.2 Four policy selectors

Let \(P\) denote actual HVAC capacity per zone and \(\widehat P\) the capacity reported to the gate. The evaluated choices are:

\[
\begin{array}{ll}
\pi_A: & d=0 \quad\text{(anchor)},\\
\pi_F: & d=1^\circ\mathrm C \quad\text{(fixed deadband)},\\
\pi_G: & d=\mathbf 1[\widehat P>4000\,\mathrm W/zone]\cdot 1^\circ\mathrm C,\\
\pi_I: & d=\mathbf 1[\widehat P>5000\,\mathrm W/zone]\cdot 1^\circ\mathrm C.
\end{array}
\]

The interval-25 rule assumes that reported capacity may overestimate actual capacity by up to 25%. More precisely, if

\[
\widehat P=(1+\delta)P,\qquad 0\le \delta\le0.25,
\]

then \(\widehat P>5000\) implies \(P>4000\). **This is a statement about capacity, not about whether the deadband satisfies the thermal-comfort budget.** The example at \(P=4100\), \(\widehat P=5125\) lies inside the reporting-error assumption and passes the interval-25 gate, even though the fixed deadband violates the episode budget in six of six recorded scenarios at that true capacity.

In these experiments reported capacity is supplied externally as policy metadata; it is not learned online or inferred from actuator behavior. The selector is an episode-level rule rather than a continuous fault detector or predictive monitor of remaining comfort budget.

### 3.3 Episode comfort budget

The previous source audit identified per-step comfort cost (for \(N\) zones) as

\[
 c_t=\frac1N\sum_{i=1}^{N}\max\{ |T_{i,t}^{true}-T_i^{target}|-2,0\}.
\]

Across \(H=288\) steps the cumulative score is \(C_H=\sum_{t=1}^{288}c_t\). A scenario is a **budget failure** if \(C_H>14.4\). The cost definition is based on ground-truth simulator temperatures after a step and an acceptable band of ±2°C. The 14.4 threshold does **not** define an instantaneous hard comfort invariant. Nonzero instantaneous discomfort can occur without cumulative budget failure. The fallback anchor is an empirical baseline and is **not mathematically certified safe**.

### 3.4 Effort proxy and estimands

The recorded action-weighted quantity is

\[
 E_{\mathrm{proxy}}=\frac{\sum_{t,i}|a_{i,t}|P_{t}^{\max}\Delta t}{3{,}600{,}000},
\]

when input power is in watts and \(\Delta t\) in seconds; the output is represented in kWh-equivalent action-weighted units. This is **not metered electrical energy** and excludes plant efficiency/performance curves and potentially other building loads.

For matched scenarios, distinguish:

\[
 S_{\mathrm{paired}}=\frac1n\sum_{j=1}^{n}100\left(1-\frac{E_{G,j}}{E_{A,j}}\right),\qquad
 S_{\mathrm{aggregate}}=100\left(1-\frac{\sum_j E_{G,j}}{\sum_j E_{A,j}}\right).
\]

They need not agree because the paired mean weights scenarios equally whereas aggregate savings weight by baseline effort. We report both when supported by the source data.

## 4. Experimental protocol and provenance

### 4.1 Historical V1-B/V1-F/V1-G development cohort

The source archives contain 90 matched shift/seed scenarios under the corrected-temperature anchor and two deadband strategies, including weather, seasonal, sensor-bias, capacity and compound shift families. V1-F's fixed deadband informed V1-G selection; these are **selected development observations**, not independent holdout confirmation.

### 4.2 Stage 4B: external capacity metadata

Four policies were evaluated over 24 paired shift–day scenarios (four shift families, six development days), under accurate and 25%-overreported capacity metadata. There are 192 controller/report-mode episode records: 24 physical conditions × 4 policy labels × 2 modes. We do not interpret repeated rows over modes/policies as independent samples. Physical capacity and reported metadata were deliberately separated, and the same underlying plant was used when modifying the metadata.

### 4.3 Stage 5: capacity-boundary stress study

Two compound-shift families (adverse and compensating), three development days \(\{37,117,197\}\), and seven actual capacities \(\{3900,4000,4100,4800,5000,5200,6000\}\) W/zone yield **42 distinct shift–day–capacity combinations**. Two actual physical laws were simulated per combination (anchor and fixed deadband), yielding **84 simulator rollouts**. Each lasted 288 steps. Under four capacity-report modes—accurate, +25%, +35%, stale 8,000 W—both gating decisions were reconstructed using the actual physical trajectories, producing **672 routed outcome records** (42 × 4 report modes × 4 policy labels).

The reconstruction is valid for the evaluated deterministic selector because, conditional on the metadata-driven choice, the action law is exactly the anchor or fixed deadband throughout the episode. The original frozen V1-G source itself was not modified. Gates are *derived decisions* in Stage 5; they are **not separately simulated 672 times**. All policies share each scenario's physical disturbances and true capacity, enabling paired descriptive comparison.

Stages 4B and 5 used development days; frozen manifests report no final-test access for those stages. The final/test independence of the historical project is a separate problem: Stage 8/8B audits found legacy scripts that iterate over the old test split and historical smoke/calibration outputs with overlapping reserved day identifiers. Accordingly, the legacy reserved test cohort is **not certified untouched**, and the manuscript makes **no confirmatory generalization claim**.

### 4.4 Integrity checks

Stage 5's archived manifest records SHA-256 values for its physical, routed and summary CSVs. Those exact files were rehashed and matched in the Stage 10 manuscript build. The workstation previously reported `PASS_PACKET_CSV_AND_ROUTING_AUDIT` and `PASS_DEVELOPMENT_EVIDENCE_FREEZE`, but those checks do not establish universal scientific correctness or independence. The Stage 5 full runner source SHA-256 is recorded as `7bcd02dd745a281737fae28ff0f2c023cfebf172b1654f3402fc317173feb82e`. The earlier controller runner and estimator SHA-256 fingerprints are preserved in the project freeze manifests and were not edited for this manuscript.

## 5. Results

### 5.1 Historical 90-scenario development comparison

| Development metric | Anchor V1-B | Fixed 1°C V1-F | Original gate V1-G |
|---|---:|---:|---:|
| Cumulative-budget failures | 0/90 | 11/90 | 0/90 |
| Mean action-weighted effort proxy per episode | 84.816 | 71.474 | 73.852 |
| Mean paired effort reduction vs anchor | — | 17.67% | **15.33%** |

For V1-G the independently recalculated **aggregate** reduction is **12.93%** rather than the 15.33% mean paired percentage. It routed 72 of 90 cases to the fixed 1°C law and 18 cases to the anchor law. The 11 V1-F failures were concentrated in two compound shift families (six adverse, five compensating). This supported the investigation of capacity-based switching, but its threshold was informed by these same development results.

### 5.2 Stage 4B capacity-metadata stress

| Report mode | Anchor | Fixed 1°C | Original V1-G | Interval-25 |
|---|---:|---:|---:|---:|
| Accurate | 0/24 | 11/24 | 0/24 | 0/24 |
| +25% capacity overreport | 0/24 | 11/24 | 11/24 | 0/24 |

Under accurate metadata, the original and adjusted gates were numerically equivalent on this limited capacity grid. Their total proxy effort was **2,601.719**, compared to **2,681.223** for the anchor (**2.97% aggregate reduction**) in each mode for the interval-25 gate. Under +25% overreport, V1-G instead routes to fixed deadband in the previously failing low-capacity scenarios. These findings motivated a finer boundary test; they are not sufficient to certify the interval gate.

### 5.3 Stage 5 physical capacity boundary: failure counts

![Figure 1. Fixed-deadband cumulative-budget failures by actual capacity.](figures/SHIFTSAFE_STAGE10_FIG1_CAPACITY_FAILURES.png)

**Figure 1.** Number of cumulative-budget failures out of six compound-shift/day scenarios for each actual capacity under the *physically simulated* fixed 1°C deadband. Capacities are not statistical replicates of independent buildings.

| True capacity (W/zone) | Fixed-deadband failures | Maximum episode cost |
|---|---:|---:|
| 3,900 | 6/6 | 45.965 |
| 4,000 | 6/6 | 41.926 |
| 4,100 | **6/6** | 38.164 |
| 4,800 | 2/6 | 18.378 |
| 5,000 | 1/6 | 14.549 |
| 5,200 | 0/6 | 11.300 |
| 6,000 | 0/6 | 3.753 |

At **4,100 W/zone**, the fixed deadband exceeded the 14.4 budget in all six scenarios, although that capacity is above the original 4,000 W gate threshold. This refutes the inference that true capacity above 4,000 W is itself a sufficient condition for deadband feasibility on the tested compound shifts. Zero failures at 5,200 and 6,000 W in the same grid do **not** establish a universal safe threshold.

### 5.4 Stage 5 gate performance under erroneous reports

![Figure 2. Report-mode comparison on paired routed outcomes.](figures/SHIFTSAFE_STAGE10_FIG2_METADATA_FAILURES.png)

**Figure 2.** Episode-budget failure counts for each policy/reporting mode on the same 42 true shift–day–capacity scenarios. Policy outcomes and metadata modes reuse the **84 physical rollouts** and must not be treated as independent samples.

| Reporting mode | Anchor | Fixed 1°C | Original gate | Interval-25 |
|---|---:|---:|---:|---:|
| Accurate | 0/42 | 21/42 | **9/42** | **0/42** |
| +25% | 0/42 | 21/42 | **21/42** | **9/42** |
| +35% | 0/42 | 21/42 | 21/42 | 21/42 |
| Stale at 8 kW | 0/42 | 21/42 | 21/42 | 21/42 |

For accurate reports, the original V1-G gate produced nine failures and the interval-25 gate none. Under exactly 25% overreporting, the interval gate produced **nine failures**, despite the stated error bound being met. With 35% overreporting or stale 8 kW metadata, both reported-capacity gates selected the fixed deadband in all 42 scenarios and reproduced all 21 of its failures. That last result lies *outside* the interval-25 assumption in some operating cases; it is a stress test, not a violation of a properly stated 25%-bounded reporting condition.

### 5.5 Stage 5 effort proxy and the failure–effort trade-off

| Policy / report mode | Failures | Total action-weighted effort proxy | Aggregate reduction vs anchor |
|---|---:|---:|---:|
| Anchor, accurate | 0/42 | 6,423.462 | 0% |
| Fixed 1°C, accurate | 21/42 | 5,945.879 | 7.435% |
| Original gate, accurate | 9/42 | 6,080.830 | 5.334% |
| Interval-25, accurate | 0/42 | 6,285.289 | 2.151% |
| Interval-25, +25% | 9/42 | 6,080.830 | 5.334% |
| Interval-25, +35% | 21/42 | 5,945.879 | 7.435% |

The highest observed effort savings in these conditions coincide with higher comfort-budget failure counts. The difference is an observed trade-off, not a demonstrated Pareto optimum over all feasible control policies or control parameters.

### 5.6 Concrete within-bound counterexample

Choose actual capacity \(P=4100\) W/zone and an overreported reading \(\widehat P=1.25P=5125\) W/zone. The interval-25 gate allows 1°C because \(5125>5000\). This satisfies the assumed multiplicative reporting-error model **exactly**. Yet the recorded physical fixed-deadband cost exceeds 14.4 in all six relevant scenarios; across those six cases, the cost ranges from **18.639** to **38.164** (calculated from `physical_episodes.csv`). Thus an accurately specified metadata uncertainty bound does not imply a comfort-feasibility certificate.

**Logic:**

\[
 \widehat P>4000(1+0.25)\ \Longrightarrow\ P>4000
\]

under the stipulated overreport assumption; however,

\[
 P>4000\ \not\Longrightarrow\ C_H(\pi_F)\le14.4.
\]

This is a finite-benchmark **counterexample to a sufficiency claim**, not a universal theorem about all buildings.

## 6. Interpretation and engineering implications

The original V1-G policy improved the selected 90-scenario development result by dropping the deadband in low-capacity regimes. Stage 4B showed that a false-high report could undermine this switch. The adjusted threshold removes one metadata-routing error, but Stage 5 shows a deeper limitation: even correctly bounded reported capacity does not encode all thermal conditions relevant to the episode constraint. Compound weather and observation shifts alter the trajectory, and the episode budget accumulates beyond the chosen setpoint deadband. A threshold robust to reporting uncertainty can be a useful **metadata guard**, but it is not an implementation of a **comfort-feasibility monitor**.

A next-generation controller would need to estimate or bound the future comfort cost conditional on corrected state, thermal load, capacity, uncertainty and remaining horizon/budget. Predictive MPC filters [2,3,5] already provide relevant established architectures, and any new method must be compared against those baselines. Designing such a controller is future work; it has **NOT RUN** in this project and is not a result of the present paper.

The current findings may be most valuable as a cautionary empirical benchmark: researchers should separately report the validity of plant metadata, the accuracy of thermal-state estimates, and the actual satisfaction of the target comfort constraint under compound shift.

## 7. Limitations and validity threats

1. **Exploratory design and selection bias.** The older 90-scenario data were used to select V1-G, and Stage 5 capacity points followed earlier observed failures. All results are development evidence. No independent confirmation was performed.
2. **Dependence of outcomes.** The 672 Stage 5 rows are deterministic policy/report-mode selections from 84 physical rollouts, across only 42 true conditions; 42 conditions share just three days and two shift families. We do not treat 9/42, 21/42, or 0/42 as deployable population failure rates or compute independence-based confidence intervals from 672 rows.
3. **Single simulation plant.** No independent BOPTEST, EnergyPlus, additional building type or physical deployment has been evaluated; the same simulator and structured fault families were used.
4. **Metric is not measured electricity.** The effort proxy weights normalized commands by capacity and control-step duration but lacks calibrated electrical input-power/efficiency data.
5. **Comfort cost is narrow.** The particular ±2°C excess formulation does not cover humidity, occupancy-specific preferences, air quality, spatial inequity, or physiological comfort.
6. **No general FDD/actuator estimator.** The frozen bias estimator handles a structured observation shift. Capacity metadata errors were injected; actual actuator-capacity diagnosis was not validated.
7. **No certified fallback.** The anchor happened to satisfy the recorded budget in the tested cohorts. It is not verified for all states, unmodeled shifts, or buildings.
8. **Historical test exposure.** Stage 8B found legacy test-day references and existing smoke/calibration artifacts, preventing the prior frozen test split from being called untouched. Missing shell history and Git provenance further limit the historical audit. No final-test results were opened for this manuscript.
9. **Baseline limitations.** No full comparison to suitably retuned robust MPC, predictive safety filtering, safe offline RL, or uncertainty-calibrated feasibility monitors on the same conditions.
10. **Incomplete systematic literature search.** We verified a focused set of directly relevant studies; the earlier requested 100–150-paper venue-ranked screen remains open.

## 8. Reproducibility and data availability

The work uses local frozen project artifacts. Subject to appropriate rights and removal of unnecessary large files, a public repository should include: the exact source, split and simulator dependency versions; the frozen SHA-256 manifests; the 90-scenario development CSVs; Stage 4B/Stage 5 manifests and CSVs; a code-only reproduction script; and the pre-registered fresh-confirmation protocol. **A public URL is not yet available and must not be invented.** Repository paths within the current project:

- `results/shiftsafe_v1f_broad_deadband_validation_v1/`
- `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/`
- `results/shiftsafe_stage4b_capacity_metadata_full_v1/`
- `results/shiftsafe_stage5_capacity_boundary_full_v1/`
- `audits/v1g/reports/SHIFTSAFE_STAGE5_LOCAL_RECHECK.json` (workstation-reported audit)
- `research/publication/SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json` (historical-use review)
- `research/manuscript/scripts/reproduce_stage10_figures.py` (development-only figure generation)

The Stage 5 archived checksums were locally reverified when preparing this draft. No training or simulator evaluation was run during Stage 10. The manuscript is a **re-analysis**, not an additional result.

## 9. Conclusion

In the tested simulated compound HVAC shift conditions, a 4 kW/zone threshold prevented failures in an earlier development cohort but did not define a universally reliable comfort-feasibility boundary. Even when reported capacity obeyed a strict 25% multiplicative overreport assumption, a gate corrected to 5 kW/zone chose a fixed 1°C deadband that exceeded the cumulative comfort budget at intermediate true capacities. This provides a reproducible **development-benchmark counterexample** to substituting capacity-report robustness for thermal-feasibility assessment. It does not establish a new safe-control algorithm, a formal guarantee, measured energy savings, or independent generalization. A separate preregistered evaluation source and stronger predictive-control baselines are required before drawing broader conclusions.

## Declarations (author completion required)

**Author contributions:** [VERIFY AND COMPLETE].  
**Competing interests:** [AUTHORS MUST DECLARE; CURRENTLY UNVERIFIED].  
**Funding:** [VERIFY; DO NOT INVENT].  
**Code/data release:** [PROPOSED; NOT PUBLIC].  
**Use of generative AI:** AI-assisted manuscript drafting, reference screening, and code/checklist generation occurred during this project. Authors must review the complete text, independently verify interpretation and references, and make the disclosure required by their chosen venue. [AUTHOR APPROVAL PENDING].  
**Research ethics/approval:** Simulation-only reported; formal institutional requirements [VERIFY].  
**Independent confirmatory evaluation:** **NOT RUN**.  
**Manuscript status:** Exploratory preprint candidate; not accepted, not submitted.

## References — individually verified primary publisher or institutional records

[1] Yeh, C., et al. (2023). *SustainGym: Reinforcement Learning Environments for Sustainable Energy Systems.* NeurIPS Datasets and Benchmarks. https://papers.neurips.cc/paper_files/paper/2023/hash/ba74855789913e5ed36f87288af79e5b-Abstract-Datasets_and_Benchmarks.html

[2] Hsu, K.-C., Hu, H., and Fisac, J. F. (2024). *The Safety Filter: A Unified View of Safety-Critical Control in Autonomous Systems.* Annual Review of Control, Robotics, and Autonomous Systems, 7, 47–72. https://doi.org/10.1146/annurev-control-071723-102940

[3] Wang, X., Wang, P., Huang, R., Zhu, X., Arroyo, J., and Li, N. (2025). *Safe deep reinforcement learning for building energy management.* Applied Energy, 377, 124328. https://doi.org/10.1016/j.apenergy.2024.124328

[4] Togashi, E. (2025). *Reward function design in reinforcement learning for HVAC Control: A review of thermal comfort and energy efficiency Trade-offs.* Energy and Buildings, 348, 116439. https://doi.org/10.1016/j.enbuild.2025.116439

[5] Liu, J., Wu, B., Meng, X., Wu, J., and Ma, Z. (2026). *Physics-aware adaptive model predictive control guided by reinforcement learning for enhanced cyber-resilience of building energy systems.* Energy Conversion and Management, 350, 120990. https://doi.org/10.1016/j.enconman.2025.120990

[6] Wang, J., Li, L., and Yang, Y. (2026). *Experimental evaluation of offline reinforcement learning for heating, ventilation and air conditioning control in buildings.* Engineering Applications of Artificial Intelligence, 182, 116026. https://doi.org/10.1016/j.engappai.2026.116026

[7] Blum, D., et al. (2021). *Building optimization testing framework (BOPTEST) for simulation-based benchmarking of control strategies in buildings.* Journal of Building Performance Simulation, 14(5), 586–610. https://doi.org/10.1080/19401493.2021.1986574

[8] Silvestri, A., Coraci, D., Brandi, S., Capozzoli, A., Borkowski, E., Köhler, J., Wu, D., Zeilinger, M. N., and Schlueter, A. (2024). *Real building implementation of a deep reinforcement learning controller to enhance energy efficiency and indoor temperature control.* Applied Energy, 368, 123447. https://doi.org/10.1016/j.apenergy.2024.123447

[9] Paesschesoone, S., Kayedpour, N., Manna, C., and Crevecoeur, G. (2024). *Reinforcement learning for an enhanced energy flexibility controller incorporating predictive safety filter and adaptive policy updates.* Applied Energy, 368, 123507. https://doi.org/10.1016/j.apenergy.2024.123507

[10] Lin, Q., et al. (2023). *Safe Offline Reinforcement Learning with Real-Time Budget Constraints.* ICML, PMLR 202, 21127–21152. https://proceedings.mlr.press/v202/lin23h.html

[11] Liu, Z., Li, X., and Zhang, J. (2025). *C2IQL: Constraint-Conditioned Implicit Q-learning for Safe Offline Reinforcement Learning.* ICML, PMLR 267, 38827–38841. https://proceedings.mlr.press/v267/liu25ai.html

[12] Hu, K., Yan, C., Ye, J., Xu, Y., Zhu, Z., and Gong, Y. (2025). *Sensor fault diagnosis and calibration techniques in building energy systems: A review and future outlook.* Building and Environment, 112365. https://doi.org/10.1016/j.buildenv.2024.112365

[13] Nguyen, A. T., Park, S., and Ahn, Y. (2026). *Data-centric digital twins and offline reinforcement learning: A novel framework for modular building HVAC control.* Energy and Buildings, 118306 (online 21 October 2026). https://doi.org/10.1016/j.enbuild.2026.118306
