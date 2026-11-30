# ShiftSafe-Energy — Stage 5 Independent Findings

**As-of:** 2026-11-04  
**Role:** Development-only scientific audit; NOT confirmatory evaluation.  
**Input evidence:** `SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip` and previously supplied `ShiftSafe_Stage5_Project_Packet_2026-11-04.zip` and `v1g_stage3_source_and_v1f.zip`.  
**Run performed in this audit:** Read-only SHA-256, row-join, gate-routing and summary recalculation. **NO SIMULATOR RUN.**

## Verdict

**Stage 5 result files PASS the independent CSV-and-routing audit. A 25%-error-bound capacity gate does NOT reliably preserve the cumulative comfort budget across the tested boundary capacities.** The positive Stage 4B result at true capacities 4,000/6,000 W/zone did not transfer to intermediate capacity values. Do not claim a safe controller or a proven robust capacity threshold.

## Evidence/provenance checks

- Smoke and full run: all **six CSV SHA-256 digests** match their respective manifests.
- Full data: **84 actual simulator trajectories** (2 physical action laws × 2 compound shifts × 7 capacities × 3 development days) and **672 deterministic routed outcomes** (42 physical configurations × 4 reporting modes × 4 controller labels). These are **NOT 672 independent experiments**.
- Duplicate keys: none in the physical or routed records.
- Every routed outcome's `steps`, return, raw cost, budget flag, violation rate, maximum true-temperature deviation and actuation proxy was independently matched against its selected physical trajectory; all matched.
- Summary rows (16 per phase): independently recomputed episode count, failures, maximum cost, total proxy, aggregate saving, mean paired saving and active-deadband count; all matched.
- Source-level provenance: `tools/run_shiftsafe_stage5_capacity_boundary.py` from the **previously uploaded Stage 5 project packet** has SHA-256 `7bcd02dd745a281737fae28ff0f2c023cfebf172b1654f3402fc317173feb82e`, matching `generator_sha256` in both run manifests. Archived `src/shiftsafe/splits.py` and `src/shiftsafe/shift_envs.py` from the Stage 3 source packet also match the Stage 5 preflight hashes. This supports artifact/version consistency, not proof that no source was ever modified outside the supplied files.
- `audits/v1g/reports/SHIFTSAFE_STAGE5_PREFLIGHT.json` reports `PASS_LOCAL_PRECHECK` and zero errors; `SHIFTSAFE_STAGE5_FULL_AUDIT.json` reports `PASS_CSV_AUDIT`. The workstation unit-test log reports **7 tests passed**. These are supplied runtime logs, not tests rerun on the workstation in this audit.
- The Stage 5 days **37, 117, 197** all have `day % 20 == 17`, a documented validation residue `(3, 10, 17)` in `make_interleaved_day_split`; none is a test-residue day `(6, 13, 19)`. The archived V1-F/V1-G cohort uses days `3, 77, 150, 217, 290, 363`, and Stage 4B documents days `10, 30, 50, 70, 90, 110`; Stage 5 does not overlap either enumerated set. Historical reuse in **other** development experiments is **UNVERIFIED**. Prior access to final/test artifacts elsewhere in the project is **UNVERIFIED**.

## Full development results: 42 distinct shift × day × capacity configurations

The counts below apply to identical 42 configurations per policy/report mode, NOT to independent samples per row.

| Report mode | Anchor failures | Fixed 1°C failures | Original V1-G failures | Interval-25 failures | Original aggregate proxy saving | Interval-25 aggregate proxy saving |
|---|---:|---:|---:|---:|---:|---:|
| Accurate | 0/42 | 21/42 | **9/42** | **0/42** | 5.334% | 2.151% |
| +25% report | 0/42 | 21/42 | **21/42** | **9/42** | 7.435% | 5.334% |
| +35% report | 0/42 | 21/42 | 21/42 | 21/42 | 7.435% | 7.435% |
| Stale 8,000 W report | 0/42 | 21/42 | 21/42 | 21/42 | 7.435% | 7.435% |

All proxy percentages are calculated from summed action-weighted commanded HVAC effort relative to the anchor's aggregate proxy `6423.462165665627` (not metered electrical energy). The original V1-G mean paired percentage reduction under accurate reports is **5.356791%**, while interval-25 is **2.141890%**. Aggregate and mean-paired reductions must not be conflated.

For accurate reports, interval-25 uses the energy-saving deadband on only **12 of 42** conditions; the other **30** use the anchor. Original V1-G activates the deadband on **30 of 42**. The interval-25 absence of budget failures under accurate metadata is therefore a consequence of a conservative routing choice on this cohort, not proof of a thermal safety guarantee.

### Physical fixed-deadband failures by actual capacity

| True capacity, W/zone | Failures / 6 | Breakdown |
|---:|---:|---|
| 3,900 | 6/6 | 3 adverse, 3 compensating |
| 4,000 | 6/6 | 3 adverse, 3 compensating |
| 4,100 | **6/6** | 3 adverse, 3 compensating |
| 4,800 | 2/6 | 1 adverse, 1 compensating |
| 5,000 | 1/6 | 1 adverse, 0 compensating |
| 5,200 | 0/6 | None in tested development days |
| 6,000 | 0/6 | None in tested development days |

The full maximum raw cost for fixed-deadband control is **45.965039**, against cumulative budget **14.4**. The anchor maximum raw cost is **0.062638**. None of these episode maxima are electrical energy measurements.

### Mechanism

The audited Stage 5 generator implements the two switches as:

```python
if policy == 'original_v1g_gate':
    return float(report_capacity_w > LOW_CAP_W + 1e-9)
if policy == 'interval25_gate':
    return float(report_capacity_w > 1.25 * LOW_CAP_W + 1e-9)
```

where `LOW_CAP_W = 4000.0`. For 25% overreporting, `reported_capacity=1.25*true_capacity`. A report above 5,000 W implies true capacity above 4,000 W **if the reporting bound holds**. However, the fixed deadband fails at true 4,100 W in **all six** tested shift/day configurations, and at 4,800 and 5,000 W in some. Thus the robust threshold protects the *old nominal switch boundary*, not a validated comfort-safe operating region.

For 35% overreporting or a stale 8,000 W report, the assumed error bound is violated and the interval gate activates the deadband on all 42 configurations. Neither version includes a runtime confidence check on the capacity report in this experiment.

### Evaluation methodology and caveats

- The two physical laws were simulated at each actual capacity. Capacity report error changes **which recorded trajectory is chosen**; it does **not** change the plant dynamics or the observation seen by those physical controllers. The 672 routed rows are post-hoc deterministic counterfactuals, not 672 fresh closed-loop rollouts.
- Sensor corrections were performed by the frozen bias estimator. No new estimator training or RL policy training is supported by this Stage 5 archive.
- `info['zone_temperature']` is read for post-step evaluation and maximum deviation, not for current-step action selection in the inspected Stage 5 runner. Complete repository-wide leakage absence cannot be proven from these archives.
- The sample contains two compound-shift families and just three validation days repeated across seven capacity settings. Treat day/shift as clustered; nominal binomial uncertainty across all 42 configurations would overstate sample independence.
- The Stage 5 result is exploratory development evidence; no independent final-test evaluation is documented. **Final test: NOT RUN.**
- The original V1-G and estimator remain frozen by design; full workstation-wide file-integrity status after this result is **UNVERIFIED** by these uploaded archives alone, although the preflight logs show no errors.

## Publication implication

**Supported:** A simple metadata-error-bound threshold can prevent a known mistaken switch below 4,000 W while failing at higher capacities because thermal feasibility depends on the compound load, calendar day and comfort constraint. A capacity-only switch needs a separately validated *comfort-safe* threshold/region, rather than copying the original policy's 4 kW switching point.

**Not supported:** A guarantee of comfort-budget satisfaction under 25% capacity uncertainty, reliable fault detection, safe online budget-aware adaptation, measured electricity savings, a new RL optimizer, or independent generalization.

**Recommended publication positioning:** Empirical *failure-mechanism and benchmarking* paper, or a substantive method paper **only after** introducing and independently validating a risk-aware comfort-margin check. A prompt preprint can present the experimental finding; a high-impact journal paper still needs independent evidence, credible baseline comparisons and stronger generalization.

## Independent literature positioning (checked 2026-11-04)

- *Safe deep reinforcement learning for building energy management* (*Applied Energy*, 2025): DRL plus MPC safety filtering; https://doi.org/10.1016/j.apenergy.2024.124328
- *AE-TD3 with adaptive expert guidance* (*Energy and Buildings*, 2026): dynamic expert rules for HVAC RL; https://doi.org/10.1016/j.enbuild.2025.116744
- *Uncertainty-Aware Adaptive Control for Human-Centric Cyber-Physical Indoor Spaces* (IEEE CoDIT, 2026): uncertainty-aware interval MPC; https://ieeexplore.ieee.org/abstract/document/11631286/

These are **selected close neighbors**, not a completed systematic review. The requested 100–150+ full-paper gate remains open.

## Next decision

1. Freeze and publish these Stage 5 **negative and positive exploratory results** with the exact manifest and CSV checksums; do not hide the 9/42 failures at +25%.
2. Do **not** select a supposedly safe >5,200 W threshold solely because there were zero failures among the six tested cases at each of 5,200 and 6,000 W.
3. If pursuing a method contribution, specify a **risk-aware, time-dependent forecast or budget guard**, including allowable online inputs and a mismatch/fallback pathway; preregister development-only ablations and stopping criteria *before* seeing new validation outcomes.
4. Reserve a truly independent cohort and ideally a second building model for the locked evaluation. No test-set access or hyperparameter tuning based on confirmatory data.
