# ShiftSafe-Energy — Publishable Research Concept

**Research note | 4 November 2026**

**Status:** Hypothesis and pre-registration draft; **not** a submission-ready proof. V1-G frozen; selected broad-validation cohort is not an independent test. This note is based on the user-provided handoff plus publisher/official abstracts researched through 4 Nov 2026. The local experiments were not independently rerun.

## Proposed manuscript

**Working title:** *Comfort Budgets, Not Setpoints: Capacity-Conditioned Energy Reduction under Compound Observation and Actuation Shifts in Building Control*

**Fallback title:** *ShiftSafe-Energy: An Empirical Study of Capacity-Gated Comfort Slack under Distribution Shift*

### Draft abstract (strictly within current evidence)

Building control policies are frequently evaluated with weighted rewards combining thermal deviation and actuation effort, although operational comfort is often specified as a bounded constraint rather than an exact-temperature tracking objective. We investigate this mismatch in a simulated multizone HVAC setting with shifted observations, weather conditions, seasons, and actuation capacity. ShiftSafe-Energy couples an offline-trained estimator for structured additive temperature-observation bias to a frozen proportional safety anchor and a capacity-conditioned deadband governor. In a development cohort of 90 episodes, the selected governor exhibited no recorded cumulative comfort-budget exceedances and a 15.33% reduction in an action-weighted HVAC actuation-energy proxy compared with the anchor; the largest reported comfort cost was 0.5989 relative to a budget of 14.4. These results are exploratory because the development cohort informed policy selection. We identify three questions for a confirmatory evaluation: whether the energy–comfort trade-off persists on a locked held-out test; whether capacity conditioning outperforms conventional fixed deadbands and stronger controllers; and how the result degrades when effective actuator capacity is unknown or sensor errors violate the estimator assumptions. We provide a pre-specified comparison and reporting framework intended to distinguish apparent reward improvements from operationally feasible energy reduction. No physical electrical-energy savings or formal safety certification are claimed.

## A falsifiable central hypothesis

> Under a pre-specified comfort budget, conditioning a simple comfort deadband on a *deployable* capacity signal improves the energy–comfort Pareto frontier relative to a fixed deadband across a pre-specified set of compound shifts, without increasing the held-out safety failure rate beyond a predeclared tolerance.

This hypothesis **fails** if the fixed-deadband baseline achieves an equal or better Pareto frontier; the capacity signal is oracle-only; the constraint ceases to hold on held-out episodes; or the effect disappears under building/model transfer.

## What has been observed vs what has not

| Item | Status |
|---|---|
| 90 broad-validation episodes; 0 budget failures | Reported in project handoff; development data, not independently rerun |
| Maximum reported cumulative comfort cost 0.5989 against budget 14.4 | Reported in project handoff; verify cost definition and aggregation |
| 15.33% smaller integrated commanded-actuation proxy | Reported in project handoff; not metered electricity |
| V1-G 4 kW nominal-capacity gate and 1°C deadband | Frozen candidate; no additional tuning authorized |
| General safety or robustness guarantee | **Not established** |
| Online diagnosis of unknown degraded actuator | **Not established** |
| Performance on a second building simulator | **Not established** |
| Untouched confirmatory outcome | **Not obtained; do not open final test** |

The reported cost maximum uses about **4.16%** of the comfort budget. This may indicate a *nonbinding* constraint, which is a major threat to the research claim. Tighter budgets or stress levels must be predeclared on development data and evaluated without post-hoc selection.

A 0/90 failure observation alone is not strong deployment assurance. Under the *strong, potentially unrealistic* assumption of independent identically distributed Bernoulli episodes, the one-sided 95% Clopper–Pearson upper bound for failure probability is approximately **3.27%**. No such bound applies without relevant independence/exchangeability assumptions, and selection on those episodes invalidates a confirmatory interpretation.

## Controlled mechanism and observability

The project handoff specifies corrected temperature as `T_corrected = T_observed - b_hat`, a frozen proportional anchor `a_safe = 0.25 (22 - T_corrected)`, and the candidate governor

```
if max_power <= 4 kW / zone:
    d = 0 degC
else:
    d = 1 degC

a_i = 0.25 * sign(e_i) * max(abs(e_i) - d, 0)
e_i = 22 - T_corrected_i
```

Reading simulator `max_power` is **not** equivalent to measuring effective `available_power(t)` during an actuator fault. Factorially vary the nominal parameter and true actuator effectiveness and report all outcomes. Similarly, additive common-mode bias is generally not identifiable from corrupted temperatures alone: for arbitrary constant `delta`, `T_obs = T_true + b = (T_true + delta) + (b - delta)`. Document the actual reference channels or temporal/physical assumptions used to make the estimator identifiable, and audit whether any simulator fault label or ground-truth bias leaks into its inputs.

## Reproducible experiment matrix (development-only until pre-registration)

1. **Frozen comparators:** unchanged safety anchor; V1-G; always-on 1°C deadband; no-deadband; conventional hysteresis/PI; feasible robust MPC. Avoid retuning V1-G during comparison.
2. **Component ablations:** raw observation versus frozen estimator; corrected observation; oracle-corrected observation (diagnostic upper bound); capacity label disabled; nominal versus effective capacity; frozen fallback intervention.
3. **Factorial shifts:** observation additive bias magnitude and duration; independent per-sensor biases; dropout and drift (stress, not assumed correction capability); seasons and weather; rated capacity and actual capacity loss; combined faults.
4. **Meaningful safety:** reproduce exact `c_t` definition; run predeclared budget sensitivity; report exceedance count, maximum cost, p95/CVaR, zone-time violation hours and intervention frequency. Report results per shift family and worst-case, not only global means.
5. **Effort and energy:** report normalized action-integral separately from thermal-capacity-weighted proxy; only report electrical kWh where electrical equipment-power mapping is established.
6. **Transfer:** at least one truly different thermal model/testbed (e.g. BOPTEST) with its own untuned configuration; test transfer rather than reinterpret a single simulator's outputs as universal results.
7. **Statistical confirmation:** pair exogenous weather/seeds and horizons across policies; calculate episode-wise differences and stratified bootstrap 95% confidence intervals. Predefine primary endpoint, tolerable safety failure rate and decision rule.
8. **Leakage audit:** record exactly which episodes influenced all choices. The current 90-episode cohort is *development*. Lock manuscript figures, protocol, code and thresholds before opening any fresh confirmatory test.

## Critical acceptance criteria for publication

The paper can make a substantive **mechanism** contribution if: (a) capacity conditioning consistently outperforms fixed-deadband controls in matched experiments; (b) its capacity input can exist in real deployment without oracle leakage; (c) the safety constraint is actually challenged; and (d) paired held-out analysis supports the effect under compound shifts. Otherwise, the scientifically honest publication angle is a **negative/benchmarking paper** on reward–constraint misalignment and the limits of robust HVAC control claims—not an algorithm novelty paper.

## Likely publication fit (scope, not quartile certification)

*Energy and Buildings*, *Applied Energy*, and *Building and Environment* align with HVAC energy, operational constraints, and fault-resilience studies; a high-ranking RL conference would require clearer algorithmic/general theoretical novelty. Journal quartiles/CORE classifications have not been independently audited and are not asserted here.

## Primary literature supporting the research position

- Hsu, Hu & Fisac (2024), *The Safety Filter: A Unified View of Safety-Critical Control in Autonomous Systems*: https://doi.org/10.1146/annurev-control-071723-102940
- Guo et al. (2025), *Constraint-Conditioned Actor-Critic for Offline Safe Reinforcement Learning*: https://proceedings.iclr.cc/paper_files/paper/2025/hash/67089958e98b243d5cc1881ad60418b8-Abstract-Conference.html
- Liu, Li & Zhang (2025), *C2IQL*: https://proceedings.mlr.press/v267/liu25ai.html
- Chemingui et al. (2025), *Constraint-Adaptive Policy Switching*: https://ojs.aaai.org/index.php/AAAI/article/view/33726
- *Safe deep reinforcement learning for building energy management* (2025): https://doi.org/10.1016/j.apenergy.2024.124328
- *Physics-aware adaptive model predictive control guided by reinforcement learning for enhanced cyber-resilience of building energy systems* (2026): https://doi.org/10.1016/j.enconman.2025.120990
- Wang et al. (2026), *Experimental evaluation of offline reinforcement learning for HVAC control in buildings*: https://doi.org/10.1016/j.engappai.2026.116026
- *Reward function design in reinforcement learning for HVAC Control* (2025): https://doi.org/10.1016/j.enbuild.2025.116439
- *Fault Injection with Multiple Fault Patterns for Experimental Evaluation of Demand-Controlled Ventilation and Heating Systems* (2022): https://doi.org/10.3390/s22218180
- SustainGym BuildingEnv documentation: https://chrisyeh96.github.io/sustaingym/api/sustaingym/envs/building/env/index.html
- U.S. DOE BOPTEST reference: https://www.energy.gov/cmei/buildings/boptest-building-operations-testing-framework

The accompanying spreadsheet contains **64 distinct scholarly research records (including preprints and a thesis)** screened at publisher/official-abstract level with categorization, URLs, relevance, limitations, proposed experiment protocol, novelty assessment, and a claim-evidence register. The requested 100–150+ individually audited paper gate **remains open**, and this document does not imply it has been met.
