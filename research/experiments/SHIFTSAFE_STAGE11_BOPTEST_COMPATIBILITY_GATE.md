# Stage 11: external benchmark capability gate — DRAFT / NOT RUN

**Status:** PRE-REGISTRATION NOT LOCKED; EXTERNAL BENCHMARK NOT YET EXECUTED. This does not authorize controller rollout or looking at a confirmatory outcome.

## Purpose

Select an independently sourced building/control test case and determine whether a meaningful **qualitative mechanism replication** is feasible, without silently equating SustainGym control/comfort/effort metrics to an external simulator.

## Official sources

- BOPTEST API: https://ibpsa.github.io/project1-boptest/docs-userguide/api.html
- BOPTEST setup: https://ibpsa.github.io/project1-boptest/docs-userguide/getting_started.html
- Available cases: https://ibpsa.github.io/project1-boptest/testcases/

## Candidate

Start with **Multizone Office Simple Air** as a *candidate*, not an already selected/evaluated case. Confirm the actual case ID using the running `/testcases` endpoint. If unsuitable (actuator controllability, meaningful comfort measures, thermal limits), assess another case, and record the decision **without reading confirmation outcomes**.

## Mandatory mapping table (fill from case-specific API metadata)

| Required | Mapped BOPTEST point(s) | Units and conversion | Verified? |
|---|---|---|---|
| Zone temperature observation | TBD | Kelvin to Celsius only if confirmed | NO |
| True comfort performance | TBD | official thermal discomfort KPI or custom  | NO |
| Target/setpoint | TBD | space temperature target not blindly 22°C | NO |
| Writable HVAC actuation | TBD | not necessarily signed normalized [-1,1] | NO |
| Baseline operational controller | TBD | retain BOPTEST embedded reference if appropriate | NO |
| Actuation capacity (true vs reported) | TBD | separate plant modification and metadata manipulation | NO |
| Energy/effort | TBD | BOPTEST `ener_tot` may be real model energy KPI; not our action proxy | NO |
| Weather/shift model | TBD | case-specific scenarios/conditions | NO |

**Correction:** no BOPTEST result should be reported as the SustainGym `C_H <= 14.4` constraint unless its exact time-step units, temperature variables, horizon, targets, and averaging convention are intentionally recreated and scientifically justified. BOPTEST's built-in `tdis_tot` (Kh/zone) and `ener_tot` (kWh/m²) are not interchangeable with those metrics.

## Stages

1. Read-only discovery: `/version` and `/testcases`; save JSON under `research/publication/evidence/`.
2. Optional metadata inspection: explicit `--case CASE_ID --confirm-select` starts a case session, only reads `/name`, `/measurements`, `/inputs`, `/step`, `/scenario`, `/forecast_points`, then stops. **No `/advance` or `/initialize`.**
3. Record case/version/date/release commit, physical actuator authority, target, cost/comfort feasibility, and why this case was chosen. Preserve output and software/license metadata.
4. If the current controllers cannot be transferred without changing action semantics, do **not** claim frozen-controller external validation. Develop a separately labeled transfer adapter or stop with `INCOMPATIBLE_CASE`.
5. Before executing any substantive benchmark: freeze exact mapping source, scenario grid, baseline, report perturbation definitions, evaluation metrics, pairing unit, failure criteria and source hashes. Independently review the preregistration.
6. Only then run development smoke for adapter correctness. For confirmatory set, run the locked experiment once. Any newly designed adapter introduces a separate tuning/development stage before confirmation.

## Failure/stop rules

- Source or units unknown -> HOLD.
- No writable equivalent HVAC control action -> INCOMPATIBLE_CASE.
- No operational way to vary true plant capacity separately from reported capacity -> cannot replicate the **capacity-reporting causal mechanism**; label a narrower sensitivity experiment instead.
- No frozen, feasible controller transfer -> NOT an independent confirmation of frozen V1-G; label transfer study.
- `GET` capability probe fails -> resolve installation, do not invent an adapter.
- Historical use of candidate data in model selection -> not independent; choose another source.

## Research claims that could be tested

- Broad *mechanism* replication: reported authority correct to its stated bounds can coexist with comfort-budget violations.
- Not a theorem that any particular 25% gate universally fails.
- Negative or null results must be published alongside positive ones; no post-confirmatory threshold tuning.

**Results:** NOT RUN.
