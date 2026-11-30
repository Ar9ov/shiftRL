# ShiftSafe-Energy — Stage 7 confirmatory protocol (PRE-LOCK PROPOSAL)

**Status:** PRE-LOCK PROPOSAL. **Independent evaluation: NOT RUN.** This is not approval to open final/test artifacts. Date: 2026-11-04.

## Scope and key hypothesis

Empirically test the distinction between (1) capacity reporting accuracy and (2) cumulative thermal-comfort feasibility of a fixed deadband. Our published claim, if supported, will be a **documented failure mechanism**, not a new safe-RL algorithm, a safety certificate, or measured electrical energy savings.

## Existing evidence (all development)

- Historical 90 episodes: V1-F fixed 1°C deadband 11/90 failures, V1-G capacity gate 0/90; V1-G mean paired actuation-proxy reduction 15.33% against anchor.
- Stage 4B: 24 unique shift/day conditions across policies and metadata modes; under +25% overreport, original gate 11/24 failures, interval25 0/24.
- Stage 5: 42 unique shift/day/true-capacity conditions; under accurate capacity original gate 9/42 failures and interval25 0/42; under +25% overreport original gate 21/42 and interval25 9/42. These are NOT confirmatory findings.

## Prerequisite checks (no test outcomes may be read)

1. Complete the Stage 7 source/split provenance audit; no broken frozen SHA, and Stage 6 development freeze status must be `PASS_DEVELOPMENT_EVIDENCE_FREEZE`.
2. Review git history, past experiment manifests, old notebooks and shell/train logs for previous use of the candidate test days. The automated audit only checks an explicit development allowlist: **it cannot establish absence of historical test usage**.
3. Confirm test-day availability and permissible use from *source and protocol definitions only*, without inspecting test observations, rewards, trajectories or metrics.
4. Obtain author/team approval for the prespecified evaluation, resources, manuscript claims and archival code. If historical test use is detected, STOP and construct a new truly independent cohort before making a confirmatory claim.
5. Freeze this document, source version/hashes and statistical analysis plan. After viewing outcomes, no changes to policies, capacity thresholds, scenario set, primary metrics, or exclusions.

## Proposed independent cohort (NOT LOCKED)

Day indices below are derived solely from the source-level, deterministic interleaved split (`test_residues=(6,13,19)`, `period=20`). They do **not** imply that those days have never been used previously.

- Candidate test days (0-indexed): **6, 13, 19, 86, 93, 99, 166, 173, 179, 266, 273, 279** (12 spread across the year).
- Compound scenarios: `compound_adverse`, `compound_compensating`.
- True capacity (W/zone): **3900, 4000, 4100, 4800, 5000, 5200, 6000**.
- Reporting conditions: `accurate`, `overreported_25pct`, `overreported_35pct`, `stale_8000w` (consistent with Stage 5 nomenclature; verify exact string names against frozen runner).
- Prespecified controllers: `anchor_d0`, `fixed_d1`, `original_v1g_gate` (reported capacity `> 4000`), `interval25_gate` (reported capacity `> 5000`). Strict `>` is intentional; never retune on confirmatory outcomes.
- If the Stage 5 two-action-law reconstruction remains exactly valid, **336 physical simulator rollouts** = 12 days × 2 shifts × 7 capacities × 2 physical laws; **2,688 routed outcomes** = 12 × 2 × 7 × 4 reporting conditions × 4 controller names. Reconstructed outcomes are not independent rollouts.
- One physical scenario = one (day, compound shift, true capacity) triple; **168 unique scenarios**. Comparisons are paired by scenario; all four metadata modes reuse the same physical trajectories.

## Primary, secondary and guardrail outcomes

- Primary: episode-level indicator `sum(info["cost"]) > 14.4`, reported separately by controller and reporting condition, and paired failure differences. Also publish excess amount/max cumulative cost per scenario.
- Secondary: `sum_t sum_i abs(action_i,t) * true_max_power_i,t * dt`, labelled **commanded HVAC effort proxy, not measured electrical energy**. Report both unweighted mean paired percentage difference and ratio of aggregate sums vs `anchor_d0`.
- Additional: instantaneous over-2°C deviation prevalence; max true-temperature deviation for evaluation only; fraction of cases where deadband is active; cluster-level descriptive uncertainty intervals by day, with no population guarantee inferred from zero observed failures.
- Group/report by shift and true capacity; do not conflate derived routing records with independent scenarios.
- Prespecified invalid-run criteria: missing frozen hash, duplicate/missing physical scenario, mismatched trajectory routing, source/split mismatch, nonfinite essential metric, or execution error. Investigate and record invalid runs; do not delete hard scenarios post-hoc.
- Policy budget failures are **results**, not pipeline errors: keep them in the dataset and report them even if they disconfirm the hypothesis.

## Claims and stopping rules

- Any observed budget exceedance in the interval25 gate invalidates a claim of zero failures for that test cohort and all guaranteed-safety language; do not retune the threshold after seeing the data.
- If the original gate never fails in the new cohort, report that limitation; do not manufacture a negative effect.
- If the archive or split history is insufficient to establish independence, publish development results as exploratory only and label the confirmatory test **NOT RUN**.
- Do not expose the final-test result set for iterative debugging. All pre-execution debugging belongs to development-only runs.

## Remaining publication work

- Targeted full-text review of closest safety-filter, robust MPC, sensor-corruption and HVAC controller-switching work; cite verified primary publications. Full requested 100–150+ review remains OPEN.
- Manuscript results and code release must preserve frozen-code provenance, distinctions between proxy energy and real electricity, and development vs independent results.
- Author/venue approval and external review remain outstanding; no publication or acceptance is guaranteed.
