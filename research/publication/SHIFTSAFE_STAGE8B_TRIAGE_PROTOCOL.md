# ShiftSafe-Energy: Stage 8B — historical reserved-day triage

## Rationale

Stage 8 returned `HISTORICAL_INDEPENDENCE_STILL_UNVERIFIED`, not a clean independence certificate. Four manifests include the proposed reserved-day IDs; three relate to historical smoke/calibration runs and one to benchmark definition. Prior `*_test` directories also exist by filename.

The objective is narrow: determine whether those historical references record *declared split membership* or *actual use for calibration/model selection*. Until this is established, the Stage 7 proposal cannot be called untouched independent confirmation.

## Evidence boundary

Read only three historical development manifest files plus `results/shift_benchmark_v1/manifest.json`, Python source, and names of files in three development directories. Do not open historical `*_test` metrics, terminal outputs, model checkpoints, or final-test datasets. Do not run a simulator. Never modify frozen source or results.

## Source questions to answer

1. Which source script wrote `results/shifts_v1_smoke/manifest.json` and the `v1_1` / `v1_2` calibration manifests?
2. Does the code merely record `test_day_seeds`, or does it reset/step a simulator on these days?
3. Were any results from reserved-day simulations used to tune benchmark parameters, change controller choices, or decide later experiments?
4. Were earlier `bc_v1_test`, `iql_v1_test`, or `cql_v2_test` outcome folders reviewed in a way that influenced this study? Their names alone are insufficient proof.
5. Is Git history absent? If so, can shell history or external execution logs be recovered without inspecting reserved outcomes?

## Decision

- If test days were used in benchmark calibration or model selection, **reject the Stage 7 proposed holdout as untouched**.
- If days were declared but not executed, record exact source/log proof, and still label any unobservable historical access as `UNVERIFIED`.
- If no reliable independence proof is available, create and preregister a new holdout cohort and freeze it before executing; evaluate only once.
- The current empirical preprint can proceed with development-set claims while independent confirmation is pending.
