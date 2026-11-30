# ShiftSafe-Energy — Stage 8B historical-use disposition

Date: 2026-11-04  
Basis: uploaded `SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json` plus the user-reported workstation output.  
Status: **COMPLETE (decision based on limited evidence); do not certify old test data as untouched.**

## Workstation outcome

- Four Stage 8B unit tests: PASS (`Ran 4 tests ... OK`).
- Triage: `TRIAGE_COMPLETE_MANUAL_REVIEW_REQUIRED`.
- Audit verdict: `HOLD_CONFIRMATORY_EVALUATION`.
- Manifests inspected: 4; source matches: 32. The 32 matches are *lines*, not 32 executed tests.
- Result path on workstation: `research/publication/SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json`.

## Primary evidence (source snippets copied from audit report)

The report quotes `scripts/evaluate_shifts.py`:

```python
test_days = evenly_spaced_subset(list(split.test), args.num_test_days)
```

and later:

```python
for seed in test_days:
    m = evaluate_policy_episode(
```

and records:

```python
"test_day_seeds": test_days,
```

The report also lists historical output file names `episode_metrics.csv`, `summary.csv`, and `manifest.json` in each of:

- `results/shifts_v1_smoke/`
- `results/shifts_v1_1_calibration/`
- `results/shifts_v1_2_calibration/`

The corresponding manifest fields record:

| Manifest | Recorded test days |
|---|---|
| `results/shifts_v1_smoke/manifest.json` | 6, 13, 19, 26 |
| `results/shifts_v1_1_calibration/manifest.json` | 6, 39, 73, 99, 133, 166, 199, 233, 266, 293, 326, 359 |
| `results/shifts_v1_2_calibration/manifest.json` | 6, 39, 73, 99, 133, 166, 199, 233, 266, 293, 326, 359 |

Additional references show historical evaluation scripts capable of using reserved test seeds: `scripts/evaluate_bc.py`, `scripts/evaluate_cql.py`, `scripts/evaluate_iql.py`, `scripts/evaluate_td3bc.py`, `scripts/evaluate_cpq_v1_final_test.py`. The historical scan also listed `bc_v1_test`, `iql_v1_test`, and `cql_v2_test_v1` result names. **These paths alone do not prove execution or influence on ShiftSafe policy selection.**

## Decision

1. The original reserved 54-day test cohort is **not defensible as demonstrably untouched** for the proposed ShiftSafe-Energy confirmatory evaluation. Its historical usage is a serious risk, not a proven end-to-end leakage trace.
2. **DO NOT RUN** the prior Stage 7 proposal of 336 simulator rollouts / 2,688 routed outcomes on the original 12 proposed test days (`6,13,19,86,93,99,166,173,179,266,273,279`).
3. Retain the already verified Stage 4B and Stage 5 results as exploratory, development-only findings. Never relabel them as holdout evidence.
4. Preregister and use a **genuinely new evaluation source** before reporting generalization. Prefer an independent building/weather dataset or separate benchmark with independently audited prior use. Merely selecting other days from the original frozen test split does not establish independence.
5. No frozen controller, results, or SHA256 manifest should be edited to implement this decision.

## Still UNVERIFIED

- Exact shell commands and execution receipts for historic smoke/calibration runs.
- Whether those historical test-day outcomes were actively consulted to tune ShiftSafe-Energy.
- Complete use of the original 54-day set by the historical baseline evaluations.
- Git history (absent from scanner output), erased files, remote jobs, and external logs.

This decision does **not** accuse the project of proven label leakage. It denies the much stronger claim that the old cohort is *untouched independent confirmation*.
