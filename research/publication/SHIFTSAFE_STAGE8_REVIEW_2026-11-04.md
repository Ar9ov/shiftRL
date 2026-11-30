# ShiftSafe-Energy — Stage 8 historical provenance review

**Source:** `research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json` provided by the workstation, generated `2026-11-04T04:55:50.980906+00:00`.

**Reported status:** `HISTORICAL_INDEPENDENCE_STILL_UNVERIFIED`.

## Supported observations

- 106 JSON metadata files and 117 Python source files were inspected by the Stage 8 scanner.
- The scanner reported 15 metadata review signals and 75 source files with matches to test/split-related patterns. These are **review leads**, not 15/75 confirmed leakages.
- No inspected metadata declared `test_used=true` (`declared_positive_test_used=[]`). Missing declarations cannot prove no access.
- Git history was unavailable (`git_history.available=false` and `git_head="UNVERIFIED"`).
- Proposed candidate days: `6,13,19,86,93,99,166,173,179,266,273,279`.
- `results/shifts_v1_smoke/manifest.json`: `test_day_seeds` mentions `6,13,19`.
- `results/shifts_v1_1_calibration/manifest.json`: `test_day_seeds` mentions `6,99,166,266`.
- `results/shifts_v1_2_calibration/manifest.json`: `test_day_seeds` mentions `6,99,166,266`.
- `results/shift_benchmark_v1/manifest.json`: `test_day_seeds` declares all 12 candidate days; by itself this may only define the split.
- The report contains filenames under `results/bc_v1_test/`, `results/iql_v1_test/`, and `results/cql_v2_test_v1/`. Stage 8 did not open their outcomes, so this is not independent proof of which days they evaluated or whether their results informed the current controller.
- `test_or_final_result_contents_opened=false` and `independent_confirmation_run="NOT RUN"` were declared by the Stage 8 scanner.

## Decision

**HOLD** the proposed independent evaluation. Verify whether historical smoke/calibration jobs merely **declared** test seeds, or **executed and inspected** reserved-day trajectories, and whether benchmark/model decisions depended on them. If this cannot be verified, preregister a genuinely fresh test cohort rather than represent the old one as untouched.

The development-only empirical paper may be written in parallel, explicitly labeling Stage 4B/5 results exploratory and making no independent-generalization claim.
