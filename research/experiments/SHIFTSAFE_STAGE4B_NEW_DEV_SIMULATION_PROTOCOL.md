# ShiftSafe Stage 4B — New Development-Only Simulation Protocol

**Written before any Stage 4B runs. Status: NOT RUN.**

## Question

Can an uncertainty-aware capacity-report gate avoid erroneous activation of a fixed 1°C deadband when the known simulator's effective actuation capacity is overreported by 25%, without losing the reported energy-effort advantage in higher-capacity cases?

## Frozen vs new

- **Do not modify** `tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py`, the V1-B bias-estimator `.pt`, the SHA256 freeze manifest, or any previous results.
- New script: `tools/run_shiftsafe_stage4b_capacity_metadata_validation.py`.
- Frozen exact code/checkpoint SHA-256 are verified at runtime.
- Effective capacity is from the frozen shift preset / physical simulator. Only the *policy-selection metadata* is multiplied by 1.25. The plant is not altered by the reporting error.
- A metadata error of 25% is an intentionally injected synthetic scenario, **not a measured error distribution**.

## Development cohort

- Six fixed days `[10,30,50,70,90,110]`, all validation split residues (10 mod 20), different from V1-F/G `[3,77,150,217,290,363]`.
- Historical reuse in *other* project experiments has **not** been exhaustively audited; do not call this cohort untouched or independent final testing.
- Four frozen shifts: `compound_adverse`, `compound_compensating`, `hvac_50`, `hvac_75`.
- Two metadata regimes: accurate ×1.00; capacity overreported ×1.25.
- Four policies: anchor `d0`, fixed `d1`, original V1-G gate threshold 4000 W, and predeclared 25%-bounded gate threshold 5000 W.
- Per-condition paired comparisons use the same day seed and shift.
- Full: 6 × 4 × 2 × 4 = 192 episode evaluations. Smoke: 1 × 4 × 2 × 4 = 32 episode evaluations.
- Total comfort cost `C=Σ_t mean_i max(|T_true_i−target_i|−2°C, 0)`, budget `C<=14.4`. Report instantaneous out-of-band frequency separately.
- Energy proxy `Σ_t Σ_i |action_i| P_true Δt/3.6e6` (not electricity).

## Steps and stopping criteria

1. Check local `git status --short` and original SHA256 manifests; archive terminal output in `audits/v1g/reports/`.
2. Run Stage 4B **smoke**. STOP if frozen hash differs, seeds leave validation split, NaNs appear, episodes are not 288 steps, or outputs violate reproducibility checks. A genuine comfort-budget exceedance is an *outcome*, not a reason to hide the run.
3. Inspect all 32 smoke rows. If sane, run the frozen 192-episode **full development** comparison exactly once. Do not adjust thresholds after seeing smoke without giving any adjusted design a new version and recording the change.
4. Preserve manifest, stdout, CSV and SHA hashes; use raw counts, paired energy ratios, max cost, step-level violations, shift-family tables.
5. **GO for preprint drafting:** complete full development experiment; no missing/NaN metrics; exact cohort provenance; transparent negative cases; full limitations and no false safety guarantees. **GO for strong journal claims:** additionally conduct independent confirmation and ideally a second standardized building benchmark.
6. If original gate and robust variant are indistinguishable or robust variant fails under bound-satisfying overreporting, conclude the proposed correction has not shown a benefit; report it as such.

## Commands (to run on user's workstation; NOT RUN here)

```bash
cd ~/rl/shiftsafe-energy
source .venv/bin/activate
python -B tools/run_shiftsafe_stage4b_capacity_metadata_validation.py --repo "$PWD" --phase smoke \
  | tee audits/v1g/reports/SHIFTSAFE_STAGE4B_SMOKE_LOG.txt
python -B tools/run_shiftsafe_stage4b_capacity_metadata_validation.py --repo "$PWD" --phase full \
  | tee audits/v1g/reports/SHIFTSAFE_STAGE4B_FULL_LOG.txt
```

Outputs are NEW directories only: `results/shiftsafe_stage4b_capacity_metadata_smoke_v1/` and `results/shiftsafe_stage4b_capacity_metadata_full_v1/`. Runner refuses overwrite. The Stage 4B runner has been syntax-checked but **has not been executed against the user's installed simulator/checkpoint**.

## Remaining non-optional scientific work

- Audit all prior project seeds to establish data-selection provenance.
- Independently evaluate fixed protocol on a locked holdout only after methodology is finalized; do not tune on final data.
- Where feasible benchmark across a second building (e.g. BOPTEST) and compare to conventional rule-based/predictive approaches.
- Finish the verified 100–150-paper literature matrix if that remains the user's publication gate; the existing literature screening is incomplete.
