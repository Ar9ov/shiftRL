# ShiftSafe-Energy Stage 4 — DEVELOPMENT-ONLY Pre-Registration Draft

Status: **draft—not yet executed or approved as an untouched confirmation**. Reference: `audits/v1g/reports/SHIFTSAFE_STAGE3_SCIENTIFIC_FINDINGS_2026-11-04.md`.

## Locked primary question

Does a fixed capacity-gated 1°C deadband outperform the fixed 1°C deadband on cumulative comfort-budget exceedance, at the cost of limited additional action-weighted effort, when low capacity is crossed with adverse ambient and sensor regimes?

## Existing policies; no retraining or tuning

A. Frozen bias-corrected proportional anchor (d=0°C); B. fixed d=1°C; C. fixed d=1.5°C (stress comparator); D. frozen V1-G with threshold 4,000 W/zone and d∈{0,1°C}. Freeze hashes before every development experiment. Candidate alternatives developed later get separate version names; never edit V1-G.

## Evaluation factors

- True capacity scale: {1.00,0.75,0.50}; whether known capacity metadata is correct, 10–25% high/low, or stale.
- Weather ambient offset: {0,+4,+8}°C; include summer-conditioned scenarios already used, but distinguish existing development evidence from new simulations.
- Observation bias: {0,−2,+2}°C in common-mode channels; do **not** treat six sign/magnitude perturbations of one day as six independent weather realizations.
- Comfort bands: original 2.0°C; prespecified sensitivity bounds 1.5°C and 2.5°C evaluated from logged full temperature trajectories, not retrospective episode summaries.
- Day seeds: predetermined from *validation* partition; exclude six seeds already used for V1-F/V1-G comparison. Verify training provenance and any earlier experimental seed reuse before using the adjective 'untouched'. **No test days**.

## Primary outcomes

1. Episode cumulative mean-excess cost `C=Σ_t mean_i max(|Ttrue_i(t)−target_i|−2°C,0)` and budget exceedance `I(C>14.4)`.
2. Action-weighted HVAC effort proxy `E_proxy=Σ_tΣ_i |a_i|P_max Δt/3.6e6`; distinguish mean paired percent change from aggregate change.
3. Step-level any-zone out-of-band rate; per-zone temperature excursion; max single-step excess.
4. Switching correctness when capacity metadata is inaccurate; safety violations induced by metadata/telemetry delay.

## Statistical hygiene

- Pair policies on identical preset/day seeds, but cluster uncertainty summaries by shift family and/or day, not 90 nominally independent deployments.
- Present raw counts and shift-specific tables; do not claim zero observed failures implies a probabilistic or formal guarantee.
- Report all planned comparisons, including negative outcomes; no post-hoc threshold tuning on the same evaluation cohort.
- Fix the protocol, models, seeds, metrics, and inclusion rules before opening any independent test cohort.

## Engineering guardrails

Do not import or execute the frozen source during source audits. Do not modify `results/` or original `tools/run_shiftsafe_...` code. New development-only simulator runners, if authorized later, must live in a new versioned `tools/` file and write to a new `results/` subdirectory with SHA-256 provenance.
