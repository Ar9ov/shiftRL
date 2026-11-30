# Stage 6 — evidence freeze and confirmatory evaluation lock

**Status:** Development evidence and publication narrative are ready for a source freeze. **Independent confirmatory testing: NOT RUN.**

## What the user has verified

The workstation `recheck_stage5_packet_independent.py` produced exit code `0` and `"status": "PASS_PACKET_CSV_AND_ROUTING_AUDIT"` on 2026-11-04. This verifies the exported Stage 5 artifact routing and CSV mathematics only. It does not establish a safety theorem, experimental independence or final-test access history.

## Immediate freeze protocol (no simulator, no final/test files)

1. Verify Stage 4B and Stage 5 full manifests and hashes; check the SHA-locked estimator, controller, split and shift-environment files.
2. Verify 192 Stage 4B controller/report rows; 84 Stage 5 physical rollouts and 672 routed counterfactual records. Recompute the exact failure pattern.
3. Package only allowlisted development results, run source files, and the local independent check record to `research/publication/evidence/SHIFTSAFE_STAGE6_EVIDENCE_FREEZE_v1.zip`.
4. Write any new analyses or revised manuscripts to versioned paths. Never overwrite the Stage 5 evidence or change the frozen controller.

Execute:

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
mkdir -p research/publication/evidence
python -B audits/v1g/scripts/shiftsafe_stage6_freeze_evidence.py \
  --repo "$PWD" \
  --out "$PWD/research/publication/evidence/SHIFTSAFE_STAGE6_EVIDENCE_FREEZE_v1.zip" \
  > research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json

echo "Freeze exit code: $?"
```

**Do not** run the freeze script through `tee` without `set -o pipefail`; it must stop on errors. If the archive already exists, inspect rather than delete it.

## Confirmatory design — LOCK NOT YET COMPLETE

**Unresolved before final/test access:** source-level audit of historical split consumption, precise final cohort identities and randomization, exact predetermined scenario counts, and whether the chosen venue requires an external benchmark. **Do not invent these parameters and do not open final/test data to select them.**

Fixed policies to compare without further tuning:
- `anchor_d0` (empirical safety reference)
- `fixed_d1` (standard 1°C deadband)
- `original_v1g_gate` (strict threshold `reported_capacity > 4000` W/zone)
- `interval25_gate` (strict threshold `reported_capacity > 5000` W/zone)

Fixed metrics and definitions:
- Primary: count and severity of episodes exceeding cumulative comfort budget `14.4` (using recorded simulator cost)
- Secondary: action-weighted HVAC effort proxy, with both aggregate and mean paired percentage change against `anchor_d0`
- Other: instantaneous violation prevalence, maximum true temperature deviation (offline evaluation only), active-deadband fraction
- Unit of analysis: **one unique shift × seed/day × physical capacity**; routing duplicates and report modes must not be treated as new independent episodes.

Reporting modes to test if allowed by the predeclared confirmatory suite: accurate, +25%, +35% and stale 8000 W/zone. The exact capacity grid, scenarios and day indices are **NOT YET LOCKED**. Do not sample or tune those after viewing final outcomes.

Prespecified reporting decision:
- Any budget failure **invalidates a claim of zero-failure/guaranteed comfort safety** for that policy and test suite; report the failure, do not retune on confirmatory cases.
- If a policy has lower effort but more comfort-budget failures, report the trade-off; do not collapse it into a single positive success metric.
- If no independent cohort can be established, restrict the release to a clearly labeled exploratory development paper. Do not describe it as confirmatory evidence.

## What stays out of the paper until shown

- Formal runtime safety guarantees, certified fallback or shield guarantees.
- General sensor-fault detection or capacity-fault detection.
- Metered electricity savings.
- A newly learned RL actor or a repaired V3-A critic.
- Generalization beyond tested conditions and a completed systematic 100–150-paper review.

## Publication decision

An empirical **preprint draft** can be prepared and shared with coauthors now. A public preprint may be possible once provenance, author approval, venue compatibility and citation checks are complete. An acceptance decision is made by the venue, and no publication date is guaranteed. The manuscript's strongest claim is the *failure mechanism*, not a robust/safe new controller.
