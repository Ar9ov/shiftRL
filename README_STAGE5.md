# ShiftSafe-Energy Stage 5 — install and execute

**No final-test cases, no model training, no edits to frozen sources.** This package contains new source files under `tools/`, `tests/`, `audits/v1g/scripts/`, and `research/`. Stage 5 simulator work is **NOT RUN** until you execute the runner on your local system.

## Install into the existing repository root

```bash
cd /home/ar9ov/rl/shiftsafe-energy || exit 1
unzip -n "$HOME/Downloads/ShiftSafe_Stage5_Project_Packet_2026-11-04.zip" -d "$PWD"
source .venv/bin/activate
```

**Fast path** — one gated pipeline. It stops on preflight mismatch, unit test failure, missing/duplicate data, simulator error, smoke audit failure, or full audit failure; no final test is run:

```bash
bash tools/run_shiftsafe_stage5_pipeline.sh
```

Expected output path if every stage completes:

`audits/v1g/evidence/SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip`

Upload that ZIP here. **Do not send only the summary**; the full packet is required for independent recomputation.

If any existing Stage 5 output path already exists, the pipeline refuses to overwrite it. Inspect and preserve the previous result; do not delete or alter it to obtain a preferred outcome.

## Contents

- `audits/v1g/scripts/shiftsafe_stage5_preflight.py`: SHA checks, freeze manifest checks, Stage 4B CSV and manifest checks, and test-day logic validation.
- `tools/run_shiftsafe_stage5_capacity_boundary.py`: runs the stage-5 smoke/full boundary experiment on new development days, writes physical and routed outcomes.
- `audits/v1g/scripts/shiftsafe_stage5_audit_results.py`: recomputes routing/data-integrity invariants and ensures CSV output matches the manifest.
- `tools/run_shiftsafe_stage5_pipeline.sh`: one project-contained pipeline; all logs and results remain in the repository.
- `tests/test_shiftsafe_stage5_boundary.py` and `tests/test_shiftsafe_stage5_synthetic_export.py`: seven tests already passed in the package development environment (not a claim of passing in your workstation).
- `research/experiments/SHIFTSAFE_STAGE5_LOCKED_DEVELOPMENT_PROTOCOL_2026-11-04.md`: methods and stopping criteria.
- `research/manuscript/SHIFTSAFE_PREPRINT_DRAFT_SKELETON_2026-11-04.md`: evidence-limited paper draft.

## Explicit scientific limits

Stage 5 is a *development* sensitivity study, even if it runs on day seeds not used in Stage 4B. Physical capacity and the reported-capacity errors are configured externally. Derived gate outcomes share physical action-law trajectories. No learned actuator fault detector, no metered electricity, no formal guarantee, no independent confirmation.

After passing Stage 5, do **not** open final-test cases without a separate fixed confirmatory protocol and provenance review.
