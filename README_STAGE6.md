# ShiftSafe-Energy Stage 6 — publication evidence freeze

All paths remain **inside** `/home/ar9ov/rl/shiftsafe-energy/`. No frozen code, checkpoint or result is modified by this package.

## Install

```bash
cd ~/rl/shiftsafe-energy || exit 1
unzip -n "$HOME/Downloads/ShiftSafe_Stage6_Publication_Freeze_Packet_2026-11-04.zip" -d "$PWD"
source .venv/bin/activate
```

## Confirm scripts are syntactically valid and run local tests

```bash
python -m unittest discover -s tests -p 'test_shiftsafe_stage6_freeze.py' -v
```

## Create a versioned, evidence-only publication freeze

```bash
mkdir -p research/publication/evidence
python -B audits/v1g/scripts/shiftsafe_stage6_freeze_evidence.py \
  --repo "$PWD" \
  --out "$PWD/research/publication/evidence/SHIFTSAFE_STAGE6_EVIDENCE_FREEZE_v1.zip" \
  > research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json

echo "Freeze exit code: $?"
grep '"status"' research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json
sha256sum research/publication/evidence/SHIFTSAFE_STAGE6_EVIDENCE_FREEZE_v1.zip
```

Success is `PASS_DEVELOPMENT_EVIDENCE_FREEZE` with exit code `0` and a versioned archive. If any hash mismatches, any required file is missing, or the output ZIP exists, the command stops; **do not overwrite evidence**.

This is a development-evidence freeze, **not** confirmatory scientific validation. The independent final test is not opened, read or run.

## Research artifacts

- `research/manuscript/SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE6_DRAFT.md`: results-supported manuscript draft.
- `research/experiments/SHIFTSAFE_STAGE6_CONFIRMATORY_LOCK_PROTOCOL.md`: details requiring closure before independent evaluation.
- `audits/v1g/scripts/shiftsafe_stage6_freeze_evidence.py`: no-simulation evidence freezer; stdlib only.
- `tests/test_shiftsafe_stage6_freeze.py`: guardrail tests.

Please upload `research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json` next. The final/test evaluation remains locked until split provenance and the confirmatory design are independently approved.
