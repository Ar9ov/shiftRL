# ShiftSafe-Energy Stage 7 — source/split audit and pre-registration proposal

The next gate is **read-only**. It does not execute project code, simulate the environment or open final/test/holdout outcomes.

## Install

```bash
cd ~/rl/shiftsafe-energy || exit 1
unzip -n "$HOME/Downloads/ShiftSafe_Stage7_Split_Provenance_Packet_2026-11-04.zip" -d "$PWD"
source .venv/bin/activate
```

## Test and run

```bash
python -m unittest discover -s tests -p 'test_shiftsafe_stage7_split_provenance.py' -v
mkdir -p research/publication
python -B audits/v1g/scripts/shiftsafe_stage7_split_provenance.py --repo "$PWD" \
    > research/publication/SHIFTSAFE_STAGE7_SPLIT_PROVENANCE.json
printf 'Stage7 exit code: %s\n' "$?"
python -m json.tool research/publication/SHIFTSAFE_STAGE7_SPLIT_PROVENANCE.json | grep -A 7 '"status"'
```

Expected success marker: `PASS_KNOWN_DEVELOPMENT_SPLITS_HISTORY_UNVERIFIED`.

This marker **does not** establish global historical separation or permission to run the final/test cohort. Do not edit the frozen V1-G source, threshold or checkpoints.

Upload `research/publication/SHIFTSAFE_STAGE7_SPLIT_PROVENANCE.json` and the existing `research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json` to complete the source-level checkpoint.

The proposed independent-evaluation grid is documented in `research/experiments/SHIFTSAFE_STAGE7_CONFIRMATORY_PREREGISTRATION_v0.md`. It is **NOT LOCKED**, and independent confirmation is **NOT RUN**.
