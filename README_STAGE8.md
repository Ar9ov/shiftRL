# Stage 8 — Historical provenance screening

Install with `unzip -n ShiftSafe_Stage8_Historical_Provenance_Packet_2026-11-04.zip -d ~/rl/shiftsafe-energy`.

This packet adds only:
- `audits/v1g/scripts/shiftsafe_stage8_historical_provenance.py`: read-only history scanner.
- `research/experiments/SHIFTSAFE_STAGE8_HISTORY_REVIEW_AND_CONFIRMATORY_LOCK.md`: manual review and lock criteria.

The scanner reads Python source and non-reserved JSON metadata, counts filename references to reserved test/final/holdout artifacts, and uses `git log --name-only` without viewing file contents. It never opens test/final/holdout result contents. It does not execute the simulator, change frozen artifacts, or claim proof of historical non-use.

**Important:** The output should be uploaded for manual review before running any confirmatory test.
