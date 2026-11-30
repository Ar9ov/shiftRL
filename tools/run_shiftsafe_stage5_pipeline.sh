#!/usr/bin/env bash
# Stage 5 project-contained development pipeline. Never runs confirmatory/final tests.
set -Eeuo pipefail

if [[ ! -f "src/shiftsafe/splits.py" || ! -f "tools/run_shiftsafe_stage5_capacity_boundary.py" ]]; then
  echo "STOP: run this from the shiftsafe-energy repository root" >&2
  exit 2
fi

REPORTS="audits/v1g/reports"
EVIDENCE="audits/v1g/evidence"
SMOKE_DIR="results/shiftsafe_stage5_capacity_boundary_smoke_v1"
FULL_DIR="results/shiftsafe_stage5_capacity_boundary_full_v1"
ZIP="$EVIDENCE/SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip"

# Fail before touching any file if a run or report already exists.
for path in "$SMOKE_DIR" "$FULL_DIR" "$ZIP" \
  "$REPORTS/SHIFTSAFE_STAGE5_PREFLIGHT.json" \
  "$REPORTS/SHIFTSAFE_STAGE5_UNIT_TESTS.txt" \
  "$REPORTS/SHIFTSAFE_STAGE5_SMOKE_LOG.txt" \
  "$REPORTS/SHIFTSAFE_STAGE5_SMOKE_AUDIT.json" \
  "$REPORTS/SHIFTSAFE_STAGE5_FULL_LOG.txt" \
  "$REPORTS/SHIFTSAFE_STAGE5_FULL_AUDIT.json"; do
    if [[ -e "$path" ]]; then
      echo "STOP: refusing to overwrite existing $path" >&2
      exit 2
    fi
 done

mkdir -p "$REPORTS" "$EVIDENCE"
python -B audits/v1g/scripts/shiftsafe_stage5_preflight.py --repo "$PWD" \
  | tee "$REPORTS/SHIFTSAFE_STAGE5_PREFLIGHT.json"
python -B -m unittest discover -s tests -p 'test_shiftsafe_stage5*.py' -v \
  2>&1 | tee "$REPORTS/SHIFTSAFE_STAGE5_UNIT_TESTS.txt"
python -B tools/run_shiftsafe_stage5_capacity_boundary.py --repo "$PWD" --phase smoke \
  | tee "$REPORTS/SHIFTSAFE_STAGE5_SMOKE_LOG.txt"
python -B audits/v1g/scripts/shiftsafe_stage5_audit_results.py --repo "$PWD" --phase smoke \
  | tee "$REPORTS/SHIFTSAFE_STAGE5_SMOKE_AUDIT.json"
python -B tools/run_shiftsafe_stage5_capacity_boundary.py --repo "$PWD" --phase full \
  | tee "$REPORTS/SHIFTSAFE_STAGE5_FULL_LOG.txt"
python -B audits/v1g/scripts/shiftsafe_stage5_audit_results.py --repo "$PWD" --phase full \
  | tee "$REPORTS/SHIFTSAFE_STAGE5_FULL_AUDIT.json"

# Zip explicit allowed development artifacts only; refuse any preexisting archive.
zip -q "$ZIP" \
  "$SMOKE_DIR/manifest.json" "$SMOKE_DIR/physical_episodes.csv" \
  "$SMOKE_DIR/policy_outcomes.csv" "$SMOKE_DIR/summary.csv" \
  "$FULL_DIR/manifest.json" "$FULL_DIR/physical_episodes.csv" \
  "$FULL_DIR/policy_outcomes.csv" "$FULL_DIR/summary.csv" \
  "$REPORTS/SHIFTSAFE_STAGE5_PREFLIGHT.json" \
  "$REPORTS/SHIFTSAFE_STAGE5_UNIT_TESTS.txt" \
  "$REPORTS/SHIFTSAFE_STAGE5_SMOKE_LOG.txt" \
  "$REPORTS/SHIFTSAFE_STAGE5_SMOKE_AUDIT.json" \
  "$REPORTS/SHIFTSAFE_STAGE5_FULL_LOG.txt" \
  "$REPORTS/SHIFTSAFE_STAGE5_FULL_AUDIT.json"
echo "DONE: local development Stage 5 reports verified. Upload: $ZIP"
