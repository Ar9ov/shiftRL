# Stage 5 independently checked audit project additions

Unzip into the root of `/home/ar9ov/rl/shiftsafe-energy`. No pre-existing frozen files are replaced.

The earlier Stage 5 ZIP must be stored inside the project, e.g.:

`audits/v1g/evidence/SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip`

Recheck without executing any project code or simulator:

```bash
cd /home/ar9ov/rl/shiftsafe-energy
python -B audits/v1g/scripts/recheck_stage5_packet_independent.py \
  audits/v1g/evidence/SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip \
  > audits/v1g/reports/SHIFTSAFE_STAGE5_LOCAL_RECHECK.json
```

A successful script prints `"status": "PASS_PACKET_CSV_AND_ROUTING_AUDIT"` and exits 0. The report distinguishes verified CSV provenance from unresolved historical-test-access and system-level verification.

Included paths:

- `audits/v1g/scripts/recheck_stage5_packet_independent.py`
- `audits/v1g/reports/SHIFTSAFE_STAGE5_INDEPENDENT_RECHECK.json`
- `audits/v1g/reports/SHIFTSAFE_STAGE5_INDEPENDENT_FINDINGS_2026-11-04.md`
- `research/manuscript/SHIFTSAFE_STAGE5_RESULTS_FOR_PREPRINT.md`
- `research/experiments/SHIFTSAFE_STAGE6_GO_NO_GO_PROTOCOL.md`
