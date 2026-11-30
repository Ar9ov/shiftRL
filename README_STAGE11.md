# ShiftSafe-Energy Stage 11 — independent-source compatibility and preprint release gate

This ZIP installs **only new files within the existing project**. It does **not** modify frozen V1-B/V1-F/V1-G source, checkpoints, manifests, or historical CSVs.

## Run locally

```bash
cd ~/rl/shiftsafe-energy && source .venv/bin/activate
unzip -n "$HOME/Downloads/ShiftSafe_Stage11_Publication_and_BOPTEST_Preflight_2026-11-04.zip" -d "$PWD"
python -m unittest discover -s tests -p 'test_shiftsafe_stage11_preflight.py' -v
mkdir -p research/publication/evidence
python -B audits/external/scripts/shiftsafe_stage11_boptest_preflight.py \
  --url http://127.0.0.1:80 \
  --out research/publication/evidence/SHIFTSAFE_STAGE11_BOPTEST_DISCOVERY_v1.json
```

The last command checks an already-running local BOPTEST server. If not running, it reports `BOPTEST_PREFLIGHT_INCOMPLETE`; this is expected, not a project failure. **It never simulates.**

To start a local BOPTEST server, consult the official BOPTEST documentation and use a separate folder for third-party source outside ShiftSafe's frozen `results/` and `src/`. The docs give `docker compose up web worker provision` from the BOPTEST repository root. Do not run that command from ShiftSafe-Energy's root.

To inspect one test case's metadata after discovery (not results), supply its true case ID:

```bash
python -B audits/external/scripts/shiftsafe_stage11_boptest_preflight.py \
  --url http://127.0.0.1:80 --case ACTUAL_CASE_ID --confirm-select \
  --out research/publication/evidence/SHIFTSAFE_STAGE11_BOPTEST_CASE_v1.json
```

The optional case inspection **starts and stops a temporary case session**; it never calls `/advance` or `/initialize`. It does not certify controller compatibility.

## Present status

No external benchmark experiments run; external controller compatibility unverified; old reserved test not to be used as untouched confirmation; exploratory paper draft exists but not yet submitted.
