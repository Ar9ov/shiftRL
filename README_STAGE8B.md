# Stage 8B: reserved-day historical triage (read only)

From project root:

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
unzip -n ~/Downloads/ShiftSafe_Stage8B_Project_Packet_2026-11-04.zip -d "$PWD"
python -m unittest discover -s tests -p 'test_shiftsafe_stage8b_triage.py' -v
python -B audits/v1g/scripts/shiftsafe_stage8b_provenance_triage.py \
  --repo "$PWD" \
  --stage8 research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json \
  --out research/publication/SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json
```

Upload `research/publication/SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json`.

This is a source/metadata collector and does **not** certify independence. It never runs a project module, reads reserved/test outcome records, or writes into the frozen result directories.
