# ShiftSafe-Energy Stage 10 — Empirical Preprint Package

Date: 2026-11-04. **No model training or simulator evaluation was performed. No reserved final-test outcomes were read.**

## Contents

- `research/manuscript/SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE10.md` — main full empirical manuscript draft, original negative-results framing and all caveats.
- `research/manuscript/figures/` — two Stage 5 figures in PNG and editable vector SVG.
- `research/manuscript/scripts/reproduce_stage10_figures.py` — optional CSV-only hash-checked figure reproducer.
- `research/manuscript/references/SHIFTSAFE_STAGE10_REFERENCES.bib` — targeted, verified bibliographic source list; reference [8] author list still needs checking.
- `research/publication/SHIFTSAFE_STAGE10_CLAIM_EVIDENCE_LEDGER.md` — claim/evidence crosswalk.
- `research/publication/SHIFTSAFE_STAGE10_SUBMISSION_READINESS.md` — remaining publication gates.
- `research/experiments/SHIFTSAFE_STAGE10_FRESH_CONFIRMATION_PREREGISTRATION_DRAFT.md` — Stage 9 protocol copied forward, NOT LOCKED / NOT RUN.

## Install once inside the project

```bash
cd ~/rl/shiftsafe-energy || exit 1
unzip -n "$HOME/Downloads/ShiftSafe_Stage10_Manuscript_Packet_2026-11-04.zip" -d "$PWD"
```

No frozen `src/`, `tools/`, `results/`, model checkpoints or SHA256 records are inside this ZIP. Installation creates files only under `research/` and this README.

## Optional reproduction on workstation

```bash
python -B research/manuscript/scripts/reproduce_stage10_figures.py --repo "$PWD" --overwrite
```

This command verifies frozen Stage 5 CSV hashes and regenerates figures **only under** `research/manuscript/figures/`. It does not access the old final test, run a simulator or train anything. Omit `--overwrite` if you want the script to refuse replacement of existing images.

## Non-negotiable qualification

Empirical development finding **does not** establish independent confirmation, guarantee, electrical-meter energy saving or novelty priority. This draft is suitable for coauthor review, not an automated journal submission.
