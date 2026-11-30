# ShiftSafe-Energy Stage 12 — Revised empirical preprint and release audit

**Additive package only.** Does not modify `src/`, `tools/`, `results/`, old frozen manifests, or the Stage 10 manuscript. No Docker or BOPTEST work. No simulations, training, or independent confirmatory testing.

## What this ZIP contains

- `research/manuscript/SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE12.md`: revised version of Stage 10, same bounded empirical claims; fixes reference [8] and declaration status. The existing Stage 10 figures remain in `research/manuscript/figures/` and are **not** duplicated here.
- `research/manuscript/references/SHIFTSAFE_STAGE12_REFERENCES.bib`: corrected author metadata for [1], [7], [8], and [12]. Old BibTeX remains intact.
- `research/publication/SHIFTSAFE_STAGE12_RELEASE_AUDIT_2026-11-04.md`: what passed, what is still blocked, and literature source verification.
- `audits/v1g/scripts/shiftsafe_stage12_preprint_check.py`: **read-only**, SHA-256-gated recheck of the frozen Stage 5 development CSVs; refuses to report PASS on missing or changed inputs.
- `tests/test_shiftsafe_stage12_preprint_check.py`: 4 standard-library unit tests.
- `research/publication/SHIFTSAFE_STAGE12_PACKET_SHA256SUMS.txt`: checksums of the preceding package files.

## Install — from inside the project

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
unzip -n "$HOME/Downloads/ShiftSafe_Stage12_Preprint_Release_Audit_2026-11-04.zip" -d "$PWD"
sha256sum -c research/publication/SHIFTSAFE_STAGE12_PACKET_SHA256SUMS.txt
python -m unittest discover -s tests -p 'test_shiftsafe_stage12_preprint_check.py' -v
```

## Run source-only development evidence recheck (NO simulation)

```bash
mkdir -p research/publication/evidence
python -B audits/v1g/scripts/shiftsafe_stage12_preprint_check.py --repo "$PWD" \
  > research/publication/evidence/SHIFTSAFE_STAGE12_LOCAL_PREPRINT_CHECK.json
python -m json.tool research/publication/evidence/SHIFTSAFE_STAGE12_LOCAL_PREPRINT_CHECK.json | head -30
```

Expected success **only if inputs match**: `PASS_STAGE12_DEVELOPMENT_CLAIM_RECHECK`. Your workstation run is still **NOT RUN** at packet creation. This script opens only `results/shiftsafe_stage5_capacity_boundary_full_v1/manifest.json` plus its 3 allowlisted development CSVs. It does **not** open final/test data or submit any paper.

## Release gate

Do not upload a preprint until the author, reference, data-rights, scientific-claim and AI-disclosure items in the audit are reviewed. Exploratory findings are supported, **independent confirmation is NOT RUN**.
