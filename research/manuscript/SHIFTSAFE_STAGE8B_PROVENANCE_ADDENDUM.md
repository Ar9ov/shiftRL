# Manuscript addendum — historical test-cohort exposure (Stage 8B)

**Placement:** append to *Limitations and threats to validity* in `SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE6_DRAFT.md`. Do not replace or alter the verified numerical results.

### Historical benchmark provenance and independence

A repository provenance audit inspected 106 development metadata JSON files and 117 Python source files (Stage 8), followed by a targeted four-manifest/source triage (Stage 8B). The triage found historical manifests recording frozen test-day seeds in `shifts_v1_smoke`, `shifts_v1_1_calibration`, and `shifts_v1_2_calibration`. The archived `scripts/evaluate_shifts.py` source explicitly constructs evaluation days from `split.test` and iterates over them, while historical result directories contain episode/summary filenames. Together, these observations raise material concern that the legacy test cohort had been used in prior benchmark characterization. Execution history and any influence on controller selection could not be reconstructed fully because Git history and full logs were not available. **Accordingly, we do not present the legacy test cohort as untouched independent confirmation.** All reported ShiftSafe V1-F/V1-G and Stage 4B/5 comparisons are exploratory development results. A genuinely independent external/cohort evaluation remains future work.

**Evidence:** `research/publication/SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json` and `research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json`.  
**Historical-usage conclusion:** likely exposure / independence **UNVERIFIED**, not verified intentional leakage.  
**New confirmation:** **NOT RUN**.
