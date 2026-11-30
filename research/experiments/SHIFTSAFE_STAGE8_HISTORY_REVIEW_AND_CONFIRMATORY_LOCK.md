# ShiftSafe-Energy — Stage 8 historical provenance and Stage 9 lock criteria

**Stage 7 outcome:** `PASS_KNOWN_DEVELOPMENT_SPLITS_HISTORY_UNVERIFIED` (provided by workstation transcript). Stage 6 development evidence freeze passed. **Independent evaluation: NOT RUN.**

## Purpose

Before opening final-test observations or outcomes, screen the project's historical experiment metadata, code references, and Git path history for possible reuse of the 12 reserved candidate days. The scanner deliberately does **not** read reserved result contents; it **cannot** prove that nobody previously accessed them.

## Candidate independent days (proposed, NOT LOCKED)

`6,13,19,86,93,99,166,173,179,266,273,279` (0-indexed). Source split: `test_residues=(6,13,19)` with period 20. Follow the Stage 7 pre-registration proposal for two compound shifts, seven capacities, four metadata-reporting conditions, four controllers, and precise primary/secondary outcomes.

## Run the scan

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
mkdir -p research/publication
python -B audits/v1g/scripts/shiftsafe_stage8_historical_provenance.py --repo "$PWD" \
  > research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json
python -m json.tool research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json > /dev/null
python - <<'PY'
import json
p='research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json'
d=json.load(open(p))
print('Stage 8:', d['status'])
print('Stage 7:', d.get('stage7_report_status'))
print('Explicit test-used=true metadata:', d['declared_positive_test_used'])
print('Metadata signals:', len(d['metadata_review_signals']))
print('Source matches:', len(d['source_pattern_hits']))
print('Git reserved-name paths:', d['git_history'].get('reserved_name_path_count','UNAVAILABLE'))
PY
```

Upload `research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json` for manual review. Its signals are *leads*, not evidence of leakage by themselves. A JSON report that says no explicit test use was found is **not** a certificate of historical independence.

## Mandatory manual checkpoint before the independent test

1. Review flagged manifests and Git paths against archived experiment notebooks, shell scripts, old logs, remote jobs, and any runs conducted outside this repository. Do not inspect reserved outcome contents during this review.
2. Record what was reviewed, by whom, and which gaps remain. If any prior use of the 12 candidate days for model selection, debug, or post-hoc control tuning is found, **STOP**: choose a genuinely independent alternative cohort before making confirmatory claims.
3. Decide whether independence is sufficiently evidenced; if not, leave original candidate test cohort locked. Document unknowns and report development results as exploratory.
4. Lock a timestamped pre-registration of Stage 7 protocol: strict controller definitions (`>4000` and `>5000` W/zone), scenarios, days, primary indicator `sum(cost)>14.4`, energy effort proxy, statistical unit (scenario/day), CIs, exclusions, all hashes. Then no post-outcome changes to the protocol.
5. Only after this gate, create and run a separate final-evaluation runner from the frozen protocol. Do not use the final set to debug.

## Publication stop/go

- **GO for empirical manuscript development:** reproducible development evidence, with Stage 5 negative results explicitly reported.
- **GO for confirmatory testing:** only after manual independence review and locked protocol.
- **STOP claims of guaranteed safety:** any budget exceedance; source already shows failures for the interval25 gate in Stage 5 development.
- **NOT RUN:** independent test, Stage 8 code scan on user's repository (until the user runs it), external building validation, journal submission.
