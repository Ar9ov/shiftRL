#!/usr/bin/env python3
"""Read-only preprint technical completeness report; NEVER authorizes submission.

Inspects Stage 13 manuscript only + optionally the already produced Stage 12
read-only development audit JSON. Does not access results/, final/test files,
executables, models, or the network.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

BASE = Path('research/manuscript/preprint_v1')
NEEDED = [
    'SHIFTSAFE_PREPRINT_SOURCE_STAGE13.md',
    'SHIFTSAFE_PREPRINT_STAGE13.tex',
    'SHIFTSAFE_PREPRINT_STAGE13.pdf',
    'SHIFTSAFE_REFERENCES_STAGE13.bib',
    'figures/SHIFTSAFE_STAGE10_FIG1_CAPACITY_FAILURES.png',
    'figures/SHIFTSAFE_STAGE10_FIG2_METADATA_FAILURES.png',
]
STAGE12_RESULT = Path('research/publication/evidence/SHIFTSAFE_STAGE12_LOCAL_PREPRINT_CHECK.json')
BLOCKER_PATTERNS = [r'\[ADD VERIFIED AUTHOR', r'\[VERIFY', r'\[AUTHOR', r'\[PROPOSED; NOT PUBLIC', r'\[AUTHORS MUST DECLARE']

def inspect(root):
    root = Path(root).resolve()
    base = root / BASE
    missing = [rel for rel in NEEDED if not (base / rel).is_file()]
    report = {
        'scope': 'read only, manuscript paths plus optional Stage 12 local audit status',
        'controller_or_simulator_executed': False,
        'final_or_test_results_read': False,
        'missing_files': missing,
        'stage12_workstation_claim_check': 'NOT_RUN_OR_UNAVAILABLE',
        'submission_authorized': False,
    }
    if missing:
        report['status'] = 'HOLD_MISSING_PREPRINT_FILES'
        return report
    pdf = (base / NEEDED[2]).read_bytes()
    if not pdf.startswith(b'%PDF-') or len(pdf) < 20_000:
        report['status'] = 'HOLD_INVALID_PDF_PREVIEW'
        return report
    md = (base / NEEDED[0]).read_text(encoding='utf-8')
    tex = (base / NEEDED[1]).read_text(encoding='utf-8')
    bib = (base / NEEDED[3]).read_text(encoding='utf-8')
    placeholders = {pat: len(re.findall(pat, md, flags=re.I)) for pat in BLOCKER_PATTERNS}
    report['unresolved_author_or_rights_placeholders'] = placeholders
    report['source_contains_both_figure_paths'] = all(
        f'figures/SHIFTSAFE_STAGE10_FIG{i}_' in md for i in (1, 2)
    )
    report['latex_contains_both_figure_paths'] = all(
        f'figures/SHIFTSAFE_STAGE10_FIG{i}_' in tex for i in (1, 2)
    )
    report['bibliography_entry_count'] = len(re.findall(r'^@\w+\s*\{', bib, flags=re.M))
    report['pdf_sha256'] = hashlib.sha256(pdf).hexdigest()
    result_path = root / STAGE12_RESULT
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding='utf-8'))
            report['stage12_workstation_claim_check'] = result.get('status', 'UNVERIFIED')
        except (json.JSONDecodeError, UnicodeError, OSError):
            report['stage12_workstation_claim_check'] = 'INVALID_REPORT'
    report['status'] = ('TECHNICAL_PREVIEW_PRESENT_HOLD_HUMAN_RELEASE' if
                        report['source_contains_both_figure_paths'] and
                        report['latex_contains_both_figure_paths'] and
                        report['bibliography_entry_count'] == 13
                        else 'HOLD_TECHNICAL_MANUSCRIPT_REVIEW')
    return report

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    args = ap.parse_args()
    result = inspect(args.repo)
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(0 if result['status'] == 'TECHNICAL_PREVIEW_PRESENT_HOLD_HUMAN_RELEASE' else 1)
