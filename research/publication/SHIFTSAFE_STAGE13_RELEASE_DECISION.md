# ShiftSafe-Energy — Stage 13 preprint release decision

**State: REVIEWABLE SOURCE + PDF PREVIEW; NOT APPROVED FOR SUBMISSION.**
Date: 2026-11-04. No new simulation or final-test work was performed.

## Deliverables

- `research/manuscript/preprint_v1/SHIFTSAFE_PREPRINT_STAGE13.pdf`: human-review PDF preview converted from Stage 12 markdown. **It contains unresolved authorship and disclosure placeholders.**
- `research/manuscript/preprint_v1/SHIFTSAFE_PREPRINT_STAGE13.tex`: source convertible with XeLaTeX.
- `research/manuscript/preprint_v1/SHIFTSAFE_PREPRINT_SOURCE_STAGE13.md`: source text based on Stage 12; image syntax adjusted for single figure captions.
- The 13-item bibliography and both previously verified Stage 10 figures. No new scientific findings.

## Required human release decisions

- [ ] Every author confirms their identity, institution, consent to submission, and contribution statement.
- [ ] Funding, conflicts, ethics/institutional obligations, and **AI-assisted drafting disclosure** are checked and written accurately.
- [ ] Authors inspect the PDF on screen, all formulas, two figures, tables, and 13 publisher/institutional references.
- [ ] Literature comparison is sufficiently complete for the **chosen** venue. Existing 13 checked references are not an exhaustive novelty search.
- [ ] Code/data redistribution rights are audited. No public GitHub, Zenodo, DOI, or license is currently asserted.
- [ ] `research/publication/evidence/SHIFTSAFE_STAGE12_LOCAL_PREPRINT_CHECK.json` on workstation reports `PASS_STAGE12_DEVELOPMENT_CLAIM_RECHECK`.
- [ ] Manuscript preserves exploratory/development-only scope; old 54-day test split not represented as untouched, and 672 routed rows not described as independent trials.
- [ ] arXiv author account/category/endorsement and chosen submission license are reviewed; submit only by/with authorized authors.

## Approved wording

The manuscript reports a *development-simulator counterexample*: a capacity report within a stipulated 25% overreport bound may nevertheless cause the deadband policy to exceed the fixed cumulative comfort budget at intermediate capacities. This is **not** a formally safe controller, electrical-meter savings claim, external validation, or independent generalization result.

## Independent confirmation

**NOT RUN.** BOPTEST Docker integration is paused after repeated dependency-download failures. The code and analysis reported here are limited to the original simulator's frozen development experiments.

## PDF source reminder

The supplied PDF is for coauthor proofing, **not a verified arXiv submission**. arXiv generally prefers TeX source when available, and the TeX build plus figures must be rechecked in the actual submission processor. The Stage 13 LaTeX uses XeLaTeX; neither arXiv acceptance nor compatibility with every TeX engine is guaranteed.

## Primary policy links (verified 2026-11-04)

- arXiv submission guidelines: https://github.com/arXiv/arxiv-docs/blob/develop/source/help/submit/index.md
- arXiv TeX submission: https://github.com/arXiv/arxiv-docs/blob/develop/source/help/submit_tex.md
- arXiv endorsement: https://github.com/arXiv/arxiv-docs/blob/develop/source/help/endorsement.md
