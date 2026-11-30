# ShiftSafe-Energy — Stage 12 Preprint Release Audit

**Date:** 2026-11-04  
**Decision:** **CONDITIONAL HUMAN-REVIEW DRAFT; DO NOT SUBMIT AUTOMATICALLY.**

## Scope and evidence

This is a **read-only manuscript and development-evidence audit**, not a simulation or independent study. Source material: frozen Stage 5 result packet (`SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip`), existing Stage 10 manuscript and figures, historical Stage 8/8B provenance reports, and targeted primary/publisher literature pages. The development files were checked from the uploaded archive; the Stage 12 workstation audit remains NOT RUN until executed there.

### Checks actually performed

| Audit | Evidence | Finding |
|---|---|---|
| Stage 5 file integrity | `manifest.json` SHA-256 digests | `physical_episodes.csv`, `policy_outcomes.csv`, `summary.csv` all MATCH |
| Stage 5 row structure | Frozen CSV | 84 physical rollouts; 672 derived routes; 16 summary rows; 42 true shift×day×capacity combinations |
| Original gate | Source-defined deterministic rule in archived experiment | Activates 1°C when reported capacity strictly exceeds 4,000 W/zone |
| Interval-25 gate | Experiment routing | Activates 1°C when reported capacity strictly exceeds 5,000 W/zone |
| Stage 5 failures (accurate) | `policy_outcomes.csv` | Anchor 0/42; fixed 21/42; original gate 9/42; interval25 0/42 |
| Stage 5 failures (+25% overreport) | Same routed file | Anchor 0/42; fixed 21/42; original gate 21/42; interval25 9/42 |
| Stage 5 failures (+35% or stale 8000W) | Same routed file | Anchor 0/42; fixed 21/42; original and interval25 both 21/42 |
| 4100W case | `physical_episodes.csv` | Fixed 1°C cost exceeded `B=14.4` in 6/6 conditions; cost range 18.638623–38.164287 |
| Within-bound routing | `P=4100`, `P_report=1.25P=5125` | Interval25 gate selects 1°C; this is an *internal benchmark counterexample* |
| Stage 5 proxy totals (accurate) | `policy_outcomes.csv` | Anchor 6423.462166; fixed 5945.879359; original 6080.829567; interval25 6285.288879 |
| Reference [8] correction | DOI/author records | Restored all 9 verified authors of the 2024 real-building DRL paper |
| Other reference cleanup | NeurIPS, PMLR, eScholarship, publisher records | Expanded full SustainGym and BOPTEST author lists in BibTeX; added Building & Environment vol. 269 |

**Important:** The 672 rows are constructed by routing to two physical trajectories; they are NOT 672 independent experiments. The sample sizes are neither a population safety guarantee nor a license to compute 672-trial confidence intervals.

## Claims allowed in an exploratory preprint

1. A **development-only** counterexample at 4,100 W/zone: metadata-overreport bounds can be valid while the chosen fixed deadband exceeds the cumulative comfort budget.
2. Historical 90-scenario V1-G versus anchor *mean paired* command-effort-proxy change of **15.33%**, explicitly contrasted with **12.93% aggregate change**; these are previously audited project values, not rerun in Stage 12.
3. Stage 4B and Stage 5 reported empirical failures, **only** as sampled simulation outcomes.
4. Acknowledgement that the purported 'fallback' is empirically successful on reported samples, not a guaranteed/certified safety filter.
5. The legacy 54-day test cohort is **not established untouched** because earlier scripts and artifacts reference and evaluate reserved test days.

## Claims prohibited or not supported

- Formal safety guarantee, universally safe capacity threshold, electrical-meter energy savings, real-world deployment, a new offline RL actor, fixed V3-A critic divergence, or independent generalization.
- Robustness under arbitrary sensor faults or unknown actuator degradation (source uses structured estimator / provided capacity metadata).
- 672 independent trials, 42 independent buildings, or a population failure-rate estimate.
- Claim of novel algorithmic invention of deadbands, policy switching, reward/constraint separation, or runtime safety filtering.
- Comprehensive novelty priority from 13 targeted references; the requested 100–150+ full-text literature review remains incomplete.

## Prior-work check (13 paper references, primary sources)

Ref numbering matches `SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE12.md`.

| Ref | Publisher/institutional record | Audit implication |
|---|---|---|
| [1] SustainGym (2023) | https://papers.neurips.cc/paper_files/paper/2023/hash/ba74855789913e5ed36f87288af79e5b-Abstract-Datasets_and_Benchmarks.html | Source simulator and shift benchmark context |
| [2] Hsu et al. (2024) | https://doi.org/10.1146/annurev-control-071723-102940 | Safety filters and switching architecture already known |
| [3] Wang et al. (2025) | https://doi.org/10.1016/j.apenergy.2024.124328 | HVAC DRL + MPC filtering established |
| [4] Togashi (2025) | https://doi.org/10.1016/j.enbuild.2025.116439 | Comfort and reward design precedents; 79-study review |
| [5] Liu et al. (2026) | https://doi.org/10.1016/j.enconman.2025.120990 | Sensor anomaly mitigation + adaptive MPC + RL is close prior work |
| [6] Wang et al. (2026) | https://doi.org/10.1016/j.engappai.2026.116026 | Offline HVAC policy benchmarks precede this work |
| [7] Blum et al. (2021) | https://doi.org/10.1080/19401493.2021.1986574 | External standardized benchmark; *not used here* |
| [8] Silvestri et al. (2024) | https://doi.org/10.1016/j.apenergy.2024.123447 | Actual real-building deployment exists; restored missing author list |
| [9] Paesschesoone et al. (2024) | https://doi.org/10.1016/j.apenergy.2024.123507 | Predictive safety filter + adaptation in a PV/battery/load system |
| [10] Lin et al. (2023) | https://proceedings.mlr.press/v202/lin23h.html | Budget-conditioned offline safe RL prior art |
| [11] Liu et al. (2025) | https://proceedings.mlr.press/v267/liu25ai.html | Constraint-conditioned safe offline RL prior art |
| [12] Hu et al. (2025) | https://doi.org/10.1016/j.buildenv.2024.112365 | Measurement fault and calibration prior art |
| [13] Nguyen et al. (2026) | https://doi.org/10.1016/j.enbuild.2026.118306 | Recent field-oriented offline RL/digital twin publication; available online 2026-10-21 |

This table is targeted source verification, **not** a systematic literature review. Authors must verify that the literature discussion is complete for their chosen target venue and as of submission date.

## Remaining release blockers

- **BLOCKED — Human authorship:** verify names, affiliation(s), CRediT contributions, all coauthor approvals, funding, competing interests and institutional requirements. No names are assumed.
- **BLOCKED — Scientific novelty:** decide whether the finite benchmark counterexample is sufficiently original/valuable for the specific preprint or workshop; do not claim broad priority.
- **BLOCKED — Reproducibility release:** inspect licenses and code/data disclosure rights, remove secrets and oversized/private artifacts, document frozen dependencies, publish an actual accessible repository before inserting any URL.
- **BLOCKED — Manual paper proofing:** visually inspect the two existing Stage 10 figures, equations, table headers and body; review references and citations; check similarity/attribution.
- **BLOCKED — AI disclosure:** manuscript was AI-assisted; authors must write/approve an accurate disclosure consistent with target venue. At least Elsevier's journal policies require disclosure of substantive generative-AI assistance in a dedicated statement (https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals).
- **PENDING — Submission policy:** arXiv requires registration, may require endorsement, and moderates submissions; no assumption of acceptance (https://github.com/arXiv/arxiv-docs/blob/develop/source/help/submit/index.md).
- **NOT RUN — Independent confirmation:** the old historically exposed test cohort must NOT be represented as independent; BOPTEST integration is paused and no alternative external study has been run.

## Decision rule

**APPROVE FOR COAUTHOR REVIEW**, subject to all blockers above. **DO NOT SUBMIT YET.** Preprint submission, venue acceptance, independent experiments and public code/data release were **NOT DONE** at Stage 12.
