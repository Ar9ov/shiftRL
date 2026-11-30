# SHIFTSAFE-ENERGY — UPDATE HANDOFF: Publication Track and BOPTEST Infrastructure Pause

**As of:** 2026-11-04 (Asia/Dhaka)  
**Intended audience:** Another AI assistant already familiar with `MASTER_PROJECT_HANDOFF.md`, the V3-A failure postmortem, and ideally `SHIFTSAFE_UPDATE_HANDOFF_2026-11-04.md`.  
**Scope:** Evidence and decisions added through Stage 11 plus the BOPTEST setup troubleshooting, without rewriting the original V3 history.  
**Evidence convention:** **VERIFIED FROM RECORDS** = supported by provided CSV/manifest/source or pasted terminal output; **REPORTED BY WORKSTATION** = user provided command output, not independently rerun; **UNVERIFIED** = insufficient evidence; **NOT RUN** = no execution demonstrated. Do not invent benchmark performance or claim the host is secure.

## Executive decision / what to do next

1. **PAUSE BOPTEST Docker worker builds.** Multiple attempts failed while contacting Anaconda package servers. No BOPTEST API, external simulation, or independent confirmation was demonstrated. Further infrastructure troubleshooting is *optional*, not a prerequisite for an accurately scoped exploratory preprint.
2. **PRIORITIZE the Stage 10 empirical manuscript** and its release checks: authorship, all source/citation checks, results-to-figures audit, reproducible scripts, data availability/licensing, limitations and conflict-of-interest declarations. Original historical test days must **not** be called untouched confirmation.
3. Keep all frozen V1-B/V1-F/V1-G/Stage 4B/5 artifacts unchanged. Do not retune the 4 kW or 5 kW gate after observing Stage 5 results; do not imply V3-A training divergence is repaired.
4. **External validation remains desirable for a strong journal article**, but may use the public BOPTEST API when trustworthy TLS works, a stable local BOPTEST installation, or a different independent building model. Any cross-benchmark comparison requires an explicit action/temperature/energy/budget mapping.

## 1. Scientific results confirmed before the infrastructure attempt

### Frozen V1-F/V1-G 90-development-scenario comparison

- V1-F fixed 1°C deadband: **11/90** cumulative comfort-budget exceedances; energy proxy mean `71.47438284732678` per episode.
- V1-B zero-deadband anchor: **0/90** exceedances; energy proxy mean `84.8157549434238`.
- Frozen V1-G capacity-gated rule (`deadband=0` when simulator `maxpower <= 4000 W/zone`, else `deadband=1°C`): **0/90** exceedances; energy proxy mean `73.8519144517404`; **15.32993446555893% mean paired percentage reduction** vs anchor; **12.926655547659527% aggregate energy-proxy reduction**. These are *commanded actuation proxies*, not metered electricity.
- All 90 matched cases were recalculated from development CSVs. V1-G matches V1-F on 72 higher-capacity scenarios and the V1-B anchor on 18 lower-capacity scenarios. The controller is deterministic switching, **not a newly learned safe-RL actor**.

### Stage 4B, independent new development days but not independent final test

- User-supplied `results/shiftsafe_stage4b_capacity_metadata_full_v1/{episode_metrics.csv,summary.csv,manifest.json}`: 192 controller/report rows over **24 unique shift–day physical scenarios** (4 controllers × 2 report modes × 4 shifts × 6 days).
- Accurate report: anchor **0/24**, fixed deadband **11/24**, original V1-G **0/24**, 25%-interval gate **0/24** failures.
- +25% reported-capacity overestimate: anchor **0/24**, fixed **11/24**, original V1-G **11/24**, 25%-interval gate **0/24**.
- 25%-interval gate: enable 1°C deadband only if reported capacity strictly exceeds `5000 W/zone`. This controls one metadata-routing error but **is not a proof of comfort feasibility**.

### Stage 5 boundary development study — key negative result

- Workstation uploaded `SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip`; SHA-256 and independently recomputed routing/CSV audit **PASS**. Local workstation audit command returned exit code 0 and `"status": "PASS_PACKET_CSV_AND_ROUTING_AUDIT"`.
- **84 actual simulator trajectories**, **672 deterministic routed outcome rows**, **42 unique physical shift–day–capacity conditions**: 2 compound shifts × 3 development days (`37,117,197`) × 7 true capacities (`3900,4000,4100,4800,5000,5200,6000 W/zone`); four reporting modes and four controller labels. Do **not** treat 672 outcomes as independent rollout trials.

| Reporting mode | Anchor failures | Fixed 1°C | Original V1-G | 25%-interval gate |
|---|---:|---:|---:|---:|
| Accurate | 0/42 | 21/42 | 9/42 | 0/42 |
| +25% overestimate | 0/42 | 21/42 | 21/42 | 9/42 |
| +35% overestimate | 0/42 | 21/42 | 21/42 | 21/42 |
| Stale 8,000 W report | 0/42 | 21/42 | 21/42 | 21/42 |

- Physical fixed-deadband failures by true capacity: `3900: 6/6`, `4000: 6/6`, `4100: 6/6`, `4800: 2/6`, `5000: 1/6`, `5200: 0/6`, `6000: 0/6` (all exploratory development conditions).
- Counterexample: `P_true=4100 W/zone`, `P_report=1.25*4100=5125 W/zone` fits the stated +25% reporting-error bound and passes the `>5000` gate; the 1°C policy failed all six tested compound shift/day conditions at true 4100 W. **Capacity-report correctness ≠ predicted thermal comfort feasibility.**
- With accurate capacity, Stage 5 aggregate actuation-proxy reductions vs anchor: V1-G **5.334%**, interval25 **2.151%**. This is a risk/savings trade-off, *not* measured electric efficiency or deployment safety.
- Cumulative comfort cost: `c_t = mean_i max(|T_i - target_i|-2°C, 0)` over **288 time steps**, episode budget **14.4**; some instantaneous cost can occur while episode total remains within budget.
- Never claim online remaining-budget supervision, formal safety guarantee, general sensor fault diagnosis, or actuator fault detection.

## 2. Frozen evidence, provenance, and manuscript milestones

| Stage | Evidence-backed status |
|---|---|
| 5 independent CSV/routing audit | **PASS**, workstation exit `0` |
| 6 development evidence freeze | **REPORTED PASS**, `5/5` tests; workstation `PASS_DEVELOPMENT_EVIDENCE_FREEZE`, exit `0` |
| 7 known development-split checks | **REPORTED PASS**, `4/4` tests; `PASS_KNOWN_DEVELOPMENT_SPLITS_HISTORY_UNVERIFIED` |
| 8 historical provenance | `HISTORICAL_INDEPENDENCE_STILL_UNVERIFIED`; scanner read 106 JSON metadata files and 117 Python sources; 15 metadata review signals, 75 source pattern-match files; no Git history available |
| 8B targeted triage | `TRIAGE_COMPLETE_MANUAL_REVIEW_REQUIRED`; `4/4` unit tests; 4 manifests, 32 source lines; `HOLD_CONFIRMATORY_EVALUATION` |
| 9 disposition | **Do not reuse the legacy 54-day test cohort as an untouched independent confirmation set**; earlier evaluation code and `*_test` results exist; exact historical influence is not demonstrable |
| 10 preprint package | Complete **internal exploratory manuscript draft**, NOT SUBMITTED; 13 targeted references, two research figures and SHA-256-backed reproduction script |
| 11 public BOPTEST preflight | `BOPTEST_PREFLIGHT_INCOMPLETE` because Python TLS validation reported a certificate-expired error; **NO simulation** |

Relevant project paths:

- `research/manuscript/SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE10.md` (working title: *When Capacity Information Is Not Enough: Empirical Failure Modes of Comfort-Slack Gating Under Compound HVAC Distribution Shifts*).
- `research/manuscript/references/SHIFTSAFE_STAGE10_REFERENCES.bib`; `research/manuscript/figures/SHIFTSAFE_STAGE10_FIG1_CAPACITY_FAILURES.{png,svg}` and `SHIFTSAFE_STAGE10_FIG2_METADATA_FAILURES.{png,svg}`.
- `research/publication/SHIFTSAFE_STAGE10_CLAIM_EVIDENCE_LEDGER.md`, `SHIFTSAFE_STAGE10_SUBMISSION_READINESS.md`, `SHIFTSAFE_STAGE10_PACKET_SHA256SUMS.txt`.
- `research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json`; `research/publication/SHIFTSAFE_STAGE7_SPLIT_PROVENANCE.json`; `research/publication/SHIFTSAFE_STAGE8_HISTORICAL_PROVENANCE.json`; `research/publication/SHIFTSAFE_STAGE8B_SOURCE_TRIAGE.json`.
- `research/experiments/SHIFTSAFE_FRESH_CONFIRMATION_PROTOCOL_DRAFT.md` (proposal, **NOT LOCKED/NOT RUN**).
- `results/SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS`; `results/SHIFTSAFE_V1G_CANDIDATE_FREEZE_SHA256SUMS`.
- V1-B estimator checkpoint digest `d7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648`; V1-G controller script digest `e78be2135502b1d8c1bf5ee5bcbd52e9f8709603d8a10dab5b474ac90683e138`.

**Caution:** The project's earlier V3-A actor/reward-Q/cost-Q failure has **not been shown resolved**. Present work is an offline-trained observation-bias estimator plus deterministic control and routing; it does not repair the RL critic training. Comprehensive 100–150-paper review and full publication novelty priority remain **OPEN**. Historical Git revision and ability to certify old test-day nonuse remain **UNVERIFIED**.

## 3. Stage 11 external BOPTEST infrastructure: exact known state

**Local repository root:** `/home/ar9ov/rl/shiftsafe-energy`  
**Third-party clone:** `external/project1-boptest/` at BOPTEST tag `v0.9.0`, detached commit **`9b1610bf7a108826bb3d22c72bffd2d71d7bb0a9`** (from workstation Git clone message). The SHA was intended to be written to `research/publication/evidence/BOPTEST_SOURCE_COMMIT.txt`; file contents were not subsequently uploaded (**UNVERIFIED**).

### System checks supplied by the user

- Ubuntu Docker: `Docker version 29.1.3, build 29.1.3-0ubuntu4.1`.
- Compose: `Docker Compose version 2.40.3+ds1-0ubuntu1`.
- Git: `git version 2.53.0`.
- `sudo docker run --rm hello-world` printed `Hello from Docker!` (Docker engine and image pull functional).
- Docker network diagnostic: Alpine 3.20 repeated HTTPS package download three times in host network and three times in bridge network; **all six passed** during that brief test. This does not establish durable bulk-download connectivity.

### What broke and what was attempted

1. Initial pinned `v0.9.0` `sudo docker compose up -d --build web worker provision` failed pulling `minio/mc` (`pull access denied`).
2. Exact replacement tags `quay.io/minio/minio:RELEASE.2025-04-22T22-12-26Z` and `quay.io/minio/mc:RELEASE.2025-04-16T18-13-26Z` were probed and **both returned `no such manifest`**. Those tags **must not** be represented as verified fixes.
3. A Chainguard image compatibility override was subsequently proposed and a later build progressed to the **worker Conda installation**, so the original image-pull blocker was bypassed in that build. This does **not** establish successful MinIO provisioning, `mc` compatibility, or a working BOPTEST service.
4. A `worker: build: network: host` Compose override was proposed. A bulk Conda install subsequently failed with DNS/connection timeouts; actual merged Compose config result was not uploaded (**UNVERIFIED**).
5. A copied Dockerfile adding `CONDA_FETCH_THREADS=1`, `CONDA_REMOTE_MAX_RETRIES=10`, `CONDA_REMOTE_CONNECT_TIMEOUT_SECS=30`, and `CONDA_REMOTE_READ_TIMEOUT_SECS=180` was proposed at `research/publication/boptest_worker_reliable.Dockerfile`, with a corresponding `boptest_worker_reliable_override.yml`; user attempted `build worker`.
6. **Latest supplied failure:** After downloading the `Miniconda3-py311_24.7.1-0-Linux-x86_64.sh` installer, the build failed at the *earlier* `conda update -n base -c defaults conda` metadata step:

```text
Collecting package metadata (repodata.json): ...working... failed
CondaHTTPError: HTTP 000 CONNECTION FAILED for url
https://repo.anaconda.com/pkgs/main/linux-64/repodata.json
Worker build exit code: 1
```

Earlier attempts failed downloading `pyfmi`, `numpy`, `scipy`, etc. from `https://conda.anaconda.org/conda-forge/` with transient DNS errors, `[Errno 101] Network is unreachable`, and download timeouts. **No exact Conda package compatibility failure was established; failure remains unreliable network access / package transfer.** The logs are not evidence of intrusion.

### Override and log paths (created/proposed in local project)

- `research/publication/boptest_chainguard_override.yml` (nonpersistent `/data` tmpfs and alternate `minio`/`mc` images). Presence was requested, not independently audited here.
- `research/publication/boptest_build_network_override.yml` (worker build host network).
- `research/publication/boptest_worker_reliable.Dockerfile` and `research/publication/boptest_worker_reliable_override.yml` (Conda download controls).
- `research/publication/evidence/BOPTEST_BUILD_LOG.txt`, `BOPTEST_BUILD_RETRY_LOG.txt`, `BOPTEST_NETWORK_DIAGNOSTIC.txt`, `BOPTEST_WORKER_RELIABLE_BUILD.log` (potentially useful local diagnostics; full logs not uploaded).
- `research/publication/evidence/SHIFTSAFE_STAGE11_BOPTEST_DISCOVERY_v1.json` (uploaded remote-service TLS-error report).

**Current external-benchmark status:** worker image **NOT BUILT SUCCESSFULLY**; BOPTEST endpoints **NOT VERIFIED**; API compatibility **UNVERIFIED**; external controller experiments: **NOT RUN**; independent final confirmation: **NOT RUN**. Whether any partially created Docker containers currently remain running and whether any service ports are exposed is **UNVERIFIED**.

## 4. Security: concise, evidence-bound answer

- The logs prove network/build errors, **not a hack**. There is **no observed intrusion indicator** in the supplied text, but host integrity cannot be certified from terminal snippets.
- Local Docker daemon and containers carry nonzero risk. Running third-party images as root, accessible container ports, mounts, stale dependencies, default credentials and an exposed Docker API are relevant risks (Docker security documentation: https://docs.docker.com/engine/security/ and https://docs.docker.com/engine/daemon/remote-access/).
- **Do not** disable SSL verification, publish Docker daemon TCP port `2375`, expose BOPTEST/MinIO/Redis to untrusted networks, add untrusted users to `docker` group, run unreviewed scripts as `sudo`, or use `docker system prune -a` as an indiscriminate cleanup step.
- Suggested inspection from the project root (read-only):

```bash
sudo docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
sudo ss -lntp | grep -E ':2375|:2376|:80|:8000|:9000|:9001|:6379' || true
```

- If the named override files exist, the user may stop this specific Compose deployment with `docker compose -f docker-compose.yml -f [three overrides] down` from `external/project1-boptest/`. This should not delete volumes or source. Verify the file list before executing. Do not delete the 263-MB third-party clone or images unless the user wants cleanup; preservation is fine if nothing is exposed.

## 5. Browser/manual options and external evaluation significance

- Official BOPTEST user guide documents **two methods**: local Docker deployment and the **public web service with no local installation**. Source: https://ibpsa.github.io/project1-boptest/docs-userguide/getting_started.html ; official repository: https://github.com/ibpsa/project1-boptest .
- Public API URL: `https://api.boptest.net`. Our 2026-11-04 Stage 11 Python preflight returned:

```json
{
  "status": "BOPTEST_PREFLIGHT_INCOMPLETE",
  "error": "<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: certificate has expired (_ssl.c:1016)>",
  "simulation": "NOT RUN",
  "independent_evaluation": "NOT RUN"
}
```

  This does not prove the remote service is still broken at future times, and does not establish whether the server or an intermediate certificate expired. Never bypass TLS to force use.
- Visiting the user guide and published test-case documentation can establish *what test cases exist*. It **cannot**, by itself, provide scientifically valid controller evaluation. Interactive evaluation requires a legitimate API session, a mapped actuator/observation interface and independent metrics; BOPTEST's thermal discomfort/energy KPIs do not automatically equal SustainGym's episode cost `B=14.4` and commanded-actuation proxy.
- **BOPTEST is optional for a correctly caveated exploratory preprint.** Independent evidence is advisable for a strong peer-reviewed paper, but a stable alternative benchmark could serve instead. Do not let container build failures prevent manuscript completion.

## 6. Immediate recommended work, in order

1. **Stop Docker troubleshooting** and inspect whether services are currently running/listening (commands above). Report security uncertainty accurately; no incident response is warranted based on the supplied network errors alone.
2. **Finish the Stage 10 manuscript** already at `research/manuscript/SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE10.md`. Compare every numerical table and figure against frozen records, verify the 13 targeted references (and expand close-neighbor coverage), check claims against `SHIFTSAFE_STAGE10_CLAIM_EVIDENCE_LEDGER.md`; collect verified authors/affiliations, data-license compliance, limitations and reproducibility statements.
3. Keep the manuscript's emphasis on the **counterexample** under a correct 25%-reporting bound, with zero confusion between 42 physical configurations, 84 rollouts and 672 routing rows. Do not claim statistical independence or safety guarantees.
4. **Potential exploratory preprint** after author/references/reproducibility review; status **NOT SUBMITTED**. Submission/acceptance timelines unknown; no promise of Q1/A* acceptance.
5. For stronger confirmation, preregister a **new truly independent** building/weather/source and its baselines before seeing outcomes. The original 54-day frozen test cohort has historical exposure and must not be promoted to untouched confirmation. If later returning to BOPTEST, first fix secure API/service access, inspect exact actuator and measurement mapping, then execute a locked evaluation once.
6. Preserve `/home/ar9ov/rl/shiftsafe-energy/{src,tools,results}` frozen artifacts and SHA-256 files. No additional RL actor/critic training is justified by this empirical-paper scope.

## 7. Unresolved questions (ranked)

1. **Is any BOPTEST/MinIO/Redis port currently accessible beyond localhost?** `sudo docker ps` and `sudo ss -lntp`; no output supplied after the latest failed worker build (**UNVERIFIED**).
2. **Which submission target and author/reproducibility prerequisites are acceptable?** Exact authors, affiliations, publication rights and target venue remain **UNVERIFIED**.
3. **Can the public BOPTEST TLS issue be resolved without disabling certificate verification?** A fresh secure `/version` and `/testcases` request would settle availability; **NOT RUN successfully**.
4. **Can independent benchmark KPIs match the same scientific question?** Requires API schema, actuator semantics, comfort penalty mapping, and a locked analysis; **NOT RUN**.
5. **Does the Stage 5 phenomenon generalize outside SustainGym?** Requires independent building model/uncorrelated conditions; **NOT RUN**.
6. **Is there any historical repo-wide test leakage or post-freeze drift?** Git metadata absent, historical exposure documented, broad no-leakage proof **UNVERIFIED**; new independent source preferred.
7. **Are all 13 Stage 10 bibliography entries and novelty comparisons adequate for the chosen venue?** Targeted references recorded, complete 100–150-paper review not done (**UNVERIFIED** as comprehensive novelty proof).

## Files to bring forward to the next assistant

- `MASTER_PROJECT_HANDOFF.md` and original V3-A full-run postmortem (prior context).
- `SHIFTSAFE_UPDATE_HANDOFF_2026-11-04.md` (older update) and **this file**.
- `research/manuscript/SHIFTSAFE_EMPIRICAL_PREPRINT_STAGE10.md`, its BibTeX, evidence ledger and charts.
- `SHIFTSAFE_STAGE5_BOUNDARY_RESULT_PACKET_v1.zip`, `research/publication/SHIFTSAFE_STAGE6_FREEZE_RESULT.json`, Stage 8/8B provenance reports.
- `research/publication/evidence/BOPTEST_WORKER_RELIABLE_BUILD.log` if future BOPTEST debugging is necessary.

**Bottom line:** The research has a reproducible exploratory *failure-mechanism* result and a manuscript draft. Current blocker is third-party BOPTEST infrastructure, **not** a failure of the frozen ShiftSafe development study. Do not mistake infrastructure setup for a requirement to publish a properly scoped exploratory preprint.
