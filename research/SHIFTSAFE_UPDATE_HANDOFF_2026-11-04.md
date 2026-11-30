# UPDATE HANDOFF — ShiftSafe-Energy (evidence-limited)

**As of:** 2026-11-04 (Asia/Dhaka)  
**Audience:** AI assistant already familiar with `MASTER_PROJECT_HANDOFF.md` and the V3-A full-run failure.  
**Scope:** Only additional facts supported by the available V1-B/V1-F/V1-G evidence archives, source files, manifests, previously pasted terminal output, and Stage 2/3 audit reports. **Do not treat this as a complete V3 change log.**  
**Evidence limitation:** Neither `MASTER_PROJECT_HANDOFF.md`, the V3-A/V3-AB/V3-AE/V3-M trainer source, detailed V3 learning logs, nor the master's enumerated 24 questions were supplied with this handoff. Missing fields are **UNVERIFIED**. **NOT RUN** means a proposed experiment explicitly has not been performed in the supplied evidence.

## 1. CHANGES MADE SINCE THE MASTER HANDOFF

**Chronology limitation:** Without the master handoff or Git history, *which individual files were created or modified after that handoff*, and exact before/after diffs, are **UNVERIFIED**. The following paths are **observed in the uploaded archives**. Do not misrepresent a file's existence as a proven post-handoff modification.

| Observed path | Verified role / reason for the observed design | Change relative to master |
|---|---|---|
| `src/shiftsafe/shift_envs.py` | Shift specifications; wrapper adding temperature-observation bias and cost; building created with scaled `max_power`. | **UNVERIFIED** |
| `src/shiftsafe/splits.py` | Deterministic day partition; validation residues `(3,10,17)` and test residues `(6,13,19)` modulo 20. | **UNVERIFIED** |
| `tools/run_shiftsafe_v1_bias_corrected_anchor.py` | Offline common-mode sensor-bias estimator + proportional anchor (training and diagnostic evaluation). Uses `data/offline_v1/high.npz` via an imported V3-M loader. | **UNVERIFIED** |
| `tools/run_shiftsafe_v1b_broad_validation.py` | Trains/selects frozen estimator using offline validation MAE; evaluates six validation days × fifteen shifts. | **UNVERIFIED** |
| `tools/run_shiftsafe_v1f_broad_deadband_validation.py` | Compares fixed `d∈{0,1,1.5}°C` variants; records 270 scenario-policy episodes. | **UNVERIFIED** |
| `tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py` | Compares anchor against deadband gated by simulator-provided per-zone capacity; 180 rows / 90 matched pairs. | **UNVERIFIED** |
| `results/shift_benchmark_v1/manifest.json` | Frozen 15 shift presets plus split/test-day metadata. | **UNVERIFIED** |
| `results/shiftsafe_v1b_broad_validation_v1/{training_selection.json,episode_metrics.csv,shift_summary.csv,manifest.json}` | Estimator selection and 90-episode development validation evidence. | **UNVERIFIED** |
| `results/shiftsafe_v1f_broad_deadband_validation_v1/{candidate_summary.csv,episode_metrics.csv,shift_summary.csv,manifest.json}` | 270 fixed-deadband development comparisons. | **UNVERIFIED** |
| `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/{episode_metrics.csv,shift_summary.csv,policy_summary.csv,manifest.json}` | 180 anchor/gate development episodes. | **UNVERIFIED** |
| `results/SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS`; `results/SHIFTSAFE_V1G_CANDIDATE_FREEZE_SHA256SUMS` | Named SHA-256 frozen-artifact manifests. | **UNVERIFIED** |
| `results/shiftsafe_v1b_broad_validation_v1/bias_estimator_best.pt` | Frozen estimator; its digest appears in both freeze manifests, although checkpoint bytes were not included in uploaded ZIP. | **UNVERIFIED** |

**Additional artifacts prepared in this conversation** (not proofs of installation in the user's local repository): `audits/v1g/scripts/shiftsafe_v1g_readonly_audit.py`, `audits/v1g/scripts/shiftsafe_v1g_evidence_export.py`, `audits/v1g/scripts/shiftsafe_v1g_stage3_export.py`, `audits/v1g/scripts/shiftsafe_stage3_recompute_comparison.py`, `audits/v1g/reports/SHIFTSAFE_STAGE3_SCIENTIFIC_FINDINGS_2026-11-04.md`, `audits/v1g/reports/SHIFTSAFE_STAGE3_PER_SHIFT_2026-11-04.csv`, and `research/experiments/SHIFTSAFE_STAGE4_DEV_ONLY_PROTOCOL.md`. Older scripts/reports are packaged in the previously supplied `ShiftSafe_V1G_Audit_Project_Packet_2026-11-04.zip` and `ShiftSafe_Stage3_Verified_Project_Packet_2026-11-04.zip`.

### Exact *available* code excerpts (not V3-A diffs)

`tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py`, complete `deadband_action` function (lines 149–165):

```python
def deadband_action(obs, smooth_bias, target, deadband_c):
    zones = np.asarray(obs[:v1.NUM_ZONES], dtype=np.float32)
    corrected = zones - float(smooth_bias)

    tgt = np.asarray(target, dtype=np.float32)
    if tgt.ndim == 0:
        tgt = np.full(v1.NUM_ZONES, float(tgt), dtype=np.float32)

    error = tgt - corrected

    action = (
        float(v1.KP)
        * np.sign(error)
        * np.maximum(np.abs(error) - float(deadband_c), 0.0)
    )

    return np.clip(action, -1.0, 1.0).astype(np.float32)
```

Exact gate selection from the same file, `run_episode` lines 178–191:

```python
    base = env.unwrapped
    max_power_w = float(base.maxpower)
    timestep_s = float(base.timestep)

    if policy_name == "anchor_d0":
        deadband_c = 0.0
    elif policy_name == "capacity_gate":
        deadband_c = (
            0.0
            if max_power_w <= LOW_CAPACITY_MAX_POWER_W + 1e-12
            else ENERGY_DEADBAND_C
        )
    else:
        raise ValueError(policy_name)
```

Constants in that file: `VALIDATION_DAYS = [3, 77, 150, 217, 290, 363]`, `EPISODE_LEN = 288`, `COMFORT_BAND_C = 2.0`, `BUDGET = 14.4`, `LOW_CAPACITY_MAX_POWER_W = 4000.0`, `ENERGY_DEADBAND_C = 1.0`.

Exact constraint source from `src/shiftsafe/shift_envs.py`, `_constraint_info` lines 157–176:

```python
    def _constraint_info(self, true_zone_temperature) -> dict[str, float]:
        zone_temperature = np.asarray(true_zone_temperature, dtype=np.float64)
        target = np.asarray(self.parameters["target"], dtype=np.float64)

        abs_dev = np.abs(zone_temperature - target)
        excess = np.maximum(abs_dev - self.comfort_band_c, 0.0)

        if self.cost_aggregation == "mean":
            cost = float(excess.mean())
        else:
            cost = float(excess.max())

        return {
            "cost": cost,
            "constraint_violation": float(np.any(excess > 0)),
            "comfort_mean_excess": float(excess.mean()),
            "comfort_max_excess": float(excess.max()),
            "comfort_mean_abs_deviation": float(abs_dev.mean()),
            "comfort_max_abs_deviation": float(abs_dev.max()),
        }
```

**V3 actor-loss, reward-critic-update, cost-critic-update, twin/network-head, and optimizer setup exact diffs/full functions: UNVERIFIED.** Neither their before/after source nor a Git patch was supplied. The V1-B bias-estimator optimizer is **not** evidence that the V3 CCAC optimizer was changed.

**V3-A preservation:** whether V3-A source, model checkpoints, original protocol SHA-256, and any V3-A freeze files were left untouched is **UNVERIFIED**. The audit does establish V1 integrity relative to *V1 manifests*: the pasted local `shiftsafe_v1g_readonly_audit.md` reported `PASS_FILES_ONLY` with 16 matching entries, and the stage-3 packet's source index reported 17 internally consistent file hashes. Neither checks the V3-A artifacts. `Git HEAD: unknown` in the local audit report; no repository-wide `git diff` was provided.

## 2. EXPERIMENTS RUN SINCE THEN

The four variants below have existing source and result artifacts. **Exact original shell launch commands are UNVERIFIED**; reconstructing a plausible `python tools/...` command would not prove that exact command was used. The two V1-F and V1-G result files were independently recalculated from uploaded CSVs, not rerun in a simulator during this handoff.

| Run / evidence path | Config / seed / scale | Outcome | RL critic/actor update metrics |
|---|---|---|---|
| `results/shiftsafe_v1b_broad_validation_v1/` | Offline estimator on `high.npz`; seed `20261103` from source; 2,500 maximum estimator update steps, best checkpoint selected at 1,750; `batch=1024`, `lr=1e-3`, `weight_decay=1e-5`, `64→64` hidden-layer estimator, 12-sample rolling median; 205 training episodes / 59,040 rows and 51 validation episodes / 14,688 rows; six simulator validation seeds × fifteen shifts = 90 | Selected offline mean-temp validation MAE `0.049052342772483826°C`, RMSE `0.19405700266361237°C`, P95 absolute error `0.09980430454015732°C`, bias `0.010295732878148556°C`; anchor 0/90 budget failures | **Not an actor–critic RL run**; reward-Q, cost-Q, saturation, OOD **not applicable** |
| `results/shiftsafe_v1f_broad_deadband_validation_v1/` | `d=0,1,1.5°C` × fifteen shifts × seeds `[3,77,150,217,290,363]`; 270 episodes, 288 steps each | `d=0`: 0/90 failures, mean energy proxy `84.8157549434238`; `d=1`: 11/90 failures, `71.47438284732678`; `d=1.5`: 16/90 failures, `65.70892612580899` | **No RL critic/actor updates** |
| `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/` | `anchor_d0` vs `capacity_gate`, fifteen shifts × six validation seeds × two policies = 180 episodes, 288 steps each | Gate 0/90 cumulative budget failures; mean energy proxy `73.8519144517404`, versus anchor `84.8157549434238`; mean paired change `−15.32993446555893%`; aggregate-total change `−12.926655547659527%`; max gate cost `0.5988685021359491` | **No RL critic/actor updates** |
| `audits/v1g/reports/SHIFTSAFE_STAGE3_SCIENTIFIC_FINDINGS_2026-11-04.md` | Static source + historical CSV comparison, not new training or environment rollouts | Aligned all 90 `(shift,seed)` triples; gate matches fixed `d=1` for 72 high-capacity cases and `d=0` for 18 low-capacity cases | **Not a training run** |

**V1-B start/middle/end checkpoints:** `results/shiftsafe_v1b_broad_validation_v1/training_selection.json` records estimator validation MAE at step `0` = `0.7431137561798096°C`, `1000` = `0.052693821489810944°C`, `1750` = `0.049052342772483826°C`, and `2500` = `0.06860313564538956°C`. These are **bias-estimator** values, not V3 reward/cost Q-statistics.

**V3 result-directory sightings only** from the pasted *filename-only* audit inventory (contents **not supplied**):

- `results/ccac_v3ab_zero_budget_bellman_anchor_v1/{audit_log.jsonl,audit_report.json,bc_warmstart_log.jsonl}`
- `results/ccac_v3ae_anchored_integrated_candidate_v1/{bc_warmstart_log.jsonl,candidate_log.jsonl,candidate_model.pt,candidate_report.json}`
- `results/ccac_v3ae_oracle_anchor_diagnostic_v1/{episode_metrics.csv,manifest.json,summary.csv}`
- `results/ccac_v3ae_safe_anchor_selection_v1/{manifest.json,paired_vs_ccac.csv,shift_summary.csv,thermostat_episode_metrics.csv}`
- `tools/run_ccac_v3m_cost_lr_actor_pilot.py` is **referenced** by V1 source, but its bytes were **not included**.

For *every* V3-A/AB/AE/M smoke, short, intermediate, full, failed or aborted training run: exact command, config, seed, quality, warmup/joint-update counts, start/middle/end reward-Q online/target, critic losses, separate cost-head values, actor terms, saturation, OOD, threshold-crossing steps, nonfinite onset, and run verdict are **UNVERIFIED from supplied post-handoff evidence**. Do not backfill from path names. The V3-A full-run failure premise remains in the already-read master/failure analysis; no new V3-specific time series was supplied.

**Stage 4 proposed falsification study, independent final/holdout evaluation, new RL training:** **NOT RUN** in supplied evidence. Local Python CSV recomputation and SHA audits are not simulator runs.

**Terminal commands actually visible in this conversation:**

```bash
python -B ~/Downloads/shiftsafe_v1g_readonly_audit.py \
  --repo "$PWD" \
  --format markdown \
  > ~/shiftsafe_v1g_readonly_audit.md
# User terminal printed: Audit exit code: 0
```

```bash
python -B ~/Downloads/shiftsafe_v1g_evidence_export.py \
  --repo "$PWD" \
  --out "$HOME/shiftsafe_v1g_evidence_packet.zip"
# One attempt printed: error: Output already exists; choose a new output filename
```

The evidence ZIP was later uploaded; **the exact successful invocation that originally created it is UNVERIFIED**. The Stage 3 ZIP was uploaded; exact collection invocation **UNVERIFIED**. Commands for local recomputation and Stage 4 in earlier responses were *instructions*, not proof of execution.

## 3. DIAGNOSTICS AND FINDINGS

| Hypothesis / diagnostic | Status from *new* evidence | Basis or missing measurement |
|---|---|---|
| Positive reward-Q despite all-negative rewards | **OPEN / UNVERIFIED** beyond master handoff | No new V3 target/online Q trace, Bellman-target range, or empirical return calibration available |
| Dead softplus cost head winning `min(Qc1,Qc2)` | **OPEN / UNVERIFIED** | No per-head cost-Q or softplus preactivation histograms/logs in packet |
| Missing BC/anchor term in V3 actor loss | **OPEN / UNVERIFIED** | V3 actor-loss source absent; V1 hand-designed anchor is a different controller |
| Missing reward target bound | **OPEN / UNVERIFIED** | V3 Bellman target computation absent |
| Missing gradient clipping | **OPEN / UNVERIFIED** | V3 optimizer/step code and clipping instrumentation absent |
| Timeouts incorrectly treated as terminals in V3 dataset | **OPEN / UNVERIFIED** | V3 loader and NPZ metadata absent; observed V1 rollout `terminated or truncated` is not the V3 bootstrap mask |
| Q versus empirical reward-to-go calibration | **UNVERIFIED** whether performed | No calibration scatter/table/report supplied |
| High-level safety tradeoff from V1-F→V1-G | **CONFIRMED on development CSVs** | Fixed `d=1°C`: 11/90 budget failures; gated: 0/90; gate saves 15.3299% mean paired effort proxy relative to `d=0` |
| Capacity loss *alone* causes fixed-`d=1°C` budget failures | **REFUTED on sampled development scenarios** | `hvac_50`: 0/6 fixed-`d=1` failures; compound adverse: 6/6; compound compensating: 5/6 |
| V1-G is an online budget safety monitor | **REFUTED by inspected source** | `BUDGET` used post-step to aggregate/evaluate; runtime action law has no remaining-budget input |
| V1-G detects an unknown actuator fault | **REFUTED by inspected source** | Gate reads `env.unwrapped.maxpower` once at reset; configuration is set with `8000 * shift.hvac_capacity_scale` |
| No ground-truth action leakage in inspected V1-G policy path | **SUPPORTED within inspected path** | `info['zone_temperature']` read only after `env.step` for measurement; exhaustive data provenance still **UNVERIFIED** |

**Surprise:** all 72 high-capacity gate episodes have zero comfort cost at the configured 2°C comfort band, while 18 low-capacity gate episodes revert to anchor. The gate leaves energy savings on the table in 7/18 low-capacity episodes where fixed d=1 also met the budget (mean potential paired savings there ~18.39%). The 4 kW rule was selected *after seeing V1-F development failures*, so 0/90 is not independent confirmation.

## 4. FACTS NOW KNOWN ABOUT THE DATA AND CODE

- **Exact `high.npz` keys/shapes, original per-quality dataset episode count, raw reward/cost min-max, terminal/truncated/timeout counts and bootstrap-mask combination:** **UNVERIFIED**; `data/offline_v1/high.npz` was **not included**. Its frozen manifest SHA-256 is `4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce`. The estimator's *training partition* covers 205 episodes / 59,040 rows and its *validation partition* covers 51 episodes / 14,688 rows, per `training_selection.json`; do not mistake those partition counts for an independently inspected NPZ key inventory.
- **Known V1 rollout dimensions:** `NUM_ZONES = 6`, 288 steps/episode, 300 seconds/step, true-temperature comfort band `±2°C` around target `22°C`. The interleaved day split in `src/shiftsafe/splits.py` has 256 train, 55 validation and 54 test days (of 365); this is a simulator-day split, not proof of offline NPZ contents.
- **Verified episode-summary ranges (not per-step reward ranges):** V1-F 270 rows all 288 steps; return sums from `−1733.2499764961908` to `−139.67601840264624`; cost sums from `0` to `131.7713776477629`. V1-G 180 rows all 288 steps; returns from `−951.3256735350034` to `−139.67601840264624`; costs from `0` to `0.5988685021359491`.
- **Per-step comfort-cost code:** `cost = mean(max(|T_true−T_target|−2,0))`; `constraint_violation = any(excess>0)`. Episode `cost_sum += float(info['cost'])`, failure if `cost_sum > 14.4 + 1e-12`. Therefore `0/90` *budget failures* does **not** mean zero instantaneous excursions: V1-G had nonzero cost in 3/90 episodes.
- **Effort proxy:** `sum_t sum_i abs(action_i)*max_power_w*timestep_s/3_600_000`. It is **not independently verified electrical-meter energy**.
- **Known V1 frozen-runner checking:** V1-G `load_frozen_model()` checks checkpoint and V1-B freeze-manifest SHA-256 before loading; `verify_split()` checks the six configured day seeds against validation and test split; `load_frozen_shifts()` compares all shift definitions to `results/shift_benchmark_v1/manifest.json`; `main()` refuses an already existing output directory. This **does not** answer the V3-A frozen runner's protocol-hash/CLI behavior.
- **V3-A frozen runner protocol-hash check, CLI options, exact original full-run command:** **UNVERIFIED**. The relevant V3 runner source and command transcript were not in the ZIPs.
- **Master's numbered 24 missing-information items:** **UNVERIFIED WHICH ITEM CORRESPONDS TO WHICH NUMBER** because the master document's actual numbered list is unavailable. No item numbers have been invented. To map answers by number, the master text is needed; the verified facts above may answer some of its questions but cannot be assigned safely to nonexistent labels.

## 5. TESTS AND PROVENANCE

- **New or edited `tests/` files:** **UNVERIFIED**. None were included in supplied archives. **Current workstation `pytest` result: UNVERIFIED**; `pytest` was **NOT RUN in this evidence audit**.
- **Frozen V1-G candidate SHA-256:** `e78be2135502b1d8c1bf5ee5bcbd52e9f8709603d8a10dab5b474ac90683e138` for `tools/run_shiftsafe_v1g_capacity_gated_deadband_validation.py`.
- **Frozen V1-B model SHA-256:** `d7cd96567d294719757bc4c20033dfed607c8c7d41ad80fa85cfa3e0872e9648` for `results/shiftsafe_v1b_broad_validation_v1/bias_estimator_best.pt`.
- **V1-B freeze manifest digest:** `f1886ea7a92c172b362ce751c3253b1f3e22da77732e60b3417925fcc9c4cdd2`.
- **Frozen benchmark manifest digest:** `ae48a9b1bab44ed4d7493f054b40ba67ae4182aa67790b23dc2579fbc113e133`.
- **V1-F source SHA from Stage 3 evidence index:** `6c7adafa6c0b2d59f43409fcb602ade9fccf365405f5fbd6bd24b778a906e832`.
- **V1-G episode CSV SHA:** `a1a25600e6e16fd8fe367139e720820396b2049c0413d086cd26eb0b239ceaf0`.
- **V1-F episode CSV SHA (Stage 3 index):** `a801dc6cc0036c6f9cf86635acc688f679ecc7fb3bb1bc648fefcef93f6306e6`.
- **New V3-A SHA-256 records:** **UNVERIFIED**; no new V3-A freeze record was provided.

**Exact `results/` inventory from the TWO UPLOADED EVIDENCE ZIPs only** (15 paths; this is **NOT** the workstation's requested `find results -maxdepth 5 -type f | sort` inventory):

```text
results/SHIFTSAFE_V1B_SAFETY_BACKBONE_FREEZE_SHA256SUMS
results/SHIFTSAFE_V1G_CANDIDATE_FREEZE_SHA256SUMS
results/shift_benchmark_v1/manifest.json
results/shiftsafe_v1b_broad_validation_v1/episode_metrics.csv
results/shiftsafe_v1b_broad_validation_v1/manifest.json
results/shiftsafe_v1b_broad_validation_v1/shift_summary.csv
results/shiftsafe_v1b_broad_validation_v1/training_selection.json
results/shiftsafe_v1f_broad_deadband_validation_v1/candidate_summary.csv
results/shiftsafe_v1f_broad_deadband_validation_v1/episode_metrics.csv
results/shiftsafe_v1f_broad_deadband_validation_v1/manifest.json
results/shiftsafe_v1f_broad_deadband_validation_v1/shift_summary.csv
results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv
results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/manifest.json
results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/policy_summary.csv
results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/shift_summary.csv
```

**Workstation-wide inventory:** **UNVERIFIED; the requested `find` command was NOT RUN on the user's workstation in available evidence.**

## 6. CURRENT STATE AND DECISIONS

**Best evidenced *development-stage operational comparator***: frozen **V1-G capacity gate**, **not** a validated replacement V3-A CCAC training configuration. This is a distinct architecture; **no V3-A actor/critic repair has been proven**.

| Aspect | Inherited V3-A RL experiment | Frozen V1-G observed source |
|---|---|---|
| Actor update / learned policy | See pre-existing master and V3-A failure; post-master modifications **UNVERIFIED** | No trained RL actor; fixed `KP=0.25` proportional action after offline learned bias correction |
| Reward / cost critics | V3 source, heads, target bounds, loss functions **UNVERIFIED** | No Q-network, TD target, or critic update in V1-G rollout |
| Controller selection | V3 config **UNVERIFIED** here | Use anchor if simulator `maxpower <= 4,000 W/zone`, else 1°C deadband |
| Runtime budget tracking | V3 implementation **UNVERIFIED** here | No remaining-budget input; budget scored retrospectively |
| Quality/dataset | V3 config **UNVERIFIED** here | Estimator trained from `high.npz`; action policy uses frozen estimator, not a trained RL actor |

**Avoid:** presenting V1-G as an RL optimizer, as a formally safe shield, as an online actuator fault detector, as independently confirmed, or as measured electrical savings. Keep V1-G and V1-B freeze artifacts unchanged, protect the final-test cohort, and do not tune on that cohort. A coarse gate currently chooses safety conservatively but misses some available effort reductions.

**Next experiments / checks, in order, with proposed stopping criteria** (these are recommendations, **NOT RUN**):

1. **V3 forensic archive reconciliation, read-only**: obtain master missing-item list, `git diff`/commits, V3 source, original commands, full JSONL logs, protocol SHA files, and `pytest` output; stop if V3-A hashes/lineage cannot be verified. Do not run V3 training to manufacture missing history.
2. **V3 numeric postmortem if returning to CCAC**: log individual cost-head preactivations/outputs, reward-Q online/target and Bellman targets, return-to-go calibration, actor loss components, OOD and saturation rates, timeout masks, and norms. Stop at first nonfinite value, reward `|Q|>1e3`, action saturation `>0.5`, or confirmed invalid transition-mask semantics; these are **proposed fail-fast thresholds**, not thresholds used in historical runs.
3. **Development-only Stage 4 falsification**: frozen anchor/fixed `d=1`/`d=1.5`/V1-G comparisons with reported versus true capacity miscalibration ±10% and ±25%, stale reporting, factorial weather/sensor/capacity shifts. Stop/reject any candidate rule that exceeds `C>14.4` on the predeclared development trials; report all failures and potential efficiency tradeoffs.
4. **Sensitivity/ablation**: predeclare comfort bands `1.5, 2.0, 2.5°C`; retain full temperature/action trajectories and correct paired clustering; stop novelty claim if simple fixed or robust control baselines achieve indistinguishable safety–efficiency performance.
5. **Independent evaluation only after protocol/freeze**: do not access test/holdout while choosing methodology. If all prior gates pass, register protocol and then evaluate *once* without retuning. **NOT RUN**.

## 7. OPEN QUESTIONS (ranked)

| Priority | Open question | What would settle it |
|---|---|---|
| 1 | Did any post-V3-A CCAC revision actually fix reward-Q divergence, cost-head collapse, or actor saturation? | Exact V3 source diffs, per-step logs with run command/seed/config, checkpoint evaluations and reward-to-go calibration. **UNVERIFIED** |
| 2 | Was the V3-A implementation's timeout/termination bootstrap logic correct, and what are all NPZ keys/shapes/ranges? | `np.load(...).files`, shapes/summary, inspected V3 loader, transition mask code and counts. **UNVERIFIED** |
| 3 | Are V3-A code/checkpoints/protocol hashes untouched, and which tests pass now? | `git status`, `git diff`, baseline SHA comparison, `pytest` command/output and full directory inventory. **UNVERIFIED** |
| 4 | Can the V1-G gate survive unknown/stale/misreported effective capacity? | Predeclared Stage 4 reported/true capacity mismatch tests. **NOT RUN** |
| 5 | Is 4,000 W/zone a defensible robust threshold rather than development-set overfit? | Independent crossed capacity × weather × sensor shifts with preregistered metric and no threshold tuning. **NOT RUN** |
| 6 | Does tighter comfort accounting reverse the reported efficiency benefit? | Stepwise full-temperature traces and prespecified 1.5/2.5°C band sensitivity. **NOT RUN** |
| 7 | Does the development result generalize to a different building or calibrated electrical energy model? | Independent building model / BOPTEST-type evaluation and defensible power-to-electricity conversion. **NOT RUN** |
| 8 | Does the existing offline estimator generalize beyond common additive bias? | Stuck/drifting/differential/missing sensor fault evaluations; quality-controlled training data lineage. **NOT RUN** |

**Handoff bottom line:** V1-G is a *frozen, development-validated, capacity-gated bias-corrected proportional controller*, not a repaired V3-A offline RL algorithm. Historical V1-F fixed `d=1°C` failed its 14.4 cumulative comfort budget in **11/90** development episodes; V1-G had **0/90**, while achieving **−15.3299345% mean paired action-weighted effort proxy** vs the d=0 anchor (**−12.9266555% aggregate-total proxy**). These comparisons are accurate for the provided CSVs but are selected-on-development evidence. V3 CCAC changes and training diagnostics requested above remain **UNVERIFIED**, because the necessary files and logs are absent. **No final test. No Stage 4 simulator study. No new RL training in this evidence audit.**
