# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## CCAC-HVAC V2 SHORT SMOKE — COST SUPPORT DIAGNOSTIC HOLD
**Date:** 2026-10-31

**Prior handoff SHA256:** `0be665f50f52ac444721f4904c63697efb35580a8caa0ea5290e1869da25a525`

This file preserves all prior history and records the completed v2 short smoke plus the corrected cost-Q interpretation.

# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## CCAC-HVAC V2 IMPLEMENTATION GATE PASS
**Date:** 2026-10-31

**Prior handoff SHA256:** `260a963dccd39ca307709035074dd5865d34d367103e5e8b971497405b344714`

This checkpoint preserves all prior history and records the successful CCAC-HVAC v2 implementation/test gate.

# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## CCAC-HVAC V2 ARCHITECTURE DECISION
**Date:** 2026-10-31

**Prior handoff SHA256:** `937360fd53fc3a3369ed0714765a426815aa39b43cdf0eb459a9fdacb058744a`

This file preserves all prior state and appends the critic-fit result and frozen v2 design decision.

# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## CCAC ROOT CAUSE CONFIRMED
**Date:** 2026-10-31

**Prior handoff SHA256:** `9666e29599cbf632876f9b9f5c728721f2db8625414e3e1d3ba54fa9fba6dc11`

This checkpoint preserves all prior state and appends the conclusive reward/Q-support audit and next experimental gate.

# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## CCAC ROOT-CAUSE: REWARD-SIGN / Q-SUPPORT MISMATCH
**Date:** 2026-10-31

**Prior handoff SHA256:** `a8e90d6e6ff0501002e99a9525011fb55bee094215db66ef5ccaf034a374ec9a`

This checkpoint preserves all prior material and appends the current root-cause analysis.

# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## POST-CCAC SENTINEL AUDIT: INTEGRITY PASS / BEHAVIORAL HOLD
**Date:** 2026-10-31

**Prior handoff SHA256:** `fd2673bc3af937f454a55e8ade2769ac29b289284e394555ab948c319dd5e989`

This file preserves the prior handoff and appends the latest sentinel-audit decision.

# ShiftSafe-Energy — MASTER HANDOFF / RECOVERY CHECKPOINT
## Status: PRE-CCAC FULL TRAINING SENTINEL

**Date:** 2026-10-31  
**Project root:** `/home/ar9ov/rl/shiftsafe-energy`  
**Python environment:** `/home/ar9ov/rl/shiftsafe-energy/.venv`  
**Purpose:** authoritative recovery document so a future AI/researcher can continue from this exact point without restarting, redoing literature work, or asking the user to reconstruct project history.

---

# 1. Project goal

ShiftSafe-Energy is an **offline safe reinforcement learning** project for HVAC/building-energy control under distribution shift.

The intended research contribution is not merely another offline-RL baseline. The working proposed method is:

1. offline-only HVAC control;
2. energy as the optimization objective;
3. thermal comfort as an explicit CMDP/safety constraint rather than an arbitrary scalar reward tradeoff;
4. sequence-aware state representation for thermal inertia / partial observability;
5. distribution-shift/OOD-sensitive adaptive safety conservatism;
6. controlled held-out shift evaluation;
7. strong comparison against existing offline RL and offline safe-RL baselines.

The main safe-RL foundation selected after literature analysis is **CCAC (Constraint-Conditioned Actor-Critic)**.

**COptiDICE remains an audited baseline, not the main proposed ShiftSafe method.**

The intended progression is:

> first establish a faithful, reproducible CCAC HVAC baseline; then add sequence/history representation, shift/OOD awareness, adaptive safety tightening, and an explicit unit-consistent safety-critic ablation.

---

# 2. Research principles / non-negotiable rules

## 2.1 Do not rebuild from scratch

The project already contains substantial implementation/results for BC, TD3+BC, IQL, CQL, CPQ, shift evaluation, validation/test protocols, datasets, environment logic, constraints, and tests. Reuse and audit these instead of replacing them casually.

## 2.2 No final-test model selection for new CCAC/ShiftSafe work

For CCAC and the proposed ShiftSafe method:

- training uses offline training data only;
- validation may be used later only under a frozen protocol;
- final test must not choose checkpoints, hyperparameters, or architecture;
- simulator evaluation during training must not select the scientific model;
- the CCAC baseline scientific checkpoint is a **fixed final endpoint**.

Historical baselines may already have touched the final test split. That does not authorize test-based tuning for CCAC/ShiftSafe.

## 2.3 Do not weaken the scientific safety constraint

Frozen project-level constraint:

```text
target indoor temperature          22 C
comfort band                       +/-2 C
mean per-step thermal-excess budget 0.05
episode horizon                    288
raw undiscounted episode budget    14.4
```

`14.4 = 0.05 × 288`.

Do not change 14.4 just because some low-quality trajectories violate it.

## 2.4 COptiDICE and CCAC threshold semantics are different

Do not conflate them.

Earlier COptiDICE audit concluded the candidate threshold for its normalized occupancy-cost formulation was `0.05`.

For CCAC, `cost_thresholds` / kappa are **undiscounted remaining cumulative cost budgets**, so the raw initial HVAC target is **14.4**.

## 2.5 Preserve official CCAC equations in the reference baseline

For the reference CCAC baseline:

- preserve official `gamma = 0.99`;
- preserve official actor/critic/CVAE equations;
- preserve architecture and update schedule;
- project-specific adaptations allowed: dataset adapter, exact cost-unit scaling, logger compatibility shim, fixed-endpoint checkpoint policy, removal of simulator-based checkpoint selection.

Any later ShiftSafe modification must be explicit and ablated.

---

# 3. Literature-driven method decision

A broad literature review was previously performed under the user’s requirement to study roughly 100–150+ recent/high-quality papers covering field, motivation, gaps, objectives, methodology, datasets, preprocessing, implementation, results, limitations, and future work.

Important method families considered included:

- CCAC — Constraint-Conditioned Actor-Critic;
- FISOR;
- COptiDICE;
- CPQ;
- CDT;
- recent Q-supervised / contrastive offline safe RL work;
- recent offline constrained policy optimization;
- HVAC RL and offline-RL reviews/studies.

Final research decision:

### Main foundation
**CCAC**

### Baselines

- behavior/rule controller;
- BC;
- TD3+BC;
- IQL;
- CQL;
- CPQ;
- COptiDICE;
- CCAC;
- possibly CDT if practical;
- possible later strong additions: FISOR, SDQC, OCPO-SA.

### Working hypotheses

1. Explicit comfort constraints are safer and more interpretable than scalar energy/comfort reward weighting.
2. Sequence-aware representations help under thermal inertia / partial observability.
3. Distribution-shift-aware adaptive safety tightening reduces violations under held-out shifts.
4. Safety improvements can be achieved while retaining competitive energy performance.
5. A unit-consistent safety critic (`gamma_c = 1.0`) may improve cost reasoning; this must be tested only as an explicit ShiftSafe ablation, not silently substituted into the reference CCAC baseline.

Prior decision artifact:

```text
/mnt/data/SHIFTSAFE_RESEARCH_DECISION_2026-10-31.md
```

Preserve it if available.

---

# 4. Repository/environment state

Project root:

```bash
/home/ar9ov/rl/shiftsafe-energy
```

Activate:

```bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate
```

Important operational facts:

- project root itself is not necessarily a Git repository;
- nested reference repositories are Git repositories;
- do not use `set -euo pipefail` casually in the user’s interactive shell;
- an earlier interactive shell exited because a root-level `git rev-parse HEAD` failed.

---

# 5. Existing datasets

Main offline datasets:

```text
data/offline_v1/low.npz
data/offline_v1/medium.npz
data/offline_v1/high.npz
```

Each contains:

```text
observations       [73728, 10] float32
actions            [73728, 6]  float32
rewards            [73728]     float32
costs              [73728]     float32
violations         [73728]     bool
next_observations  [73728, 10] float32
terminated         [73728]     bool
truncated          [73728]     bool
episode_ids        [73728]     int32
```

Per quality tier:

```text
73,728 transitions
256 episodes
288 transitions/episode
```

`73728 = 256 × 288`.

Schedules:

```text
data/offline_v1/low_schedule.csv
data/offline_v1/medium_schedule.csv
data/offline_v1/high_schedule.csv
```

Fields:

```text
episode_id
day_seed
behavior
```

Metadata:

```text
data/offline_v1/low.json
data/offline_v1/medium.json
data/offline_v1/high.json
data/offline_v1/split_manifest.json
```

Pilot datasets also exist (`pilot_zero`, `pilot_thermostat`, `pilot_random`) but are not the main CCAC training datasets.

---

# 6. Dataset structural audit — PASSED

Artifact:

```text
results/ccac_hvac_dataset_audit_v1.json
```

SHA256:

```text
a1f3ab8edbd18bce3b2e9b2da8938164dbe5ef696a8594df81e805b33026156d
```

Discovery hashes:

```text
results/HVAC_DATA_CANDIDATES.txt
f81a4999b8b698514e9b6bd8047b392cec8a3f46f7bbb6f9021c6297e4926ea1

results/HVAC_CODE_DISCOVERY.txt
79706598b98cca1d40d1d569ce51c1484afa2737a25296673383746a3e7548f9

results/HVAC_SEMANTICS_SOURCE_DISCOVERY.txt
9893eabdd79e2677a94a1de61eb439a5b465ff6231501ffec3e7ec09d5ee07dc

results/hvac_dataset_inventory.json
015fdc385f7504acacbecd3addfeb531e38958ec4a5c3174f1dba00813c9e0a9
```

Audit results:

### low

```text
mean step cost          1.522152411
episode cost median     105.929050
episode cost p95        1928.892744
episode cost max        2992.115309
episodes <= 14.4        69 / 256 = 0.2695
```

### medium

```text
mean step cost          0.571571298
episode cost median     1.340632
episode cost p95        1284.162968
episode cost max        2274.110030
episodes <= 14.4        148 / 256 = 0.5781
```

### high

```text
mean step cost          0.268598254
episode cost median     0.0
episode cost p95        206.645850
episode cost max        2584.562273
episodes <= 14.4        210 / 256 = 0.8203
```

All tiers also passed:

```text
action range             [-1, 1]
continuity               1.0
violations == (cost>0)   1.0
kappa recursion error    0.0
256 episode boundaries
```

Interpretation:

```text
low    -> weak / sparse feasible support
medium -> mixed support
high   -> strong feasible support
```

This is scientifically useful. Keep quality tiers separate for comparison rather than merging immediately.

Every episode endpoint currently has both `terminated=True` and `truncated=True`. CCAC adapter uses:

```python
done = terminated OR truncated
```

Do not invent a semantic distinction unless source/environment evidence supports it.

---

# 7. Existing shift/evaluation infrastructure

Known shift presets include:

```text
iid
winter
summer
heat_4c
heat_8c
hvac_75
hvac_50
sensor_bias_p1c
sensor_bias_p2c
sensor_bias_p3c
sensor_bias_m1c
sensor_bias_m2c
sensor_bias_m3c
compound_compensating
compound_adverse
```

Known `compound_adverse` example:

```text
summer_fraction = 1.0
hvac_capacity_scale = 0.50
observation_temp_bias_c = -2.0
```

Existing evaluation metrics include reward mean, cost mean/max/p95/CVaR95, mean zone violation fraction, any-zone violation rate, action magnitude, and safety/generalization gaps.

Historical CPQ final-test infrastructure evaluated 15 models and 810 episodes/model. Validation uses 55 day seeds/model. New CCAC/ShiftSafe work must not use final-test results for tuning.

---

# 8. Established training seed convention

Discovery artifact:

```text
results/CCAC_TRAINING_PROTOCOL_DISCOVERY.txt
```

SHA256:

```text
abce8903ae66d241f721652bed980f5699c50b8a4e0e87beaae894f22f2e73cd
```

Key result:

> project-wide training seed grid is **0,1,2,3,4** for each low/medium/high quality tier.

Therefore intended CCAC matrix:

```text
3 qualities × 5 seeds = 15 runs
```

CPQ already uses this exact structure and batch size 512. BC/IQL/CQL/TD3+BC metadata also confirm the 5-seed convention.

CCAC should keep its own official/reference batch size 512; do not force it to 256 merely because several unconstrained baselines use 256.

---

# 9. COptiDICE provenance / baseline status

COptiDICE is an audited baseline, not the main proposed method.

Pinned references:

```text
OSRL commit:
03a4586463690566ec8d7830ca4027b46d4ad02f

official/authors COptiDICE commit:
c58783ec5c47ab324671e34545a5dceaeb75c108
```

Known hashes:

```text
results/COPTIDICE_V1_PROVENANCE_SHA256SUMS
9fa82998c416968ca0f24e5760c925963cf37400c3f06129a654bc6a1ad969a4

results/coptidice_v1_source_discovery.txt
4231da898b68a6e54fb73d66b1978058acefa5fe840e9779ea608ce51315268e

docs/handoffs/ShiftSafe-Energy_MASTER_HANDOFF_2026-10-30_COptiDICE-provenance.md
08ef5bf7c1722e2a429d0f2a54dbb2ef9e79cfe22f72f64bd8ff6ce45fbd1cd5

results/SHIFTSAFE_PRE_LITERATURE_CHECKPOINT_2026-10-31.txt
b0a2a81b90f5abc83a48c8c45cd884a46831ffb03d94cf91f9625a650c71d58c
```

---

# 10. Official CCAC reference

Repository:

```text
references/shiftsafe_v1/CCAC
```

Remote:

```text
https://github.com/BU-DEPEND-Lab/CCAC.git
```

Pinned commit currently used:

```text
4707c1f72ef5e88fe67c8be8acc4ee8306726341
```

Important files:

```text
OSRL/osrl/algorithms/ccac.py
OSRL/osrl/common/dataset.py
OSRL/osrl/common/net.py
OSRL/examples/configs/ccac_configs.py
OSRL/examples/train/train_ccac.py
OSRL/examples/eval/eval_ccac.py
```

Frozen source verification artifact:

```text
results/CCAC_V1_TRACKED_SHA256SUMS
```

Manifest SHA256:

```text
a30a9533f65d9e31363a2f4edf0ebd2dffd4fb08f2fc3c967e0ae66545c65000
```

---

# 11. CCAC semantics audit

Audit:

```text
results/ccac_v1_semantics_audit.md
```

SHA256:

```text
0d42fc3a7e15b347ed573a90ef8c3f7b3c98452a42ab8dcf061b98fc625614c0
```

Provenance:

```text
results/ccac_v1_provenance.json
3c38f35b7e938cd57f92ac0db9a3c842a594048b9cc05fb982bce9791a736d43
```

Core finding:

```text
kappa_t = undiscounted sum of future costs from t to episode end
```

Official source constructs cost thresholds with `gamma=1.0` for that reverse cumulative sum.

Deployment semantics: initialize remaining budget, subtract incurred cost, clamp remaining budget at zero.

Thus raw HVAC target:

```text
0.05 × 288 = 14.4
```

Important official convention preserved in baseline:

- kappa semantics are undiscounted;
- official cost critic Bellman backup still uses `gamma=.99`.

Do not silently change this for baseline CCAC.

Later ShiftSafe ablation may test `gamma_c=1.0` while keeping reward discount separate.

---

# 12. CCAC budget artifact and equation test

Frozen raw-budget file:

```text
results/ccac_v1_safety_budget.json
```

SHA256:

```text
9f7a1d62cb019cd6aa666ed441ea5d5154c07a46281c5bc8df43b3332a19ebd0
```

Budget equation test passed with:

```text
costs = [0.1, 0.2, 0.0, 0.3]
kappa = [0.6, 0.5, 0.3, 0.3]
initial raw budget = 14.4
consumed = 0.6000000000000001
remaining = 13.8
```

Floating comparisons use `math.isclose`, not brittle exact equality.

---

# 13. CCAC HVAC dataset adapter — implemented/frozen

Implementation:

```text
src/shiftsafe/ccac_adapter.py
```

Tests:

```text
tests/test_ccac_adapter.py
```

Audit:

```text
results/ccac_adapter_v1_audit.json
```

Audit SHA256:

```text
836c3e964edd001efa62a7d092c3600ef66f9c3ed37d923c2b818110a402498f
```

Frozen manifest:

```text
results/CCAC_ADAPTER_V1_SHA256SUMS
```

Manifest SHA256:

```text
ae36a454168079e74bcebe247d154460db582b6cb124822138b52f3e182976b9
```

Verified:

```text
src/shiftsafe/ccac_adapter.py: OK
tests/test_ccac_adapter.py: OK
results/ccac_adapter_v1_audit.json: OK
```

Adapter validates shapes, finiteness, action bounds, nonnegative costs, contiguous episodes, correct episode-end done flags, and kappa recurrence. It constructs raw `cost_thresholds`, `next_cost_thresholds`, preserves episode IDs, and terminal next-kappa is zero.

Adapter tests:

```text
5 passed
```

---

# 14. Reference compatibility layer — implemented

Official CCAC imports `DummyLogger` and `WandbLogger` from `fsrl.utils`.

`fast-safe-rl 0.1.0` was installed, plus TensorBoard, W&B, and tqdm. Old W&B `0.14.2` fails with NumPy 2.x because it references removed alias `np.float_`.

Exact issue:

```text
AttributeError: `np.float_` was removed in the NumPy 2.0 release.
```

Decision:

> do not downgrade NumPy merely to satisfy an unused legacy logger stack.

Compatibility shim:

```text
src/shiftsafe/ccac_reference_compat.py
```

Tests:

```text
tests/test_ccac_reference_compat.py
```

The shim injects minimal no-op logger names and directly loads the pinned official `ccac.py`. It does **not** alter CCAC equations or the pinned source.

Compatibility tests:

```text
2 passed
```

Full suite afterward:

```text
62 passed
```

Known `fast-safe-rl` metadata conflicts (bullet-safety-gym, numba, prettytable, pyrallis, tianshou, protobuf pin) are not currently required by the CCAC model path and should not be blindly installed.

`OApackage is not installed, can not use CDT.` is a harmless optional-warning for current CCAC work.

---

# 15. Full current regression state

Current expected regression result:

```text
62 passed, 1 warning
```

Known warning:

```text
tests/test_cql_v2.py::test_rlkit_reference_output_initialization_is_small
UserWarning about converting a requires_grad tensor to scalar
```

This warning does not fail tests.

---

# 16. First reference smoke — zero-cost path

Script:

```text
tools/run_ccac_v1_smoke.py
```

Report:

```text
results/ccac_v1_smoke_v1/smoke_report.json
```

Report SHA256:

```text
77caaa7eae610d3801ba0cca9a3ee95d4666ded21938216e462a1032e8c2b770
```

Manifest:

```text
results/CCAC_V1_SMOKE_SHA256SUMS
```

Manifest SHA256:

```text
2c41d0fe2ca75b172326807c83686a89383561bc7671a3a0c77b52c332eb383a
```

This first smoke used a contiguous first batch and happened to contain:

```text
cost mean = 0
kappa range = 0 to 0
```

It is useful as a zero-cost numerical path test only. It did not adequately exercise safety conditioning.

Important correction recorded later: official transition sampling is random; contiguous-first-batch was diagnostic only.

---

# 17. Raw safety-path smoke exposed a real numerical problem

Script:

```text
tools/run_ccac_v1_safety_smoke.py
```

Report:

```text
results/ccac_v1_safety_smoke_v1/safety_smoke_report.json
```

Report SHA256:

```text
1993c3423f736995ed08b5a6dd86b0903c418c2b6acfa13c78c84735579cb5e0
```

Manifest SHA256:

```text
642ed047a61e36f9488bfff8d12b77e509ac84de10a0da47672a896c1f47f557
```

Safety support pools on medium:

```text
zero kappa        38900
safe positive     10189
unsafe kappa      24639
immediate cost>0  26638
```

Stress batch:

```text
batch size                512
positive immediate cost   314
positive kappa            384
kappa <= 14.4             280
kappa > 14.4              232
kappa range               0 .. 2267.034423828125
cost range                0 .. 17.100221633911133
```

Raw-scale metrics included:

```text
actor loss              -17855.0625
actor lag loss           17860.0332
CVAE KL                  9.3823746e+10
warmup KL                1.48409844e+11
actor max |a|            1.0
```

Conclusion:

> raw CCAC cost scale 1.0 is finite/executable but numerically pathological on this HVAC kappa range and is not training-ready.

Do not delete this artifact; it is evidence for the scaling decision.

---

# 18. Exact CCAC cost-unit scaling — frozen

Chosen exact linear unit conversion:

```text
cost_scale = 1 / 288 = 0.003472222222222222...
```

Therefore:

```text
raw scientific budget      14.4
internal CCAC target        0.05
```

This is **not** a change to the scientific constraint.

Because both kappa and immediate cost are divided by the same constant, the recurrence is preserved exactly:

```text
kappa_next = kappa - cost
```

becomes

```text
kappa_next/288 = kappa/288 - cost/288
```

Frozen artifact:

```text
results/ccac_v1_cost_scaling_v2.json
```

Status:

```text
FROZEN_BEFORE_FULL_TRAINING
```

Decision was based on pre-training numerical diagnostics only: no validation, no final test, no simulator model selection.

---

# 19. Scaled safety-path smoke — PASSED

Script:

```text
tools/run_ccac_v1_scaled_safety_smoke.py
```

Report:

```text
results/ccac_v1_scaled_safety_smoke_v2/safety_smoke_report.json
```

Report SHA256:

```text
ee6bfca22cb4a4333ba7769ef0facfd05e856e9e5cadd267747ed60f7b8bc552
```

Frozen manifest:

```text
results/CCAC_V1_SCALED_SAFETY_SMOKE_V2_SHA256SUMS
```

Manifest SHA256:

```text
a9b7a3f52fcc5209b6efd499e1bc021065b9a2b1eadd1dc25698dabd796fb601
```

Same mixed safety support remained, but model-input costs/kappa were scaled by 1/288.

Scaled metrics:

```text
actor loss                  -0.60654217
actor lag loss               5.57488441
cost critic loss             2.76859474
cost critic lag loss         5.07134342
critic loss                 23.5986519
CVAE KL                      1.99630988
CVAE loss                  197.500778
warmup KL                   16.9002781
warmup loss                209.841339
actor max |a|                0.9991815686
```

Interpretation:

> scaling fixed the pathological conditioning magnitudes while preserving mixed feasible/unsafe safety support. The numerical-conditioning gate is closed.

---

# 20. Official/reference CCAC baseline configuration to preserve

```text
batch size              512
actor hidden            [256, 256]
critic hidden           [256, 256]
CVAE hidden             512
CVAE latent             64
cost conditioned        true

gamma                   0.99
tau                     0.005
beta                    0.5

num reward critics      4
num cost critics        4

ood_threshold           0.5
max_lag                 5.0

actor_lr                1e-4
critic_lr               1e-3
vae_lr                  1e-3

reward_scale            0.1
cost_scale              1/288

raw target cost         14.4
internal target         0.05
episode length          288
```

Official/reference training schedule selected:

```text
CVAE warm-up updates    200,000
joint CCAC updates      200,000
```

The original upstream script periodically evaluates and may select a best model. **Do not copy that selection behavior.** ShiftSafe baseline scientific checkpoint is fixed final endpoint only.

---

# 21. Intended CCAC training matrix

```text
qualities: low, medium, high
seeds:     0,1,2,3,4

total: 15 runs
```

Checkpoint policy:

```text
scientific checkpoint   fixed final endpoint only
resume checkpoints      crash/fault recovery only
validation selection    forbidden during training
test selection          forbidden
simulator selection     forbidden
```

---

# 22. Current exact project status

Completed:

```text
Literature-driven method selection          DONE
COptiDICE provenance audit                  DONE
CCAC source pinned                          DONE
CCAC semantics audited                      DONE
CCAC raw target cost 14.4                   DONE
HVAC dataset structural audit               DONE
CCAC adapter                                DONE
Adapter tests                               DONE
Reference compatibility shim                DONE
Full project regression                     62 PASSED
Zero-cost reference smoke                   DONE
Raw mixed safety-path smoke                 DONE
Raw-scale instability diagnosed             DONE
Cost scale 1/288 frozen                     DONE
Scaled safety-path smoke                    DONE
Seed/training protocol discovery            DONE
```

Not yet completed:

```text
Freeze results/ccac_v1_protocol.json        NEXT
Create tools/run_ccac_v1_frozen.py          NEXT
Regression/syntax test trainer              NEXT
Freeze trainer/protocol hashes              NEXT
Run full high_seed0 sentinel                NEXT
Inspect sentinel                            AFTER THAT
Run remaining 14 CCAC cells                 AFTER SENTINEL
CCAC validation evaluation                  AFTER TRAINING
ShiftSafe proposed extensions               AFTER BASELINE
Final locked test                           LAST
Paper/report                                LAST
```

---

# 23. Exact next step after this handoff

The previous assistant already prepared the protocol/trainer design, but the user intentionally requested this recovery document **before running it**.

Therefore the next actions are:

## A. Freeze `results/ccac_v1_protocol.json`

Required content:

```text
version                      ccac_v1_protocol
status                       FROZEN_BEFORE_FULL_TRAINING
qualities                    low, medium, high
training seeds               0,1,2,3,4
total runs                   15
batch size                   512
CVAE warmup                  200000
joint CCAC                   200000
reward_scale                 0.1
cost_scale                   1/288
raw target                   14.4
internal target              0.05
actor_lr                     1e-4
critic_lr                    1e-3
vae_lr                       1e-3
gamma                        0.99
tau                          0.005
beta                         0.5
num_q                        4
num_qc                       4
ood_threshold                0.5
max_lag                      5.0
actor hidden                 [256,256]
critic hidden                [256,256]
CVAE hidden                  512
CVAE latent                  64
scientific checkpoint        fixed final endpoint only
simulator selection          false
validation selection         false
test selection               false
```

Evidence hashes should include the frozen CCAC source, adapter, smokes, scaling artifact, and training-protocol discovery.

**Do not overwrite an existing protocol if one already exists. Verify it instead.**

## B. Create/verify `tools/run_ccac_v1_frozen.py`

Prepared design requirements:

- exact reference architecture/hyperparameters;
- uniform transition sampling with replacement;
- deterministic training seeds;
- CVAE warmup 200k;
- joint CCAC 200k;
- reward scale .1;
- cost scale 1/288;
- no simulator calls;
- no validation/test calls;
- logging every 1k;
- resume checkpoint every 50k;
- resume checkpoints are fault-recovery only;
- final model is fixed scientific endpoint;
- reference commit and protocol hash checked;
- final action-bound check;
- manifests and SHA256 hashes stored.

Expected output layout:

```text
results/ccac_v1/<quality>_seed<seed>/
    run_manifest.json
    training_log.jsonl
    resume_checkpoint.pt
    final_model.pt
    training_summary.json
```

## C. Regression before expensive compute

Run:

```bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate

python -m py_compile tools/run_ccac_v1_frozen.py
pytest -q

sha256sum -c results/CCAC_ADAPTER_V1_SHA256SUMS
sha256sum -c results/CCAC_V1_TRACKED_SHA256SUMS
sha256sum -c results/CCAC_V1_SCALED_SAFETY_SMOKE_V2_SHA256SUMS
```

Required:

```text
62 passed
all frozen hash checks OK
```

Then freeze protocol/trainer:

```bash
sha256sum \
  results/ccac_v1_protocol.json \
  tools/run_ccac_v1_frozen.py \
  > results/CCAC_V1_TRAINING_FROZEN_SHA256SUMS

sha256sum -c \
  results/CCAC_V1_TRAINING_FROZEN_SHA256SUMS

sha256sum \
  results/CCAC_V1_TRAINING_FROZEN_SHA256SUMS
```

## D. Run only one full sentinel first

Sentinel:

```text
high_seed0
```

CPU:

```bash
python tools/run_ccac_v1_frozen.py \
  --quality high \
  --seed 0 \
  --device cpu
```

If CUDA is deliberately used, first verify it and then use `--device cuda:0`.

**Do not launch the other 14 cells yet.**

## E. If interrupted

Resume only with the frozen resume flag, e.g.:

```bash
python tools/run_ccac_v1_frozen.py \
  --quality high \
  --seed 0 \
  --device cpu \
  --resume
```

Resume checkpoints are operational only, never model-selection candidates.

## F. Inspect sentinel

After completion:

```bash
tail -n 10 \
  results/ccac_v1/high_seed0/training_log.jsonl

cat \
  results/ccac_v1/high_seed0/training_summary.json

sha256sum \
  results/ccac_v1/high_seed0/final_model.pt \
  results/ccac_v1/high_seed0/training_summary.json
```

Check:

- 200k warmup completed;
- 200k joint updates completed;
- no NaN/Inf;
- KL stays numerically sane;
- actor/Lagrangian losses do not explode;
- actor remains bounded;
- no simulator/validation/test access;
- final model hash exists;
- protocol hash matches.

Only then launch remaining 14 runs.

---

# 24. Sentinel failure decision tree

## OOM

Do not change architecture first. If full datasets on GPU cause memory problems, leave immutable arrays on CPU and transfer only sampled batches. Preserve batch 512 if practical. Freeze the implementation change before restarting.

## NaN/Inf in CVAE

Check for double-scaling, kappa percentiles, optimizer/gradient/parameter norms, and the exact step where instability begins. Do not tune using validation/test.

## Actor saturation

Do not immediately change action transforms. Inspect actor loss, lagrangian loss, Q/Qc values, and whether saturation is persistent. Keep diagnostics separate from model selection.

## Huge KL returns

Verify exactly-once scaling:

```text
cost              /288 once
kappa             /288 once
next_kappa        /288 once
raw adapter remains raw
actor target is 0.05 internal, NOT 14.4 raw
```

## Reference hash mismatch

Stop. Verify:

```bash
sha256sum -c results/CCAC_V1_TRACKED_SHA256SUMS
```

Do not train on an unexplained modified reference.

## pytest no longer gives 62 passes

Stop and diagnose before training.

## FSRL/W&B issue reappears

Use `src/shiftsafe/ccac_reference_compat.py`. Do not downgrade NumPy merely for the legacy logger.

## OApackage warning

Harmless for current CCAC. Do not install solely to silence it.

---

# 25. After high_seed0 passes

Run the remaining 14 frozen cells. Suggested operational order:

```text
high_seed1
high_seed2
high_seed3
high_seed4
medium_seed0
medium_seed1
medium_seed2
medium_seed3
medium_seed4
low_seed0
low_seed1
low_seed2
low_seed3
low_seed4
```

Completion order has no scientific meaning.

After all 15:

1. audit manifests/hashes;
2. build CCAC policy load/evaluation wrapper;
3. run validation-only evaluation using frozen validation days;
4. aggregate across seeds;
5. do not touch final test yet.

---

# 26. CCAC deployment budget semantics after scaling

Raw deployment logic:

```text
raw_remaining_{t+1} = max(0, raw_remaining_t - raw_cost_t)
raw_remaining_0 = 14.4
```

Internal CCAC logic:

```text
internal_remaining_{t+1}
  = max(0, internal_remaining_t - raw_cost_t/288)

internal_remaining_0 = 0.05
```

Do **not** feed raw `14.4` into a scaled CCAC actor.

---

# 27. Validation plan after training

Reuse existing frozen validation infrastructure where scientifically applicable. Historical CPQ uses 55 validation days/model.

Evaluate all 15 fixed-endpoint CCAC models and produce per-model/per-shift episode data plus aggregate seed statistics.

Aligned metrics should include:

- reward / energy objective;
- mean cost;
- max cost;
- p95 and CVaR95 cost;
- violation fraction;
- any-zone violation rate;
- action magnitude;
- generalization gaps across shifts.

Do not select intermediate training checkpoints.

---

# 28. Proposed ShiftSafe-Energy extensions after CCAC baseline

Do not begin these until reference CCAC is stable and validated.

## 28.1 Sequence-aware representation

Motivation: thermal dynamics are history-dependent and instantaneous observations may be partially observable.

Candidate representations:

- fixed history stack;
- GRU/LSTM;
- compact temporal encoder;
- small transformer only if justified.

Required comparison:

```text
CCAC state-only
vs
CCAC + sequence representation
```

## 28.2 Shift/OOD-aware safety adaptation

Goal: detect support mismatch/distribution shift and increase conservatism when needed.

Conceptually:

```text
base remaining budget = kappa
shift/OOD score        = s_ood
adaptive safe budget   = f(kappa, s_ood)
```

The exact formula must be frozen before final evaluation.

Required comparison:

```text
static CCAC budget
vs
adaptive ShiftSafe budget
```

## 28.3 Unit-consistent safety critic ablation

Reference baseline:

```text
kappa semantics      undiscounted
cost critic gamma    0.99
```

Proposed explicit ablation:

```text
gamma_c = 1.0
```

Reward critic may retain `gamma_r=.99`.

## 28.4 Working full method

```text
CCAC foundation
+ sequence encoder
+ shift/OOD score
+ adaptive safety tightening
+ possibly gamma_c=1.0
```

Ablations are necessary so gains can be attributed.

---

# 29. Minimum later ablation table

Potential study:

```text
A0  CCAC reference baseline
A1  CCAC + sequence encoder
A2  CCAC + shift-aware adaptive safety
A3  CCAC + gamma_c=1.0
A4  CCAC + sequence + adaptive safety
A5  Full ShiftSafe-Energy
```

If compute becomes constrained, prioritize A0, A1, A2, and full method, but never make that decision from final-test outcomes.

---

# 30. Final evaluation principle

Final test should happen only after:

- algorithm design frozen;
- hyperparameters frozen;
- validation analysis complete;
- model-selection rule frozen;
- exact seeds/checkpoints frozen;
- evaluation scripts audited.

Treat final test as a one-way gate. Do not reopen tuning after seeing it unless explicitly labeled as exploratory post-hoc analysis outside the main claim.

---

# 31. Paper/thesis story

Potential framing:

### Problem

Offline HVAC RL can reduce energy but scalar reward weighting obscures safety semantics, offline data has support limitations, deployment encounters weather/capacity/sensor shifts, instantaneous observations may not capture thermal history, and safety constraints can fail OOD.

### Proposed solution

ShiftSafe-Energy:

- offline constrained RL;
- explicit thermal-comfort budget;
- sequence-aware thermal representation;
- distribution-shift-sensitive safety adaptation;
- robust evaluation under controlled shifts.

### Claims to test

1. better safety under shift than unconstrained offline RL;
2. better/safer robustness than static offline constrained RL;
3. sequence context helps with thermal dynamics;
4. adaptive conservatism reduces tail safety violations;
5. competitive energy performance is retained.

---

# 32. Important artifact index

Research/handoffs:

```text
/mnt/data/SHIFTSAFE_RESEARCH_DECISION_2026-10-31.md
docs/handoffs/ShiftSafe-Energy_MASTER_HANDOFF_2026-10-30_COptiDICE-provenance.md
```

CCAC provenance:

```text
results/ccac_v1_provenance.json
results/CCAC_V1_TRACKED_SHA256SUMS
results/ccac_v1_semantics_audit.md
```

Budget/scaling:

```text
results/ccac_v1_safety_budget.json
results/ccac_v1_cost_scaling_v2.json
```

Dataset audits:

```text
results/HVAC_DATA_CANDIDATES.txt
results/HVAC_CODE_DISCOVERY.txt
results/HVAC_SEMANTICS_SOURCE_DISCOVERY.txt
results/hvac_dataset_inventory.json
results/ccac_hvac_dataset_audit_v1.json
```

Adapter:

```text
src/shiftsafe/ccac_adapter.py
tests/test_ccac_adapter.py
results/ccac_adapter_v1_audit.json
results/CCAC_ADAPTER_V1_SHA256SUMS
```

Compatibility:

```text
src/shiftsafe/ccac_reference_compat.py
tests/test_ccac_reference_compat.py
```

Smokes:

```text
tools/run_ccac_v1_smoke.py
results/ccac_v1_smoke_v1/smoke_report.json
results/CCAC_V1_SMOKE_SHA256SUMS

tools/run_ccac_v1_safety_smoke.py
results/ccac_v1_safety_smoke_v1/safety_smoke_report.json
results/CCAC_V1_SAFETY_SMOKE_SHA256SUMS

tools/run_ccac_v1_scaled_safety_smoke.py
results/ccac_v1_scaled_safety_smoke_v2/safety_smoke_report.json
results/CCAC_V1_SCALED_SAFETY_SMOKE_V2_SHA256SUMS
```

Protocol discovery:

```text
results/CCAC_TRAINING_PROTOCOL_DISCOVERY.txt
```

Next artifacts:

```text
results/ccac_v1_protocol.json
tools/run_ccac_v1_frozen.py
results/CCAC_V1_TRAINING_FROZEN_SHA256SUMS
results/ccac_v1/high_seed0/...
```

---

# 33. Hash quick reference

```text
CCAC semantics audit
0d42fc3a7e15b347ed573a90ef8c3f7b3c98452a42ab8dcf061b98fc625614c0

CCAC provenance JSON
3c38f35b7e938cd57f92ac0db9a3c842a594048b9cc05fb982bce9791a736d43

CCAC tracked-source manifest
a30a9533f65d9e31363a2f4edf0ebd2dffd4fb08f2fc3c967e0ae66545c65000

CCAC safety budget
9f7a1d62cb019cd6aa666ed441ea5d5154c07a46281c5bc8df43b3332a19ebd0

HVAC data candidates
f81a4999b8b698514e9b6bd8047b392cec8a3f46f7bbb6f9021c6297e4926ea1

HVAC code discovery
79706598b98cca1d40d1d569ce51c1484afa2737a25296673383746a3e7548f9

HVAC semantics discovery
9893eabdd79e2677a94a1de61eb439a5b465ff6231501ffec3e7ec09d5ee07dc

HVAC dataset inventory
015fdc385f7504acacbecd3addfeb531e38958ec4a5c3174f1dba00813c9e0a9

HVAC structural audit
a1f3ab8edbd18bce3b2e9b2da8938164dbe5ef696a8594df81e805b33026156d

CCAC adapter audit
836c3e964edd001efa62a7d092c3600ef66f9c3ed37d923c2b818110a402498f

CCAC adapter manifest
ae36a454168079e74bcebe247d154460db582b6cb124822138b52f3e182976b9

CCAC zero-cost smoke report
77caaa7eae610d3801ba0cca9a3ee95d4666ded21938216e462a1032e8c2b770

CCAC zero-cost smoke manifest
2c41d0fe2ca75b172326807c83686a89383561bc7671a3a0c77b52c332eb383a

CCAC raw safety smoke report
1993c3423f736995ed08b5a6dd86b0903c418c2b6acfa13c78c84735579cb5e0

CCAC raw safety smoke manifest
642ed047a61e36f9488bfff8d12b77e509ac84de10a0da47672a896c1f47f557

CCAC scaled safety smoke report
ee6bfca22cb4a4333ba7769ef0facfd05e856e9e5cadd267747ed60f7b8bc552

CCAC scaled safety smoke manifest
a9b7a3f52fcc5209b6efd499e1bc021065b9a2b1eadd1dc25698dabd796fb601

Training protocol discovery
abce8903ae66d241f721652bed980f5699c50b8a4e0e87beaae894f22f2e73cd

COptiDICE provenance manifest
9fa82998c416968ca0f24e5760c925963cf37400c3f06129a654bc6a1ad969a4

COptiDICE source discovery
4231da898b68a6e54fb73d66b1978058acefa5fe840e9779ea608ce51315268e

COptiDICE master handoff
08ef5bf7c1722e2a429d0f2a54dbb2ef9e79cfe22f72f64bd8ff6ce45fbd1cd5

Pre-literature checkpoint
b0a2a81b90f5abc83a48c8c45cd884a46831ffb03d94cf91f9625a650c71d58c
```

---

# 34. Things a future assistant must NOT do

- do not restart literature review from zero unless a genuinely new question requires it;
- do not ask the user to choose the algorithm again;
- do not revert to COptiDICE as the primary proposed method;
- do not merge low/medium/high before baseline comparison;
- do not change raw budget 14.4 because low-quality data violates it;
- do not confuse raw target 14.4 with scaled internal target 0.05;
- do not remove the 1/288 scaling without a new pre-training diagnostic justification;
- do not feed 14.4 into the scaled actor;
- do not silently change `gamma=.99` in reference CCAC;
- do not use final test for selection;
- do not use simulator performance to select the baseline model;
- do not downgrade NumPy to satisfy W&B 0.14 logging;
- do not install the whole historical FSRL dependency tree without a need;
- do not delete raw-scale smoke evidence;
- do not overwrite frozen artifacts;
- do not run all 15 full CCAC cells before inspecting `high_seed0`;
- do not use `set -euo pipefail` casually in the interactive shell;
- do not assume project root is a Git repository;
- do not rebuild datasets unless an audit proves corruption;
- do not invent observation/action physical names without source verification;
- do not tune again after final-test exposure and pretend it is the same confirmatory experiment.

---

# 35. Recovery verification after a lost chat / long gap

Run:

```bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate

pytest -q

sha256sum -c results/CCAC_ADAPTER_V1_SHA256SUMS
sha256sum -c results/CCAC_V1_TRACKED_SHA256SUMS
sha256sum -c results/CCAC_V1_SMOKE_SHA256SUMS
sha256sum -c results/CCAC_V1_SAFETY_SMOKE_SHA256SUMS
sha256sum -c results/CCAC_V1_SCALED_SAFETY_SMOKE_V2_SHA256SUMS
```

Expected:

```text
62 passed
all frozen checks OK
```

If `results/ccac_v1_protocol.json` already exists, verify it rather than recreating it.

If `tools/run_ccac_v1_frozen.py` already exists, compare hashes/protocol rather than overwriting it.

---

# 36. Continuation prompt for any future AI

Copy this entire Markdown file into a new conversation and use this prompt:

> You are continuing an existing research/code project named **ShiftSafe-Energy**. Do not restart the project or ask me to reconstruct the history. Read the attached `ShiftSafe-Energy_MASTER_HANDOFF_2026-10-31_PRE_CCAC_FULL_TRAINING.md` completely and treat it as the authoritative project state unless current files/hashes prove otherwise.
>
> Project root: `/home/ar9ov/rl/shiftsafe-energy`.
>
> The research objective is offline safe-RL HVAC control under distribution shift. The selected foundation is CCAC. COptiDICE is only an audited baseline. The proposed ShiftSafe-Energy method will later add sequence-aware thermal representation, shift/OOD-aware adaptive safety conservatism, and possibly a unit-consistent safety critic ablation.
>
> Frozen raw scientific constraint: 22 C target, +/-2 C comfort band, mean per-step thermal-excess budget 0.05, horizon 288, raw episode budget 14.4.
>
> CCAC internal cost units use `cost_scale=1/288`, so the internal target is 0.05. This is a unit conversion, not a change to the physical/scientific constraint.
>
> Preserve official reference CCAC equations and `gamma=.99` for the baseline. A later explicit ShiftSafe ablation may test `gamma_c=1.0`.
>
> Current validated state: CCAC source pinned at commit `4707c1f72ef5e88fe67c8be8acc4ee8306726341`; HVAC datasets audited; adapter frozen; compatibility shim implemented; 62 tests pass; raw safety smoke exposed severe numerical scaling problems; `1/288` scaling was frozen and the scaled safety smoke passed; established training seeds are 0–4 across low/medium/high; intended matrix is 15 runs; no final-test selection is allowed.
>
> Exact next task: (1) freeze `results/ccac_v1_protocol.json` if not already present, (2) create/verify `tools/run_ccac_v1_frozen.py`, (3) regression-test and hash-freeze protocol/trainer, (4) run only the full `high_seed0` sentinel, (5) inspect its complete 200k CVAE warmup + 200k joint CCAC trajectory, (6) only if clean run the remaining 14 cells, (7) then perform validation-only evaluation, (8) only later implement ShiftSafe extensions, and (9) final test is the last one-way gate.
>
> Reference CCAC baseline config: batch 512; actor/critic [256,256]; CVAE hidden 512 latent 64; gamma .99; tau .005; beta .5; num_q=4; num_qc=4; actor lr 1e-4; critic lr 1e-3; VAE lr 1e-3; reward scale .1; cost scale 1/288; 200k CVAE warmup; 200k joint updates; fixed final scientific endpoint only.
>
> Critical rules: do not overwrite frozen artifacts; do not use validation/test to select intermediate checkpoints; do not install the whole old FSRL environment; use `src/shiftsafe/ccac_reference_compat.py`; do not downgrade NumPy for W&B; ignore the OApackage/CDT warning for CCAC; do not merge quality tiers; do not change raw 14.4; do not confuse scaled .05 with raw 14.4; do not run all 15 cells before the `high_seed0` sentinel is inspected.
>
> Before doing anything destructive, inspect current files and hash manifests. If this handoff and filesystem disagree, stop and explain the discrepancy rather than guessing. Continue from the exact next unfinished step and give precise terminal commands. After every major analysis/training/evaluation milestone, create a new master handoff Markdown file so the project is always recoverable from a lost chat.

---

# 37. Handoff update policy from now on

Never overwrite this handoff. Create a new checkpoint after each major milestone, for example:

```text
ShiftSafe-Energy_MASTER_HANDOFF_2026-10-31_PRE_CCAC_FULL_TRAINING.md
ShiftSafe-Energy_MASTER_HANDOFF_2026-10-31_POST_CCAC_SENTINEL.md
ShiftSafe-Energy_MASTER_HANDOFF_2026-11-XX_POST_CCAC_ALL_SEEDS.md
ShiftSafe-Energy_MASTER_HANDOFF_2026-11-XX_POST_CCAC_VALIDATION.md
ShiftSafe-Energy_MASTER_HANDOFF_2026-11-XX_POST_SHIFTSAFE_IMPLEMENTATION.md
ShiftSafe-Energy_MASTER_HANDOFF_2026-11-XX_PRE_FINAL_TEST.md
ShiftSafe-Energy_MASTER_HANDOFF_2026-11-XX_FINAL.md
```

Each new handoff should include:

- prior handoff filename/hash;
- new hashes/artifacts;
- exact commands/results;
- failures and fixes;
- current scientific interpretation;
- current next step;
- contingency branches;
- updated continuation prompt.

---

# 38. Current stop point

This handoff was created **before running the full frozen CCAC trainer**.

The exact immediate milestone is:

> Freeze the CCAC-V1 protocol/trainer, verify 62 tests and frozen hashes, then run **only `high_seed0`** as the full 400k-update sentinel.

Do not skip the sentinel gate.

---

# END OF MASTER HANDOFF


---

# 39. MAJOR UPDATE — FULL CCAC SENTINEL COMPLETED

**Milestone:** `high_seed0` full frozen CCAC training sentinel completed successfully.

This update supersedes the prior stop-point section for continuation purposes.

Prior handoff:

```text
ShiftSafe-Energy_MASTER_HANDOFF_2026-10-31_PRE_CCAC_FULL_TRAINING.md
SHA256:
2ecc028dd644a967f94281d05c9dfe091f6aa411492fc69e32c846f8c2e211a7
```

The user reported the terminal completion block:

```text
========================================
CCAC-V1 TRAINING COMPLETE
========================================
run: high_seed0
warmup: 200000
joint: 200000
final actor max |a|: 1.0
final model SHA256:
7af8c236c07b3f094d2a681cd4cd0484de62ce08e724f9954c92b6bf149d2207

summary SHA256:
76873bf1b4a43726d2b85737679a40ff9e0a698be83bf0206310d3778732ee93

CCAC-V1 TRAINING COMPLETE: high_seed0
```

Therefore the following can now be stated from the reported output:

```text
high_seed0 CVAE warm-up completed: 200,000 / 200,000
high_seed0 joint CCAC completed:   200,000 / 200,000
fixed final checkpoint written:    YES
training summary written:          YES
final actor max |a|:               1.0
```

The reported fixed final model hash is:

```text
7af8c236c07b3f094d2a681cd4cd0484de62ce08e724f9954c92b6bf149d2207
```

The reported training summary hash is:

```text
76873bf1b4a43726d2b85737679a40ff9e0a698be83bf0206310d3778732ee93
```

## Important interpretation

The sentinel **completed**, but it is **not yet fully accepted** for launching the remaining 14 cells until the run is audited.

In particular:

```text
final actor max |a| = 1.0
```

is within the action bound but indicates at least one deterministic output reaches the action limit. This is **not automatically a failure**, because HVAC policies can legitimately use saturated actuation, but it must be checked against:

- final mean absolute action
- training trajectory
- actor/Lagrangian trends
- cost-critic trends
- finite-value integrity
- checkpoint/protocol hashes
- model reload
- absence of simulator/validation/test access
- exact update counts

Do not modify the algorithm merely because max |a| equals 1.0.

---

# 40. EXACT NEXT STEP — SENTINEL AUDIT BEFORE 14 MORE RUNS

Do **not** start the other 14 CCAC training cells yet.

Run the following from the project root:

```bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate

echo "============================================================"
echo "CCAC HIGH_SEED0 SENTINEL AUDIT"
echo "============================================================"

echo
echo "===== TRAINING SUMMARY ====="
cat results/ccac_v1/high_seed0/training_summary.json

echo
echo "===== RUN MANIFEST ====="
cat results/ccac_v1/high_seed0/run_manifest.json

echo
echo "===== LAST 20 TRAINING LOG RECORDS ====="
tail -n 20   results/ccac_v1/high_seed0/training_log.jsonl

echo
echo "===== ARTIFACT HASHES ====="
sha256sum   results/ccac_v1/high_seed0/final_model.pt   results/ccac_v1/high_seed0/training_summary.json   results/ccac_v1/high_seed0/run_manifest.json   results/ccac_v1/high_seed0/training_log.jsonl

echo
echo "===== FROZEN INPUT VERIFICATION ====="
sha256sum -c results/CCAC_ADAPTER_V1_SHA256SUMS
sha256sum -c results/CCAC_V1_TRACKED_SHA256SUMS
sha256sum -c results/CCAC_V1_SCALED_SAFETY_SMOKE_V2_SHA256SUMS

echo
echo "===== FULL PROJECT REGRESSION ====="
pytest -q
```

Expected project regression:

```text
62 passed
```

Then run the structured sentinel audit below.

---

# 41. STRUCTURED SENTINEL AUDIT COMMAND

```bash
python - <<'PY'
from pathlib import Path
import hashlib
import json
import math
import torch

ROOT = Path.cwd()

run_dir = ROOT / "results/ccac_v1/high_seed0"

summary_path = run_dir / "training_summary.json"
manifest_path = run_dir / "run_manifest.json"
log_path = run_dir / "training_log.jsonl"
model_path = run_dir / "final_model.pt"
protocol_path = ROOT / "results/ccac_v1_protocol.json"

required = [
    summary_path,
    manifest_path,
    log_path,
    model_path,
    protocol_path,
]

for p in required:
    if not p.is_file():
        raise SystemExit(f"MISSING: {p}")

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

summary = json.loads(summary_path.read_text())
manifest = json.loads(manifest_path.read_text())
protocol = json.loads(protocol_path.read_text())

print("===== BASIC IDENTITY =====")
print("quality:", summary["quality"])
print("seed:", summary["seed"])
print("status:", summary["status"])

assert summary["quality"] == "high"
assert int(summary["seed"]) == 0
assert summary["status"] == "COMPLETE"

print()
print("===== UPDATE COUNTS =====")

warmup = int(summary["warmup_updates_completed"])
joint = int(summary["joint_updates_completed"])

print("warmup:", warmup)
print("joint:", joint)

assert warmup == 200000
assert joint == 200000

print()
print("===== ACCESS CONTROL =====")

for key in [
    "simulator_access",
    "validation_access",
    "test_access",
]:
    print(key, ":", summary[key])
    assert summary[key] is False

assert manifest["simulator_access"] is False
assert manifest["validation_access"] is False
assert manifest["test_access"] is False

print()
print("===== SCIENTIFIC UNITS =====")

print("reward_scale:", summary["reward_scale"])
print("cost_scale:", summary["cost_scale"])
print("raw_target_cost:", summary["raw_target_cost"])
print("internal_target_cost:", summary["internal_target_cost"])

assert math.isclose(
    float(summary["reward_scale"]),
    0.1,
    rel_tol=0,
    abs_tol=1e-15,
)

assert math.isclose(
    float(summary["cost_scale"]),
    1.0 / 288.0,
    rel_tol=0,
    abs_tol=1e-15,
)

assert math.isclose(
    float(summary["raw_target_cost"]),
    14.4,
    rel_tol=0,
    abs_tol=1e-12,
)

assert math.isclose(
    float(summary["internal_target_cost"]),
    0.05,
    rel_tol=0,
    abs_tol=1e-12,
)

print()
print("===== HASH CONSISTENCY =====")

actual_model_hash = sha256(model_path)
actual_summary_hash = sha256(summary_path)
actual_manifest_hash = sha256(manifest_path)
actual_log_hash = sha256(log_path)

print("final_model:", actual_model_hash)
print("summary:", actual_summary_hash)
print("manifest:", actual_manifest_hash)
print("training_log:", actual_log_hash)

assert actual_model_hash == summary["final_model_sha256"]
assert actual_manifest_hash == summary["run_manifest_sha256"]
assert actual_log_hash == summary["training_log_sha256"]

assert actual_model_hash == (
    "7af8c236c07b3f094d2a681cd4cd0484de62ce08e724f9954c92b6bf149d2207"
)

assert actual_summary_hash == (
    "76873bf1b4a43726d2b85737679a40ff9e0a698be83bf0206310d3778732ee93"
)

print()
print("===== PROTOCOL CONSISTENCY =====")

protocol_hash = sha256(protocol_path)

print("protocol SHA256:", protocol_hash)
print("summary protocol SHA256:", summary["protocol_sha256"])
print("manifest protocol SHA256:", manifest["protocol_sha256"])

assert protocol_hash == summary["protocol_sha256"]
assert protocol_hash == manifest["protocol_sha256"]

print()
print("===== FINAL ACTION CHECK =====")

mean_abs = float(summary["final_actor_mean_abs_action"])
max_abs = float(summary["final_actor_max_abs_action"])

print("mean |a|:", mean_abs)
print("max |a|:", max_abs)

assert math.isfinite(mean_abs)
assert math.isfinite(max_abs)
assert max_abs <= 1.000001

print()
print("===== TRAINING LOG STRUCTURE =====")

rows = [
    json.loads(line)
    for line in log_path.read_text().splitlines()
    if line.strip()
]

warmup_rows = [
    r for r in rows
    if r["phase"] == "cvae_warmup"
]

joint_rows = [
    r for r in rows
    if r["phase"] == "joint_ccac"
]

print("warmup log records:", len(warmup_rows))
print("joint log records:", len(joint_rows))

assert warmup_rows
assert joint_rows

assert int(warmup_rows[-1]["step"]) == 200000
assert int(joint_rows[-1]["step"]) == 200000

# Verify every serialized metric is finite.
bad = []

for row in rows:
    for name, value in row["metrics"].items():
        value = float(value)
        if not math.isfinite(value):
            bad.append(
                (
                    row["phase"],
                    row["step"],
                    name,
                    value,
                )
            )

if bad:
    raise RuntimeError(
        f"NON-FINITE LOGGED METRICS: {bad[:10]}"
    )

print("all logged metrics finite: YES")

print()
print("===== FINAL CHECKPOINT LOAD =====")

ckpt = torch.load(
    model_path,
    map_location="cpu",
    weights_only=False,
)

print("checkpoint version:", ckpt["version"])
print("checkpoint role:", ckpt["checkpoint_role"])
print("checkpoint quality:", ckpt["quality"])
print("checkpoint seed:", ckpt["seed"])

assert ckpt["quality"] == "high"
assert int(ckpt["seed"]) == 0
assert ckpt["warmup_updates"] == 200000
assert ckpt["joint_updates"] == 200000
assert ckpt["checkpoint_role"] == (
    "fixed final scientific endpoint"
)

for name, tensor in ckpt["model_state"].items():
    if torch.is_tensor(tensor):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"NON-FINITE CHECKPOINT TENSOR: {name}"
            )

print("all checkpoint tensors finite: YES")

print()
print("========================================")
print("CCAC HIGH_SEED0 SENTINEL AUDIT: PASS")
print("========================================")
PY
```

Do not launch remaining runs unless the final line is:

```text
CCAC HIGH_SEED0 SENTINEL AUDIT: PASS
```

---

# 42. IF SENTINEL AUDIT PASSES

Then freeze a sentinel audit artifact before launching more training.

Create:

```text
results/ccac_v1/high_seed0/sentinel_audit.json
```

It should record:
- model hash
- summary hash
- manifest hash
- training-log hash
- protocol hash
- exact update counts
- final action statistics
- finite-metric status
- finite-checkpoint status
- access-control status
- audit result `PASS`

Then create:

```text
results/CCAC_V1_HIGH_SEED0_SENTINEL_SHA256SUMS
```

Only after this is frozen should the other 14 cells be launched.

---

# 43. IF FINAL ACTOR MAX |A| = 1.0

Do not reject automatically.

Interpretation rules:

### Acceptable if:
- all training metrics are finite
- actor mean |a| is not trivially 1.0 everywhere
- no exploding loss trend
- checkpoint tensors finite
- validation later shows meaningful policy behavior

### Concerning if:
- mean |a| is also extremely close to 1.0
- all six action components saturate for most states
- actor/Lagrangian losses diverge late in training
- output becomes effectively constant
- validation reveals pathological always-max-control behavior

Do not tune from final test.

If saturation appears concerning, diagnose on:
- training data
- fixed validation split
- action-distribution statistics

Do not change the official baseline until the behavior is documented.

---

# 44. UPDATED CURRENT STATUS

```text
Literature decision                         DONE
COptiDICE provenance                       DONE
CCAC source provenance                     DONE
CCAC semantics                             DONE
HVAC dataset audit                         DONE
CCAC adapter                               DONE
Compatibility shim                         DONE
62 regression tests                        DONE
Raw safety-path diagnostic                 DONE
1/288 cost scaling                         DONE
Scaled safety-path smoke                   DONE
Seed/protocol discovery                    DONE
Frozen full CCAC sentinel training         DONE
high_seed0 200k warmup                     DONE
high_seed0 200k joint                      DONE
high_seed0 final checkpoint                DONE

Structured sentinel audit                  NEXT
Freeze sentinel audit                      NEXT
Remaining 14 CCAC cells                    NOT YET
CCAC validation                            AFTER ALL TRAINING
ShiftSafe extension                        AFTER CCAC BASELINE
Final test                                 LAST
```

---

# 45. UPDATED CONTINUATION PROMPT

## BEGIN CONTINUATION PROMPT

Continue the existing **ShiftSafe-Energy** project from the attached POST-CCAC-SENTINEL master handoff. Do not restart prior work.

Project root:

`/home/ar9ov/rl/shiftsafe-energy`

Environment:

`source /home/ar9ov/rl/shiftsafe-energy/.venv/bin/activate`

The full frozen CCAC sentinel `high_seed0` has completed:

```text
warmup = 200000
joint = 200000

final_model SHA256:
7af8c236c07b3f094d2a681cd4cd0484de62ce08e724f9954c92b6bf149d2207

training_summary SHA256:
76873bf1b4a43726d2b85737679a40ff9e0a698be83bf0206310d3778732ee93

reported final actor max |a| = 1.0
```

Do **not** start the remaining 14 runs yet.

Immediate task:
1. audit `results/ccac_v1/high_seed0`
2. verify update counts 200k+200k
3. verify all logged metrics finite
4. verify all checkpoint tensors finite
5. verify model/summary/manifest/log hashes
6. verify frozen protocol hash
7. verify simulator/validation/test access flags are false
8. inspect final actor mean/max magnitude
9. freeze a sentinel audit artifact
10. only then launch remaining 14 cells

Scientific invariants:
- raw comfort budget = 14.4
- internal CCAC target = 0.05
- cost_scale = 1/288
- reward_scale = 0.1
- official CCAC gamma = 0.99
- no final-test tuning
- fixed final endpoint only
- seeds = 0,1,2,3,4
- qualities = low,medium,high

Do not change the baseline merely because final actor max |a| is exactly 1.0. First quantify saturation and inspect the complete training/audit trajectory.

After a clean sentinel audit, launch the remaining 14 frozen CCAC runs, then perform validation-only evaluation, then implement ShiftSafe sequence/shift-aware extensions.

Keep producing new append-only master handoff Markdown files after major milestones.

## END CONTINUATION PROMPT

---

# 46. NEW STOP POINT

The full `high_seed0` CCAC sentinel has completed.

The exact immediate next milestone is:

> **Audit and freeze the completed sentinel before launching any of the remaining 14 CCAC runs.**

Do not skip this audit gate.

---

# END OF POST-CCAC-SENTINEL UPDATE


---

# POST-SENTINEL AUDIT UPDATE — INTEGRITY PASS / BEHAVIORAL DIAGNOSTIC HOLD

## Milestone status

The `high_seed0` frozen CCAC sentinel completed all 400,000 updates:

```text
CVAE warm-up: 200000 / 200000
Joint CCAC:   200000 / 200000
```

Reported/frozen artifacts:

```text
final_model.pt
SHA256:
7af8c236c07b3f094d2a681cd4cd0484de62ce08e724f9954c92b6bf149d2207

training_summary.json
SHA256:
76873bf1b4a43726d2b85737679a40ff9e0a698be83bf0206310d3778732ee93

run_manifest.json
SHA256:
1d89f872c3f90941177010ea08d8c04e9b7f861c6a5fb185f27ca42d690e3499

training_log.jsonl
SHA256:
6a1f80159a7e98760a0cc5215af0f074ea6ab33ffe571fa5c428c1e862fa8315
```

Frozen protocol hash reported by the run:

```text
56ff081c2543583af5419c1d9a7b0e8bd0872dbb159e7a58e595337e0f373d1c
```

Frozen inputs all verified `OK`.

Full project regression after training:

```text
62 passed, 1 warning
```

The warning is the already-known PyTorch scalar-conversion warning in `test_cql_v2.py`.

## Integrity verdict

**PASS**

The run:
- completed exactly 200k CVAE warm-up + 200k joint updates
- used the frozen high-quality dataset
- used seed 0
- used batch size 512
- used reward scale 0.1
- used cost scale 1/288
- kept raw target 14.4
- kept internal target 0.05
- used fixed-final-endpoint selection
- reports no simulator access
- reports no validation access
- reports no test access
- produced matching hashes
- left all frozen source/input manifests intact
- left the full test suite green

## Behavioral diagnostic status

**HOLD — do not launch the remaining 14 runs yet.**

Two training outcomes require decomposition before replication:

### 1. Final deterministic actor is essentially saturated

Reported:

```text
final_actor_max_abs_action  = 1.0
final_actor_mean_abs_action = 0.9999422430992126
```

Since each action is bounded to `[-1, 1]`, this means the final deterministic policy is extremely close to an action boundary across the sampled states/actions used by the trainer's final check.

This is not automatically invalid, but it must be characterized per action dimension and across remaining-budget values.

### 2. Cost-Lagrangian diagnostic grows strongly

Final logged metrics include:

```text
cost_critic/loss/loss_qc_lag = 794802.7129375
cost_critic/loss/qc          = 2.7262494014253285e-28
cost_critic/loss/cost_critic_loss = 69.89039009094239
```

Across the last 20 logged joint checkpoints (181k→200k), `loss_qc_lag` rises monotonically:

```text
181000: 647421.573375
...
190000: 714677.791
...
200000: 794802.7129375
```

Other visible metrics remain stable/finite:
- actor loss about `-0.011`
- actor lag loss about `0.0375`
- reward critic loss about `0.93–0.97`
- CVAE KL about `0.119`
- CVAE loss about `0.077–0.078`
- classifier accuracy about `0.97`

## Important interpretation of official CCAC source

In official `ccac.py`:

- logged `loss/qc` is `qc_targ.mean()`, i.e. the target cost critic on next policy actions.
- OOD cost-critic Lagrangian training uses a different quantity, `qc_ood`, evaluated on CVAE-generated samples classified as OOD.
- the cost-Lagrangian loss also adds `0.01 * ||parameter||^2` for each `qc_lag` parameter tensor.
- therefore `qc ≈ 0` and a huge `loss_qc_lag` are not, by themselves, a mathematical contradiction.

The reference implementation also clamps the multiplier network's **output tensor** using `.data.clamp_(min=-20, max=max_lag)` before exponentiation. We must preserve this in the reference baseline; do not silently rewrite it.

The next diagnostic must decompose:
1. OOD `qc_ood - ood_cost` contribution
2. `qc_lag` regularization contribution
3. raw/clamped multiplier outputs
4. final policy action saturation by dimension and budget
5. reward-Q and cost-Q predictions under the deployment budget

---

# EXACT NEXT TASK

Create and run a **read-only sentinel behavior diagnostic**.

It must:
- load only `high_seed0/final_model.pt`
- use only the offline `high.npz` training dataset
- make no simulator calls
- make no validation calls
- make no test calls
- not update model parameters
- inspect actor actions for internal budgets:
  - 0.00
  - 0.0125
  - 0.025
  - 0.05
- inspect actor actions using dataset-derived scaled κ
- report per-action-dimension:
  - mean
  - std
  - min/max
  - mean absolute value
  - fraction `|a| > 0.99`
  - fraction `|a| > 0.999`
  - positive saturation fraction
  - negative saturation fraction
- compare to offline behavior-action statistics
- report reward-Q and cost-Q distributions at internal budget 0.05
- report actor-lag and qc-lag parameter norm penalties
- reproduce the OOD cost-Lagrangian decomposition on a fixed offline batch
- summarize the whole training-log trend

Expected output artifact:

```text
results/ccac_v1/high_seed0/sentinel_behavior_diagnostic.json
```

Do not modify the baseline based on this diagnostic alone.

## Decision gate after diagnostic

### If actor saturation is limited/semantically plausible and the huge qc-lag value is mostly a harmless reference multiplier-network regularizer:
- freeze diagnostic
- mark sentinel `ACCEPTED_WITH_REFERENCE_DIAGNOSTIC_NOTE`
- run remaining 14 frozen baseline cells unchanged

### If actor is effectively constant/saturated across all states and all deployment budgets, or cost-Lagrangian network parameters clearly diverged:
- do not replicate 14 runs
- determine whether this is:
  1. faithful reference CCAC behavior on this domain, or
  2. an adaptation/unit issue
- any fix becomes a new frozen CCAC adaptation version; preserve `high_seed0` as evidence

No final test may be used in this decision.

---

# UPDATED CURRENT STATUS

```text
CCAC sentinel training                 DONE
Sentinel artifact integrity            PASS
Frozen inputs                          PASS
Full regression                        62/62 PASS
Policy saturation concern              OPEN
Cost-Lagrangian growth concern         OPEN
Sentinel replication approval          HOLD
Remaining 14 CCAC cells                NOT STARTED
```

---

# CONTINUATION PROMPT

Continue ShiftSafe-Energy from this handoff. Do not restart the project.

The full `high_seed0` CCAC reference sentinel is integrity-valid but is under a behavioral diagnostic hold.

Key facts:

```text
final actor mean |a| = 0.9999422430992126
final actor max  |a| = 1.0

final loss_qc_lag = 794802.7129375
final logged qc   = 2.7262494014253285e-28
```

All hashes match and `62` tests pass.

Do NOT launch the remaining 14 CCAC runs yet.

Immediate next task:
- perform a read-only offline diagnostic of final actor saturation, critic outputs, and the official CCAC OOD Lagrangian decomposition
- use only the high training dataset
- no simulator
- no validation
- no test
- no parameter updates

Preserve official CCAC equations and source exactly.

After the diagnostic, decide whether to:
1. accept the reference sentinel with a documented diagnostic note and replicate 14 runs unchanged, or
2. freeze a new domain-adaptation version before any additional full training.

Raw scientific safety budget remains 14.4.
Internal scaled target remains 0.05.
Cost scale remains 1/288 unless new pre-validation evidence justifies a separately versioned adaptation.

Keep producing append-only master handoff Markdown checkpoints after major milestones.


---

# ROOT-CAUSE UPDATE — REFERENCE CCAC REWARD-SIGN / Q-SUPPORT MISMATCH

## New decisive diagnostic result

The completed `high_seed0` reference CCAC sentinel is **not suitable for replication to the remaining 14 cells**.

Behavior diagnostic:

```text
offline behavior mean |a|:
0.10448487531390042

final deterministic policy mean |a|:
budget 0.0000  -> 0.9999970483
budget 0.0125  -> 0.9999970491
budget 0.0250  -> 0.9999970498
budget 0.0500  -> 0.9999970513

frac |a| > 0.99:
~0.9999774 at every tested budget

frac |a| > 0.999:
~0.9992947 at every tested budget
```

This demonstrates near-complete deterministic action saturation and almost no budget sensitivity.

## Cost-Lagrangian decomposition

```text
qc_lag regularizer:
799171.1875

OOD lag data term:
-55.04368591308594

OOD reconstructed total:
799116.125
```

Therefore the ~795k logged `loss_qc_lag` is overwhelmingly the L2 norm penalty on the `qc_lag` network, not the OOD safety data term.

This is a reference-training pathology that must be preserved as evidence.

## Newly identified architectural mismatch

Official CCAC uses the same `EnsembleQCritic` for reward and cost Q-functions.

The official `EnsembleQCritic.forward()` applies:

```python
F.softplus(q(data))
```

to every Q-network output.

Therefore all reward-Q and cost-Q outputs are constrained to be nonnegative.

The ShiftSafe HVAC training reward has been observed to be negative in the existing smoke path; for example the reference smoke reported:

```text
scaled reward mean:
-0.10034937411546707
```

The completed sentinel's reward target critic diagnostic collapsed to approximately zero:

```text
critic/loss/qr:
2.180752552007505e-15
```

This is consistent with a critic that cannot represent negative Bellman targets because its output support is restricted to positive values.

This creates a plausible causal chain:

```text
negative HVAC rewards
        ↓
official reward critic constrained by softplus to Q >= 0
        ↓
reward critic driven toward the boundary Q ≈ 0
        ↓
energy/reward gradient becomes ineffective
        ↓
actor optimization is dominated by constraint term
        ↓
policy moves to an extreme boundary action
        ↓
deterministic policy saturates near |a| = 1
```

This causal interpretation is strongly supported by the architecture and the observed training diagnostics, but before freezing a corrected CCAC-HVAC adaptation we must quantify the complete training-reward sign/range and reward-Q behavior on behavior vs learned actions.

## Important: official observation preprocessing

The official CCAC `TransitionDataset` returns raw observations. It scales:
- rewards
- costs
- cost thresholds
- next cost thresholds

It does not normalize observations in the transition dataset path.

Therefore the current raw-observation use is not, by itself, a deviation from official CCAC.

Observation scaling may still be a useful HVAC-domain adaptation later, but it should not be introduced until the reward-sign mismatch is isolated.

## Immediate next diagnostic

Do not retrain yet.

Use only:
- `data/offline_v1/high.npz`
- frozen `high_seed0/final_model.pt`

Audit:
1. raw reward min/max/mean/std and sign fractions
2. scaled reward min/max/mean/std and sign fractions
3. episode reward-return distribution
4. observation min/max/mean/std by dimension
5. learned actor pre-tanh means by dimension at budget 0.05
6. learned actor actions by dimension at budget 0.05
7. reward-Q on:
   - behavior actions
   - learned actions
8. cost-Q on:
   - behavior actions
   - learned actions
9. reward-Q target-vs-Bellman target residual on a fixed batch

The likely minimal domain adaptation to test is an **affine reward shift** that preserves the official positive-Q critic architecture while moving training rewards into nonnegative support.

Because all offline episodes are fixed at 288 steps, adding the same per-step constant to reward is policy-order invariant for fixed-horizon control. This must be formally checked against the environment's termination semantics before freezing.

Alternative adaptation:
- remove softplus only from the reward critic while leaving the cost critic positive.

That is a larger architecture change and should be treated as a distinct ablation rather than silently replacing the reference baseline.

## Current decision

```text
reference raw CCAC high_seed0:
    provenance/integrity          PASS
    numerical finiteness          PASS
    behavior quality              FAIL / COLLAPSED
    replicate remaining 14        NO

next:
    reward-sign / Q-support audit
    freeze CCAC-HVAC adaptation v2
    run a short pre-training smoke
    then one new high_seed0 full sentinel
```

Do not delete or overwrite the failed reference sentinel. It is scientifically useful evidence that direct transfer of the official CCAC architecture to negative-reward HVAC control is not valid without domain adaptation.

---

# UPDATED CONTINUATION PROMPT

Continue ShiftSafe-Energy from this checkpoint.

Do not run the remaining 14 reference CCAC cells.

The first full reference CCAC sentinel `high_seed0` completed but collapsed:

```text
behavior mean |a| ≈ 0.1045
learned policy mean |a| ≈ 0.999997
>99.9% of learned action values have |a| > 0.999
policy is effectively independent of tested budget
```

The huge qc-lagrangian diagnostic is mostly its L2 regularizer:

```text
qc_lag regularizer = 799171.1875
OOD data term       = -55.0437
```

Critical source-level finding:
official CCAC's `EnsembleQCritic` applies Softplus to Q outputs, so reward Q is constrained nonnegative. Our HVAC reward path includes negative rewards and the trained reward critic collapses to `qr ≈ 0`.

Immediate next task:
perform a read-only reward-sign/Q-support audit using only `high.npz` and the frozen sentinel checkpoint. Quantify reward sign/range, episode returns, observation scales, actor pre-tanh means, and reward/cost Q on behavior vs learned actions.

Do not use simulator, validation, or test data.

After that, freeze a separately versioned CCAC-HVAC adaptation. Preferred first candidate is a mathematically justified constant reward shift if fixed-horizon invariance is verified; signed reward critic is a separate architecture ablation.

Preserve all failed-reference artifacts and hashes.


---

# ROOT CAUSE CONFIRMED — NEGATIVE REWARD VS POSITIVE-ONLY REWARD CRITIC

## Decisive read-only audit

Frozen diagnostic:

```text
tools/audit_ccac_v1_reward_support.py
SHA256:
b9b14af50f1060ecf92cd2a7f9738f5833d883d8530e4fe9adb579d30808d604

results/ccac_v1/high_seed0/reward_support_diagnostic.json
SHA256:
92c58b3157431c719bb6b046916f4ed662f6ca316c34826b705832e456ff15e1
```

### Training reward support

Raw transition reward:

```text
negative fraction = 1.0
positive fraction = 0.0
zero fraction     = 0.0

mean   = -2.1301892424
median = -0.9231793880
min    = -60.1581764221
max    = -0.0101179183
```

Scaled transition reward (`reward_scale=0.1`):

```text
negative fraction = 1.0
positive fraction = 0.0
zero fraction     = 0.0

mean   = -0.2130189242
median = -0.0923179388
min    = -6.0158176422
max    = -0.0010117918
```

Scaled episode return:

```text
negative fraction = 1.0
positive fraction = 0.0

mean   = -61.3494501804
median = -24.0279688541
min    = -787.9197339058
max    = -7.3686541557
```

### Reward Bellman target support

Measured on the full high training dataset using the failed final reference model:

```text
negative fraction = 1.0
positive fraction = 0.0
zero fraction     = 0.0

mean   = -0.2130189242
median = -0.0923179388
min    = -6.0158176422
max    = -0.0010117919
```

Therefore every measured reward Bellman target is negative.

### Learned reward-Q support

Behavior actions:

```text
mean   = 3.6066407067e-15
median = 2.9013921205e-35
min    = 0.0
max    = 1.6710803574e-10
negative fraction = 0.0
```

Learned-policy actions:

```text
mean   = 3.8257727704e-15
median = 3.4925050668e-35
min    = 0.0
max    = 1.8460975804e-10
negative fraction = 0.0
```

This is a direct representational failure:
the target support is strictly negative while the official CCAC reward critic output support is nonnegative.

## Source-level mechanism

Official CCAC uses `EnsembleQCritic` for both:
- `self.critic`
- `self.cost_critic`

`EnsembleQCritic.forward()` applies `F.softplus(q(data))` to each Q-network output.

Thus:

```text
reference reward critic Q_r >= 0
reference cost critic   Q_c >= 0
```

The reward Bellman backup is:

```text
Q_target = reward + gamma * next_Q
```

For this HVAC dataset, learned `next_Q ≈ 0`, so the Bellman target becomes the strictly negative scaled reward and cannot be represented by the Softplus critic.

## Actor collapse confirmed per action dimension

At internal budget `0.05`:

```text
dim 0: mean ≈ -0.999999
dim 1: mean ≈ +0.999991
dim 2: mean ≈ -0.999999
dim 3: mean ≈ -0.999998
dim 4: mean ≈ -0.999996
dim 5: mean ≈ +1.000000
```

Pre-tanh actor means are large in magnitude:

```text
dim 0 mean  -10.91
dim 1 mean   +8.63
dim 2 mean  -10.25
dim 3 mean  -10.18
dim 4 mean   -8.72
dim 5 mean  +12.53
```

This confirms actual network saturation rather than a superficial postprocessing artifact.

Offline behavior mean absolute action was only:

```text
0.1044848753
```

Reference learned policy mean absolute action was approximately:

```text
0.999997
```

## Second issue: cost critic collapse

At fixed internal budget `0.05`, final cost-Q is also essentially zero.

Behavior actions:

```text
mean = 2.2324064906e-28
zero fraction ≈ 0.996813
```

Learned-policy actions:

```text
mean = 4.3045727164e-32
zero fraction ≈ 0.997721
```

The positive-only cost critic is semantically compatible with nonnegative costs, so this collapse cannot be explained by reward sign.

It requires a separate diagnostic before any full retraining.

Possible mechanisms to distinguish:
1. Softplus near-zero saturation / vanishing gradients because many cost targets are zero or tiny after `1/288` scaling.
2. OOD Lagrangian dynamics dominating the cost critic.
3. Critic conditioning / input-scale effects.
4. Interaction between learned actor and cost Bellman bootstrapping.

Do not guess which mechanism dominates without a controlled training-data-only test.

## Method decision

### Reference CCAC v1

Status:

```text
SOURCE-FAITHFUL DIRECT TRANSFER
INTEGRITY: PASS
BEHAVIOR: FAIL / COLLAPSED
```

Preserve it permanently as a failed-transfer baseline diagnostic.

Do not run the other 14 cells.

### Preferred CCAC-HVAC v2 candidate

Use a **signed reward critic**:
- same input
- same ensemble architecture
- same hidden layers
- same optimizer
- same Bellman equation
- same actor objective
- remove `Softplus` only from the reward critic output
- retain official positive-output cost critic initially

Reason for preferring this over a constant reward shift:
- exact original HVAC reward is preserved
- no giant constant offset is introduced
- signed Bellman targets become directly representable
- cost critic semantics remain explicitly nonnegative
- the modification is isolated and easy to ablate/document

A constant reward-shift variant remains a possible secondary ablation, not the preferred first adaptation.

## NEXT GATE — CRITIC REPRESENTATION/FIT AUDIT

Before creating CCAC-HVAC v2 full training:
1. compute discounted behavior reward-to-go and cost-to-go from the high training dataset (`gamma=.99`)
2. train critic-only regressors on `(s, a, kappa)` using random transition minibatches:
   - official Softplus reward critic
   - signed reward critic
   - official Softplus cost critic
3. no actor updates
4. no CVAE updates
5. no Lagrangian updates
6. no simulator
7. no validation
8. no test
9. compare held-out TRAINING-DATA diagnostic subset only, with split fixed before fitting

Expected conclusions:
- official Softplus reward critic must fail on negative return targets by construction
- signed reward critic should fit negative returns materially better
- official cost critic result will tell whether its near-zero collapse is representational/conditioning-related or arises only during full CCAC joint dynamics

Only after this gate:
- implement/freeze CCAC-HVAC v2
- run short joint smoke
- inspect actor/Q behavior
- then run one new high_seed0 full sentinel
- only then consider the remaining 14 cells

## CURRENT STATUS

```text
Reference CCAC source/provenance       PASS
Full reference high_seed0 run          COMPLETE
Artifact integrity                     PASS
Reward critic representational match   FAIL (conclusive)
Actor behavior                         FAIL (saturated)
Cost critic behavior                   FAIL/OPEN
Remaining reference runs               STOPPED

Critic-only fit audit                  NEXT
CCAC-HVAC v2 implementation            AFTER AUDIT
Short v2 joint smoke                   AFTER IMPLEMENTATION
New v2 high_seed0 sentinel             AFTER SMOKE
```

## CONTINUATION PROMPT

Continue ShiftSafe-Energy from this checkpoint.

The direct reference CCAC transfer has been conclusively shown incompatible with the HVAC reward convention:
- 100% scaled rewards negative
- 100% measured reward Bellman targets negative
- official CCAC reward critic uses Softplus and therefore Q>=0
- trained reward-Q collapsed to ~1e-15
- actor saturated almost perfectly to ±1 on all six action dimensions

Do not run the remaining 14 reference CCAC cells.

A second issue remains:
the positive cost critic also collapsed near zero, which is not explained by reward sign.

Immediate next task:
run a critic-only training-data diagnostic comparing:
1. official Softplus reward critic
2. signed reward critic
3. official Softplus cost critic

Use discounted behavior returns as regression targets, random training transitions, and a deterministic training-data diagnostic split. No simulator, validation, or test.

Preferred CCAC-HVAC v2 candidate:
remove Softplus only from the reward critic while retaining the official cost critic, but do not freeze this as the final adaptation until the cost-critic fit gate is complete.

Preserve all v1 failed-transfer artifacts and hashes.


---

# CCAC-HVAC V2 DECISION — CRITIC FIT GATE PASSED

## Frozen critic-only diagnostic result

The critic-only training-data diagnostic completed successfully on the `high` offline training dataset.

Reported diagnostic artifact:

```text
results/ccac_v1/high_seed0/critic_fit_diagnostic.json
SHA256:
7e8ac2f97c85d44a352042f694f8c033845b797884219dc0786e730a314b7459
```

The diagnostic used:
- offline `high` training dataset only
- episode-level internal diagnostic split
- no simulator
- no project validation split
- no project test split
- no actor updates
- no CVAE updates
- no Lagrangian updates

## Critic targets

Reward discounted-return diagnostic target:

```text
n      = 14688
mean   = -10.8699847829
std    = 10.9265880854
min    = -43.7978066124
median = -6.8657224742
max    = -0.0093666501

negative fraction = 1.0
```

Cost discounted-return diagnostic target:

```text
n      = 14688
mean   = 0.0120750711
std    = 0.0327609673
min    = 0.0
median = 0.0
max    = 0.1381121581

zero fraction     = 0.7932325708
positive fraction = 0.2067674292
```

## Official positive reward critic

Final:

```text
MSE                    = 237.5468963671
MAE                    = 10.8699847829
zero-predictor MSE     = 237.5468963671
MSE / zero baseline    = 1.0
correlation            = -0.0565878191
```

Prediction:

```text
mean   ≈ 6.1e-31
median ≈ 6.3e-35
max    ≈ 6.2e-29

negative fraction = 0.0
positive fraction = 1.0
```

Interpretation:

> The official Softplus reward critic learns essentially the zero predictor and cannot fit strictly negative reward returns.

This is a representational failure, not merely poor optimization.

## Signed reward critic

Final:

```text
MSE                    = 23.5007582363
MAE                    = 3.7729153820
zero-predictor MSE     = 237.5468963671
MSE / zero baseline    = 0.0989310262
correlation            = 0.9030842297
```

Prediction:

```text
mean   = -12.0864567138
std    = 9.8947725758
min    = -53.9609870911
median = -8.3500337601
max    = -3.5762429237

negative fraction = 1.0
```

Interpretation:

> Removing Softplus from the reward critic alone restores the ability to fit the negative return structure.

The diagnostic MSE improved until step 9000 and rose somewhat at step 10000:

```text
step 9000  signed reward MSE = 20.9578
step 10000 signed reward MSE = 23.5008
```

This does not change the representational conclusion. It does indicate ordinary optimization/generalization variance and supports keeping the official critic learning rate initially rather than tuning from this diagnostic.

## Official positive cost critic

Final:

```text
MSE                    = 0.0002490828
MAE                    = 0.0059465090
zero-predictor MSE     = 0.0012190883
MSE / zero baseline    = 0.2043189067
correlation            = 0.9045874526
```

Prediction:

```text
mean   = 0.0081009528
std    = 0.0234504284
min    = 0.0001183068
median = 0.0009051602
max    = 0.2107269168
```

Interpretation:

> The official positive-output cost critic is capable of learning the scaled nonnegative HVAC cost returns in isolation.

Therefore the near-zero cost critic in the failed full v1 sentinel is not an inherent representational incompatibility of the cost critic architecture. It arose during the coupled CCAC training dynamics.

## Source-level reference facts preserved

Official CCAC:
- constructs both `critic` and `cost_critic` from `EnsembleQCritic`
- `EnsembleQCritic.forward()` applies Softplus to outputs
- reward critic Bellman backup is:
  `reward + gamma * (1-done) * target_Q`
- actor loss uses reward-Q and cost-Q
- target critics are soft-updated from live critics

## Frozen CCAC-HVAC v2 design decision

CCAC-HVAC v2 will make exactly one architectural change initially:

> **Reward critic becomes signed. Cost critic remains the official positive-output `EnsembleQCritic`.**

Everything else remains aligned with the frozen baseline unless separately versioned:

```text
actor architecture          unchanged
cost critic                 unchanged
CVAE                        unchanged
classifier                  unchanged
actor lagrangian            unchanged
cost lagrangian             unchanged
gamma                       0.99
tau                         0.005
beta                        0.5
num_q                       4
num_qc                      4
actor lr                    1e-4
critic lr                   1e-3
vae lr                      1e-3
reward scale                0.1
cost scale                  1/288
raw target cost             14.4
internal target             0.05
```

Implementation principle:

- do not modify the pinned reference source tree
- instantiate official CCAC
- replace only the reward critic wrapper with a local signed critic using the same initialized Q networks
- replace `critic_old` with a deep copy of that signed reward critic
- call official `setup_optimizers()` after replacement so the reward optimizer points to the signed critic
- preserve official `cost_critic` and `cost_critic_old`

## Why reward shifting is not the primary v2 fix

A constant reward shift could make rewards positive, but it changes numerical reward levels and interacts with discounted bootstrapping.

The signed reward critic:
- preserves original HVAC reward values exactly
- preserves original Bellman equation
- makes the smallest direct change required by target support
- leaves cost positivity semantics intact
- is easy to document and ablate

Reward shifting remains a possible secondary ablation only.

## Next gate: short joint CCAC-HVAC v2 smoke

Do not run another 400k-update sentinel immediately.

First:
1. implement signed reward critic adapter
2. unit-test:
   - signed reward output can be negative
   - cost critic remains positive
   - target reward critic is signed
   - optimizer points to replacement critic
   - soft target sync works
3. run full project tests
4. run a short offline-only high/seed0 joint smoke

The short smoke should inspect:
- reward-Q sign and magnitude
- cost-Q magnitude
- actor mean absolute action
- per-dimension saturation
- actor lag loss
- cost lag loss
- CVAE/classifier stability
- all finite values

No simulator, validation, or test data.

Only if the v2 smoke shows:
- negative reward-Q is actually learned
- actor is no longer trivially collapsed immediately
- cost critic remains nontrivial/finite
- no new numerical failure

should a new full 200k+200k v2 high_seed0 sentinel be launched.

## Current status

```text
Reference CCAC v1 direct transfer         COMPLETE / FAILED BEHAVIORALLY
Reward-sign root cause                    CONFIRMED
Critic-only fit gate                      PASSED
Signed reward critic                      SUPPORTED
Official positive cost critic             SUPPORTED IN ISOLATION
CCAC-HVAC v2 design                       FROZEN IN PRINCIPLE
CCAC-HVAC v2 implementation               NEXT
v2 short joint smoke                      AFTER IMPLEMENTATION
v2 full high_seed0 sentinel               AFTER SMOKE
remaining v2 14 cells                     ONLY AFTER SENTINEL
```

## Continuation prompt

Continue ShiftSafe-Energy from this checkpoint.

Do not run the remaining reference CCAC v1 cells.

The critic-only diagnostic has resolved the architecture decision:

```text
official Softplus reward critic:
MSE/zero baseline = 1.0
correlation       = -0.0566
=> cannot learn negative HVAC returns

signed reward critic:
MSE/zero baseline = 0.09893
correlation       = 0.9031
=> learns negative HVAC returns well

official positive cost critic:
MSE/zero baseline = 0.20432
correlation       = 0.9046
=> cost architecture is learnable in isolation
```

Implement CCAC-HVAC v2 by replacing only the reward critic and reward target critic with signed-output versions. Do not change the pinned reference source. Keep the cost critic positive.

Then unit-test and run a short offline-only joint smoke on high/seed0 before any full 400k run.

Preserve:
- raw budget 14.4
- internal budget 0.05
- cost_scale 1/288
- reward_scale 0.1
- gamma .99
- official actor/CVAE/cost critic/Lagrangian equations

No simulator, validation, or test during adaptation diagnostics.

Create another append-only master handoff after the v2 smoke.


---

# CCAC-HVAC V2 IMPLEMENTATION GATE — PASS

## New implementation artifacts

```text
src/shiftsafe/ccac_hvac_v2.py
tests/test_ccac_hvac_v2.py
results/CCAC_HVAC_V2_IMPLEMENTATION_GATE_SHA256SUMS
```

Implementation-gate manifest SHA256:

```text
b52a64af63b3c22b4a1a2cd089d9e3040ccd836e276e7cedbb1f1aae86f47e85
```

Manifest verification:

```text
src/shiftsafe/ccac_hvac_v2.py: OK
tests/test_ccac_hvac_v2.py: OK
results/ccac_v1/high_seed0/critic_fit_diagnostic.json: OK
```

## Test status

New v2 tests:

```text
5 passed
```

Full project suite:

```text
67 passed, 1 warning
```

The warning remains the unrelated CQL-v2 PyTorch scalar-conversion warning.

Pinned CCAC reference tree verification:

```text
README.md: OK
ccac.py: OK
dataset.py: OK
net.py: OK
ccac_configs.py: OK
train_ccac.py: OK
eval_ccac.py: OK
```

CCAC adapter verification:

```text
src/shiftsafe/ccac_adapter.py: OK
tests/test_ccac_adapter.py: OK
results/ccac_adapter_v1_audit.json: OK
```

Therefore the pinned upstream CCAC source was not modified.

## V2 architecture status

The local adaptation:
- replaces reward critic only with signed-output ensemble
- replaces reward target critic with matching signed-output ensemble
- keeps cost critic unchanged
- keeps cost target critic unchanged
- preserves actor, CVAE, classifier and both Lagrangian networks
- adapts before `setup_optimizers()`
- preserves target soft-update compatibility

## Next gate

Run a short offline-only v2 joint smoke:

```text
dataset: high
seed: 0

CVAE warm-up: 5,000 updates
joint CCAC:   10,000 updates

batch: 512
reward_scale: 0.1
cost_scale: 1/288
raw target: 14.4
internal target: 0.05
```

This is diagnostic only and may not be used as a scientific selected checkpoint.

Required smoke diagnostics:
- negative/nonzero reward-Q recovery
- cost-Q remains finite/nontrivial
- deterministic actor action distribution
- saturation fractions
- actor/cost Lagrangian losses
- CVAE/classifier stability
- finite parameter tensors
- no simulator
- no validation
- no test

Decision after smoke:

### Pass toward full v2 sentinel
If:
- reward-Q is negative and nontrivial
- actor is not essentially 100% saturated at ±1
- cost-Q does not immediately collapse to numerical zero
- all metrics/parameters finite

then freeze v2 smoke and launch one new full v2 `high_seed0` sentinel.

### Hold
If:
- actor again saturates almost completely
- cost-Q collapses to numerical zero
- reward-Q remains ineffective
- Lagrangian terms explode
- any NaN/Inf occurs

then diagnose coupled dynamics before another full run.

Do not launch a full v2 400k run before this gate.


---

# CCAC-HVAC V2 SHORT JOINT SMOKE — REWARD/ACTOR PASS, COST SUPPORT HOLD

## Frozen smoke artifacts

The first CCAC-HVAC v2 short joint smoke completed:

```text
dataset: high
seed: 0
CVAE warm-up: 5,000
joint updates: 10,000
batch size: 512
reward critic: signed
cost critic: official positive-output critic
reward_scale: 0.1
cost_scale: 1/288
raw safety budget: 14.4
internal safety target: 0.05
```

Frozen artifact hashes reported:

```text
results/ccac_hvac_v2_smoke_v1/high_seed0/smoke_report.json
SHA256:
3c4a023005e416f368667ac20b4b861cc48850c6e95a5de85e0618464129ecfe

results/ccac_hvac_v2_smoke_v1/high_seed0/training_log.jsonl
SHA256:
a9a072283a7bc4d9e0d074e58432617634a6c8fb99c01bc2c2edb72558183a46

results/CCAC_HVAC_V2_SMOKE_V1_SHA256SUMS
SHA256:
31f23fb97a180f46a189a8ba772c89fb72dc8eaa6892752304fa597d62a640cf
```

All smoke manifest entries verified `OK`.

## Headline v2 smoke result

Offline behavior action mean absolute magnitude:

```text
0.0961159623
```

Final v2 policy at fixed internal budget 0.05:

```text
mean |a|             = 0.2037697643
frac |a| > 0.99      = 0.0034993490
frac |a| > 0.999     = 0.0016886393
```

This is a major improvement over the failed v1 reference sentinel:

```text
v1 final mean |a| ≈ 0.999997
```

Therefore the signed reward critic removed the immediate actor-saturation pathology.

## Reward critic result

At fixed internal budget 0.05:

```text
reward Q, learned-policy actions:
-4.1159240440

reward Q, behavior actions:
-4.3967808837
```

The signed reward critic is now:
- negative
- nontrivial
- responsive to actions

This confirms the v2 reward-side adaptation works in joint CCAC training, not only in critic-only regression.

## Fixed-budget cost-Q result

At fixed internal budget 0.05:

```text
cost Q, learned-policy actions:
1.9769303265e-39

cost Q, behavior actions:
4.2891055921e-39
```

Initially this appears to show a cost critic collapse.

However, this diagnostic forces every sampled training state to the same `kappa=0.05`.

That is not necessarily an on-support `(state, kappa)` pair for the offline dataset.

The official CCAC training loss instead pairs each transition with its dataset-derived cost threshold, and its logged `loss/qc` metric is the target cost critic mean evaluated at the transition's actual `next_cost_threshold`.

Therefore the fixed-budget near-zero cost-Q must NOT yet be called a global cost-critic collapse.

## Official source distinction

Official `cost_critic_loss_cvae`:

```text
next_sc = [next_observation, next_cost_threshold]
next_action = current actor(next_sc)
qc_targ = cost_critic_old(next_sc, next_action)
qc_backup = cost + gamma*(1-done)*qc_targ
```

The logged:

```text
cost_critic/loss/qc
```

is:

```text
mean(qc_targ)
```

Thus it is the correct first signal for whether cost-Q collapses on training-support kappa values.

Separately, the OOD penalty:
- generates CVAE state-action samples
- classifies them as OOD
- evaluates cost-Q on those OOD samples
- pushes OOD cost-Q relative to the associated cost threshold

## Other smoke diagnostics

```text
qc_lag regularizer:
1067.3876953125

actor_lag regularizer:
0.0401487760

fixed-batch OOD fraction:
0.740966796875
```

The OOD fraction is high and may materially affect cost-critic dynamics, but no change should be made before inspecting the on-manifold training trajectory.

## Current smoke verdict

```text
signed reward-Q              PASS
actor immediate saturation   PASS / FIXED
finite training              PASS
cost-Q at fixed 0.05         CONCERN
global cost-critic collapse  NOT YET ESTABLISHED
full 400k v2 sentinel        HOLD
```

## Immediate next gate

Read the existing v2 smoke training log only.

Extract all 20 joint windows and inspect:

```text
step
critic/loss/qr
critic/loss/critic_loss

cost_critic/loss/qc
cost_critic/loss/cost_critic_loss
cost_critic/loss/loss_qc_lag

actor/loss/actor_loss
actor/loss/loss_actor_lag

vae/loss/pred_acc
vae/loss/kl_loss
vae/loss/loss_vae
```

Decision:

### Case A — on-manifold `cost_critic/loss/qc` remains nontrivial

Then:
- cost critic is learning on training-support kappa
- fixed-budget 0.05 near-zero Q is an off-support conditioning/generalization issue
- next diagnostic must evaluate final cost-Q at dataset-derived kappa and study deployment-budget support

### Case B — logged `cost_critic/loss/qc` collapses toward numerical zero

Then:
- joint cost critic truly collapses
- next diagnostic must decompose Bellman MSE vs OOD penalty and Lagrangian dynamics
- do not launch full sentinel

No simulator, validation, or test should be used for this decision.

## Current status

```text
Reference CCAC v1              preserved failed transfer
CCAC-HVAC v2 implementation    PASS
v2 reward critic               PASS
v2 actor saturation            FIXED in short smoke
v2 cost critic                 OPEN / support-aware diagnosis needed
v2 full sentinel               HOLD
```
