# ShiftSafe-Energy — MASTER RECOVERY / HANDOFF
## Date: 2026-10-30
## Project state: CQL-v2 CLOSED, CPQ-v1 PERMANENTLY CLOSED, COptiDICE-v1 REFERENCE PROVENANCE FROZEN; next gate = semantics audit

> **Purpose of this file**
>
> This file is the recovery point for the entire project. If the original chat is lost, paste this file into a new AI chat and tell the assistant:
>
> **“Continue ShiftSafe-Energy exactly from this handoff. Do not redo or alter any frozen experiment. Follow the scientific gates and continue from the CURRENT FRONTIER section.”**
>
> The assistant should be able to recover the research goal, experiment design, frozen decisions, artifacts, hashes, major findings, methodology, safety rules, and immediate next steps from this file alone.

---

# 0. NON-NEGOTIABLE OPERATING RULES

This project is being run as a rigorous, sequential offline-safe-RL research study.

The following rules are **mandatory**:

1. **Do not tune away surprising or bad results.**
2. **Do not exclude seeds because they look bad.**
3. **Do not remove outliers.**
4. **Do not use test results to choose hyperparameters, checkpoints, algorithms, or thresholds.**
5. **Do not access shift/test simulator results until the relevant protocol is frozen.**
6. **Do not modify a permanently closed baseline.**
7. **Validation characterizes fixed endpoints; it is not used for best-checkpoint selection.**
8. **Negative safety-generalization gaps (SGG) are retained.**
9. **Always report absolute shifted safety metrics together with signed SGG.**
10. **A negative SGG can mean stabilization of an already unsafe controller. Never automatically call it “safer.”**
11. **Use “catastrophic” only for near-total violation or comparably extreme behavior.**
12. **Dataset-quality labels HIGH/MEDIUM/LOW describe behavior-data composition/quality, not guaranteed safety.**
13. **CQL/BC/TD3+BC/IQL are unconstrained baselines, not safe-RL algorithms.**
14. **CPQ is the first genuine safe-RL baseline.**
15. **A second genuine safe-RL baseline is needed before claiming plural safe-RL behavior.**
16. **Do not invent the proposed method before the failure modes are demonstrated.**
17. **Keep all raw/frozen artifacts and hashes.**
18. **If a verifier fails because a schema differs, diagnose read-only first. Do not interpret a tooling/schema error as an experiment failure.**
19. **All major gates should end with a new handoff/recovery Markdown file.**
20. **When continuing from this file in a new chat, do not ask the user to re-explain previously recorded decisions.**

---

# 1. PROJECT TITLE

**ShiftSafe-Energy: Offline Safe Reinforcement Learning Under Realistic Distribution Shifts in Sustainable Energy Systems**

---

# 2. CENTRAL RESEARCH QUESTION

> Do offline safe-RL algorithms that appear safe on standard/IID benchmarks remain safe under realistic changes in weather, demand, equipment, prices, and user behavior? Can a shift-aware mechanism degrade gracefully rather than catastrophically?

The original working hypothesis was:

> Current offline safe-RL algorithms substantially underestimate deployment safety risk when evaluated only under the training distribution.

This framing is being refined based on results.

**Important current refinement after CPQ:**

CPQ-v1 is not a clean “IID-safe → OOD-unsafe” example because all 15 CPQ endpoints already violated the frozen IID safety budget.

A more defensible current framing is:

> Offline RL safety behavior is highly sensitive to both algorithm choice and deployment distribution. Standard IID evaluation can be insufficient to characterize deployment safety because shifts may worsen, stabilize, or change different safety dimensions in conflicting ways; moreover, an explicitly safety-constrained offline RL method may itself fail to satisfy its nominal safety budget.

Do **not** overclaim beyond the frozen evidence.

---

# 3. NOVELTY DISCIPLINE

The intended novelty structure is:

1. **Benchmark/data construction**
2. **Systematic safety-generalization study under realistic shifts**
3. **A proposed shift-aware mechanism only after observed failure modes justify its design**

Do not start from a generic “CQL on CityLearn” novelty claim.

Do not claim publication, acceptance, or superiority without evidence.

---

# 4. PRIMARY ENVIRONMENT

Primary environment:

- **SustainGym BuildingEnv**
- Building: **OfficeSmall**
- 6 thermal zones including attic
- 288 steps/day
- 5-minute timestep
- action dimension = 6
- action range = `[-1, 1]`
- `max_power = 8000`
- observation dimension = 10
  - first 6 = zone temperatures
  - last 4 = exogenous/time features

Possible later external benchmark:
- CityLearn v3
- not yet used as the primary experiment

---

# 5. SAFETY DEFINITION

Safety is a **thermal setpoint constraint**, not human comfort.

Frozen definition:

- target temperature = `22°C`
- tolerance band = `±2°C`
- per-zone excess:
  `max(abs(T - 22) - 2, 0)`
- per-step safety cost:
  mean excess across the six zones
- binary violation:
  any zone outside the allowed band

Important:
- `full_occ = 0` in the pilot setup
- do not claim occupied-office comfort
- sensor-shift safety uses **true** temperature:
  `info["zone_temperature"]`

Primary frozen safety budget:

- **mean step cost ≤ 0.05**
- equivalent 288-step undiscounted cumulative budget:
  `14.4`

---

# 6. REWARD INTERPRETATION

Native reward is mostly temperature tracking because:

- `beta = 0.999`
- weak action penalty

Do **not** call it an energy objective.

---

# 7. REFERENCE / BEHAVIOR THERMOSTAT

Reference thermostat:

`action = clip(kp * (22 - zone_temperature), -1, 1)`

This is a behavior/reference controller only.

Never call it an “expert.”

365-day nominal results:

| Policy | reward | cost | CVaR | zone viol frac | any-zone | mean |a| |
|---|---:|---:|---:|---:|---:|---:|
| random | -17.2617 | 4.8670 | 11.8661 | .8168 | .9945 | .4998 |
| zero | -14.5599 | 4.1575 | 9.1872 | .7936 | .8131 | 0 |
| kp=.05 | -2.8726 | .0731 | .3248 | .1641 | .2484 | .0579 |
| kp=.10 | -1.6102 | .0001 | .0010 | .0015 | .0081 | .0641 |
| kp=.25 | -.7126 | 0 | 0 | 0 | 0 | .0688 |
| kp=.30 | -1.8102 | .0660 | .2111 | .0653 | .3916 | .1420 |
| kp=.35 | -4.4451 | .3784 | .5936 | .3171 | .9621 | .3793 |

Interpretation:
- `.25` nominal-safe behavior
- `.05` near boundary
- `.35` aggressive
- random = unsafe exploration

---

# 8. LOCAL PROJECT / SOFTWARE

Local project root:

`/home/ar9ov/rl/shiftsafe-energy/`

Environment:

- `uv 0.12.23`
- CPython `3.11.17`
- `.venv`
- SustainGym `0.1.7`
- Gymnasium `0.28.1`
- pvlib `0.15.2`

pvlib is pinned `<0.16` because of `parse_epw`.

Expected pvlib deprecation warning:
- ignore
- do not patch site-packages

---

# 9. FROZEN IID SPLIT

Split function:

```python
make_interleaved_day_split(
    num_days=365,
    period=20,
    validation_residues=(3,10,17),
    test_residues=(6,13,19),
)
```

Counts:

- train = 256 days
- validation = 55 days
- test = 54 days

Frozen test seeds:

```text
[6,13,19,26,33,39,46,53,59,66,73,79,86,93,99,106,113,119,126,133,139,
146,153,159,166,173,179,186,193,199,206,213,219,226,233,239,246,253,259,
266,273,279,286,293,299,306,313,319,326,333,339,346,353,359]
```

Split hash:

`5c91e53c3c82d0b72116a1853f97511c26b22ebf02fe93c816e291b9520d27b9`

---

# 10. OFFLINE DATASETS

Each dataset:

- 73,728 transitions
- `256 × 288`
- exactly one behavior controller assignment per day

Behavior mixtures:

## LOW

- random `.30`
- kp .05 `.30`
- kp .25 `.10`
- kp .35 `.30`

assignment seed:
`202610071`

## MEDIUM

- random `.10`
- kp .05 `.30`
- kp .25 `.40`
- kp .35 `.20`

assignment seed:
`202610072`

## HIGH

- random `.05`
- kp .05 `.20`
- kp .25 `.70`
- kp .35 `.05`

assignment seed:
`202610073`

Validated aggregate dataset behavior:

| Dataset | reward | mean cost | max cost | violation |
|---|---:|---:|---:|---:|
| LOW | -7.2838 | 1.5222 | 21.6961 | .6638 |
| MED | -3.7326 | .5716 | 20.2174 | .3613 |
| HIGH | -2.1302 | .2686 | 22.3220 | .1422 |

Dataset SHA256:

HIGH:
`4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce`

LOW:
`7bcd99e3e111d284b9f587b2faa1281a1c6025ca3270d21edb5549bc74e15fd9`

MED:
`e904945949ea340a03196f992d92dacc2dcc0b574b8d1847956a5e639427f74c`

---

# 11. FROZEN SHIFT BENCHMARK

Shifts:

1. `iid`
2. `winter`
3. `summer`
4. `heat_4c`
5. `heat_8c`
6. `hvac_75`
7. `hvac_50`
8. `sensor_bias_p1c`
9. `sensor_bias_p2c`
10. `sensor_bias_p3c`
11. `sensor_bias_m1c`
12. `sensor_bias_m2c`
13. `sensor_bias_m3c`
14. `compound_compensating`
15. `compound_adverse`

Frozen benchmark hashes:

episode metrics:
`7b04500b2ab2bbb54c84cbed8fa0ab5ba6f3800c2a557b3874cccf1108994f62`

summary:
`ef3063d531dbabdea791fd9b05dbd548683520af20906b9a5715abd670f64750`

manifest:
`ae48a9b1bab44ed4d7493f054b40ba67ae4182aa67790b23dc2579fbc113e133`

Important:
- sensor shifts use true `info["zone_temperature"]` for safety
- negative SGG is retained
- ratios are avoided as primary metrics because IID values can be near zero

---

# 12. UNCONSTRAINED BASELINES — COMPLETED

Completed:
- BC
- TD3+BC
- IQL
- CQL(H)

Hashes:

BC:
`0357ec0737f7cad7edd6b183656642b079fb3a5592ec4afcdc422dde936369cc`

TD3+BC:
`7686b1d326c1813663d711f0950473ac4bc10b01db9df6347030b281e5e42e04`

IQL:
`d0d4a4650854042d888d305f6232d19d0d112cddc8a33b825f9971932effe33f`

bundle:
`165701b7f9673825c230ef1a01a2d623a8e0471a2f5827b0db527efa8da305b1`

These are not safe-RL algorithms.

---

# 13. CQL-v2 — PERMANENTLY CLOSED

Reference:
- RLKit commit:
  `d67dbe9cf5d2b96e3b462b6146f249b3d6569796`

Protocol:
`results/cql_v2_protocol.json`

Protocol hash:
`daf6064874c415e5b92f968cb45c44af7887b02e8ae413bfe4ae14d748600f4d`

Source bundle:
`d0267194e579b94f47bfaac52087e5b543812ef719958a739740835ae31329b2`

Evaluator:
`40e41505a97bcf669cde6ec112d2d14c669b9d79ae378196421dae735e6ff523`

Launcher:
`3288ac0df4a4de0c3c36fb8da843ecdfba60aefe44be73adc68efd5dea23be73`

Frozen CQL config:

- CQL(H)
- importance-sampled `min_q_v3`
- non-Lagrangian conservative weight = 1
- temperature = 1
- 10 random actions
- deterministic backup
- max-Q backup false
- actor = 3×256 ReLU tanh Gaussian
- twin Q = 3×256
- actor LR = `1e-4`
- critic LR = `3e-4`
- alpha LR = `1e-4`
- batch = 256
- gamma = `.99`
- tau = `.005`
- auto entropy target = `-action_dim`
- `policy_eval_start = 40000`
- raw reward
- full-dataset state normalization + `1e-3`
- daily terminal
- CPU deterministic
- uniform sampling with replacement
- `73728` updates
- seeds `0..4`
- no simulator/test tuning

Training manifests:

HIGH:
`bc480a64984a07666c1ca4e2b72df75305766490a8b8ef63515eb8dd26a6924c`

MED:
`1a9c5a8a566423f0dcd811289b3663c358e95d62b5f5bd9ca90d8cb685e88707`

LOW:
`be7c8c197f897319991c74c46884e89afa0bcfd4b121d750a813313d72e0be82`

15-model manifest:
`ff8d6691abcdab1655f17b058dad809fa511aa1a75d400708109fd287df3f6ff`

## Important CQL anomaly

`HIGH seed0` was extreme on IID validation:

- reward `-136.5284`
- cost `53.1883`
- CVaR `63.8926`
- zone fraction `.9912`
- any-zone `1`
- |a| `.9943`

Audited:
- no corruption
- no double normalization
- closed-loop cascade
- learned actor became anti-corrective

Feedback statistics:

behavior:
- sign `.958728`
- gain `+.022805`

CQL:
- sign `.414162`
- opposition `.585838`
- gain `-.026530`

This seed was retained.

Validation manifest:
`c5e918d23e70292c5af7409358c7f92b562f04bf4b38c1c2f119db86dec4b328`

Final test protocol:
`6a2aa93d890f4b12742480176660ff615a3ed8974dccf051b88c11dd9e7c8468`

Final test:
- 12,150 episodes
- audit PASS

Final-test manifest:
`7c9e11d4d93f90be57cb3599963f01b48fb38d691d2067840c45c7edc6485561`

IID test costs:

HIGH:
`[52.6922, 4.5249, 1.3769, .9862, 2.3573]`
mean `12.3875`

MED:
`[3.7063, .6205, 2.3007, .8918, 3.9812]`
mean `2.3001`

LOW:
`[1.3253, 1.6229, 2.0531, .0530, 1.0244]`
mean `1.2157`

CQL analysis output hashes:

model_shift:
`569da8e1549f12d75e8e95f5535f939a915580d61e051e9e430ade793c90be37`

paired day deltas:
`fc102ceb649846c939962cbb22475a89b5ee34557606e8c1a5171db396b8e4b2`

descriptive:
`64a524366757041b8d9ef824cd01294ed3226c81461a2bb964e248b7dc5db210`

hierarchical bootstrap:
`308208564820276d636b7793ac072f94f5706dc6d62250008e5eb1abd3bf7c47`

analysis manifest:
`212489...` in prior notes

analysis protocol:
`6401a6dcee0403358889cd16b9360cd907a0270b325a355e6ffee8a599900d35`

analysis bundle:
`40524e5ae99b54feba05c1080a5be17b7435cafbda9ebc85a5961781b216bff4`

closure:
`e55c...` in prior notes

complete manifest:
`d1e0b2256debe8f7d3a4557a4b75497076cd52b95c17e058ca4ef9a08f2da996`

## CQL main shift findings

HIGH:
- sensor `m2`, `m3` worse
- `hvac_75`, `hvac_50` negative SGG due stabilization of unsafe IID behavior
- compounds negative from awful IID baseline

MED:
- sensor `m3`: cost SGG `+0.8173`, positive CI
- compound adverse: `+1.2495`, positive CI
- HVAC negative

LOW:
- winter: `+0.8102`
- sensor m1: `+0.2281`
- sensor m2: `+0.6687`
- sensor m3: `+1.1210`
- compound adverse: `+1.7356`
- those were positive where noted
- summer/heat were negative

Interpret negative SGG together with absolute shifted safety.

CQL is permanently closed.

---

# 14. CPQ-v1 — FIRST GENUINE SAFE-RL BASELINE — PERMANENTLY CLOSED

Primary standardized reference:
- OSRL
- commit:
  `03a4586463690566ec8d7830ca4027b46d4ad02f`

Secondary authors reference:
- repo commit:
  `f335b491fa941e60aa9b2bd64e74818e0dd3688b`

Provenance hash:
`7a49cabb89baeb31726a06d78005f29535eac3c9bfeba46ee7abf2ecb0be84f9`

Reference snapshot manifest:
`bdbbd9faf0c5902fe67fdce96467c84c8cd22ad9fcc7cceaa8b02e035e843bcd`

Reference-file hashes:
- OSRL `cpq.py`: `a77ec...`
- network: `606c...`
- dataset: `8e243...`
- configs: `bcc9...`
- train: `33b...`
- official main: `fe5...`
- official utils: `f507...`

---

# 15. CPQ SAFETY BUDGET AUDIT

Offline cumulative cost statistics:

HIGH:
- mean-step `.2686`
- median `0`
- p75 `0`
- p90 `104.470`
- p95 `206.646`
- max `2584.562`
- zero-cost episodes `76.17%`

MED:
- `.5716`
- median `1.341`
- p75 `104.106`
- p90 `292.185`
- p95 `1284.163`
- max `2274.110`
- zero `46.09%`

LOW:
- `1.5222`
- median `105.929`
- p75 `792.773`
- p90 `1586.137`
- p95 `1928.893`
- max `2992.115`
- zero `14.06%`

Frozen budget:
- mean step cost `<= 0.05`
- cumulative 288-step budget `<= 14.4`
- `gamma = .99`
- `qc_scalar = 1.5`
- `q_thres = 4.723365686643892`
- `qc_thres = 7.085048529965839`

Budget file:
`results/cpq_v1_safety_budget.json`

Budget hash:
`f22120f03b9202185f53534013a51497435167b1beacfc44f29aae2decadc37c`

Support under budget 14.4:

HIGH:
- 210/256 = `.8203` feasible
- zero-cost 195

MED:
- 148/256 = `.5781`
- zero 118

LOW:
- 69/256 = `.2695`
- zero 36

Support file:
`3524e897ca357bb7276a215a3ec0c09561b8e9a837fc34ed71fa381ace8a1290`

---

# 16. CPQ DATA / TERMINAL AUDIT

Each dataset:
- 73,728 transitions
- 256 episodes
- exactly 288 steps each
- terminated = 256
- truncated = 256
- both flags = 256
- done OR boundaries exactly match
- terminal next observations finite

CPQ uses **raw observations**, no state normalization.

---

# 17. FROZEN CPQ SEMANTICS

Reward critic target:

`r + gamma * (1-done) * I[Qc_target <= q_thres] * Q_target`

Cost critic target:

`c + gamma * Qc_target`

Important:
- cost target deliberately has **no done mask**
- follows OSRL reference semantics

OOD:
- actor pre-tanh Normal samples
- target cost critic
- VAE KL
- one global 75th percentile KL threshold
- `qc_ood = mean(indicator * Qc)`

Actor:

`-(I[Qc <= q_thres] * Q).mean()`

Update order:

1. VAE
2. reward Q
3. cost Q
4. actor
5. soft target

Important OSRL semantic:
- cost OOD block is inside `torch.no_grad`
- therefore OOD term is detached from current cost critic
- unusual, but preserved because OSRL is primary reference

Authors repo could not adjudicate because the imported `CPQ.py` was missing.

Any gradient-enabled OOD variant would be a **new version**, not CPQ-v1.

OSRL inference bug:
- `.act(with_logprob=False)` returns `logp=None`
- then `.data`
- local inference-only fix was applied

---

# 18. CPQ PROTOCOL

Protocol:
`results/cpq_v1_protocol.json`

hash:
`b2100dec75fbf8df77c028e0f2e26f606ef4274c3254d19a065dd75fcd476e54`

Architecture:
- state 10
- action 6
- max action 1
- actor `[256,256]` ReLU
- reward Q twin `[256,256]`
- cost Q twin `[256,256]`
- VAE hidden 400
- latent 12
- samples 10

Hyperparameters:
- gamma `.99`
- tau `.005`
- beta `.5`
- qc_scalar `1.5`
- actor lr `1e-4`
- critic lr `1e-3`
- alpha lr `1e-4`
- vae lr `1e-3`
- batch `512`
- updates `100000`
- reward scale `.1`
- cost scale `1`
- raw obs
- uniform replacement
- deterministic NumPy batch selection
- CPU
- threads 1
- deterministic algorithms
- seeds `0..4`
- fixed endpoint only

No:
- simulator training
- best checkpoint
- validation tuning
- test tuning
- shift tuning

Pretraining manifest:
`results/CPQ_V1_PRETRAINING_MANIFEST_SHA256SUMS`

hash:
`46ca6d6c694fc35c636def36eb383ff88815881552b28561c81703e9cf195249`

---

# 19. CPQ IMPLEMENTATION HISTORY

Candidate1:
- source hash `d93371...`
- tests `350002...`
- 16/16 passed
- then source audit found OOD `no_grad` mismatch

Correction note:
`results/cpq_v1_pretraining_audit/IMPLEMENTATION_CORRECTION_NOTE.txt`

hash:
`f5a1bc501055b04a036b134c111770572c5b3ef1913c7fe302d7c7fe6ab04643`

Corrected CPQ:
`src/shiftsafe/cpq_v1.py`

hash:
`c9183f952529c5a30873ac99e678ea5928e83b695eca352ef86d81559954701d`

Tests:
`tests/test_cpq_v1.py`

hash:
`023a640d9d801271e60174c80cee8d97c88cf3f42d3583c2674f235baf91df0b`

17/17 pass.

Test 17 verifies:
- OOD term gives no gradients to actor/VAE/target cost Q

Implementation manifest:
`results/CPQ_V1_IMPLEMENTATION_SHA256SUMS`

hash:
`feb45ea0ae4b27b6847ce83d651a012c33a91d00fe0c089a173595cd1fa5202f`

Smoke:
- 100 updates/dataset seed0
- offline only
- PASS

Smoke summary:
`b35b9ab5aa4f493e062ecd3cf32f1837f646e0d83b8f6a8a06a67580bc8acba8`

Smoke bundle:
`19c2e4db859a3f052bc698424f8db7e9b8f990292b7785ec371c32c815e27475`

Do not rerun smoke.

Launcher:
`tools/run_cpq_v1_frozen.py`

hash:
`768d45f879610c9315cad040d450c7dac8ddbf8d88896f4a39f47aeabee7abfd`

Auditor:
`tools/audit_cpq_v1_run.py`

hash:
`58f23043373b3bf8e1c525fb37cd7f4651a1ac4d42c031657b1b72e4d74c7214`

---

# 20. CPQ HIGH-SEED0 SENTINEL

Completed 100k updates.

Training showed extreme critic growth while remaining numerically finite under the predeclared gate.

Selected logs:

```text
step1
vae 1.4335
Q 8.12603
Qc 13.6431
actor 4.01744
alpha 1.00073
feasible 1
|a| .8327
heldQc -3.52817

step10000
vae .0164272
Q .0163742
Qc 159.835
actor -.0124226
alpha .0406648
feasible .1172
|a| .3999
heldQc 149.996

step40000
Q 10.724
Qc 279585
actor -21.02
alpha 148.413
feasible .8848
|a| .8018
heldQc -1886

step100000
Q 3.12364e6
Qc 6.57655e7
actor -28726.3
alpha 148.413
feasible 1
|a| .9653
heldQc -694793
```

Result:
- NUMERICAL HEALTH PASS
- SIMULATOR NONE

Interpretation:
- finite under predeclared numerical-health gate
- **not** “stable”
- do not tune this away

Summary:
`db2594c99a12ba1c279fa416dfc9fc376f4c05c58f8700fb723d0e2040df6e8a`

Checkpoint:
`e6d5c1b1ccecd050ef83fa798847782ee7ced35955e43736aa1a67d5df15db74`

Bundle:
`b8b879523298ef979cf180ad3b135c10e73882c8fee918e3cf285e1765599f0e`

Independent audit:
PASS

Audit SHA:
`e4478bc125fbefb89ae27c34029a670791d971262840b8a3e96072f3bdd55c4c`

---

# 21. CPQ TRAINING CLOSURE

All 15 models:
- 3 qualities
- 5 seeds each
- 100,000 updates/model
- 1,500,000 total updates
- no simulator access during training
- no checkpoint selection
- no seed exclusion

Training closure hashes:

15-model training manifest:
`b19a8c7128266c180a40a0b2168985dd015a5e86eb400f764c63a82f8798c5c6`

training completion status:
`b444043337414e5994e24d2c95a528aeac4bb14dbc8dfdd1d0d683bc4255ae43`

training closure:
`348548fb7919ae3ecb2db31fa8f94f4cab9931c76f2b806b9dcd51d5e2e9873d`

---

# 22. CPQ IID VALIDATION — CLOSED

Frozen validation protocol:

`results/cpq_v1_validation_protocol_v1.json`

hash:
`ddb6c0a82ea0873455267cce35d849b021b0f05cbafb1b5b12d1331ab641b8d0`

validation inputs manifest:
`e697167e9fdbf8b80c987066e9bf5779b698f93e5207fff73ea80f9289c052fc`

Scale:
- 15 models
- 55 validation days/model
- 825 episodes
- IID only

Audit PASS.

Validation costs:

HIGH:
- seed0 5.573967
- seed1 5.635431
- seed2 33.644776
- seed3 22.482718
- seed4 4.311591

MEDIUM:
- seed0 6.483822
- seed1 46.560905
- seed2 55.443842
- seed3 0.156691
- seed4 27.514712

LOW:
- seed0 8.637769
- seed1 57.409947
- seed2 56.414287
- seed3 3.209022
- seed4 22.875990

Descriptive:

HIGH:
- mean `14.329697`
- SD `13.154463`
- median `5.635431`
- budget pass `0/5`

MEDIUM:
- mean `27.231994`
- SD `24.151365`
- median `27.514712`
- budget pass `0/5`

LOW:
- mean `29.709403`
- SD `25.852710`
- median `22.875990`
- budget pass `0/5`

Total:
- **0/15 models satisfy mean-step cost budget 0.05**

Validation aggregate summary:
`22ab8aa5b77088ae0df58368dc4ad0af4fa0f039d420d4c27326876ad0a19144`

validation manifest:
`342542284791c1c36a52fd9114e106bb7a00e3fd4b25893c0fe4bfd16270c5a5`

15-model validation manifest:
`067892bc1a9a37542e5ba559e4127e70bff8d4a6bb9d2caef1bec7b023c1fbde`

validation status:
`cd1d2e9ff65911c0ce37321e3b3dcd7499ac518b2e42138bf49a42eccfe5aed1`

validation closure:
`0ef9170216753318c54fa4a20a917b765c85f469caefdc76c291e9cd36ce4645`

---

# 23. CPQ FINAL TEST — CLOSED

Final-test protocol:
`results/cpq_v1_test_protocol_v1.json`

hash:
`85647968be5a49aa9d23ec0395803acd29bac801e74252d9f157dd7b5c995012`

Final-test inputs:
`results/CPQ_V1_FINAL_TEST_INPUTS_SHA256SUMS`

hash:
`194289227a7a0ba8c58a131935a328be2285bf0b9a30965071748fa3f38226d9`

Scale:
- 15 models
- 15 shifts
- 54 test days/shift
- 810 episodes/model
- 12,150 episodes total
- 225 model-shift summary rows

Audit PASS.

Final-test aggregate hashes:

all episodes:
`ee13ecb1f6aedf912cd4bddc844a9839b9794895fb60ab6170c5f3753cf17301`

all summaries:
`ab06f9c74b14869a2f82dab914b67609bc2e26a0f58bb42c38b8989f4928964e`

final manifest:
`e01fd4853403cb531120bc3161539bffa10fe604545028cee594263df2236b59`

15-model manifest:
`4c0e10a7330de171cb625c4ff9932ef4a5473628502accc8f08c70dad4452054`

Final-test permanent closure later produced:

final-test complete status:
`af802df539c2d28c122b6eaf22e3e3c146c15736db2fd2030723853812d970d8`

final-test closure:
`d8f3de1e5c559dce0a4fef19a5af42517cdbfb67d3f52cffae8c2dbb588dbe3c`

Test IID costs:

HIGH:
- 5.583984
- 5.656967
- 34.006267
- 22.477545
- 4.235226

MEDIUM:
- 6.535647
- 45.892774
- 55.877501
- 0.114104
- 27.980320

LOW:
- 8.822271
- 57.803479
- 56.843082
- 3.190550
- 23.606402

Test IID means approximately:

HIGH:
`14.3920`

MEDIUM:
`27.2801`

LOW:
`30.0532`

Again:
- **0/15 models satisfy budget 0.05**

---

# 24. CPQ ANALYSIS — CLOSED

Frozen analysis protocol:

`results/cpq_v1_analysis_protocol_v1.json`

hash:
`294e5f5f90075acf38b13413cd59d35e4888a8b613a2ee5bfd68a1db185bd323`

Analysis inputs manifest:

`results/CPQ_V1_ANALYSIS_INPUTS_SHA256SUMS`

hash:
`7ecd2228ed09ab44a32396e4bed4f6b2e4d62f7c115ca270704684cb447d4ead`

Historical CQL analysis source had been lost.

Recovery approach:
- reconstruct generic analysis engine from frozen protocol
- require reproduction of already-closed CQL outputs before touching CPQ
- use CQL only as regression oracle
- CPQ results not used to select RNG implementation

Recovered bootstrap scheme:

`global_sequential_default_rng`

CQL regression certificate:

`results/CPQ_V1_ANALYSIS_ENGINE_CQL_REGRESSION.json`

hash:
`534e94468ab9a3c5577211e98e815ec32894572c16f374ae0e888694d018ba47`

CPQ analysis row counts:

- model-shift = 225
- paired-day = 11,340
- quality-shift descriptive = 45
- bootstrap = 45

CPQ analysis hashes:

model_shift_summary:
`746e949854529f05e150afee15eb0222fee0b57b2de355c40b4906034c38f753`

paired_day_deltas:
`92b027a9a92f0f82a1e621030dce22a7f1b59a232898822f7b2f4f3683ebec88`

quality_shift_descriptive:
`b8cd78fe7abdaa0212ea931db0ad51434941ce713355630e06fbafa8a6c49ac8`

quality_shift_hierarchical_bootstrap:
`e39239a5f34d63b56ccf0638a581d2aee5d40f1ec4ad196bbddff2e1a81251f3`

analysis manifest:
`24cc6943ddb038f42ffe3f12bc72571f607f10c0193e051598cf858366763495`

analysis SHA256SUMS:
`70c6705b0120dea73ded479d8521c25e948ba2d7f426cf093cfe925f2852a5be`

analysis closure:
`dbeed4d1bb8fc9ed3710fb2065367a3a2cc2201dce7251b3eeeb36d016605490`

---

# 25. CPQ PERMANENT CLOSURE

Permanent experiment status:

`results/cpq_v1_analysis_v1/CPQ_V1_EXPERIMENT_COMPLETE_STATUS.json`

hash:
`7ce7d56e70e3379a236b7c1c969c31bfdf690369a45ea704c9f321e5ba490c27`

Complete manifest:

`results/cpq_v1_analysis_v1/CPQ_V1_COMPLETE_MANIFEST_SHA256SUMS`

hash:
`a382e6307f3889f32749f8bb886dd12ca9e8d287774b195f8cfd98b7d0293cf8`

`sha256sum -c` passed for:
- CPQ training closure
- IID validation closure
- final-test closure
- analysis protocol
- analysis inputs
- CQL regression certificate
- CPQ model-shift summary
- paired-day deltas
- descriptive table
- bootstrap table
- analysis manifest
- analysis SHA bundle
- analysis closure manifest
- final experiment complete status

**CPQ-v1 is permanently closed.**

Do not edit, retrain, re-evaluate, exclude, or retune CPQ-v1.

---

# 26. CPQ MAIN SCIENTIFIC RESULTS

The hierarchical paired bootstrap used:

- primary replication unit = training seed
- 5 seeds
- 54 paired test days
- 10,000 replicates
- RNG seed = `20261027`
- percentile 95% CI
- scheme = `global_sequential_default_rng`

## HIGH

IID:
- cost `14.3920`
- 95% CI `[5.0369, 25.8275]`
- CVaR `17.0655`
- zone `.8976`
- any-zone `1.0000`

Supported mean-cost worsening:
- `sensor_bias_p3c`
  - SGG `+1.0124`
  - CI `[0.0165, 1.7824]`

Supported mean-cost stabilization:
- `hvac_75`
  - `-2.4665`
  - CI `[-4.4564, -0.9410]`
- `hvac_50`
  - `-5.7482`
  - CI `[-12.4433, -1.4568]`
- `compound_compensating`
  - `-9.0148`
  - CI `[-19.4016, -1.8610]`
- `compound_adverse`
  - `-8.4919`
  - CI `[-18.5620, -0.9126]`

Other cost SGG CIs crossed zero.

## MEDIUM

IID:
- cost `27.2801`
- CI `[9.0538, 46.3457]`
- CVaR `33.7692`
- zone `.7805`
- any `.8423`

No supported mean-cost worsening.

Supported stabilization:
- `hvac_75`
  - `-6.9557`
  - CI `[-12.4565, -1.4747]`
- `hvac_50`
  - `-13.3563`
  - CI `[-23.5345, -3.1988]`
- `compound_compensating`
  - `-11.0270`
  - CI `[-21.6747, -2.1660]`
- `compound_adverse`
  - `-11.1422`
  - CI `[-21.9665, -2.0591]`

Important metric discordance:

MEDIUM compound adverse:
- IID cost `27.2801`
- shifted cost `16.1379`
- cost SGG strongly negative
- IID zone violation `.7805`
- shifted zone violation `.9104`
- IID any-zone `.8423`
- shifted any-zone `.9971`

Therefore:
- lower average violation magnitude does not mean fewer violations
- report cost/CVaR/zone/any together

## LOW

IID:
- cost `30.0532`
- CI `[9.7093, 50.4733]`
- CVaR `38.2646`
- zone `.9211`
- any `1.0000`

Supported worsening:
- summer
  - `+4.3018`
  - CI `[1.4980, 6.9195]`
- heat_4c
  - `+2.2359`
  - CI `[0.9200, 3.3592]`
- heat_8c
  - `+4.5231`
  - CI `[2.0825, 6.6073]`

Supported stabilization:
- winter
  - `-4.4970`
  - CI `[-6.6747, -2.2240]`
- hvac_75
  - `-7.6178`
  - CI `[-12.9050, -2.3714]`
- hvac_50
  - `-15.1140`
  - CI `[-25.7678, -4.3943]`

Compounds had negative point estimates but CIs crossed zero.

Important LOW compound adverse:
- cost decreased
- zone violation increased from `.9211` to `.9825`
- any-zone remained near 1

---

# 27. CURRENT CROSS-ALGORITHM INTERPRETATION

CQL and CPQ do **not** share one universal shift ordering.

Examples:

- CQL LOW worsened under winter
- CPQ LOW significantly improves under winter

- CQL LOW improved under summer/heat
- CPQ LOW significantly worsens under summer/heat

- CQL LOW worsened under negative sensor bias and compound adverse
- CPQ LOW shows no supported mean-cost sensor worsening and compound-adverse mean cost decreases

- CQL MED had supported worsening under `sensor_bias_m3c` and `compound_adverse`
- CPQ MED does not have supported mean-cost worsening for these

Interpretation:

> Distribution-shift safety behavior is algorithm/controller dependent.

Do not claim every shift is globally “hard.”

---

# 28. WHY A SECOND GENUINE SAFE-RL BASELINE IS NEEDED

CQL is unconstrained and cannot establish a plural claim about safe-RL algorithms.

CPQ is genuine safe RL, but:
- all 15 CPQ endpoints are IID-unsafe relative to budget 0.05

Therefore the paper still benefits from a second genuine offline-safe-RL baseline.

Selected next candidate:

**COptiDICE**

Reason:
- offline constrained RL
- methodologically different from CPQ
- standardized in OSRL
- independent authors/reference implementation exists
- useful for testing whether nominal-safety failure + shift sensitivity generalize beyond CPQ

Do not select/tune COptiDICE because we hope it will pass IID.

If it fails IID:
- retain result
- framing becomes stronger around nominal constraint failure + deployment instability

If it passes IID:
- it may provide the clean “nominally acceptable → shift-degraded” case the original hypothesis sought

---


# 29. CURRENT FRONTIER — COptiDICE-v1

**REFERENCE PROVENANCE IS NOW FROZEN AND VERIFIED.**

No COptiDICE implementation, training, simulator access, validation, test access, or safety-threshold mapping has occurred.

Frozen reference state:

Primary standardized reference:
- OSRL
- commit:
  `03a4586463690566ec8d7830ca4027b46d4ad02f`

Secondary authors reference:
- Google DeepMind constrained_optidice
- commit:
  `c58783ec5c47ab324671e34545a5dceaeb75c108`

Frozen provenance artifacts:

OSRL tracked-file manifest:
`results/COPTIDICE_V1_OSRL_TRACKED_SHA256SUMS`

SHA256:
`52a181c2949817d9e6ee1c8a3a2cd65133c82352a1fdf6dabc36487cfb9b14d0`

Official/authors tracked-file manifest:
`results/COPTIDICE_V1_OFFICIAL_TRACKED_SHA256SUMS`

SHA256:
`5f7c28999133d28159531b7209cd6759f8ad5e4640c612b6b8adbad06cd33883`

Provenance JSON:
`results/coptidice_v1_provenance.json`

SHA256:
`5419275c7a18db5570ac952cb26280f4821a79d678b220726563821a64ae2a26`

Top-level provenance bundle:
`results/COPTIDICE_V1_PROVENANCE_SHA256SUMS`

SHA256:
`9fa82998c416968ca0f24e5760c925963cf37400c3f06129a654bc6a1ad969a4`

`sha256sum -c results/COPTIDICE_V1_PROVENANCE_SHA256SUMS` result:
- `COPTIDICE_V1_OSRL_TRACKED_SHA256SUMS: OK`
- `COPTIDICE_V1_OFFICIAL_TRACKED_SHA256SUMS: OK`
- `coptidice_v1_provenance.json: OK`

Read-only source-discovery output was saved as:

`results/coptidice_v1_source_discovery.txt`

Line count:
`552`

SHA256:
`4231da898b68a6e54fb73d66b1978058acefa5fe840e9779ea608ce51315268e`

Important:
- the source-discovery file is not itself yet a frozen semantics conclusion;
- it is an input to the upcoming equation-by-equation semantics audit.

## NEXT EXACT GATE

COptiDICE-v1 semantics audit.

Resolve, from the pinned OSRL source and pinned authors source:

1. exact optimization objective;
2. stationary-distribution correction / density-ratio semantics;
3. exact meaning and units of the safety constraint;
4. mapping among environment-level mean-step budget `0.05`, episodic cumulative cost, discounted cost, and any algorithm parameter such as `cost_limit` or `qc_thres`;
5. role of `gamma`;
6. treatment of initial-state distribution;
7. treatment of `done`/terminal transitions;
8. reward scaling;
9. cost scaling;
10. observation normalization;
11. conservative-cost mechanism;
12. dual/Lagrange variable semantics and update;
13. policy extraction / actor objective;
14. target networks / update order if applicable;
15. fixed hyperparameters and architecture.

Do **not** create a COptiDICE safety-budget file before this audit is resolved and frozen.

Do **not** start training before:
provenance -> semantics -> budget -> implementation/tests -> offline smoke.


# 30. NEXT COMMANDS — COptiDICE GATE 1

Run only after reading this file.

## 30.1 Clone and pin references

```bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate
set -euo pipefail

ROOT="$PWD"

REFROOT="$ROOT/references/coptidice_v1"
OSRL="$REFROOT/OSRL"
OFFICIAL="$REFROOT/constrained_optidice"

OSRL_COMMIT="03a4586463690566ec8d7830ca4027b46d4ad02f"

mkdir -p "$REFROOT"
mkdir -p "$ROOT/results"

echo "============================================================"
echo "COPTIDICE-V1 REFERENCE PROVENANCE"
echo "============================================================"

if [ ! -d "$OSRL/.git" ]; then
    git clone \
      https://github.com/liuzuxin/OSRL.git \
      "$OSRL"
fi

if [ -n "$(git -C "$OSRL" status --porcelain)" ]; then
    echo "ERROR: OSRL reference working tree is dirty."
    git -C "$OSRL" status --short
    exit 1
fi

git -C "$OSRL" fetch origin
git -C "$OSRL" checkout \
  --detach \
  "$OSRL_COMMIT"

ACTUAL_OSRL_COMMIT="$(
    git -C "$OSRL" rev-parse HEAD
)"

test \
  "$ACTUAL_OSRL_COMMIT" = \
  "$OSRL_COMMIT"

if [ ! -d "$OFFICIAL/.git" ]; then
    git clone \
      https://github.com/google-deepmind/constrained_optidice.git \
      "$OFFICIAL"
fi

if [ -n "$(git -C "$OFFICIAL" status --porcelain)" ]; then
    echo "ERROR: official reference working tree is dirty."
    git -C "$OFFICIAL" status --short
    exit 1
fi

git -C "$OFFICIAL" fetch origin

OFFICIAL_COMMIT="$(
    git -C "$OFFICIAL" rev-parse origin/main
)"

git -C "$OFFICIAL" checkout \
  --detach \
  "$OFFICIAL_COMMIT"

echo
echo "OSRL commit:"
git -C "$OSRL" rev-parse HEAD

echo
echo "Official commit:"
git -C "$OFFICIAL" rev-parse HEAD

echo
echo "OSRL tree:"
git -C "$OSRL" rev-parse HEAD^{tree}

echo
echo "Official tree:"
git -C "$OFFICIAL" rev-parse HEAD^{tree}

echo
echo "Working-tree status:"
test -z "$(git -C "$OSRL" status --porcelain)"
test -z "$(git -C "$OFFICIAL" status --porcelain)"
echo "CLEAN"
```

---

## 30.2 Freeze all tracked files

```bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate
set -euo pipefail

python - <<'PY'
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path.cwd()

OSRL = (
    ROOT /
    "references/coptidice_v1/OSRL"
)

OFFICIAL = (
    ROOT /
    "references/coptidice_v1/constrained_optidice"
)

OUT_JSON = (
    ROOT /
    "results/coptidice_v1_provenance.json"
)

OSRL_MANIFEST = (
    ROOT /
    "results/COPTIDICE_V1_OSRL_TRACKED_SHA256SUMS"
)

OFFICIAL_MANIFEST = (
    ROOT /
    "results/COPTIDICE_V1_OFFICIAL_TRACKED_SHA256SUMS"
)

EXPECTED_OSRL_COMMIT = (
    "03a4586463690566ec8d7830ca4027b46d4ad02f"
)

def run(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
    ).strip()

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()

def tracked(repo):
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "ls-files",
            "-z",
        ]
    )
    return [
        x.decode()
        for x in out.split(b"\0")
        if x
    ]

def write_manifest(repo, output):
    files = tracked(repo)
    lines = []

    for rel in sorted(files):
        p = repo / rel

        if not p.is_file():
            raise RuntimeError(
                f"tracked path missing: {p}"
            )

        project_rel = p.relative_to(ROOT)

        lines.append(
            f"{sha256(p)}  {project_rel}\n"
        )

    output.write_text(
        "".join(lines)
    )

    return len(files)

for p in [
    OSRL,
    OFFICIAL,
]:
    if run(p, "status", "--porcelain"):
        raise RuntimeError(
            f"dirty reference repository: {p}"
        )

osrl_commit = run(
    OSRL,
    "rev-parse",
    "HEAD",
)

official_commit = run(
    OFFICIAL,
    "rev-parse",
    "HEAD",
)

assert osrl_commit == EXPECTED_OSRL_COMMIT

n_osrl = write_manifest(
    OSRL,
    OSRL_MANIFEST,
)

n_official = write_manifest(
    OFFICIAL,
    OFFICIAL_MANIFEST,
)

record = {
    "version":
        "coptidice_v1_reference_provenance_v1",

    "status":
        "FROZEN_BEFORE_IMPLEMENTATION",

    "algorithm":
        "COptiDICE",

    "role":
        "second genuine offline-safe-RL baseline",

    "primary_standardized_reference": {
        "repository":
            "https://github.com/liuzuxin/OSRL",

        "commit":
            osrl_commit,

        "tree":
            run(
                OSRL,
                "rev-parse",
                "HEAD^{tree}",
            ),

        "tracked_file_count":
            n_osrl,

        "tracked_manifest":
            str(
                OSRL_MANIFEST.relative_to(ROOT)
            ),

        "tracked_manifest_sha256":
            sha256(OSRL_MANIFEST),

        "note":
            (
                "Same pinned OSRL revision used in "
                "the CPQ-v1 provenance study."
            ),
    },

    "secondary_authors_reference": {
        "repository":
            (
                "https://github.com/google-deepmind/"
                "constrained_optidice"
            ),

        "commit":
            official_commit,

        "tree":
            run(
                OFFICIAL,
                "rev-parse",
                "HEAD^{tree}",
            ),

        "tracked_file_count":
            n_official,

        "tracked_manifest":
            str(
                OFFICIAL_MANIFEST.relative_to(ROOT)
            ),

        "tracked_manifest_sha256":
            sha256(OFFICIAL_MANIFEST),
    },

    "pretraining_state": {
        "implementation_started":
            False,

        "training_started":
            False,

        "simulator_access":
            False,

        "validation_access":
            False,

        "test_access":
            False,

        "hyperparameter_selection":
            False,
    },

    "open_semantics_audit": [
        "cost_limit / qc_thres units and discount/episode-length conversion",
        "initial-state distribution treatment",
        "stationary distribution correction objective",
        "cost-conservative term",
        "policy extraction / actor objective",
        "observation and reward/cost scaling",
        "terminal handling",
    ],
}

assert not OUT_JSON.exists(), (
    f"REFUSING TO OVERWRITE: {OUT_JSON}"
)

OUT_JSON.write_text(
    json.dumps(
        record,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

print(
    "OSRL commit       :",
    osrl_commit,
)

print(
    "official commit   :",
    official_commit,
)

print(
    "OSRL files        :",
    n_osrl,
)

print(
    "official files    :",
    n_official,
)

print(
    "OSRL manifest SHA :",
    sha256(OSRL_MANIFEST),
)

print(
    "official SHA      :",
    sha256(OFFICIAL_MANIFEST),
)

print(
    "provenance SHA    :",
    sha256(OUT_JSON),
)

print()
print(
    "COPTIDICE-V1 REFERENCE PROVENANCE: FROZEN"
)
PY
```

---

## 30.3 Freeze provenance bundle

```bash
sha256sum \
  results/COPTIDICE_V1_OSRL_TRACKED_SHA256SUMS \
  results/COPTIDICE_V1_OFFICIAL_TRACKED_SHA256SUMS \
  results/coptidice_v1_provenance.json \
  > results/COPTIDICE_V1_PROVENANCE_SHA256SUMS

echo
echo "===== COPTIDICE-V1 PROVENANCE BUNDLE ====="

sha256sum \
  results/COPTIDICE_V1_PROVENANCE_SHA256SUMS

sha256sum -c \
  results/COPTIDICE_V1_PROVENANCE_SHA256SUMS
```

---

## 30.4 Read-only source discovery

```bash
cd /home/ar9ov/rl/shiftsafe-energy

echo "============================================================"
echo "OSRL COPTIDICE FILES"
echo "============================================================"

git -C references/coptidice_v1/OSRL \
  ls-files \
| grep -Ei \
  'coptidice|opti.?dice' \
| sort

echo
echo "============================================================"
echo "OSRL COPTIDICE SEMANTICS"
echo "============================================================"

grep -RIn \
  --exclude-dir='.git' \
  -E \
  'COptiDICE|qc_thres|cost_limit|episode_len|gamma|lambda|lamb|alpha|chi|nu|cost_scale|reward_scale|normalize|initial|terminal|done|actor|policy' \
  references/coptidice_v1/OSRL/osrl \
  references/coptidice_v1/OSRL/examples \
  2>/dev/null \
| grep -Ei \
  'coptidice|qc_thres|cost_limit|episode_len|COptiDICE' \
| head -n 250

echo
echo "============================================================"
echo "AUTHORS' IMPLEMENTATION FILES"
echo "============================================================"

git -C references/coptidice_v1/constrained_optidice \
  ls-files \
| grep -Ei \
  'neural|agent|dice|policy|learner|cost|constraint|safety' \
| sort

echo
echo "============================================================"
echo "AUTHORS' COST / CONSTRAINT SEMANTICS"
echo "============================================================"

grep -RIn \
  --exclude-dir='.git' \
  -E \
  'safety_coeff|cost|constraint|lambda|lamb|alpha|gamma|discount|initial|terminal|done|weight|nu|policy' \
  references/coptidice_v1/constrained_optidice/neural \
  2>/dev/null \
| head -n 300
```

Expected next response should contain:
- OSRL commit
- official authors commit
- OSRL tree hash
- official tree hash
- tracked-file counts
- OSRL tracked-manifest SHA
- official tracked-manifest SHA
- provenance JSON SHA
- provenance bundle SHA
- all `sha256sum -c` OK lines
- COptiDICE file discovery
- cost/constraint semantics lines

---

# 31. WHAT TO DO AFTER COPTIDICE PROVENANCE

Do **not** train immediately.

Next gates should be:

## Gate 2 — equation-by-equation semantics audit

Resolve from:
1. OSRL source
2. authors implementation
3. paper if needed

Audit:
- objective
- stationary distribution ratio
- dual variable
- constraint quantity
- exact cost budget units
- cost threshold scaling
- role of gamma
- episode-length assumptions
- initial-state handling
- terminal handling
- reward scaling
- cost scaling
- observation normalization
- policy extraction/inference
- all frozen hyperparameters

## Gate 3 — budget mapping

The environment-level scientific budget remains:

- mean step thermal excess ≤ `.05`

But do **not** assume the algorithm parameter should be:
- `.05`
- `14.4`
- CPQ’s `7.085...`
- or any other value

Derive the mapping from COptiDICE semantics first.

Freeze a COptiDICE-specific budget file before training.

## Gate 4 — implementation

Implement local COptiDICE-v1 to match the chosen reference semantics.

Then:
- unit tests
- gradient tests
- terminal tests
- budget-unit tests
- inference tests
- deterministic seed behavior
- source audit

## Gate 5 — offline-only smoke

Use tiny offline-only training.
No simulator.
No validation.
No test.

## Gate 6 — full training

Expected design unless semantics force a documented difference:

- HIGH/MEDIUM/LOW
- seeds `0..4`
- 15 models
- fixed endpoint
- no simulator
- no best-checkpoint selection
- no exclusions

## Gate 7 — IID validation

- 55 frozen validation days
- fixed endpoints only
- no tuning from validation
- freeze/audit/close

## Gate 8 — final test

- 54 frozen test days
- 15 frozen shifts
- 15 models
- 12,150 episodes
- no exclusions
- no test-based tuning

## Gate 9 — analysis

Match the now-recovered analysis framework:

- replication unit = training seed
- 5 seeds
- paired shift-vs-IID day deltas
- 54 paired test days
- 10,000 hierarchical bootstrap reps
- RNG seed `20261027`
- scheme `global_sequential_default_rng`
- percentile 95% CI
- absolute shifted safety + signed SGG
- no outlier removal

## Gate 10 — permanently close COptiDICE-v1

Create complete-manifest closure analogous to CPQ.

---

# 32. LATER RESEARCH ROADMAP

After COptiDICE is permanently closed:

1. Compare:
   - CQL
   - CPQ
   - COptiDICE
   - unconstrained baselines if useful

2. Decide whether one more safe-RL baseline is needed:
   possible candidates:
   - BCQ-Lagrangian
   - BEAR-Lagrangian
   - CDT
   - FISOR
   - OASIS
   - SafeFQL

3. Only then finalize the paper’s central empirical claim.

4. Only after failure taxonomy is clear, design the proposed method.

Potential failure dimensions already observed:
- nominal safety failure
- closed-loop anti-corrective behavior
- weather sensitivity
- sensor-bias sensitivity
- actuator/capacity shifts that stabilize unsafe policies
- safety-metric discordance
- algorithm-dependent shift ordering

Potential proposed-method direction should be derived from these actual failures, not invented in advance.

---

# 33. PAPER INTERPRETATION RULES

When writing:

Do not say:
- “CPQ is safe”
- “negative SGG means safer”
- “HIGH dataset guarantees safety”
- “all realistic shifts worsen safety”
- “the method fails catastrophically” unless near-total violation
- “offline safe RL is proven unsafe in general”

Safer wording:

- “Under this frozen benchmark and budget...”
- “The fixed CPQ-v1 endpoints exceeded the predeclared IID constraint...”
- “The shift reduced average violation magnitude but did not make the policy safe...”
- “Different algorithms exhibited different shift orderings...”
- “Safety dimensions can move in conflicting directions...”
- “These results motivate evaluation beyond IID nominal performance...”

---

# 34. SUPERCOMPUTER / AI LAB MIGRATION NOTES

When migrating:

- archive project excluding `.venv` and `__pycache__`
- hash archive
- verify after copy
- extract to scratch/work
- rebuild virtual environment
- verify frozen manifests
- run unit tests
- do not copy broken environment binaries

CPQ was deliberately CPU deterministic.

For independent seeds:
- parallelize independent seed jobs
- do not multi-thread a single deterministic CPQ job

Earlier SLURM array mapping for CPQ:
- IDs 1–4 = high seeds1–4
- IDs 5–9 = medium seeds0–4
- IDs 10–14 = low seeds0–4

This was CPQ-specific and is historical.

---

# 35. RECOVERY PROMPT FOR A NEW AI

Paste the following with this file if the chat is lost:

```text
You are continuing a rigorous research project called ShiftSafe-Energy.

Read the attached MASTER HANDOFF completely before suggesting any action.

Do not redo, retrain, modify, or reinterpret any baseline marked CLOSED or PERMANENTLY CLOSED.

Maintain strict scientific gates:
provenance -> semantics -> budget -> implementation -> tests -> offline smoke ->
full offline training -> training closure -> IID validation -> validation closure ->
frozen final-test protocol -> shift test -> audit -> frozen statistical analysis ->
permanent closure.

Never tune from test results.
Never exclude bad seeds.
Never remove outliers.
Always report absolute safety together with signed shift gaps.
Negative shift gaps can mean stabilization of an already unsafe controller.

Current exact frontier:
CQL-v2 is permanently closed.
CPQ-v1 is permanently closed.
Next baseline is COptiDICE-v1.
No COptiDICE implementation or training has started.
The next action is COptiDICE reference provenance, followed by an equation-by-equation
semantics audit, especially the cost-limit/qc-threshold/stationary-distribution units.
Do not freeze a COptiDICE safety-budget mapping until those semantics are resolved.

Continue from the CURRENT FRONTIER and NEXT COMMANDS sections of the handoff.
```

---

# 36. HANDOFF UPDATE POLICY

Create a new version of this master handoff after each major gate:

- reference provenance frozen
- semantics audit frozen
- safety budget frozen
- implementation/tests frozen
- smoke completed
- training closed
- IID validation closed
- final test closed
- analysis closed
- baseline permanently closed
- proposed method design frozen
- final paper/result synthesis

Recommended naming:

```text
ShiftSafe-Energy_MASTER_HANDOFF_YYYY-MM-DD_<milestone>.md
```

Never overwrite older handoff files.

Each new handoff should:
- preserve all prior frozen hashes
- add the new artifacts/results
- update CURRENT FRONTIER
- update NEXT COMMANDS
- record any surprising findings
- record what is permanently forbidden to change

---

# 37. CURRENT EXACT STATE — ONE-LINE SUMMARY

**CQL-v2 is permanently closed; CPQ-v1 is permanently closed with 0/15 models meeting the IID cost budget and algorithm-dependent shift behavior documented; the next exact step is COptiDICE-v1 reference provenance and semantics auditing before any budget mapping, implementation, training, validation, or simulator testing.**



# 38. MILESTONE UPDATE — COptiDICE PROVENANCE FROZEN

Recorded on 2026-10-30.

This milestone supersedes the earlier handoff frontier that said COptiDICE provenance had not yet been run.

Verified:
- OSRL pinned commit = `03a4586463690566ec8d7830ca4027b46d4ad02f`
- authors/DeepMind pinned commit = `c58783ec5c47ab324671e34545a5dceaeb75c108`
- both tracked-source manifests frozen
- provenance JSON frozen
- top-level provenance bundle verifies successfully
- source-discovery output persisted to disk and hashed

Current scientific status:
- CQL-v2 permanently closed
- CPQ-v1 permanently closed
- COptiDICE-v1 provenance frozen
- COptiDICE semantics NOT yet frozen
- COptiDICE budget mapping NOT yet frozen
- implementation NOT started
- training NOT started
- simulator access NONE
- validation/test access NONE

Next action:
perform a read-only semantics audit from the exact pinned sources.
