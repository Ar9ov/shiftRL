# ShiftSafe-Energy — Stage 14B V3-AE Normalization Source Review
**Dated:** 2026-11-04  
**Status:** SOURCE AUDIT; NORMALIZED CCAC RETRAIN NOT RUN; OUTCOME UNVERIFIED  
**Repo on user's workstation:** `~/rl/shiftsafe-energy`  
**Input:** `SHIFTSAFE_V3AE_NORMALIZATION_SOURCE_PACKET_v1.zip` (36 files; all hashes checked against manifest in current analysis environment)

## Scope and evidence

Source ZIP includes the original V3-AE run file (`tools/run_ccac_v3ae_anchored_integrated_candidate.py`, 1,263 lines); the pinned V3M and V3AD sources matching their V3-AE expected SHA-256 values; the BC implementation; two delta-blend result sets; and one BC normalizer ablation. Source ZIP does **not** include `tools/run_ccac_v3o_ongoing_bc_actor_pilot.py` or the pinned `references/shiftsafe_v1/CCAC/OSRL/osrl/algorithms/ccac.py` and related `osrl/common` modules. The prior Stage 14 collector omitted these; do not infer they are missing locally.

Important distinctions: every numerical result below is from user-provided logs/artifacts, not new simulator execution. This check has **not** executed CCAC training, BOPTEST, or a new evaluation.

## What source inspection actually established

1. `src/shiftsafe/ccac_adapter.py::load_ccac_dataset` preserves raw observation tensors; it does not normalize them.
2. `tools/run_ccac_v3m_cost_lr_actor_pilot.py::build_model` passes `state_min`/`state_max` to reference CCAC constructor, but the reference code is not in this packet. Whether those fields are used for *any internal transformation* is therefore **unverified**.
3. V3-AE lines roughly 615–646 make `obs`, `next_obs`, action tensors, scaled reward/cost tensors, and scaled remaining-budget κ; κ has initial value `14.4/288 = 0.05` in the existing rollout script.
4. V3-AE loads an existing **raw-space pretrained** CVAE and OOD classifier through `v3m.load_frozen_generator`, and freezes them through `v3m.refreeze_generator`. Both are involved in the cost critic OOD term. Replacing `obs` with normalized values alone would likely make their input/output representation inconsistent with the old pretrained weights.
5. V3-AE's warm start calls `v3o.bc_warmstart`, whose source is **not included**; this is another critical feature-interface dependency.
6. The actor, lagged actor, reward critic and target critic, cost critic and target critic, CVAE, classifier, κ-dependent dual networks, and Monte Carlo calibration must preserve compatible meanings. In particular, no whitening of κ or raw thermal cost is authorized without a separate methodological justification.
7. No defensible *runnable* normalized CCAC patch can be verified with the present archive alone. Do not invent upstream class interfaces or quietly alter the frozen pretrained generator.

## User-observed experiment summaries

### Residual blend, one training candidate, ten IID development seeds (3–12)

| Policy | Mean raw cost | Budget passes | Mean return | Worse-cost seeds vs original BC |
|---|---:|---:|---:|---:|
| Original BC | 41.068 | 6/10 | -463.0 | reference |
| δ=0.001 | 53.135 | 6/10 | -525.0 | 5 |
| δ=0.003 | 72.767 | 5/10 | -626.5 | 6 |
| δ=0.01 | 96.703 | 4/10 | -778.4 | 8 |
| δ=0.02 | 132.972 | 2/10 | -1061.2 | 10 |
| δ=0.05 | 492.617 | 0/10 | -2290.4 | 10 |
| δ=0.1 | 419.116 | 0/10 | -2117.0 | 9 |
| Unrestricted V3-AE | 134.520 | 0/10 | -1370.3 | 9 |
| Thermostat kp=0.25 | 0.000 | 10/10 | -190.5 | 0 |

All residual δ values rejected under the preregistered *no worse than original BC for any seed and better mean return* rule. Mean cost increases monotonically for δ=0 to 0.05, but the larger points are **nonmonotonic**. None of the seed cohorts is independently pristine; treat as development/diagnostic evidence.

### BC normalization ablation, ten IID development seeds (3–12)

| Measure | Newly retrained normalized BC | Newly retrained raw BC |
|---|---:|---:|
| Training MSE | 0.016386 | 0.02136 |
| Training MAE | 0.032681 | 0.06564 |
| Mean episode raw comfort cost | 3.58 | 508.70 |
| Episode budget passes | 9/10 | 0/10 |
| Mean episode return | -280.2 | -2384.5 |

The ablation met its declared criterion (at least two fewer passes for raw plus higher mean cost). **It tests BC, not CCAC.** The original normalized BC passed only 6/10, while the new normalized BC passed 9/10. Their normalizer SHA-256 is identical (`51d8bd80292c7cd0cc252fdb35b5b44516c21b9981075a1a7e176d1bcb1b7910`), but the new normalized BC model has a different checkpoint hash (`65a4783e0b4b77dfaef400b9adc568d1b29ba4d48f5e144ec20e06c4b27e8e49` vs original `8fec3f5e30b7b74976a5d954730998bff82dcee9e9cccf5d486c324316496cf7`). The user observed maximum absolute parameter difference `0.08928`. Training histories are close for early epochs, diverging later. Cause **unverified**, and numerical nondeterminism is only a possible explanation.

## Next experiment — allowed only after full source inspection

**Do not execute a normalize-all-inputs retrain.** First inspect missing V3-O warm-start source and upstream CCAC internals (`CCAC`, `actor`, `critic`, `cost_critic`, `CVAE`, `classifier`). Establish the exact transformations, including OOD synthetic sample generation and the classifier input format. One possible design is to keep the pretrained generator/classifier on raw-space data while learning actor/critic branches with normalizer adapters; another is to retrain the generator/classifier consistently. Neither approach can be validated from current packet. Choosing one must be recorded before evaluating outcomes.

If an implementation is verified, freeze: train dataset SHA (`4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce`); training seed 0; cost units/κ (14.4 raw budget; 1/288 cost scale); stage V3-AE baseline; original frozen checkpoints; all existing controller evidence. Save as new scripts and new result directory. Check that `κ` still means residual source-budget, behavior OOD rate is plausible, internal synthetic `s,a` are in matching coordinates, all actor/critic paths use identical features at train and rollout, and the weights of original frozen CVAE and classifier remain unchanged if reused.

**Comparators**: raw original V3-AE, original BC, newly trained normalized BC (9/10), thermostat kp=0.25 (10/10; cost 0). A normalized CCAC cannot claim an RL value-add merely from beating the original weaker BC. Pre-register minimum no-worse safety and higher reward than the strong thermostat baseline before seeing results. Existing seeds 3–12 are development seeds; an untouched validation cohort needs a provenance audit, not merely new seed numbers.

### Publication status

This branch is a supplementary RL failure-mode/normalization investigation. The separate Stage 13 deterministic capacity-gating preprint remains **internal 12-page proof, not approved and not submitted**. The Stage 5 developed findings are not validated on an independent simulator. Do not conflate the two manuscripts or treat improved normalized BC as new ShiftSafe V1-G safety evidence. BOPTEST remains paused. Independent test-day contamination concerns remain.

## Immediate local follow-up

Install the separate Stage 14B source collector under `audits/rl_v3ae/scripts/`. Run it **once** to generate only the missing source supplement, inspect archive contents, then upload that ZIP for a complete architectural review. The script refuses overwrite, verifies V3-O/V3-M/V3-AD pinned SHA, checks BC training dataset provenance when metadata is available, reads only allowlisted source trees, and does not import or run any ML/training modules.

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
python -B audits/rl_v3ae/scripts/collect_v3ae_missing_sources.py \
  --repo "$PWD" \
  --out "$PWD/audits/rl_v3ae/evidence/SHIFTSAFE_V3AE_SOURCE_SUPPLEMENT_v1.zip"
```

**Handoff status:** `PINNED_SOURCE_PARTIAL; NORMALIZED_RETRAIN_NOT_RUN; NOT_RELEASE_READY`.
