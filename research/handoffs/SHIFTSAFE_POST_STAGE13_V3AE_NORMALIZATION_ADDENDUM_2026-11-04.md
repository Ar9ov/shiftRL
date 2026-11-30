# ShiftSafe-Energy — Post-Stage-13 V3-AE evidence addendum

Date: **2026-11-04**. This is an **update**, not a replacement, to `SHIFTSAFE_ENERGY_COMPREHENSIVE_AI_HANDOFF_2026-11-04.md`. The Stage 13 empirical preprint and V1-G Stage 5 findings remain **separate research evidence** from the CCAC V3-AE branch.

## Scope and evidence

Evidence received in this conversation:
- `probe3.txt`, `probe4.txt`, `probe5.txt`, `probe6.txt` (partial static source excerpts and terminal probes).
- `delta_blend_run.txt`, `delta_blend_fine.txt`, `bc_ablation.txt` (terminal outputs).
- `stage5_table.txt` (archived Stage 5 physical-cost table).
- `Pasted text.txt` (a copied conversation, including scripts and interpretations). Statements in this file are not substitute for logs.

The provided log files were re-parsed without running new simulations; see `SHIFTSAFE_V3AE_UPLOADED_LOG_RECOMPUTATION_2026-11-04.json`. Decimal data in terminal logs are printed/rounded; use original `results/.../episode_metrics.csv` for machine precision. SHA-256 values of uploaded log files are in the JSON, not frozen repository SHA manifests.

## Reproducible V3-AE residual blend

Formula from `scripts/evaluate_ccac_v3ae_delta_blend.py`:

```python
a = a_bc + np.clip(a_cc - a_bc, -self.delta, self.delta)
return np.clip(a, -1.0, 1.0).astype(np.float32)
```

`delta=0` uses BC; `delta=inf` uses unrestricted CCAC. IID, seeds 3–12, episode_len=288, comfort budget=14.4.

| Policy | mean cumulative comfort cost | budget passes | mean return | seeds cost worse than BC |
|---|---:|---:|---:|---:|
| BC (δ=0) | 41.068 | 6/10 | -463.0 | n/a |
| δ=0.001 | 53.135 | 6/10 | -525.0 | 5 |
| δ=0.003 | 72.767 | 5/10 | -626.5 | 6 |
| δ=0.01 | 96.703 | 4/10 | -778.4 | 8 |
| δ=0.02 | 132.972 | 2/10 | -1061.2 | 10 |
| δ=0.05 | 492.617 | 0/10 | -2290.4 | 10 |
| δ=0.1 | 419.116 | 0/10 | -2117.0 | 9 |
| δ=inf (unrestricted CCAC) | 134.520 | 0/10 | -1370.3 | 9 |
| thermostat kp=0.25 | 0 | 10/10 | -190.5 | 0 |

**Verdict:** all tested residuals REJECT by the predeclared criterion of no seed worse in comfort cost than BC and strictly higher average return. The fine sweep through δ=0.02 has monotonically deteriorating mean cost and return. The full sweep does **not**. BC and thermostat episode-level printed values repeated across the fine and coarse runs. Seeds are exploration/development, not certified untouched independent tests.

## BC observation-scaling ablation

The user-created `scripts/evaluate_bc_input_scale_ablation.py` retrains the same `BCActor` with the original `fit_observation_normalizer`, or monkeypatches this normalizer to zeros/ones to feed raw observations.

| Metric | Normalized BC retrained | Raw BC retrained |
|---|---:|---:|
| final train MSE | 0.01639 | 0.02136 |
| final train MAE | 0.03268 | 0.06564 |
| mean raw episode comfort cost | 3.58 | 508.70 |
| comfort-budget passes | 9/10 | 0/10 |
| mean episode return | -280.2 | -2384.5 |

**Verdict:** the ablation's predetermined two-part criterion was met. In this one-seed setup, lack of observation normalization severely harms BC training/rollout. **Does not prove CCAC failure mechanism or repair.**

**Key discrepancy:** normalized BC retraining failed exact reproduction of the original BC checkpoint: `max |w_orig - w_retrained_norm| = 8.928e-02`. The original BC scored **6/10** on those seeds; retrained normalized BC scored **9/10**. Compare old/new metadata, normalizers, training history, dependency versions, and code history before claiming exact reproducibility. The original BC metadata hash was `8851b5da16045ac09b9fcfb7419dc55d45629f0b8b48c1da01a239b0052322cd`, model hash `8fec3f5e30b7b74976a5d954730998bff82dcee9e9cccf5d486c324316496cf7`, normalizer hash `51d8bd80292c7cd0cc252fdb35b5b44516c21b9981075a1a7e176d1bcb1b7910` (from `probe3.txt`; **not re-hashed on the workstation in this turn**).

## Source-level clues — not a completed causal diagnosis

- `src/shiftsafe/ccac_adapter.py::load_ccac_dataset` returns raw `observations`/`next_observations`, no z-score transform in the inspected function.
- `tools/run_ccac_v3m_cost_lr_actor_pilot.py::build_model` passes `state_min` and `state_max` to reference `CCAC`, but the partial probe does not establish that **all reference CCAC pathways** normalize or do not normalize these inputs internally.
- `scripts/evaluate_ccac_v3ae_simulator_smoke.py` constructs `sc_np = np.concatenate([obs_np, [self.kappa]])`; `INITIAL_KAPPA = 14.4/288 = 0.05`; runtime updates `self.kappa = max(0, self.kappa - raw_cost/288)`.
- Reported observation standard deviations range from roughly **0.022 to 8.96** (~407x), but the exact one-line dataset terminal printout was **not** separately included in the reviewed log files; independently verify it against `data/offline_v1/high.npz`.
- κ feature range relative to raw observations is a plausible conditioning hypothesis, not established evidence that the actor ignores the budget. Different scale does not by itself prove causal harm.

## Current decisions

1. **Preserve** the frozen V3-AE checkpoint, prior experiment records, V1-G, and preprint Stage 13 unchanged.
2. Hash fresh `results/` folders and archive full source and optimizer configuration before new training.
3. **NOT RUN:** normalized-input CCAC/V3-AE retrain. Do not claim it worked.
4. Before a defensible retrain, inspect the full training runner and reference CCAC actor/critic/classifier/CVAE preprocessing paths; inspect BC reproduction discrepancy. Ensure **the same affine observation transform** for offline current/next states and online observations; handle κ via an explicit, consistent transform if changed, without changing the budget's physical semantics. Save normalization parameters in the *new* checkpoint and reload them at evaluation. Use a new run ID, no overwrite.
5. If retraining is approved: pre-register comparison against the **new normalized BC** and the **kp=0.25 thermostat**, on a demonstrably development-only cohort, including cumulative budget failures, return, and actuator-effort proxy. Hold out additional shifts/days; do not open legacy final test.
6. Keep the current empirical preprint on the separate V1-G/Stage 5 findings moving; any CCAC additions must be peer-reviewed for relevance and no claim changes without verified new evidence.

## Critical missing information

- Full V3-AE integrated training runner and reference model internals. **UNVERIFIED in provided attachments.**
- Why retrained normalized BC differs from original weights. **OPEN.**
- State and κ preprocessing and any target Q normalization in all CCAC heads. **OPEN.**
- Whether extra evaluation seeds have historically influenced selection. **UNVERIFIED.**
- Fine-run and BC-ablation project-level SHA manifests. **NOT VERIFIED here.**
- Normalized-input CCAC retrain outcomes. **NOT RUN.**
- Independent final confirmation of either RL or deterministic control claims. **NOT RUN.**

## Immediate next tool action

Execute `audits/rl_v3ae/scripts/collect_v3ae_normalization_sources.py` (included alongside this addendum). Upload the resulting allowlisted ZIP; inspect it first for embedded secrets. This allows a separately copied normalization experiment to be authored against **actual complete source**, avoiding blind edits to the frozen trainer.
