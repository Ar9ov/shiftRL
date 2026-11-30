# ShiftSafe-Energy — Stage 4A Development-Only Capacity-Metadata Counterfactual

Date: 2026-11-04. **Completed**: source-pinned, 90-key CSV re-routing analysis. **NOT RUN**: new model training, simulator episodes, Stage 4B, final/holdout evaluation. Original controller and checkpoints remain unmodified in the *uploaded* source copies; the actual workstation's state needs local checking.

## Method / provenance

This is a **post hoc mechanism diagnostic**, not a pre-registered experiment, new trajectory generation, or independent confirmation. We independently loaded two frozen-development files, checked exact recorded SHA-256, matched 90 `(shift,seed)` pairs and verified V1-G's frozen recorded trajectories matched either V1-F d=0 or V1-F d=1 in all seven common scalar fields at 1e-6 absolute / 1e-8 relative tolerance. We then re-selected the matching complete recorded V1-F trajectory when changing only *reported* capacity.

- Frozen V1-F CSV: `results/shiftsafe_v1f_broad_deadband_validation_v1/episode_metrics.csv`; SHA-256 `a801dc6cc0036c6f9cf86635acc688f679ecc7fb3bb1bc648fefcef93f6306e6`.
- Frozen V1-G CSV: `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv`; SHA-256 `a1a25600e6e16fd8fe367139e720820396b2049c0413d086cd26eb0b239ceaf0`.
- 15 shift presets × six previously used validation seeds `[3,77,150,217,290,363]` = 90 keys.
- Budget exceedance criterion `cost_sum_raw > 14.4`.
- Energy measurement is an action-weighted HVAC effort proxy, **not metered electricity**.
- Reporting regimes: exact, +10%, +25%, −10%, −25%, and stale fixed 8000 W. Effective capacity and plant outcomes are kept unchanged.
- Selected recorded policy: `d=1` if reported capacity exceeds gate threshold, else `d=0`. For the uncertainty-aware alternative, the threshold is 4000 × (1+ε) W with ε=0.25.

### Outcome summary

| Reported-capacity condition | Original V1-G failures / 90 | 25%-bounded gate failures / 90 | Original mean paired proxy change vs anchor | 25%-bounded mean paired proxy change |
|---|---:|---:|---:|---:|
| Exact | 0 | 0 | −15.3299% | −15.3299% |
| +10% overreport | 11 | 0 | −17.6710% | −15.3299% |
| +25% overreport | 11 | 0 | −17.6710% | −15.3299% |
| −10% underreport | 0 | 0 | −15.3299% | −15.3299% |
| −25% underreport | 0 | 0 | −15.3299% | −14.0020% |
| Stale metadata fixed at 8000 W | 11 | 11 | −17.6710% | −17.6710% |

At +10% or +25%, low effective 4000 W capacity is misreported above the original threshold, activating the `d=1` branch in all 18 low-capacity cases and reproducing V1-F's 11 compound-shift failures. The bounded 25%-uncertainty gate requires `P_report > 5000 W`; thus it stays at `d=0` for the low-capacity cases as long as the overreport bound is satisfied. A stale 8000 W report violates the bound and breaks both gates on this cohort.

### Mathematical scope of the proposed guard

If `P_report <= (1+ε) P_true` and the gate activates only when `P_report > (1+ε) × 4000`, then a plant with `P_true <= 4000` cannot activate the deadband. This is **only a routing invariant under a specified bound**, not a formal guarantee of occupant comfort, energy optimality, or successful handling of unbounded capacity faults. Threshold adjustment is a routine robust-control idea and is NOT by itself a verified algorithmic novelty.

### Threats / limits

1. This is the SAME development cohort used to design V1-G. No independent outcome estimate or statistical safety guarantee follows.
2. New reported-capacity metadata is **not** injected into a new simulator. The equivalence is exact for the source's per-episode gate based solely on the metadata; it is not evidence for online time-varying telemetry, recovery delays, unknown dynamics, or physical actuator miscalibration.
3. Both the old and proposed gate revert to the anchor when metadata meets the relevant bound. The 25% bound is a scenario assumption, not measured estimator coverage.
4. The threshold and ε values are not validated for different HVAC plants or building models.
5. No inference that the policy is a new offline-RL optimizer: V1-G and Stage 4A selectors are deterministic rule-based routing atop the frozen estimator.

### What changes the publication claim

The stronger paper question is **what happens when the actuation-authority information required by a capacity-gated controller is wrong?** The observed 11/90-to-0/90 contrast is a post hoc counterfactual, not a new independent controller result. It motivates **Stage 4B: new development-only simulations**, followed by a genuinely locked final evaluation and independent building benchmark if feasible.

## Reproduction

After extracting into the existing project root, existing precomputed CSVs are at `results/shiftsafe_stage4_metadata_counterfactual_v1/`. To recompute without overwriting them:

```bash
cd ~/rl/shiftsafe-energy
python -B audits/v1g/scripts/shiftsafe_stage4_capacity_metadata_counterfactual.py \
  --repo "$PWD" \
  --out "$PWD/results/shiftsafe_stage4_metadata_counterfactual_local_v1"
python -m unittest discover -s tests -p test_stage4_capacity_metadata.py -v
```

Precomputed CSV output: 2700 derived rows (six reporting regimes × five routing rules × 90 existing episodes), 30 summary rows. The CLI refuses to overwrite prior output and refuses input CSVs whose hashes differ from the pinned originals.
