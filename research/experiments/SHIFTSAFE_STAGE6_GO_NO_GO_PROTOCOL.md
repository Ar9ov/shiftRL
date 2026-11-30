# ShiftSafe Stage 6 — fastest defensible publication gate

**Status:** Protocol/proposal only. **Stage 6 new simulator experiments: NOT RUN.**

## Immediate decision

Stage 5 **REFUTES** the claim that the 25%-interval gate guarantees the cumulative comfort budget under a corresponding 25% report error. The paper can still report this negative result as an empirical finding. Do not silently change the tested bound or erase failed cases.

## Recommended minimal sequence

1. **Complete reproducibility release (no simulator):** archive the Stage 4B + Stage 5 manifests and raw physical/routed CSVs with the frozen hashes. Reproduce the independent audit locally. No tuning.
2. **Freeze the paper question:** *When is a reported-capacity threshold an unsafe proxy for dynamical comfort-budget feasibility under compound shifts?* Write a methods/results paper if seeking speed; treat any new risk-aware algorithm as a distinct future method.
3. **If a method is required by the target venue, predefine an additional risk signal:** thermal load estimate, corrected state, current accumulated comfort cost and bounded short-horizon forecast uncertainty. Record exactly which signals are available at deployment. Require fallback to immutable anchor on invalid/stale telemetry. This stage has no approved implementation or results yet.
4. **Baselines to compare (not yet run at Stage 6):** anchor, fixed 1°C deadband, original 4 kW gate, reported-capacity 25%-interval gate, and the preregistered risk-aware alternative if developed. Preserve identical scenario pairing and report active-deadband fraction.
5. **Stop criteria before independent confirmation:** stop a candidate on any development budget failure; if all fail, report the negative result and choose the anchor as the safety reference rather than retroactively tuning on a test set. Do not call zero observed failures a formal proof.
6. **Confirmatory evaluation:** only after method/protocol freeze and source/split audit. Keep final/test data untouched until then. Evaluate full predefined shift suite, telemetry errors, stale capacity, and ideally a second building model. Any failures in test must be reported as such; no post-hoc threshold adjustment.

## Required artifact proofs

- SHA-256 manifest for all scripts, estimator, frozen anchor and data splits.
- Full metadata and data flow documenting whether `maxpower` is true effective capacity, declared rated capacity or a reported estimate.
- Episode-level paired physical and routed results, independent from controller selection, with raw cost and energy-proxy terms.
- Full-source inspection of split construction and historical development/test access.
- Documented venue-appropriate related-work review; current 100–150+ paper gate is **OPEN**.

## Publication recommendation

- **GO for drafting a transparent empirical preprint now.** It should include the unexpected Stage 5 failures explicitly.
- **NO-GO for claims of 25%-robust safe control, a novel RL optimizer, electrical-energy savings, or generalization.**
- **NO-GO on a high-confidence journal-ready method claim until the confirmatory and comparison gates pass.**
