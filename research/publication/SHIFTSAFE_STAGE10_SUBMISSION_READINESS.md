# Stage 10 — publication readiness and fastest defensible route

**Current verdict (2026-11-04): FULL EMPIRICAL DRAFT PREPARED; EXPLORATORY PREPRINT MAY BE CONSIDERED AFTER AUTHOR REVIEW. JOURNAL-LEVEL GENERALIZATION NOT ESTABLISHED.**

## Completed now

- [x] Self-contained ~4,000-word empirical manuscript with method, equations, 3 result tables, extended failure analysis, limitations and 13 linked primary references.
- [x] Two camera-ready-aspirational *exploratory* figures derived from Stage 5 frozen development CSVs, supplied in PNG and SVG. (Figure legibility should still be inspected before submission.)
- [x] Stage 5 archived data SHA checks reproduced.
- [x] Case study at true capacity 4,100 W / reported 5,125 W clearly distinguishes metadata-bound correctness from comfort-feasibility failure.
- [x] Legacy test split historical exposure explicitly disclosed.
- [x] Claim-by-claim evidence ledger prepared.

## Missing for public preprint (not silently assumed)

- [ ] Authors approve manuscript and verify contribution/affiliation/funding/conflict statements.
- [ ] Verify complete metadata for reference [8] and proofread citation style for target preprint host.
- [ ] Inspect all figure labels, manuscript equations, units and table denominators.
- [ ] Decide which source/data artifacts can lawfully be made public and add source version + environment lockfile; verify license conditions.
- [ ] Add permanent reproducibility link after actual repository publication. Placeholder must not be presented as a URL.
- [ ] Research novelty scan expanded beyond 13 targeted references; specific priority relative to nearest 2025–2026 work remains provisional.
- [ ] Confirm that the target preprint server permits simulation-only negative-result engineering papers and that all authors consent.

## Missing for a strong peer-reviewed journal claim

- [ ] Independently sourced benchmark/weather cohort with no prior tuning or analysis, version/hash/license recorded.
- [ ] Written, locked confirmatory design and split signed off *before* new results.
- [ ] One confirmatory evaluation with frozen policies, paired outcomes and all failures reported, including negative results.
- [ ] Fair comparison against a predictive safety-control or MPC baseline; otherwise limit conclusions to the four evaluated controllers.
- [ ] If seeking an HVAC energy claim, measured electricity or a calibrated input-electricity energy model.
- [ ] Limitations and statistical uncertainty treated at the scenario/day cluster level, not by counting routed rows as independent.

## Decisions

1. **DO NOT** run the old 54-day reserved test split as independent confirmation.
2. **DO NOT** change V1-G, the 5 kW interval rule, frozen estimator or historical artifacts in response to Stage 5 outcomes.
3. **DO NOT** add RL training simply to reclassify this case study as a new offline-RL method.
4. A public preprint may faithfully report the exploratory negative finding if its limitations are prominent; it should not be advertised as independently validated.
5. The next evaluation action is independent-source selection/preregistration, *not* another internal threshold sweep.

## Optional practical next milestone

Choose a truly independent simulator/building/weather source, archive its license and version, determine compatible cost/effort semantics, and lock a joint scenario-level analysis plan. The Stage 9 fresh-confirmation protocol is the starting point, not yet authorized execution.
