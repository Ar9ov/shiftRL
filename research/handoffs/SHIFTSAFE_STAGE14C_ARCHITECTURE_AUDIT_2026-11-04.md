# Stage14C architecture audit: source-grounded addendum (2026-11-04)

## Verified files in uploaded supplement
User-supplied `SHIFTSAFE_V3AE_SOURCE_SUPPLEMENT_v1.zip` SHA256 `600b36a9227e67bb9cea109a2f330800f1c4a5d3d264bcd5c9ac12b5dc8ea91e`, seven ZIP entries, six source files. All six file hashes match the included manifest. Complementary Stage14 source packet supplies V3-AE runner and project helpers; original V3-AE SHA256 `a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419`. We did not access user's live repo in this review.

## Key architecture mechanics established from code
- `run_ccac_v3m_cost_lr_actor_pilot.build_model` passes state min/max to `CVAE`, not into a general data preprocessing pipeline.
- Upstream `CCAC` constructs cost-conditioned actor, reward critic, cost critic; target copies; `CVAE`; `Classifier`.
- Upstream CVAE's `.decode(obs, κ, z)` ignores its `obs` argument, concatenates latent with κ, and clamps generated raw `(s,a)` to recorded training data bounds. These generated states/actions are used by the anchored OOD penalty, so treating them as standardized values would be wrong.
- The frozen classifier takes `[raw observation, action, raw κ]` and is invoked on generated raw states/actions as well as policy actions during audits.
- `model._actor_forward` and `.critic.predict`/`.cost_critic.predict` route through actor/Q first layers. Hooks at their first `nn.Linear` can standardize only observation+κ inputs without altering the underlying raw tensors, CVAE/classifier, or parameter keys. Install also on old target networks.
- On `obs_only`, κ untouched. On `obs_kappa`, actor/Q κ input divided by 0.05, *not* changed as a target in losses or for classifier/dual.
- V3-AE's model-building and training pipeline (warmstart 2000 steps, distribution BC 500, cost pretrain 1500, joint train 2000) is preserved in the derived scripts.

## Outstanding problems
- Baseline BC replay: original vs retrained-normalized has max absolute weight difference 8.928e-02, and 6/10 vs 9/10 development budget passes. Histories and normalization sidecar are nearly identical; reproducibility cause unverified.
- New normalization experiments are unrun and no results may be claimed.
- The V3-AE source has been inspected, not experimentally reverified. Any upstream or local hash drift must block training.
- Frozen original V3AE provided single training-seed evidence only; no independent validation, no publication clearance.
- These demonstrations cannot establish complete RL versus classical-control superiority; exact controller, cost, simulator and budget scope must be reported.

## Suggested next steps
1. Install stage14C packet and run source/test/preflight, verify `PASS_STAGE14C_READ_ONLY_ARCHITECTURE_PREFLIGHT`.
2. If source hashes and normalizer identity checks pass, optionally run two predeclared contrasts `obs_only` and `obs_kappa`; do not alter original V3-AE/V1 project files.
3. Check stopping criteria, normalizer SHA and checkpoint SHA. Only evaluate if no training stability guard tripped.
4. Evaluate on development seeds 3..12 and compare against `kp=0.25`, retrained norm BC, original BC and raw V3AE. Only declare pilot success if the explicitly fixed gate is met.
5. Close RL branch if still inferior; keep Stage13 deterministic paper separate. If a pilot passes, seek proper independent evaluation, multi-seed training, and provenance assessment before making any new claim.
