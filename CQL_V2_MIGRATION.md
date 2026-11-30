
# CQL v2 migration

CQL v1 is frozen and must not be overwritten.

Why v2 exists:
- CQL v1 passed finite-value checks but the full high/seed0 run failed numerical health after the 40k BC->SAC/CQL transition.
- Final v1 values reached Q ~ millions, Bellman losses ~2e11, alpha ~31.7, and log_std at its upper bound.
- A source-level comparison with the official CQL RLKit implementation found material reference-fidelity mismatches in v1:
  - official policy log_std range is [-5, 2], not [-20, 2]
  - official policy mean/log-std heads use uniform ±1e-3 initialization
  - official Q output head uses uniform ±3e-3 initialization
  - official hidden layers use RLKit fanin initialization and bias 0.1
  - official BC `log_prob` clamps Gaussian mean to [-9, 9]

CQL v2 changes only these implementation-fidelity details. It keeps:
- 3x256 policy and critics
- min_q_weight 5
- importance-sampled CQL(H)
- 10 sampled actions
- temperature 1
- non-Lagrangian
- deterministic backup
- no max-Q backup
- policy_eval_start 40000
- actor LR 1e-4
- critic LR 3e-4
- gamma .99
- tau .005
- state normalization
- raw reward
- CPU deterministic training
- one-update-per-transition final horizon (subject to v2 health gate before protocol freeze)

Do not evaluate CQL v1 in the simulator. Preserve it as a failed numerical-health artifact.
