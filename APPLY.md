# ShiftSafe-Energy CQL v1

Frozen variant: continuous CQL(H), non-Lagrangian.

Reference choices:
- hidden layers: 256, 256
- actor LR: 1e-4
- critic LR: 3e-4
- automatic SAC entropy tuning; target entropy = -action_dim
- batch size: 256
- gamma: 0.99
- target tau: 0.005
- CQL(H) importance sampling
- conservative weight: 5.0 (lower of the official MuJoCo-recommended 5/10)
- CQL temperature: 1.0
- 10 sampled actions per state
- deterministic Bellman backup
- no max-Q backup
- no CQL Lagrangian
- no BC warm-up
- raw rewards
- state normalization from the full offline training dataset

ShiftSafe protocol adaptation:
- deterministic CPU training
- one update per transition for final training
- daily episode boundaries treated as terminals
- no simulator/test tuning

Apply:
```bash
cd /home/ar9ov/rl/shiftsafe-energy
unzip -o ~/Downloads/shiftsafe-cql-v1.zip -d .
find . -type d -name '__pycache__' -prune -exec rm -rf {} +
pytest -q
```
Expected from the current 23-test state: 26 passed.

Smoke train:
```bash
python scripts/train_cql.py \
  --dataset data/offline_v1/high.npz \
  --dataset-name high \
  --seed 0 \
  --updates 2000 \
  --log-every 250 \
  --output-dir results/cql_v1_smoke/high_seed0
```

Smoke validation:
```bash
python scripts/evaluate_cql.py \
  --checkpoint results/cql_v1_smoke/high_seed0 \
  --split validation \
  --shifts iid \
  --num-days 8 \
  --output-dir results/cql_v1_smoke/high_seed0_validation
```

Determinism repeat:
```bash
python scripts/train_cql.py \
  --dataset data/offline_v1/high.npz \
  --dataset-name high \
  --seed 0 \
  --updates 2000 \
  --log-every 250 \
  --output-dir results/cql_v1_smoke/high_seed0_repeat
```


## Reference-fidelity revision

This package supersedes the first CQL smoke patch before protocol freeze.

Corrections:
- policy and both critics use 3 x 256 hidden layers, matching the official MuJoCo launcher
- actor and critic losses are formed from the same pre-update parameter snapshot
- added log-sum-exp and policy-sample diagnostics to decompose the CQL(H) gap

The earlier 2-layer smoke result is diagnostic only and must not be frozen.


## Final pre-freeze reference correction

This revision restores the official MuJoCo launcher's
`policy_eval_start=40000` behavior. Updates 1..39999 use the repository's
BC-style actor objective; update 40000 onward uses the SAC/CQL actor objective.

All earlier CQL smoke/stress outputs are diagnostic-only and superseded.
