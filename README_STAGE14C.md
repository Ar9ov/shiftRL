# ShiftSafe-Energy — Stage 14C Controlled Input-Scaling Treatment (2026-11-04)

**Status: DESIGN AND SOURCE-LEVEL TESTS ONLY. Neither normalized CCAC treatment has been trained or evaluated.**

## Why this intervention
The latest Stage 14B supplement and Stage 14 source packet were inspected together. Original V3-AE stage-1/2 training and rollout feed raw 10-D observations alongside raw remaining-budget κ. An upstream CVAE generates raw state/action pairs and the frozen classifier is trained on raw state/action/κ. Therefore **do not** normalize dataset tensors globally, and do not modify `references/`, `src/`, or the original V3-AE training script. The intervention standardizes only **actor and Q-critic first-layer inputs** in *all* current and target Q networks; the CVAE/classifier keep raw units, as does every loss term using κ.

Treatments: `obs_only`: `z_s=(s−mean_train)/std_train`, original raw κ. `obs_kappa`: same observation normalization, but κ input to actor and critics divided by **0.05 = 14.4/288**. Raw κ is **not** rescaled in cost objectives, dual networks, CVAE, or classifier. In both conditions, the learned Q outputs and actions are in original units; transformation is an input-coordinate change only.

## Source integrity
Original V3-AE source SHA256 `a039654ae36b034e93e335ac6a5ca11a89987a802b7aabe4ed151ef832ed7419`. V3-M/V3-O/V3-AD and the pinned upstream CCAC/net hashes are verified by the preflight script. Generated candidate trainers are derived from the exact original V3-AE source and use the same training phases, batch sizes, random seed, optimizer/stop criteria, and dataset/generator hashes. Each treatment has its own new output folder and normalizer sidecar `input_stats.npz`. Do not run if the preflight status is anything other than PASS.

## Installation (download ZIP to ~/Downloads; no edits to frozen paths)

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
unzip -n "$HOME/Downloads/ShiftSafe_Stage14C_Normalized_CCAC_Experiment_Packet_2026-11-04.zip" -d "$PWD"
sha256sum -c research/publication/SHIFTSAFE_STAGE14C_PACKET_SHA256SUMS.txt
python -m unittest discover -s tests -p 'test_stage14c_input_hooks.py' -v
python -B tools/shiftsafe_stage14c_preflight.py
```

Expected status: `PASS_STAGE14C_READ_ONLY_ARCHITECTURE_PREFLIGHT` saved to `audits/rl_v3ae/evidence/SHIFTSAFE_STAGE14C_LOCAL_PREFLIGHT_v1.json`. It does not train, evaluate, or load a checkpoint.

## Training (optional; only after local preflight passes)

```bash
cd ~/rl/shiftsafe-energy || exit 1
set -o pipefail
python -B tools/run_ccac_stage14c_obs_only.py 2>&1 | tee audits/rl_v3ae/evidence/STAGE14C_OBS_ONLY_TRAIN.log
python -B tools/run_ccac_stage14c_obs_kappa.py 2>&1 | tee audits/rl_v3ae/evidence/STAGE14C_OBS_KAPPA_TRAIN.log
```

**Stop if a stability guard fired or a dependency/hash check fails.** The scripts refuse to overwrite existing output folders. Training outputs are `results/ccac_stage14c_obs_only_v1/` and `results/ccac_stage14c_obs_kappa_v1/`. These are NEW, separate research candidates, never replacements for `results/ccac_v3ae_anchored_integrated_candidate_v1/` or any V1 frozen policy.

## Development-only evaluation

```bash
python -B scripts/evaluate_ccac_stage14c.py --mode obs_only 2>&1 | tee audits/rl_v3ae/evidence/STAGE14C_OBS_ONLY_EVAL.log
python -B scripts/evaluate_ccac_stage14c.py --mode obs_kappa 2>&1 | tee audits/rl_v3ae/evidence/STAGE14C_OBS_KAPPA_EVAL.log
```

Evaluates **identical** seeds 3..12 on IID ShiftSafe/SustainGym with budget 14.4, versus raw V3-AE, original BC, retrained normalized BC, and a `kp=0.25` proportional thermostat. The baseline normalization re-training did **not** reproduce the original BC exactly; both are reported. An original V3-AE `smoke.load_candidate()` checkpoint hash check is enforced. The objective acceptance criterion must be **both** no per-seed comfort-cost increase versus the retrained normalized BC *and* the thermostat, **and** a higher mean return than both. Since thermostat had zero cost on these 10 development seeds, the treatment must also have zero cost on each seed. No result from this screen qualifies as independent evidence or justifies new Stage 13 publication claims.

## Interpreting outcomes
Positive training-only result: normalization is a credible candidate mechanism but needs independent validation and multiple training seeds. Negative: don't endlessly tune; record the RL negative result. Even if one variant passes, these 10 seeds have already been examined repeatedly and are **development/selected evaluation**, not genuine new holdout. No energy saving or real-world robustness guarantee follows. Do not edit the Stage 13 preprint or publish based on this pilot.

## Safety and reproducibility
- Never use `sudo` for running research code, never bypass TLS, never execute external code beyond what you have reviewed.
- Source SHA256 checks refuse incompatible original runners.
- Training reuses original frozen CVAE/classifier **read-only**; no training or checkpoint overwrites those components.
- Checkpoint serialization keeps the original V3-AE tensor names. Input stats and hashes are saved separately; evaluators refuse missing/mismatched stats.
- Source is a derivative of the user's experimental code. Review before running. The upstream pinned third-party source is NOT redistributed in this packet.
- Any human author approves new experiments/claims before a public manuscript revision.
