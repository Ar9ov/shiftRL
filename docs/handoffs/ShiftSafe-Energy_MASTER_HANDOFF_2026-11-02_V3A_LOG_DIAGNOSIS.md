# ShiftSafe-Energy --- Master Handoff

## Updated 2026-11-02: V3-A full-run diagnosis

**Repository:** `/home/ar9ov/rl/shiftsafe-energy`\
**Current research stage:** CCAC-HVAC V3-A failure diagnosis; V3-B has
not yet been implemented.\
**Current run under investigation:**
`results/ccac_hvac_v3a/high_seed0/`\
**Decision:** Do not launch another full training run yet.

------------------------------------------------------------------------

# 1. Continuation instructions for any AI or collaborator

Continue from the existing repository and artifacts. Do not restart the
project, recreate the dataset, replace the frozen official reference, or
launch another expensive full training run before diagnosing the current
failure.

Work in this order:

1.  Read this handoff.
2.  Inspect the existing V3-A protocol, runner, adapters, training log
    and checkpoints.
3.  Preserve all frozen artifacts and existing runs.
4.  Identify the earliest abnormal quantity and trace its cause through
    the exact source code.
5.  Propose the smallest evidence-based correction.
6.  Add regression tests.
7.  Run a short controlled smoke experiment.
8.  Check reward learning, cost learning, policy behavior and safety
    support.
9.  Only after the short run passes, proceed to full multi-seed
    experiments.
10. Update this handoff after every major milestone.

Do not describe a smoke-test completion as proof of successful learning.
A low critic loss is not proof of safety unless predictions are checked
against nonzero cost targets and independent evaluation.

# 2. Research goal

The project is developing and evaluating a safe offline
reinforcement-learning approach for HVAC energy control, using CCAC (the
frozen reference implementation) as its algorithmic foundation.

The intended outcome is a reproducible research system that can:

-   learn HVAC control policies from offline transition data;
-   optimize the reward/energy objective;
-   estimate and constrain safety cost;
-   condition behavior on a safety budget;
-   avoid degenerate or saturated policies;
-   demonstrate performance and safety on properly separated evaluation
    data;
-   support defensible comparisons, ablations and research reporting.

Do not claim improved energy efficiency or safety until independent
evaluation supports those claims.

# 3. Dataset and frozen semantics

The HVAC dataset inventory contains three groups: `low`, `medium`, and
`high`.

The structural audit reported, for each group:

-   73,728 transitions;
-   256 episodes × 288 transitions;
-   observation dimension 10;
-   action dimension 6;
-   action range \[-1, 1\];
-   continuity = 1.0;
-   256 terminated and 256 truncated flags as reported by the audit;
-   exact kappa recursion check error = 0.

The audited initial-budget threshold is `14.4`.

  Dataset     Episodes with total episode cost \<= 14.4   Fraction
  --------- ------------------------------------------- ----------
  low                                          69 / 256     0.2695
  medium                                      148 / 256     0.5781
  high                                        210 / 256     0.8203

These are historical audit outputs from the project conversation.
Re-open the JSON audit before using them in a paper or presentation.

## 3.1 Cost semantics

The project froze an undiscounted cost-to-go convention:

`kappa_t = sum_{j=t}^{T-1} c_j`

A unit test confirmed the reverse cumulative-sum recursion on a toy
sequence. The CCAC safety mapping and cost budget record were frozen
before HVAC adaptation.

A later audit compared undiscounted kappa with discounted cost-to-go at
gamma=0.99. It reported:

-   max absolute difference between kappa and undiscounted
    `G_c(gamma=1)`: approximately `4.17e-7`;
-   positive-subset median ratio `kappa / G_c(gamma=.99)`: approximately
    `1.815`;
-   episode-initial median ratio: approximately `3.554`.

This demonstrated a material semantic mismatch if discounted cost
targets were used in place of the frozen undiscounted budget semantics.
The project then explored separate cost discounting and a Bellman-only
cost adaptation. Verify the exact V3-A protocol and adapter before
making further changes.

# 4. Frozen reference and implementation gates

Official CCAC reference commit:

`4707c1f72ef5e88fe67c8be8acc4ee8306726341`

Previously verified checksum manifests:

-   `results/CCAC_V1_TRACKED_SHA256SUMS`
-   `results/CCAC_ADAPTER_V1_SHA256SUMS`

Previously completed test gates included:

-   CCAC adapter tests;
-   reference compatibility tests;
-   V2 tests;
-   V3-A runner compilation and test suite.

At one checkpoint, the full suite reported 77 passed, 1 warning. The
warning concerned converting a tensor with `requires_grad=True` to a
scalar in a CQL test; it was not reported as a test failure.

Do not modify frozen official reference files. Verify checksum manifests
after any changes.

# 5. Completed research and engineering work

The following work has already been performed:

1.  Source discovery and provenance work for CCAC.
2.  CCAC semantics audit and frozen safety-budget mapping.
3.  HVAC dataset discovery, inventory and numerical integrity audit.
4.  HVAC CCAC adapter implementation and tests.
5.  CCAC reference compatibility layer and tests.
6.  V1 reference smoke.
7.  Safety-path smoke.
8.  Scaled safety-path smoke.
9.  V1 high-seed0 training.
10. V1 sentinel behavior diagnostic.
11. Reward/Q support diagnostic.
12. Critic-fit diagnostic.
13. V2 implementation and short joint smoke.
14. V2 cost-semantic mismatch audit.
15. V3-A Bellman-only implementation and short joint smoke.
16. V3-A trajectory extraction.
17. V3-A budget-conditioning audit.
18. V3-A frozen full-runner build audit.
19. V3-A full high-seed0 training run.
20. V3-A full-run training-log diagnosis (latest).

Historical smoke tests establish that code paths executed; they do not
establish that the final full-training policy is valid.

# 6. Earlier diagnostic findings

## 6.1 V1 high-seed0 sentinel diagnostic

The prior diagnostic reported:

-   behavior mean absolute action approximately 0.1045;
-   policy actions at tested budgets were almost fully saturated near
    absolute value 1;
-   cost-critic lag regularizer approximately 799,171;
-   OOD fraction approximately 0.085.

This policy was not acceptable as a validated HVAC controller.

## 6.2 Reward/Q support diagnostic

The prior diagnostic reported:

-   all raw transition rewards were negative;
-   scaled rewards remained all negative;
-   the reward Bellman target was also all negative;
-   reward-Q predictions were effectively zero for behavior and
    learned-policy actions;
-   cost-Q predictions were also effectively zero;
-   learned action means were near +/-1 in several dimensions.

This motivated investigation of reward critic sign/representation and
action saturation.

## 6.3 Critic-fit diagnostic

On the sampled diagnostic subset:

-   positive-output reward critic MSE equaled the zero-predictor
    baseline;
-   signed reward critic reduced MSE substantially and had reported
    correlation around 0.903;
-   positive cost critic reduced MSE versus its zero-predictor baseline
    and had reported correlation around 0.905.

This supported further investigation of signed reward-value
representation, but the diagnostic alone does not prove that a changed
full algorithm is correct.

# 7. V2 and V3-A short-smoke history

## 7.1 V2 short joint smoke

After 5,000 warmup and 10,000 joint updates, the reported metrics were:

-   behavior mean \|a\|: approximately 0.0961;
-   budget 0.05 policy mean \|a\|: approximately 0.2038;
-   saturation fraction \|a\| \> .99: approximately 0.00350;
-   reward Q policy mean: approximately -4.116;
-   reward Q behavior mean: approximately -4.397;
-   cost Q policy/behavior means were extremely close to zero;
-   `qc_lag` regularizer increased to approximately 1,067;
-   OOD fraction approximately 0.741.

This was a short smoke, not a full validation.

## 7.2 V3-A Bellman-only short joint smoke

After 5,000 warmup and 10,000 joint updates, the reported metrics were:

-   behavior mean \|a\|: approximately 0.0961;
-   budget 0.05 policy mean \|a\|: approximately 0.2876;
-   saturation fraction \|a\| \> .99: approximately 0.00258;
-   saturation fraction \|a\| \> .999: approximately 0.000916;
-   reward Q policy mean: approximately -3.201;
-   reward Q behavior mean: approximately -3.524;
-   cost Q policy mean: approximately 0.000648;
-   cost Q behavior mean: approximately 0.000850;
-   `qc_lag` regularizer approximately 5.137;
-   actor lag regularizer approximately 0.0398;
-   OOD fraction approximately 0.741.

The V3-A budget-conditioning audit showed a modest policy response
across budgets 0, 0.0125, 0.025 and 0.05. This was encouraging at smoke
scale but did not guarantee long-run stability.

# 8. Latest V3-A full-training run

Run directory:

`results/ccac_hvac_v3a/high_seed0/`

The full runner completed its 200,000 joint updates. The audit found:

-   200 joint training records;
-   final model: `results/ccac_hvac_v3a/high_seed0/final_model.pt`;
-   resume checkpoint:
    `results/ccac_hvac_v3a/high_seed0/resume_checkpoint.pt`;
-   final model file size: 10,921,337 bytes;
-   resume checkpoint file size: 25,533,658 bytes;
-   training log: `results/ccac_hvac_v3a/high_seed0/training_log.jsonl`.

The exact warmup count, protocol values, final summary and model hashes
must be read from the protocol and run artifacts. Do not confuse this
V3-A model with the earlier V1 model hash.

## 8.1 Detailed training-log diagnosis

The user extracted all 200 joint records. The metric keys were:

-   `actor/loss/actor_loss`
-   `actor/loss/loss_actor_lag`
-   `cost_critic/loss/cost_critic_loss`
-   `cost_critic/loss/loss_qc_lag`
-   `cost_critic/loss/ood_fraction`
-   `cost_critic/loss/qc`
-   `critic/loss/critic_loss`
-   `critic/loss/qr`
-   VAE metrics.

### Cost critic: collapse starts very early

       Step   Cost Q (`qc`)   Cost critic loss
  --------- --------------- ------------------
      1,000       0.0037637          0.0039899
      5,000      1.10246e-9         0.00006754
     10,000      1.47303e-9         0.00009960
     12,000     8.31342e-11         0.00009802
     13,000     2.42113e-27         0.00009834
     14,000     1.61914e-27         0.00009458
     20,000     1.19154e-27         0.00009850
     50,000     3.00626e-27         0.00009956
    100,000     2.24246e-27         0.00010090
    150,000     2.69969e-27         0.00009736
    200,000     3.24517e-27         0.00009809

Interpretation:

-   Cost Q has already collapsed to approximately 1e-9 by step 5,000.
-   By step 13,000 it is around 1e-27.
-   It stays effectively zero through the end of training.
-   Cost critic loss stays around 1e-4 after early training.

This is not evidence of successful safety learning. The next diagnostic
must compare cost predictions with actual Bellman cost targets,
especially the nonzero-target subset.

The metric `cost_critic/loss/loss_qc_lag` is exactly `0.0` in all the
displayed records. Establish whether this is intentional in the V3-A
Bellman-only adaptation or a configuration/implementation issue. Do not
assume either without reading the source.

### Reward critic: instability begins around 20,000 updates

       Step        Reward Q (`qr`)           Critic loss
  --------- ---------------------- ---------------------
      1,000                -1.9339                0.6794
      5,000               -11.2804                1.8132
     10,000                -7.6886                0.8375
     12,000                -5.7516                0.5137
     13,000                -4.8764                0.4494
     14,000                -4.0383                0.4146
     20,000                +2.7291                2.0117
     30,000                +5.3458                2.9629
     40,000               +24.9889               20.7950
     50,000              +207.8908              690.3332
     52,000              +281.1309            1,193.0719
     55,000              +539.7651            4,144.7973
     59,000            +1,117.5861           15,780.5964
     60,000            +1,318.4920           23,911.0147
     65,000            +3,068.9157          126,665.2019
     70,000            +7,177.0070          689,025.9672
     80,000           +62,114.4817       48,289,951.8983
     90,000          +533,223.0115     3,287,767,602.818
    100,000         +7,006,445.855   606,315,141,562.368
    120,000      +1,438,782,907.52            2.59956e16
    150,000      +54,973,648,588.8            4.04292e19
    175,000   +239,375,468,888.064            7.81469e20
    200,000   +636,689,759,993.856            5.59217e21

Interpretation:

-   The reward critic initially produces negative values.
-   The critic loss reaches its minimum around step 14,000.
-   Reward Q becomes positive by step 20,000.
-   Both reward Q and critic loss then grow dramatically.
-   Therefore, the onset of instability is around 20,000 updates, not
    merely 52,000--59,000 as the earlier coarse threshold summary
    suggested.
-   Severe explosive growth is apparent by 40,000--50,000 updates.

This is severe reward-critic divergence.

### Actor loss tracks the reward-critic instability

       Step             Actor loss   Actor lag loss
  --------- ---------------------- ----------------
      1,000                +2.2884           3.0997
      5,000               +11.2386           0.6960
     10,000                +7.5514           0.0601
     13,000                +4.7688           0.0378
     14,000                +3.9331           0.0376
     20,000                -2.8907           0.0376
     30,000                -5.2653           0.0376
     40,000               -26.1810           0.0377
     50,000              -213.0337           0.0375
     59,000            -1,153.4493           0.0376
    100,000        -7,456,801.8095           0.0376
    150,000    -55,814,650,126.336           0.0375
    200,000   -640,986,429,915.136           0.0375

The actor loss becomes negative at step 20,000 and grows in magnitude
along with reward Q. This suggests a possible feedback loop between
critic estimates and actor optimization. The exact gradient and target
computations must be inspected before claiming causality.

### OOD fraction does not explain the initial failure

       Step   OOD fraction
  --------- --------------
      1,000        0.07297
      5,000        0.07323
     10,000        0.07151
     20,000        0.07207
     30,000        0.07038
     40,000        0.06659
     50,000        0.06630
     59,000        0.06805
     70,000        0.06729
     90,000        0.06563
    100,000        0.06596
    150,000        0.36298
    175,000        0.07939
    200,000        0.06995

OOD fraction remains approximately 0.06--0.08 during the early
reward-critic divergence. It spikes later at step 150,000. The OOD spike
therefore cannot, by itself, explain the initial instability.

## 8.2 Updated scientific verdict

-   V3-A execution: completed.
-   V3-A numerical stability: failed.
-   Cost critic: collapses by approximately step 5,000 and remains
    effectively zero.
-   Reward critic: changes sign around step 20,000 and diverges
    thereafter.
-   Actor: its loss grows in magnitude alongside reward Q.
-   OOD: later spike; not established as the initiating cause.
-   Final model: not validated; do not report it as a successful learned
    policy.
-   Project: continue from this diagnosis; do not restart from scratch.

# 9. Immediate next task: source-code inspection only

The user's latest shell output contains the 200-record metric
extraction, but it does **not** contain the requested protocol/source
grep output. The shell attempted to execute the prose `Then inspect...`
and returned `Command 'Then' not found` and `Command 'them:' not found`.
This means the source inspection was not successfully completed.

Copy and run only the following code block from the repository root. Do
not copy surrounding explanatory prose.

``` bash
cd /home/ar9ov/rl/shiftsafe-energy
source .venv/bin/activate

echo "===== V3-A RUNNER: PROTOCOL PATH AND CONFIG ====="
sed -n '1,100p' tools/run_ccac_hvac_v3a_frozen.py
grep -n -C 5 -E \
'PROTOCOL_PATH|gamma_r|gamma_c|reward_scale|cost_scale|batch_size|learning_rate|lr|tau|target|lagrange|setup_optimizers' \
tools/run_ccac_hvac_v3a_frozen.py

echo
echo "===== V3-A MODEL CONSTRUCTION AND OPTIMIZERS ====="
sed -n '480,575p' tools/run_ccac_hvac_v3a_frozen.py

echo
echo "===== V2 SIGNED-REWARD ADAPTER ====="
grep -n -C 8 -E \
'def adapt_ccac_signed_reward|reward|critic|target|optimizer|grad|gamma' \
src/shiftsafe/ccac_hvac_v2.py

echo
echo "===== V3 SEPARATE-COST-GAMMA ADAPTER ====="
grep -n -C 8 -E \
'def adapt_ccac_separate_cost_gamma|cost|critic|target|optimizer|grad|gamma' \
src/shiftsafe/ccac_hvac_v3.py

echo
echo "===== V3-A BELLMAN-ONLY COST ADAPTER ====="
grep -n -C 10 -E \
'def adapt_ccac_cost_bellman_only|cost|critic|target|optimizer|grad|gamma|lag' \
src/shiftsafe/ccac_hvac_v3a_bellman_only.py

echo
echo "===== V3-A PROTOCOL FILE CANDIDATES ====="
find results -type f -iname '*v3a*protocol*.json' -print
```

Send the complete output. It will let us identify the exact protocol
file and the relevant source function locations. If a function body is
not included by the grep context, inspect that exact line range next.

# 10. Required causal checks before changing code

Establish each of the following from source and/or a targeted read-only
diagnostic:

1.  What exact reward Bellman target is constructed?
2.  Are reward targets finite and correctly signed?
3.  Do target reward values grow before online critic predictions?
4.  What exact target-network update is used?
5.  Are target networks updated at the intended rate?
6.  What are actor, reward critic and cost critic learning rates?
7.  Is gradient clipping used? If not, are gradients finite and bounded?
8.  What exact cost Bellman target is constructed?
9.  Does the cost critic receive nonzero targets during training?
10. Is the cost critic output activation compatible with the target
    range?
11. Does the cost critic learn on positive-cost samples?
12. Why is `loss_qc_lag` exactly zero in all logged full-run records?
13. Is that zero expected from the Bellman-only adaptation?
14. Are actor gradients dominated by reward Q, cost Q or lag
    regularization?
15. Does action distribution change before or after reward critic
    divergence?
16. Does the OOD metric use the same support definition as earlier
    audits?

Do not assume the cause is learning rate, reward scaling, target-network
updates, output activation or OOD without evidence.

# 11. Decision gates

## Gate A --- Diagnosis

Pass only when the earliest unstable quantity and its causal path are
identified from source and logged values.

## Gate B --- Corrected implementation

Pass only when: - changes are minimal and documented; - regression tests
cover the discovered failure; - frozen official reference files remain
unchanged; - protocol changes are versioned rather than silently
overwriting V3-A.

## Gate C --- Short controlled training

Pass only when: - losses and predictions remain finite; - reward critic
tracks meaningful reward targets; - cost critic tracks zero and positive
cost targets; - near-zero cost collapse does not occur on
positive-target samples; - actor actions are not saturated; - budget
conditioning has a measurable intended effect.

## Gate D --- Full training

Only after Gate C passes. Use multiple seeds and retain complete logs,
checkpoints, configuration and hashes.

## Gate E --- Independent evaluation

Evaluate on untouched evaluation data and report reward/energy,
safety-cost metrics, budget violations, action behavior, uncertainty and
comparisons. Do not tune on the test set.

# 12. Preservation rules

-   Never overwrite frozen official CCAC source or its checksum
    manifest.
-   Never silently overwrite previous protocol JSON files.
-   Give every materially different algorithm/protocol a new version
    identifier.
-   Preserve the current V3-A run and its failure report as experimental
    evidence.
-   Hash source, protocol, logs, checkpoints and reports for every new
    run.
-   Record exact commands, seeds, environment, package versions and
    device.
-   Keep simulator, validation and test access boundaries explicit.
-   Do not claim simulator or test evaluation unless it actually
    occurred.

# 13. Current next action

**Run the source-inspection-only command block in Section 9 and share
its complete output.**

No code edits and no new full training run yet.

------------------------------------------------------------------------

# Short continuation prompt

You are continuing the ShiftSafe-Energy research project. Read this
handoff first. Repository: `/home/ar9ov/rl/shiftsafe-energy`. Official
CCAC reference commit: `4707c1f72ef5e88fe67c8be8acc4ee8306726341`, with
frozen checksum manifests already verified. HVAC dataset structural
audits, adapter tests, reference compatibility tests and multiple smoke
experiments have been completed.

The V3-A Bellman-only short smoke showed promising action
non-saturation, but the 200,000-update high_seed0 full run failed
stability review. The complete 200-record log shows cost Q collapses by
step 5,000 and is around 1e-27 by step 13,000, while cost critic loss
remains around 1e-4. Reward Q is negative through step 14,000, becomes
positive at step 20,000, and then grows to approximately 6.37e11 by step
200,000; reward critic loss reaches approximately 5.59e21. Actor loss
diverges alongside reward Q. OOD fraction remains around 0.06--0.08
early and spikes later at step 150,000, so it is not established as the
initial cause. `loss_qc_lag` is logged as exactly zero and must be
checked against the Bellman-only implementation.

Do not call V3-A successful. Do not restart the project or launch
another full run. First inspect the exact V3-A protocol, runner,
reward/cost adapter code, target calculations, optimizer settings and
gradient behavior. The previous attempt to run source grep failed
because shell prose was pasted as commands; the clean command block in
Section 9 is the next action. Identify the causal failure, propose the
smallest evidence-based correction, add tests, run a short controlled
smoke, and only proceed to full training if the verification gates pass.
Preserve all existing artifacts and update this handoff after each major
milestone.
