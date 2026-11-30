# ShiftSafe-Energy — Fast Publication Claim Register (2026-11-04)

## Working title

**When Capacity Metadata Is Wrong: A Reproducible Case Study of Comfort-Slack Gating Under Compound HVAC Distribution Shift**

## Evidence-backed contribution as of today

1. On historical *development* simulations V1-F d=1 reduced HVAC action-weighted effort but exceeded the cumulative comfort budget in 11/90 episodes; V1-G reverted to the frozen anchor on 18 low-capacity cases, had 0/90 episode-budget failures, and averaged 15.33% paired effort-proxy reduction relative to the anchor.
2. Static mechanism audit found V1-G selects between two previously existing deterministic controllers using simulator capacity once per episode, not online cost-budget monitoring or actuator fault diagnosis.
3. A post hoc **exact branch-selection counterfactual**, based on those existing trajectories, finds that +10% capacity overreporting causes 11/90 failures under the original threshold but none under a conservative threshold assuming a valid 25% overreport bound. Fixed stale 8000 W reports defeat both methods.

## Claims explicitly disallowed before further experiments

- Novel offline-RL actor/critic optimizer, repaired V3-A, formal safety assurance.
- 15.33% metered electric energy savings.
- Generalization to unknown buildings or real actuator faults.
- Empirically calibrated 25% capacity-error confidence interval.
- Independent test reliability / statistical guarantee.

## Publication route

The speed-first route is a focused, transparent empirical/control case study or preprint based on reproducible development experiments, with acceptance/peer review **not guaranteed**. For a method-heavy journal, demonstrate benefits over fixed-deadband and conventional robust controls on new development days, a locked independent test and preferably a second building. The available Stage 4A alone is not a sufficient novelty or generalization demonstration.

## Current adjacent references needing manuscript-level comparison

- 2026: Wang, Li & Yang, *Experimental evaluation of offline reinforcement learning for heating, ventilation and air conditioning control in buildings*, Engineering Applications of Artificial Intelligence, DOI 10.1016/j.engappai.2026.116026. https://www.sciencedirect.com/science/article/pii/S0952197626023109
- 2026: Ma et al., *Online hierarchical MPC–RL control for building heating without historical operating data*, Energy, DOI 10.1016/j.energy.2026.141769. https://www.sciencedirect.com/science/article/pii/S0360544226018761
- BOPTEST reference from DOE: https://www.energy.gov/cmei/buildings/boptest-building-operations-testing-framework

This is a **research position**, not proof the claim is new. Existing safe-switching and robust-control literature is broad; stronger novelty screening remains open.
