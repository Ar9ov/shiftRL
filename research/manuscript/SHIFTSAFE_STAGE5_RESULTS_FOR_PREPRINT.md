# Proposed manuscript results section — Stage 5 development cohort

**Working title:** When Capacity Reports Mislead: A Boundary-Case Study of Comfort-Slack Gating in HVAC Control

## Experiment

To examine boundary sensitivity of two capacity-gated HVAC controllers, we evaluated two fixed physical action laws—a proportional temperature-tracking anchor with zero deadband and an energy-saving controller with a 1°C deadband—across seven true HVAC capacities (3.9, 4.0, 4.1, 4.8, 5.0, 5.2, and 6.0 kW per zone), two predefined compound distribution-shift families, and three development validation days (37, 117, and 197). Each simulated episode comprised 288 time steps and used the same frozen observation-bias estimator. This yielded 84 physical rollouts covering 42 matched conditions. We then derived the consequences of two deterministic switching rules under four capacity-reporting conditions by routing each decision to the corresponding recorded physical trajectory. The resulting 672 routed records do not represent independent simulator runs.

The cumulative comfort budget was 14.4. The measured efficiency outcome was an **action-weighted commanded HVAC effort proxy**, not calibrated electrical energy consumption. Both failure incidence and aggregate proxy reduction were evaluated relative to the anchor.

## Results

The fixed 1°C deadband exceeded the cumulative comfort budget in 21/42 physical conditions. Failures were strongly capacity-dependent: 6/6 at each of 3.9, 4.0 and 4.1 kW/zone, 2/6 at 4.8 kW/zone, 1/6 at 5.0 kW/zone, and 0/6 at either 5.2 or 6.0 kW/zone. The proportional anchor incurred no budget failures in any of the 42 tested physical conditions.

With accurate capacity reports, the original 4 kW switching rule incurred 9/42 failures and achieved a 5.334% aggregate commanded-effort-proxy reduction relative to the anchor. A more conservative 5 kW rule incurred 0/42 failures but reduced the aggregate effort proxy by only 2.151%. With 25% overreported capacity, however, the conservative rule incurred 9/42 failures, even though this report error was within the rule's assumed 25% overestimation bound. At +35% or with stale metadata fixed at 8 kW/zone, both gates incurred 21/42 failures, identical to the always-active deadband.

These outcomes expose a distinction between **robustness of a switching threshold to bounded report error** and **satisfaction of a dynamical cumulative comfort constraint**. The 5 kW threshold only ensures that true capacity exceeds 4 kW when the error assumption holds; it cannot establish that activating a deadband is safe at capacities just above 4 kW. In this development cohort, 4.1 kW was insufficient under both compound-shift families and all three tested days.

## Limitations

Results come from one simulator/environment configuration, two compound-shift families, three validation days repeated across seven capacities, and deterministic controller routing. The capacity values and the 5 kW gate were selected during development; generalization and formal safety are unproven. The commanded-effort proxy is not independently validated electricity consumption. Neither a new RL policy nor an online comfort-budget guardian was trained or tested in this stage. The confirmatory test cohort has not been opened.

## Research claim appropriate for a preprint

*Capacity-reporting uncertainty and thermal-feasibility uncertainty are distinct: a threshold robust to one can remain unsafe with respect to the other, particularly under compound weather and sensor shifts.*

This claim is supported as a **development-set empirical observation**, not yet as a universal theorem or deployment guarantee.
