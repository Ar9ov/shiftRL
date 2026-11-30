# V1-G development-cohort episode-level recomputation

> Recomputed exclusively from frozen development CSV files. This script does not inspect final-test artifacts or recompute step-level simulator costs/energies.

## Source checksums

- `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/episode_metrics.csv`: `a1a25600e6e16fd8fe367139e720820396b2049c0413d086cd26eb0b239ceaf0`
- `results/shiftsafe_v1b_broad_validation_v1/episode_metrics.csv`: `1af152ece94ca31caa6873716036505b817eb444378e15df164ecb267164da80`
- `results/shiftsafe_v1g_capacity_gated_deadband_validation_v1/policy_summary.csv`: `a27b54cae11ddab36299eb1face1680f9a433c9d690feb71ff41899f06850aad`

## Completeness and pairing

- 180 records = 90 anchor + 90 gate; 90 unique complete shift/seed pairs; 15 shifts; 6 seed IDs.
- Anchor matches earlier V1-B episode summary fields to maximum absolute numerical difference 5.68e-13.

## Findings

- Anchor energy proxy mean: **84.815754943 kWh-equivalent/episode**.
- Gate energy proxy mean: **73.851914452 kWh-equivalent/episode**.
- Equal-weight mean paired percentage change: **-15.329934466%**.
- Aggregate total-proxy percentage change: **-12.926655548%**.
- Active deadband pairs: **72**; inactive/reversion pairs: **18**.
- Mean paired percentage change in active pairs: **-19.162418082%**.
- Exact equality of episode-level comfort-cost totals across policies: **True**.
- Exact equality of episode-level violation rates: **True**.
- Budget exceedances: **0/90** for gate.
- Nonzero comfort-cost gate episodes: **3/90**; with active deadband: **0/72**.
- Max comfort cost: **0.598868502** of budget 14.4 (**4.1588%**).
- Mean absolute true-temperature deviation: anchor **0.382322 °C**, gate **1.035679 °C**.
- Mean return: anchor **-281.057017**, gate **-737.397014**.
- Maximum observed true-temperature absolute deviation with active deadband: **1.983586766 °C**.

## By shift (6 selected validation seeds each)

| Shift | max power W/zone | deadband °C | mean paired energy delta | max comfort cost |
|---|---:|---:|---:|---:|
| compound_adverse | 4000 | 0.0 | +0.00000% | 0.085417 |
| compound_compensating | 4000 | 0.0 | +0.00000% | 0.598869 |
| heat_4c | 8000 | 1.0 | -19.12951% | 0.000000 |
| heat_8c | 8000 | 1.0 | -17.58789% | 0.000000 |
| hvac_50 | 4000 | 0.0 | +0.00000% | 0.000000 |
| hvac_75 | 6000 | 1.0 | -19.91830% | 0.000000 |
| iid | 8000 | 1.0 | -20.08301% | 0.000000 |
| sensor_bias_m1c | 8000 | 1.0 | -20.08301% | 0.000000 |
| sensor_bias_m2c | 8000 | 1.0 | -20.08302% | 0.000000 |
| sensor_bias_m3c | 8000 | 1.0 | -20.08302% | 0.000000 |
| sensor_bias_p1c | 8000 | 1.0 | -20.08301% | 0.000000 |
| sensor_bias_p2c | 8000 | 1.0 | -20.08301% | 0.000000 |
| sensor_bias_p3c | 8000 | 1.0 | -20.08302% | 0.000000 |
| summer | 8000 | 1.0 | -12.43037% | 0.000000 |
| winter | 8000 | 1.0 | -20.30185% | 0.000000 |

## Limitations

- No step-level actions, true temperature trajectories, raw `info["cost"]` traces, or current installed cost-wrapper source were provided. Physical/proxy-energy integration and comfort cost cannot be independently regenerated from first principles.
- The development cohort was used in candidate design/selection. It is not an untouched confirmatory test.
- Seven IID/single-common-bias scenarios share nominal operating settings and near-duplicate outcomes; 90 matched pairs do not represent 90 independent operating conditions.
- No evidence of runtime budget monitoring or formal safe-set invariance comes from this CSV analysis.
