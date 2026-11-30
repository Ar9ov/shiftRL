# ShiftSafe-Energy

Research scaffold for studying **offline safe reinforcement learning under realistic distribution shift in sustainable building control**.

This first milestone intentionally does **not** contain a proposed novel RL algorithm. It establishes:

- a reproducible SustainGym `BuildingEnv`;
- an explicit comfort-constraint cost separate from reward;
- an offline dataset schema `(s, a, r, c, s', terminated, truncated)`;
- simple behavior policies for data collection;
- deterministic seeds and metadata;
- unit tests for the safety-cost and dataset layers.

## Research hypothesis

> Policies that appear safe under the training distribution can suffer a substantial safety-generalization gap under realistic deployment shifts.

## Environment

Primary pilot environment:

- SustainGym `BuildingEnv`
- `OfficeSmall`
- `Hot_Dry`
- `Tucson`
- target temperature: `22 °C`
- episode length: `288` five-minute steps
- continuous HVAC action

## Pilot safety definition

For zone temperatures `T_i`, targets `T_i*`, and comfort half-band `Δ`:

```text
excess_i = max(|T_i - T_i*| - Δ, 0)
c_t = mean_i(excess_i)
```

We also record whether **any** zone violates the band.

This is a **benchmark comfort constraint**, not yet a claim of compliance with a formal building-comfort standard.

## Install

Linux is recommended by SustainGym.

```bash
conda create -n shiftsafe python=3.10 -y
conda activate shiftsafe
python -m pip install --upgrade pip
pip install -e ".[building,dev]"
```

## Smoke test

```bash
python scripts/smoke_test.py
```

Expected: one 288-step episode plus reward, cost, violation-rate, observation/action shapes, and final zone temperatures.

## Generate pilot offline datasets

```bash
python scripts/generate_dataset.py   --policy random   --episodes 20   --seed 0   --output data/pilot_random.npz
```

```bash
python scripts/generate_dataset.py   --policy thermostat   --episodes 20   --seed 0   --output data/pilot_thermostat.npz
```

Each `.npz` contains:

- `observations`
- `actions`
- `rewards`
- `costs`
- `violations`
- `next_observations`
- `terminated`
- `truncated`
- `episode_ids`

A JSON sidecar stores experiment metadata.

## Inspect dataset

```bash
python scripts/inspect_dataset.py data/pilot_random.npz
```

## Tests

```bash
pytest -q
```

## Research rules

- Never tune on final test shifts.
- Store seeds and environment/policy metadata with every dataset.
- Keep raw results immutable.
- Do not call a behavior policy "expert" until quantitatively justified.
- Do not use one seed as a primary result.
- Freeze the final safety definition before the headline experiments.
