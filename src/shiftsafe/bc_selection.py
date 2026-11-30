from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
import csv

import numpy as np
import torch

from shiftsafe.bc import (
    BCActor,
    fit_observation_normalizer,
    normalize_observations,
    set_training_seed,
)


@dataclass(frozen=True)
class BCEpisodeSplit:
    train_episode_ids: tuple[int, ...]
    validation_episode_ids: tuple[int, ...]


def load_schedule(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def make_stratified_episode_split(
    schedule_rows: list[dict],
    *,
    validation_fraction: float = 0.20,
    seed: int = 20261008,
) -> BCEpisodeSplit:
    """Deterministic split stratified by behavior source and season quarter.

    Each stratum with >=2 episodes keeps at least one episode in both train and
    validation. Single-episode strata remain in train.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")

    strata: dict[tuple[str, int], list[int]] = defaultdict(list)

    for row in schedule_rows:
        ep = int(row["episode_id"])
        day = int(row["day_seed"])
        behavior = row["behavior"]
        quarter = min(3, day * 4 // 365)
        strata[(behavior, quarter)].append(ep)

    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []

    for key in sorted(strata):
        ids = np.array(sorted(strata[key]), dtype=np.int64)
        ids = ids[rng.permutation(len(ids))]

        if len(ids) == 1:
            n_val = 0
        else:
            n_val = int(round(len(ids) * validation_fraction))
            n_val = max(1, min(len(ids) - 1, n_val))

        val.extend(int(x) for x in ids[:n_val])
        train.extend(int(x) for x in ids[n_val:])

    train = sorted(train)
    val = sorted(val)

    if set(train) & set(val):
        raise RuntimeError("train/validation episode overlap")
    all_eps = {int(r["episode_id"]) for r in schedule_rows}
    if set(train) | set(val) != all_eps:
        raise RuntimeError("episode split does not cover schedule")

    return BCEpisodeSplit(tuple(train), tuple(val))


def _losses(model, x_t, y_t, indices: np.ndarray) -> tuple[float, float]:
    idx_t = torch.from_numpy(indices.astype(np.int64, copy=False))
    model.eval()
    with torch.no_grad():
        pred = model(x_t[idx_t])
        target = y_t[idx_t]
        mse = torch.mean((pred - target) ** 2).item()
        mae = torch.mean(torch.abs(pred - target)).item()
    return float(mse), float(mae)


def sweep_bc_epochs(
    observations: np.ndarray,
    actions: np.ndarray,
    episode_ids: np.ndarray,
    behavior_by_episode: dict[int, str],
    split: BCEpisodeSplit,
    *,
    checkpoints: tuple[int, ...] = (1, 2, 5, 10, 20, 30, 40, 50),
    seed: int = 0,
    hidden_sizes: tuple[int, ...] = (256, 256),
    learning_rate: float = 3e-4,
    batch_size: int = 512,
) -> tuple[list[dict], dict[int, dict[str, torch.Tensor]], np.ndarray, np.ndarray]:
    """Train on train episodes only and report offline held-out imitation loss."""
    if not checkpoints:
        raise ValueError("checkpoints cannot be empty")
    if tuple(sorted(set(checkpoints))) != checkpoints:
        raise ValueError("checkpoints must be strictly increasing and unique")

    set_training_seed(seed)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    obs = np.asarray(observations, dtype=np.float32)
    act = np.asarray(actions, dtype=np.float32)
    eps = np.asarray(episode_ids)

    train_mask = np.isin(eps, np.asarray(split.train_episode_ids))
    val_mask = np.isin(eps, np.asarray(split.validation_episode_ids))

    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)

    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("empty train or validation transition split")

    # No leakage: fit normalizer on training episodes only.
    obs_mean, obs_std = fit_observation_normalizer(obs[train_idx])
    x = normalize_observations(obs, obs_mean, obs_std)

    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(act)

    model = BCActor(
        obs_dim=obs.shape[1],
        action_dim=act.shape[1],
        hidden_sizes=hidden_sizes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    rng = np.random.default_rng(seed)
    max_epoch = max(checkpoints)
    rows: list[dict] = []
    states: dict[int, dict[str, torch.Tensor]] = {}

    # Build validation transition indices per source behavior.
    val_behavior_indices: dict[str, np.ndarray] = {}
    for behavior in sorted(set(behavior_by_episode.values())):
        behavior_eps = [
            ep for ep in split.validation_episode_ids
            if behavior_by_episode[int(ep)] == behavior
        ]
        idx = np.flatnonzero(np.isin(eps, np.asarray(behavior_eps)))
        if len(idx):
            val_behavior_indices[behavior] = idx

    for epoch in range(1, max_epoch + 1):
        permutation = rng.permutation(train_idx)

        model.train()
        for start in range(0, len(permutation), batch_size):
            idx_np = permutation[start : start + batch_size]
            idx_t = torch.from_numpy(idx_np.astype(np.int64, copy=False))
            pred = model(x_t[idx_t])
            loss = torch.mean((pred - y_t[idx_t]) ** 2)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        if epoch not in checkpoints:
            continue

        train_mse, train_mae = _losses(model, x_t, y_t, train_idx)
        val_mse, val_mae = _losses(model, x_t, y_t, val_idx)

        behavior_mses = {}
        for behavior, idx in val_behavior_indices.items():
            behavior_mses[behavior] = _losses(model, x_t, y_t, idx)[0]

        macro_behavior_mse = float(np.mean(list(behavior_mses.values())))

        row = {
            "epoch": epoch,
            "train_mse": train_mse,
            "train_mae": train_mae,
            "validation_mse": val_mse,
            "validation_mae": val_mae,
            "validation_macro_behavior_mse": macro_behavior_mse,
        }

        for behavior, value in behavior_mses.items():
            key = "val_mse_" + behavior.replace(".", "_")
            row[key] = float(value)

        rows.append(row)
        states[epoch] = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

    return rows, states, obs_mean, obs_std
