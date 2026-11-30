from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path
import platform
import random
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TD3BCConfig:
    hidden_dim: int = 256
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    discount: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_freq: int = 2
    alpha: float = 2.5
    max_action: float = 1.0
    normalization_eps: float = 1e-3


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256, max_action: float = 1.0):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, action_dim)
        self.max_action = float(max_action)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.l1(obs))
        x = F.relu(self.l2(x))
        return self.max_action * torch.tanh(self.l3(x))


class Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        in_dim = obs_dim + action_dim
        self.l1 = nn.Linear(in_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, 1)
        self.l4 = nn.Linear(in_dim, hidden_dim)
        self.l5 = nn.Linear(hidden_dim, hidden_dim)
        self.l6 = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, action], dim=1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2

    def q1(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([obs, action], dim=1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        return self.l3(q1)


def set_training_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        arr = tensor.numpy()
        h.update(name.encode("utf-8"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _get_array(ds: Any, *names: str) -> np.ndarray:
    for name in names:
        if hasattr(ds, name):
            return np.asarray(getattr(ds, name))
    raise AttributeError(f"Dataset is missing all expected attributes: {names}")


def extract_offline_arrays(ds: Any) -> dict[str, np.ndarray]:
    obs = _get_array(ds, "observations", "obs").astype(np.float32)
    actions = _get_array(ds, "actions", "action").astype(np.float32)
    next_obs = _get_array(ds, "next_observations", "next_obs").astype(np.float32)
    rewards = _get_array(ds, "rewards", "reward").astype(np.float32).reshape(-1, 1)
    episode_ids = _get_array(ds, "episode_ids", "episode_id").reshape(-1)

    n = len(obs)
    if not all(len(x) == n for x in [actions, next_obs, rewards, episode_ids]):
        raise ValueError("Offline dataset arrays have inconsistent lengths.")
    if obs.ndim != 2 or next_obs.ndim != 2 or actions.ndim != 2:
        raise ValueError("observations, next_observations, and actions must be rank-2 arrays.")

    terminals = np.zeros((n, 1), dtype=np.float32)
    if n:
        terminals[-1, 0] = 1.0
        if n > 1:
            terminals[:-1, 0] = (episode_ids[:-1] != episode_ids[1:]).astype(np.float32)

    return {
        "observations": obs,
        "actions": actions,
        "next_observations": next_obs,
        "rewards": rewards,
        "episode_ids": episode_ids,
        "terminals": terminals,
        "not_done": 1.0 - terminals,
    }


def fit_state_normalizer(observations: np.ndarray, eps: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(observations, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0) + float(eps)
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_states(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (
        (np.asarray(x, dtype=np.float32) - np.asarray(mean, dtype=np.float32))
        / np.asarray(std, dtype=np.float32)
    ).astype(np.float32)


class TD3BCTrainer:
    def __init__(self, obs_dim: int, action_dim: int, config: TD3BCConfig, *, device: str = "cpu"):
        if device != "cpu":
            raise ValueError("TD3+BC v1 intentionally uses CPU for deterministic training.")
        self.config = config
        self.device = device

        self.actor = Actor(obs_dim, action_dim, config.hidden_dim, config.max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = Critic(obs_dim, action_dim, config.hidden_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.total_it = 0

    @torch.no_grad()
    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        tau = self.config.tau
        for p, tp in zip(source.parameters(), target.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        rewards: torch.Tensor,
        not_done: torch.Tensor,
    ) -> dict[str, float]:
        self.total_it += 1
        cfg = self.config

        with torch.no_grad():
            noise = (torch.randn_like(actions) * cfg.policy_noise).clamp(
                -cfg.noise_clip, cfg.noise_clip
            )
            next_action = (self.actor_target(next_obs) + noise).clamp(
                -cfg.max_action, cfg.max_action
            )
            target_q1, target_q2 = self.critic_target(next_obs, next_action)
            target_q = torch.minimum(target_q1, target_q2)
            target_q = rewards + not_done * cfg.discount * target_q

        current_q1, current_q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        metrics = {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float("nan"),
            "bc_loss": float("nan"),
            "q_mean": float("nan"),
            "lambda": float("nan"),
        }

        if self.total_it % cfg.policy_freq == 0:
            pi = self.actor(obs)
            q = self.critic.q1(obs, pi)
            denom = q.abs().mean().detach().clamp_min(1e-6)
            lmbda = cfg.alpha / denom
            bc_loss = F.mse_loss(pi, actions)
            actor_loss = -lmbda * q.mean() + bc_loss

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()

            self._soft_update(self.critic, self.critic_target)
            self._soft_update(self.actor, self.actor_target)

            metrics.update(
                {
                    "actor_loss": float(actor_loss.detach().cpu()),
                    "bc_loss": float(bc_loss.detach().cpu()),
                    "q_mean": float(q.mean().detach().cpu()),
                    "lambda": float(lmbda.detach().cpu()),
                }
            )

        return metrics


def train_td3bc(
    ds: Any,
    *,
    seed: int,
    updates: int | None = None,
    config: TD3BCConfig | None = None,
    log_every: int = 1000,
    device: str = "cpu",
):
    cfg = config or TD3BCConfig()
    arrays = extract_offline_arrays(ds)

    n = len(arrays["observations"])
    if n == 0:
        raise ValueError("Offline dataset is empty.")
    if updates is None:
        updates = n
    if updates <= 0:
        raise ValueError("updates must be positive.")

    set_training_seed(seed)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    obs_mean, obs_std = fit_state_normalizer(arrays["observations"], eps=cfg.normalization_eps)
    obs_norm = normalize_states(arrays["observations"], obs_mean, obs_std)
    next_obs_norm = normalize_states(arrays["next_observations"], obs_mean, obs_std)

    obs_t = torch.from_numpy(obs_norm).to(device)
    actions_t = torch.from_numpy(arrays["actions"]).to(device)
    next_obs_t = torch.from_numpy(next_obs_norm).to(device)
    rewards_t = torch.from_numpy(arrays["rewards"]).to(device)
    not_done_t = torch.from_numpy(arrays["not_done"]).to(device)

    trainer = TD3BCTrainer(
        obs_dim=obs_norm.shape[1],
        action_dim=arrays["actions"].shape[1],
        config=cfg,
        device=device,
    )

    rng = np.random.default_rng(seed)
    history = []
    accum = []

    def flush(step: int) -> None:
        if not accum:
            return
        row = {"update": float(step)}
        for key in ["critic_loss", "actor_loss", "bc_loss", "q_mean", "lambda"]:
            vals = np.asarray([x[key] for x in accum], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            row[key] = float(finite.mean()) if len(finite) else float("nan")
        history.append(row)
        accum.clear()

    for step in range(1, int(updates) + 1):
        idx_np = rng.integers(0, n, size=cfg.batch_size, endpoint=False)
        idx = torch.from_numpy(idx_np.astype(np.int64, copy=False))

        metrics = trainer.update(
            obs_t[idx],
            actions_t[idx],
            next_obs_t[idx],
            rewards_t[idx],
            not_done_t[idx],
        )
        accum.append(metrics)

        if step % log_every == 0 or step == updates:
            flush(step)

    return trainer, obs_mean, obs_std, history, arrays


def save_td3bc_checkpoint(
    output_dir: str | Path,
    *,
    trainer: TD3BCTrainer,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    history,
    dataset_path: str | Path,
    dataset_name: str,
    seed: int,
    updates: int,
    n_transitions: int,
    config: TD3BCConfig,
    obs_dim: int,
    action_dim: int,
):
    import csv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    actor_path = output_dir / "actor.pt"
    critic_path = output_dir / "critic.pt"
    actor_target_path = output_dir / "actor_target.pt"
    critic_target_path = output_dir / "critic_target.pt"
    norm_path = output_dir / "normalization.npz"
    history_path = output_dir / "history.csv"
    metadata_path = output_dir / "metadata.json"

    torch.save(trainer.actor.state_dict(), actor_path)
    torch.save(trainer.critic.state_dict(), critic_path)
    torch.save(trainer.actor_target.state_dict(), actor_target_path)
    torch.save(trainer.critic_target.state_dict(), critic_target_path)

    np.savez_compressed(
        norm_path,
        obs_mean=np.asarray(obs_mean, dtype=np.float32),
        obs_std=np.asarray(obs_std, dtype=np.float32),
    )

    if history:
        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    metadata = {
        "algorithm": "TD3+BC",
        "version": "td3bc_v1",
        "reference": "Fujimoto & Gu (NeurIPS 2021), official TD3+BC defaults",
        "dataset_name": dataset_name,
        "dataset_path": str(Path(dataset_path)),
        "dataset_sha256": sha256_file(dataset_path),
        "seed": int(seed),
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim),
        "n_transitions": int(n_transitions),
        "updates": int(updates),
        "updates_per_transition": float(updates / n_transitions),
        "reward_processing": "none; native SustainGym reward",
        "terminal_handling": "terminal at each episode boundary derived from episode_ids",
        "state_normalization": f"mean/std on full offline dataset; std += {config.normalization_eps}",
        "hidden_dim": int(config.hidden_dim),
        "actor_lr": float(config.actor_lr),
        "critic_lr": float(config.critic_lr),
        "batch_size": int(config.batch_size),
        "discount": float(config.discount),
        "tau": float(config.tau),
        "policy_noise": float(config.policy_noise),
        "noise_clip": float(config.noise_clip),
        "policy_freq": int(config.policy_freq),
        "alpha": float(config.alpha),
        "max_action": float(config.max_action),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "actor_file_sha256": sha256_file(actor_path),
        "critic_file_sha256": sha256_file(critic_path),
        "normalization_sha256": sha256_file(norm_path),
        "actor_parameter_sha256": state_dict_sha256(trainer.actor.state_dict()),
        "critic_parameter_sha256": state_dict_sha256(trainer.critic.state_dict()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


class TD3BCPolicy:
    def __init__(self, actor: Actor, obs_mean: np.ndarray, obs_std: np.ndarray, *, device: str = "cpu"):
        self.actor = actor.to(device)
        self.actor.eval()
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.device = device

    @classmethod
    def load(cls, checkpoint_dir: str | Path, *, device: str = "cpu"):
        checkpoint_dir = Path(checkpoint_dir)
        meta = json.loads((checkpoint_dir / "metadata.json").read_text())

        actor = Actor(
            obs_dim=int(meta["obs_dim"]),
            action_dim=int(meta["action_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            max_action=float(meta["max_action"]),
        )
        state = torch.load(checkpoint_dir / "actor.pt", map_location=device, weights_only=True)
        actor.load_state_dict(state)

        norm = np.load(checkpoint_dir / "normalization.npz")
        return cls(actor, obs_mean=norm["obs_mean"], obs_std=norm["obs_std"], device=device)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = normalize_states(
            np.asarray(obs, dtype=np.float32)[None, :],
            self.obs_mean,
            self.obs_std,
        )
        x_t = torch.from_numpy(x).to(self.device)
        with torch.no_grad():
            action = self.actor(x_t).cpu().numpy()[0]
        return np.clip(action, -1.0, 1.0).astype(np.float32)
