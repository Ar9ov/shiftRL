from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import random
from typing import Sequence

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class BCConfig:
    hidden_sizes: tuple[int, ...] = (256, 256)
    learning_rate: float = 3e-4
    batch_size: int = 512
    epochs: int = 50
    weight_decay: float = 0.0


class BCActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
    ):
        super().__init__()
        dims = [int(obs_dim), *[int(x) for x in hidden_sizes], int(action_dim)]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-2], dims[-1]))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_observation_normalizer(
    observations: np.ndarray,
    *,
    min_std: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(observations, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.maximum(std, float(min_std))
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_observations(
    observations: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    x = np.asarray(observations, dtype=np.float32)
    return (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)


def set_training_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for deterministic CPU BC training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def train_bc(
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    seed: int,
    config: BCConfig,
    device: str = "cpu",
) -> tuple[BCActor, np.ndarray, np.ndarray, list[dict[str, float]]]:
    if device != "cpu":
        raise ValueError(
            "BC v1 intentionally supports device='cpu' only for strict reproducibility."
        )

    set_training_seed(seed)

    obs = np.asarray(observations, dtype=np.float32)
    act = np.asarray(actions, dtype=np.float32)

    if obs.ndim != 2 or act.ndim != 2:
        raise ValueError("observations and actions must be rank-2 arrays")
    if len(obs) != len(act):
        raise ValueError("observations/actions length mismatch")
    if len(obs) == 0:
        raise ValueError("dataset is empty")

    obs_mean, obs_std = fit_observation_normalizer(obs)
    x = normalize_observations(obs, obs_mean, obs_std)

    x_t = torch.from_numpy(x).to(device)
    y_t = torch.from_numpy(act).to(device)

    model = BCActor(
        obs_dim=obs.shape[1],
        action_dim=act.shape[1],
        hidden_sizes=config.hidden_sizes,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    rng = np.random.default_rng(seed)
    n = len(obs)
    history: list[dict[str, float]] = []

    for epoch in range(config.epochs):
        permutation = rng.permutation(n)
        weighted_loss = 0.0
        seen = 0

        model.train()
        for start in range(0, n, config.batch_size):
            idx_np = permutation[start : start + config.batch_size]
            idx = torch.from_numpy(idx_np.astype(np.int64, copy=False))

            pred = model(x_t[idx])
            loss = torch.mean((pred - y_t[idx]) ** 2)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_n = len(idx_np)
            weighted_loss += float(loss.detach().cpu()) * batch_n
            seen += batch_n

        model.eval()
        with torch.no_grad():
            pred_all = model(x_t)
            mse = torch.mean((pred_all - y_t) ** 2).item()
            mae = torch.mean(torch.abs(pred_all - y_t)).item()

        history.append(
            {
                "epoch": float(epoch + 1),
                "batch_loss_mean": float(weighted_loss / seen),
                "train_mse": float(mse),
                "train_mae": float(mae),
            }
        )

    return model, obs_mean, obs_std, history


def save_bc_checkpoint(
    output_dir: str | Path,
    *,
    model: BCActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    history: list[dict[str, float]],
    dataset_path: str | Path,
    dataset_name: str,
    seed: int,
    config: BCConfig,
    obs_dim: int,
    action_dim: int,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "model.pt"
    norm_path = output_dir / "normalization.npz"
    history_path = output_dir / "history.csv"
    metadata_path = output_dir / "metadata.json"

    # Pure tensor state_dict so loading does not depend on pickled custom classes.
    torch.save(model.state_dict(), model_path)

    np.savez_compressed(
        norm_path,
        obs_mean=np.asarray(obs_mean, dtype=np.float32),
        obs_std=np.asarray(obs_std, dtype=np.float32),
    )

    if history:
        import csv
        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    metadata = {
        "algorithm": "behavioral_cloning",
        "version": "bc_v1",
        "dataset_name": dataset_name,
        "dataset_path": str(Path(dataset_path)),
        "dataset_sha256": sha256_file(dataset_path),
        "seed": int(seed),
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim),
        "hidden_sizes": list(config.hidden_sizes),
        "learning_rate": float(config.learning_rate),
        "batch_size": int(config.batch_size),
        "epochs": int(config.epochs),
        "weight_decay": float(config.weight_decay),
        "normalization": "per-feature mean/std fitted on the complete offline training dataset",
        "action_output": "tanh in [-1, 1]",
        "loss": "mean squared error",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "model_sha256": sha256_file(model_path),
        "normalization_sha256": sha256_file(norm_path),
        "final_train_mse": float(history[-1]["train_mse"]) if history else None,
        "final_train_mae": float(history[-1]["train_mae"]) if history else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


class BCPolicy:
    def __init__(
        self,
        model: BCActor,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        *,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.device = device

    @classmethod
    def load(cls, checkpoint_dir: str | Path, *, device: str = "cpu") -> "BCPolicy":
        checkpoint_dir = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / "metadata.json").read_text())

        model = BCActor(
            obs_dim=int(metadata["obs_dim"]),
            action_dim=int(metadata["action_dim"]),
            hidden_sizes=tuple(metadata["hidden_sizes"]),
        )
        state = torch.load(
            checkpoint_dir / "model.pt",
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state)

        norm = np.load(checkpoint_dir / "normalization.npz")
        return cls(
            model,
            obs_mean=norm["obs_mean"],
            obs_std=norm["obs_std"],
            device=device,
        )

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = normalize_observations(
            np.asarray(obs, dtype=np.float32)[None, :],
            self.obs_mean,
            self.obs_std,
        )
        x_t = torch.from_numpy(x).to(self.device)
        with torch.no_grad():
            action = self.model(x_t).cpu().numpy()[0]
        return np.clip(action, -1.0, 1.0).astype(np.float32)
