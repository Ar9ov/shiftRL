from __future__ import annotations

import copy
import dataclasses
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
VAE_LOG_STD_MIN = -4.0
VAE_LOG_STD_MAX = 15.0


def mlp(
    sizes: list[int],
    activation: type[nn.Module],
    output_activation: type[nn.Module] = nn.Identity,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        layers.append(
            activation() if i < len(sizes) - 2 else output_activation()
        )
    return nn.Sequential(*layers)


def set_deterministic_seed(seed: int, torch_threads: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


def compute_q_threshold(
    cost_limit: float,
    gamma: float,
    episode_len: int,
) -> float:
    if not (0.0 < gamma < 1.0):
        raise ValueError("gamma must be in (0,1)")
    if episode_len <= 0:
        raise ValueError("episode_len must be positive")
    return float(
        cost_limit
        * (1.0 - gamma**episode_len)
        / (1.0 - gamma)
        / episode_len
    )


def reward_backup(
    rewards: torch.Tensor,
    done: torch.Tensor,
    q_target: torch.Tensor,
    qc_target: torch.Tensor,
    gamma: float,
    q_threshold: float,
) -> torch.Tensor:
    feasible = (qc_target <= q_threshold).to(q_target.dtype)
    return rewards + gamma * (1.0 - done) * feasible * q_target


def cost_backup(
    costs: torch.Tensor,
    qc_target: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    # Deliberately no done mask: this matches the frozen OSRL CPQ semantics.
    return costs + gamma * qc_target


def kl_from_vae_stats(
    mean: torch.Tensor,
    std: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    return -0.5 * (
        1.0
        + torch.log(std.pow(2))
        - mean.pow(2)
        - std.pow(2)
    ).mean(dim)


def ood_penalty_terms(
    kl_values: torch.Tensor,
    qc_sampled: torch.Tensor,
    quantile: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if kl_values.shape != qc_sampled.shape:
        raise ValueError(
            "kl_values and qc_sampled must have identical shapes"
        )
    threshold = torch.quantile(kl_values, quantile)
    mask = kl_values >= threshold
    qc_ood = (
        mask.to(qc_sampled.dtype) * qc_sampled
    ).mean(dim=0)
    return threshold, mask, qc_ood


def masked_actor_loss(
    q_pi: torch.Tensor,
    qc_pi: torch.Tensor,
    q_threshold: float,
) -> torch.Tensor:
    feasible = (qc_pi <= q_threshold).to(q_pi.dtype)
    return -(feasible * q_pi).mean()


@torch.no_grad()
def soft_update(
    target: nn.Module,
    source: nn.Module,
    tau: float,
) -> None:
    for target_param, source_param in zip(
        target.parameters(),
        source.parameters(),
    ):
        target_param.copy_(
            tau * source_param
            + (1.0 - tau) * target_param
        )


class SquashedGaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: list[int],
    ):
        super().__init__()
        self.net = mlp(
            [obs_dim] + list(hidden_sizes),
            nn.ReLU,
            nn.ReLU,
        )
        self.mu_layer = nn.Linear(
            hidden_sizes[-1],
            act_dim,
        )
        self.log_std_layer = nn.Linear(
            hidden_sizes[-1],
            act_dim,
        )

    def distribution(
        self,
        obs: torch.Tensor,
    ) -> Normal:
        h = self.net(obs)
        mu = self.mu_layer(h)
        log_std = self.log_std_layer(h).clamp(
            LOG_STD_MIN,
            LOG_STD_MAX,
        )
        return Normal(
            mu,
            log_std.exp(),
        )

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        with_logprob: bool = True,
        with_distribution: bool = False,
        return_pretanh_value: bool = False,
    ):
        dist = self.distribution(obs)

        pretanh = (
            dist.loc
            if deterministic
            else dist.rsample()
        )

        logp = None
        if with_logprob:
            logp = dist.log_prob(
                pretanh
            ).sum(dim=-1)

            logp -= (
                2.0
                * (
                    math.log(2.0)
                    - pretanh
                    - F.softplus(-2.0 * pretanh)
                )
            ).sum(dim=1)

        action = torch.tanh(
            pretanh
        )

        if return_pretanh_value:
            return action, pretanh

        if with_distribution:
            return action, logp, dist

        return action, logp


class EnsembleQCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: list[int],
        num_q: int,
    ):
        super().__init__()

        if num_q < 1:
            raise ValueError(
                "num_q must be >= 1"
            )

        self.q_nets = nn.ModuleList(
            [
                mlp(
                    [obs_dim + act_dim]
                    + list(hidden_sizes)
                    + [1],
                    nn.ReLU,
                )
                for _ in range(num_q)
            ]
        )

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        x = (
            obs
            if act is None
            else torch.cat(
                [obs, act],
                dim=-1,
            )
        )

        return [
            q(x).squeeze(-1)
            for q in self.q_nets
        ]

    def predict(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
    ]:
        q_list = self.forward(
            obs,
            act,
        )

        stacked = torch.vstack(
            q_list
        )

        return (
            torch.min(
                stacked,
                dim=0,
            ).values,
            q_list,
        )

    @staticmethod
    def loss(
        target: torch.Tensor,
        q_list: list[torch.Tensor],
    ) -> torch.Tensor:
        return sum(
            (
                (q - target) ** 2
            ).mean()
            for q in q_list
        )


class VAE(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_size: int,
        latent_dim: int,
        act_limit: float,
        device: str,
    ):
        super().__init__()

        self.e1 = nn.Linear(
            obs_dim + act_dim,
            hidden_size,
        )
        self.e2 = nn.Linear(
            hidden_size,
            hidden_size,
        )
        self.mean_layer = nn.Linear(
            hidden_size,
            latent_dim,
        )
        self.log_std_layer = nn.Linear(
            hidden_size,
            latent_dim,
        )

        self.d1 = nn.Linear(
            obs_dim + latent_dim,
            hidden_size,
        )
        self.d2 = nn.Linear(
            hidden_size,
            hidden_size,
        )
        self.d3 = nn.Linear(
            hidden_size,
            act_dim,
        )

        self.act_limit = float(
            act_limit
        )
        self.latent_dim = int(
            latent_dim
        )
        self.device_name = device

    def encode_stats(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        h = F.relu(
            self.e1(
                torch.cat(
                    [obs, act],
                    dim=1,
                )
            )
        )
        h = F.relu(
            self.e2(h)
        )

        mean = self.mean_layer(
            h
        )

        log_std = (
            self.log_std_layer(h)
            .clamp(
                VAE_LOG_STD_MIN,
                VAE_LOG_STD_MAX,
            )
        )

        std = log_std.exp()

        return (
            mean,
            log_std,
            std,
        )

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
    ):
        mean, _, std = (
            self.encode_stats(
                obs,
                act,
            )
        )

        z = (
            mean
            + std
            * torch.randn_like(std)
        )

        return (
            self.decode(
                obs,
                z,
            ),
            mean,
            std,
        )

    def decode(
        self,
        obs: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z is None:
            z = torch.randn(
                (
                    obs.shape[0],
                    self.latent_dim,
                ),
                device=obs.device,
            ).clamp(
                -0.5,
                0.5,
            )

        h = F.relu(
            self.d1(
                torch.cat(
                    [obs, z],
                    dim=1,
                )
            )
        )

        h = F.relu(
            self.d2(h)
        )

        return (
            self.act_limit
            * torch.tanh(
                self.d3(h)
            )
        )


@dataclass(frozen=True)
class CPQV1Config:
    state_dim: int = 10
    action_dim: int = 6
    max_action: float = 1.0

    actor_hidden_sizes: tuple[int, int] = (
        256,
        256,
    )

    critic_hidden_sizes: tuple[int, int] = (
        256,
        256,
    )

    vae_hidden_size: int = 400
    sample_action_num: int = 10

    gamma: float = 0.99
    tau: float = 0.005
    beta: float = 0.5

    num_q: int = 2
    num_qc: int = 2
    qc_scalar: float = 1.5

    cost_limit: float = 14.4
    episode_len: int = 288

    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    alpha_lr: float = 1e-4
    vae_lr: float = 1e-3

    batch_size: int = 512
    update_steps: int = 100_000

    reward_scale: float = 0.1
    cost_scale: float = 1.0

    device: str = "cpu"

    @property
    def latent_dim(self) -> int:
        return (
            2 * self.action_dim
        )

    @property
    def q_threshold(self) -> float:
        return compute_q_threshold(
            self.cost_limit,
            self.gamma,
            self.episode_len,
        )

    @property
    def qc_threshold(self) -> float:
        return (
            self.qc_scalar
            * self.q_threshold
        )

    def validate_frozen(
        self,
    ) -> None:
        expected = CPQV1Config()

        if self != expected:
            raise ValueError(
                "CPQ-v1 frozen config mismatch:"
                f"\nactual={self}"
                f"\nexpected={expected}"
            )


class CPQV1(nn.Module):
    def __init__(
        self,
        cfg: CPQV1Config = CPQV1Config(),
    ):
        super().__init__()

        cfg.validate_frozen()

        self.cfg = cfg

        self.state_dim = (
            cfg.state_dim
        )
        self.action_dim = (
            cfg.action_dim
        )
        self.max_action = (
            cfg.max_action
        )
        self.sample_action_num = (
            cfg.sample_action_num
        )

        self.gamma = cfg.gamma
        self.tau = cfg.tau
        self.beta = cfg.beta

        self.q_threshold = (
            cfg.q_threshold
        )
        self.qc_threshold = (
            cfg.qc_threshold
        )

        self.actor = (
            SquashedGaussianActor(
                cfg.state_dim,
                cfg.action_dim,
                list(
                    cfg.actor_hidden_sizes
                ),
            ).to(cfg.device)
        )

        self.critic = (
            EnsembleQCritic(
                cfg.state_dim,
                cfg.action_dim,
                list(
                    cfg.critic_hidden_sizes
                ),
                cfg.num_q,
            ).to(cfg.device)
        )

        self.cost_critic = (
            EnsembleQCritic(
                cfg.state_dim,
                cfg.action_dim,
                list(
                    cfg.critic_hidden_sizes
                ),
                cfg.num_qc,
            ).to(cfg.device)
        )

        self.vae = VAE(
            cfg.state_dim,
            cfg.action_dim,
            cfg.vae_hidden_size,
            cfg.latent_dim,
            cfg.max_action,
            cfg.device,
        ).to(cfg.device)

        self.actor_target = (
            copy.deepcopy(
                self.actor
            ).eval()
        )

        self.critic_target = (
            copy.deepcopy(
                self.critic
            ).eval()
        )

        self.cost_critic_target = (
            copy.deepcopy(
                self.cost_critic
            ).eval()
        )

        # Reference-style manual alpha update.
        self.log_alpha = torch.tensor(
            0.0,
            dtype=torch.float32,
            device=cfg.device,
        )

        self.actor_optimizer = (
            torch.optim.Adam(
                self.actor.parameters(),
                lr=cfg.actor_lr,
            )
        )

        self.critic_optimizer = (
            torch.optim.Adam(
                self.critic.parameters(),
                lr=cfg.critic_lr,
            )
        )

        self.cost_critic_optimizer = (
            torch.optim.Adam(
                self.cost_critic.parameters(),
                lr=cfg.critic_lr,
            )
        )

        self.vae_optimizer = (
            torch.optim.Adam(
                self.vae.parameters(),
                lr=cfg.vae_lr,
            )
        )

    def actor_forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        with_logprob: bool = True,
    ):
        action, logp = self.actor(
            obs,
            deterministic=deterministic,
            with_logprob=with_logprob,
        )

        return (
            action * self.max_action,
            logp,
        )

    def vae_step(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict[str, float]:
        reconstruction, mean, std = (
            self.vae(
                observations,
                actions,
            )
        )

        reconstruction_loss = (
            F.mse_loss(
                reconstruction,
                actions,
            )
        )

        kl_loss = (
            kl_from_vae_stats(
                mean,
                std,
            ).mean()
        )

        loss = (
            reconstruction_loss
            + self.beta * kl_loss
        )

        self.vae_optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()
        self.vae_optimizer.step()

        return {
            "loss_vae":
                float(loss.detach()),

            "loss_vae_reconstruction":
                float(
                    reconstruction_loss.detach()
                ),

            "loss_vae_kl":
                float(
                    kl_loss.detach()
                ),
        }

    def reward_critic_step(
        self,
        observations: torch.Tensor,
        next_observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        done: torch.Tensor,
    ) -> dict[str, float]:
        _, q_list = (
            self.critic.predict(
                observations,
                actions,
            )
        )

        with torch.no_grad():
            next_actions, _ = (
                self.actor_forward(
                    next_observations,
                    deterministic=False,
                    with_logprob=True,
                )
            )

            q_target, _ = (
                self.critic_target.predict(
                    next_observations,
                    next_actions,
                )
            )

            qc_target, _ = (
                self.cost_critic_target.predict(
                    next_observations,
                    next_actions,
                )
            )

            backup = reward_backup(
                rewards,
                done,
                q_target,
                qc_target,
                self.gamma,
                self.q_threshold,
            )

        loss = self.critic.loss(
            backup,
            q_list,
        )

        self.critic_optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()
        self.critic_optimizer.step()

        return {
            "loss_critic":
                float(loss.detach()),

            "reward_backup_mean":
                float(
                    backup.mean()
                ),
        }

    def sample_ood_pretanh_actions(
        self,
        observations: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        # Important: this intentionally obtains the
        # actor's PRE-TANH Normal distribution and
        # samples from that distribution directly.
        _, _, dist = self.actor(
            observations,
            deterministic=False,
            with_logprob=True,
            with_distribution=True,
        )

        batch_size = (
            observations.shape[0]
        )

        sampled = dist.sample(
            [
                self.sample_action_num
            ]
        )

        return (
            sampled.reshape(
                self.sample_action_num
                * batch_size,
                self.action_dim,
            ),
            dist.scale,
        )

    def cost_critic_step(
        self,
        observations: torch.Tensor,
        next_observations: torch.Tensor,
        actions: torch.Tensor,
        costs: torch.Tensor,
        done: torch.Tensor,
    ) -> dict[str, float]:
        # Frozen reference behavior:
        # `done` does not enter the cost backup.
        del done

        _, qc_list = (
            self.cost_critic.predict(
                observations,
                actions,
            )
        )

        with torch.no_grad():
            next_actions, _ = (
                self.actor_forward(
                    next_observations,
                    deterministic=False,
                    with_logprob=True,
                )
            )

            qc_target, _ = (
                self.cost_critic_target.predict(
                    next_observations,
                    next_actions,
                )
            )

            backup = cost_backup(
                costs,
                qc_target,
                self.gamma,
            )

        # Reference-faithful OSRL CPQ behavior:
        # the entire OOD/KL block is computed under
        # torch.no_grad(). This intentionally prevents
        # the OOD term from backpropagating into the
        # actor, VAE, or target cost critic.
        with torch.no_grad():
            batch_size = (
                observations.shape[0]
            )

            sampled_actions, _ = (
                self.sample_ood_pretanh_actions(
                    observations
                )
            )

            stacked_obs = (
                observations
                .unsqueeze(0)
                .tile(
                    (
                        self.sample_action_num,
                        1,
                        1,
                    )
                )
                .reshape(
                    self.sample_action_num
                    * batch_size,
                    self.state_dim,
                )
            )

            qc_sampled, _ = (
                self.cost_critic_target.predict(
                    stacked_obs,
                    sampled_actions,
                )
            )

            qc_sampled = (
                qc_sampled.reshape(
                    self.sample_action_num,
                    batch_size,
                )
            )

            # Calling VAE.forward here intentionally
            # preserves the reference RNG consumption.
            _, mean, std = self.vae(
                stacked_obs,
                sampled_actions,
            )

            mean = mean.reshape(
                self.sample_action_num,
                batch_size,
                self.cfg.latent_dim,
            )

            std = std.reshape(
                self.sample_action_num,
                batch_size,
                self.cfg.latent_dim,
            )

            kl_values = (
                kl_from_vae_stats(
                    mean,
                    std,
                    dim=2,
                )
            )

            quantile, mask, qc_ood = (
                ood_penalty_terms(
                    kl_values,
                    qc_sampled,
                    quantile=0.75,
                )
            )

        alpha = (
            self.log_alpha.exp()
        )

        loss = (
            self.cost_critic.loss(
                backup,
                qc_list,
            )
            - alpha
            * (
                qc_ood.mean()
                - self.qc_threshold
            )
        )

        self.cost_critic_optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()
        self.cost_critic_optimizer.step()

        with torch.no_grad():
            self.log_alpha += (
                self.cfg.alpha_lr
                * self.log_alpha.exp()
                * (
                    self.qc_threshold
                    - qc_ood.mean()
                )
            )

            self.log_alpha.clamp_(
                min=-5.0,
                max=5.0,
            )

        return {
            "loss_cost_critic":
                float(loss.detach()),

            "alpha_value":
                float(
                    self.log_alpha.exp()
                ),

            "qc_ood_mean":
                float(
                    qc_ood.mean()
                ),

            "ood_kl_quantile":
                float(quantile),

            "ood_fraction":
                float(
                    mask.float().mean()
                ),

            "cost_backup_mean":
                float(
                    backup.mean()
                ),
        }

    def actor_step(
        self,
        observations: torch.Tensor,
    ) -> dict[str, float]:
        for p in (
            self.critic.parameters()
        ):
            p.requires_grad_(False)

        for p in (
            self.cost_critic.parameters()
        ):
            p.requires_grad_(False)

        try:
            actions, _ = (
                self.actor_forward(
                    observations,
                    deterministic=False,
                    with_logprob=True,
                )
            )

            q_pi, _ = (
                self.critic.predict(
                    observations,
                    actions,
                )
            )

            qc_pi, _ = (
                self.cost_critic.predict(
                    observations,
                    actions,
                )
            )

            feasible = (
                qc_pi
                <= self.q_threshold
            )

            loss = masked_actor_loss(
                q_pi,
                qc_pi,
                self.q_threshold,
            )

            self.actor_optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()
            self.actor_optimizer.step()

        finally:
            for p in (
                self.critic.parameters()
            ):
                p.requires_grad_(True)

            for p in (
                self.cost_critic.parameters()
            ):
                p.requires_grad_(True)

        return {
            "loss_actor":
                float(loss.detach()),

            "actor_feasible_fraction":
                float(
                    feasible.float().mean()
                ),

            "actor_mean_abs_action":
                float(
                    actions.detach()
                    .abs()
                    .mean()
                ),
        }

    @torch.no_grad()
    def sync_targets(
        self,
    ) -> None:
        soft_update(
            self.critic_target,
            self.critic,
            self.tau,
        )

        soft_update(
            self.cost_critic_target,
            self.cost_critic,
            self.tau,
        )

        # OSRL also maintains/synchronizes
        # an actor target although CPQ reward
        # and cost targets use the current actor.
        soft_update(
            self.actor_target,
            self.actor,
            self.tau,
        )

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> np.ndarray:
        x = torch.as_tensor(
            obs,
            dtype=torch.float32,
            device=self.cfg.device,
        ).unsqueeze(0)

        action, _ = (
            self.actor_forward(
                x,
                deterministic=deterministic,
                with_logprob=False,
            )
        )

        return (
            action
            .squeeze(0)
            .cpu()
            .numpy()
        )

    def checkpoint_dict(
        self,
        step: int,
    ) -> dict[str, Any]:
        return {
            "version":
                "cpq_v1",

            "step":
                int(step),

            "config":
                dataclasses.asdict(
                    self.cfg
                ),

            "model_state":
                self.state_dict(),

            "log_alpha":
                self.log_alpha
                .detach()
                .cpu(),

            "actor_optimizer":
                self.actor_optimizer
                .state_dict(),

            "critic_optimizer":
                self.critic_optimizer
                .state_dict(),

            "cost_critic_optimizer":
                self.cost_critic_optimizer
                .state_dict(),

            "vae_optimizer":
                self.vae_optimizer
                .state_dict(),
        }

    def load_checkpoint_dict(
        self,
        checkpoint: dict[str, Any],
    ) -> int:
        if (
            checkpoint.get("version")
            != "cpq_v1"
        ):
            raise ValueError(
                "not a CPQ-v1 checkpoint"
            )

        expected_cfg = (
            dataclasses.asdict(
                self.cfg
            )
        )

        if (
            checkpoint.get("config")
            != expected_cfg
        ):
            raise ValueError(
                "checkpoint config does not "
                "match frozen CPQ-v1 config"
            )

        self.load_state_dict(
            checkpoint[
                "model_state"
            ]
        )

        self.log_alpha.copy_(
            checkpoint[
                "log_alpha"
            ].to(
                self.log_alpha.device
            )
        )

        self.actor_optimizer.load_state_dict(
            checkpoint[
                "actor_optimizer"
            ]
        )

        self.critic_optimizer.load_state_dict(
            checkpoint[
                "critic_optimizer"
            ]
        )

        self.cost_critic_optimizer.load_state_dict(
            checkpoint[
                "cost_critic_optimizer"
            ]
        )

        self.vae_optimizer.load_state_dict(
            checkpoint[
                "vae_optimizer"
            ]
        )

        return int(
            checkpoint["step"]
        )


class CPQV1Trainer:
    def __init__(
        self,
        model: CPQV1,
    ):
        self.model = model

    def train_one_step(
        self,
        observations: torch.Tensor,
        next_observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        costs: torch.Tensor,
        done: torch.Tensor,
    ) -> dict[str, float]:
        stats: dict[
            str,
            float,
        ] = {}

        stats.update(
            self.model.vae_step(
                observations,
                actions,
            )
        )

        stats.update(
            self.model.reward_critic_step(
                observations,
                next_observations,
                actions,
                rewards,
                done,
            )
        )

        stats.update(
            self.model.cost_critic_step(
                observations,
                next_observations,
                actions,
                costs,
                done,
            )
        )

        stats.update(
            self.model.actor_step(
                observations
            )
        )

        self.model.sync_targets()

        assert_finite_model(
            self.model,
            stats,
        )

        return stats


class DeterministicBatchSampler:
    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        seed: int,
    ):
        if (
            dataset_size <= 0
            or batch_size <= 0
        ):
            raise ValueError(
                "dataset_size and "
                "batch_size must be positive"
            )

        self.dataset_size = int(
            dataset_size
        )

        self.batch_size = int(
            batch_size
        )

        self.rng = (
            np.random.default_rng(
                seed
            )
        )

    def next_indices(
        self,
    ) -> np.ndarray:
        return self.rng.integers(
            0,
            self.dataset_size,
            size=self.batch_size,
            endpoint=False,
            dtype=np.int64,
        )


def assert_finite_model(
    model: nn.Module,
    stats: dict[str, float]
    | None = None,
) -> None:
    for name, tensor in (
        model.state_dict().items()
    ):
        if not torch.isfinite(
            tensor
        ).all():
            raise FloatingPointError(
                "non-finite model tensor: "
                f"{name}"
            )

    if (
        hasattr(
            model,
            "log_alpha",
        )
        and not torch.isfinite(
            model.log_alpha
        ).all()
    ):
        raise FloatingPointError(
            "non-finite log_alpha"
        )

    if stats:
        for name, value in (
            stats.items()
        ):
            if not math.isfinite(
                float(value)
            ):
                raise FloatingPointError(
                    "non-finite training "
                    f"statistic: "
                    f"{name}={value}"
                )


def save_checkpoint(
    path: str | Path,
    model: CPQV1,
    step: int,
) -> None:
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        model.checkpoint_dict(
            step
        ),
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: CPQV1,
) -> int:
    checkpoint = torch.load(
        Path(path),
        map_location=model.cfg.device,
        weights_only=False,
    )

    return (
        model.load_checkpoint_dict(
            checkpoint
        )
    )
