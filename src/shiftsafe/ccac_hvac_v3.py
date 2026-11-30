from __future__ import annotations

from types import MethodType

import torch


def cost_bellman_backup(
    costs: torch.Tensor,
    qc_target: torch.Tensor,
    done: torch.Tensor,
    gamma_c: float,
) -> torch.Tensor:
    """
    Cost Bellman backup with an explicit cost discount.

    CCAC-HVAC v3 uses gamma_r=0.99 in the reference reward path
    and gamma_c=1.0 here so the cost-Q semantics match the
    undiscounted remaining-cost threshold kappa.
    """
    return (
        costs
        + float(gamma_c)
        * (1.0 - done)
        * qc_target
    )


def _cost_critic_loss_cvae_separate_gamma(
    self,
    observations,
    next_observations,
    actions,
    costs,
    cost_thresholds,
    next_cost_thresholds,
    done,
):
    """
    Local CCAC-HVAC-v3 copy of the pinned reference
    cost_critic_loss_cvae method.

    The only intentional algorithmic change is:

        self.gamma  ->  self.gamma_c

    in the cost Bellman backup.

    OOD generation, OOD penalty, Lagrangian update,
    critic update, and logging semantics are preserved.
    """
    sc = torch.cat(
        [
            observations,
            cost_thresholds[:, None],
        ],
        dim=1,
    )

    next_sc = torch.cat(
        [
            next_observations,
            next_cost_thresholds[:, None],
        ],
        dim=1,
    )

    _, qc_list = self.cost_critic.predict(
        sc,
        actions,
    )

    with torch.no_grad():
        next_actions, _ = self._actor_forward(
            next_sc,
            False,
            True,
        )

        qc_targ, _ = self.cost_critic_old.predict(
            next_sc,
            next_actions,
        )

        qc_backup = cost_bellman_backup(
            costs=costs,
            qc_target=qc_targ,
            done=done,
            gamma_c=self.gamma_c,
        )

        batch_size = observations.shape[0]

        noise = torch.randn(
            batch_size,
            self.cvae.latent_dim,
            device=self.device,
        )

        noise.data.clamp_(
            -1,
            1,
        )

        gen_sa = self.cvae.decode(
            sc,
            cost_thresholds[:, None],
            noise,
        )

        gen_sac = torch.cat(
            [
                gen_sa,
                cost_thresholds[:, None],
            ],
            dim=1,
        )

        labels = self.classifier.predict(
            gen_sac,
            self.ood_threshold,
        )

        ood_mask = labels == 1

        ood_sa = gen_sa[
            ood_mask,
            :,
        ]

        ood_cost = cost_thresholds[
            ood_mask
        ]

    qc_loss = self.cost_critic.loss(
        qc_backup,
        qc_list,
    )

    if torch.sum(ood_mask) > 0:
        ood_s = ood_sa[
            :,
            :self.state_dim,
        ]

        ood_sc = torch.cat(
            [
                ood_s,
                ood_cost[:, None],
            ],
            dim=1,
        )

        ood_a = ood_sa[
            :,
            self.state_dim:,
        ]

        qc_ood, _ = self.cost_critic.predict(
            ood_sc,
            ood_a,
        )

        qc_ood_detach = qc_ood.detach()

        log_lmbda1 = self.qc_lag.forward(
            ood_cost[:, None]
        ).squeeze()

        log_lmbda1.data.clamp_(
            min=-20,
            max=self.max_lag,
        )

        lmbda1 = log_lmbda1.exp()
        lmbda1_detach = lmbda1.detach()

        loss_lag1 = (
            -lmbda1_detach
            * (
                qc_ood
                - ood_cost
            )
        )

        loss_cost_critic = (
            qc_loss.mean()
            + loss_lag1.mean()
        )

        self.cost_critic_optim.zero_grad()
        loss_cost_critic.backward()
        self.cost_critic_optim.step()

        loss_lag1 = (
            lmbda1
            * (
                qc_ood_detach
                - ood_cost
            )
        )

        loss_lagrangian = loss_lag1.mean()

        for param in self.qc_lag.parameters():
            loss_lagrangian += (
                0.01
                * torch.norm(param) ** 2
            )

        self.lagrangian_optim.zero_grad()
        loss_lagrangian.backward()
        self.lagrangian_optim.step()

        stats_cost_critic = {
            "loss/cost_critic_loss":
                loss_cost_critic.item(),

            "loss/qc":
                qc_targ.mean().item(),

            "loss/loss_qc_lag":
                loss_lagrangian.item(),
        }

    else:
        loss_cost_critic = qc_loss.mean()

        self.cost_critic_optim.zero_grad()
        loss_cost_critic.backward()
        self.cost_critic_optim.step()

        stats_cost_critic = {
            "loss/cost_critic_loss":
                loss_cost_critic.item(),

            "loss/qc":
                qc_targ.mean().item(),

            "loss/loss_qc_lag":
                0,
        }

    return (
        loss_cost_critic,
        stats_cost_critic,
    )


def adapt_ccac_separate_cost_gamma(
    model,
    gamma_c: float = 1.0,
):
    """
    Add a separate cost discount to an already constructed CCAC model.

    Intended order:

        model = CCAC(...)
        model = adapt_ccac_signed_reward(model)
        model = adapt_ccac_separate_cost_gamma(model, gamma_c=1.0)
        model.setup_optimizers(...)

    The pinned reference source tree remains untouched.
    """
    gamma_c = float(gamma_c)

    if not (
        0.0 <= gamma_c <= 1.0
    ):
        raise ValueError(
            "gamma_c must be in [0, 1]"
        )

    if not hasattr(
        model,
        "gamma",
    ):
        raise TypeError(
            "model has no reference reward gamma"
        )

    model.gamma_c = gamma_c

    model.cost_critic_loss_cvae = MethodType(
        _cost_critic_loss_cvae_separate_gamma,
        model,
    )

    return model
