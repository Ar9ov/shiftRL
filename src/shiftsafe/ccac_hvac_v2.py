from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn


class SignedEnsembleQCritic(nn.Module):
    """
    CCAC reward critic with the same ensemble Q networks as
    the official EnsembleQCritic, but without Softplus on
    the scalar Q outputs.

    Intended ONLY for reward Q.

    Cost Q remains the official positive-output critic.
    """

    def __init__(
        self,
        q_nets: nn.ModuleList,
    ) -> None:
        super().__init__()

        # Preserve identical initialized parameter values while
        # avoiding shared module ownership with the old wrapper.
        self.q_nets = deepcopy(q_nets)

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:

        data = (
            obs
            if act is None
            else torch.cat(
                [obs, act],
                dim=-1,
            )
        )

        return [
            torch.squeeze(
                q(data),
                -1,
            )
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

        qs = torch.vstack(
            q_list
        )

        q_min = torch.min(
            qs,
            dim=0,
        ).values

        return q_min, q_list

    def loss(
        self,
        target: torch.Tensor,
        q_list: list[torch.Tensor],
    ) -> torch.Tensor:

        return sum(
            (
                (q - target) ** 2
            ).mean()
            for q in q_list
        )


def adapt_ccac_signed_reward(
    model,
):
    """
    Convert only the reward critic and reward target critic
    to signed-output critics.

    Must be called BEFORE model.setup_optimizers().
    """

    if hasattr(
        model,
        "critic_optim",
    ):
        raise RuntimeError(
            "adapt_ccac_signed_reward() must be called "
            "before setup_optimizers()"
        )

    if not hasattr(
        model.critic,
        "q_nets",
    ):
        raise TypeError(
            "reference reward critic has no q_nets"
        )

    signed = SignedEnsembleQCritic(
        model.critic.q_nets
    ).to(
        model.device
    )

    model.critic = signed

    model.critic_old = deepcopy(
        signed
    ).to(
        model.device
    )

    model.critic_old.eval()

    return model
