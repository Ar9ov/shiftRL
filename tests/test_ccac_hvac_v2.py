from __future__ import annotations

import torch
import torch.nn as nn

from shiftsafe.ccac_hvac_v2 import (
    SignedEnsembleQCritic,
    adapt_ccac_signed_reward,
)
from shiftsafe.ccac_reference_compat import (
    load_reference_ccac,
)


REFERENCE_OSRL = (
    "references/shiftsafe_v1/CCAC/OSRL"
)


def make_model():
    torch.manual_seed(0)

    CCAC = load_reference_ccac(
        REFERENCE_OSRL
    )

    return CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,

        state_min=torch.full(
            (10,),
            -1.0,
        ).numpy(),

        state_max=torch.full(
            (10,),
            1.0,
        ).numpy(),

        a_hidden_sizes=[
            32,
            32,
        ],

        c_hidden_sizes=[
            32,
            32,
        ],

        vae_hidden_sizes=32,
        vae_latent_sizes=8,

        cost_conditioned=True,

        gamma=0.99,
        tau=0.005,
        beta=0.5,

        num_q=2,
        num_qc=2,

        ood_threshold=0.5,
        max_lag=5.0,

        episode_len=288,

        device="cpu",
    )


def last_linear(net):
    for module in reversed(
        list(net.modules())
    ):
        if isinstance(
            module,
            nn.Linear,
        ):
            return module

    raise RuntimeError(
        "no Linear layer found"
    )


def test_signed_reward_can_be_negative():
    model = make_model()

    model = adapt_ccac_signed_reward(
        model
    )

    assert isinstance(
        model.critic,
        SignedEnsembleQCritic,
    )

    for q in model.critic.q_nets:
        layer = last_linear(q)

        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.fill_(-2.0)

    obs = torch.zeros(
        8,
        11,
    )

    act = torch.zeros(
        8,
        6,
    )

    q, _ = model.critic.predict(
        obs,
        act,
    )

    assert torch.all(
        q < 0
    )

    assert torch.allclose(
        q,
        torch.full_like(
            q,
            -2.0,
        ),
    )


def test_cost_critic_remains_positive():
    model = make_model()

    model = adapt_ccac_signed_reward(
        model
    )

    assert not isinstance(
        model.cost_critic,
        SignedEnsembleQCritic,
    )

    for q in model.cost_critic.q_nets:
        layer = last_linear(q)

        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.fill_(-2.0)

    obs = torch.zeros(
        8,
        11,
    )

    act = torch.zeros(
        8,
        6,
    )

    q, _ = model.cost_critic.predict(
        obs,
        act,
    )

    assert torch.all(
        q > 0
    )


def test_reward_target_is_also_signed():
    model = make_model()

    model = adapt_ccac_signed_reward(
        model
    )

    assert isinstance(
        model.critic,
        SignedEnsembleQCritic,
    )

    assert isinstance(
        model.critic_old,
        SignedEnsembleQCritic,
    )


def test_optimizer_uses_replacement_reward_critic():
    model = make_model()

    model = adapt_ccac_signed_reward(
        model
    )

    model.setup_optimizers(
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-3,
    )

    expected = {
        id(p)
        for p in model.critic.parameters()
    }

    actual = {
        id(p)
        for group
        in model.critic_optim.param_groups
        for p in group["params"]
    }

    assert actual == expected


def test_soft_target_sync_works():
    model = make_model()

    model = adapt_ccac_signed_reward(
        model
    )

    live = next(
        model.critic.parameters()
    )

    target = next(
        model.critic_old.parameters()
    )

    before = target.detach().clone()

    with torch.no_grad():
        live.add_(1.0)

    model.sync_weight()

    after = target.detach().clone()

    assert not torch.equal(
        before,
        after,
    )

    expected = (
        model.tau * live.detach()
        + (
            1.0 - model.tau
        ) * before
    )

    assert torch.allclose(
        after,
        expected,
    )
