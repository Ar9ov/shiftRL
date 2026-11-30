from __future__ import annotations

import torch

from shiftsafe.ccac_hvac_v2 import (
    SignedEnsembleQCritic,
    adapt_ccac_signed_reward,
)
from shiftsafe.ccac_hvac_v3 import (
    _cost_critic_loss_cvae_separate_gamma,
    adapt_ccac_separate_cost_gamma,
    cost_bellman_backup,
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

    model = CCAC(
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

    model = adapt_ccac_signed_reward(
        model
    )

    model = adapt_ccac_separate_cost_gamma(
        model,
        gamma_c=1.0,
    )

    return model


def test_reward_and_cost_gammas_are_separate():
    model = make_model()

    assert model.gamma == 0.99
    assert model.gamma_c == 1.0


def test_cost_backup_uses_explicit_gamma_c():
    costs = torch.tensor(
        [0.1, 0.2],
        dtype=torch.float32,
    )

    target = torch.tensor(
        [2.0, 3.0],
        dtype=torch.float32,
    )

    done = torch.tensor(
        [0.0, 1.0],
        dtype=torch.float32,
    )

    out_1 = cost_bellman_backup(
        costs,
        target,
        done,
        gamma_c=1.0,
    )

    out_099 = cost_bellman_backup(
        costs,
        target,
        done,
        gamma_c=0.99,
    )

    assert torch.allclose(
        out_1,
        torch.tensor(
            [2.1, 0.2]
        ),
    )

    assert torch.allclose(
        out_099,
        torch.tensor(
            [2.08, 0.2]
        ),
    )

    assert not torch.allclose(
        out_1,
        out_099,
    )


def test_v3_binds_local_cost_update():
    model = make_model()

    assert (
        model.cost_critic_loss_cvae.__func__
        is _cost_critic_loss_cvae_separate_gamma
    )


def test_reward_signed_cost_positive_architecture_preserved():
    model = make_model()

    assert isinstance(
        model.critic,
        SignedEnsembleQCritic,
    )

    assert isinstance(
        model.critic_old,
        SignedEnsembleQCritic,
    )

    assert not isinstance(
        model.cost_critic,
        SignedEnsembleQCritic,
    )

    assert not isinstance(
        model.cost_critic_old,
        SignedEnsembleQCritic,
    )


def test_optimizers_setup_after_both_adaptations():
    model = make_model()

    model.setup_optimizers(
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-3,
    )

    reward_params = {
        id(p)
        for p in model.critic.parameters()
    }

    reward_opt_params = {
        id(p)
        for group
        in model.critic_optim.param_groups
        for p in group["params"]
    }

    cost_params = {
        id(p)
        for p in model.cost_critic.parameters()
    }

    cost_opt_params = {
        id(p)
        for group
        in model.cost_critic_optim.param_groups
        for p in group["params"]
    }

    assert reward_params == reward_opt_params
    assert cost_params == cost_opt_params
