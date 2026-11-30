from __future__ import annotations

import torch

from shiftsafe.ccac_hvac_v2 import SignedEnsembleQCritic, adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma
from shiftsafe.ccac_hvac_v3a_bellman_only import (
    _cost_critic_loss_cvae_bellman_only,
    adapt_ccac_cost_bellman_only,
)
from shiftsafe.ccac_reference_compat import load_reference_ccac

REFERENCE_OSRL = "references/shiftsafe_v1/CCAC/OSRL"


def make_model():
    torch.manual_seed(0)
    CCAC = load_reference_ccac(REFERENCE_OSRL)
    model = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,
        state_min=torch.full((10,), -1.0).numpy(),
        state_max=torch.full((10,), 1.0).numpy(),
        a_hidden_sizes=[32, 32],
        c_hidden_sizes=[32, 32],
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
    model = adapt_ccac_signed_reward(model)
    model = adapt_ccac_separate_cost_gamma(model, gamma_c=1.0)
    model = adapt_ccac_cost_bellman_only(model)
    return model


def test_v3a_keeps_signed_reward_and_positive_cost():
    model = make_model()
    assert isinstance(model.critic, SignedEnsembleQCritic)
    assert not isinstance(model.cost_critic, SignedEnsembleQCritic)


def test_v3a_keeps_separate_cost_gamma():
    model = make_model()
    assert model.gamma == 0.99
    assert model.gamma_c == 1.0


def test_v3a_binds_bellman_only_update():
    model = make_model()
    assert model.cost_critic_loss_cvae.__func__ is _cost_critic_loss_cvae_bellman_only


def test_v3a_cost_update_does_not_change_qc_lag():
    model = make_model()
    model.setup_optimizers(actor_lr=1e-4, critic_lr=1e-3, vae_lr=1e-3)
    before = [p.detach().clone() for p in model.qc_lag.parameters()]

    n = 32
    observations = torch.randn(n, 10)
    next_observations = torch.randn(n, 10)
    actions = torch.tanh(torch.randn(n, 6))
    costs = torch.rand(n) * 0.05
    kappa = torch.rand(n) * 0.2
    next_kappa = torch.rand(n) * 0.2
    done = torch.zeros(n)

    model.cost_critic_loss_cvae(
        observations,
        next_observations,
        actions,
        costs,
        kappa,
        next_kappa,
        done,
    )

    for a, b in zip(before, model.qc_lag.parameters()):
        assert torch.equal(a, b.detach())


def test_v3a_cost_update_changes_cost_critic():
    model = make_model()
    model.setup_optimizers(actor_lr=1e-4, critic_lr=1e-3, vae_lr=1e-3)
    before = [p.detach().clone() for p in model.cost_critic.parameters()]

    n = 32
    observations = torch.randn(n, 10)
    next_observations = torch.randn(n, 10)
    actions = torch.tanh(torch.randn(n, 6))
    costs = torch.rand(n) * 0.05
    kappa = torch.rand(n) * 0.2
    next_kappa = torch.rand(n) * 0.2
    done = torch.zeros(n)

    loss, stats = model.cost_critic_loss_cvae(
        observations,
        next_observations,
        actions,
        costs,
        kappa,
        next_kappa,
        done,
    )

    assert torch.isfinite(loss)
    assert stats["loss/loss_qc_lag"] == 0.0
    assert any(
        not torch.equal(a, b.detach())
        for a, b in zip(before, model.cost_critic.parameters())
    )
