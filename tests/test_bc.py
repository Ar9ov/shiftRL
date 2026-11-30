import numpy as np
import pytest

torch = pytest.importorskip("torch")

from shiftsafe.bc import (
    BCActor,
    BCConfig,
    BCPolicy,
    fit_observation_normalizer,
    train_bc,
)


def test_bc_actor_shape_and_bounds():
    model = BCActor(obs_dim=10, action_dim=6, hidden_sizes=(32, 32))
    x = torch.zeros((4, 10), dtype=torch.float32)
    y = model(x)
    assert tuple(y.shape) == (4, 6)
    assert torch.all(y <= 1.0)
    assert torch.all(y >= -1.0)


def test_normalizer_is_finite_for_constant_feature():
    x = np.array([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]], dtype=np.float32)
    mean, std = fit_observation_normalizer(x)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))
    assert np.all(std > 0)


def test_tiny_bc_training_reduces_error():
    rng = np.random.default_rng(123)
    obs = rng.normal(size=(256, 3)).astype(np.float32)
    true_w = np.array(
        [[0.15, -0.10], [0.05, 0.08], [-0.06, 0.04]],
        dtype=np.float32,
    )
    actions = np.tanh(obs @ true_w).astype(np.float32)

    config = BCConfig(
        hidden_sizes=(32, 32),
        learning_rate=1e-3,
        batch_size=64,
        epochs=20,
    )
    _, _, _, history = train_bc(
        obs,
        actions,
        seed=7,
        config=config,
        device="cpu",
    )
    assert history[-1]["train_mse"] < history[0]["train_mse"]
    assert history[-1]["train_mse"] < 0.01
