import numpy as np
import pytest

torch = pytest.importorskip("torch")

from shiftsafe.td3bc import Actor, TD3BCConfig, TD3BCTrainer, extract_offline_arrays


class TinyDataset:
    def __init__(self):
        self.observations = np.zeros((6, 3), dtype=np.float32)
        self.next_observations = np.ones((6, 3), dtype=np.float32)
        self.actions = np.zeros((6, 2), dtype=np.float32)
        self.rewards = np.arange(6, dtype=np.float32)
        self.episode_ids = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)


def test_actor_shape_and_bounds():
    actor = Actor(obs_dim=3, action_dim=2)
    y = actor(torch.zeros((5, 3), dtype=torch.float32))
    assert tuple(y.shape) == (5, 2)
    assert torch.all(y <= 1.0)
    assert torch.all(y >= -1.0)


def test_episode_boundaries_become_terminals():
    arrays = extract_offline_arrays(TinyDataset())
    terminals = arrays["terminals"].reshape(-1)
    assert terminals.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]


def test_one_td3bc_actor_update_is_finite():
    cfg = TD3BCConfig(hidden_dim=32, batch_size=4)
    trainer = TD3BCTrainer(obs_dim=3, action_dim=2, config=cfg)

    obs = torch.zeros((4, 3), dtype=torch.float32)
    act = torch.zeros((4, 2), dtype=torch.float32)
    next_obs = torch.ones((4, 3), dtype=torch.float32)
    rew = torch.zeros((4, 1), dtype=torch.float32)
    not_done = torch.ones((4, 1), dtype=torch.float32)

    m1 = trainer.update(obs, act, next_obs, rew, not_done)
    m2 = trainer.update(obs, act, next_obs, rew, not_done)

    assert np.isfinite(m1["critic_loss"])
    assert np.isfinite(m2["critic_loss"])
    assert np.isfinite(m2["actor_loss"])
    assert np.isfinite(m2["bc_loss"])
    assert np.isfinite(m2["q_mean"])
    assert np.isfinite(m2["lambda"])
