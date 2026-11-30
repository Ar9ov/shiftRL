import numpy as np
import pytest
torch=pytest.importorskip('torch')
from shiftsafe.cql_v2 import CQLConfig,CQLTrainer,TanhGaussianActor

def test_actor_actions_are_bounded_and_logprob_finite():
    a=TanhGaussianActor(3,2,32); x=torch.zeros((8,3)); act,lp,mean,_=a.sample(x)
    assert torch.all(act<=1) and torch.all(act>=-1); assert torch.all(mean<=1) and torch.all(mean>=-1); assert torch.isfinite(lp).all()

def test_cql_reference_defaults():
    c=CQLConfig(); assert c.cql_weight==5.0; assert c.cql_n_actions==10; assert c.cql_temp==1.0; assert c.deterministic_backup is True; assert c.max_q_backup is False; assert c.importance_sample is True

def test_one_cql_update_is_finite():
    c=CQLConfig(hidden_dim=32,batch_size=4,cql_n_actions=3); t=CQLTrainer(3,2,c)
    m=t.update(torch.zeros((4,3)),torch.zeros((4,2)),torch.ones((4,3)),torch.zeros((4,1)),torch.ones((4,1)))
    assert all(np.isfinite(v) for v in m.values())
    assert m['alpha']>0


def test_reference_network_depth_v2():
    from shiftsafe.cql_v2 import TanhGaussianActor, QNetwork
    actor = TanhGaussianActor(obs_dim=3, action_dim=2, hidden_dim=16)
    q = QNetwork(obs_dim=3, action_dim=2, hidden_dim=16)
    assert hasattr(actor, "l1") and hasattr(actor, "l2") and hasattr(actor, "l3")
    assert hasattr(q, "l1") and hasattr(q, "l2") and hasattr(q, "l3") and hasattr(q, "l4")


def test_reference_policy_eval_start_default():
    from shiftsafe.cql_v2 import CQLConfig
    assert CQLConfig().bc_steps == 40000


def test_bc_phase_switches_at_boundary():
    from shiftsafe.cql_v2 import CQLConfig, CQLTrainer
    cfg = CQLConfig(hidden_dim=16, batch_size=4, bc_steps=2)
    trainer = CQLTrainer(obs_dim=3, action_dim=2, config=cfg, device="cpu")

    obs = torch.zeros((4, 3), dtype=torch.float32)
    act = torch.zeros((4, 2), dtype=torch.float32)
    nxt = torch.ones((4, 3), dtype=torch.float32)
    rew = torch.zeros((4, 1), dtype=torch.float32)
    not_done = torch.ones((4, 1), dtype=torch.float32)

    first = trainer.update(obs, act, nxt, rew, not_done)
    second = trainer.update(obs, act, nxt, rew, not_done)

    assert first["bc_phase"] == 1.0
    assert second["bc_phase"] == 0.0


def test_rlkit_reference_distribution_bounds():
    from shiftsafe.cql_v2 import CQLConfig
    cfg = CQLConfig()
    assert cfg.log_std_min == -5.0
    assert cfg.log_std_max == 2.0


def test_rlkit_reference_output_initialization_is_small():
    from shiftsafe.cql_v2 import TanhGaussianActor, QNetwork
    actor = TanhGaussianActor(obs_dim=10, action_dim=6, hidden_dim=256)
    q = QNetwork(obs_dim=10, action_dim=6, hidden_dim=256)

    assert float(actor.mean.weight.abs().max()) <= 1e-3 + 1e-8
    assert float(actor.log_std.weight.abs().max()) <= 1e-3 + 1e-8
    assert float(q.l4.weight.abs().max()) <= 3e-3 + 1e-8


def test_bc_log_prob_finite_near_action_bounds():
    from shiftsafe.cql_v2 import TanhGaussianActor
    actor = TanhGaussianActor(obs_dim=3, action_dim=2, hidden_dim=16)
    obs = torch.zeros((4, 3), dtype=torch.float32)
    action = torch.tensor(
        [[0.9999, -0.9999], [0.9, -0.9], [0.0, 0.0], [0.5, -0.5]],
        dtype=torch.float32,
    )
    lp = actor.log_prob(obs, action)
    assert torch.isfinite(lp).all()
