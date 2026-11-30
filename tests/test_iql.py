import numpy as np
import pytest

torch=pytest.importorskip('torch')
from shiftsafe.iql import GaussianActor,IQLConfig,IQLTrainer,expectile_loss,fit_reward_scale

def test_expectile_loss():
    d=torch.tensor([[-2.0],[2.0]])
    x=expectile_loss(d,0.7).reshape(-1)
    assert torch.allclose(x,torch.tensor([1.2,2.8]),atol=1e-6)

def test_reward_scale_targets_span():
    rewards=np.array([[1.0],[1.0],[4.0],[4.0]],dtype=np.float32); e=np.array([0,0,1,1])
    scale,lo,hi=fit_reward_scale(rewards,e,1000.0)
    assert lo==pytest.approx(2.0); assert hi==pytest.approx(8.0); assert (hi-lo)*scale==pytest.approx(1000.0)

def test_actor_mean_bounds():
    a=GaussianActor(3,2,32).deterministic_action(torch.zeros((7,3)))
    assert tuple(a.shape)==(7,2); assert torch.all(a<=1); assert torch.all(a>=-1)

def test_one_update_finite():
    t=IQLTrainer(3,2,IQLConfig(hidden_dim=32,batch_size=4),total_updates=10)
    m=t.update(torch.zeros((4,3)),torch.zeros((4,2)),torch.ones((4,3)),torch.zeros((4,1)),torch.ones((4,1)))
    for k,v in m.items(): assert np.isfinite(v),(k,v)
