#!/usr/bin/env python3
import sys, unittest, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from shiftsafe_stage14c_input_hooks import InputStats, attach_input_hooks, _transform

class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=SimpleNet(11)
        self.actor_old=SimpleNet(11)
        self.critic=ManyQ(17)
        self.critic_old=ManyQ(17)
        self.cost_critic=ManyQ(17)
        self.cost_critic_old=ManyQ(17)
        self.cvae=nn.Linear(3,3)
        self.classifier=nn.Linear(3,1)
class SimpleNet(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Linear(n,5),nn.ReLU())
class ManyQ(nn.Module):
    def __init__(self,n):
        super().__init__();self.q_nets=nn.ModuleList([nn.Sequential(nn.Linear(n,5),nn.ReLU()) for _ in range(2)])

class Tests(unittest.TestCase):
    def setUp(self):
        self.stats=InputStats('obs_kappa',np.arange(10,dtype=np.float32),
                              np.arange(1,11,dtype=np.float32))
        self.model=Dummy()
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'stats.npz';self.stats.save(p)
            x=InputStats.load(p)
            np.testing.assert_array_equal(x.mean,self.stats.mean)
            self.assertEqual(x.mode,'obs_kappa')
    def test_hook_composition(self):
        before=set(self.model.state_dict().keys())
        handles=attach_input_hooks(self.model,self.stats)
        after=set(self.model.state_dict().keys())
        self.assertEqual(before,after)
        x=torch.tensor([[10.]*10+[0.05]],requires_grad=True)
        got=self.model.actor.net(x)
        with torch.no_grad():
            transformed=torch.cat(((x[:,:10]-torch.from_numpy(self.stats.mean))/torch.from_numpy(self.stats.std),
                                  x[:,10:11]/0.05),dim=1)
            ref=nn.functional.relu(nn.functional.linear(transformed,self.model.actor.net[0].weight,self.model.actor.net[0].bias))
        self.assertTrue(torch.allclose(got,ref))
        got.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(len(handles),10)
    def test_q_and_raw_modules(self):
        cvae_before=self.model.cvae(torch.ones(1,3)).detach().clone()
        class_before=self.model.classifier(torch.ones(1,3)).detach().clone()
        attach_input_hooks(self.model,self.stats)
        _=self.model.critic.q_nets[0](torch.ones(1,17))
        self.assertTrue(torch.equal(cvae_before,self.model.cvae(torch.ones(1,3))))
        self.assertTrue(torch.equal(class_before,self.model.classifier(torch.ones(1,3))))
    def test_reject_reinstallation(self):
        attach_input_hooks(self.model,self.stats)
        with self.assertRaises(ValueError): attach_input_hooks(self.model,self.stats)

if __name__=='__main__': unittest.main()
