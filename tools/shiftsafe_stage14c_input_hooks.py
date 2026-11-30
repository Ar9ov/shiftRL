#!/usr/bin/env python3
"""First-layer input standardization for Stage 14C only.

The caller always supplies RAW state and κ.  Hooks transform the first ten
observation features for actor and both Q families, including their target nets.
The pretrained CVAE and classifier stay completely in their original RAW units.
No nn.Parameter/buffer, model state_dict key, or model class is modified.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn

OBS_DIM = 10
KAPPA_INITIAL = 14.4 / 288.0
MODES = ('obs_only', 'obs_kappa')

@dataclass(frozen=True)
class InputStats:
    mode: str
    mean: np.ndarray
    std: np.ndarray
    kappa_scale: float = KAPPA_INITIAL

    @classmethod
    def from_dataset(cls, ds, mode):
        if mode not in MODES:
            raise ValueError(f'Unsupported mode: {mode}')
        obs = np.asarray(ds.observations, dtype=np.float64)
        if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
            raise ValueError(f'Expected 10 raw observation columns, got {obs.shape}')
        if not np.isfinite(obs).all():
            raise ValueError('Non-finite dataset observations')
        mean = obs.mean(axis=0).astype(np.float32)
        std = np.maximum(obs.std(axis=0), 1e-6).astype(np.float32)
        return cls(mode, mean, std)

    def save(self, out):
        out = Path(out)
        np.savez_compressed(out, mode=self.mode,
                            mean=self.mean, std=self.std,
                            kappa_scale=np.float64(self.kappa_scale))
        return hashlib.sha256(out.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            mode = str(d['mode'].item())
            mean = np.asarray(d['mean'], dtype=np.float32).copy()
            std = np.asarray(d['std'], dtype=np.float32).copy()
            scale = float(d['kappa_scale'])
        x = cls(mode, mean, std, scale)
        x.validate()
        return x

    def validate(self):
        if self.mode not in MODES or self.mean.shape != (OBS_DIM,) or self.std.shape != (OBS_DIM,):
            raise ValueError('Invalid stats shape or mode')
        if not (np.isfinite(self.mean).all() and np.isfinite(self.std).all()):
            raise ValueError('Non-finite normalizer')
        if np.any(self.std <= 0) or not np.isfinite(self.kappa_scale) or self.kappa_scale <= 0:
            raise ValueError('Invalid scales')

def _transform(x, *, stats, mean, std, expected_width):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != expected_width:
        raise ValueError(f'Expected tensor [batch,{expected_width}]')
    # No in-place mutation: the raw tensor can also flow into the CVAE/classifier.
    zobs = (x[:, :OBS_DIM] - mean) / std
    k = x[:, OBS_DIM:OBS_DIM+1]
    if stats.mode == 'obs_kappa':
        k = k / stats.kappa_scale
    return torch.cat((zobs, k, x[:, OBS_DIM+1:]), dim=1)

def attach_input_hooks(model, stats):
    """Install on first Linear of actor/critics and old targets, never CVAE/classifier.
    Returns handle list (retain it for lifetime of model). Input raw state, kappa, action.
    """
    stats.validate()
    handles=[]
    spec=(('actor', 11), ('actor_old', 11),
          ('critic', 17), ('critic_old', 17),
          ('cost_critic', 17), ('cost_critic_old', 17))
    # Fail closed BEFORE installing any hook if upstream architecture drifts.
    targets=[]
    for name, width in spec:
        module=getattr(model, name)
        seqs=[module.net] if name.startswith('actor') else list(module.q_nets)
        if not seqs:
            raise ValueError(f'{name}: no Q networks')
        for seq in seqs:
            first=seq[0]
            if not isinstance(first, nn.Linear) or first.in_features != width:
                raise ValueError(f'{name}: unexpected first layer {first}')
            if first._forward_pre_hooks:
                raise ValueError(f'{name}: first layer already has pre-hooks')
            targets.append((first,width))
    for first,width in targets:
        mean=torch.as_tensor(stats.mean.copy(),dtype=torch.float32)
        std=torch.as_tensor(stats.std.copy(),dtype=torch.float32)
        def hook(_module, args, *, _m=mean, _s=std, _w=width):
            if len(args)!=1:
                raise ValueError('Unexpected Linear inputs')
            x=args[0]
            return (_transform(x,stats=stats,mean=_m.to(x),std=_s.to(x),expected_width=_w),)
        handles.append(first.register_forward_pre_hook(hook))
    return handles
