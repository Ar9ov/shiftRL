from __future__ import annotations

from dataclasses import dataclass
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal


@dataclass(frozen=True)
class CQLConfig:
    hidden_dim: int = 256
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 1e-4
    batch_size: int = 256
    discount: float = 0.99
    tau: float = 0.005
    cql_temp: float = 1.0
    cql_weight: float = 5.0
    cql_n_actions: int = 10
    automatic_entropy_tuning: bool = True
    target_entropy: float | None = None
    deterministic_backup: bool = True
    max_q_backup: bool = False
    importance_sample: bool = True
    bc_steps: int = 40000
    max_action: float = 1.0
    state_normalization_eps: float = 1e-3
    log_std_min: float = -5.0
    log_std_max: float = 2.0


def _fanin_init_(weight: torch.Tensor) -> None:
    # Match the RLKit CQL repository's fanin_init exactly.
    size = weight.size()
    if len(size) == 2:
        fan_in = size[0]
    elif len(size) > 2:
        fan_in = int(np.prod(size[1:]))
    else:
        raise ValueError("fanin_init requires a tensor with at least 2 dimensions")
    bound = 1.0 / math.sqrt(float(fan_in))
    nn.init.uniform_(weight, -bound, bound)


def _init_hidden_rlkit(layer: nn.Linear) -> None:
    _fanin_init_(layer.weight)
    nn.init.constant_(layer.bias, 0.1)


def _init_output_uniform(layer: nn.Linear, width: float) -> None:
    nn.init.uniform_(layer.weight, -width, width)
    nn.init.uniform_(layer.bias, -width, width)


class TanhGaussianActor(nn.Module):
    """RLKit CQL-style tanh Gaussian policy."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

        for layer in [self.l1, self.l2, self.l3]:
            _init_hidden_rlkit(layer)

        # Official TanhGaussianPolicy uses init_w=1e-3 for mean and log-std heads.
        _init_output_uniform(self.mean, 1e-3)
        _init_output_uniform(self.log_std, 1e-3)

        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

    def _hidden(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.l1(obs))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        return x

    def _stats(self, obs: torch.Tensor):
        x = self._hidden(obs)
        mean = self.mean(x)
        log_std = self.log_std(x).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs: torch.Tensor):
        mean, log_std = self._stats(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.square() + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = torch.tanh(mean)
        return action, log_prob, mean_action, log_std

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # Match RLKit's BC log_prob path: inverse tanh and clamp Gaussian mean.
        a = action.clamp(-0.999999, 0.999999)
        z = 0.5 * (torch.log1p(a) - torch.log1p(-a))
        x = self._hidden(obs)
        mean = self.mean(x).clamp(-9.0, 9.0)
        log_std = self.log_std(x).clamp(self.log_std_min, self.log_std_max)
        dist = Normal(mean, log_std.exp())
        lp = dist.log_prob(z) - torch.log(1.0 - a.square() + 1e-6)
        return lp.sum(dim=-1, keepdim=True)

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self._stats(obs)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    """RLKit FlattenMlp-style 3x256 Q-network."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.l1 = nn.Linear(obs_dim + action_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, hidden_dim)
        self.l4 = nn.Linear(hidden_dim, 1)

        for layer in [self.l1, self.l2, self.l3]:
            _init_hidden_rlkit(layer)

        # RLKit Mlp default init_w=3e-3 for the final Q head.
        _init_output_uniform(self.l4, 3e-3)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        return self.l4(x)


def set_training_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state_dict):
        arr = state_dict[name].detach().cpu().contiguous().numpy()
        h.update(name.encode())
        h.update(str(arr.dtype).encode())
        h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        h.update(arr.tobytes(order='C'))
    return h.hexdigest()


def _get_array(ds: Any, *names: str) -> np.ndarray:
    for name in names:
        if hasattr(ds, name):
            return np.asarray(getattr(ds, name))
    raise AttributeError(f'Dataset missing expected attributes {names}')


def extract_offline_arrays(ds: Any) -> dict[str, np.ndarray]:
    obs = _get_array(ds, 'observations', 'obs').astype(np.float32)
    actions = _get_array(ds, 'actions', 'action').astype(np.float32)
    next_obs = _get_array(ds, 'next_observations', 'next_obs').astype(np.float32)
    rewards = _get_array(ds, 'rewards', 'reward').astype(np.float32).reshape(-1, 1)
    episode_ids = _get_array(ds, 'episode_ids', 'episode_id').reshape(-1)
    n = len(obs)
    if n == 0:
        raise ValueError('Offline dataset is empty.')
    if not all(len(x) == n for x in [actions, next_obs, rewards, episode_ids]):
        raise ValueError('Offline dataset arrays have inconsistent lengths.')
    terminals = np.zeros((n, 1), dtype=np.float32)
    terminals[-1, 0] = 1.0
    if n > 1:
        terminals[:-1, 0] = (episode_ids[:-1] != episode_ids[1:]).astype(np.float32)
    return dict(observations=obs, actions=actions, next_observations=next_obs,
                rewards=rewards, episode_ids=episode_ids, terminals=terminals,
                not_done=1.0-terminals)


def fit_state_normalizer(observations: np.ndarray, eps: float = 1e-3):
    x = np.asarray(observations, dtype=np.float64)
    return x.mean(0).astype(np.float32), (x.std(0) + eps).astype(np.float32)


def normalize_states(x, mean, std):
    return ((np.asarray(x, dtype=np.float32) - mean) / std).astype(np.float32)


class CQLTrainer:
    def __init__(self, obs_dim: int, action_dim: int, config: CQLConfig, *, device='cpu'):
        if device != 'cpu':
            raise ValueError('CQL v1 intentionally uses CPU for deterministic training.')
        self.cfg = config
        self.device = device
        self.action_dim = int(action_dim)
        self.actor = TanhGaussianActor(obs_dim, action_dim, config.hidden_dim,
                                       config.log_std_min, config.log_std_max).to(device)
        self.q1 = QNetwork(obs_dim, action_dim, config.hidden_dim).to(device)
        self.q2 = QNetwork(obs_dim, action_dim, config.hidden_dim).to(device)
        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=config.critic_lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=config.critic_lr)
        self.log_alpha = torch.nn.Parameter(torch.zeros(1, device=device))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.target_entropy = -float(action_dim) if config.target_entropy is None else float(config.target_entropy)
        self.total_it = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def _soft_update(self):
        t = self.cfg.tau
        for p, tp in zip(self.q1.parameters(), self.target_q1.parameters()):
            tp.data.mul_(1-t).add_(p.data, alpha=t)
        for p, tp in zip(self.q2.parameters(), self.target_q2.parameters()):
            tp.data.mul_(1-t).add_(p.data, alpha=t)

    def _repeat_obs(self, obs: torch.Tensor, n: int) -> torch.Tensor:
        return obs[:, None, :].expand(-1, n, -1).reshape(obs.shape[0]*n, obs.shape[1])

    @torch.no_grad()
    def _sample_policy_n(self, obs: torch.Tensor, n: int):
        robs = self._repeat_obs(obs, n)
        a, lp, _, _ = self.actor.sample(robs)
        return a, lp.view(obs.shape[0], n, 1)

    def _q_repeat(self, qnet: QNetwork, obs: torch.Tensor, actions_flat: torch.Tensor, n: int):
        robs = self._repeat_obs(obs, n)
        return qnet(robs, actions_flat).view(obs.shape[0], n, 1)

    def update(self, obs, actions, next_obs, rewards, not_done):
        self.total_it += 1
        c = self.cfg

        # Sample the current policy once for the SAC actor objective.
        new_actions, log_pi, _, log_std = self.actor.sample(obs)

        # Reference CQL updates entropy temperature first.
        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        alpha = self.alpha.detach()

        # Build actor loss from the same pre-critic-update snapshot.
        # Reference MuJoCo launcher uses policy_eval_start=40000:
        # before that boundary, use its BC-style actor objective.
        q_new = torch.minimum(self.q1(obs, new_actions), self.q2(obs, new_actions))
        bc_phase = self.total_it < c.bc_steps
        if bc_phase:
            behavior_log_prob = self.actor.log_prob(obs, actions)
            actor_loss = (alpha * log_pi - behavior_log_prob).mean()
        else:
            actor_loss = (alpha * log_pi - q_new).mean()

        # Materialize actor gradients now, before critic parameters are stepped.
        # Gradients induced on the Q nets are discarded below.
        self.actor_opt.zero_grad(set_to_none=True)
        self.q1_opt.zero_grad(set_to_none=True)
        self.q2_opt.zero_grad(set_to_none=True)
        actor_loss.backward()

        # Critic target and all CQL sampling use the same pre-actor-update policy.
        with torch.no_grad():
            next_actions, next_log_pi, _, _ = self.actor.sample(next_obs)
            target_q = torch.minimum(
                self.target_q1(next_obs, next_actions),
                self.target_q2(next_obs, next_actions),
            )
            if not c.deterministic_backup:
                target_q = target_q - alpha * next_log_pi
            td_target = rewards + c.discount * not_done * target_q

        q1_data = self.q1(obs, actions)
        q2_data = self.q2(obs, actions)
        q1_bellman = F.mse_loss(q1_data, td_target)
        q2_bellman = F.mse_loss(q2_data, td_target)

        # CQL(H) importance-sampled conservative penalty.
        n = c.cql_n_actions
        b = obs.shape[0]
        with torch.no_grad():
            random_actions = torch.empty(
                (b * n, self.action_dim), device=obs.device
            ).uniform_(-1.0, 1.0)
            curr_actions, curr_logp = self._sample_policy_n(obs, n)
            next_policy_actions, next_logp = self._sample_policy_n(next_obs, n)

        q1_rand = self._q_repeat(self.q1, obs, random_actions, n)
        q2_rand = self._q_repeat(self.q2, obs, random_actions, n)
        q1_curr = self._q_repeat(self.q1, obs, curr_actions, n)
        q2_curr = self._q_repeat(self.q2, obs, curr_actions, n)

        # Match the official implementation: pi(.|s') samples are scored at s.
        q1_next = self._q_repeat(self.q1, obs, next_policy_actions, n)
        q2_next = self._q_repeat(self.q2, obs, next_policy_actions, n)

        random_log_density = self.action_dim * math.log(0.5)
        if c.importance_sample:
            cat1 = torch.cat(
                [
                    q1_rand - random_log_density,
                    q1_next - next_logp.detach(),
                    q1_curr - curr_logp.detach(),
                ],
                dim=1,
            )
            cat2 = torch.cat(
                [
                    q2_rand - random_log_density,
                    q2_next - next_logp.detach(),
                    q2_curr - curr_logp.detach(),
                ],
                dim=1,
            )
        else:
            cat1 = torch.cat([q1_rand, q1_next, q1_curr], dim=1)
            cat2 = torch.cat([q2_rand, q2_next, q2_curr], dim=1)

        cql1_lse = torch.logsumexp(cat1 / c.cql_temp, dim=1).mean() * c.cql_temp
        cql2_lse = torch.logsumexp(cat2 / c.cql_temp, dim=1).mean() * c.cql_temp
        cql1_gap = cql1_lse - q1_data.mean()
        cql2_gap = cql2_lse - q2_data.mean()
        cql1_loss = c.cql_weight * cql1_gap
        cql2_loss = c.cql_weight * cql2_gap

        q1_loss = q1_bellman + cql1_loss
        q2_loss = q2_bellman + cql2_loss

        # Discard Q gradients from actor_loss, then perform critic updates.
        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_opt.step()

        # Apply the actor gradients computed from the pre-critic-update snapshot.
        self.actor_opt.step()
        self._soft_update()

        return {
            'q1_loss': float(q1_loss.detach()),
            'q2_loss': float(q2_loss.detach()),
            'q1_bellman': float(q1_bellman.detach()),
            'q2_bellman': float(q2_bellman.detach()),
            'cql1_gap': float(cql1_gap.detach()),
            'cql2_gap': float(cql2_gap.detach()),
            'cql1_lse': float(cql1_lse.detach()),
            'cql2_lse': float(cql2_lse.detach()),
            'cql1_loss': float(cql1_loss.detach()),
            'cql2_loss': float(cql2_loss.detach()),
            'actor_loss': float(actor_loss.detach()),
            'alpha_loss': float(alpha_loss.detach()),
            'alpha': float(alpha.detach()),
            'q_data_mean': float(torch.minimum(q1_data, q2_data).mean().detach()),
            'q_random_mean': float(torch.minimum(q1_rand, q2_rand).mean().detach()),
            'q_curr_mean': float(torch.minimum(q1_curr, q2_curr).mean().detach()),
            'q_next_mean': float(torch.minimum(q1_next, q2_next).mean().detach()),
            'curr_logp_mean': float(curr_logp.mean().detach()),
            'next_logp_mean': float(next_logp.mean().detach()),
            'log_pi_mean': float(log_pi.mean().detach()),
            'log_std_mean': float(log_std.mean().detach()),
            'bc_phase': float(bc_phase),
        }


def train_cql(ds: Any, *, seed: int, updates: int | None = None,
              config: CQLConfig | None = None, log_every: int = 1000, device='cpu'):
    cfg = config or CQLConfig()
    arrays = extract_offline_arrays(ds)
    n = len(arrays['observations'])
    updates = n if updates is None else int(updates)
    if updates <= 0: raise ValueError('updates must be positive')
    set_training_seed(seed)
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    mean, std = fit_state_normalizer(arrays['observations'], cfg.state_normalization_eps)
    obs = torch.from_numpy(normalize_states(arrays['observations'], mean, std)).to(device)
    nxt = torch.from_numpy(normalize_states(arrays['next_observations'], mean, std)).to(device)
    act = torch.from_numpy(arrays['actions']).to(device)
    rew = torch.from_numpy(arrays['rewards']).to(device)
    nd = torch.from_numpy(arrays['not_done']).to(device)
    trainer = CQLTrainer(obs.shape[1], act.shape[1], cfg, device=device)
    rng = np.random.default_rng(seed)
    history, accum = [], []
    keys = ['q1_loss','q2_loss','q1_bellman','q2_bellman','cql1_gap','cql2_gap',
            'cql1_lse','cql2_lse','cql1_loss','cql2_loss','actor_loss','alpha_loss',
            'alpha','q_data_mean','q_random_mean','q_curr_mean','q_next_mean',
            'curr_logp_mean','next_logp_mean','log_pi_mean','log_std_mean','bc_phase']
    def flush(step):
        if not accum: return
        row={'update':float(step)}
        for k in keys:
            vals=np.asarray([m[k] for m in accum],dtype=float); finite=vals[np.isfinite(vals)]
            row[k]=float(finite.mean()) if len(finite) else float('nan')
        history.append(row); accum.clear()
    for step in range(1, updates+1):
        idx=torch.from_numpy(rng.integers(0,n,size=cfg.batch_size,dtype=np.int64))
        accum.append(trainer.update(obs[idx],act[idx],nxt[idx],rew[idx],nd[idx]))
        if step % log_every == 0 or step == updates: flush(step)
    return trainer, mean, std, history, arrays


def save_cql_checkpoint(output_dir, *, trainer, obs_mean, obs_std, history,
                        dataset_path, dataset_name, seed, updates, n_transitions,
                        config, obs_dim, action_dim):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    paths={
        'actor':out/'actor.pt','q1':out/'q1.pt','q2':out/'q2.pt',
        'target_q1':out/'target_q1.pt','target_q2':out/'target_q2.pt',
        'norm':out/'normalization.npz','history':out/'history.csv','meta':out/'metadata.json'}
    torch.save(trainer.actor.state_dict(),paths['actor']); torch.save(trainer.q1.state_dict(),paths['q1']); torch.save(trainer.q2.state_dict(),paths['q2'])
    torch.save(trainer.target_q1.state_dict(),paths['target_q1']); torch.save(trainer.target_q2.state_dict(),paths['target_q2'])
    np.savez_compressed(paths['norm'],obs_mean=np.asarray(obs_mean,dtype=np.float32),obs_std=np.asarray(obs_std,dtype=np.float32))
    if history:
        with paths['history'].open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    meta={
        'algorithm':'CQL(H)','version':'cql_v2','implementation_revision':'cql_v2_rlkit_initialization_logstd_meanclamp','reference':'Kumar et al. 2020; official CQL RLKit MuJoCo architecture, initialization, policy distribution, and CQL(H) loss',
        'dataset_name':dataset_name,'dataset_path':str(Path(dataset_path)),'dataset_sha256':sha256_file(dataset_path),
        'seed':int(seed),'obs_dim':int(obs_dim),'action_dim':int(action_dim),'n_transitions':int(n_transitions),
        'updates':int(updates),'updates_per_transition':float(updates/n_transitions),'hidden_dim':config.hidden_dim,'hidden_layers':3,
        'actor_lr':config.actor_lr,'critic_lr':config.critic_lr,'alpha_lr':config.alpha_lr,'batch_size':config.batch_size,
        'discount':config.discount,'tau':config.tau,'cql_temp':config.cql_temp,'cql_weight':config.cql_weight,
        'cql_n_actions':config.cql_n_actions,'importance_sample':config.importance_sample,
        'automatic_entropy_tuning':config.automatic_entropy_tuning,'target_entropy':trainer.target_entropy,
        'deterministic_backup':config.deterministic_backup,'max_q_backup':config.max_q_backup,
        'bc_steps':config.bc_steps,'policy_eval_start':config.bc_steps,
        'actor_schedule':'official MuJoCo BC-style objective before policy_eval_start; SAC/CQL objective thereafter',
        'reward_processing':'none; native frozen SustainGym reward','state_normalization':f'full offline dataset mean/std; std += {config.state_normalization_eps}',
        'terminal_handling':'episode boundaries derived from episode_ids','evaluation_policy':'deterministic tanh(mean)',
        'log_std_min':config.log_std_min,'log_std_max':config.log_std_max,
        'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'actor_parameter_sha256':state_dict_sha256(trainer.actor.state_dict()),'q1_parameter_sha256':state_dict_sha256(trainer.q1.state_dict()),
        'q2_parameter_sha256':state_dict_sha256(trainer.q2.state_dict()),'actor_file_sha256':sha256_file(paths['actor']),
        'q1_file_sha256':sha256_file(paths['q1']),'q2_file_sha256':sha256_file(paths['q2']),'normalization_sha256':sha256_file(paths['norm'])}
    paths['meta'].write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n'); return meta


class CQLPolicy:
    def __init__(self, actor, obs_mean, obs_std, device='cpu'):
        self.actor=actor.to(device).eval(); self.obs_mean=np.asarray(obs_mean,dtype=np.float32); self.obs_std=np.asarray(obs_std,dtype=np.float32); self.device=device
    @classmethod
    def load(cls, checkpoint_dir, device='cpu'):
        d=Path(checkpoint_dir); m=json.loads((d/'metadata.json').read_text())
        actor=TanhGaussianActor(int(m['obs_dim']),int(m['action_dim']),int(m['hidden_dim']),float(m['log_std_min']),float(m['log_std_max']))
        actor.load_state_dict(torch.load(d/'actor.pt',map_location=device,weights_only=True))
        n=np.load(d/'normalization.npz'); return cls(actor,n['obs_mean'],n['obs_std'],device)
    def act(self, obs):
        x=normalize_states(np.asarray(obs,dtype=np.float32)[None,:],self.obs_mean,self.obs_std)
        with torch.no_grad(): a=self.actor.deterministic_action(torch.from_numpy(x).to(self.device)).cpu().numpy()[0]
        return np.clip(a,-1.0,1.0).astype(np.float32)
