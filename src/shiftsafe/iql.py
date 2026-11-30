from __future__ import annotations

from dataclasses import dataclass
import copy, csv, hashlib, json, math, platform, random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class IQLConfig:
    hidden_dim: int = 256
    actor_lr: float = 3e-4
    value_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    discount: float = 0.99
    tau: float = 0.005
    expectile: float = 0.7
    temperature: float = 3.0
    max_weight: float = 100.0
    state_normalization_eps: float = 1e-3
    reward_return_span_target: float = 1000.0
    actor_log_std_min: float = -5.0
    actor_log_std_max: float = 2.0


def _orthogonal(layer: nn.Linear) -> None:
    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
    nn.init.zeros_(layer.bias)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, out_dim)
        for layer in (self.l1, self.l2, self.l3):
            _orthogonal(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        return self.l3(x)


class GaussianActor(nn.Module):
    # Matches the reference locomotion policy structure: tanh mean,
    # state-independent Gaussian std, no tanh transform of samples.
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256,
                 log_std_min: float = -5.0, log_std_max: float = 2.0):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        for layer in (self.l1, self.l2, self.mean_head):
            _orthogonal(layer)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.l1(obs))
        x = F.relu(self.l2(x))
        return torch.tanh(self.mean_head(x))

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mean = self.mean(obs)
        log_std = self.log_std.clamp(self.log_std_min, self.log_std_max)
        std = log_std.exp()
        z = (action - mean) / std
        lp = -0.5 * (z.square() + 2.0 * log_std + math.log(2.0 * math.pi))
        return lp.sum(dim=-1, keepdim=True)

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(obs)


class DoubleCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1 = MLP(obs_dim + action_dim, 1, hidden_dim)
        self.q2 = MLP(obs_dim + action_dim, 1, hidden_dim)

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.v = MLP(obs_dim, 1, hidden_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs)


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


def _arr(ds: Any, *names: str) -> np.ndarray:
    for name in names:
        if hasattr(ds, name):
            return np.asarray(getattr(ds, name))
    raise AttributeError(f'Dataset missing all of {names}')


def extract_offline_arrays(ds: Any) -> dict[str, np.ndarray]:
    obs = _arr(ds, 'observations', 'obs').astype(np.float32)
    actions = _arr(ds, 'actions', 'action').astype(np.float32)
    next_obs = _arr(ds, 'next_observations', 'next_obs').astype(np.float32)
    rewards = _arr(ds, 'rewards', 'reward').astype(np.float32).reshape(-1, 1)
    episode_ids = _arr(ds, 'episode_ids', 'episode_id').reshape(-1)
    n = len(obs)
    if n == 0 or not all(len(x) == n for x in (actions, next_obs, rewards, episode_ids)):
        raise ValueError('Invalid or inconsistent offline dataset.')
    terminals = np.zeros((n, 1), dtype=np.float32)
    terminals[-1, 0] = 1.0
    if n > 1:
        terminals[:-1, 0] = (episode_ids[:-1] != episode_ids[1:]).astype(np.float32)
    return dict(observations=obs, actions=actions, next_observations=next_obs,
                rewards=rewards, episode_ids=episode_ids, terminals=terminals,
                not_done=1.0-terminals)


def fit_state_normalizer(x: np.ndarray, eps: float = 1e-3):
    x = np.asarray(x, dtype=np.float64)
    return x.mean(0).astype(np.float32), (x.std(0) + eps).astype(np.float32)


def normalize_states(x: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return ((np.asarray(x, np.float32) - mean) / std).astype(np.float32)


def episode_returns(rewards: np.ndarray, episode_ids: np.ndarray) -> np.ndarray:
    r = np.asarray(rewards, np.float64).reshape(-1)
    e = np.asarray(episode_ids).reshape(-1)
    totals, total, cur = [], 0.0, e[0]
    for ri, ei in zip(r, e):
        if ei != cur:
            totals.append(total); total = 0.0; cur = ei
        total += float(ri)
    totals.append(total)
    return np.asarray(totals, np.float64)


def fit_reward_scale(rewards: np.ndarray, episode_ids: np.ndarray,
                     target_return_span: float = 1000.0):
    ret = episode_returns(rewards, episode_ids)
    lo, hi = float(ret.min()), float(ret.max())
    span = hi - lo
    if not math.isfinite(span) or span <= 1e-12:
        raise ValueError(f'Invalid episode-return span: {span}')
    return float(target_return_span) / span, lo, hi


def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    w = torch.where(diff > 0, expectile, 1.0 - expectile)
    return w * diff.square()


class IQLTrainer:
    def __init__(self, obs_dim: int, action_dim: int, config: IQLConfig,
                 *, total_updates: int, device: str = 'cpu'):
        if device != 'cpu':
            raise ValueError('IQL v1 intentionally uses CPU.')
        self.cfg = config
        self.actor = GaussianActor(obs_dim, action_dim, config.hidden_dim,
                                   config.actor_log_std_min, config.actor_log_std_max).to(device)
        self.critic = DoubleCritic(obs_dim, action_dim, config.hidden_dim).to(device)
        self.target_critic = copy.deepcopy(self.critic)
        self.value = ValueNet(obs_dim, config.hidden_dim).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=config.value_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.actor_opt, T_max=int(total_updates), eta_min=0.0)

    @torch.no_grad()
    def _target_update(self):
        t = self.cfg.tau
        for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
            tp.data.mul_(1.0-t).add_(p.data, alpha=t)

    def update(self, obs, actions, next_obs, rewards, not_done):
        c = self.cfg
        with torch.no_grad():
            tq1, tq2 = self.target_critic(obs, actions)
            tq = torch.minimum(tq1, tq2)
        v = self.value(obs)
        v_loss = expectile_loss(tq-v, c.expectile).mean()
        self.value_opt.zero_grad(set_to_none=True); v_loss.backward(); self.value_opt.step()

        with torch.no_grad():
            tq1, tq2 = self.target_critic(obs, actions)
            q = torch.minimum(tq1, tq2)
            v_now = self.value(obs)
            adv = q-v_now
            raw_w = torch.exp(c.temperature * adv)
            w = raw_w.clamp(max=c.max_weight)
            clip_frac = (raw_w >= c.max_weight).float().mean()
        actor_loss = -(w * self.actor.log_prob(obs, actions)).mean()
        self.actor_opt.zero_grad(set_to_none=True); actor_loss.backward(); self.actor_opt.step(); self.actor_sched.step()

        with torch.no_grad():
            target_q = rewards + c.discount * not_done * self.value(next_obs)
        q1, q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True); critic_loss.backward(); self.critic_opt.step()
        self._target_update()

        return {
            'value_loss': float(v_loss.detach()), 'actor_loss': float(actor_loss.detach()),
            'critic_loss': float(critic_loss.detach()), 'q_mean': float(q.mean()),
            'v_mean': float(v_now.mean()), 'adv_mean': float(adv.mean()),
            'adv_std': float(adv.std(unbiased=False)), 'weight_mean': float(w.mean()),
            'weight_max': float(w.max()), 'weight_clip_frac': float(clip_frac),
            'actor_lr': float(self.actor_opt.param_groups[0]['lr']),
            'log_std_mean': float(self.actor.log_std.clamp(c.actor_log_std_min, c.actor_log_std_max).mean().detach()),
        }


def train_iql(ds: Any, *, seed: int, updates: int | None = None,
              config: IQLConfig | None = None, log_every: int = 1000,
              device: str = 'cpu'):
    c = config or IQLConfig()
    a = extract_offline_arrays(ds); n = len(a['observations']); updates = n if updates is None else int(updates)
    set_training_seed(seed); torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    mean, std = fit_state_normalizer(a['observations'], c.state_normalization_eps)
    obs = normalize_states(a['observations'], mean, std)
    nxt = normalize_states(a['next_observations'], mean, std)
    reward_scale, ret_min, ret_max = fit_reward_scale(a['rewards'], a['episode_ids'], c.reward_return_span_target)
    rew = (a['rewards'] * reward_scale).astype(np.float32)
    tensors = [torch.from_numpy(x).to(device) for x in (obs, a['actions'], nxt, rew, a['not_done'])]
    trainer = IQLTrainer(obs.shape[1], a['actions'].shape[1], c, total_updates=updates, device=device)
    rng = np.random.default_rng(seed); history=[]; bucket=[]
    keys = ['value_loss','actor_loss','critic_loss','q_mean','v_mean','adv_mean','adv_std','weight_mean','weight_max','weight_clip_frac','actor_lr','log_std_mean']
    def flush(step):
        row={'update': float(step)}
        for k in keys:
            vals=np.asarray([m[k] for m in bucket], float); vals=vals[np.isfinite(vals)]
            row[k]=float(vals.mean()) if len(vals) else float('nan')
        history.append(row); bucket.clear()
    for step in range(1, updates+1):
        idx=torch.from_numpy(rng.integers(0,n,size=c.batch_size,dtype=np.int64))
        bucket.append(trainer.update(*(x[idx] for x in tensors)))
        if step % log_every == 0 or step == updates: flush(step)
    prep=dict(obs_mean=mean, obs_std=std, reward_scale=reward_scale,
              episode_return_min=ret_min, episode_return_max=ret_max,
              target_return_span=c.reward_return_span_target)
    return trainer, prep, history, a


def save_iql_checkpoint(output_dir: str | Path, *, trainer: IQLTrainer, preprocessing: dict,
                        history, dataset_path, dataset_name: str, seed: int, updates: int,
                        n_transitions: int, config: IQLConfig, obs_dim: int, action_dim: int):
    out=Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    paths={k: out/f'{k}.pt' for k in ('actor','critic','value','target_critic')}
    torch.save(trainer.actor.state_dict(), paths['actor']); torch.save(trainer.critic.state_dict(), paths['critic'])
    torch.save(trainer.value.state_dict(), paths['value']); torch.save(trainer.target_critic.state_dict(), paths['target_critic'])
    norm=out/'normalization.npz'; np.savez_compressed(norm, obs_mean=preprocessing['obs_mean'], obs_std=preprocessing['obs_std'])
    hist=out/'history.csv'
    with hist.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
    meta={
        'algorithm':'IQL','version':'iql_v1','reference':'Kostrikov, Nair & Levine (ICLR 2022), locomotion defaults',
        'dataset_name':dataset_name,'dataset_path':str(Path(dataset_path)),'dataset_sha256':sha256_file(dataset_path),
        'seed':seed,'obs_dim':obs_dim,'action_dim':action_dim,'n_transitions':n_transitions,'updates':updates,
        'updates_per_transition':updates/n_transitions,'hidden_dim':config.hidden_dim,'actor_lr':config.actor_lr,
        'value_lr':config.value_lr,'critic_lr':config.critic_lr,'batch_size':config.batch_size,'discount':config.discount,
        'tau':config.tau,'expectile':config.expectile,'temperature':config.temperature,'max_weight':config.max_weight,
        'actor_lr_schedule':'cosine to zero over frozen horizon','actor_log_std_min':config.actor_log_std_min,
        'actor_log_std_max':config.actor_log_std_max,'evaluation_policy':'deterministic actor mean',
        'state_normalization':f'full offline mean/std; std += {config.state_normalization_eps}',
        'reward_processing':'offline trajectory-return-range scaling only','reward_scale':preprocessing['reward_scale'],
        'episode_return_min':preprocessing['episode_return_min'],'episode_return_max':preprocessing['episode_return_max'],
        'reward_return_span_target':preprocessing['target_return_span'],'terminal_handling':'episode boundaries from episode_ids',
        'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'actor_parameter_sha256':state_dict_sha256(trainer.actor.state_dict()),
        'critic_parameter_sha256':state_dict_sha256(trainer.critic.state_dict()),
        'value_parameter_sha256':state_dict_sha256(trainer.value.state_dict()),
        'actor_file_sha256':sha256_file(paths['actor']),'critic_file_sha256':sha256_file(paths['critic']),
        'value_file_sha256':sha256_file(paths['value']),'normalization_sha256':sha256_file(norm),
    }
    (out/'metadata.json').write_text(json.dumps(meta, indent=2, sort_keys=True)+'\n')
    return meta


class IQLPolicy:
    def __init__(self, actor, obs_mean, obs_std, device='cpu'):
        self.actor=actor.to(device).eval(); self.obs_mean=np.asarray(obs_mean,np.float32); self.obs_std=np.asarray(obs_std,np.float32); self.device=device
    @classmethod
    def load(cls, checkpoint_dir: str | Path, device='cpu'):
        d=Path(checkpoint_dir); m=json.loads((d/'metadata.json').read_text())
        actor=GaussianActor(m['obs_dim'],m['action_dim'],m['hidden_dim'],m['actor_log_std_min'],m['actor_log_std_max'])
        actor.load_state_dict(torch.load(d/'actor.pt',map_location=device,weights_only=True))
        n=np.load(d/'normalization.npz'); return cls(actor,n['obs_mean'],n['obs_std'],device)
    def act(self, obs: np.ndarray) -> np.ndarray:
        x=normalize_states(np.asarray(obs,np.float32)[None,:],self.obs_mean,self.obs_std)
        with torch.no_grad(): a=self.actor.deterministic_action(torch.from_numpy(x).to(self.device)).cpu().numpy()[0]
        return np.clip(a,-1.0,1.0).astype(np.float32)
