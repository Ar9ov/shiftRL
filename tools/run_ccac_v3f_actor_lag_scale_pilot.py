#!/usr/bin/env python3
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from shiftsafe.ccac_adapter import load_ccac_dataset
from shiftsafe.ccac_reference_compat import load_reference_ccac
from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward
from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma, cost_bellman_backup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/offline_v1/high.npz"
PROTOCOL = ROOT / "results/ccac_hvac_v3a_protocol.json"
GEN = ROOT / "results/ccac_hvac_v3a/generator_classifier_pretrained_v1.pt"
OUT = ROOT / "results/ccac_v3f_actor_lag_scale_pilot_v1"
REPORT = OUT / "pilot_report.json"
LOG = OUT / "pilot_log.jsonl"

EXPECTED_DATA = "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
EXPECTED_PROTOCOL = "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
EXPECTED_GEN = "2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9"
EXPECTED_GEN_STATE = "679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed"

SEED = 0
BATCH = 512
STEPS = 1000
AUDIT_N = 4096
LOG_STEPS = {1, 10, 25, 50, 100, 200, 300, 400, 500, 750, 1000}

REWARD_SCALE = 0.1
COST_SCALE = 1.0 / 288.0
GAMMA_R = 0.99
GAMMA_C = 1.0
TAU = 0.005
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
VAE_LR = 1e-3
OOD_THRESHOLD = 0.5
MAX_LAG = 5.0
NUM_Q = 4
NUM_QC = 4
QC_LAG_REG = 0.01

BRANCHES = (
    ("actor_lag_reg_control", 0.01),
    ("actor_lag_reg_scaled", 0.01 / 288.0),
)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def state_sha256(state) -> str:
    h = hashlib.sha256()
    for n in sorted(state):
        t = state[n].detach().cpu().contiguous()
        h.update(n.encode())
        h.update(str(t.dtype).encode())
        h.update(json.dumps(list(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def grad_l2_from_tensors(grads) -> float:
    s = 0.0
    found = False
    for g in grads:
        if g is None:
            continue
        found = True
        gd = g.detach().double()
        if not torch.isfinite(gd).all():
            return float("inf")
        s += float((gd * gd).sum())
    return math.sqrt(s) if found else 0.0


def grad_l2(params) -> float:
    return grad_l2_from_tensors([p.grad for p in params])


def grad_cosine(g1, g2) -> float | None:
    dot = 0.0
    n1 = 0.0
    n2 = 0.0
    found = False
    for a, b in zip(g1, g2):
        if a is None or b is None:
            continue
        found = True
        ad = a.detach().double().reshape(-1)
        bd = b.detach().double().reshape(-1)
        dot += float(torch.dot(ad, bd))
        n1 += float(torch.dot(ad, ad))
        n2 += float(torch.dot(bd, bd))
    if not found or n1 <= 0.0 or n2 <= 0.0:
        return None
    return dot / math.sqrt(n1 * n2)


def build_model(ds):
    CCAC = load_reference_ccac(ROOT / "references/shiftsafe_v1/CCAC/OSRL")
    m = CCAC(
        state_dim=10,
        action_dim=6,
        max_action=1.0,
        state_min=ds.observations.min(0).astype(np.float32),
        state_max=ds.observations.max(0).astype(np.float32),
        a_hidden_sizes=[256, 256],
        c_hidden_sizes=[256, 256],
        vae_hidden_sizes=512,
        vae_latent_sizes=64,
        cost_conditioned=True,
        gamma=GAMMA_R,
        tau=TAU,
        beta=0.5,
        num_q=NUM_Q,
        num_qc=NUM_QC,
        ood_threshold=OOD_THRESHOLD,
        max_lag=MAX_LAG,
        episode_len=288,
        device="cpu",
    )
    m = adapt_ccac_signed_reward(m)
    m = adapt_ccac_separate_cost_gamma(m, gamma_c=GAMMA_C)
    return m


def load_frozen_generator(m):
    a = torch.load(GEN, map_location="cpu", weights_only=True)
    st = a.get("state_dict")
    if not isinstance(st, dict) or state_sha256(st) != EXPECTED_GEN_STATE:
        raise RuntimeError("generator state provenance mismatch")
    m.cvae.load_state_dict(
        {k.removeprefix("cvae."): v for k, v in st.items() if k.startswith("cvae.")},
        strict=True,
    )
    m.classifier.load_state_dict(
        {k.removeprefix("classifier."): v for k, v in st.items() if k.startswith("classifier.")},
        strict=True,
    )
    for mod in (m.cvae, m.classifier):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)


def refreeze(m):
    for mod in (m.cvae, m.classifier):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)


def make_min_cost_update():
    # Same min-OOD branch used in V3-E. qc_lag regularizer deliberately remains 0.01.
    def fn(self, observations, next_observations, actions, costs,
           cost_thresholds, next_cost_thresholds, done):
        sc = torch.cat([observations, cost_thresholds[:, None]], 1)
        nsc = torch.cat([next_observations, next_cost_thresholds[:, None]], 1)
        _, qc_list = self.cost_critic.predict(sc, actions)
        with torch.no_grad():
            na, _ = self._actor_forward(nsc, False, True)
            qc_targ, _ = self.cost_critic_old.predict(nsc, na)
            backup = cost_bellman_backup(costs, qc_targ, done, self.gamma_c)
            noise = torch.randn(observations.shape[0], self.cvae.latent_dim, device=self.device).clamp_(-1, 1)
            gen_sa = self.cvae.decode(sc, cost_thresholds[:, None], noise)
            gen_sac = torch.cat([gen_sa, cost_thresholds[:, None]], 1)
            mask = self.classifier.predict(gen_sac, self.ood_threshold) == 1
            ood_fraction = float(mask.float().mean())
            ood_sa = gen_sa[mask]
            ood_cost = cost_thresholds[mask]

        bellman = self.cost_critic.loss(backup, qc_list)
        ood_count = int(mask.sum())
        ood_q_mean = None
        if ood_count:
            os = ood_sa[:, :self.state_dim]
            oa = ood_sa[:, self.state_dim:]
            osc = torch.cat([os, ood_cost[:, None]], 1)
            heads = torch.stack(self.cost_critic.forward(osc, oa), 0)
            qood = heads.min(0).values
            ood_q_mean = float(qood.detach().mean())
            qood_det = qood.detach()
            loglam = self.qc_lag(ood_cost[:, None]).squeeze().clamp(-20, self.max_lag)
            lam = loglam.exp()
            loss = bellman.mean() + (-lam.detach() * (qood - ood_cost)).mean()
            self.cost_critic_optim.zero_grad()
            loss.backward()
            self.cost_critic_optim.step()

            dual_constraint = (lam * (qood_det - ood_cost)).mean()
            dual_reg = sum(QC_LAG_REG * torch.norm(p) ** 2 for p in self.qc_lag.parameters())
            dual = dual_constraint + dual_reg
            self.lagrangian_optim.zero_grad()
            dual.backward()
            self.lagrangian_optim.step()
            dual_value = float(dual.detach())
        else:
            loss = bellman.mean()
            self.cost_critic_optim.zero_grad()
            loss.backward()
            self.cost_critic_optim.step()
            dual_value = 0.0

        return loss, {
            "loss/cost_critic_loss": float(loss.detach()),
            "loss/qc": float(qc_targ.mean()),
            "loss/loss_qc_lag": dual_value,
            "loss/ood_fraction": ood_fraction,
            "diag/ood_count": ood_count,
            "diag/ood_q_mean": ood_q_mean,
        }
    return fn


def make_actor_update(actor_lag_reg: float):
    def actor_loss(self, observations, cost_thresholds):
        for p in self.critic.parameters():
            p.requires_grad_(False)
        for p in self.cost_critic.parameters():
            p.requires_grad_(False)

        sc = torch.cat([observations, cost_thresholds[:, None]], dim=1)
        actions, _ = self._actor_forward(sc, False, True)
        qr_pi, _ = self.critic.predict(sc, actions)
        qc_pi, _ = self.cost_critic.predict(sc, actions)
        qc_det = qc_pi.detach()

        loglam = self.actor_lag(cost_thresholds[:, None]).squeeze().clamp(-20, self.max_lag)
        lam = loglam.exp()
        lam_det = lam.detach()
        residual = qc_pi - cost_thresholds

        reward_obj = (-qr_pi).mean()
        safety_obj = (lam_det * residual).mean()
        total_actor = reward_obj + safety_obj

        actor_params = tuple(self.actor.parameters())
        reward_grads = torch.autograd.grad(
            reward_obj, actor_params, retain_graph=True, allow_unused=True
        )
        safety_grads = torch.autograd.grad(
            safety_obj, actor_params, retain_graph=True, allow_unused=True
        )
        reward_grad_l2 = grad_l2_from_tensors(reward_grads)
        safety_grad_l2 = grad_l2_from_tensors(safety_grads)
        actor_grad_cos = grad_cosine(reward_grads, safety_grads)

        self.actor_optim.zero_grad()
        total_actor.backward()
        total_actor_grad = grad_l2(self.actor.parameters())
        self.actor_optim.step()

        dual_constraint = (-lam * (qc_det - cost_thresholds)).mean()
        dual_reg = sum(actor_lag_reg * torch.norm(p) ** 2 for p in self.actor_lag.parameters())
        dual_total = dual_constraint + dual_reg

        lag_params = tuple(self.actor_lag.parameters())
        constraint_grads = torch.autograd.grad(
            dual_constraint, lag_params, retain_graph=True, allow_unused=True
        )
        reg_grads = torch.autograd.grad(
            dual_reg, lag_params, retain_graph=True, allow_unused=True
        )
        dual_constraint_grad_l2 = grad_l2_from_tensors(constraint_grads)
        dual_reg_grad_l2 = grad_l2_from_tensors(reg_grads)
        dual_grad_cos = grad_cosine(constraint_grads, reg_grads)

        self.lagrangian_optim.zero_grad()
        dual_total.backward()
        dual_total_grad = grad_l2(self.actor_lag.parameters())
        self.lagrangian_optim.step()

        for p in self.critic.parameters():
            p.requires_grad_(True)
        for p in self.cost_critic.parameters():
            p.requires_grad_(True)

        with torch.no_grad():
            lam_flat = lam.detach().reshape(-1)
            residual_det = residual.detach().reshape(-1)
            stats = {
                "loss/actor_loss": float(total_actor.detach()),
                "loss/loss_actor_lag": float(dual_total.detach()),
                "diag/actor_reward_objective": float(reward_obj.detach()),
                "diag/actor_safety_objective": float(safety_obj.detach()),
                "diag/actor_reward_grad_l2": reward_grad_l2,
                "diag/actor_safety_grad_l2": safety_grad_l2,
                "diag/actor_total_grad_l2": total_actor_grad,
                "diag/actor_reward_safety_grad_cosine": actor_grad_cos,
                "diag/actor_safety_to_reward_grad_ratio": (
                    safety_grad_l2 / reward_grad_l2 if reward_grad_l2 > 0 else None
                ),
                "diag/qc_pi_mean": float(qc_det.mean()),
                "diag/kappa_mean": float(cost_thresholds.mean()),
                "diag/residual_mean": float(residual_det.mean()),
                "diag/residual_positive_fraction": float((residual_det > 0).float().mean()),
                "diag/lambda_mean": float(lam_flat.mean()),
                "diag/lambda_min": float(lam_flat.min()),
                "diag/lambda_max": float(lam_flat.max()),
                "diag/log_lambda_mean": float(loglam.detach().mean()),
                "diag/log_lambda_max": float(loglam.detach().max()),
                "diag/lambda_at_upper_clamp_fraction": float((loglam.detach() >= self.max_lag - 1e-6).float().mean()),
                "diag/dual_constraint_objective": float(dual_constraint.detach()),
                "diag/dual_regularizer_objective": float(dual_reg.detach()),
                "diag/dual_constraint_grad_l2": dual_constraint_grad_l2,
                "diag/dual_regularizer_grad_l2": dual_reg_grad_l2,
                "diag/dual_total_grad_l2": dual_total_grad,
                "diag/dual_constraint_reg_grad_cosine": dual_grad_cos,
                "diag/dual_reg_to_constraint_grad_ratio": (
                    dual_reg_grad_l2 / dual_constraint_grad_l2
                    if dual_constraint_grad_l2 > 0 else None
                ),
                "diag/actor_lag_reg_coefficient": actor_lag_reg,
            }
        return total_actor, stats

    return actor_loss


def opt_state(m):
    return {
        k: copy.deepcopy(v.state_dict())
        for k, v in {
            "actor": m.actor_optim,
            "lag": m.lagrangian_optim,
            "critic": m.critic_optim,
            "cost": m.cost_critic_optim,
            "cvae": m.cvae_optim,
            "classifier": m.classifier_optim,
        }.items()
    }


def load_opt_state(m, s):
    m.actor_optim.load_state_dict(s["actor"])
    m.lagrangian_optim.load_state_dict(s["lag"])
    m.critic_optim.load_state_dict(s["critic"])
    m.cost_critic_optim.load_state_dict(s["cost"])
    m.cvae_optim.load_state_dict(s["cvae"])
    m.classifier_optim.load_state_dict(s["classifier"])


def rng_state():
    return {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }


def set_rng(s):
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"].clone())


def audit(m, obs, act, kappa):
    sc = torch.cat([obs, kappa[:, None]], 1)
    with torch.no_grad():
        pa, _ = m.actor(sc, deterministic=True, with_logprob=False)
        rb, _ = m.critic.predict(sc, act)
        rp, _ = m.critic.predict(sc, pa)
        cb, _ = m.cost_critic.predict(sc, act)
        cp, _ = m.cost_critic.predict(sc, pa)
        ib = torch.cat([sc, act], 1)
        ip = torch.cat([sc, pa], 1)
        rawb = [q(ib).squeeze(-1) for q in m.cost_critic.q_nets]
        rawp = [q(ip).squeeze(-1) for q in m.cost_critic.q_nets]
        return {
            "actor_mean_abs": float(pa.abs().mean()),
            "actor_frac_abs_gt_0p99": float((pa.abs() > 0.99).float().mean()),
            "policy_behavior_mean_abs_diff": float((pa - act).abs().mean()),
            "reward_behavior_mean": float(rb.mean()),
            "reward_policy_mean": float(rp.mean()),
            "cost_behavior_mean": float(cb.mean()),
            "cost_policy_mean": float(cp.mean()),
            "cost_behavior_raw_head_means": [float(x.mean()) for x in rawb],
            "cost_policy_raw_head_means": [float(x.mean()) for x in rawp],
        }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-F ACTOR-LAGRANGIAN SCALE PILOT")
    print("=" * 88)

    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing pilot directory: {OUT}")
    if sha256(DATA) != EXPECTED_DATA:
        raise SystemExit("dataset hash mismatch")
    if sha256(PROTOCOL) != EXPECTED_PROTOCOL:
        raise SystemExit("protocol hash mismatch")
    if sha256(GEN) != EXPECTED_GEN:
        raise SystemExit("generator hash mismatch")
    OUT.mkdir(parents=True)

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)
    obs = torch.as_tensor(ds.observations, dtype=torch.float32)
    nobs = torch.as_tensor(ds.next_observations, dtype=torch.float32)
    act = torch.as_tensor(ds.actions, dtype=torch.float32)
    rew = torch.as_tensor(ds.rewards * REWARD_SCALE, dtype=torch.float32)
    cost = torch.as_tensor(ds.costs * COST_SCALE, dtype=torch.float32)
    kap = torch.as_tensor(ds.cost_thresholds * COST_SCALE, dtype=torch.float32)
    nkap = torch.as_tensor(ds.next_cost_thresholds * COST_SCALE, dtype=torch.float32)
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    base = build_model(ds)
    load_frozen_generator(base)
    base.setup_optimizers(actor_lr=ACTOR_LR, critic_lr=CRITIC_LR, vae_lr=VAE_LR)
    base.train()
    refreeze(base)
    bstate = copy.deepcopy(base.state_dict())
    bopt = opt_state(base)
    brng = rng_state()

    ai = torch.arange(min(AUDIT_N, ds.n_transitions))
    aobs, aact, akap = obs[ai], act[ai], kap[ai]

    report = {
        "version": "ccac_v3f_actor_lag_scale_pilot_v1",
        "scientific_role": "paired short mechanism pilot",
        "dataset_sha256": sha256(DATA),
        "protocol_sha256": sha256(PROTOCOL),
        "generator_sha256": sha256(GEN),
        "seed": SEED,
        "steps": STEPS,
        "cost_scale": COST_SCALE,
        "reward_scale": REWARD_SCALE,
        "qc_lag_regularizer": QC_LAG_REG,
        "branches": {},
    }
    if LOG.exists():
        LOG.unlink()

    t0 = time.time()
    for name, actor_lag_reg in BRANCHES:
        print("\n" + "-" * 88)
        print(f"BRANCH: {name} actor_lag_reg={actor_lag_reg:.12g}")
        print("-" * 88)

        m = build_model(ds)
        load_frozen_generator(m)
        m.setup_optimizers(actor_lr=ACTOR_LR, critic_lr=CRITIC_LR, vae_lr=VAE_LR)
        m.load_state_dict(bstate, strict=True)
        load_opt_state(m, bopt)
        m.cost_critic_loss_cvae = MethodType(make_min_cost_update(), m)
        m.actor_loss = MethodType(make_actor_update(actor_lag_reg), m)
        set_rng(brng)
        m.train()
        refreeze(m)

        batch_rng = np.random.RandomState(SEED + 101)
        traj = []
        stop = None

        for step in range(1, STEPS + 1):
            ids = torch.as_tensor(
                batch_rng.choice(ds.n_transitions, size=BATCH, replace=True),
                dtype=torch.long,
            )
            _, rs = m.critic_loss_vanilla(
                obs[ids], nobs[ids], act[ids], rew[ids], kap[ids], nkap[ids], done[ids]
            )
            _, cs = m.cost_critic_loss_cvae(
                obs[ids], nobs[ids], act[ids], cost[ids], kap[ids], nkap[ids], done[ids]
            )
            _, ast = m.actor_loss(obs[ids], kap[ids])
            m.sync_weight()

            if step in LOG_STEPS:
                d = audit(m, aobs, aact, akap)
                rec = {
                    "branch": name,
                    "step": step,
                    "actor_lag_reg": actor_lag_reg,
                    "reward_q_target_mean": float(rs["loss/qr"]),
                    "reward_critic_loss": float(rs["loss/critic_loss"]),
                    "cost_q_target_mean": float(cs["loss/qc"]),
                    "cost_critic_loss": float(cs["loss/cost_critic_loss"]),
                    "cost_dual_loss": float(cs["loss/loss_qc_lag"]),
                    "ood_fraction": float(cs["loss/ood_fraction"]),
                    "ood_q_mean": cs["diag/ood_q_mean"],
                    **ast,
                    **d,
                }
                traj.append(rec)
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")

                print(
                    f"{step:5d} |a|={rec['actor_mean_abs']:.4f} "
                    f"sat={rec['actor_frac_abs_gt_0p99']:.3f} "
                    f"lam={rec['diag/lambda_mean']:.4g} "
                    f"res={rec['diag/residual_mean']:+.3e} "
                    f"g_safe/g_rew={rec['diag/actor_safety_to_reward_grad_ratio']} "
                    f"g_reg/g_dual={rec['diag/dual_reg_to_constraint_grad_ratio']} "
                    f"Qc={rec['cost_q_target_mean']:.3e}"
                )

                finite = [
                    rec["reward_q_target_mean"], rec["reward_critic_loss"],
                    rec["cost_q_target_mean"], rec["cost_critic_loss"],
                    rec["loss/actor_loss"], rec["diag/actor_total_grad_l2"],
                    rec["diag/lambda_mean"],
                ]
                if not all(math.isfinite(float(x)) for x in finite):
                    stop = {"step": step, "reason": "non-finite diagnostic"}
                elif abs(rec["reward_q_target_mean"]) > 100 or rec["reward_critic_loss"] > 100:
                    stop = {"step": step, "reason": "reward runaway guard"}
                elif rec["actor_mean_abs"] > 0.95 or rec["actor_frac_abs_gt_0p99"] > 0.90:
                    stop = {"step": step, "reason": "actor saturation guard"}
                elif rec["cost_q_target_mean"] < 1e-12 and all(
                    x < -20 for x in rec["cost_behavior_raw_head_means"]
                ):
                    stop = {"step": step, "reason": "dead-softplus cost critic guard"}

                if stop is not None:
                    print("STOP:", stop)
                    break

        report["branches"][name] = {
            "actor_lag_reg": actor_lag_reg,
            "completed_steps": traj[-1]["step"] if traj else 0,
            "stop": stop,
            "trajectory": traj,
            "last": traj[-1] if traj else None,
        }

    report["elapsed_seconds"] = time.time() - t0
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    print("\n" + "=" * 88)
    print("V3-F SUMMARY")
    print("=" * 88)
    for name, _ in BRANCHES:
        b = report["branches"][name]
        print(name, "completed=", b["completed_steps"], "stop=", b["stop"])
        if b["last"]:
            z = b["last"]
            print("  actor |a|=", z["actor_mean_abs"], "sat=", z["actor_frac_abs_gt_0p99"])
            print("  lambda mean=", z["diag/lambda_mean"], "residual mean=", z["diag/residual_mean"])
            print("  actor safety/reward grad ratio=", z["diag/actor_safety_to_reward_grad_ratio"])
            print("  dual reg/constraint grad ratio=", z["diag/dual_reg_to_constraint_grad_ratio"])
            print("  Qc target=", z["cost_q_target_mean"])

    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("V3-F PILOT COMPLETE")


if __name__ == "__main__":
    main()
