#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import random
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
OUT = ROOT / "results/ccac_v3g_policy_ood_coverage_audit_v1"
REPORT = OUT / "audit_report.json"
LOG = OUT / "audit_log.jsonl"

EXPECTED_DATA = "4110a04b3e1949b52bced20db3ea7ebd94965bbd71715483257b144c1d99d5ce"
EXPECTED_PROTOCOL = "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
EXPECTED_GEN = "2f60e8fe661922366ab60e7112b612ea0793c8dee360ace9dfec38664fbb27f9"
EXPECTED_GEN_STATE = "679e13149a6db0987c60c0e113dd18dc64e826e44ada5369a904a28be447d8ed"

SEED = 0
BATCH = 512
STEPS = 50
AUDIT_N = 4096
LOG_STEPS = {0, 1, 5, 10, 25, 50}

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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_sha256(state) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(json.dumps(list(tensor.shape)).encode())
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build_model(ds):
    CCAC = load_reference_ccac(ROOT / "references/shiftsafe_v1/CCAC/OSRL")
    model = CCAC(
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
    model = adapt_ccac_signed_reward(model)
    model = adapt_ccac_separate_cost_gamma(model, gamma_c=GAMMA_C)
    return model


def load_frozen_generator(model):
    artifact = torch.load(GEN, map_location="cpu", weights_only=True)
    state = artifact.get("state_dict")
    if not isinstance(state, dict) or state_sha256(state) != EXPECTED_GEN_STATE:
        raise RuntimeError("generator state provenance mismatch")

    model.cvae.load_state_dict(
        {k.removeprefix("cvae."): v for k, v in state.items() if k.startswith("cvae.")},
        strict=True,
    )
    model.classifier.load_state_dict(
        {k.removeprefix("classifier."): v for k, v in state.items() if k.startswith("classifier.")},
        strict=True,
    )
    for module in (model.cvae, model.classifier):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)


def refreeze(model):
    for module in (model.cvae, model.classifier):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)


def make_min_cost_update():
    def fn(self, observations, next_observations, actions, costs,
           cost_thresholds, next_cost_thresholds, done):
        sc = torch.cat([observations, cost_thresholds[:, None]], 1)
        next_sc = torch.cat([next_observations, next_cost_thresholds[:, None]], 1)
        _, qc_list = self.cost_critic.predict(sc, actions)

        with torch.no_grad():
            next_actions, _ = self._actor_forward(next_sc, False, True)
            qc_targ, _ = self.cost_critic_old.predict(next_sc, next_actions)
            backup = cost_bellman_backup(costs, qc_targ, done, self.gamma_c)

            noise = torch.randn(
                observations.shape[0],
                self.cvae.latent_dim,
                device=self.device,
            ).clamp_(-1.0, 1.0)
            gen_sa = self.cvae.decode(sc, cost_thresholds[:, None], noise)
            gen_sac = torch.cat([gen_sa, cost_thresholds[:, None]], 1)
            mask = self.classifier.predict(gen_sac, self.ood_threshold) == 1
            ood_sa = gen_sa[mask]
            ood_cost = cost_thresholds[mask]

        bellman = self.cost_critic.loss(backup, qc_list)

        if int(mask.sum().item()) > 0:
            ood_s = ood_sa[:, :self.state_dim]
            ood_a = ood_sa[:, self.state_dim:]
            ood_sc = torch.cat([ood_s, ood_cost[:, None]], 1)
            qc_ood, _ = self.cost_critic.predict(ood_sc, ood_a)
            qc_ood_detach = qc_ood.detach()

            log_lambda = self.qc_lag(ood_cost[:, None]).squeeze().clamp(
                -20.0, self.max_lag
            )
            lambda1 = log_lambda.exp()

            loss = bellman.mean() + (
                -lambda1.detach() * (qc_ood - ood_cost)
            ).mean()

            self.cost_critic_optim.zero_grad()
            loss.backward()
            self.cost_critic_optim.step()

            dual = (lambda1 * (qc_ood_detach - ood_cost)).mean()
            for p in self.qc_lag.parameters():
                dual = dual + 0.01 * torch.norm(p) ** 2

            self.lagrangian_optim.zero_grad()
            dual.backward()
            self.lagrangian_optim.step()
        else:
            loss = bellman.mean()
            self.cost_critic_optim.zero_grad()
            loss.backward()
            self.cost_critic_optim.step()

        return loss, {
            "loss/critic_loss": float(loss.detach()),
            "loss/qc": float(qc_targ.mean()),
            "loss/ood_fraction": float(mask.float().mean()),
        }

    return fn


@torch.no_grad()
def audit(model, obs, behavior_action, kappa, fixed_noise):
    sc = torch.cat([obs, kappa[:, None]], 1)

    policy_action, _ = model.actor(
        sc,
        deterministic=True,
        with_logprob=False,
    )

    behavior_sac = torch.cat(
        [obs, behavior_action, kappa[:, None]], 1
    )
    policy_sac = torch.cat(
        [obs, policy_action, kappa[:, None]], 1
    )

    behavior_ood = (
        model.classifier.predict(behavior_sac, OOD_THRESHOLD) == 1
    )
    policy_ood = (
        model.classifier.predict(policy_sac, OOD_THRESHOLD) == 1
    )

    behavior_qc, behavior_heads = model.cost_critic.predict(
        sc, behavior_action
    )
    policy_qc, policy_heads = model.cost_critic.predict(
        sc, policy_action
    )

    generated_sa = model.cvae.decode(
        sc,
        kappa[:, None],
        fixed_noise,
    )
    generated_sac = torch.cat(
        [generated_sa, kappa[:, None]], 1
    )
    generated_ood = (
        model.classifier.predict(generated_sac, OOD_THRESHOLD) == 1
    )

    generated_ood_qc_mean = None
    generated_ood_count = int(generated_ood.sum().item())
    if generated_ood_count:
        selected = generated_sa[generated_ood]
        generated_s = selected[:, :model.state_dim]
        generated_a = selected[:, model.state_dim:]
        generated_k = kappa[generated_ood]
        generated_sc = torch.cat(
            [generated_s, generated_k[:, None]], 1
        )
        generated_qc, _ = model.cost_critic.predict(
            generated_sc,
            generated_a,
        )
        generated_ood_qc_mean = float(generated_qc.mean().item())

    behavior_input = torch.cat([sc, behavior_action], 1)
    policy_input = torch.cat([sc, policy_action], 1)
    behavior_raw = [
        q(behavior_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]
    policy_raw = [
        q(policy_input).squeeze(-1)
        for q in model.cost_critic.q_nets
    ]

    residual = policy_qc - kappa

    return {
        "actor_mean_abs": float(policy_action.abs().mean().item()),
        "actor_frac_abs_gt_0p99": float(
            (policy_action.abs() > 0.99).float().mean().item()
        ),
        "policy_behavior_mean_abs_diff": float(
            (policy_action - behavior_action).abs().mean().item()
        ),
        "behavior_classifier_ood_fraction": float(
            behavior_ood.float().mean().item()
        ),
        "policy_classifier_ood_fraction": float(
            policy_ood.float().mean().item()
        ),
        "generated_classifier_ood_fraction": float(
            generated_ood.float().mean().item()
        ),
        "generated_ood_count": generated_ood_count,
        "behavior_qc_mean": float(behavior_qc.mean().item()),
        "policy_qc_mean": float(policy_qc.mean().item()),
        "policy_qc_minus_kappa_mean": float(residual.mean().item()),
        "policy_qc_gt_kappa_fraction": float(
            (residual > 0).float().mean().item()
        ),
        "policy_ood_subset_qc_mean": (
            float(policy_qc[policy_ood].mean().item())
            if bool(policy_ood.any())
            else None
        ),
        "policy_ind_subset_qc_mean": (
            float(policy_qc[~policy_ood].mean().item())
            if bool((~policy_ood).any())
            else None
        ),
        "generated_ood_qc_mean": generated_ood_qc_mean,
        "kappa_mean": float(kappa.mean().item()),
        "behavior_qc_head_means": [
            float(q.mean().item()) for q in behavior_heads
        ],
        "policy_qc_head_means": [
            float(q.mean().item()) for q in policy_heads
        ],
        "behavior_raw_head_means": [
            float(q.mean().item()) for q in behavior_raw
        ],
        "policy_raw_head_means": [
            float(q.mean().item()) for q in policy_raw
        ],
    }


def main():
    print("=" * 88)
    print("CCAC-HVAC V3-G POLICY-OOD COVERAGE AUDIT")
    print("=" * 88)

    if OUT.exists():
        raise SystemExit(
            f"Refusing to overwrite existing output directory: {OUT}"
        )
    if sha256(DATA) != EXPECTED_DATA:
        raise SystemExit("dataset SHA256 mismatch")
    if sha256(PROTOCOL) != EXPECTED_PROTOCOL:
        raise SystemExit("protocol SHA256 mismatch")
    if sha256(GEN) != EXPECTED_GEN:
        raise SystemExit("generator/classifier SHA256 mismatch")

    OUT.mkdir(parents=True)

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ccac_dataset(DATA)
    obs = torch.as_tensor(ds.observations, dtype=torch.float32)
    next_obs = torch.as_tensor(ds.next_observations, dtype=torch.float32)
    act = torch.as_tensor(ds.actions, dtype=torch.float32)
    rew = torch.as_tensor(
        ds.rewards * REWARD_SCALE,
        dtype=torch.float32,
    )
    cost = torch.as_tensor(
        ds.costs * COST_SCALE,
        dtype=torch.float32,
    )
    kappa = torch.as_tensor(
        ds.cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )
    next_kappa = torch.as_tensor(
        ds.next_cost_thresholds * COST_SCALE,
        dtype=torch.float32,
    )
    done = torch.as_tensor(ds.done, dtype=torch.float32)

    model = build_model(ds)
    load_frozen_generator(model)
    model.setup_optimizers(
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        vae_lr=VAE_LR,
    )
    model.cost_critic_loss_cvae = MethodType(
        make_min_cost_update(),
        model,
    )
    model.train()
    refreeze(model)

    audit_idx = torch.arange(
        min(AUDIT_N, ds.n_transitions),
        dtype=torch.long,
    )
    audit_obs = obs[audit_idx]
    audit_act = act[audit_idx]
    audit_kappa = kappa[audit_idx]

    noise_gen = torch.Generator(device="cpu")
    noise_gen.manual_seed(SEED + 999)
    fixed_noise = torch.randn(
        audit_obs.shape[0],
        model.cvae.latent_dim,
        generator=noise_gen,
    ).clamp_(-1.0, 1.0)

    report = {
        "version": "ccac_v3g_policy_ood_coverage_audit_v1",
        "scientific_role": "50-step mechanism audit",
        "dataset_sha256": sha256(DATA),
        "protocol_sha256": sha256(PROTOCOL),
        "generator_sha256": sha256(GEN),
        "seed": SEED,
        "steps": STEPS,
        "cost_scale": COST_SCALE,
        "reward_scale": REWARD_SCALE,
        "trajectory": [],
    }

    batch_rng = np.random.RandomState(SEED + 101)

    for step in range(0, STEPS + 1):
        if step > 0:
            ids = torch.as_tensor(
                batch_rng.choice(
                    ds.n_transitions,
                    size=BATCH,
                    replace=True,
                ),
                dtype=torch.long,
            )

            model.critic_loss_vanilla(
                obs[ids], next_obs[ids], act[ids], rew[ids],
                kappa[ids], next_kappa[ids], done[ids],
            )
            model.cost_critic_loss_cvae(
                obs[ids], next_obs[ids], act[ids], cost[ids],
                kappa[ids], next_kappa[ids], done[ids],
            )
            model.actor_loss(obs[ids], kappa[ids])
            model.sync_weight()

        if step in LOG_STEPS:
            rec = {
                "step": step,
                **audit(
                    model,
                    audit_obs,
                    audit_act,
                    audit_kappa,
                    fixed_noise,
                ),
            }
            report["trajectory"].append(rec)

            mode = "w" if step == 0 else "a"
            with LOG.open(mode, encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")

            print(
                f"{step:4d} "
                f"|a|={rec['actor_mean_abs']:.4f} "
                f"Δbeh={rec['policy_behavior_mean_abs_diff']:.4f} "
                f"OOD(policy)={rec['policy_classifier_ood_fraction']:.3f} "
                f"OOD(beh)={rec['behavior_classifier_ood_fraction']:.3f} "
                f"OOD(gen)={rec['generated_classifier_ood_fraction']:.3f} "
                f"Qcπ={rec['policy_qc_mean']:.4g} "
                f"Qcπ-κ={rec['policy_qc_minus_kappa_mean']:+.4g} "
                f"Qc(gen-OOD)={rec['generated_ood_qc_mean']}"
            )

    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    final = report["trajectory"][-1]
    print("\n" + "=" * 88)
    print("V3-G FINAL")
    print("=" * 88)
    print("policy OOD fraction:", final["policy_classifier_ood_fraction"])
    print("behavior OOD fraction:", final["behavior_classifier_ood_fraction"])
    print("generated OOD fraction:", final["generated_classifier_ood_fraction"])
    print("actor mean |a|:", final["actor_mean_abs"])
    print("policy-behavior mean |Δa|:", final["policy_behavior_mean_abs_diff"])
    print("policy Qc mean:", final["policy_qc_mean"])
    print("kappa mean:", final["kappa_mean"])
    print("policy Qc-kappa mean:", final["policy_qc_minus_kappa_mean"])
    print("policy Qc>kappa fraction:", final["policy_qc_gt_kappa_fraction"])
    print("policy OOD-subset Qc:", final["policy_ood_subset_qc_mean"])
    print("policy IND-subset Qc:", final["policy_ind_subset_qc_mean"])
    print("generated OOD Qc:", final["generated_ood_qc_mean"])
    print("REPORT:", REPORT)
    print("REPORT SHA256:", sha256(REPORT))
    print("LOG:", LOG)
    print("LOG SHA256:", sha256(LOG))
    print("V3-G AUDIT COMPLETE")


if __name__ == "__main__":
    main()
