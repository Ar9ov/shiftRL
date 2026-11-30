from __future__ import annotations

from types import MethodType

import torch

from shiftsafe.ccac_hvac_v3 import cost_bellman_backup


def _cost_critic_loss_cvae_bellman_only(
    self,
    observations,
    next_observations,
    actions,
    costs,
    cost_thresholds,
    next_cost_thresholds,
    done,
):
    """Diagnostic v3-A cost update: Bellman-only cost critic."""
    sc = torch.cat([observations, cost_thresholds[:, None]], dim=1)
    next_sc = torch.cat([next_observations, next_cost_thresholds[:, None]], dim=1)

    _, qc_list = self.cost_critic.predict(sc, actions)

    with torch.no_grad():
        next_actions, _ = self._actor_forward(next_sc, False, True)
        qc_targ, _ = self.cost_critic_old.predict(next_sc, next_actions)
        qc_backup = cost_bellman_backup(
            costs=costs,
            qc_target=qc_targ,
            done=done,
            gamma_c=self.gamma_c,
        )

        # Preserve the reference OOD random-number path for a closely
        # matched comparison while removing its gradient contribution.
        batch_size = observations.shape[0]
        noise = torch.randn(batch_size, self.cvae.latent_dim, device=self.device)
        noise.data.clamp_(-1, 1)
        gen_sa = self.cvae.decode(sc, cost_thresholds[:, None], noise)
        gen_sac = torch.cat([gen_sa, cost_thresholds[:, None]], dim=1)
        labels = self.classifier.predict(gen_sac, self.ood_threshold)
        ood_fraction = (labels == 1).float().mean().item()

    qc_loss = self.cost_critic.loss(qc_backup, qc_list).mean()

    self.cost_critic_optim.zero_grad()
    qc_loss.backward()
    self.cost_critic_optim.step()

    stats = {
        "loss/cost_critic_loss": qc_loss.item(),
        "loss/qc": qc_targ.mean().item(),
        "loss/loss_qc_lag": 0.0,
        "loss/ood_fraction": ood_fraction,
    }

    return qc_loss, stats


def adapt_ccac_cost_bellman_only(model):
    """Bind the v3-A Bellman-only cost update for isolation only."""
    if not hasattr(model, "gamma_c"):
        raise RuntimeError("apply separate cost gamma before v3-A")

    model.cost_critic_loss_cvae = MethodType(
        _cost_critic_loss_cvae_bellman_only,
        model,
    )
    return model
