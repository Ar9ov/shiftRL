import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(
    0,
    str(
        Path(__file__)
        .resolve()
        .parents[1]
        / "src"
    ),
)

from shiftsafe.cpq_v1 import (
    CPQV1,
    CPQV1Config,
    CPQV1Trainer,
    DeterministicBatchSampler,
    EnsembleQCritic,
    LOG_STD_MAX,
    LOG_STD_MIN,
    VAE_LOG_STD_MAX,
    VAE_LOG_STD_MIN,
    assert_finite_model,
    compute_q_threshold,
    cost_backup,
    load_checkpoint,
    masked_actor_loss,
    ood_penalty_terms,
    reward_backup,
    save_checkpoint,
    soft_update,
)


def make_model():
    torch.manual_seed(0)
    return CPQV1(
        CPQV1Config()
    )


class TestCPQV1(
    unittest.TestCase
):
    def test_01_threshold_conversion(
        self,
    ):
        cfg = CPQV1Config()

        expected = (
            4.723365686643892
        )

        self.assertTrue(
            math.isclose(
                compute_q_threshold(
                    14.4,
                    0.99,
                    288,
                ),
                expected,
                rel_tol=0,
                abs_tol=1e-12,
            )
        )

        self.assertTrue(
            math.isclose(
                cfg.q_threshold,
                expected,
                rel_tol=0,
                abs_tol=1e-12,
            )
        )

        self.assertTrue(
            math.isclose(
                cfg.qc_threshold,
                7.085048529965839,
                rel_tol=0,
                abs_tol=1e-12,
            )
        )

    def test_02_reward_backup_masks_done_and_infeasible(
        self,
    ):
        rewards = torch.tensor(
            [1.0, 1.0, 1.0]
        )

        done = torch.tensor(
            [0.0, 1.0, 0.0]
        )

        q = torch.tensor(
            [10.0, 10.0, 10.0]
        )

        qc = torch.tensor(
            [0.0, 0.0, 5.0]
        )

        out = reward_backup(
            rewards,
            done,
            q,
            qc,
            gamma=0.9,
            q_threshold=4.0,
        )

        self.assertTrue(
            torch.allclose(
                out,
                torch.tensor(
                    [10.0, 1.0, 1.0]
                ),
            )
        )

    def test_03_cost_backup_has_no_done_mask(
        self,
    ):
        costs = torch.tensor(
            [1.0, 2.0]
        )

        qc = torch.tensor(
            [10.0, 20.0]
        )

        out = cost_backup(
            costs,
            qc,
            gamma=0.9,
        )

        self.assertTrue(
            torch.allclose(
                out,
                torch.tensor(
                    [10.0, 20.0]
                ),
            )
        )

    def test_04_ensemble_predict_is_minimum(
        self,
    ):
        critic = EnsembleQCritic(
            2,
            1,
            [4],
            2,
        )

        for net, bias in zip(
            critic.q_nets,
            [1.0, 3.0],
        ):
            for p in (
                net.parameters()
            ):
                p.data.zero_()

            linear_layers = [
                m
                for m in net.modules()
                if isinstance(
                    m,
                    torch.nn.Linear,
                )
            ]

            linear_layers[
                -1
            ].bias.data.fill_(
                bias
            )

        obs = torch.zeros(
            5,
            2,
        )

        act = torch.zeros(
            5,
            1,
        )

        qmin, q_list = (
            critic.predict(
                obs,
                act,
            )
        )

        self.assertEqual(
            len(q_list),
            2,
        )

        self.assertTrue(
            torch.allclose(
                qmin,
                torch.ones(5),
            )
        )

    def test_05_vae_latent_dim_is_twice_action_dim(
        self,
    ):
        model = make_model()

        self.assertEqual(
            model.cfg.action_dim,
            6,
        )

        self.assertEqual(
            model.cfg.latent_dim,
            12,
        )

        self.assertEqual(
            model.vae.latent_dim,
            12,
        )

    def test_06_vae_log_std_clamp(
        self,
    ):
        model = make_model()

        obs = torch.zeros(
            3,
            10,
        )

        act = torch.zeros(
            3,
            6,
        )

        model.vae.log_std_layer.weight.data.zero_()

        model.vae.log_std_layer.bias.data.fill_(
            100.0
        )

        _, high, _ = (
            model.vae.encode_stats(
                obs,
                act,
            )
        )

        self.assertTrue(
            torch.all(
                high
                == VAE_LOG_STD_MAX
            )
        )

        model.vae.log_std_layer.bias.data.fill_(
            -100.0
        )

        _, low, _ = (
            model.vae.encode_stats(
                obs,
                act,
            )
        )

        self.assertTrue(
            torch.all(
                low
                == VAE_LOG_STD_MIN
            )
        )

    def test_07_actor_log_std_clamp(
        self,
    ):
        model = make_model()

        obs = torch.zeros(
            3,
            10,
        )

        model.actor.log_std_layer.weight.data.zero_()

        model.actor.log_std_layer.bias.data.fill_(
            100.0
        )

        high = (
            model.actor
            .distribution(obs)
            .scale.log()
        )

        self.assertTrue(
            torch.allclose(
                high,
                torch.full_like(
                    high,
                    LOG_STD_MAX,
                ),
            )
        )

        model.actor.log_std_layer.bias.data.fill_(
            -100.0
        )

        low = (
            model.actor
            .distribution(obs)
            .scale.log()
        )

        self.assertTrue(
            torch.allclose(
                low,
                torch.full_like(
                    low,
                    LOG_STD_MIN,
                ),
            )
        )

    def test_08_global_75pct_kl_mask(
        self,
    ):
        kl = torch.tensor(
            [
                [0.0, 1.0],
                [2.0, 3.0],
            ]
        )

        qc = torch.tensor(
            [
                [10.0, 20.0],
                [30.0, 40.0],
            ]
        )

        threshold, mask, qc_ood = (
            ood_penalty_terms(
                kl,
                qc,
                0.75,
            )
        )

        self.assertTrue(
            torch.isclose(
                threshold,
                torch.tensor(
                    2.25
                ),
            )
        )

        self.assertTrue(
            torch.equal(
                mask,
                torch.tensor(
                    [
                        [
                            False,
                            False,
                        ],
                        [
                            False,
                            True,
                        ],
                    ]
                ),
            )
        )

        self.assertTrue(
            torch.allclose(
                qc_ood,
                torch.tensor(
                    [0.0, 20.0]
                ),
            )
        )

    def test_09_ood_sampling_is_pretanh(
        self,
    ):
        model = make_model()

        for p in (
            model.actor.net.parameters()
        ):
            p.data.zero_()

        model.actor.mu_layer.weight.data.zero_()
        model.actor.mu_layer.bias.data.fill_(
            3.0
        )

        model.actor.log_std_layer.weight.data.zero_()
        model.actor.log_std_layer.bias.data.fill_(
            -20.0
        )

        sampled, _ = (
            model.sample_ood_pretanh_actions(
                torch.zeros(
                    2,
                    10,
                )
            )
        )

        self.assertEqual(
            sampled.shape,
            (20, 6),
        )

        self.assertTrue(
            torch.all(
                sampled > 2.9
            )
        )

    def test_10_masked_actor_objective(
        self,
    ):
        q = torch.tensor(
            [1.0, 2.0, 3.0]
        )

        qc = torch.tensor(
            [0.0, 5.0, 1.0]
        )

        loss = masked_actor_loss(
            q,
            qc,
            4.0,
        )

        self.assertTrue(
            torch.isclose(
                loss,
                torch.tensor(
                    -4.0 / 3.0
                ),
            )
        )

    def test_11_update_order(
        self,
    ):
        model = make_model()

        trainer = CPQV1Trainer(
            model
        )

        order = []

        def rec(name):
            def func(
                *args,
                **kwargs,
            ):
                order.append(
                    name
                )
                return {}

            return func

        with patch.object(
            model,
            "vae_step",
            side_effect=rec("vae"),
        ), patch.object(
            model,
            "reward_critic_step",
            side_effect=rec(
                "reward_q"
            ),
        ), patch.object(
            model,
            "cost_critic_step",
            side_effect=rec(
                "cost_q"
            ),
        ), patch.object(
            model,
            "actor_step",
            side_effect=rec(
                "actor"
            ),
        ), patch.object(
            model,
            "sync_targets",
            side_effect=rec(
                "sync"
            ),
        ), patch(
            "shiftsafe.cpq_v1."
            "assert_finite_model",
            side_effect=lambda *a, **k:
                order.append(
                    "health"
                ),
        ):
            x = torch.zeros(
                2,
                10,
            )

            a = torch.zeros(
                2,
                6,
            )

            y = torch.zeros(
                2,
            )

            trainer.train_one_step(
                x,
                x,
                a,
                y,
                y,
                y,
            )

        self.assertEqual(
            order,
            [
                "vae",
                "reward_q",
                "cost_q",
                "actor",
                "sync",
                "health",
            ],
        )

    def test_12_numpy_batch_stream_is_reproducible(
        self,
    ):
        first = (
            DeterministicBatchSampler(
                100,
                16,
                7,
            )
        )

        second = (
            DeterministicBatchSampler(
                100,
                16,
                7,
            )
        )

        for _ in range(10):
            self.assertTrue(
                np.array_equal(
                    first.next_indices(),
                    second.next_indices(),
                )
            )

    def test_13_deterministic_inference_is_repeatable_and_bounded(
        self,
    ):
        model = make_model()

        obs = np.linspace(
            -1,
            1,
            10,
            dtype=np.float32,
        )

        first = model.act(
            obs,
            deterministic=True,
        )

        second = model.act(
            obs,
            deterministic=True,
        )

        self.assertTrue(
            np.array_equal(
                first,
                second,
            )
        )

        self.assertEqual(
            first.shape,
            (6,),
        )

        self.assertLessEqual(
            float(
                np.max(
                    np.abs(
                        first
                    )
                )
            ),
            1.0 + 1e-7,
        )

    def test_14_soft_update(
        self,
    ):
        source = torch.nn.Linear(
            2,
            1,
        )

        target = torch.nn.Linear(
            2,
            1,
        )

        source.weight.data.fill_(
            2.0
        )
        source.bias.data.fill_(
            2.0
        )

        target.weight.data.zero_()
        target.bias.data.zero_()

        soft_update(
            target,
            source,
            0.25,
        )

        self.assertTrue(
            torch.allclose(
                target.weight,
                torch.full_like(
                    target.weight,
                    0.5,
                ),
            )
        )

        self.assertTrue(
            torch.allclose(
                target.bias,
                torch.full_like(
                    target.bias,
                    0.5,
                ),
            )
        )

    def test_15_checkpoint_round_trip(
        self,
    ):
        first_model = make_model()

        first_model.log_alpha.fill_(
            0.25
        )

        obs = np.arange(
            10,
            dtype=np.float32,
        )

        before = first_model.act(
            obs,
            deterministic=True,
        )

        with tempfile.TemporaryDirectory() as td:
            path = (
                Path(td)
                / "cpq.pt"
            )

            save_checkpoint(
                path,
                first_model,
                step=123,
            )

            torch.manual_seed(
                999
            )

            second_model = CPQV1(
                CPQV1Config()
            )

            step = load_checkpoint(
                path,
                second_model,
            )

        after = second_model.act(
            obs,
            deterministic=True,
        )

        self.assertEqual(
            step,
            123,
        )

        self.assertTrue(
            np.array_equal(
                before,
                after,
            )
        )

        self.assertTrue(
            torch.equal(
                first_model.log_alpha,
                second_model.log_alpha,
            )
        )

    def test_16_health_check_rejects_nonfinite(
        self,
    ):
        model = make_model()

        assert_finite_model(
            model,
            {
                "x": 1.0,
            },
        )

        with self.assertRaises(
            FloatingPointError
        ):
            assert_finite_model(
                model,
                {
                    "bad":
                        float("nan"),
                },
            )

        first_param = next(
            model.parameters()
        )

        first_param.data.view(
            -1
        )[0] = float("inf")

        with self.assertRaises(
            FloatingPointError
        ):
            assert_finite_model(
                model
            )

    def test_17_ood_block_does_not_backprop_into_reference_modules(
        self,
    ):
        model = make_model()

        batch = 4

        observations = torch.zeros(
            batch,
            10,
        )

        next_observations = torch.zeros(
            batch,
            10,
        )

        actions = torch.zeros(
            batch,
            6,
        )

        costs = torch.zeros(
            batch,
        )

        done = torch.zeros(
            batch,
        )

        model.cost_critic_step(
            observations,
            next_observations,
            actions,
            costs,
            done,
        )

        for module in (
            model.actor,
            model.vae,
            model.cost_critic_target,
        ):
            self.assertTrue(
                all(
                    p.grad is None
                    for p in module.parameters()
                )
            )



if __name__ == "__main__":
    unittest.main(
        verbosity=2
    )
