"""Bounded synthetic tests; no MNIST research experiment is run here."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from bridge_mnist.models import ResidualController, state_hash
from bridge_mnist.oracle import MatchingOracle, OracleConfig, matching_targets
from bridge_mnist.rl import (Finetuner, RLConfig, am_targets, exclusive_future_sum,
                             freeze, leave_one_out, ram_local_targets, run_finetune)


class LinearBase(nn.Module):
    def __init__(self, value=.1):
        super().__init__()
        self.rate = nn.Parameter(torch.tensor(float(value)))
    def forward(self, x, t):
        return self.rate * x


class ConstantControl(nn.Module):
    def __init__(self, value=0.):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(float(value)))
    def forward(self, x, t):
        return self.value.expand_as(x)


class CountingReward(nn.Module):
    def __init__(self, all_zero=False):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.all_zero, self.queries, self.grad_flags = all_zero, 0, []
    def forward(self, x):
        self.queries += len(x)
        self.grad_flags.append((torch.is_grad_enabled(), x.requires_grad))
        if self.all_zero:
            return torch.zeros(len(x), device=x.device)
        return (self.weight*x[:, 0, 0, 0] > 0).float()


def small_config(method="grpo_loo", **kwargs):
    values = dict(method=method, steps=3, groups=2, group_size=8, batches=1,
                  epochs=2, time_samples=2, sigma=.5, beta=.2, seed=13, lr=.002)
    values.update(kwargs)
    return RLConfig(**values)


class RLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_config_and_advantage_math(self):
        self.assertEqual(RLConfig().epochs, 4)
        with self.assertRaises(ValueError):
            small_config("ea_grpo", group_size=4)
        with self.assertRaises(ValueError):
            small_config(time_samples=4)
        torch.testing.assert_close(leave_one_out(torch.tensor([[1., 0., 0., 0.]])),
                                   torch.tensor([[1., -1/3, -1/3, -1/3]]))
        costs = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        torch.testing.assert_close(exclusive_future_sum(costs), torch.tensor([[8., 10.], [5., 6.], [0., 0.]]))

    def test_all_methods_bounded_updates_freeze_and_queries(self):
        for method in ("grpo_loo", "ea_grpo", "ea_then_grpo", "dpok", "flow_grpo", "ram_local", "am"):
            with self.subTest(method=method):
                torch.manual_seed(3)
                base, controller, reward = LinearBase(), ResidualController(width=4), CountingReward()
                before, cfg = state_hash(base), small_config(method)
                smooth = lambda x: torch.sigmoid(x.flatten(1).mean(1))
                trainer = Finetuner(base, controller, reward, cfg, smooth_reward=smooth if method == "am" else None)
                result = trainer.train_batch(torch.zeros(2, 1, 6, 6))
                self.assertEqual(reward.queries, 16)
                self.assertEqual(trainer.counters["training_reward_queries"], 16)
                self.assertEqual(trainer.counters["optimizer_updates"], 2)
                self.assertEqual(trainer.counters["rollout_transitions"], 48)
                self.assertEqual(trainer.counters["intermediate_task_rewards"], 0)
                self.assertEqual(trainer.counters["target_sample_exposures"], 0)
                self.assertEqual(trainer.counters["smooth_reward_evaluations"], 16 if method == "am" else 0)
                self.assertFalse(any(flag or req for flag, req in reward.grad_flags))
                self.assertFalse(result["hard_reward_requires_grad"])
                self.assertFalse(reward.weight.requires_grad)
                self.assertIsNone(reward.weight.grad)
                self.assertEqual(before, state_hash(base))
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in base.parameters()))
                self.assertTrue(math.isfinite(result["loss"]))

    def test_binary_reward_contract_and_am_requires_privilege(self):
        with self.assertRaises(ValueError):
            Finetuner(LinearBase(), ConstantControl(), CountingReward(), small_config("am"))
        trainer = Finetuner(LinearBase(), ConstantControl(), lambda x: torch.full((len(x),), .5), small_config())
        with self.assertRaisesRegex(ValueError, "strictly binary"):
            trainer.train_batch(torch.zeros(2, 1, 3, 3))

    def test_all_failure_at_zero_control_does_not_invent_task_signal(self):
        control = ConstantControl()
        trainer = Finetuner(LinearBase(), control, CountingReward(all_zero=True), small_config())
        result = trainer.train_batch(torch.zeros(2, 1, 3, 3))
        self.assertEqual(result["reward_successes"], 0)
        self.assertEqual(result["advantage_sd"], 0)
        self.assertEqual(float(control.value.detach()), 0.)
        self.assertEqual(result["loss"], 0.)

    def test_zero_task_advantage_still_allows_kl_regularization(self):
        control = ConstantControl(.5)
        trainer = Finetuner(LinearBase(), control, CountingReward(all_zero=True), small_config(lr=.05))
        result = trainer.train_batch(torch.zeros(2, 1, 3, 3))
        self.assertEqual(result["advantage_sd"], 0)
        self.assertLess(float(control.value.detach()), .5)
        self.assertGreater(result["sampled_path_control_cost"], 0)

    def test_reused_batch_has_active_ppo_clipping_without_extra_queries(self):
        cfg = small_config(steps=1, time_samples=1, epochs=4, sigma=1., beta=.001, lr=1., clip_ratio=.1)
        reward = CountingReward()
        trainer = Finetuner(LinearBase(0), ConstantControl(), reward, cfg)
        result = trainer.train_batch(torch.zeros(2, 1, 3, 3))
        self.assertEqual(result["epochs"][0]["clip_fraction"], 0.)
        self.assertGreater(result["max_active_clip_fraction"], 0.)
        self.assertEqual(reward.queries, 16)
        self.assertEqual(trainer.counters["optimizer_updates"], 4)

    def test_ea_failures_shift_proposals_and_keep_all_sources(self):
        trainer = Finetuner(LinearBase(), ConstantControl(), CountingReward(all_zero=True), small_config("ea_grpo"))
        source = torch.stack((torch.zeros(1, 4, 4), torch.ones(1, 4, 4)))
        batch = trainer.collect_batch(source)
        self.assertTrue(batch.ea_active)
        self.assertEqual(int(batch.ea_trigger.sum()), 2)
        self.assertGreater(float(batch.proposal_shift.norm()), 0)
        torch.testing.assert_close(batch.rollout.states[0], source[:, None].expand(2, 8, 1, 4, 4).flatten(0, 1))
        grouped_shift = batch.proposal_shift.reshape(3, 2, 8, 1, 4, 4)
        self.assertEqual(float(grouped_shift[:, :, :4].abs().sum()), 0)
        self.assertEqual(trainer.counters["training_reward_queries"], 16)
        self.assertEqual(trainer.counters["source_sample_exposures"], 2)

    def test_ea_schedule_switches_sampling_and_baseline_fully_to_grpo(self):
        cfg = small_config("ea_then_grpo", ea_anneal_start=1, ea_anneal_end=3)
        ea = Finetuner(LinearBase(), ConstantControl(), CountingReward(), cfg)
        grpo = Finetuner(LinearBase(), ConstantControl(), CountingReward(), replace(cfg, method="grpo_loo"))
        source = torch.zeros(2, 1, 4, 4)
        a, b = ea.collect_batch(source, 3), grpo.collect_batch(source, 3)
        self.assertFalse(a.ea_active)
        self.assertEqual(a.ea_weight, 0.)
        torch.testing.assert_close(a.rollout.states, b.rollout.states, rtol=0, atol=0)
        torch.testing.assert_close(a.advantages, b.advantages, rtol=0, atol=0)
        torch.testing.assert_close(a.selected_steps, b.selected_steps)

    def test_ram_correct_drift_units_and_reference_vjp(self):
        base = LinearBase(.25)
        freeze(base)
        x = torch.zeros(2, 1, 2, 2)
        eps = torch.tensor([1., -2.]).reshape(2, 1, 1, 1).expand_as(x)
        advantage, dt, beta = torch.tensor([2., -1.]), .2, .5
        target = ram_local_targets(base, x, torch.tensor([0., .4]), eps, advantage,
                                   dt=dt, beta=beta, chunk_size=1)
        expected = (1 + dt*.25) * eps * advantage[:, None, None, None] / (beta*math.sqrt(dt))
        torch.testing.assert_close(target, expected)
        self.assertFalse(target.requires_grad)
        self.assertIsNone(base.rate.grad)

    def test_am_current_state_adjoint_covers_last_stochastic_step(self):
        base = LinearBase(.25)
        freeze(base)
        n, sigma, beta = 4, .7, .5
        states, selected = torch.zeros(n + 1, 2, 1, 2, 2), torch.arange(n)
        target = am_targets(base, states, selected, lambda x: x.flatten(1).sum(1), lambda x: x,
                            dt=1/n, sigma=sigma, beta=beta)
        for k in range(n):
            expected = sigma / beta * (1 + .25/n)**(n-k)
            torch.testing.assert_close(target[k], torch.full_like(target[k], expected))
        self.assertFalse(target.requires_grad)

    def test_exact_finetuner_resume_next_batch(self):
        cfg, source = small_config(), torch.zeros(2, 1, 3, 3)
        first = Finetuner(LinearBase(), ConstantControl(), CountingReward(), cfg)
        first.train_batch(source)
        checkpoint = copy.deepcopy(first.state_dict())
        second = Finetuner(LinearBase(), ConstantControl(), CountingReward(), cfg)
        second.load_state_dict(checkpoint)
        a, b = first.train_batch(source), second.train_batch(source)
        torch.testing.assert_close(first.controller.value, second.controller.value, rtol=0, atol=0)
        self.assertEqual(a["loss"], b["loss"])
        self.assertEqual(first.counters["training_reward_queries"], 32)
        with self.assertRaisesRegex(ValueError, "different base"):
            other = Finetuner(LinearBase(.2), ConstantControl(), CountingReward(), cfg)
            other.load_state_dict(checkpoint)

    def test_bounded_wrapper_writes_artifacts_and_separates_evaluation(self):
        def evaluate(trainer, index):
            return {"success": .5, "reward_queries": 4}
        with tempfile.TemporaryDirectory() as temporary:
            result = run_finetune(LinearBase(), ConstantControl(), torch.zeros(3, 1, 3, 3),
                                  CountingReward(), small_config(), evaluate=evaluate, outdir=temporary)
            self.assertEqual(result["counters"]["training_reward_queries"], 16)
            self.assertEqual(result["counters"]["evaluation_reward_queries"], 8)
            self.assertEqual(len(result["trace"]), 2)
            self.assertFalse(result["global_endpoint_tilt_guaranteed"])
            self.assertTrue((Path(temporary) / "controller.pt").is_file())
            json.loads((Path(temporary) / "summary.json").read_text())

    def test_oracle_targets_use_same_sigma_and_control_units(self):
        base, x0 = LinearBase(.25), torch.zeros(2, 1, 2, 2)
        y, t, noise = torch.ones_like(x0), torch.tensor([0., .5]), torch.ones_like(x0)
        xt, desired, target = matching_targets(base, x0, y, t, noise, 2.)
        torch.testing.assert_close(xt[0], torch.zeros_like(xt[0]))
        torch.testing.assert_close(xt[1], torch.full_like(xt[1], 1.5))
        torch.testing.assert_close(target, (desired - .25*xt) / 2.)

    def test_oracle_rejects_test_and_records_privileged_access(self):
        source, target = torch.zeros(7, 1, 4, 4), torch.ones(9, 1, 4, 4)
        cfg = OracleConfig(steps=3, batch_size=8, epochs=2)
        with self.assertRaisesRegex(ValueError, "FIT"):
            MatchingOracle(LinearBase(), ConstantControl(), source, target, cfg, target_partition="test")
        base = LinearBase()
        before = state_hash(base)
        trainer = MatchingOracle(base, ConstantControl(), source, target, cfg)
        result = trainer.train_batch()
        self.assertEqual(result["training_reward_queries"], 0)
        self.assertEqual(result["target_sample_exposures"], 8)
        self.assertEqual(result["optimizer_updates"], 2)
        self.assertEqual(state_hash(base), before)
        self.assertTrue(trainer.state_dict()["privileged"])
        self.assertEqual(trainer.state_dict()["target_partition"], "fit")
        altered = MatchingOracle(LinearBase(), ConstantControl(), source, target + .1, cfg)
        with self.assertRaisesRegex(ValueError, "content changed"):
            altered.load_state_dict(trainer.state_dict())


if __name__ == "__main__":
    unittest.main()
