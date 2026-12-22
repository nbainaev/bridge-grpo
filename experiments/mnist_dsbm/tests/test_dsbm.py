"""Bounded synthetic correctness tests; these are not MNIST experiments."""
from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path

import torch

from bridge_mnist.dsbm import DSBMTrainer, brownian_bridge_batch, load_checkpoint, matching_loss, train_dsbm
from bridge_mnist.models import ResidualController, TimeUNet, parameter_count, state_hash
from bridge_mnist.sde import control_kl, em_rollout, gaussian_control_logratio, gaussian_log_prob


def tiny_config():
    return dict(seed=19, device="cpu", model=dict(image_channels=1, base_channels=4, time_dim=8),
                sigma=0.4, steps=4, cycles=2, updates_per_projection=2,
                batch_size=2, cache_size=4, cache_refresh_updates=1,
                rollout_batch_size=2, lr=1e-3, grad_clip=2.0,
                loss_weighting="none", test_only=True, metadata={"split": "synthetic_fit"})


def tiny_data():
    gen = torch.Generator().manual_seed(7)
    source = 0.1 * torch.randn(6, 1, 8, 8, generator=gen) - 0.4
    target = 0.1 * torch.randn(7, 1, 8, 8, generator=gen) + 0.4
    return source, target


class CoreDSBMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_network_shape_time_condition_and_zero_controller(self):
        torch.manual_seed(1)
        model = TimeUNet(1, 4, 8)
        x = torch.randn(2, 1, 8, 8)
        y = model(x, torch.zeros(2))
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(torch.equal(y, model(x, torch.ones(2) * 0.75)))
        controller = ResidualController(width=3)
        self.assertEqual(parameter_count(controller, True), parameter_count(controller))
        self.assertTrue(torch.equal(controller(x, torch.rand(2)), torch.zeros_like(x)))
        self.assertEqual(len(state_hash(model)), 64)
        self.assertEqual(len(state_hash({"scalar": torch.tensor(7, dtype=torch.int64)})), 64)

    def test_all_steps_have_standard_em_noise_and_no_clipping(self):
        x0 = torch.full((2, 1, 4, 4), 2.0)
        noise = torch.zeros(4, *x0.shape)
        noise[-1] = 3.0
        seen_times = []

        def drift(x, t):
            seen_times.append(t.clone())
            return torch.ones_like(x)

        rollout = em_rollout(drift, x0, 4, 0.4, noise=noise, store=True)
        torch.testing.assert_close(rollout.endpoint, x0 + 1.0 + 0.4 * 0.5 * noise[-1])
        self.assertGreater(float(rollout.endpoint.min()), 1.0)
        self.assertEqual(rollout.states.shape, (5, *x0.shape))
        torch.testing.assert_close(torch.stack(seen_times)[:, 0], torch.tensor([0.0, 0.25, 0.5, 0.75]))
        self.assertTrue(torch.equal(rollout.noise, noise))
        self.assertFalse(rollout.endpoint.requires_grad)

    def test_em_variance_matches_sigma_squared_dt(self):
        zero = torch.zeros(20000, 1, 1, 1)
        sigma, steps = 0.7, 5
        result = em_rollout(lambda x, t: torch.zeros_like(x), zero, steps, sigma,
                            generator=torch.Generator().manual_seed(91), store=True)
        increments = result.states[1:] - result.states[:-1]
        empirical = increments.var(dim=1, unbiased=True).flatten()
        torch.testing.assert_close(empirical, torch.full_like(empirical, sigma * sigma / steps), rtol=0.035, atol=0.001)
        self.assertAlmostEqual(float(result.endpoint.var()), sigma * sigma, delta=0.02)

    def test_control_logratio_matches_direct_gaussian_density(self):
        g = torch.Generator().manual_seed(42)
        old = torch.randn(3, 1, 5, 5, generator=g, dtype=torch.float64)
        new = torch.randn(3, 1, 5, 5, generator=g, dtype=torch.float64)
        noise = torch.randn(3, 1, 5, 5, generator=g, dtype=torch.float64)
        dt, sigma = 0.125, 0.6
        base_mean = torch.randn(old.shape, generator=g, dtype=torch.float64)
        old_mean, new_mean = base_mean + sigma * dt * old, base_mean + sigma * dt * new
        sample = old_mean + sigma * math.sqrt(dt) * noise
        direct = gaussian_log_prob(sample, new_mean, sigma * sigma * dt) - gaussian_log_prob(sample, old_mean, sigma * sigma * dt)
        torch.testing.assert_close(direct, gaussian_control_logratio(new, old, noise, dt), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(control_kl(torch.ones(2, 1, 4, 4), dt), torch.full((2,), dt * 16 / 2))
        self.assertTrue(torch.equal(gaussian_control_logratio(old, old, noise, dt), torch.zeros(3, dtype=torch.float64)))

    def test_reciprocal_bridge_variance_and_reverse_elapsed_time(self):
        source = torch.full((3, 1, 4, 4), -2.0)
        target = torch.full_like(source, 5.0)
        t = torch.tensor([0.0, 0.25, 0.75])
        noise = torch.ones_like(source)
        sigma = 0.5
        f = brownian_bridge_batch(source, target, t, sigma, noise=noise)
        b = brownian_bridge_batch(source, target, t, sigma, "backward", noise=noise)
        tv = t[:, None, None, None]
        torch.testing.assert_close(f.state, (1-tv)*source+tv*target+sigma*(tv*(1-tv)).sqrt())
        torch.testing.assert_close(b.state, (1-tv)*target+tv*source+sigma*(tv*(1-tv)).sqrt())
        torch.testing.assert_close(b.target_drift, (source - b.state)/(1-tv))
        torch.testing.assert_close(b.physical_time, 1-t)
        self.assertTrue(torch.equal(b.time, t))
        z = torch.zeros(20000, 1, 1, 1)
        sample = brownian_bridge_batch(z, z, torch.full((len(z),), 0.3), sigma,
                                        generator=torch.Generator().manual_seed(5))
        self.assertAlmostEqual(float(sample.state.var()), sigma*sigma*0.3*0.7, delta=0.002)
        with self.assertRaises(ValueError):
            brownian_bridge_batch(source, target, torch.ones(3), sigma)

    def test_two_cycles_update_both_directions_and_anchor_real_marginals(self):
        source, target = tiny_data()
        trainer = DSBMTrainer(source, target, tiny_config())
        start = copy.deepcopy(trainer.initial_hashes)
        trainer.run(max_projections=1)
        self.assertEqual(trainer.history[0]["cache"]["kind"], "independent")
        self.assertEqual(state_hash(trainer.forward_model), start["forward"])
        self.assertNotEqual(state_hash(trainer.backward_model), start["backward"])
        trainer.run(max_projections=2)
        self.assertEqual(trainer.cache_info["anchor"], "target_fit")
        torch.testing.assert_close(trainer.cache_x1, target[trainer.cache_anchor_indices])
        trainer.run(max_projections=3)
        self.assertEqual(trainer.cache_info["anchor"], "source_fit")
        torch.testing.assert_close(trainer.cache_x0, source[trainer.cache_anchor_indices])
        trainer.run()
        self.assertEqual([h["direction"] for h in trainer.history], ["backward", "forward", "backward", "forward"])
        self.assertNotEqual(state_hash(trainer.forward_model), start["forward"])
        self.assertNotEqual(state_hash(trainer.backward_model), start["backward"])
        self.assertEqual(trainer.completed_projections, 4)
        self.assertEqual(trainer.counters["optimizer_steps"], 8)
        self.assertEqual(trainer.counters["cache_refreshes"], 8)
        self.assertEqual(trainer.counters["rollout_drift_evaluations"], 6*4*4)
        self.assertTrue(all(h["model_hash_before"] != h["model_hash_after"] for h in trainer.history))
        self.assertTrue(all(math.isfinite(h["loss_mean"]) for h in trainer.history))

    def test_projection_boundary_resume_is_exact_and_provenance_preserved(self):
        source, target = tiny_data()
        cfg = tiny_config()
        complete = train_dsbm(source, target, cfg)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            partial = train_dsbm(source, target, cfg, max_projections=1)
            partial.save_checkpoint(path)
            loaded = load_checkpoint(path)
            self.assertTrue(loaded.metadata["test_only"])
            self.assertEqual(loaded.metadata["split"], "synthetic_fit")
            self.assertEqual(state_hash(loaded.backward_model), state_hash(partial.backward_model))
            resumed = train_dsbm(source, target, cfg, resume=path)
            self.assertEqual(state_hash(resumed.forward_model), state_hash(complete.forward_model))
            self.assertEqual(state_hash(resumed.backward_model), state_hash(complete.backward_model))
            self.assertEqual([h["loss_mean"] for h in resumed.history], [h["loss_mean"] for h in complete.history])
            self.assertTrue(torch.equal(resumed.path_generator.get_state(), complete.path_generator.get_state()))
            self.assertTrue(torch.equal(resumed.data_generator.get_state(), complete.data_generator.get_state()))
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                train_dsbm(source+0.01, target, cfg, resume=path)
            torch.save({"model": partial.forward_model.state_dict()}, Path(directory)/"old_sbflow.pt")
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                load_checkpoint(Path(directory)/"old_sbflow.pt")

    def test_first_projection_override_and_endpoint_weighting_explicit(self):
        source, target = tiny_data()
        cfg = tiny_config()
        cfg["first_projection_updates"] = 3
        trainer = train_dsbm(source, target, cfg, max_projections=1)
        self.assertEqual(trainer.counters["optimizer_steps"], 3)
        batch = brownian_bridge_batch(source[:2], target[:2], torch.full((2,), 0.5), 0.4,
                                        noise=torch.zeros_like(source[:2]))
        a = matching_loss(trainer.forward_model, batch, 0.4, "none")
        b = matching_loss(trainer.forward_model, batch, 0.4, "endpoint")
        torch.testing.assert_close(b, 0.25*a)


if __name__ == "__main__":
    unittest.main()
