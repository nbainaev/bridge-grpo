"""Offline data, deterministic task, and evaluation-metric checks.

No classifier, bridge, or controller is trained. Real MNIST files are hashed
and a bounded handful of pixels are decoded solely to test the data API.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import unittest

import torch

from bridge_mnist.config import validate_config
from bridge_mnist.data import DATA_HASHES, MNISTData, pixels_to_state, state_to_pixels
from bridge_mnist.metrics import feature_sw1, group_diagnostics, normalized_auc
from bridge_mnist.rewards import FrozenReward, attribute_mask, attribute_value


ROOT = Path(__file__).resolve().parents[1]


class OfflineMNISTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(os.environ.get("BRIDGE_MNIST_DATA_ROOT", ROOT / "data" / "mnist"))
        if not any((root / name).is_file() for name in DATA_HASHES):
            raise unittest.SkipTest("Restore the original MNIST subset to run offline data checks")
        cls.config = {"root": str(root), "split_seed": 1601,
                      "val_fraction": 0.15, "image_size": 32}
        cls.data = MNISTData(cls.config)
        cls.initial_audit = cls.data.audit()

    def test_exact_supplied_offline_archive_hashes(self) -> None:
        self.assertEqual(self.initial_audit["sha256"], DATA_HASHES)
        self.assertFalse(self.initial_audit["test_loaded"])

    def test_fit_val_cover_train_without_overlap(self) -> None:
        audit = self.initial_audit
        self.assertEqual(audit["fit_val_overlap"], 0)
        self.assertEqual(audit["fit_count"] + audit["val_count"], 23156)
        self.assertGreater(audit["fit_count"], audit["val_count"])
        fit = self.data.partition("fit", [1, 7, 9], limit=16)
        val = self.data.partition("val", [1, 7, 9], purpose="selection", limit=16)
        self.assertFalse(set(fit.original_indices.tolist()) & set(val.original_indices.tolist()))
        self.assertEqual(tuple(fit.pixels.shape), (16, 1, 32, 32))
        self.assertEqual(fit.pixels.dtype, torch.float32)
        self.assertTrue(bool(((fit.pixels >= 0) & (fit.pixels <= 1)).all()))

    def test_repeated_split_and_subset_are_reproducible(self) -> None:
        again = MNISTData(self.config)
        for partition, purpose in (("fit", "training"), ("val", "selection")):
            first = self.data.partition(partition, [7], purpose=purpose, limit=8)
            second = again.partition(partition, [7], purpose=purpose, limit=8)
            self.assertEqual(first.fingerprint, second.fingerprint)
            self.assertTrue(torch.equal(first.original_indices, second.original_indices))
            self.assertTrue(torch.equal(first.pixels, second.pixels))

    def test_test_cannot_feed_fitting_calibration_or_selection(self) -> None:
        for purpose in ("training", "calibration", "selection"):
            with self.subTest(purpose=purpose), self.assertRaises(ValueError):
                self.data.partition("test", [7], purpose=purpose, limit=4)
        with self.assertRaises(ValueError):
            self.data.partition("val", [7], purpose="training", limit=4)

    def test_test_is_available_for_evaluation_only(self) -> None:
        subset = self.data.partition("test", [7], purpose="evaluation", limit=4)
        self.assertEqual(subset.name, "test")
        self.assertEqual(len(subset), 4)
        self.assertTrue(bool((subset.labels == 7).all()))

    def test_balanced_target_stays_balanced_under_a_limit(self) -> None:
        subset = self.data.partition("fit", [7, 9], balanced=True, limit=17)
        # A limit is an upper bound; an odd cap must not introduce imbalance.
        self.assertLessEqual(len(subset), 17)
        self.assertEqual(int((subset.labels == 7).sum()), int((subset.labels == 9).sum()))
        with self.assertRaises(ValueError):
            self.data.partition("fit", [7, 9], balanced=True, limit=1)

    def test_fixed_pixel_transform_round_trip_and_decode_only_clipping(self) -> None:
        pixels = torch.linspace(0, 1, 21).reshape(1, 1, 3, 7)
        self.assertTrue(torch.allclose(state_to_pixels(pixels_to_state(pixels)), pixels, atol=1e-7))
        state = torch.tensor([-2., 0., 2.]).reshape(1, 1, 1, 3)
        before = state.clone()
        result = state_to_pixels(state)
        self.assertTrue(torch.equal(state, before))
        self.assertTrue(torch.equal(result.flatten(), torch.tensor([0., .5, 1.])))


class ConstantSeven(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        initial = torch.zeros(10)
        initial[7] = 4.
        self.bias = torch.nn.Parameter(initial)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.bias[None].expand(len(pixels), -1)


class RewardAndAttributeTests(unittest.TestCase):
    def test_hard_reward_and_oracle_attribute_share_exact_threshold(self) -> None:
        pixels = torch.tensor([.49, .51]).reshape(2, 1, 1, 1).expand(2, 1, 8, 8).clone()
        spec = {"target_classes": [7], "attribute": {"kind": "ink", "threshold": .5}}
        model = ConstantSeven()
        reward = FrozenReward(model, spec)
        pixels.requires_grad_(True)
        result = reward(pixels)
        self.assertEqual(result.shape, (2,))
        self.assertTrue(torch.equal(result, torch.tensor([0., 1.])))
        self.assertTrue(torch.equal(result.bool(), attribute_mask(pixels, spec)))
        self.assertFalse(result.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        smooth = reward.smooth(pixels)
        gradient = torch.autograd.grad(smooth.sum(), pixels)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_mean_ink_is_intensity_mass(self) -> None:
        pixels = torch.zeros(2, 1, 8, 8)
        pixels[0, 0, :4] = 1
        pixels[1] = .25
        self.assertTrue(torch.allclose(attribute_value(pixels, "ink"), torch.tensor([.5, .25])))

    def test_slant_sign_follows_declared_image_coordinates(self) -> None:
        left_top = torch.eye(9).reshape(1, 1, 9, 9)
        right_top = left_top.flip(-1)
        self.assertLess(float(attribute_value(left_top, "slant")[0]), 0)
        self.assertGreater(float(attribute_value(right_top, "slant")[0]), 0)
        vertical = torch.zeros(1, 1, 9, 9)
        vertical[:, :, :, 4] = 1.
        self.assertAlmostEqual(float(attribute_value(vertical, "slant")[0]), 0.)
        blank = torch.zeros_like(vertical)
        self.assertTrue(bool(torch.isfinite(attribute_value(blank, "slant")).all()))
        self.assertEqual(float(attribute_value(blank, "slant")[0]), 0.)

    def test_reward_rejects_bad_shapes_nonfinite_pixels_and_logits(self) -> None:
        spec = {"target_classes": [7], "attribute": {"kind": "none"}}
        reward = FrozenReward(ConstantSeven(), spec)
        with self.assertRaises(ValueError):
            reward(torch.zeros(3, 8, 8))
        with self.assertRaises(ValueError):
            reward(torch.zeros(3, 2, 8, 8))
        with self.assertRaises(FloatingPointError):
            reward(torch.full((2, 1, 8, 8), float("nan")))
        with torch.no_grad():
            reward.model.bias.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            reward(torch.zeros(2, 1, 8, 8))

    def test_argmax_configuration_has_no_unused_confidence_threshold(self) -> None:
        cfg = json.loads((ROOT / "configs" / "task_7_thick.json").read_text())
        self.assertNotIn("class_confidence", cfg["reward"])
        invalid = copy.deepcopy(cfg)
        invalid["reward"]["class_confidence"] = .8
        with self.assertRaises(ValueError):
            validate_config(invalid)


class MetricTests(unittest.TestCase):
    @staticmethod
    def stats() -> dict:
        return {"mean": torch.zeros(1), "std": torch.ones(1), "projections": torch.ones(1, 1)}

    def test_sw1_is_exact_for_unequal_empirical_sample_counts(self) -> None:
        # Exact inverse-CDF integral: 2*(1/2-1/3)+1*(2/3-1/2)=1/2.
        # Interpolated quantile order statistics would incorrectly yield 1/6.
        features = torch.tensor([[0.], [3.]])
        reference = torch.tensor([[0.], [2.], [3.]])
        self.assertAlmostEqual(feature_sw1(features, reference, self.stats()), .5, places=12)
        self.assertAlmostEqual(feature_sw1(reference, features, self.stats()), .5, places=12)

    def test_sw1_zero_shift_and_fixed_scale(self) -> None:
        features = torch.tensor([[0.], [1.], [4.]])
        self.assertEqual(feature_sw1(features, features, self.stats()), 0.)
        self.assertAlmostEqual(feature_sw1(features, features + 2, self.stats()), 2.)
        stats = self.stats()
        stats["std"] *= 2
        self.assertAlmostEqual(feature_sw1(features, features + 2, stats), 1.)

    def test_sw1_rejects_empty_nonfinite_and_zero_scale(self) -> None:
        good = torch.zeros(2, 1)
        for bad in (torch.empty(0, 1), torch.full((2, 1), float("nan"))):
            with self.subTest(shape=tuple(bad.shape)), self.assertRaises(ValueError):
                feature_sw1(bad, good, self.stats())
        stats = self.stats()
        stats["std"].zero_()
        with self.assertRaises(ValueError):
            feature_sw1(good, good, stats)

    def test_query_auc_includes_baseline_and_has_the_right_units(self) -> None:
        trace = [{"queries": 0, "success": .0}, {"queries": 10, "success": .2},
                 {"queries": 20, "success": .6}]
        self.assertAlmostEqual(normalized_auc(trace, "queries", "success"), .25)

    def test_zero_query_oracle_auc_is_undefined(self) -> None:
        trace = [{"queries": 0, "success": .1}, {"queries": 0, "success": .9}]
        self.assertIsNone(normalized_auc(trace, "queries", "success"))
        self.assertIsNone(normalized_auc(trace[:1], "queries", "success"))

    def test_auc_never_silently_drops_bad_or_unordered_points(self) -> None:
        for trace in ([{"x": 1, "y": .1}, {"x": 0, "y": .2}],
                      [{"x": 0, "y": .1}, {"x": 1, "y": float("nan")}],
                      [{"x": 0, "y": .1}, {"x": float("inf"), "y": .2}]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                normalized_auc(trace, "x", "y")

    def test_group_diagnostics_expose_source_heterogeneity(self) -> None:
        rewards = torch.stack((torch.zeros(8), torch.ones(8)))
        diagnostic = group_diagnostics(rewards)
        self.assertEqual(diagnostic["success_rate"], .5)
        self.assertEqual(diagnostic["mixed_fraction"], 0.)
        self.assertEqual(diagnostic["all_fail_fraction"], .5)
        self.assertEqual(diagnostic["all_success_fraction"], .5)
        self.assertGreater(diagnostic["iid_marginal_mixed_heuristic"], .9)

    def test_group_diagnostics_accept_only_nonempty_binary_groups(self) -> None:
        for bad in (torch.ones(2, 1), torch.empty(0, 8), torch.full((2, 8), .5),
                    torch.full((2, 8), float("nan"))):
            with self.subTest(shape=tuple(bad.shape)), self.assertRaises(ValueError):
                group_diagnostics(bad)


if __name__ == "__main__":
    unittest.main()
