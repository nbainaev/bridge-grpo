"""Pure protocol/guard tests. No model fitting or research runs are launched."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from bridge_mnist.io import require_research_artifact
from bridge_mnist.validation import assert_quality_manifest, quality_gate


def good_thresholds() -> dict:
    return {
        "min_samples": 128,
        "min_class_accuracy": 0.90,
        "max_class_gap": 0.05,
        "max_sw1_ratio": 3.0,
        "max_sw1_floor": 0.05,
        "max_clip_mae": 0.02,
        "max_class_mass_tv": 0.10,
        "min_evaluator_accuracy": 0.95,
    }


def good_metrics() -> dict:
    direction = {
        "samples": 256,
        "class_accuracy": 0.96,
        "real_class_accuracy": 0.98,
        "sw1": 0.03,
        "real_real_sw1": 0.02,
        "clip_mae": 0.005,
        "finite_fraction": 1.0,
        "class_mass_tv": 0.02,
    }
    return {
        "forward": copy.deepcopy(direction),
        "backward": copy.deepcopy(direction),
        "evaluator": {
            "samples": 512,
            "accuracy": 0.98,
            "per_class_accuracy": {"1": 0.99, "7": 0.97, "9": 0.98},
        },
    }


def good_manifest() -> dict:
    return {
        "partition": "val",
        "test_only": False,
        "base_hash": "base_fixture",
        "evaluator_hash": "evaluator_fixture",
        "data_hash": "data_fixture",
        "passed": True,
        "status": "passed",
        "reasons": [],
        "metrics": good_metrics(),
        "thresholds": good_thresholds(),
    }


class QualityGateTests(unittest.TestCase):
    def assert_rejected(self, metrics: dict, thresholds: dict | None = None) -> None:
        """Validation may reject malformed records or return a failed gate."""
        try:
            result = quality_gate(metrics, thresholds or good_thresholds())
        except (ValueError, KeyError, TypeError):
            return
        self.assertIs(result["passed"], False, result)

    def test_synthetic_good_metrics_pass_pure_logic(self) -> None:
        result = quality_gate(good_metrics(), good_thresholds())
        self.assertIs(result["passed"], True)
        # This is a gate logic fixture, not a measured model-quality claim.

    def test_both_directions_are_required(self) -> None:
        for direction in ("forward", "backward"):
            metrics = good_metrics()
            metrics.pop(direction)
            with self.subTest(direction=direction):
                self.assert_rejected(metrics)

    def test_each_direction_must_meet_each_gate(self) -> None:
        violations = {
            "samples": 127,
            "class_accuracy": 0.89,
            "sw1": 0.061,
            "clip_mae": 0.021,
            "finite_fraction": 0.999,
            "class_mass_tv": 0.101,
        }
        for direction in ("forward", "backward"):
            for key, value in violations.items():
                metrics = good_metrics()
                metrics[direction][key] = value
                with self.subTest(direction=direction, key=key):
                    self.assert_rejected(metrics)

    def test_relative_class_gap_cannot_be_hidden_by_absolute_accuracy(self) -> None:
        metrics = good_metrics()
        metrics["forward"].update(class_accuracy=0.93, real_class_accuracy=1.0)
        self.assert_rejected(metrics)

    def test_nonfinite_metrics_fail_closed(self) -> None:
        keys = ("class_accuracy", "real_class_accuracy", "sw1",
                "real_real_sw1", "clip_mae", "finite_fraction", "class_mass_tv")
        for direction in ("forward", "backward"):
            for key in keys:
                for bad in (float("nan"), float("inf"), -float("inf")):
                    metrics = good_metrics()
                    metrics[direction][key] = bad
                    with self.subTest(direction=direction, key=key, bad=bad):
                        self.assert_rejected(metrics)

    def test_missing_metric_does_not_get_a_favorable_default(self) -> None:
        for key in good_metrics()["forward"]:
            metrics = good_metrics()
            metrics["forward"].pop(key)
            with self.subTest(key=key):
                self.assert_rejected(metrics)

    def test_evaluator_quality_is_required(self) -> None:
        metrics = good_metrics()
        metrics["evaluator"]["accuracy"] = 0.90
        self.assert_rejected(metrics)
        metrics = good_metrics()
        metrics["evaluator"]["accuracy"] = float("nan")
        self.assert_rejected(metrics)
        metrics = good_metrics()
        metrics.pop("evaluator")
        self.assert_rejected(metrics)

    def test_sparse_evaluator_record_is_not_enough(self) -> None:
        metrics = good_metrics()
        metrics["evaluator"]["samples"] = 2
        self.assert_rejected(metrics)

    def test_bad_evaluator_class_cannot_hide_behind_its_average(self) -> None:
        metrics = good_metrics()
        metrics["evaluator"]["per_class_accuracy"]["7"] = 0.60
        self.assert_rejected(metrics)

    def test_malformed_threshold_is_not_silently_disabled(self) -> None:
        thresholds = good_thresholds()
        thresholds["max_sw1_ratio"] = float("nan")
        with self.assertRaises(ValueError):
            quality_gate(good_metrics(), thresholds)


class QualityManifestTests(unittest.TestCase):
    def assert_valid(self, manifest: dict) -> None:
        assert_quality_manifest(manifest, "base_fixture", "evaluator_fixture", "data_fixture")

    def test_valid_val_manifest_accepts(self) -> None:
        self.assert_valid(good_manifest())

    def test_no_test_or_fit_quality_selection(self) -> None:
        for partition in ("test", "fit", "train", "", None):
            manifest = good_manifest()
            manifest["partition"] = partition
            with self.subTest(partition=partition):
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    self.assert_valid(manifest)

    def test_test_only_and_failed_quality_are_rejected(self) -> None:
        for key, value in (("test_only", True), ("passed", False)):
            manifest = good_manifest()
            manifest[key] = value
            with self.subTest(key=key):
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    self.assert_valid(manifest)

    def test_quality_record_is_bound_to_all_three_artifacts(self) -> None:
        for key in ("base_hash", "evaluator_hash", "data_hash"):
            manifest = good_manifest()
            manifest[key] = "different_artifact"
            with self.subTest(key=key):
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    self.assert_valid(manifest)

    def test_missing_status_and_provenance_fields_fail_closed(self) -> None:
        for key in ("partition", "test_only", "passed", "base_hash", "evaluator_hash", "data_hash"):
            manifest = good_manifest()
            manifest.pop(key)
            with self.subTest(key=key):
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    self.assert_valid(manifest)

    def test_passed_flag_is_recomputed_from_actual_metrics(self) -> None:
        manifest = good_manifest()
        manifest["metrics"]["backward"]["class_accuracy"] = 0.20
        with self.assertRaises(ValueError):
            self.assert_valid(manifest)

    def test_missing_metrics_cannot_pass_with_an_affirmative_flag(self) -> None:
        manifest = good_manifest()
        manifest.pop("metrics")
        with self.assertRaises(ValueError):
            self.assert_valid(manifest)


class ResearchArtifactTests(unittest.TestCase):
    def test_explicit_research_marker_accepts(self) -> None:
        require_research_artifact({"test_only": False, "metadata": {"test_only": False}}, "fixture")

    def test_top_level_test_only_is_rejected(self) -> None:
        with self.assertRaises((ValueError, KeyError, TypeError)):
            require_research_artifact({"test_only": True}, "fixture")

    def test_nested_test_marker_cannot_be_overridden_by_top_level_false(self) -> None:
        with self.assertRaises((ValueError, KeyError, TypeError)):
            require_research_artifact({"test_only": False, "metadata": {"test_only": True}}, "fixture")

    def test_missing_marker_is_not_an_affirmative_research_artifact(self) -> None:
        with self.assertRaises((ValueError, KeyError, TypeError)):
            require_research_artifact({}, "fixture")


class FrozenTaskContractTests(unittest.TestCase):
    """Use a constant toy evaluator; no classifier training is performed."""

    @staticmethod
    def fixtures():
        import torch

        class AlwaysSeven(torch.nn.Module):
            def forward(self, pixels):
                logits = pixels.new_zeros((len(pixels), 10))
                logits[:, 7] = 4.0
                return logits

        pixels = torch.arange(10, dtype=torch.float32).reshape(10, 1, 1, 1).expand(10, 1, 4, 4) / 10
        config = {
            "name": "test_only_calibration", "target_classes": [7],
            "calibration_partition": "val",
            "attribute": {"kind": "ink", "threshold_mode": "base_quantile", "quantile": 0.8},
            "calibration": {"min_accepted": 2},
        }
        return torch, AlwaysSeven(), pixels, config

    def test_quantile_mode_matches_the_shipped_config_enum(self) -> None:
        from bridge_mnist.rewards import freeze_task_spec

        torch, model, pixels, config = self.fixtures()
        spec = freeze_task_spec(config, pixels, model, base_hash="base_fixture",
                                evaluator_hash="evaluator_fixture", data_hash="data_fixture",
                                test_only=True)
        expected = float(torch.quantile(pixels.flatten(1).mean(1), 0.8))
        self.assertAlmostEqual(spec["attribute"]["threshold"], expected)
        self.assertEqual(spec["real_target_samples_used_in_calibration"], 0)
        self.assertEqual(spec["partition"], "val")
        self.assertTrue(spec["test_only"])

    def test_hard_score_is_binary_and_detached_while_proxy_is_explicit(self) -> None:
        from bridge_mnist.rewards import FrozenReward

        torch, model, pixels, _ = self.fixtures()
        pixels = pixels.clone().requires_grad_(True)
        spec = {"target_classes": [7], "attribute": {"kind": "ink", "threshold": 0.55}}
        reward = FrozenReward(model, spec)
        hard = reward(pixels)
        self.assertFalse(hard.requires_grad)
        self.assertTrue(bool(((hard == 0) | (hard == 1)).all()))
        self.assertEqual(int(hard.sum()), 4)
        smooth = reward.smooth(pixels)
        self.assertTrue(smooth.requires_grad)
        grad = torch.autograd.grad(smooth.sum(), pixels)[0]
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertGreater(float(grad.abs().sum()), 0)

    def test_task_calibration_rejects_test_partition(self) -> None:
        from bridge_mnist.rewards import freeze_task_spec

        _, model, pixels, config = self.fixtures()
        config["calibration_partition"] = "test"
        with self.assertRaises(ValueError):
            freeze_task_spec(config, pixels, model, base_hash="base_fixture",
                             evaluator_hash="evaluator_fixture", data_hash="data_fixture")


class ShippedConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.paths = sorted((cls.root / "configs").rglob("*.json"))

    def test_shipped_json_configs_validate_without_execution(self) -> None:
        from bridge_mnist.config import validate_config

        self.assertTrue(self.paths, "expected shipped JSON experiment configurations")
        kinds = set()
        for path in self.paths:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(config=str(path.relative_to(self.root))):
                validate_config(cfg)
            kinds.add(cfg.get("kind"))
        self.assertTrue({"pretrain", "task", "finetune", "oracle"}.issubset(kinds), kinds)

    def test_unknown_config_kind_fails(self) -> None:
        from bridge_mnist.config import validate_config

        with self.assertRaises((ValueError, KeyError, TypeError)):
            validate_config({"kind": "silent_typo"})

    def test_no_pretrained_sbflow_artifact_is_a_config_dependency(self) -> None:
        forbidden = ("sbflow", "sb_flow", "weights1", "scaler.pkl", "sbf_adapter")
        for path in self.paths:
            value = path.read_text(encoding="utf-8").lower()
            with self.subTest(config=str(path.relative_to(self.root))):
                self.assertFalse(any(token in value for token in forbidden))


if __name__ == "__main__":
    unittest.main()
