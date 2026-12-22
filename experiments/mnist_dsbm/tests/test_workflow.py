"""Workflow plumbing tests with an explicitly mocked quality-admitted context.

No MNIST quality claims or production research artifacts are manufactured:
synthetic fixture outputs live only in TemporaryDirectory. Real quality
admission is tested separately and never weakened in workflow.py.
"""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from bridge_mnist import workflow as w
from bridge_mnist.config import load_config
from bridge_mnist.data import Partition
from bridge_mnist.dsbm import LoadedDSBM
from bridge_mnist.evaluators import FrozenEvaluators
from bridge_mnist.io import json_hash, read_json, write_json
from bridge_mnist.rewards import FrozenReward
from bridge_mnist.rl import Finetuner


ROOT = Path(__file__).resolve().parents[1]


class Reference(nn.Module):
    def __init__(self):
        super().__init__()
        self.rate = nn.Parameter(torch.tensor(.02))
    def forward(self, x, t):
        return self.rate*x


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        bias = torch.full((10,), -5.)
        bias[7] = 5.
        self.bias = nn.Parameter(bias)
    def forward(self, x):
        return self.bias[None].expand(len(x), -1) + x.flatten(1).mean(1)[:, None]*0
    def features(self, x):
        f = x.flatten(1)
        return torch.stack((f.mean(1), f.std(1), f.min(1).values, f.max(1).values), 1)


class FixtureData:
    fingerprint = "synthetic-workflow-fixture"
    def __init__(self):
        self.requests = []
    def partition(self, name, classes=None, *, purpose="training", balanced=False, limit=None):
        classes = list(range(10)) if classes is None else list(classes)
        self.requests.append((name, tuple(classes), purpose))
        if name == "test" and purpose != "evaluation":
            raise ValueError("TEST fixture is evaluation only")
        labels = torch.tensor([c for c in classes for _ in range(8)])
        generator = torch.Generator().manual_seed({"fit": 1, "val": 2, "test": 3}[name])
        pixels = torch.rand(len(labels), 1, 8, 8, generator=generator)*.2 + .3
        ids = torch.arange(len(labels)) + {"fit": 0, "val": 100, "test": 200}[name]
        if limit is not None:
            pixels, labels, ids = pixels[:limit], labels[:limit], ids[:limit]
        return Partition(pixels, labels, ids, name, json_hash({"partition": name, "classes": classes, "ids": ids.tolist()}))
    def audit(self):
        return {"test_loaded": any(name == "test" for name, _, _ in self.requests)}


def fixture(cfg):
    data = FixtureData()
    metadata = {"normalization": "2*pixels-1", "source_classes": [1], "target_classes": [7],
                "training_partition": "fit", "data_hash": data.fingerprint}
    bridge = LoadedDSBM(Reference(), Reference(), {"steps": 2, "sigma": .4, "seed": 1601}, metadata, {})
    stats = {"mean": torch.zeros(4), "std": torch.ones(4), "projections": torch.eye(4)}
    evaluators = FrozenEvaluators(Classifier().requires_grad_(False), Classifier().requires_grad_(False), stats, {}, "fixture-evaluators")
    ctx = w.Context(cfg, data, bridge, evaluators, torch.device("cpu"), w._base_fingerprint(bridge))
    spec = {"format": "bridge_mnist_task_v1", "partition": "val", "test_only": False,
            **ctx.bindings, "target_classes": [7], "attribute": {"kind": "none", "threshold_mode": "none"}}
    quality = {"fixture": "mock admission, not a measured base-quality record"}
    task = {"spec": spec, "task_hash": json_hash(spec), "test_only": False,
            "quality_hash": json_hash(quality), "calibration_classifier_evaluations": 8, "diagnostic_reward_queries": 8}
    return ctx, quality, task


def rl_config():
    cfg = load_config(ROOT / "configs/finetune_grpo_loo.json")
    cfg["rl"].update(steps=2, groups=1, group_size=8, batches=2, epochs=2, time_samples=2, eval_every=1)
    cfg["controller"]["width"] = 2
    cfg["evaluation"] = {"samples": 4, "batch_size": 4, "partition": "test"}
    return cfg


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_existing_directory_refuses_different_config_before_overwrite(self):
        cfg = rl_config()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            w._directory(path, cfg)
            original = (path/"config.json").read_bytes()
            changed = copy.deepcopy(cfg)
            changed["rl"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "different configuration"):
                w._directory(path, changed)
            self.assertEqual((path/"config.json").read_bytes(), original)
            self.assertEqual(w._directory(path, copy.deepcopy(cfg)), path)

    def test_failure_preserves_previous_complete_summary(self):
        cfg = rl_config()
        with tempfile.TemporaryDirectory() as temporary:
            path = w._directory(temporary, cfg)
            previous = {"status": "complete", "method": "fixture", "final_metrics": {"reward": .5}}
            write_json(path/"summary.json", previous)
            w._failure(path, RuntimeError("bounded failure"), config=cfg, stage="finetune")
            current = read_json(path/"status.json")
            self.assertEqual(current["status"], "failed")
            self.assertEqual(read_json(path/"summary.json"), previous)
            self.assertEqual(read_json(path/current["previous_summary_snapshot"]), previous)
            self.assertEqual(len(read_json(path/"failure_history.json")["failures"]), 1)

    def test_base_binding_includes_both_models_and_solver(self):
        ctx, _, _ = fixture(rl_config())
        original = w._base_fingerprint(ctx.bridge)
        ctx.bridge.config["steps"] = 3
        self.assertNotEqual(original, w._base_fingerprint(ctx.bridge))
        ctx.bridge.config["steps"] = 2
        with torch.no_grad():
            ctx.bridge.backward_model.rate.add_(.1)
        self.assertNotEqual(original, w._base_fingerprint(ctx.bridge))

    def test_solver_mismatch_and_test_only_checkpoint_fail_closed(self):
        ctx, _, _ = fixture(rl_config())
        with self.assertRaisesRegex(ValueError, "steps/sigma"):
            w._match_solver(ctx, {"steps": 3, "sigma": .4})
        with self.assertRaisesRegex(ValueError, "test_only"):
            w._verify_resume({"format": "bridge_mnist_controller_v1", "test_only": True}, {})

    def test_cached_reference_avoids_repeat_queries_and_rejects_rebinding(self):
        ctx, _, task = fixture(rl_config())
        reward = FrozenReward(ctx.evaluators.reward, task["spec"])
        first, cache, queries = w._filtered_pool(ctx, task["spec"], "val", reward)
        second, _, again = w._filtered_pool(ctx, task["spec"], "val", reward, cache=cache)
        self.assertEqual(queries, 8)
        self.assertEqual(again, 0)
        torch.testing.assert_close(first.pixels, second.pixels)
        bad = {**cache, "parent_fingerprint": "changed"}
        with self.assertRaisesRegex(ValueError, "provenance"):
            w._filtered_pool(ctx, task["spec"], "val", reward, cache=bad)

    def test_finetune_val_only_counts_resume_and_final_test_evaluation(self):
        cfg = rl_config()
        ctx, quality, task = fixture(cfg)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_json(directory/"task.json", task)
            with patch.object(w, "_context", return_value=ctx), patch.object(w, "_admit", return_value=quality):
                result = w.finetune(cfg, "unused", "unused", directory/"task.json", "unused", directory/"run")
                self.assertEqual(result["counters"]["training_reward_queries"], 16)
                self.assertEqual(result["counters"]["optimizer_updates"], 4)
                self.assertEqual(result["counters"]["evaluation_reward_queries"], 12)
                self.assertFalse(result["data_audit"]["test_loaded"])
                self.assertNotIn(("fit", (7,), "training"), ctx.data.requests)
                self.assertEqual({row["partition"] for row in result["trace"]}, {"val"})
                again = w.finetune(cfg, "unused", "unused", directory/"task.json", "unused", directory/"resumed",
                                   resume=directory/"run/controller.pt")
                self.assertEqual(result["setup_counters"], again["setup_counters"])
                self.assertEqual(again["counters"]["training_reward_queries"], 16)
                evaluation_cfg = copy.deepcopy(cfg)
                evaluation_cfg["rl"]["seed"] += 100
                final = w.evaluate(evaluation_cfg, "unused", "unused", directory/"task.json", directory/"run/controller.pt",
                                   directory/"test", partition="test")
                self.assertEqual(final["optimizer_updates"], 0)
                self.assertEqual(final["evaluation_reward_queries"], 4)
                self.assertEqual(final["seed"], cfg["rl"]["seed"])
                self.assertEqual(final["training_config"], cfg)
                self.assertEqual(final["training_counters"]["training_reward_queries"], 16)
                self.assertTrue(final["data_audit"]["test_loaded"])
                self.assertEqual(len(read_json(directory/"test/outcomes.json")["hard_reward"]), 4)

    def test_oracle_has_fit_targets_and_no_query_auc(self):
        cfg = load_config(ROOT / "configs/oracle_matching.json")
        cfg["oracle"].update(steps=2, batch_size=4, epochs=2)
        cfg.update(batches=1, eval_every=1)
        cfg["controller"]["width"] = 2
        cfg["evaluation"] = {"samples": 4, "batch_size": 4}
        ctx, quality, task = fixture(cfg)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_json(path/"task.json", task)
            with patch.object(w, "_context", return_value=ctx), patch.object(w, "_admit", return_value=quality):
                result = w.oracle(cfg, "unused", "unused", path/"task.json", "unused", path/"run")
                resumed = w.oracle(cfg, "unused", "unused", path/"task.json", "unused", path/"resumed",
                                   resume=path/"run/controller.pt")
            self.assertEqual(result["setup_counters"], resumed["setup_counters"])
            self.assertEqual(result["counters"]["optimizer_updates"], resumed["counters"]["optimizer_updates"])
            self.assertEqual(result["counters"]["training_reward_queries"], 0)
            self.assertEqual(result["counters"]["target_sample_exposures"], 4)
            self.assertEqual(result["counters"]["optimizer_updates"], 2)
            self.assertEqual(result["setup_counters"]["oracle_target_filter_reward_queries"], 8)
            self.assertIsNone(result["auc"]["training_reward_queries"]["reward"])
            self.assertIsNone(result["auc"]["all_reward_model_evaluations"]["reward"])
            self.assertIn(("fit", (7,), "training"), ctx.data.requests)
            self.assertFalse(result["data_audit"]["test_loaded"])

    def test_calibration_uses_generated_val_and_fresh_group_diagnostic(self):
        cfg = load_config(ROOT / "configs/task_7_rare.json")
        cfg["calibration"].update(samples=8, groups=2, group_size=4, min_accepted=2)
        ctx, quality, _ = fixture(cfg)
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(w, "_context", return_value=ctx), patch.object(w, "_admit", return_value=quality):
                result = w.calibrate_task(cfg, "unused", "unused", "unused", temporary)
            self.assertIn("threshold", result["spec"]["attribute"])
            self.assertEqual(result["calibration_classifier_evaluations"], 8)
            self.assertEqual(result["diagnostic_reward_queries"], 8)
            self.assertEqual(result["diagnostics"]["groups"], 2)
            self.assertEqual(result["spec"]["real_target_samples_used_in_calibration"], 0)
            self.assertTrue(all(name == "val" for name, _, _ in ctx.data.requests))

    def test_actual_quality_gate_prevents_optimizer_and_records_failure(self):
        cfg = rl_config()
        ctx, _, task = fixture(cfg)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_json(path/"task.json", task)
            write_json(path/"quality.json", {"passed": False, "partition": "val", "test_only": False})
            with patch.object(w, "_context", return_value=ctx):
                with self.assertRaisesRegex(ValueError, "quality gate did not pass"):
                    w.finetune(cfg, "unused", "unused", path/"task.json", path/"quality.json", path/"run")
            self.assertFalse((path/"run/controller.pt").exists())
            status = read_json(path/"run/status.json")
            self.assertEqual(status["status"], "failed")
            self.assertFalse(status["outlier_dropped"])

    def test_failure_retained_and_resume_continues_last_complete_batch(self):
        cfg = rl_config()
        ctx, quality, task = fixture(cfg)
        original = Finetuner.train_batch
        def interrupted(trainer, source, index=None):
            if index == 2:
                raise RuntimeError("deliberate bounded interruption")
            return original(trainer, source, index)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_json(path/"task.json", task)
            with patch.object(w, "_context", return_value=ctx), patch.object(w, "_admit", return_value=quality):
                with patch.object(Finetuner, "train_batch", interrupted):
                    with self.assertRaisesRegex(RuntimeError, "bounded interruption"):
                        w.finetune(cfg, "unused", "unused", path/"task.json", "unused", path/"run")
                result = w.finetune(cfg, "unused", "unused", path/"task.json", "unused", path/"run",
                                    resume=path/"run/controller.pt")
            self.assertEqual(result["counters"]["training_reward_queries"], 16)
            self.assertEqual(result["counters"]["optimizer_updates"], 4)
            self.assertEqual(len(result["trace"]), 3)
            self.assertEqual(len(read_json(path/"run/failure_history.json")["failures"]), 1)

    def test_pretrain_wrapper_sets_fit_metadata_and_test_marker_on_resume(self):
        cfg = load_config(ROOT / "configs/pretrain_1to7.json")
        cfg["data"]["image_size"] = 8
        cfg["dsbm"].update(steps=2, cycles=1, updates_per_projection=1, first_projection_updates=1,
                            batch_size=2, cache_size=4, cache_refresh_updates=0, rollout_batch_size=2)
        cfg["dsbm"]["model"].update(base_channels=4, time_dim=8)
        data = FixtureData()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            with patch.object(w, "MNISTData", return_value=data):
                first = w.pretrain(cfg, path/"first", test_only=True, max_projections=1)
                result = w.pretrain(cfg, path/"second", resume=path/"first/checkpoint.pt", test_only=True)
            self.assertEqual(first["status"], "partial")
            self.assertEqual(result["completed_projections"], 2)
            self.assertEqual(result["metadata"]["training_partition"], "fit")
            self.assertTrue(result["test_only"])
            self.assertEqual(result["metadata"]["normalization"], "2*pixels-1")
            self.assertFalse(result["data_audit"]["test_loaded"])

    def test_quality_measurements_fail_on_poor_fixture_and_never_use_test(self):
        cfg = load_config(ROOT / "configs/pretrain_1to7.json")
        cfg["quality_evaluation"] = {"samples": 4, "reference_samples": 4, "classifier_samples": 20, "batch_size": 4}
        cfg["quality"]["min_samples"] = 4
        ctx, _, _ = fixture(cfg)
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(w, "_context", return_value=ctx):
                result = w.validate_base(cfg, "unused", "unused", temporary, test_only=True)
            self.assertFalse(result["passed"])
            self.assertTrue(result["test_only"])
            self.assertFalse(result["data_audit"]["test_loaded"])
            self.assertEqual(set(result["metrics"]), {"forward", "backward", "evaluator"})
            self.assertTrue((Path(temporary)/"translations_forward.png").exists())
            self.assertTrue((Path(temporary)/"translations_backward.png").exists())


if __name__ == "__main__":
    unittest.main()
