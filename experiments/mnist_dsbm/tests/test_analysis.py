"""Scalar, test_only fixtures for future aggregation. No research jobs run."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from bridge_mnist.analysis import summarize_runs


def fixture(method="grpo_loo", seed=1, score=.4, *, base="base_a", threshold=.5,
            queries=100, updates=4, seconds=10, lr=.001, sw1=.2) -> dict:
    task = {"name": "synthetic_ink_task", "target_classes": [7],
            "attribute": {"kind": "ink", "threshold": threshold}, "base_hash": base,
            "test_only": True}
    digest = hashlib.sha256(json.dumps(task, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    metrics = {"samples": 16, "reward": score, "independent_success": score-.01,
               "class_accuracy": .96, "sw1": sw1, "path_kl": .2}
    trace = []
    for batch, q, u, t, reward in ((0, 0, 0, 0, .1), (1, queries, updates, seconds, score)):
        row_metrics = {**metrics, "reward": reward, "independent_success": reward-.01}
        trace.append({"batch": batch, "partition": "val", "training_reward_queries": q,
                      "all_reward_queries": q+16*(batch+1), "optimizer_updates": u,
                      "training_seconds": t, "wall_seconds": t, "reward": reward,
                      "independent_success": reward-.01, "metrics": row_metrics})
    auc = {axis: {"reward": (.1+score)/2, "independent_success": (.1+score)/2-.01}
           for axis in ("training_reward_queries", "optimizer_updates", "training_seconds", "wall_seconds")}
    return {"status": "complete", "method": method, "seed": seed, "base_seed": 1601,
            "base_hash": base, "task_hash": digest, "task_spec": task,
            "data_hash": "fixture_data", "evaluator_hash": "fixture_evaluator", "test_only": True,
            "config": {"kind": "finetune", "test_only": True,
                       "rl": {"method": method, "seed": seed, "lr": lr},
                       "reward_access": "binary_terminal_only"},
            "counters": {"training_reward_queries": queries, "optimizer_updates": updates},
            "setup_counters": {}, "trace": trace, "auc": auc,
            "final_metrics": metrics, "selection_partition": "val"}


class AnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.serial = 0

    def save(self, payload: dict, filename="summary.json") -> str:
        directory = self.root / f"run_{self.serial}"
        self.serial += 1
        directory.mkdir()
        path = directory / filename
        path.write_text(json.dumps(payload))
        return str(path)

    def analyze(self, paths: list[str]) -> dict:
        return summarize_runs(paths, str(self.root / "analysis"))

    def test_conditional_mean_sample_sd_and_finite_outlier_retention(self) -> None:
        paths = [self.save(fixture(seed=i+1, score=score, sw1=distance))
                 for i, (score, distance) in enumerate(((.2, .1), (.4, .2), (.6, 100.)))]
        result = self.analyze(paths)
        cohort = result["strata"][0]["methods"][0]
        stats = cohort["metrics"]["final.reward"]
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["mean"], .4)
        self.assertAlmostEqual(stats["sample_sd"], .2)
        self.assertEqual(cohort["metrics"]["final.sw1"]["max"], 100.)
        self.assertAlmostEqual(cohort["metrics"]["final.sw1"]["mean"], 100.3/3)
        self.assertTrue(all(not case["outlier_dropped"] for case in result["runs"]))
        self.assertIsNone(result["cross_base_statistics"])
        self.assertIsNone(result["confidence_intervals"])
        self.assertTrue(result["test_only"])

    def test_single_seed_sd_is_undefined(self) -> None:
        result = self.analyze([self.save(fixture())])
        stats = result["strata"][0]["methods"][0]["metrics"]["final.reward"]
        self.assertEqual(stats["n"], 1)
        self.assertIsNone(stats["sample_sd"])

    def test_pairing_uses_same_actual_seed_with_differences_not_unpaired_means(self) -> None:
        paths = [self.save(fixture(seed=1, score=.2)), self.save(fixture(seed=2, score=.3)),
                 self.save(fixture("ea_grpo", seed=2, score=.4, seconds=20)),
                 self.save(fixture("ea_grpo", seed=1, score=.4, seconds=20))]
        result = self.analyze(paths)
        pair = result["strata"][0]["paired_vs_grpo_loo"][0]
        stats = pair["metrics"]["final.reward"]
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["mean"], .15)
        self.assertAlmostEqual(stats["sample_sd"], math.sqrt(.005))
        self.assertEqual(pair["metrics"]["auc.training_reward_queries.reward"]["n"], 2)
        time_stats = pair["metrics"]["auc.training_seconds.reward"]
        self.assertEqual(time_stats["n"], 0)
        self.assertEqual(time_stats["auc_horizon_mismatches"], 2)

    def test_different_tasks_and_bases_never_pool_controller_seeds(self) -> None:
        paths = [self.save(fixture(seed=1)), self.save(fixture(seed=2, threshold=.7)),
                 self.save(fixture(seed=3, base="base_b"))]
        result = self.analyze(paths)
        self.assertEqual(len(result["strata"]), 3)
        self.assertEqual(len(result["base_hierarchy"]), 2)
        for stratum in result["strata"]:
            self.assertEqual(stratum["methods"][0]["metrics"]["final.reward"]["n"], 1)

    def test_different_actual_budgets_and_hyperparameters_are_separate(self) -> None:
        paths = [self.save(fixture(seed=1)), self.save(fixture(seed=2, queries=200)),
                 self.save(fixture(seed=3, lr=.01)), self.save(fixture("ea_grpo", seed=1, queries=200))]
        result = self.analyze(paths)
        self.assertEqual(len(result["strata"][0]["methods"]), 4)
        pair = result["strata"][0]["paired_vs_grpo_loo"][0]
        self.assertEqual(pair["n_matched_runs"], 0)
        self.assertIn("budget", pair["skipped_runs"][0]["reason"])

    def test_missing_and_failed_runs_are_retained_without_zero_imputation(self) -> None:
        failed = fixture(seed=2)
        failed.update(status="failed", stage="finetune", error="fixture failure")
        missing = str(self.root / "planned_run" / "summary.json")
        result = self.analyze([self.save(fixture(seed=1)), self.save(failed), missing])
        self.assertEqual(result["status_counts"], {"complete": 1, "failed": 1, "missing": 1})
        self.assertEqual(len(result["runs"]), 3)
        stats = result["strata"][0]["methods"][0]["metrics"]["final.reward"]
        self.assertEqual(stats["n"], 1)
        self.assertAlmostEqual(stats["mean"], .4)

    def test_failed_latest_status_overrides_stale_success_and_preserves_history(self) -> None:
        path = Path(self.save(fixture()))
        status = {"status": "failed", "stage": "finetune", "error": "rerun fixture failed", "test_only": True}
        (path.parent / "status.json").write_text(json.dumps(status))
        (path.parent / "failure_history.json").write_text(json.dumps([status]))
        result = self.analyze([str(path)])
        case = result["runs"][0]
        self.assertEqual(case["status"], "failed")
        self.assertTrue(case["stale_summary_overridden"])
        self.assertEqual(case["failure_history"][0]["error"], status["error"])
        self.assertEqual(result["strata"][0]["methods"][0]["metrics"], {})

    def test_missing_summary_can_expose_failure_sidecar(self) -> None:
        path = Path(self.save({"status": "failed", "error": "fixture failed before summary", "test_only": True},
                              filename="status.json"))
        result = self.analyze([str(path.with_name("summary.json"))])
        self.assertEqual(result["runs"][0]["status"], "failed")
        self.assertTrue(result["runs"][0]["summary_missing"])

    def test_duplicate_inputs_do_not_create_independent_seeds(self) -> None:
        path = self.save(fixture())
        result = self.analyze([path, path])
        self.assertEqual(result["status_counts"], {"complete": 1, "duplicate": 1})
        self.assertEqual(result["strata"][0]["methods"][0]["metrics"]["final.reward"]["n"], 1)
        result = self.analyze([path, self.save(fixture())])
        self.assertEqual(result["status_counts"], {"complete": 1, "duplicate": 1})

    def test_conflicting_same_seed_records_are_not_selected_by_performance(self) -> None:
        result = self.analyze([self.save(fixture(score=.1)), self.save(fixture(score=.9))])
        self.assertEqual(result["status_counts"], {"ambiguous": 2})
        self.assertEqual(result["strata"][0]["methods"][0]["metrics"], {})

    def test_nonfinite_metrics_fail_visibly_and_json_stays_standard(self) -> None:
        bad = fixture()
        bad["final_metrics"]["sw1"] = float("nan")
        result = self.analyze([self.save(bad)])
        self.assertEqual(result["runs"][0]["status"], "invalid")
        self.assertIn("final_metrics.sw1", result["runs"][0]["nonfinite_fields"])
        self.assertIsNone(result["runs"][0]["values"]["final.sw1"])
        json.loads((self.root / "analysis" / "analysis.json").read_text(),
                   parse_constant=lambda value: self.fail(f"nonstandard JSON constant {value}"))

    def test_tampered_task_hash_cannot_merge_different_thresholds(self) -> None:
        bad = fixture(seed=2)
        bad["task_spec"]["attribute"]["threshold"] = .99
        result = self.analyze([self.save(fixture()), self.save(bad)])
        self.assertEqual(result["status_counts"], {"complete": 1, "invalid": 1})
        self.assertEqual(result["strata"][0]["methods"][0]["metrics"]["final.reward"]["n"], 1)

    def test_evaluation_uses_saved_training_seed_and_config_not_evaluation_recipe(self) -> None:
        paths = []
        for actual_seed, recipe_seed in ((11, 999), (12, 888)):
            value = fixture(seed=actual_seed)
            value.update(kind="evaluation", partition="test", metrics=value["final_metrics"],
                         training_config=copy.deepcopy(value["config"]), training_counters=value["counters"])
            value["config"]["rl"].update(seed=recipe_seed, lr=recipe_seed)
            for key in ("trace", "auc", "final_metrics", "selection_partition"):
                value.pop(key)
            paths.append(self.save(value, "evaluation.json"))
        paths.append(self.save(fixture(seed=13)))
        result = self.analyze(paths)
        self.assertEqual(len(result["strata"]), 2)
        test = next(s for s in result["strata"] if s["partition"] == "test")
        self.assertEqual(len(test["methods"]), 1)
        self.assertEqual(test["methods"][0]["controller_seeds"], [11, 12])
        self.assertEqual(test["methods"][0]["metrics"]["final.reward"]["n"], 2)
        self.assertNotIn("auc.training_reward_queries.reward", test["methods"][0]["metrics"])

    def test_missing_actual_evaluation_seed_is_not_guessed(self) -> None:
        value = fixture()
        value.update(kind="evaluation", partition="test", metrics=value["final_metrics"])
        value.pop("seed")
        result = self.analyze([self.save(value, "evaluation.json")])
        self.assertEqual(result["runs"][0]["status"], "invalid")
        self.assertTrue(any("actual controller seed" in error for error in result["runs"][0]["errors"]))

    def test_query_auc_undefined_for_oracle_is_retained_as_none(self) -> None:
        value = fixture("gt_matching", queries=0)
        value["auc"]["training_reward_queries"] = {"reward": None, "independent_success": None}
        value["config"]["privileged"] = True
        result = self.analyze([self.save(value)])
        stats = result["strata"][0]["methods"][0]["metrics"]["auc.training_reward_queries.reward"]
        self.assertEqual(stats["n"], 0)
        self.assertIsNone(stats["mean"])

    def test_reports_are_explicitly_fixture_outputs_and_no_model_work_occurs(self) -> None:
        result = self.analyze([self.save(fixture())])
        self.assertFalse(result["experiments_executed_by_summarizer"])
        for name in ("analysis.json", "analysis.md", "runs.csv", "statistics.csv"):
            self.assertTrue((self.root / "analysis" / name).is_file())
        self.assertIn("TEST-ONLY FIXTURES", (self.root / "analysis" / "analysis.md").read_text())

    def test_empty_plan_does_not_invent_results(self) -> None:
        result = self.analyze([])
        self.assertEqual(result["strata"], [])
        self.assertEqual(result["runs"], [])
        self.assertIn("No verified research results", result["evidence_notice"])


if __name__ == "__main__":
    unittest.main()
