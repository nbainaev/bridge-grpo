"""Configuration/budget checks: no dataset loading or experiment execution."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from bridge_mnist.config import METHODS, budget_plan, load_config, validate_config


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def config(self, name):
        return load_config(ROOT / "configs" / name)

    def test_all_shipped_configs_validate_and_make_json_plans(self):
        paths = sorted((ROOT / "configs").glob("*.json"))
        self.assertEqual(len(paths), 18)
        for path in paths:
            with self.subTest(path=path.name):
                config = load_config(path)
                self.assertIs(validate_config(config), config)
                plan = budget_plan(config)
                self.assertEqual(plan["status"], "plan_only")
                self.assertFalse(plan["experiments_executed"])
                json.dumps(plan, allow_nan=False)

    def test_suite_references_exist_and_all_requested_methods_present(self):
        suite = self.config("suite.json")
        methods = set()
        for key in ("pretrains", "tasks", "finetunes", "oracles"):
            for name in suite[key]:
                config = load_config(ROOT / name)
                if key == "finetunes":
                    methods.add(config["rl"]["method"])
        self.assertEqual(methods, METHODS)
        self.assertEqual(len(suite["base_seeds"]), 3)
        self.assertEqual(len(suite["rl_seeds"]), 3)

    def test_matched_rl_query_update_and_controller_budgets(self):
        reference = self.config("finetune_grpo_loo.json")
        for method in METHODS:
            config = self.config(f"finetune_{method}.json")
            plan = budget_plan(config)
            self.assertEqual(plan["training_reward_queries"], 6400)
            self.assertEqual(plan["optimizer_updates"], 800)
            self.assertEqual(plan["rollout_transitions"], 192000)
            self.assertEqual(plan["evaluation_calls"], 11)
            self.assertEqual(plan["evaluation_reward_queries"], 2816)
            self.assertEqual(config["controller"], reference["controller"])
            self.assertEqual(plan["intermediate_task_rewards"], 0)
            self.assertFalse(config["target_examples_visible"])

    def test_pretrain_plan_counts_initial_projection_and_refresh_rollouts(self):
        config = self.config("pretrain_1to7.json")
        plan = budget_plan(config)
        self.assertEqual(plan["projections"], 12)
        self.assertEqual(plan["optimizer_updates"], 65000)
        self.assertEqual(plan["regression_examples"], 4160000)
        self.assertEqual(plan["endpoint_cache_builds"], 130)
        self.assertEqual(plan["rollout_trajectories"], 225280)
        self.assertEqual(plan["rollout_drift_evaluations"], 6758400)
        self.assertEqual(plan["training_reward_queries"], 0)
        config["dsbm"]["cache_refresh_updates"] = 0
        self.assertEqual(budget_plan(config)["endpoint_cache_builds"], 12)

    def test_test_data_forbidden_in_fitting_and_calibration(self):
        for filename, field in (("pretrain_1to7.json", "target_partition"),
                                ("oracle_matching.json", "source_partition"),
                                ("evaluators.json", "train_partition"),
                                ("task_7_thick.json", "calibration_partition")):
            config = self.config(filename)
            config[field] = "test"
            with self.subTest(file=filename, field=field), self.assertRaises(ValueError):
                validate_config(config)

    def test_random_initialization_required_and_smooth_reward_privilege_explicit(self):
        config = self.config("pretrain_1to7.json")
        config["initialization"] = "sbflow_checkpoint"
        with self.assertRaisesRegex(ValueError, "random"):
            validate_config(config)
        config = self.config("finetune_am.json")
        config["reward_access"] = "binary_terminal_only"
        with self.assertRaisesRegex(ValueError, "smooth_terminal_privileged"):
            validate_config(config)
        config = self.config("task_7_thick.json")
        config["reward"]["intermediate_rewards"] = True
        with self.assertRaisesRegex(ValueError, "intermediate"):
            validate_config(config)

    def test_task_families_rare_threshold_and_privileged_oracle(self):
        regular = self.config("task_7_thick.json")
        rare = self.config("task_7_rare.json")
        self.assertEqual(regular["pretrain_config"], rare["pretrain_config"])
        self.assertGreater(rare["attribute"]["quantile"], regular["attribute"]["quantile"])
        slant = self.config("task_7_slant.json")
        self.assertEqual(slant["attribute"]["threshold_mode"], "fixed")
        mixture = self.config("pretrain_1to79.json")
        self.assertTrue(mixture["balanced_target"])
        self.assertEqual(mixture["target_classes"], [7, 9])
        select = self.config("task_79_select9.json")
        self.assertEqual(select["target_classes"], [9])
        self.assertEqual(select["attribute"]["kind"], "none")
        oracle = self.config("oracle_matching.json")
        plan = budget_plan(oracle)
        self.assertTrue(oracle["privileged"])
        self.assertEqual(plan["training_reward_queries"], 0)
        self.assertEqual(plan["target_sample_exposures"], 6400)

    def test_invalid_budget_values_rejected(self):
        config = self.config("finetune_grpo_loo.json")
        for field, value in (("batches", -1), ("sigma", float("nan")), ("groups", True), ("time_samples", 31)):
            bad = copy.deepcopy(config)
            bad["rl"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_config(bad)

    def test_config_shape_contract_matches_the_actual_data_and_cnn(self):
        original = self.config("pretrain_1to7.json")
        for field, value in (("image_size", 4), ("base_channels", 1), ("image_channels", 3)):
            bad = copy.deepcopy(original)
            if field == "image_size":
                bad["data"][field] = value
            else:
                bad["dsbm"]["model"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_config(bad)


if __name__ == "__main__":
    unittest.main()
