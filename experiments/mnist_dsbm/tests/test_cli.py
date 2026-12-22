"""CLI contract tests. Training dispatch is mocked; no experiment is run."""
from __future__ import annotations

import copy
import io
import json
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import torch
import bridge_mnist
from bridge_mnist import cli
from bridge_mnist.config import load_config
from bridge_mnist.models import ResidualController, TimeUNet, parameter_count


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def fake_workflow():
    fake = types.ModuleType("bridge_mnist.workflow")
    for name in ("pretrain", "validate_base", "calibrate_task", "finetune", "oracle", "evaluate"):
        setattr(fake, name, mock.Mock(name=name, return_value={"status": "complete", "mocked": True}))
    with mock.patch.object(bridge_mnist, "workflow", fake, create=True), mock.patch.dict("sys.modules", {"bridge_mnist.workflow": fake}):
        yield fake


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def run_cli(self, args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(args)
        return code, out.getvalue(), err.getvalue()

    def args_for(self, command, config, output):
        args = [command, "--config", str(config), "--output", str(output)]
        if command not in {"train-evaluators", "pretrain"}:
            args += ["--base", "unused_base.pt", "--evaluators", "unused_evaluators.pt"]
        if command in {"calibrate-task", "finetune", "oracle"}:
            args += ["--quality", "unused_quality.json"]
        if command in {"finetune", "oracle", "evaluate"}:
            args += ["--task", "unused_task.json"]
        return args

    def test_help_is_available_and_does_not_dispatch(self):
        with fake_workflow() as workflow, redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(SystemExit) as caught:
                cli.main(["--help"])
            self.assertEqual(caught.exception.code, 0)
            self.assertIn("pretrain", output.getvalue())
            self.assertIn("smoke", output.getvalue())
            workflow.pretrain.assert_not_called()

    def test_check_and_plan_all_config_kinds_are_inert(self):
        seen = set()
        with fake_workflow() as workflow, mock.patch("bridge_mnist.data.MNISTData", side_effect=AssertionError("planning must not load data")), mock.patch("bridge_mnist.evaluators.train_evaluators", side_effect=AssertionError("planning must not train")):
            for path in sorted((ROOT / "configs").glob("*.json")):
                kind = load_config(path)["kind"]
                seen.add(kind)
                for command in ("check-config", "plan"):
                    with self.subTest(path=path.name, command=command):
                        code, out, err = self.run_cli([command, "--config", str(path)])
                        self.assertEqual(code, 0, err)
                        report = json.loads(out)
                        self.assertEqual(report["kind"], kind)
                        self.assertFalse(report["experiments_executed"])
            for name in ("pretrain", "validate_base", "calibrate_task", "finetune", "oracle", "evaluate"):
                getattr(workflow, name).assert_not_called()
        self.assertEqual(seen, {"evaluators", "pretrain", "task", "finetune", "oracle", "suite"})

    def test_wrong_kind_fails_before_workflow_or_data_access(self):
        with tempfile.TemporaryDirectory() as directory, fake_workflow() as workflow:
            wrong = ROOT / "configs/task_7_thick.json"
            args = self.args_for("pretrain", wrong, directory)
            code, out, err = self.run_cli(args)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("requires kind", json.loads(err)["error"])
            workflow.pretrain.assert_not_called()
            saved = json.loads((Path(directory) / "failure.json").read_text())
            self.assertEqual(saved["status"], "failed")
        code, _, err = self.run_cli(["audit-data", "--config", str(ROOT / "configs/suite.json")])
        self.assertEqual(code, 1)
        self.assertIn("data section", json.loads(err)["error"])

    def test_research_dispatch_rejects_top_level_test_only_for_every_stage(self):
        pairs = [("train-evaluators", "evaluators.json"), ("pretrain", "pretrain_1to7.json"),
                 ("validate-base", "pretrain_1to7.json"), ("calibrate-task", "task_7_thick.json"),
                 ("finetune", "finetune_grpo_loo.json"), ("oracle", "oracle_matching.json"),
                 ("evaluate", "finetune_grpo_loo.json")]
        with tempfile.TemporaryDirectory() as directory, fake_workflow() as workflow, mock.patch("bridge_mnist.data.MNISTData", side_effect=AssertionError("guard must precede data loading")):
            for command, filename in pairs:
                config = load_config(ROOT / "configs" / filename)
                config["test_only"] = True
                path = Path(directory) / (command + ".json")
                path.write_text(json.dumps(config))
                with self.subTest(command=command):
                    code, _, err = self.run_cli(self.args_for(command, path, Path(directory) / command))
                    self.assertEqual(code, 1)
                    self.assertIn("test_only", json.loads(err)["error"])
            for name in ("pretrain", "validate_base", "calibrate_task", "finetune", "oracle", "evaluate"):
                getattr(workflow, name).assert_not_called()

    def test_nested_or_missing_research_marker_fails_and_plan_still_allowed(self):
        config = load_config(ROOT / "configs/pretrain_1to7.json")
        with tempfile.TemporaryDirectory() as directory, fake_workflow() as workflow:
            path = Path(directory) / "fixture.json"
            for mode in ("nested", "missing"):
                case = copy.deepcopy(config)
                if mode == "nested":
                    case["dsbm"]["test_only"] = True
                else:
                    del case["test_only"]
                path.write_text(json.dumps(case))
                code, _, err = self.run_cli(self.args_for("pretrain", path, Path(directory) / mode))
                self.assertEqual(code, 1)
                self.assertIn("test_only", json.loads(err)["error"])
                code, out, err = self.run_cli(["plan", "--config", str(path)])
                self.assertEqual(code, 0, err)
                self.assertFalse(json.loads(out)["experiments_executed"])
            workflow.pretrain.assert_not_called()

    def test_malformed_parameters_and_missing_file_fail(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["--threads", "not_an_integer", "plan", "--config", "unused.json"])
        with self.assertRaises(SystemExit):
            cli.main(["--threads", "0", "plan", "--config", "unused.json"])
        with tempfile.TemporaryDirectory() as directory, fake_workflow() as workflow:
            path = Path(directory) / "bad.json"
            config = load_config(ROOT / "configs/finetune_grpo_loo.json")
            config["rl"]["batches"] = -1
            path.write_text(json.dumps(config))
            code, _, err = self.run_cli(self.args_for("finetune", path, Path(directory) / "failed"))
            self.assertEqual(code, 1)
            self.assertIn("batches", json.loads(err)["error"])
            workflow.finetune.assert_not_called()
            code, _, err = self.run_cli(["check-config", "--config", str(Path(directory) / "missing.json")])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(err)["error_type"], "FileNotFoundError")

    def test_pretrain_dispatch_uses_workflow_summary_dict_and_passes_resume(self):
        # Regression test: workflow.pretrain returns a summary dict, not a trainer.
        with tempfile.TemporaryDirectory() as directory, fake_workflow() as workflow:
            workflow.pretrain.return_value = {"status": "partial", "completed_projections": 2,
                                              "counters": {"optimizer_steps": 0}, "mocked": True}
            args = self.args_for("pretrain", ROOT / "configs/pretrain_1to7.json", directory)
            args += ["--resume", "unread_resume.pt", "--data-root", "unused_data_override"]
            code, out, err = self.run_cli(args)
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["completed_projections"], 2)
            self.assertTrue(json.loads(out)["mocked"])
            called = workflow.pretrain.call_args
            self.assertEqual(called.kwargs["resume"], "unread_resume.pt")
            self.assertEqual(called.args[0]["data"]["root"], "unused_data_override")

    def test_remaining_workflow_dispatch_is_mocked_and_quality_failure_returns_two(self):
        pairs = [("calibrate-task", "calibrate_task", "task_7_thick.json"),
                 ("finetune", "finetune", "finetune_grpo_loo.json"),
                 ("oracle", "oracle", "oracle_matching.json"),
                 ("evaluate", "evaluate", "finetune_grpo_loo.json")]
        with tempfile.TemporaryDirectory() as directory, fake_workflow() as workflow:
            for command, name, filename in pairs:
                with self.subTest(command=command):
                    code, out, err = self.run_cli(self.args_for(command, ROOT / "configs" / filename, directory))
                    self.assertEqual(code, 0, err)
                    self.assertTrue(json.loads(out)["mocked"])
                    getattr(workflow, name).assert_called_once()
            workflow.validate_base.return_value = {"status": "rejected", "passed": False, "mocked": True}
            code, out, err = self.run_cli(self.args_for("validate-base", ROOT / "configs/pretrain_1to7.json", directory))
            self.assertEqual(code, 2, err)
            self.assertFalse(json.loads(out)["passed"])

    def test_smoke_dispatch_is_bounded_fixture_only_without_rerunning_smoke(self):
        report = {"status": "passed", "test_only": True, "research_experiments_executed": False,
                  "mocked": True}
        with mock.patch("bridge_mnist.smoke.run_smoke", return_value=report) as smoke:
            code, out, err = self.run_cli(["smoke", "--data-root", "unused_data", "--output", "unused_smoke_output"])
            self.assertEqual(code, 0, err)
            self.assertFalse(json.loads(out)["research_experiments_executed"])
            smoke.assert_called_once_with("unused_data", "unused_smoke_output")

    def test_research_model_parameter_counts_and_32_pixel_forward(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(130)
            model = None
            for filename in ("pretrain_1to7.json", "pretrain_7to9.json", "pretrain_1to79.json"):
                config = load_config(ROOT / "configs" / filename)
                model = TimeUNet(**config["dsbm"]["model"])
                self.assertEqual(parameter_count(model), 408257)
                self.assertEqual(config["data"]["image_size"], 32)
            controller_config = load_config(ROOT / "configs/finetune_grpo_loo.json")["controller"]
            controller = ResidualController(**controller_config)
            self.assertEqual(parameter_count(controller), 1645)
            with torch.inference_mode():
                x = torch.zeros(1, 1, 32, 32)
                t = torch.tensor([0.25])
                y = model(x, t)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(torch.equal(controller(x, t), torch.zeros_like(x)))


if __name__ == "__main__":
    unittest.main()
