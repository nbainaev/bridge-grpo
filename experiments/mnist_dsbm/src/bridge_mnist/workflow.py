"""Explicit workflows: FIT optimization, VAL admission, final TEST evaluation."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import load_config, validate_config
from .data import MNISTData, Partition, state_to_pixels
from .dsbm import LoadedDSBM, load_checkpoint, train_dsbm
from .evaluators import FrozenEvaluators, classifier_metrics, load_evaluators
from .io import environment, json_hash, read_json, require_research_artifact, save_torch, write_json
from .metrics import group_diagnostics, image_metrics, normalized_auc, translation_grid
from .models import ResidualController, parameter_count, state_hash
from .oracle import MatchingOracle, OracleConfig
from .rewards import FrozenReward, assert_task_bindings, freeze_task_spec
from .rl import Finetuner, RLConfig
from .sde import em_rollout
from .validation import assert_quality_manifest, quality_gate


def _config(value, kind=None):
    result = copy.deepcopy(value) if isinstance(value, dict) else load_config(value)
    validate_config(result)
    if kind is not None and result["kind"] != kind:
        raise ValueError(f"this command requires a {kind!r} configuration")
    return result


def _directory(output, config):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    existing_config = out / "config.json"
    if existing_config.exists() and json_hash(read_json(existing_config)) != json_hash(config):
        raise ValueError(f"output directory already contains a different configuration: {out}")
    write_json(out / "config.json", config)
    write_json(out / "environment.json", environment())
    return out


def _failure(out, error, *, config, stage, counters=None):
    failure = {"status": "failed", "stage": stage,
        "error_type": type(error).__name__, "error": str(error),
        "config_hash": json_hash(config), "test_only": bool(config.get("test_only", False)),
        "counters": counters or {}, "outlier_dropped": False}
    history_path = out / "failure_history.json"
    history = read_json(history_path) if history_path.exists() else {"failures": []}
    summary_path = out / "summary.json"
    if summary_path.exists():
        previous = read_json(summary_path)
        snapshot = f"previous_summary_{len(history['failures'])+1:04d}.json"
        write_json(out / snapshot, previous)
        failure["previous_summary_snapshot"] = snapshot
    history["failures"].append(failure)
    write_json(history_path, history)
    write_json(out / "status.json", failure)


def pretrain(config, output, resume=None, test_only=False, max_projections=None):
    cfg = _config(config, "pretrain")
    marked = bool(test_only or cfg.get("test_only", False) or cfg["dsbm"].get("test_only", False))
    cfg["test_only"] = cfg["dsbm"]["test_only"] = marked
    out = _directory(output, cfg)
    try:
        data = MNISTData(cfg["data"])
        bs = bool(cfg.get("balanced_source", len(cfg["source_classes"]) > 1))
        bt = bool(cfg.get("balanced_target", len(cfg["target_classes"]) > 1))
        source = data.partition("fit", cfg["source_classes"], balanced=bs, limit=cfg.get("source_limit"))
        target = data.partition("fit", cfg["target_classes"], balanced=bt, limit=cfg.get("target_limit"))
        metadata = {"data_hash": data.fingerprint, "data_config": cfg["data"],
            "source_classes": cfg["source_classes"], "target_classes": cfg["target_classes"],
            "source": source.summary(), "target": target.summary(),
            "balanced_source": bs, "balanced_target": bt, "training_partition": "fit",
            "test_only": marked, "normalization": "2*pixels-1", "pretrain_config_hash": json_hash(cfg)}
        run_cfg = copy.deepcopy(cfg)
        run_cfg["dsbm"]["metadata"] = metadata
        trainer = train_dsbm(source.states, target.states, run_cfg, out, resume=resume, max_projections=max_projections)
        trainer.save_checkpoint(out / "checkpoint.pt")
        result = {"status": "complete" if trainer.completed_projections == 2*trainer.config["cycles"] else "partial",
            "kind": "pretrain", "test_only": marked, "completed_projections": trainer.completed_projections,
            "metadata": trainer.metadata, "counters": trainer.counters, "data_audit": data.audit(),
            "history": trainer.history, "parameters_per_direction": parameter_count(trainer.forward_model),
            "checkpoint": str(out / "checkpoint.pt"), "image_quality_claimed": False}
        write_json(out / "summary.json", result)
        write_json(out / "status.json", {"status": result["status"], "test_only": marked})
        return result
    except Exception as error:
        _failure(out, error, config=cfg, stage="pretrain")
        raise


@dataclass
class Context:
    config: dict
    data: MNISTData
    bridge: LoadedDSBM
    evaluators: FrozenEvaluators
    device: torch.device
    base_hash: str

    @property
    def bindings(self):
        return {"base_hash": self.base_hash, "evaluator_hash": self.evaluators.fingerprint,
                "data_hash": self.data.fingerprint}


def _base_fingerprint(bridge):
    return json_hash({"forward": state_hash(bridge.forward_model), "backward": state_hash(bridge.backward_model),
        "steps": bridge.config["steps"], "sigma": bridge.config["sigma"],
        "normalization": bridge.metadata.get("normalization"), "solver": "standard_em_all_steps"})


def _context(config, base_path, evaluator_path, *, test_only=False):
    cfg = _config(config)
    if not test_only and cfg.get("test_only", False):
        raise ValueError("a test_only configuration cannot launch research calibration/fine-tuning/evaluation")
    device = torch.device(cfg.get("device", "cpu"))
    data = MNISTData(cfg["data"])
    bridge = load_checkpoint(base_path, device)
    evaluators = load_evaluators(evaluator_path, str(device))
    if not test_only:
        require_research_artifact(bridge.checkpoint, "DSBM base")
        require_research_artifact({"metadata": evaluators.metadata}, "frozen evaluators")
        if int(bridge.checkpoint.get("completed_projections", 0)) < 2:
            raise ValueError("research base must include training of both DSBM directions")
    for name, metadata in (("base", bridge.metadata), ("evaluators", evaluators.metadata)):
        if metadata.get("data_hash") != data.fingerprint:
            raise ValueError(f"{name} dataset/split/scaling fingerprint mismatch")
    if bridge.metadata.get("training_partition") != "fit" or bridge.metadata.get("normalization") != "2*pixels-1":
        raise ValueError("base must declare FIT endpoint training and fixed pixel normalization")
    if not bridge.metadata.get("source_classes") or not bridge.metadata.get("target_classes"):
        raise ValueError("base endpoint class provenance is missing")
    bridge.forward_model.eval().requires_grad_(False)
    bridge.backward_model.eval().requires_grad_(False)
    return Context(cfg, data, bridge, evaluators, device, _base_fingerprint(bridge))


def _sources(ctx, partition, *, direction="forward", limit=None):
    field = "source_classes" if direction == "forward" else "target_classes"
    flag = "balanced_source" if direction == "forward" else "balanced_target"
    balanced = ctx.bridge.metadata.get(flag, len(ctx.bridge.metadata[field]) > 1)
    return ctx.data.partition(partition, ctx.bridge.metadata[field],
        purpose="training" if partition == "fit" else "evaluation", balanced=bool(balanced), limit=limit)


@torch.no_grad()
def _sample(ctx, source, n, seed, *, direction="forward", controller=None, batch_size=64, groups=1):
    if min(n, groups, batch_size) < 1:
        raise ValueError("positive sampling sizes required")
    rows_rng = torch.Generator().manual_seed(seed)
    path_rng = torch.Generator(device=ctx.device).manual_seed(seed+1)
    rows = torch.randint(len(source), (n,), generator=rows_rng).repeat_interleave(groups)
    pixels = source.pixels[rows]
    drift = ctx.bridge.forward_model if direction == "forward" else ctx.bridge.backward_model
    drift.eval()
    if controller is not None:
        controller.eval()
    states, costs = [], []
    for chunk in (2*pixels-1).split(batch_size):
        result = em_rollout(drift, chunk.to(ctx.device), ctx.bridge.config["steps"], ctx.bridge.config["sigma"],
            generator=path_rng, control=controller, store=False)
        states.append(result.endpoint.cpu())
        costs.append(result.kl_steps.sum(0).cpu())
    return pixels, torch.cat(states), torch.cat(costs), rows


def validate_base(config, base_path, evaluator_path, output, test_only=False):
    cfg = _config(config, "pretrain")
    marked = bool(test_only or cfg.get("test_only", False))
    out = _directory(output, cfg)
    try:
        ctx = _context(cfg, base_path, evaluator_path, test_only=marked)
        options = cfg.get("quality_evaluation", {})
        n = int(options.get("samples", max(256, cfg["quality"]["min_samples"])))
        batch_size, seed = int(options.get("batch_size", 64)), int(options.get("seed", 1801))
        measurements = {}
        for offset, direction in enumerate(("forward", "backward")):
            source = _sources(ctx, "val", direction=direction)
            reverse = "backward" if direction == "forward" else "forward"
            reference = _sources(ctx, "val", direction=reverse, limit=options.get("reference_samples", n))
            if len(reference) < 2:
                raise ValueError("quality SW1 requires at least two real VAL reference images")
            pixels, endpoint, costs, rows = _sample(ctx, source, n, seed+offset*1000,
                direction=direction, batch_size=batch_size)
            classes = ctx.bridge.metadata["target_classes" if direction == "forward" else "source_classes"]
            measurements[direction] = image_metrics(endpoint, ctx.evaluators, classes, reference.pixels)
            measurements[direction].update(path_kl=float(costs.mean()), source_pool=source.summary(),
                                           reference_pool=reference.summary())
            translation_grid(pixels, endpoint, out / f"translations_{direction}.png")
        real_val = ctx.data.partition("val", purpose="evaluation", balanced=True, limit=options.get("classifier_samples"))
        qr = classifier_metrics(ctx.evaluators.reward, real_val)
        qi = classifier_metrics(ctx.evaluators.independent, real_val)
        labels = sorted(set(qr["per_class_accuracy"]) | set(qi["per_class_accuracy"]))
        measurements["evaluator"] = {"samples": len(real_val), "accuracy": min(qr["accuracy"], qi["accuracy"]),
            "per_class_accuracy": {c: min(qr["per_class_accuracy"].get(c, 0), qi["per_class_accuracy"].get(c, 0)) for c in labels},
            "reward_model": qr, "independent_model": qi,
            "aggregation": "minimum of both frozen classifiers, overall and per class"}
        result = {"format": "bridge_mnist_quality_v1", **quality_gate(measurements, cfg["quality"]),
            **ctx.bindings, "partition": "val", "test_only": marked,
            "metadata": {"test_only": marked, "normalization": "2*pixels-1"},
            "config_hash": json_hash(cfg), "quality_reward_classifier_evaluations": len(real_val),
            "data_audit": ctx.data.audit()}
        write_json(out / "quality.json", result)
        write_json(out / "status.json", {"status": "passed" if result["passed"] else "quality_failed",
                                         "test_only": marked, "reasons": result["reasons"]})
        return result
    except Exception as error:
        _failure(out, error, config=cfg, stage="validate_base")
        raise


def _admit(ctx, quality_path):
    quality = read_json(quality_path)
    assert_quality_manifest(quality, **ctx.bindings)
    return quality


def _task(ctx, task_path):
    manifest = read_json(task_path)
    spec = manifest.get("spec", {})
    if manifest.get("task_hash") != json_hash(spec):
        raise ValueError("frozen task content hash mismatch")
    assert_task_bindings(spec, **ctx.bindings)
    if manifest.get("test_only") is not False:
        raise ValueError("task manifest must have explicit research provenance")
    return manifest


def calibrate_task(config, base_path, evaluator_path, quality_path, output):
    cfg = _config(config, "task")
    out = _directory(output, cfg)
    try:
        ctx = _context(cfg, base_path, evaluator_path)
        quality = _admit(ctx, quality_path)
        if not set(cfg["target_classes"]).issubset(ctx.bridge.metadata["target_classes"]):
            raise ValueError("task targets must be pretrained forward endpoint classes")
        source, c = _sources(ctx, "val"), cfg["calibration"]
        _, states, _, _ = _sample(ctx, source, int(c["samples"]), int(c["seed"]))
        spec = freeze_task_spec(cfg, state_to_pixels(states).to(ctx.device), ctx.evaluators.reward,
                                **ctx.bindings, test_only=False)
        spec["config_hash"] = json_hash(cfg)
        reward = FrozenReward(ctx.evaluators.reward, spec)
        _, endpoints, _, _ = _sample(ctx, source, int(c["groups"]), int(c["seed"])+10000,
                                    groups=int(c["group_size"]))
        scores = torch.cat([reward(state_to_pixels(x).to(ctx.device)).cpu() for x in endpoints.split(256)])
        diagnostics = group_diagnostics(scores.reshape(c["groups"], c["group_size"]))
        result = {"format": "bridge_mnist_task_manifest_v1", "spec": spec, "task_hash": json_hash(spec),
            "diagnostics": diagnostics, "test_only": False, "quality_hash": json_hash(quality),
            "calibration_classifier_evaluations": int(c["samples"]),
            "diagnostic_reward_queries": int(c["groups"])*int(c["group_size"]),
            "calibration_source_pool": source.summary(), "data_audit": ctx.data.audit()}
        write_json(out / "task.json", result)
        write_json(out / "status.json", {"status": "complete", "test_only": False})
        return result
    except Exception as error:
        _failure(out, error, config=cfg, stage="calibrate_task")
        raise


@torch.no_grad()
def _filtered_pool(ctx, spec, partition, reward, *, cache=None, minimum=2):
    """Real true-class examples satisfying the same hard criterion, no recalibration."""
    parent = ctx.data.partition(partition, spec["target_classes"],
        purpose="training" if partition == "fit" else "evaluation", balanced=len(spec["target_classes"]) > 1)
    if cache is not None:
        if cache["parent_fingerprint"] != parent.fingerprint:
            raise ValueError("cached reference/target pool provenance changed")
        lookup = {int(value): i for i, value in enumerate(parent.original_indices.tolist())}
        try:
            rows = torch.tensor([lookup[int(value)] for value in cache["original_indices"]])
        except KeyError as error:
            raise ValueError("cached reference/target indices are absent") from error
        selected = parent.subset(rows)
        if selected.fingerprint != cache["fingerprint"]:
            raise ValueError("cached reference/target subset content binding differs")
        calls = 0
    else:
        scores = torch.cat([reward(x.to(ctx.device)).cpu() for x in parent.pixels.split(256)])
        selected, calls = parent.subset(scores.bool()), len(parent)
        cache = {"parent_fingerprint": parent.fingerprint, "original_indices": selected.original_indices.tolist(),
                 "fingerprint": selected.fingerprint, "summary": selected.summary()}
    if len(selected) < minimum:
        raise ValueError(f"only {len(selected)} real {partition.upper()} examples satisfy the locked criterion; need {minimum}")
    return selected, cache, calls


class _RewardCapture:
    def __init__(self, reward):
        self.reward, self.spec, self.values = reward, reward.spec, []
    def __call__(self, pixels):
        result = self.reward(pixels)
        self.values.append(result.detach().cpu())
        return result


def _evaluation(ctx, controller, reward, source, reference, options, *, grid_path=None, outcomes=False):
    n = int(options.get("samples", 256))
    if n < 2:
        raise ValueError("evaluation requires at least two generated images")
    pixels, states, kl, rows = _sample(ctx, source, n, int(options.get("seed", 1901)), controller=controller,
                                      batch_size=int(options.get("batch_size", 64)))
    captured = _RewardCapture(reward)
    metrics = image_metrics(states, ctx.evaluators, reward.spec["target_classes"], reference.pixels, reward=captured)
    scores = torch.cat(captured.values)
    metrics.update(path_kl=float(kl.mean()), path_kl_max=float(kl.max()),
                   successes=int(scores.sum()), source_pool=source.summary(), reference_pool=reference.summary())
    if grid_path is not None:
        translation_grid(pixels, states, grid_path)
    details = None
    if outcomes:
        with torch.no_grad():
            pred = torch.cat([ctx.evaluators.independent(state_to_pixels(x).to(ctx.device)).argmax(1).cpu()
                              for x in states.split(256)])
        details = {"source_original_indices": source.original_indices[rows].tolist(),
                   "source_labels": source.labels[rows].tolist(), "hard_reward": scores.tolist(),
                   "independent_prediction": pred.tolist(), "path_kl": kl.tolist(),
                   "partition": source.name, "all_samples_retained": True}
    return metrics, details


def _all_calls(counters, setup):
    return sum(int(counters.get(k, 0)) for k in ("training_reward_queries", "evaluation_reward_queries", "smooth_reward_evaluations")) + sum(int(v) for v in setup.values())


def _aucs(trace, *, privileged_oracle=False):
    axes = {"training_reward_queries": "training_reward_queries", "all_reward_model_evaluations": "all_reward_queries",
            "optimizer_updates": "optimizer_updates", "training_seconds": "training_seconds", "wall_seconds": "wall_seconds"}
    return {label: {metric: None if privileged_oracle and axis in {"training_reward_queries", "all_reward_queries"}
                   else normalized_auc(trace, axis, metric) for metric in ("reward", "independent_success")}
            for label, axis in axes.items()}


def _match_solver(ctx, section):
    if section["steps"] != ctx.bridge.config["steps"] or float(section["sigma"]) != float(ctx.bridge.config["sigma"]):
        raise ValueError("fine-tuning steps/sigma must exactly match the admitted base EM process")


def _verify_resume(saved, bindings):
    if saved.get("format") != "bridge_mnist_controller_v1":
        raise ValueError("not a workflow controller checkpoint")
    require_research_artifact(saved, "controller")
    for key, value in bindings.items():
        if saved.get(key) != value:
            raise ValueError(f"controller resume {key} mismatch")


def _fit_controller(config, base_path, evaluator_path, task_path, quality_path, output, resume=None, *, use_oracle=False):
    cfg = _config(config, "oracle" if use_oracle else "finetune")
    out = _directory(output, cfg)
    started, prior_wall, trainer = time.perf_counter(), 0.0, None
    trace, records, setup, reference_cache, target_cache = [], [], {}, None, None
    try:
        ctx = _context(cfg, base_path, evaluator_path)
        quality = _admit(ctx, quality_path)
        task = _task(ctx, task_path)
        if task.get("quality_hash") != json_hash(quality):
            raise ValueError("task was frozen under a different quality manifest")
        spec = task["spec"]
        section = cfg["oracle" if use_oracle else "rl"]
        _match_solver(ctx, section)
        reward = FrozenReward(ctx.evaluators.reward, spec)
        source_fit, source_val = _sources(ctx, "fit"), _sources(ctx, "val")
        bindings = {**ctx.bindings, "task_hash": task["task_hash"], "quality_hash": json_hash(quality),
                    "config_hash": json_hash(cfg), "source_pool_fingerprint": source_fit.fingerprint}
        saved = None
        if resume is not None:
            saved = torch.load(resume, map_location="cpu", weights_only=True)
            _verify_resume(saved, bindings)
            reference_cache, target_cache = saved.get("reference_cache"), saved.get("target_cache")
            trace, records = saved["trace"], saved["records"]
            setup, prior_wall = dict(saved["setup_counters"]), float(saved["wall_seconds"])
        else:
            setup = {"calibration_classifier_evaluations": int(task.get("calibration_classifier_evaluations", 0)),
                     "diagnostic_reward_queries": int(task.get("diagnostic_reward_queries", 0)),
                     "quality_reward_classifier_evaluations": int(quality.get("quality_reward_classifier_evaluations", 0)),
                     "reference_filter_reward_queries": 0, "oracle_target_filter_reward_queries": 0}
        reference, reference_cache, queries = _filtered_pool(ctx, spec, "val", reward, cache=reference_cache)
        setup["reference_filter_reward_queries"] += queries
        model_cfg = cfg.get("controller", {"width": 12, "image_channels": 1})
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(section.get("seed", 0)))
            controller = ResidualController(**model_cfg).to(ctx.device)
        if use_oracle:
            target, target_cache, queries = _filtered_pool(ctx, spec, "fit", reward, cache=target_cache, minimum=1)
            setup["oracle_target_filter_reward_queries"] += queries
            trainer = MatchingOracle(ctx.bridge.forward_model, controller, source_fit.states.to(ctx.device),
                                      target.states.to(ctx.device), OracleConfig(**section))
            total_batches, eval_every = int(cfg["batches"]), int(cfg["eval_every"])
        else:
            trainer = Finetuner(ctx.bridge.forward_model, controller, reward, RLConfig(**section),
                decode=state_to_pixels, smooth_reward=reward.smooth if section["method"] == "am" else None)
            total_batches, eval_every = int(section["batches"]), int(section["eval_every"])
        source_rng = torch.Generator().manual_seed(int(section.get("seed", 0))+3)
        if saved is not None:
            trainer.load_state_dict(saved["trainer"])
            source_rng.set_state(saved["source_rng"].cpu())
        trainer.counters.setdefault("evaluation_reward_queries", 0)
        trainer.counters.setdefault("evaluation_transitions", 0)
        first_batch = int(trainer.counters["matching_batches"] if use_oracle else trainer.completed_batches)
        source_states = source_fit.states.to(ctx.device) if not use_oracle else None
        options = cfg.get("evaluation", {"samples": 256})

        def wall():
            return prior_wall + time.perf_counter() - started

        def checkpoint():
            result = {"format": "bridge_mnist_controller_v1", **bindings,
                "config": cfg, "controller_config": model_cfg, "task_spec": spec, "test_only": False,
                "metadata": {"test_only": False, "training_partition": "fit", "selection_partition": "val",
                             "target_examples_visible": use_oracle, "base_seed": ctx.bridge.config["seed"]},
                "trainer": trainer.state_dict(), "source_rng": source_rng.get_state(),
                "trace": trace, "records": records, "setup_counters": setup,
                "reference_cache": reference_cache, "target_cache": target_cache,
                "wall_seconds": wall(), "source_pool": source_fit.summary(),
                "method": "gt_matching" if use_oracle else section["method"]}
            save_torch(out / "controller.pt", result)
            return result

        def assess(index):
            name = "translations_initial.png" if index == 0 else ("translations_final.png" if index == total_batches else None)
            measurements, _ = _evaluation(ctx, controller, reward, source_val, reference, options,
                                          grid_path=out/name if name else None)
            trainer.counters["evaluation_reward_queries"] += measurements["reward_queries"]
            trainer.counters["evaluation_transitions"] += measurements["samples"]*section["steps"]
            trace.append({"batch": index, "partition": "val", "training_reward_queries": trainer.counters["training_reward_queries"],
                "all_reward_queries": _all_calls(trainer.counters, setup), "optimizer_updates": trainer.counters["optimizer_updates"],
                "training_seconds": trainer.counters["training_seconds"], "wall_seconds": wall(),
                "reward": measurements["reward"], "independent_success": measurements["independent_success"], "metrics": measurements})

        if saved is None:
            assess(0)
            checkpoint()
        for index in range(first_batch+1, total_batches+1):
            if use_oracle:
                record = trainer.train_batch()
            else:
                rows = torch.randint(len(source_fit), (section["groups"],), generator=source_rng)
                record = trainer.train_batch(source_states[rows.to(ctx.device)], index)
            records.append(record)
            if index % eval_every == 0 or index == total_batches:
                assess(index)
            checkpoint()
            write_json(out / "updates.json", records)
        if _base_fingerprint(ctx.bridge) != ctx.base_hash:
            raise RuntimeError("reference base changed during controller training")
        final = checkpoint()
        result = {"status": "complete", "method": final["method"], "config": cfg, "test_only": False, **bindings,
            "task_spec": spec, "seed": section["seed"], "base_seed": ctx.bridge.config["seed"],
            "counters": trainer.counters, "setup_counters": setup, "all_reward_model_evaluations": _all_calls(trainer.counters, setup),
            "trace": trace, "auc": _aucs(trace, privileged_oracle=use_oracle), "wall_seconds": wall(),
            "final_metrics": trace[-1]["metrics"] if trace else None,
            "controller_parameters": parameter_count(controller), "source_pool": source_fit.summary(),
            "reference_pool": reference.summary(), "target_pool": target_cache["summary"] if use_oracle else None,
            "selection_partition": "val", "test_used_for_optimization_or_selection": False,
            "data_audit": ctx.data.audit(), "source_distribution_preserved_by_sampling": True,
            "global_endpoint_tilt_guaranteed": False,
            "query_axis_note": "All reward-model evaluations include setup/filter, training hard, validation hard, and privileged smooth calls; oracle query AUC is undefined."}
        write_json(out / "summary.json", result)
        write_json(out / "status.json", {"status": "complete", "test_only": False})
        return result
    except Exception as error:
        _failure(out, error, config=cfg, stage="oracle" if use_oracle else "finetune",
                 counters=None if trainer is None else trainer.counters)
        raise


def finetune(config, base_path, evaluator_path, task_path, quality_path, output, resume=None):
    return _fit_controller(config, base_path, evaluator_path, task_path, quality_path, output, resume, use_oracle=False)


def oracle(config, base_path, evaluator_path, task_path, quality_path, output, resume=None):
    return _fit_controller(config, base_path, evaluator_path, task_path, quality_path, output, resume, use_oracle=True)


def evaluate(config, base_path, evaluator_path, task_path, controller_path, output, partition="test"):
    """Final held-out evaluation; no optimizer or task recalibration exists here."""
    cfg = _config(config)
    out = _directory(output, cfg)
    try:
        if partition not in {"val", "test"}:
            raise ValueError("evaluation partition must be val or test")
        ctx = _context(cfg, base_path, evaluator_path)
        task = _task(ctx, task_path)
        reward = FrozenReward(ctx.evaluators.reward, task["spec"])
        source = _sources(ctx, partition)
        reference, _, filter_calls = _filtered_pool(ctx, task["spec"], partition, reward)
        controller, method = None, "base"
        actual_seed, training_config = None, None
        training_counters = {"training_reward_queries": 0, "optimizer_updates": 0}
        if controller_path is not None:
            saved = torch.load(controller_path, map_location="cpu", weights_only=True)
            _verify_resume(saved, {**ctx.bindings, "task_hash": task["task_hash"]})
            if saved.get("task_spec") != task["spec"]:
                raise ValueError("controller frozen-task specification differs")
            controller = ResidualController(**saved["controller_config"]).to(ctx.device)
            controller.load_state_dict(saved["trainer"]["controller"])
            controller.eval().requires_grad_(False)
            method = saved["method"]
            actual_seed = saved["trainer"]["config"]["seed"]
            training_config = saved["config"]
            training_counters = saved["trainer"]["counters"]
        metrics, outcomes = _evaluation(ctx, controller, reward, source, reference, cfg.get("evaluation", {"samples": 256}),
                                        grid_path=out / "translations.png", outcomes=True)
        result = {"status": "complete", "kind": "evaluation", "method": method, "test_only": False,
            **ctx.bindings, "task_hash": task["task_hash"], "task_spec": task["spec"], "config": cfg,
            "seed": actual_seed, "training_config": training_config, "training_counters": training_counters,
            "partition": partition, "metrics": metrics, "evaluation_reward_queries": metrics["reward_queries"],
            "reference_filter_reward_queries": filter_calls, "optimizer_updates": 0,
            "base_seed": ctx.bridge.config["seed"], "all_samples_retained": True, "data_audit": ctx.data.audit()}
        write_json(out / "evaluation.json", result)
        write_json(out / "outcomes.json", outcomes)
        write_json(out / "status.json", {"status": "complete", "partition": partition, "test_only": False})
        return result
    except Exception as error:
        _failure(out, error, config=cfg, stage="evaluation")
        raise
