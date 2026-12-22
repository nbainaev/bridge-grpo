"""Standalone JSON experiment configurations and non-executing budget plans."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


KINDS = {"evaluators", "pretrain", "task", "finetune", "oracle", "suite"}
METHODS = {"grpo_loo", "ea_grpo", "ea_then_grpo", "dpok", "flow_grpo", "ram_local", "am"}


def _integer(value: Any, name: str, minimum: int = 1) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _positive(value: Any, name: str, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")


def _classes(value: Any, name: str) -> None:
    if not isinstance(value, list) or not value or len(set(value)) != len(value):
        raise ValueError(f"{name} must be a nonempty list of unique digit labels")
    for label in value:
        _integer(label, name, 0)
        if label > 9:
            raise ValueError(f"{name} digits must be in [0,9]")


def _partitions(value: Any, prefix: str = "") -> None:
    """Reject held-out data in every explicitly named optimization partition."""
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else key
            if key in {"train_partition", "fit_partition", "source_partition", "target_partition"} and child != "fit":
                raise ValueError(f"{name}: optimizer inputs must use FIT only")
            if key == "calibration_partition" and child != "val":
                raise ValueError(f"{name}: calibration must use VAL, never TEST")
            if key in {"selection_partition", "checkpoint_selection_partition"} and child != "val":
                raise ValueError(f"{name}: selection must use VAL")
            if key == "test_only" and not isinstance(child, bool):
                raise ValueError(f"{name} must be a boolean")
            _partitions(child, name)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _partitions(child, f"{prefix}[{i}]")


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    try:
        json.dumps(config, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ValueError("config must contain finite JSON values") from error
    if config.get("schema_version") != 1 or isinstance(config.get("schema_version"), bool):
        raise ValueError("schema_version must equal 1")
    kind = config.get("kind")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    _partitions(config)
    if kind != "suite":
        data = config.get("data", {})
        if not isinstance(data.get("root"), str) or not data["root"]:
            raise ValueError("data.root is required")
        _integer(data.get("split_seed"), "data.split_seed", 0)
        _integer(data.get("image_size"), "data.image_size", 8)
        if data["image_size"] % 4:
            raise ValueError("data.image_size must be divisible by 4")
        fraction = data.get("val_fraction")
        _positive(fraction, "data.val_fraction")
        if fraction >= 0.5:
            raise ValueError("data.val_fraction must be below 0.5")
    if kind == "evaluators":
        section = config.get("evaluators", {})
        for key in ("steps", "batch_size", "width", "feature_dim", "eval_every", "feature_samples", "projections"):
            _integer(section.get(key), f"evaluators.{key}")
        _positive(section.get("lr"), "evaluators.lr")
        if config.get("train_partition") != "fit" or config.get("selection_partition") != "val":
            raise ValueError("evaluators require FIT optimization and VAL selection")
    elif kind == "pretrain":
        _classes(config.get("source_classes"), "source_classes")
        _classes(config.get("target_classes"), "target_classes")
        if config.get("initialization") != "random":
            raise ValueError("pretrain initialization must be random; no pretrained SB-Flow base")
        if config.get("pretrained_checkpoint") or config.get("checkpoint"):
            raise ValueError("pretraining from external weights is not configured; use exact resume explicitly")
        if config.get("source_partition") != "fit" or config.get("target_partition") != "fit":
            raise ValueError("DSBM endpoint distributions must use FIT")
        section = config.get("dsbm", {})
        for key in ("steps", "cycles", "updates_per_projection", "batch_size", "cache_size", "rollout_batch_size"):
            _integer(section.get(key), f"dsbm.{key}")
        _integer(section.get("cache_refresh_updates"), "dsbm.cache_refresh_updates", 0)
        if section.get("first_projection_updates") is not None:
            _integer(section["first_projection_updates"], "dsbm.first_projection_updates")
        for key in ("sigma", "lr", "grad_clip"):
            _positive(section.get(key), f"dsbm.{key}")
        if section.get("loss_weighting") not in {"none", "endpoint"}:
            raise ValueError("dsbm.loss_weighting must be explicit")
        if section.get("initial_coupling", "independent") != "independent":
            raise ValueError("this configuration implements DSBM-IMF independent initialization")
        model = section.get("model", {})
        for key in ("image_channels", "base_channels", "time_dim"):
            _integer(model.get(key), f"dsbm.model.{key}")
        if model["image_channels"] != 1 or model["base_channels"] < 2:
            raise ValueError("MNIST requires image_channels=1 and base_channels>=2")
        if model["time_dim"] < 4 or model["time_dim"] % 2:
            raise ValueError("time_dim must be even and >=4")
        for key, val in config.get("quality", {}).items():
            _positive(val, f"quality.{key}", allow_zero=True)
    elif kind == "task":
        _classes(config.get("target_classes"), "target_classes")
        if config.get("calibration_partition") != "val":
            raise ValueError("task calibration_partition must be val")
        attr = config.get("attribute", {})
        if attr.get("kind") not in {"ink", "slant", "none"}:
            raise ValueError("attribute.kind must be ink, slant, or none")
        mode = attr.get("threshold_mode")
        if attr["kind"] == "none":
            if mode != "none":
                raise ValueError("attribute none must have threshold_mode none")
        elif mode == "base_quantile":
            q = attr.get("quantile")
            _positive(q, "attribute.quantile")
            if q >= 1:
                raise ValueError("attribute.quantile must lie strictly inside (0,1)")
        elif mode == "fixed":
            value = attr.get("threshold")
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("fixed attribute threshold must be finite")
        else:
            raise ValueError("attribute threshold_mode must be base_quantile or fixed")
        calibration = config.get("calibration", {})
        for key in ("samples", "groups", "group_size", "min_accepted"):
            _integer(calibration.get(key), f"calibration.{key}")
        _integer(calibration.get("seed"), "calibration.seed", 0)
        if calibration["group_size"] < 2:
            raise ValueError("calibration group size must be >=2")
        if config.get("reward", {}).get("kind") != "terminal_binary":
            raise ValueError("tasks must declare strictly terminal binary reward")
        if config.get("reward", {}).get("intermediate_rewards") is not False:
            raise ValueError("intermediate task rewards must be explicitly disabled")
        if "class_confidence" in config.get("reward", {}):
            raise ValueError("the frozen class criterion is argmax only; remove unused class_confidence")
    elif kind == "finetune":
        section = config.get("rl", {})
        # Keep schema aligned with the actual runner, without importing it here.
        if section.get("method") not in METHODS:
            raise ValueError("unknown RL method")
        for key in ("steps", "groups", "group_size", "batches", "epochs", "time_samples", "eval_every", "vjp_batch_size"):
            _integer(section.get(key), f"rl.{key}")
        if section["group_size"] < 2 or section["time_samples"] > section["steps"]:
            raise ValueError("invalid group_size or time_samples")
        if section["method"] in {"ea_grpo", "ea_then_grpo"} and section["group_size"] != 8:
            raise ValueError("EA protocol requires four pilots plus four proposals")
        for key in ("sigma", "beta", "lr", "grad_clip"):
            _positive(section.get(key), f"rl.{key}")
        clip = section.get("clip_ratio")
        _positive(clip, "rl.clip_ratio")
        if clip >= 1:
            raise ValueError("rl.clip_ratio must be <1")
        _integer(config.get("evaluation", {}).get("samples"), "evaluation.samples")
        if config.get("base_direction") != "forward" or config.get("source_partition") != "fit":
            raise ValueError("fine-tuning uses forward base and FIT source")
        if config.get("target_examples_visible") is not False:
            raise ValueError("RL must not receive target examples")
        expected = "smooth_terminal_privileged" if section["method"] == "am" else "binary_terminal_only"
        if config.get("reward_access") != expected:
            raise ValueError(f"reward_access must be {expected} for this method")
    elif kind == "oracle":
        section = config.get("oracle", {})
        for key in ("steps", "batch_size", "epochs"):
            _integer(section.get(key), f"oracle.{key}")
        for key in ("sigma", "lr", "grad_clip"):
            _positive(section.get(key), f"oracle.{key}")
        for key in ("batches", "eval_every"):
            _integer(config.get(key), key)
        if config.get("source_partition") != "fit" or config.get("target_partition") != "fit":
            raise ValueError("oracle accepts only FIT samples")
        if config.get("target_examples_visible") is not True or config.get("privileged") is not True:
            raise ValueError("oracle must declare its privileged target access")
    elif kind == "suite":
        for key in ("base_seeds", "rl_seeds"):
            seeds = config.get(key)
            if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
                raise ValueError(f"{key} must list distinct seeds")
            for seed in seeds:
                _integer(seed, key, 0)
        for key in ("pretrains", "tasks", "finetunes", "oracles"):
            paths = config.get(key)
            if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p.endswith(".json") for p in paths):
                raise ValueError(f"{key} must contain JSON config paths")
    return config


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    return validate_config(config)


def budget_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Pure arithmetic planning: never loads data, weights, or launches work."""
    validate_config(config)
    kind = config["kind"]
    plan = dict(status="plan_only", kind=kind, name=config.get("name"),
                experiments_executed=False, wall_time_prediction=None,
                note="Proposed, unvalidated settings; wall time and success require an actual run.")
    if kind == "pretrain":
        c = config["dsbm"]
        projections = 2*c["cycles"]
        initial = c.get("first_projection_updates") or c["updates_per_projection"]
        total_updates = initial + (projections-1)*c["updates_per_projection"]
        refresh = c["cache_refresh_updates"]
        first_caches = 1 if not refresh else math.ceil(initial/refresh)
        other_caches = 1 if not refresh else math.ceil(c["updates_per_projection"]/refresh)
        rollout_trajectories = (projections-1)*other_caches*c["cache_size"]
        plan.update(projections=projections, optimizer_updates=total_updates,
                    regression_examples=total_updates*c["batch_size"],
                    endpoint_cache_builds=first_caches+(projections-1)*other_caches,
                    rollout_trajectories=rollout_trajectories,
                    rollout_drift_evaluations=rollout_trajectories*c["steps"],
                    training_reward_queries=0)
    elif kind == "finetune":
        c = config["rl"]
        trajectories = c["groups"]*c["group_size"]*c["batches"]
        evaluations = 1+math.ceil(c["batches"]/c["eval_every"])
        plan.update(method=c["method"], training_reward_queries=trajectories,
                    rollout_trajectories=trajectories, rollout_transitions=trajectories*c["steps"],
                    optimizer_updates=c["batches"]*c["epochs"],
                    evaluation_calls=evaluations,
                    evaluation_reward_queries=evaluations*config["evaluation"]["samples"],
                    intermediate_task_rewards=0,
                    additional_privileged_access="smooth terminal gradients" if c["method"] == "am" else None,
                    smooth_reward_queries=trajectories if c["method"] == "am" else 0,
                    caveat="Equal queries and updates do not imply equal FLOPs; adjoint VJPs are extra and logged at runtime.")
    elif kind == "oracle":
        c = config["oracle"]
        plan.update(optimizer_updates=config["batches"]*c["epochs"],
                    target_sample_exposures=config["batches"]*c["batch_size"],
                    source_sample_exposures=config["batches"]*c["batch_size"],
                    training_reward_queries=0, privileged=True,
                    caveat="Oracle sees real subtype FIT examples; it is not information-matched to RL.")
    elif kind == "evaluators":
        c = config["evaluators"]
        plan.update(classifiers=2, optimizer_updates=2*c["steps"],
                    labeled_fit_sample_exposures=2*c["steps"]*c["batch_size"],
                    checkpoint_selection_partition="val")
    elif kind == "task":
        c = config["calibration"]
        plan.update(threshold_calibration_samples=c["samples"],
                    rare_success_diagnostic_samples=c["groups"]*c["group_size"],
                    calibration_partition="val", threshold_fixed_after_calibration=True)
    else:
        plan.update(base_seeds=config["base_seeds"], rl_seeds=config["rl_seeds"],
                    configurations={key: len(config[key]) for key in ("pretrains", "tasks", "finetunes", "oracles")},
                    expansion=config.get("seed_design", "nested"))
    return plan
