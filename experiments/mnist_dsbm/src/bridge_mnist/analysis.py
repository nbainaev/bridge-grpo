"""Summarize explicit future run records without executing any models.

Exact base/task/data/evaluator bindings and VAL/TEST partitions define separate
strata. Finite outliers, missing inputs, failed attempts, and ambiguous duplicate
seeds remain visible. Sample SD is conditional controller-seed variability,
not an across-base confidence interval. See ``summarize_runs`` for outputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


BINDINGS = ("base_hash", "task_hash", "data_hash", "evaluator_hash")
AXES = {"training_reward_queries": "training_reward_queries",
        "all_reward_model_evaluations": "all_reward_queries",
        "optimizer_updates": "optimizer_updates", "training_seconds": "training_seconds",
        "wall_seconds": "wall_seconds"}


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clean(value: Any, invalid: list[str], path: str = "") -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        invalid.append(path)
        return None
    if isinstance(value, dict):
        return {key: _clean(item, invalid, f"{path}.{key}" if path else key) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item, invalid, f"{path}[{i}]") for i, item in enumerate(value)]
    return value


def _flatten(value: dict, prefix: str = "") -> dict:
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(_flatten(item, name))
        elif _number(item) or item is None:
            result[name] = item
    return result


def _variant(config: dict) -> str:
    cfg = copy.deepcopy(config)
    cfg.pop("seed", None)
    for section in ("rl", "oracle"):
        if isinstance(cfg.get(section), dict):
            cfg[section].pop("seed", None)
    return _digest(cfg)


def _stats(values: list[float], expected: int) -> dict:
    result = {"n": len(values), "n_missing": expected-len(values), "mean": None,
              "sample_sd": None, "min": None, "max": None}
    if not values:
        return result
    result.update(min=min(values), max=max(values))
    for name, function in (("mean", statistics.mean), ("sample_sd", statistics.stdev)):
        if name == "sample_sd" and len(values) < 2:
            continue
        try:
            value = function(values)
            if not math.isfinite(value):
                raise OverflowError("nonrepresentable aggregate")
            result[name] = value
        except (OverflowError, ValueError):
            result.setdefault("numeric_limits", []).append(name)
    return result


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _read_case(name: str, index: int) -> dict:
    path = Path(name)
    if path.is_dir():
        path /= "summary.json"
    case = {"input_index": index, "input_path": name, "path": str(path.resolve()),
            "status": "missing", "errors": [], "warnings": [], "values": {}, "horizons": {},
            "budget": {}, "evaluation_schedule": [], "test_only": None,
            "partition": None, "outlier_dropped": False}
    status_path = path.with_name("status.json")
    sidecar = None
    if path.name in {"summary.json", "evaluation.json"} and status_path.is_file():
        try:
            sidecar = _load_json(status_path)
        except (OSError, UnicodeError, ValueError) as error:
            case["errors"].append(f"invalid status sidecar: {error}")
    if not path.exists():
        if sidecar is None:
            case["errors"].append("explicitly requested input is missing")
            return case
        case["summary_missing"] = True
        payload = sidecar
    else:
        try:
            payload = _load_json(path)
        except (OSError, UnicodeError, ValueError) as error:
            case.update(status="invalid", errors=[f"cannot read JSON: {type(error).__name__}: {error}"])
            return case
    nonfinite: list[str] = []
    payload = _clean(payload, nonfinite)
    case["content_hash"] = _digest(payload)
    case["declared_status"] = payload.get("status")
    case["status"] = "complete" if payload.get("status") == "complete" else "failed"
    if sidecar is not None:
        sidecar = _clean(sidecar, nonfinite, "status_sidecar")
        case["latest_status_record"] = sidecar
        if sidecar.get("status") != "complete":
            case["status"] = "failed"
            case["stale_summary_overridden"] = path.exists() and payload.get("status") == "complete"
            case["errors"].append(f"latest status sidecar: {sidecar.get('status')}: {sidecar.get('error', '')}")
    history_path = path.with_name("failure_history.json")
    if path.name in {"summary.json", "evaluation.json"} and history_path.is_file():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            historical_nonfinite: list[str] = []
            case["failure_history"] = _clean(history, historical_nonfinite, "failure_history")
            if historical_nonfinite:
                case["historical_nonfinite_fields"] = historical_nonfinite
        except (OSError, UnicodeError, ValueError) as error:
            case["warnings"].append(f"invalid failure history: {error}")
    if case["status"] == "failed":
        case["failure"] = {key: payload.get(key) for key in ("stage", "error_type", "error")}
        if payload.get("error"):
            case["errors"].append(str(payload["error"]))
    for key in (*BINDINGS, "method", "seed", "base_seed", "test_only"):
        case[key] = payload.get(key)
    config = payload.get("config", {})
    if payload.get("kind") == "evaluation" and isinstance(payload.get("training_config"), dict):
        config = payload["training_config"]
    if not isinstance(config, dict):
        config = {}
        case["errors"].append("config is not an object")
    case["config_variant"] = _variant(config)
    case["reward_access"] = payload.get("reward_access", config.get("reward_access"))
    case["privileged"] = bool(config.get("privileged") or case.get("method") in {"am", "gt_matching"})
    case["counters"] = payload.get("counters", {})
    case["setup_counters"] = payload.get("setup_counters", {})
    task = payload.get("task_spec")
    case["task_spec_matches_hash"] = isinstance(task, dict) and _digest(task) == case.get("task_hash")
    case["task_name"] = task.get("name") if isinstance(task, dict) else None
    case["task_attribute"] = task.get("attribute") if isinstance(task, dict) else None
    case["task_target_classes"] = task.get("target_classes") if isinstance(task, dict) else None
    _extract_metrics(case, payload)
    if nonfinite:
        case["nonfinite_fields"] = nonfinite
        case["errors"].append("nonfinite fields retained as null; performance aggregation is invalid")
    if case["status"] == "complete":
        _validate_complete(case, task)
        if case["errors"]:
            case["status"] = "invalid"
    return case


def _extract_metrics(case: dict, payload: dict) -> None:
    trace = payload.get("trace", [])
    if not isinstance(trace, list) or any(not isinstance(row, dict) for row in trace):
        case["errors"].append("trace must contain metric objects")
        trace = []
    last = trace[-1] if trace else {}
    evaluation = payload.get("kind") == "evaluation"
    case["record_kind"] = "evaluation" if evaluation else "training_summary"
    if evaluation:
        final = payload.get("metrics", {})
        case["partition"] = payload.get("partition")
    else:
        final = payload.get("final_metrics") or last.get("metrics", {})
        case["partition"] = payload.get("final_partition", last.get("partition", payload.get("selection_partition")))
    if not isinstance(final, dict):
        final = {}
    final = {key: item for key, item in final.items() if _number(item) or item is None}
    for key in ("reward", "independent_success"):
        if key in last:
            final[key] = last[key]
    case["values"] = _flatten(final, "final")
    auc = payload.get("auc", {})
    if isinstance(auc, dict):
        case["values"].update(_flatten(auc, "auc"))
    for axis, field in AXES.items():
        xs = [row.get(field) for row in trace]
        if xs and all(_number(x) for x in xs):
            if any(b < a for a, b in zip(xs, xs[1:])):
                case["errors"].append(f"trace axis {field} is not ordered")
            case["horizons"][axis] = [xs[0], xs[-1]]
    counters = payload.get("training_counters", payload.get("controller_training_counters", {})) if evaluation else case["counters"]
    counters = counters if isinstance(counters, dict) else {}
    case["budget"] = {
        "training_reward_queries": last.get("training_reward_queries", counters.get("training_reward_queries")),
        "optimizer_updates": last.get("optimizer_updates", counters.get("optimizer_updates")),
        "evaluation_samples": final.get("samples"),
    }
    if evaluation and case.get("method") == "base":
        case["budget"].update(training_reward_queries=0, optimizer_updates=0)
    case["evaluation_schedule"] = [[row.get("training_reward_queries"), row.get("optimizer_updates")] for row in trace]


def _validate_complete(case: dict, task: Any) -> None:
    if not isinstance(case["test_only"], bool):
        case["errors"].append("explicit boolean test_only provenance required")
    for key in BINDINGS:
        if not isinstance(case.get(key), str) or not case[key]:
            case["errors"].append(f"missing {key}")
    if not isinstance(case.get("method"), str) or not case["method"]:
        case["errors"].append("missing method")
    if case.get("method") != "base" and (not isinstance(case.get("seed"), int) or isinstance(case.get("seed"), bool)):
        case["errors"].append("actual controller seed required; never inferred from an evaluation config")
    if not isinstance(task, dict) or _digest(task) != case.get("task_hash"):
        case["errors"].append("task_spec missing or inconsistent with task_hash")
    if case["partition"] not in {"val", "test"}:
        case["errors"].append("metric partition must be explicit VAL or TEST")
    if not any(_number(value) for name, value in case["values"].items() if name.startswith("final.")):
        case["errors"].append("no finite final logged metrics")
    if case["record_kind"] == "training_summary":
        for key in ("training_reward_queries", "optimizer_updates"):
            if not _number(case["budget"].get(key)) or case["budget"][key] < 0:
                case["errors"].append(f"missing/invalid actual {key} budget")


def _stratum(case: dict) -> tuple | None:
    if case["status"] == "invalid" or not case.get("task_spec_matches_hash"):
        return None
    if not isinstance(case.get("method"), str):
        return None
    if case.get("base_seed") is not None and (not isinstance(case["base_seed"], int) or isinstance(case["base_seed"], bool)):
        return None
    if not all(isinstance(case.get(key), str) and case[key] for key in BINDINGS):
        return None
    if not isinstance(case.get("test_only"), bool) or case.get("partition") not in {"val", "test"}:
        return None
    return tuple(case[key] for key in BINDINGS) + (case["test_only"], case["partition"], case.get("base_seed"))


def _cohort(case: dict) -> tuple:
    return (case.get("method"), case.get("config_variant"), _digest(case["budget"]),
            _digest(case.get("evaluation_schedule", [])))


def _method_summary(cases: list[dict]) -> dict:
    available = [case for case in cases if case["status"] == "complete"]
    names = sorted({key for case in available for key in case["values"]})
    metrics = {}
    for name in names:
        values = [case["values"][name] for case in available if _number(case["values"].get(name))]
        metrics[name] = _stats(values, len(available))
        if name.startswith("auc."):
            axis = name.split(".")[1]
            horizons = [case["horizons"].get(axis) for case in available if _number(case["values"].get(name))]
            metrics[name]["common_horizon"] = bool(horizons and None not in horizons and all(h == horizons[0] for h in horizons))
            metrics[name]["horizons"] = horizons
    first = cases[0]
    return {"method": first.get("method"), "config_variant": first.get("config_variant"),
            "budget": first["budget"], "evaluation_schedule": first.get("evaluation_schedule", []),
            "reward_access": first.get("reward_access"), "privileged": first.get("privileged", False),
            "status_counts": dict(Counter(case["status"] for case in cases)),
            "controller_seeds": [case["seed"] for case in available],
            "run_inputs": [case["input_index"] for case in cases], "metrics": metrics}


def _paired(cases: list[dict], cohorts: dict) -> list[dict]:
    baseline = [case for case in cases if case["status"] == "complete" and case.get("method") == "grpo_loo"]
    results = []
    for key, members in cohorts.items():
        if key[0] == "grpo_loo":
            continue
        matched, skipped = defaultdict(list), []
        for case in members:
            if case["status"] != "complete":
                skipped.append({"input_index": case["input_index"], "reason": case["status"]})
                continue
            candidates = [b for b in baseline if b["seed"] == case["seed"]]
            known_budget = all(_number(case["budget"].get(k)) for k in ("training_reward_queries", "optimizer_updates", "evaluation_samples"))
            compatible = [b for b in candidates if known_budget and b["budget"] == case["budget"]
                          and b["evaluation_schedule"] == case["evaluation_schedule"]]
            if len(compatible) != 1:
                reason = "missing GRPO seed" if not candidates else "unknown/different budget or schedule" if not compatible else "ambiguous GRPO configuration"
                skipped.append({"input_index": case["input_index"], "seed": case["seed"], "reason": reason})
                continue
            matched[compatible[0]["config_variant"]].append((case, compatible[0]))
        if not matched:
            matched[""] = []
        for variant, pairs in matched.items():
            names = sorted({name for pair in pairs for case in pair for name in case["values"]})
            metrics = {}
            for name in names:
                deltas, horizon_skips = [], 0
                for case, reference in pairs:
                    a, b = case["values"].get(name), reference["values"].get(name)
                    if not _number(a) or not _number(b):
                        continue
                    if name.startswith("auc."):
                        axis = name.split(".")[1]
                        h1, h0 = case["horizons"].get(axis), reference["horizons"].get(axis)
                        if h1 is None or h0 is None or h1 != h0:
                            horizon_skips += 1
                            continue
                    delta = a-b
                    if math.isfinite(delta):
                        deltas.append(delta)
                metrics[name] = _stats(deltas, len(pairs))
                if horizon_skips:
                    metrics[name]["auc_horizon_mismatches"] = horizon_skips
            results.append({"method": key[0], "config_variant": key[1], "baseline_method": "grpo_loo",
                            "baseline_config_variant": variant or None, "difference": "method minus GRPO-LOO",
                            "n_matched_runs": len(pairs), "controller_seeds": [case["seed"] for case, _ in pairs],
                            "matched_run_inputs": [[case["input_index"], base["input_index"]] for case, base in pairs],
                            "skipped_runs": skipped, "metrics": metrics})
    return results


def _markdown(result: dict) -> str:
    def show(value: Any) -> str:
        if value is None:
            return "undefined"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["# Run-summary analysis", "", result["evidence_notice"], "",
             "No training or model evaluation was executed by this command.", "",
             "Sample SD uses ddof=1 and is undefined for n<2. It describes controller seeds conditional "
             "on an exact frozen base/task, not uncertainty across pretraining seeds. No confidence "
             "intervals are computed. Finite outliers remain included.", "",
             "## Input inventory", "", "| Input | Status | Method | Seed | Error / note |",
             "|---|---|---|---|---|"]
    for case in result["runs"]:
        cells = [case["input_path"], case["status"], case.get("method"), case.get("seed"), "; ".join(case["errors"])]
        lines.append("| " + " | ".join(map(show, cells)) + " |")
    if not result["runs"]:
        lines.append("| none supplied | missing evidence | — | — | No experimental results |")
    for i, stratum in enumerate(result["strata"], 1):
        lines += ["", f"## Stratum {i}: {show(stratum['task_name'])}", "",
                  f"Base hash: `{stratum['base_hash']}`; base seed: {show(stratum['base_seed'])}.", "",
                  f"Task hash: `{stratum['task_hash']}`; metric partition: **{stratum['partition']}**; "
                  f"test-only: **{stratum['test_only']}**.", "",
                  f"Frozen criterion: `{json.dumps(stratum['task_attribute'], sort_keys=True)}`.", "",
                  "The final score is the last logged point in that partition; a VAL training curve is "
                  "not a TEST result. Resource/configuration cohorts remain separate.", "",
                  "| Method / variant | Hard queries | Updates | Complete | Other statuses |",
                  "|---|---:|---:|---:|---|"]
        for cohort in stratum["methods"]:
            counts = cohort["status_counts"]
            other = {key: value for key, value in counts.items() if key != "complete"}
            cells = [f"{cohort['method']} / {cohort['config_variant'][:10]}",
                     cohort["budget"].get("training_reward_queries"), cohort["budget"].get("optimizer_updates"),
                     counts.get("complete", 0), other]
            lines.append("| " + " | ".join(map(show, cells)) + " |")
        lines += ["", "| Method / variant | Metric | n | Mean | Sample SD | Min | Max |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for cohort in stratum["methods"]:
            for name, stats in cohort["metrics"].items():
                cells = [f"{cohort['method']} / {cohort['config_variant'][:10]}", name,
                         stats["n"], stats["mean"], stats["sample_sd"], stats["min"], stats["max"]]
                lines.append("| " + " | ".join(map(show, cells)) + " |")
        lines += ["", "AUC is normalized by its recorded interval. Unequal-horizon entries are descriptive "
                  "only (`common_horizon=false` in JSON); paired AUC excludes unmatched horizons. "
                  "Oracle training-query AUC is undefined.", "", "### Paired differences versus GRPO-LOO", "",
                  "Pairs match exact bindings, controller seed, actual hard-query/update budgets, evaluation "
                  "sample count, and schedule. AM/oracle retain their privileged information access.", "",
                  "| Method | Metric | n pairs | Mean difference | Sample SD | Min | Max |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for pair in stratum["paired_vs_grpo_loo"]:
            for name, stats in pair["metrics"].items():
                cells = [pair["method"], name, stats["n"], stats["mean"], stats["sample_sd"], stats["min"], stats["max"]]
                lines.append("| " + " | ".join(map(show, cells)) + " |")
            if pair["skipped_runs"]:
                lines += ["", f"Skipped pairs for {pair['method']}: `{json.dumps(pair['skipped_runs'], sort_keys=True)}`."]
    lines += ["", "## Limits", "",
              "Missing paths and failure sidecars without enough identity metadata remain unassigned; "
              "filenames are not used to invent method/seed identities. Available-case statistics do not "
              "impute failures as successes or zeros. Repeated files add no independent seeds. Conflicting "
              "records for one run identity are flagged, not selected by performance. A failed latest "
              "status overrides a stale complete summary; failure history is retained. Scores are never "
              "pooled across base or task hashes.", ""]
    return "\n".join(lines)


def summarize_runs(paths: list[str], output: str) -> dict:
    """Write analysis.json, analysis.md, runs.csv, and statistics.csv.

    ``paths`` explicitly lists summary/evaluation files or existing run
    directories. Missing inputs remain visible; siblings status.json and
    failure_history.json are checked to avoid accepting stale successful
    summaries after failed reruns. No unrequested runs are discovered, and
    no training/evaluation jobs are launched. Test fixtures are labeled.
    """
    if not isinstance(paths, list) or any(not isinstance(path, str) or not path for path in paths):
        raise ValueError("paths must explicitly list nonempty file/directory strings")
    cases = [_read_case(path, i) for i, path in enumerate(paths)]
    seen_paths, identities = {}, defaultdict(list)
    for case in cases:
        if case["path"] in seen_paths:
            case["status"] = "duplicate"
            case["errors"].append(f"repeated input path; first input is {seen_paths[case['path']]}")
            continue
        seen_paths[case["path"]] = case["input_index"]
        if case["status"] == "complete":
            identity = (_stratum(case), case["method"], case["config_variant"], case["seed"])
            identities[identity].append(case)
    for duplicates in identities.values():
        if len(duplicates) < 2:
            continue
        identical = len({case["content_hash"] for case in duplicates}) == 1
        for case in duplicates[1:] if identical else duplicates:
            case["status"] = "duplicate" if identical else "ambiguous"
            case["errors"].append("duplicate run content" if identical else "conflicting records for one seed/configuration identity")
    groups = defaultdict(list)
    for case in cases:
        key = _stratum(case)
        if key is not None:
            groups[key].append(case)
    strata = []
    for members in groups.values():
        first, cohorts = members[0], defaultdict(list)
        for case in members:
            cohorts[_cohort(case)].append(case)
        strata.append({**{name: first.get(name) for name in (*BINDINGS, "base_seed", "test_only", "partition", "task_name", "task_attribute")},
                       "methods": [_method_summary(items) for items in cohorts.values()],
                       "paired_vs_grpo_loo": _paired(members, cohorts)})
    markers = {case["test_only"] for case in cases if isinstance(case.get("test_only"), bool)}
    if markers == {True}:
        notice = "**TEST-ONLY FIXTURES: these aggregates are software-test outputs, not experimental evidence.**"
    elif True in markers:
        notice = "Test-only and research-marked records are present; their strata remain separate."
    elif False in markers:
        notice = "Aggregation of the explicitly supplied research-marked records; no new experiments were run."
    else:
        notice = "No verified research results supplied. Missing or invalid inputs are retained explicitly."
    hierarchy = defaultdict(lambda: {"base_seed": None, "task_hashes": set(), "controller_seeds": set()})
    for case in cases:
        if case["status"] == "complete":
            entry = hierarchy[(case["base_hash"], case["test_only"])]
            entry["base_seed"] = case.get("base_seed")
            entry["task_hashes"].add(case["task_hash"])
            if case["seed"] is not None:
                entry["controller_seeds"].add(case["seed"])
    result = {"format": "bridge_mnist_analysis_v1", "status": "analysis_only",
              "experiments_executed_by_summarizer": False,
              "test_only": True if markers == {True} else False if markers == {False} else None,
              "evidence_notice": notice, "status_counts": dict(Counter(case["status"] for case in cases)),
              "observational_unit": "controller seed conditional on exact base/task/evaluator/data bindings",
              "cross_base_statistics": None, "confidence_intervals": None,
              "uncertainty": "sample SD (ddof=1); n<2 undefined; no pooling across base checkpoints",
              "base_hierarchy": [{"base_hash": key[0], "test_only": key[1], "base_seed": value["base_seed"],
                                  "task_hashes": sorted(value["task_hashes"]),
                                  "controller_seeds": sorted(value["controller_seeds"])} for key, value in hierarchy.items()],
              "runs": cases, "strata": strata}
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "analysis.md").write_text(_markdown(result), encoding="utf-8")
    _write_csvs(destination, cases, strata)
    return result


def _write_csvs(destination: Path, cases: list[dict], strata: list[dict]) -> None:
    columns = ["input_index", "input_path", "status", "declared_status", "method", "seed", "base_seed",
               *BINDINGS, "partition", "test_only", "errors"]
    metric_names = sorted({name for case in cases for name in case["values"]})
    with (destination / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns + metric_names)
        writer.writeheader()
        for case in cases:
            row = {key: case.get(key) for key in columns}
            row["errors"] = "; ".join(case["errors"])
            writer.writerow({**row, **case["values"]})
    with (destination / "statistics.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["kind", "base_hash", "task_hash", "partition", "test_only", "method", "config_variant",
                  "metric", "n", "n_missing", "mean", "sample_sd", "min", "max"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for stratum in strata:
            for kind, entries in (("method", stratum["methods"]), ("paired_difference", stratum["paired_vs_grpo_loo"])):
                for entry in entries:
                    for metric, stats in entry["metrics"].items():
                        row = {key: stratum[key] for key in ("base_hash", "task_hash", "partition", "test_only")}
                        row.update(kind=kind, method=entry["method"], config_variant=entry["config_variant"], metric=metric)
                        row.update({key: stats[key] for key in ("n", "n_missing", "mean", "sample_sd", "min", "max")})
                        writer.writerow(row)
