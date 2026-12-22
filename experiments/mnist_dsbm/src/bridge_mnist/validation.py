"""Pure, fail-closed validation of base-quality records.

No model execution, artifact loading, downloads, or training occur here.
The caller supplies actual validation measurements and their artifact hashes.
A passing record is an admission rule, not a proof of exact SB marginals.
"""
from __future__ import annotations

import copy
import math
from numbers import Real
from typing import Any


THRESHOLD_KEYS = frozenset({
    "min_samples", "min_class_accuracy", "max_class_gap", "max_sw1_ratio",
    "max_sw1_floor", "max_clip_mae", "max_class_mass_tv", "min_evaluator_accuracy",
})


def _finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_thresholds(thresholds: dict) -> None:
    if not isinstance(thresholds, dict):
        raise ValueError("quality thresholds must be a mapping")
    missing = THRESHOLD_KEYS - thresholds.keys()
    if missing:
        raise ValueError(f"missing quality thresholds: {sorted(missing)}")
    n = thresholds["min_samples"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("min_samples must be a positive integer")
    for key in THRESHOLD_KEYS - {"min_samples"}:
        value = thresholds[key]
        if not _finite_number(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("min_class_accuracy", "max_class_gap", "max_class_mass_tv", "min_evaluator_accuracy"):
        if thresholds[key] > 1:
            raise ValueError(f"{key} must lie in [0,1]")


def quality_gate(metrics: dict, thresholds: dict) -> dict:
    """Evaluate both directions and the frozen evaluator on VAL measurements.

    Malformed thresholds are configuration errors and raise ``ValueError``.
    Missing/invalid measurements yield a failed gate with explicit reasons.
    Accuracy and mixture-TV values are proportions, not percentages. Feature
    distances use the caller's frozen feature normalization and projections.
    The gate checks every reported evaluator class against the declared
    minimum, so an adequate average cannot conceal a poor required class.
    """
    _validate_thresholds(thresholds)
    if not isinstance(metrics, dict):
        raise ValueError("quality metrics must be a mapping")
    reasons: list[str] = []

    def number(record: dict, key: str, prefix: str, *, probability: bool = False) -> float | None:
        value = record.get(key)
        if not _finite_number(value):
            reasons.append(f"{prefix}.{key}: missing or nonfinite numeric value")
            return None
        value = float(value)
        if value < 0 or (probability and value > 1):
            reasons.append(f"{prefix}.{key}: outside the valid range")
            return None
        return value

    def samples(record: dict, prefix: str) -> None:
        value = record.get("samples")
        if not isinstance(value, int) or isinstance(value, bool) or value < thresholds["min_samples"]:
            reasons.append(f"{prefix}.samples: need at least {thresholds['min_samples']} examples")

    for direction in ("forward", "backward"):
        record = metrics.get(direction)
        if not isinstance(record, dict):
            reasons.append(f"{direction}: missing directional quality record")
            continue
        samples(record, direction)
        accuracy = number(record, "class_accuracy", direction, probability=True)
        real_accuracy = number(record, "real_class_accuracy", direction, probability=True)
        sw1 = number(record, "sw1", direction)
        real_real = number(record, "real_real_sw1", direction)
        clipping = number(record, "clip_mae", direction)
        finite = number(record, "finite_fraction", direction, probability=True)
        mass_tv = number(record, "class_mass_tv", direction, probability=True)
        if accuracy is not None and accuracy < thresholds["min_class_accuracy"]:
            reasons.append(f"{direction}.class_accuracy: below absolute minimum")
        if accuracy is not None and real_accuracy is not None:
            if real_accuracy - accuracy > thresholds["max_class_gap"]:
                reasons.append(f"{direction}.class_accuracy: too far below real-data reference")
        if sw1 is not None and real_real is not None:
            upper = max(thresholds["max_sw1_ratio"] * real_real, thresholds["max_sw1_floor"])
            if sw1 > upper:
                reasons.append(f"{direction}.sw1: {sw1:g} exceeds allowed {upper:g}")
        if clipping is not None and clipping > thresholds["max_clip_mae"]:
            reasons.append(f"{direction}.clip_mae: excessive output clipping distortion")
        if finite is not None and finite != 1.0:
            reasons.append(f"{direction}.finite_fraction: every evaluated path must be finite")
        if mass_tv is not None and mass_tv > thresholds["max_class_mass_tv"]:
            reasons.append(f"{direction}.class_mass_tv: target class proportions outside tolerance")

    evaluator = metrics.get("evaluator")
    if not isinstance(evaluator, dict):
        reasons.append("evaluator: missing real-VAL quality record")
    else:
        samples(evaluator, "evaluator")
        accuracy = number(evaluator, "accuracy", "evaluator", probability=True)
        if accuracy is not None and accuracy < thresholds["min_evaluator_accuracy"]:
            reasons.append("evaluator.accuracy: below declared minimum")
        per_class = evaluator.get("per_class_accuracy")
        if not isinstance(per_class, dict) or not per_class:
            reasons.append("evaluator.per_class_accuracy: nonempty class measurements required")
        else:
            for label, value in per_class.items():
                if not _finite_number(value) or not 0 <= float(value) <= 1:
                    reasons.append(f"evaluator.per_class_accuracy[{label}]: invalid value")
                elif value < thresholds["min_evaluator_accuracy"]:
                    reasons.append(f"evaluator.per_class_accuracy[{label}]: below declared minimum")

    return {"passed": not reasons, "reasons": reasons,
            "thresholds": copy.deepcopy(thresholds), "metrics": copy.deepcopy(metrics)}


def assert_quality_manifest(
    manifest: dict, base_hash: str, evaluator_hash: str, data_hash: str,
) -> None:
    """Require a passing, recomputed, VAL-only record for these exact inputs.

    A stored ``passed=True`` alone is insufficient. Recomputing protects
    against stale flags or changed metrics, while content hashes bind the
    record to the base/evaluator/data chosen by the caller. This is provenance
    validation, not a signature or protection against deliberate file edits.
    """
    if not isinstance(manifest, dict):
        raise ValueError("quality manifest must be a mapping")
    if manifest.get("partition") != "val":
        raise ValueError("quality admission must use VAL, never FIT or TEST")
    if manifest.get("test_only") is not False:
        raise ValueError("quality manifest is test_only or has no explicit research marker")
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict) or metadata.get("test_only", False) is not False:
        raise ValueError("nested quality provenance is test_only or malformed")
    if manifest.get("passed") is not True:
        raise ValueError("base quality gate did not pass")
    bindings = {"base_hash": base_hash, "evaluator_hash": evaluator_hash, "data_hash": data_hash}
    for key, expected in bindings.items():
        if not isinstance(expected, str) or not expected or manifest.get(key) != expected:
            raise ValueError(f"quality manifest {key} mismatch")
    checked = quality_gate(manifest.get("metrics"), manifest.get("thresholds"))
    if not checked["passed"]:
        raise ValueError("quality manifest failed recomputation: " + "; ".join(checked["reasons"]))

