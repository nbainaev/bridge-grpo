"""Frozen terminal binary tasks. No differentiable task reward enters RL."""
from __future__ import annotations
import copy
import math
import torch
from .io import json_hash

def _validate_pixels(pixels: torch.Tensor) -> None:
    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or pixels.shape[1] != 1 or len(pixels) < 1:
        raise ValueError("reward images must be nonempty [B,1,H,W] tensors")
    if not pixels.is_floating_point() or not torch.isfinite(pixels).all():
        raise FloatingPointError("reward images must contain finite floating pixels")
    if ((pixels < 0) | (pixels > 1)).any():
        raise ValueError("reward evaluator expects decoded pixels in [0,1]")

def _checked_logits(model, pixels: torch.Tensor) -> torch.Tensor:
    _validate_pixels(pixels)
    logits = model(pixels)
    if not isinstance(logits, torch.Tensor) or logits.shape != (len(pixels), 10):
        raise ValueError("frozen MNIST evaluator must return [B,10] logits")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite frozen evaluator logits")
    return logits

def attribute_value(pixels: torch.Tensor, kind: str) -> torch.Tensor:
    _validate_pixels(pixels)
    if kind == "none":
        return torch.zeros(len(pixels), device=pixels.device, dtype=pixels.dtype)
    if kind == "ink":
        # Mean foreground area: a visual proxy, not a pure stroke-width estimator.
        return pixels.flatten(1).mean(1)
    if kind == "slant":
        h, w = pixels.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=pixels.device, dtype=pixels.dtype),
                              torch.linspace(-1, 1, w, device=pixels.device, dtype=pixels.dtype), indexing="ij")
        weights = pixels[:, 0].clamp_min(0)
        mass = weights.sum((-2,-1)).clamp_min(1e-6)
        mx = (weights*x).sum((-2,-1))/mass
        my = (weights*y).sum((-2,-1))/mass
        dx, dy = x[None]-mx[:,None,None], y[None]-my[:,None,None]
        cov = (weights*dx*dy).sum((-2,-1))/mass
        var = (weights*dy.square()).sum((-2,-1))/mass
        # y increases downwards: positive value means top leans to the right.
        return -cov/(var+1e-4)
    raise ValueError(f"unknown attribute: {kind}")

def attribute_mask(pixels: torch.Tensor, spec: dict) -> torch.Tensor:
    a = spec["attribute"]
    if a["kind"] == "none":
        return torch.ones(len(pixels), dtype=torch.bool, device=pixels.device)
    return attribute_value(pixels, a["kind"]) >= float(a["threshold"])

class FrozenReward:
    """The public call returns detached 0/1; smooth() is explicitly privileged."""
    def __init__(self, model: torch.nn.Module, spec: dict):
        self.model = model.eval().requires_grad_(False)
        self.spec = copy.deepcopy(spec)
        classes = spec.get("target_classes")
        if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
            raise ValueError("nonempty unique target_classes required")
        if any(not isinstance(c, int) or isinstance(c, bool) or not 0 <= c <= 9 for c in classes):
            raise ValueError("target_classes must be integer MNIST digits")
        self.fingerprint = json_hash(spec)

    @torch.no_grad()
    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        pred = _checked_logits(self.model, pixels).argmax(1)
        classes = torch.tensor(self.spec["target_classes"], device=pixels.device)
        return (torch.isin(pred, classes) & attribute_mask(pixels, self.spec)).to(pixels.dtype).detach()

    def smooth(self, pixels: torch.Tensor) -> torch.Tensor:
        p = _checked_logits(self.model, pixels).softmax(1)[:,self.spec["target_classes"]].sum(1)
        a = self.spec["attribute"]
        if a["kind"] == "none":
            return p
        width = float(a.get("smooth_width", .015 if a["kind"] == "ink" else .08))
        if not math.isfinite(width) or width <= 0:
            raise ValueError("smooth_width must be finite and positive")
        return p*torch.sigmoid((attribute_value(pixels,a["kind"])-float(a["threshold"]))/width)

@torch.no_grad()
def freeze_task_spec(config: dict, calibration_pixels: torch.Tensor, reward_model,
                     *, base_hash: str, evaluator_hash: str, data_hash: str,
                     test_only: bool = False) -> dict:
    if config.get("calibration_partition") != "val":
        raise ValueError("task calibration must use generated VAL outputs only")
    attribute = copy.deepcopy(config["attribute"])
    classes = list(config["target_classes"])
    pred = _checked_logits(reward_model, calibration_pixels).argmax(1)
    accepted = torch.isin(pred, torch.tensor(classes, device=pred.device))
    if attribute["kind"] != "none" and attribute["threshold_mode"] == "base_quantile":
        minimum = int(config.get("calibration", {}).get("min_accepted", 64))
        if int(accepted.sum()) < minimum:
            raise ValueError("too few generated VAL examples of the target class to calibrate a subtype")
        q = float(attribute["quantile"])
        if not math.isfinite(q) or not 0 < q < 1:
            raise ValueError("base quantile must lie strictly inside (0,1)")
        values = attribute_value(calibration_pixels, attribute["kind"])[accepted]
        attribute["threshold"] = float(torch.quantile(values, q))
    elif attribute["kind"] != "none":
        if attribute.get("threshold_mode") != "fixed":
            raise ValueError("attribute threshold_mode must be base_quantile or fixed")
        if not math.isfinite(float(attribute.get("threshold", float("nan")))):
            raise ValueError("fixed attribute threshold must be finite")
    spec = {"format": "bridge_mnist_task_v1", "name": config.get("name"),
            "target_classes": classes, "attribute": attribute,
            "partition": "val", "test_only": bool(test_only), "base_hash": base_hash,
            "evaluator_hash": evaluator_hash, "data_hash": data_hash,
            "config_hash": json_hash(config), "calibration_samples": len(calibration_pixels),
            "calibration_accepted_class": int(accepted.sum()),
            "criterion": "argmax frozen reward CNN in target_classes AND attribute>=threshold",
            "real_target_samples_used_in_calibration": 0}
    attribute_mask(calibration_pixels, spec)
    return spec

def assert_task_bindings(spec: dict, *, base_hash: str, evaluator_hash: str, data_hash: str,
                         allow_test_only: bool = False) -> None:
    if spec.get("format") != "bridge_mnist_task_v1" or spec.get("partition") != "val":
        raise ValueError("invalid or non-VAL frozen task")
    if not isinstance(spec.get("test_only"), bool):
        raise ValueError("task needs an explicit boolean test_only marker")
    if spec["test_only"] and not allow_test_only:
        raise ValueError("smoke task cannot be used for research")
    for k,v in {"base_hash": base_hash, "evaluator_hash": evaluator_hash, "data_hash": data_hash}.items():
        if spec.get(k) != v:
            raise ValueError(f"task {k} mismatch")
