"""Privileged supervised Brownian matching of the same frozen checkpoint.

This comparator receives real FIT target examples of the requested subtype.
It is a one-sided matching fine-tune, not a second full DSBM solver, and is
not a performance upper bound. RL trainers never receive this target pool.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from .models import state_hash
from .rl import _check_finite, freeze


def _pool_fingerprint(value: Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(str((tuple(value.shape), value.dtype)).encode())
    digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class OracleConfig:
    steps: int = 30
    sigma: float = 1.0
    batch_size: int = 32
    epochs: int = 4
    lr: float = 3e-4
    grad_clip: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        for key in ("steps", "batch_size", "epochs"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("sigma", "lr", "grad_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")


def matching_targets(
    base: nn.Module,
    x0: Tensor,
    y: Tensor,
    t: Tensor,
    noise: Tensor,
    sigma: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Analytic Brownian-interpolation sample, desired drift, v residual.

    With t<1: X_t=(1-t)x0+t*y+sigma*sqrt(t*(1-t))*z;
    b_BB=(y-X_t)/(1-t); v_target=(b_BB-b_ref)/sigma.
    Independent endpoint pairs define this oracle's matching coupling.
    """
    if sigma <= 0 or x0.shape != y.shape or noise.shape != x0.shape:
        raise ValueError("positive sigma and matching endpoint/noise shapes required")
    if t.shape != (len(x0),) or ((t < 0) | (t >= 1)).any():
        raise ValueError("matching times must be [batch] in [0,1)")
    tc = t.reshape((-1,) + (1,) * (x0.ndim - 1))
    with torch.no_grad():
        xt = (1 - tc) * x0 + tc * y + sigma * (tc * (1 - tc)).sqrt() * noise
        desired = (y - xt) / (1 - tc)
        target = (desired - base(xt, t)) / sigma
    _check_finite(target, "oracle matching target")
    return xt.detach(), desired.detach(), target.detach()


class MatchingOracle:
    """Supervised matching on explicitly supplied FIT pools only.

    Pool provenance cannot be inferred from tensors; the dataset layer must
    supply audited FIT pools and recorded original indices. Partition names
    are a fail-closed guard, not a substitute for that dataset audit.
    """

    def __init__(
        self,
        base: nn.Module,
        controller: nn.Module,
        source_fit: Tensor,
        target_fit: Tensor,
        config: OracleConfig,
        *,
        source_partition: str = "fit",
        target_partition: str = "fit",
    ) -> None:
        if source_partition != "fit" or target_partition != "fit":
            raise ValueError("oracle training accepts only the FIT partition, never TEST or validation")
        if source_fit.ndim != 4 or target_fit.ndim != 4 or source_fit.shape[1:] != target_fit.shape[1:]:
            raise ValueError("source/target FIT pools must be matching [B,C,H,W] tensors")
        if len(source_fit) == 0 or len(target_fit) == 0:
            raise ValueError("oracle FIT pools must be nonempty")
        if source_fit.device != target_fit.device or source_fit.dtype != target_fit.dtype:
            raise ValueError("oracle pools must share device and dtype")
        if not source_fit.is_floating_point() or not target_fit.is_floating_point():
            raise ValueError("oracle pools must already be encoded floating point states")
        _check_finite(source_fit, "oracle source FIT states")
        _check_finite(target_fit, "oracle target FIT states")
        if {id(p) for p in base.parameters()} & {id(p) for p in controller.parameters()}:
            raise ValueError("base and controller must not share parameters")
        self.base, self.controller, self.config = base, controller, config
        self.source, self.target = source_fit.detach(), target_fit.detach()
        self.source_fingerprint = _pool_fingerprint(self.source)
        self.target_fingerprint = _pool_fingerprint(self.target)
        freeze(base)
        self.base_hash = state_hash(base)
        parameters = [p for p in controller.parameters() if p.requires_grad]
        if not parameters or parameters[0].device != source_fit.device:
            raise ValueError("controller must have trainable parameters on the data device")
        self.optimizer = torch.optim.Adam(parameters, lr=config.lr)
        self.rng = torch.Generator(device=source_fit.device).manual_seed(config.seed + 53)
        self.counters = {
            "training_reward_queries": 0, "smooth_reward_evaluations": 0,
            "optimizer_updates": 0, "matching_batches": 0, "matching_training_points": 0,
            "source_sample_exposures": 0, "target_sample_exposures": 0,
            "controller_forward_examples": 0, "base_drift_evaluations": 0,
            "intermediate_task_rewards": 0, "training_seconds": 0.0,
        }

    def train_batch(self) -> dict:
        started = time.perf_counter()
        cfg, device = self.config, self.source.device
        source_rows = torch.randint(len(self.source), (cfg.batch_size,), device=device, generator=self.rng)
        target_rows = torch.randint(len(self.target), (cfg.batch_size,), device=device, generator=self.rng)
        k = torch.randint(cfg.steps, (cfg.batch_size,), device=device, generator=self.rng)
        t = k.to(self.source.dtype) / cfg.steps
        x0, y = self.source[source_rows], self.target[target_rows]
        noise = torch.randn(x0.shape, dtype=x0.dtype, device=device, generator=self.rng)
        self.base.eval()
        xt, desired, target = matching_targets(self.base, x0, y, t, noise, cfg.sigma)
        self.counters["base_drift_evaluations"] += cfg.batch_size
        self.counters["source_sample_exposures"] += cfg.batch_size
        self.counters["target_sample_exposures"] += cfg.batch_size
        self.counters["matching_training_points"] += cfg.batch_size
        self.counters["matching_batches"] += 1
        self.controller.train()
        epochs = []
        for epoch in range(cfg.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.controller(xt, t)
            if prediction.shape != target.shape:
                raise ValueError("controller shape differs from oracle target")
            loss = .5 * (prediction - target).square().flatten(1).mean(1).mean()
            _check_finite(loss, "oracle matching loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.controller.parameters(), cfg.grad_clip)
            _check_finite(norm, "oracle gradient norm")
            self.optimizer.step()
            if any(not torch.isfinite(p).all() for p in self.controller.parameters()):
                raise FloatingPointError("nonfinite oracle controller weights")
            if any(p.grad is not None for p in self.base.parameters()):
                raise RuntimeError("oracle changed frozen-base gradients")
            self.counters["controller_forward_examples"] += cfg.batch_size
            self.counters["optimizer_updates"] += 1
            epochs.append({"epoch": epoch + 1, "loss": float(loss.detach()), "gradient_norm": float(norm)})
        self.counters["training_seconds"] += time.perf_counter() - started
        return {
            "method": "gt_matching", "privileged": True, "batch": self.counters["matching_batches"],
            "loss": epochs[-1]["loss"], "gradient_norm": epochs[-1]["gradient_norm"], "epochs": epochs,
            "target_v_rms": float(target.square().mean().sqrt()),
            "desired_drift_rms": float(desired.square().mean().sqrt()),
            "source_pool_size": len(self.source), "target_pool_size": len(self.target),
            "optimizer_updates": self.counters["optimizer_updates"],
            "source_sample_exposures": self.counters["source_sample_exposures"],
            "target_sample_exposures": self.counters["target_sample_exposures"],
            "training_reward_queries": 0, "intermediate_task_rewards": 0,
            "training_seconds": self.counters["training_seconds"],
        }

    def state_dict(self) -> dict:
        return {
            "format": "bridge-mnist-oracle-v1", "method": "gt_matching", "privileged": True,
            "config": asdict(self.config), "base_hash": self.base_hash,
            "controller": self.controller.state_dict(), "optimizer": self.optimizer.state_dict(),
            "rng": self.rng.get_state(), "counters": dict(self.counters),
            "source_pool_shape": tuple(self.source.shape), "target_pool_shape": tuple(self.target.shape),
            "source_fingerprint": self.source_fingerprint, "target_fingerprint": self.target_fingerprint,
            "source_partition": "fit", "target_partition": "fit", "frozen_base": True,
            "control_units": "diffusion_drift_v", "endpoint_coupling": "independent_real_fit_endpoints",
            "objective": "one_sided_brownian_matching", "global_endpoint_tilt_guaranteed": False,
        }

    def load_state_dict(self, checkpoint: dict) -> None:
        if checkpoint.get("format") != "bridge-mnist-oracle-v1":
            raise ValueError("unknown oracle checkpoint format")
        if checkpoint["config"] != asdict(self.config) or checkpoint["base_hash"] != state_hash(self.base):
            raise ValueError("oracle resume requires the same config and frozen base")
        if tuple(checkpoint["source_pool_shape"]) != tuple(self.source.shape) or tuple(checkpoint["target_pool_shape"]) != tuple(self.target.shape):
            raise ValueError("oracle FIT pool dimensions changed")
        if checkpoint.get("source_fingerprint") != self.source_fingerprint or checkpoint.get("target_fingerprint") != self.target_fingerprint:
            raise ValueError("oracle FIT pool content changed")
        self.controller.load_state_dict(checkpoint["controller"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.rng.set_state(checkpoint["rng"])
        self.counters = dict(checkpoint["counters"])
