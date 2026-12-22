"""Independent DSBM-IMF implementation of Shi et al., Algorithm 1.

Only endpoint FIT tensors enter this trainer. Two drift networks start from
scratch. The first coupling is independent; subsequent reciprocal projections
use endpoint pairs from the unchanged, opposite-direction Markov process.
See docs/DSBM.md for conventions and finite-discretization limitations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time as clock
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .models import TimeUNet, state_hash
from .sde import em_rollout


@dataclass
class BridgeBatch:
    state: Tensor
    target_drift: Tensor
    time: Tensor
    physical_time: Tensor
    start: Tensor
    end: Tensor
    noise: Tensor


def brownian_bridge_batch(
    x0: Tensor, x1: Tensor, time: Tensor, sigma: float,
    direction: str = "forward", noise: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> BridgeBatch:
    """Brownian reciprocal bridge and directed regression target.

    `x0,x1` always have physical forward orientation; `time` is elapsed in the
    requested direction. No singular endpoint clamping or target clipping.
    """
    if x0.shape != x1.shape or x0.ndim != 4:
        raise ValueError("equal [B,C,H,W] endpoint shapes required")
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be forward or backward")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    time = torch.as_tensor(time, device=x0.device, dtype=x0.dtype)
    if time.shape != (x0.shape[0],) or not torch.isfinite(time).all() or (time < 0).any() or (time >= 1).any():
        raise ValueError("elapsed time must have shape [B] and lie in [0,1)")
    if noise is None:
        noise = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=generator)
    if noise.shape != x0.shape:
        raise ValueError("bridge innovation shape must match endpoints")
    start, end = (x0, x1) if direction == "forward" else (x1, x0)
    tau = time[:, None, None, None]
    state = (1 - tau) * start + tau * end + sigma * (tau * (1 - tau)).sqrt() * noise
    target = (end - state) / (1 - tau)
    return BridgeBatch(state, target, time, time if direction == "forward" else 1 - time,
                       start, end, noise)


def matching_loss(model: nn.Module, batch: BridgeBatch, sigma: float, weighting: str = "none") -> Tensor:
    """Directed drift regression, coordinate-mean and /sigma² normalization.

    Optional endpoint weighting minimizes (1-t)² times the drift error; it
    changes the finite-network weighted objective and is never implicit.
    """
    residual = model(batch.state, batch.time) - batch.target_drift
    if weighting == "endpoint":
        residual = residual * (1 - batch.time)[:, None, None, None]
    elif weighting != "none":
        raise ValueError("loss_weighting must be 'none' or 'endpoint'")
    return residual.square().mean() / (sigma * sigma)


def tensor_fingerprint(value: Tensor) -> str:
    cpu = value.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(tuple(cpu.shape)).encode())
    h.update(str(cpu.dtype).encode())
    h.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _canonical_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(config.get("dsbm", config))
    if "dsbm" in config:
        for key in ("seed", "device", "model", "test_only", "metadata"):
            if key not in cfg and key in config:
                cfg[key] = copy.deepcopy(config[key])
    defaults = dict(seed=0, device="cpu", sigma=0.5, steps=32, cycles=6,
                    updates_per_projection=2000, first_projection_updates=None,
                    batch_size=64, cache_size=2048, cache_refresh_updates=200,
                    rollout_batch_size=64, lr=2e-4, grad_clip=1.0,
                    loss_weighting="none", test_only=False)
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    cfg.setdefault("model", {})
    cfg["model"] = {"image_channels": 1, "base_channels": 24, "time_dim": 64, **cfg["model"]}
    for key in ("steps", "cycles", "updates_per_projection", "batch_size", "cache_size", "rollout_batch_size"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["first_projection_updates"] is not None and (
            not isinstance(cfg["first_projection_updates"], int) or cfg["first_projection_updates"] < 1):
        raise ValueError("first_projection_updates must be positive or null")
    if not isinstance(cfg["cache_refresh_updates"], int) or cfg["cache_refresh_updates"] < 0:
        raise ValueError("cache_refresh_updates must be nonnegative; 0 disables refresh within a projection")
    for key in ("sigma", "lr", "grad_clip"):
        if not math.isfinite(float(cfg[key])) or float(cfg[key]) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if cfg["loss_weighting"] not in ("none", "endpoint"):
        raise ValueError("invalid loss_weighting")
    return cfg


class DSBMTrainer:
    """Alternating finite DSBM-IMF with resumable projection boundaries.

    `run(max_projections=p)` stops after p cumulative projections, never in the
    middle of one. No image-quality claim follows from completing this loop.
    """

    FORMAT = "bridge_mnist.dsbm_imf.v1"

    def __init__(self, source_fit: Tensor, target_fit: Tensor, config: dict[str, Any],
                 output_dir: str | Path | None = None):
        self.input_config = copy.deepcopy(config)
        self.config = _canonical_config(config)
        self.device = torch.device(self.config["device"])
        for name, value in (("source_fit", source_fit), ("target_fit", target_fit)):
            if value.ndim != 4 or len(value) < 1 or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be nonempty finite floating [B,C,H,W]")
        if source_fit.shape[1:] != target_fit.shape[1:]:
            raise ValueError("source/target image shapes differ")
        if source_fit.shape[1] != self.config["model"]["image_channels"]:
            raise ValueError("model channels disagree with FIT tensors")
        self.source_fit = source_fit.detach().to("cpu", torch.float32).contiguous().clone()
        self.target_fit = target_fit.detach().to("cpu", torch.float32).contiguous().clone()
        self.data_fingerprints = {"source_fit": tensor_fingerprint(self.source_fit),
                                  "target_fit": tensor_fingerprint(self.target_fit)}
        # Network construction consumes a private fork, not the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.config["seed"]))
            self.forward_model = TimeUNet(**self.config["model"]).to(self.device)
            self.backward_model = TimeUNet(**self.config["model"]).to(self.device)
        self.forward_optimizer = torch.optim.Adam(self.forward_model.parameters(), lr=self.config["lr"])
        self.backward_optimizer = torch.optim.Adam(self.backward_model.parameters(), lr=self.config["lr"])
        self.data_generator = torch.Generator(device="cpu").manual_seed(int(self.config["seed"]) + 101)
        self.path_generator = torch.Generator(device=self.device).manual_seed(int(self.config["seed"]) + 202)
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.completed_projections = 0
        self.history: list[dict[str, Any]] = []
        self.counters = dict(optimizer_steps=0, matched_examples=0, cache_refreshes=0,
                             rollout_trajectories=0, rollout_drift_evaluations=0,
                             regression_drift_evaluations=0, wall_seconds=0.0)
        self.cache_x0: Tensor | None = None
        self.cache_x1: Tensor | None = None
        self.cache_anchor_indices: Tensor | None = None
        self.cache_info: dict[str, Any] = {}
        self.metadata = copy.deepcopy(self.config.get("metadata", {}))
        self.metadata.update(test_only=bool(self.config["test_only"]),
                             initialization="from_scratch_independent_coupling",
                             discretization="standard_em_all_steps",
                             time_convention="elapsed_in_each_direction",
                             image_shape=list(source_fit.shape[1:]),
                             data_fingerprints=self.data_fingerprints)
        self.initial_hashes = {"forward": state_hash(self.forward_model), "backward": state_hash(self.backward_model)}

    def _indices(self, length: int, count: int) -> Tensor:
        return torch.randint(length, (count,), generator=self.data_generator)

    @torch.no_grad()
    def _refresh_cache(self, projection: int) -> None:
        size = self.config["cache_size"]
        if projection == 0:
            i = self._indices(len(self.source_fit), size)
            j = self._indices(len(self.target_fit), size)
            self.cache_x0, self.cache_x1 = self.source_fit[i].clone(), self.target_fit[j].clone()
            self.cache_anchor_indices = None
            self.cache_info = dict(kind="independent", anchor="both_fit_marginals", projection=projection)
        else:
            # A backward projection learns from a forward coupling and vice versa.
            forward_coupling = projection % 2 == 0
            data = self.source_fit if forward_coupling else self.target_fit
            model = self.forward_model if forward_coupling else self.backward_model
            indices = self._indices(len(data), size)
            anchors = data[indices].clone()
            was_training = model.training
            model.eval()
            endpoints = []
            batch_size = self.config["rollout_batch_size"]
            for start in range(0, size, batch_size):
                x = anchors[start:start + batch_size].to(self.device)
                rollout = em_rollout(model, x, self.config["steps"], self.config["sigma"], self.path_generator)
                endpoints.append(rollout.endpoint.cpu())
                self.counters["rollout_trajectories"] += len(x)
                self.counters["rollout_drift_evaluations"] += len(x) * self.config["steps"]
            model.train(was_training)
            generated = torch.cat(endpoints)
            self.cache_x0, self.cache_x1 = ((anchors, generated) if forward_coupling else (generated, anchors))
            self.cache_anchor_indices = indices
            self.cache_info = dict(kind="forward_rollout" if forward_coupling else "backward_rollout",
                                   anchor="source_fit" if forward_coupling else "target_fit", projection=projection,
                                   generating_model_hash=state_hash(model))
        self.counters["cache_refreshes"] += 1

    def _one_projection(self) -> None:
        projection = self.completed_projections
        direction = "backward" if projection % 2 == 0 else "forward"
        model = self.backward_model if direction == "backward" else self.forward_model
        opposite = self.forward_model if direction == "backward" else self.backward_model
        optimizer = self.backward_optimizer if direction == "backward" else self.forward_optimizer
        model.train()
        before, opposite_before = state_hash(model), state_hash(opposite)
        updates = self.config["updates_per_projection"]
        if projection == 0 and self.config["first_projection_updates"] is not None:
            updates = self.config["first_projection_updates"]
        refresh = self.config["cache_refresh_updates"]
        losses, gradient_norms = [], []
        started = clock.perf_counter()
        self._refresh_cache(projection)
        for update in range(updates):
            if update and refresh and update % refresh == 0:
                self._refresh_cache(projection)
            indices = self._indices(self.config["cache_size"], self.config["batch_size"])
            x0, x1 = self.cache_x0[indices].to(self.device), self.cache_x1[indices].to(self.device)
            k = torch.randint(self.config["steps"], (len(indices),), generator=self.data_generator)
            t = k.to(self.device, dtype=x0.dtype) / self.config["steps"]
            batch = brownian_bridge_batch(x0, x1, t, self.config["sigma"], direction, generator=self.path_generator)
            loss = matching_loss(model, batch, self.config["sigma"], self.config["loss_weighting"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite matching loss in projection {projection}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), self.config["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            gradient_norms.append(float(norm))
            self.counters["optimizer_steps"] += 1
            self.counters["matched_examples"] += len(indices)
            self.counters["regression_drift_evaluations"] += len(indices)
        opposite_after = state_hash(opposite)
        if opposite_after != opposite_before:
            raise RuntimeError("opposite drift changed during a projection")
        elapsed = clock.perf_counter() - started
        self.counters["wall_seconds"] += elapsed
        self.completed_projections += 1
        self.history.append(dict(projection=projection, cycle=projection // 2, direction=direction,
                                 updates=updates, loss_first=losses[0], loss_last=losses[-1],
                                 loss_mean=sum(losses) / len(losses), max_gradient_norm=max(gradient_norms),
                                 model_hash_before=before, model_hash_after=state_hash(model),
                                 opposite_hash=opposite_after, cache=copy.deepcopy(self.cache_info),
                                 wall_seconds=elapsed, optimizer_steps=self.counters["optimizer_steps"]))

    def run(self, max_projections: int | None = None) -> "DSBMTrainer":
        limit = 2 * self.config["cycles"]
        if max_projections is not None:
            if not isinstance(max_projections, int) or max_projections < 0:
                raise ValueError("max_projections must be a nonnegative cumulative cap")
            limit = min(limit, max_projections)
        while self.completed_projections < limit:
            self._one_projection()
            if self.output_dir is not None:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                self.save_checkpoint(self.output_dir / "checkpoint.pt")
                (self.output_dir / "history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return self

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = dict(
            format=self.FORMAT, config=self.config, input_config=self.input_config,
            metadata=self.metadata, test_only=bool(self.config["test_only"]),
            forward_state_dict=self.forward_model.state_dict(), backward_state_dict=self.backward_model.state_dict(),
            forward_optimizer=self.forward_optimizer.state_dict(), backward_optimizer=self.backward_optimizer.state_dict(),
            data_rng=self.data_generator.get_state(), path_rng=self.path_generator.get_state(),
            completed_projections=self.completed_projections, history=self.history, counters=self.counters,
            data_fingerprints=self.data_fingerprints, initial_hashes=self.initial_hashes,
            cache_x0=self.cache_x0, cache_x1=self.cache_x1, cache_anchor_indices=self.cache_anchor_indices,
            cache_info=self.cache_info,
        )
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def restore(self, path: str | Path) -> "DSBMTrainer":
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("format") != self.FORMAT:
            raise ValueError("not a from-scratch DSBM-IMF checkpoint from this package")
        if checkpoint["data_fingerprints"] != self.data_fingerprints:
            raise ValueError("resume FIT data fingerprints differ")
        # Run directory and metadata may change; all learning/sampling settings must match.
        keys = ("seed", "sigma", "steps", "cycles", "updates_per_projection", "first_projection_updates",
                "batch_size", "cache_size", "cache_refresh_updates", "rollout_batch_size", "lr",
                "grad_clip", "loss_weighting", "model", "test_only")
        for key in keys:
            if self.config[key] != checkpoint["config"][key]:
                raise ValueError(f"resume configuration differs: {key}")
        self.forward_model.load_state_dict(checkpoint["forward_state_dict"])
        self.backward_model.load_state_dict(checkpoint["backward_state_dict"])
        self.forward_optimizer.load_state_dict(checkpoint["forward_optimizer"])
        self.backward_optimizer.load_state_dict(checkpoint["backward_optimizer"])
        self.data_generator.set_state(checkpoint["data_rng"].cpu())
        self.path_generator.set_state(checkpoint["path_rng"].cpu())
        for key in ("completed_projections", "history", "counters", "initial_hashes", "cache_info", "metadata"):
            setattr(self, key, checkpoint[key])
        for key in ("cache_x0", "cache_x1", "cache_anchor_indices"):
            value = checkpoint[key]
            setattr(self, key, None if value is None else value.cpu())
        return self


@dataclass
class LoadedDSBM:
    forward_model: TimeUNet
    backward_model: TimeUNet
    config: dict[str, Any]
    metadata: dict[str, Any]
    checkpoint: dict[str, Any]


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> LoadedDSBM:
    """Load only this package's format; caller must gate test_only for research."""
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format") != DSBMTrainer.FORMAT:
        raise ValueError("unrecognized DSBM checkpoint; upstream SB-Flow weights are not compatible")
    with torch.random.fork_rng(devices=[]):
        forward = TimeUNet(**state["config"]["model"]).to(device)
        backward = TimeUNet(**state["config"]["model"]).to(device)
    forward.load_state_dict(state["forward_state_dict"])
    backward.load_state_dict(state["backward_state_dict"])
    forward.eval()
    backward.eval()
    return LoadedDSBM(forward, backward, state["config"], state["metadata"], state)


def train_dsbm(source_fit: Tensor, target_fit: Tensor, config: dict[str, Any],
               output_dir: str | Path | None = None, resume: str | Path | None = None,
               max_projections: int | None = None) -> DSBMTrainer:
    trainer = DSBMTrainer(source_fit, target_fit, config, output_dir)
    if resume is not None:
        trainer.restore(resume)
    return trainer.run(max_projections)
