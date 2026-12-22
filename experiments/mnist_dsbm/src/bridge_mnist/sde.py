"""Standard Euler--Maruyama and exact Gaussian transition accounting.

X[k+1] = X[k] + h*b(X[k],k*h) + sigma*h*v(X[k],k*h)
         + sigma*sqrt(h)*noise[k].
The final step has the same strictly positive variance as every other step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


def _sum_image(x: Tensor) -> Tensor:
    if x.ndim < 4:
        raise ValueError("expected [...,batch,channels,height,width]")
    return x.sum(dim=(-3, -2, -1))


def control_kl(control: Tensor, dt: float) -> Tensor:
    """Transition KL to base, summing ALL image coordinates."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    return 0.5 * dt * _sum_image(control.square())


def gaussian_control_logratio(new_control: Tensor, old_control: Tensor, noise: Tensor, dt: float) -> Tensor:
    """log p_new/p_old evaluated at a transition with old innovation `noise`.

    Inputs [B,C,H,W] or [K,B,C,H,W] give [B] or [K,B]. If innovations
    came from a shifted exploration proposal, proposal weights are separate.
    """
    if new_control.shape != old_control.shape or noise.shape != old_control.shape:
        raise ValueError("new/old control and noise shapes must agree")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    delta = new_control - old_control
    return math.sqrt(dt) * _sum_image(noise * delta) - 0.5 * dt * _sum_image(delta.square())


def gaussian_log_prob(value: Tensor, mean: Tensor, variance: float) -> Tensor:
    """Full isotropic Gaussian log density, useful for likelihood checks."""
    if not math.isfinite(variance) or variance <= 0 or value.shape != mean.shape:
        raise ValueError("positive variance and equal shapes required")
    return -0.5 * _sum_image((value - mean).square() / variance + math.log(2 * math.pi * variance))


@dataclass
class Rollout:
    endpoint: Tensor
    states: Tensor | None
    noise: Tensor
    controls: Tensor
    kl_steps: Tensor

    @property
    def costs(self) -> Tensor:
        return self.kl_steps


@torch.no_grad()
def em_rollout(
    drift: Callable[[Tensor, Tensor], Tensor],
    x0: Tensor,
    steps: int,
    sigma: float,
    generator: torch.Generator | None = None,
    control: Callable[[Tensor, Tensor], Tensor] | None = None,
    noise: Tensor | None = None,
    store: bool = False,
) -> Rollout:
    """Detached rollout; no clipping or deterministic final step.

    Supplied `noise` is used and returned unchanged, including any exploration
    shift. `store=False` omits states; use bounded batches for large caches.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and strictly positive")
    if x0.ndim != 4 or not x0.is_floating_point() or not torch.isfinite(x0).all():
        raise ValueError("x0 must be a finite floating [B,C,H,W] tensor")
    h = 1.0 / steps
    if noise is None:
        noise = torch.randn((steps,) + tuple(x0.shape), dtype=x0.dtype, device=x0.device, generator=generator)
    if noise.shape != (steps,) + x0.shape or noise.device != x0.device or noise.dtype != x0.dtype:
        raise ValueError("noise must have shape [steps]+x0.shape, matching device/dtype")
    if not torch.isfinite(noise).all():
        raise ValueError("non-finite innovation")
    x = x0.detach().clone()
    states = [x.clone()] if store else None
    controls, costs = [], []
    for k in range(steps):
        t = x.new_full((x.shape[0],), k * h)
        b = drift(x, t)
        v = torch.zeros_like(x) if control is None else control(x, t)
        if b.shape != x.shape or v.shape != x.shape:
            raise ValueError("drift and control must preserve the state shape")
        x = x + h * b + sigma * h * v + sigma * math.sqrt(h) * noise[k]
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"non-finite EM state at step {k}")
        controls.append(v.detach())
        costs.append(control_kl(v, h))
        if states is not None:
            states.append(x.clone())
    return Rollout(x, torch.stack(states) if states is not None else None,
                   noise.detach(), torch.stack(controls), torch.stack(costs))
