"""Terminal-reward fine-tuning of a *frozen* DSBM reference process.

These are explicit, small published-objective adapters and project variants,
not drop-in reproductions of the papers' image-generation pipelines. See
docs/RL.md for the objective differences and the finite-step conventions.
Only ``am`` differentiates a separately supplied smooth terminal reward.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .models import parameter_count, state_hash
from .sde import Rollout, control_kl, em_rollout, gaussian_control_logratio


METHODS = frozenset({"grpo_loo", "ea_grpo", "ea_then_grpo", "dpok", "flow_grpo", "ram_local", "am"})


@dataclass(frozen=True)
class RLConfig:
    method: str = "grpo_loo"
    steps: int = 30
    sigma: float = 1.0
    beta: float = 0.1
    groups: int = 4
    group_size: int = 8
    batches: int = 100
    epochs: int = 4
    time_samples: int = 8
    lr: float = 3e-4
    grad_clip: float = 1.0
    clip_ratio: float = 0.2
    seed: int = 0
    ea_amplitude: float = 2.0
    ea_bonus: float = 1.0
    ea_anneal_start: int = 20
    ea_anneal_end: int = 40
    eval_every: int = 10
    vjp_batch_size: int = 128

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose from {sorted(METHODS)}")
        for key in ("steps", "groups", "group_size", "batches", "epochs", "time_samples", "eval_every", "vjp_batch_size"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.group_size < 2:
            raise ValueError("a group baseline needs at least two trajectories per source")
        if self.time_samples > self.steps:
            raise ValueError("time_samples cannot exceed the number of EM steps")
        if self.method in {"ea_grpo", "ea_then_grpo"} and self.group_size != 8:
            raise ValueError("EA has an explicit 4-pilot + 4-proposal protocol: group_size must be 8")
        for key in ("sigma", "beta", "lr", "grad_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive and finite")
        if not 0 < self.clip_ratio < 1:
            raise ValueError("clip_ratio must be strictly between zero and one")
        if any(not math.isfinite(getattr(self, key)) or getattr(self, key) < 0 for key in ("ea_amplitude", "ea_bonus")):
            raise ValueError("EA amplitude and bonus must be finite and nonnegative")
        if not 0 <= self.ea_anneal_start < self.ea_anneal_end:
            raise ValueError("EA annealing requires 0 <= start < end")


def leave_one_out(value: Tensor, dim: int = -1) -> Tensor:
    """Independent peers sharing the same source, excluding the current path."""
    n = value.shape[dim]
    if n < 2:
        raise ValueError("leave-one-out needs at least two group members")
    # Subtract a group anchor before reducing: exactly constant returns then
    # give exactly zero, even when their nonzero common KL cost is rounded.
    relative = value - value.narrow(dim, 0, 1)
    return (relative - relative.mean(dim=dim, keepdim=True)) * (n / (n - 1))


def exclusive_future_sum(cost: Tensor) -> Tensor:
    """Sum costs strictly *after* each time; time is the first dimension."""
    return cost.flip(0).cumsum(0).flip(0) - cost


def freeze(module: nn.Module) -> None:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
        p.grad = None


def _check_finite(value: Tensor, name: str) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"nonfinite {name}")


def _freeze_callback(callback: Callable | None) -> None:
    if isinstance(callback, nn.Module):
        freeze(callback)
    elif isinstance(getattr(callback, "__self__", None), nn.Module):
        freeze(callback.__self__)


def _batch_weight(values: Tensor, like: Tensor) -> Tensor:
    return values.reshape((-1,) + (1,) * (like.ndim - 1))


def ram_local_targets(
    base: nn.Module,
    states: Tensor,
    times: Tensor,
    innovations: Tensor,
    advantages: Tensor,
    *,
    dt: float,
    beta: float,
    chunk_size: int = 128,
) -> Tensor:
    """Appendix-C.6 local RAM adapter in diffusion-drift control units.

    J is the Jacobian of x + dt*b_ref(x,t). The target is
    J.T @ innovation * advantage / (beta*sqrt(dt)). The reference VJP
    is real; no input-gradient approximation or reward gradient is used.
    This is a local continuous-control estimator, not an exact discrete
    Bellman optimizer and not the paper's endpoint-noising RAM algorithm.
    """
    if dt <= 0 or beta <= 0 or chunk_size < 1:
        raise ValueError("positive dt, beta, and chunk_size required")
    pieces = []
    with torch.enable_grad():
        for start in range(0, len(states), chunk_size):
            end = start + chunk_size
            x = states[start:end].detach().requires_grad_(True)
            mean_ref = x + dt * base(x, times[start:end])
            vjp = torch.autograd.grad(mean_ref, x, innovations[start:end], create_graph=False)[0]
            a = _batch_weight(advantages[start:end], vjp)
            pieces.append((vjp * a / (beta * math.sqrt(dt))).detach())
    result = torch.cat(pieces)
    _check_finite(result, "RAM-local targets")
    return result


def am_targets(
    base: nn.Module,
    states: Tensor,
    selected_steps: Tensor,
    smooth_reward: Callable[[Tensor], Tensor],
    decode: Callable[[Tensor], Tensor],
    *,
    dt: float,
    sigma: float,
    beta: float,
) -> Tensor:
    """Current-state lean-adjoint discretization, all steps included.

    a_N = grad_x R_s(decode(x_N))/beta;
    a_k = D(x + dt*b_ref(x,t_k)).T a_{k+1}; v_target[k] = sigma*a_k.
    Omitting controller Jacobians is intentional lean AM. This current-state
    convention is a discretization of continuous AM, not exact discrete AD.
    Returns [selected_steps,batch,C,H,W], with detached targets.
    """
    if states.ndim != 5 or len(states) < 2:
        raise ValueError("states must be [steps+1,batch,C,H,W]")
    wanted = {int(k) for k in selected_steps}
    if not wanted or min(wanted) < 0 or max(wanted) >= len(states) - 1:
        raise ValueError("selected steps must lie in the stochastic grid")
    targets = {}
    with torch.enable_grad():
        endpoint = states[-1].detach().requires_grad_(True)
        score = smooth_reward(decode(endpoint))
        if score.shape != (len(endpoint),):
            raise ValueError("smooth_reward must return one scalar per endpoint")
        _check_finite(score, "smooth terminal reward")
        if score.requires_grad:
            a = torch.autograd.grad(score.sum() / beta, endpoint, allow_unused=True)[0]
            if a is None:
                a = torch.zeros_like(endpoint)
        else:
            a = torch.zeros_like(endpoint)
        a = a.detach()
        for k in range(len(states) - 2, -1, -1):
            x = states[k].detach().requires_grad_(True)
            t = x.new_full((len(x),), k * dt)
            mean_ref = x + dt * base(x, t)
            a = torch.autograd.grad(mean_ref, x, a, create_graph=False)[0].detach()
            if k in wanted:
                targets[k] = sigma * a
    result = torch.stack([targets[int(k)] for k in selected_steps])
    _check_finite(result, "AM targets")
    return result


@dataclass
class PolicyBatch:
    rollout: Rollout
    rewards: Tensor  # [groups,group_size], detached binary terminal score
    advantages: Tensor  # [steps,groups,group_size]
    selected_steps: Tensor
    batch_index: int
    ea_weight: float
    ea_active: bool
    ea_trigger: Tensor  # [groups]
    proposal_shift: Tensor  # [steps,groups*group_size,C,H,W]


class Finetuner:
    """Source-only trainer. There is deliberately no target-data argument."""

    def __init__(
        self,
        base: nn.Module,
        controller: nn.Module,
        hard_reward: Callable[[Tensor], Tensor],
        config: RLConfig,
        *,
        decode: Callable[[Tensor], Tensor] | None = None,
        smooth_reward: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        self.base, self.controller, self.hard_reward, self.config = base, controller, hard_reward, config
        self.decode = decode if decode is not None else (lambda x: x)
        self.smooth_reward = smooth_reward
        if config.method == "am" and smooth_reward is None:
            raise ValueError("privileged AM requires an explicit smooth_reward callback")
        if {id(p) for p in base.parameters()} & {id(p) for p in controller.parameters()}:
            raise ValueError("base and controller must not share parameters")
        freeze(base)
        _freeze_callback(hard_reward)
        _freeze_callback(smooth_reward)
        parameters = [p for p in controller.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("controller has no trainable parameters")
        self.device = parameters[0].device
        self.base_hash = state_hash(base)
        self.optimizer = torch.optim.Adam(parameters, lr=config.lr)
        self.noise_rng = torch.Generator(device=self.device).manual_seed(config.seed + 11)
        self.times_rng = torch.Generator(device=self.device).manual_seed(config.seed + 23)
        self.ea_rng = torch.Generator(device=self.device).manual_seed(config.seed + 37)
        self.completed_batches = 0
        self.counters = {
            "training_reward_queries": 0, "smooth_reward_evaluations": 0,
            "evaluation_reward_queries": 0, "optimizer_updates": 0, "rollout_batches": 0,
            "rollout_transitions": 0, "base_drift_evaluations": 0,
            "controller_forward_examples": 0, "base_vjp_examples": 0,
            "source_sample_exposures": 0, "target_sample_exposures": 0,
            "intermediate_task_rewards": 0, "training_seconds": 0.0,
        }

    def ea_weight(self, batch_index: int) -> float:
        if self.config.method == "ea_grpo":
            return 1.0
        if self.config.method != "ea_then_grpo":
            return 0.0
        start, end = self.config.ea_anneal_start, self.config.ea_anneal_end
        if batch_index <= start:
            return 1.0
        return max(0.0, min(1.0, (end - batch_index) / (end - start)))

    @torch.no_grad()
    def _score(self, endpoint: Tensor) -> Tensor:
        result = self.hard_reward(self.decode(endpoint))
        if not isinstance(result, Tensor) or result.shape != (len(endpoint),):
            raise ValueError("hard_reward must return a tensor with shape [batch]")
        result = result.to(device=endpoint.device, dtype=endpoint.dtype).detach()
        _check_finite(result, "hard terminal reward")
        if not ((result == 0) | (result == 1)).all():
            raise ValueError("hard_reward must be strictly binary; pass smooth rewards only to AM")
        self.counters["training_reward_queries"] += len(endpoint)
        return result

    def _rollout(self, x0: Tensor, noise: Tensor) -> Rollout:
        self.base.eval()
        self.controller.eval()
        result = em_rollout(self.base, x0, self.config.steps, self.config.sigma,
                            control=self.controller, noise=noise, store=True)
        n = len(x0) * self.config.steps
        self.counters["rollout_transitions"] += n
        self.counters["base_drift_evaluations"] += n
        self.counters["controller_forward_examples"] += n
        return result

    @torch.no_grad()
    def collect_batch(self, source_batch: Tensor, batch_index: int | None = None) -> PolicyBatch:
        cfg = self.config
        b, g, n = cfg.groups, cfg.group_size, cfg.steps
        if source_batch.ndim != 4 or len(source_batch) != b:
            raise ValueError(f"source_batch must have shape [{b},C,H,W]")
        if source_batch.device != self.device:
            raise ValueError("source batch and controller must be on the same device")
        index = self.completed_batches + 1 if batch_index is None else int(batch_index)
        if index < 1:
            raise ValueError("batch_index is one-based")
        image_shape = tuple(source_batch.shape[1:])
        noise = torch.randn((n, b, g) + image_shape, dtype=source_batch.dtype,
                            device=self.device, generator=self.noise_rng)
        shift = torch.zeros_like(noise)
        weight = self.ea_weight(index)
        active = cfg.method in {"ea_grpo", "ea_then_grpo"} and weight > 0
        trigger = torch.zeros(b, device=self.device, dtype=torch.bool)

        def part(group_noise: Tensor) -> tuple[Rollout, Tensor]:
            count = group_noise.shape[2]
            sources = source_batch[:, None].expand((b, count) + image_shape).reshape((b * count,) + image_shape)
            result = self._rollout(sources, group_noise.reshape((n, b * count) + image_shape))
            return result, self._score(result.endpoint).reshape(b, count)

        if active:
            first, first_r = part(noise[:, :, :4])
            trigger = first_r.sum(dim=1) == 0
            coarse = torch.randn((b * 4, image_shape[0], 4, 4), dtype=source_batch.dtype,
                                 device=self.device, generator=self.ea_rng)
            direction = F.interpolate(coarse, size=image_shape[-2:], mode="bilinear", align_corners=False)
            direction = direction / direction.flatten(1).norm(dim=1).clamp_min(1e-12).reshape(-1, 1, 1, 1)
            direction = direction.reshape((b, 4) + image_shape)
            envelope = torch.sin(math.pi * (torch.arange(n, device=self.device, dtype=source_batch.dtype) + .5) / n)
            scale = envelope.reshape(n, 1, 1, 1, 1, 1) * trigger.reshape(1, b, 1, 1, 1, 1)
            shift[:, :, 4:] = cfg.ea_amplitude * weight * scale * direction.unsqueeze(0)
            second, second_r = part(noise[:, :, 4:] + shift[:, :, 4:])

            def merge(left: Tensor, right: Tensor, time_axis: bool) -> Tensor:
                if time_axis:
                    k = left.shape[0]
                    tail = tuple(left.shape[2:])
                    return torch.cat((left.reshape((k, b, 4) + tail), right.reshape((k, b, 4) + tail)), 2).reshape((k, b * g) + tail)
                tail = tuple(left.shape[1:])
                return torch.cat((left.reshape((b, 4) + tail), right.reshape((b, 4) + tail)), 1).reshape((b * g,) + tail)

            rollout = Rollout(merge(first.endpoint, second.endpoint, False),
                              merge(first.states, second.states, True),
                              merge(first.noise, second.noise, True),
                              merge(first.controls, second.controls, True),
                              merge(first.kl_steps, second.kl_steps, True))
            rewards = torch.cat((first_r, second_r), dim=1)
        else:
            rollout, rewards = part(noise)
        costs = rollout.kl_steps.reshape(n, b, g)
        values = rewards.unsqueeze(0) - cfg.beta * exclusive_future_sum(costs)
        if active:
            pilots = leave_one_out(values[:, :, :4], dim=2)
            bonus = cfg.ea_bonus * weight * trigger[:, None] * rewards[:, 4:]
            proposals = values[:, :, 4:] + bonus.unsqueeze(0) - values[:, :, :4].mean(dim=2, keepdim=True)
            advantages = torch.cat((pilots, proposals), dim=2)
        elif cfg.method == "flow_grpo":
            normalized = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, unbiased=False, keepdim=True) + 1e-4)
            advantages = normalized.unsqueeze(0).expand_as(values)
        elif cfg.method == "dpok":
            advantages = leave_one_out(rewards, dim=1).unsqueeze(0).expand_as(values)
        else:
            advantages = leave_one_out(values, dim=2)
        selected = torch.randperm(n, device=self.device, generator=self.times_rng)[:cfg.time_samples].sort().values
        self.counters["source_sample_exposures"] += b
        self.counters["rollout_batches"] += 1
        return PolicyBatch(rollout, rewards.detach(), advantages.detach(), selected, index, weight,
                           active, trigger, shift.reshape((n, b * g) + image_shape))

    def optimize_batch(self, batch: PolicyBatch) -> dict:
        """Reuse a detached batch. This never calls the hard reward again."""
        cfg, rollout, selected = self.config, batch.rollout, batch.selected_steps
        h = 1.0 / cfg.steps
        if rollout.states is None:
            raise ValueError("optimization requires stored states")
        state = rollout.states[selected].flatten(0, 1).detach()
        old = rollout.controls[selected].flatten(0, 1).detach()
        innovation = rollout.noise[selected].flatten(0, 1).detach()
        advantage = batch.advantages[selected].reshape(-1).detach()
        local_time = (selected.to(state.dtype) * h)[:, None].expand(-1, rollout.endpoint.shape[0]).reshape(-1)
        target = None
        if cfg.method == "ram_local":
            target = ram_local_targets(self.base, state, local_time, innovation, advantage,
                                       dt=h, beta=cfg.beta, chunk_size=cfg.vjp_batch_size)
            self.counters["base_drift_evaluations"] += len(state)
            self.counters["base_vjp_examples"] += len(state)
        elif cfg.method == "am":
            target = am_targets(self.base, rollout.states, selected, self.smooth_reward, self.decode,
                                dt=h, sigma=cfg.sigma, beta=cfg.beta).flatten(0, 1)
            self.counters["smooth_reward_evaluations"] += len(rollout.endpoint)
            n = len(rollout.endpoint) * cfg.steps
            self.counters["base_drift_evaluations"] += n
            self.counters["base_vjp_examples"] += n
        epochs = []
        self.controller.train()
        self.base.eval()
        for epoch in range(cfg.epochs):
            self.optimizer.zero_grad(set_to_none=True)
            new = self.controller(state, local_time)
            self.counters["controller_forward_examples"] += len(state)
            kl = control_kl(new, h)
            logratio = gaussian_control_logratio(new, old, innovation, h)
            _check_finite(logratio, "transition log ratio")
            ratio, clipped = None, None
            if target is None:
                ratio = logratio.exp()
                _check_finite(ratio, "transition likelihood ratio (reduce learning rate if this overflows)")
                clipped = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
            if target is not None:
                loss = cfg.beta * control_kl(new - target, h).mean()
            elif cfg.method == "dpok":
                # Unclipped action-level importance weighting for reused epochs.
                # At theta_old this equals the score-function DPOK gradient.
                loss = -(ratio * advantage).mean() + cfg.beta * kl.mean()
            else:
                surrogate = torch.minimum(ratio * advantage, clipped * advantage)
                loss = -surrogate.mean() + cfg.beta * kl.mean()
            _check_finite(loss, "fine-tuning loss")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.controller.parameters(), cfg.grad_clip)
            _check_finite(grad_norm, "controller gradient norm")
            self.optimizer.step()
            self.counters["optimizer_updates"] += 1
            if any(not torch.isfinite(p).all() for p in self.controller.parameters()):
                raise FloatingPointError("nonfinite controller parameters")
            if any(p.grad is not None for p in self.base.parameters()):
                raise RuntimeError("frozen base unexpectedly received a gradient")
            with torch.no_grad():
                is_ppo = cfg.method not in {"dpok", "ram_local", "am"}
                epochs.append({
                    "epoch": epoch + 1, "loss": float(loss.detach()), "gradient_norm": float(grad_norm),
                    "mean_step_kl": float(kl.mean()), "logratio_mean": float(logratio.mean()),
                    "ratio_mean": float(ratio.mean()) if ratio is not None else None,
                    "ratio_min": float(ratio.min()) if ratio is not None else None,
                    "ratio_max": float(ratio.max()) if ratio is not None else None,
                    "clip_fraction": float(((ratio - 1).abs() > cfg.clip_ratio).float().mean()) if is_ppo else 0.0,
                    "active_clip_fraction": float((clipped * advantage < ratio * advantage).float().mean()) if is_ppo else 0.0,
                })
        costs = rollout.kl_steps.sum(0)
        rewards = batch.rewards
        self.completed_batches = max(self.completed_batches, batch.batch_index)
        return {
            "batch": batch.batch_index, "method": cfg.method,
            "loss": epochs[-1]["loss"], "gradient_norm": epochs[-1]["gradient_norm"],
            "epochs": epochs, "optimizer_updates": self.counters["optimizer_updates"],
            "training_reward_queries": self.counters["training_reward_queries"],
            "reward_mean": float(rewards.mean()), "reward_successes": int(rewards.sum()),
            "scored_paths": rewards.numel(),
            "all_fail_group_fraction": float((rewards.sum(1) == 0).float().mean()),
            "all_success_group_fraction": float((rewards.sum(1) == cfg.group_size).float().mean()),
            "mixed_reward_group_fraction": float((rewards.min(1).values != rewards.max(1).values).float().mean()),
            "advantage_mean": float(advantage.mean()), "advantage_sd": float(advantage.std(unbiased=False)),
            "sampled_path_control_cost": float(costs.mean()), "sampled_path_control_cost_max": float(costs.max()),
            "max_clip_fraction": max(item["clip_fraction"] for item in epochs),
            "max_active_clip_fraction": max(item["active_clip_fraction"] for item in epochs),
            "ea_weight": batch.ea_weight, "ea_active": batch.ea_active,
            "ea_triggered_groups": int(batch.ea_trigger.sum()),
            "exploratory_successes": int((rewards[:, 4:] * batch.ea_trigger[:, None]).sum()) if batch.ea_active else 0,
            "proposal_shift_norm_max": float(batch.proposal_shift.flatten(2).norm(dim=2).max()),
            "hard_reward_requires_grad": bool(rewards.requires_grad),
            "source_count": cfg.groups, "intermediate_task_rewards": 0,
            "target_rms": float(target.square().mean().sqrt()) if target is not None else None,
        }

    def train_batch(self, source_batch: Tensor, batch_index: int | None = None) -> dict:
        started = time.perf_counter()
        result = self.optimize_batch(self.collect_batch(source_batch, batch_index))
        self.counters["training_seconds"] += time.perf_counter() - started
        result["training_seconds"] = self.counters["training_seconds"]
        return result

    def state_dict(self) -> dict:
        return {
            "format": "bridge-mnist-finetune-v1", "config": asdict(self.config),
            "base_hash": self.base_hash, "controller": self.controller.state_dict(),
            "optimizer": self.optimizer.state_dict(), "counters": dict(self.counters),
            "completed_batches": self.completed_batches,
            "noise_rng": self.noise_rng.get_state(), "times_rng": self.times_rng.get_state(),
            "ea_rng": self.ea_rng.get_state(),
            "control_units": "diffusion_drift_v", "transition_variance": self.config.sigma**2 / self.config.steps,
            "last_step_stochastic": True, "frozen_base": True,
        }

    def load_state_dict(self, checkpoint: dict) -> None:
        if checkpoint.get("format") != "bridge-mnist-finetune-v1":
            raise ValueError("unknown fine-tune checkpoint format")
        if checkpoint["base_hash"] != state_hash(self.base):
            raise ValueError("checkpoint references a different base model")
        if checkpoint["config"] != asdict(self.config):
            raise ValueError("resume requires the same fine-tuning configuration")
        self.controller.load_state_dict(checkpoint["controller"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.counters = dict(checkpoint["counters"])
        self.completed_batches = int(checkpoint["completed_batches"])
        self.noise_rng.set_state(checkpoint["noise_rng"])
        self.times_rng.set_state(checkpoint["times_rng"])
        self.ea_rng.set_state(checkpoint["ea_rng"])


def run_finetune(
    base: nn.Module,
    controller: nn.Module,
    source_fit: Tensor,
    hard_reward: Callable[[Tensor], Tensor],
    config: RLConfig,
    *,
    decode: Callable[[Tensor], Tensor] | None = None,
    smooth_reward: Callable[[Tensor], Tensor] | None = None,
    evaluate: Callable[[Finetuner, int], dict] | None = None,
    outdir: str | Path | None = None,
) -> dict:
    """Optional orchestration wrapper; calling it launches the configured run.

    ``evaluate(trainer, batch_index)`` returns scalar metrics, optionally a
    ``reward_queries`` count. Evaluation results never enter the optimizer.
    No data downloads or pretraining are performed by this function.
    """
    if source_fit.ndim != 4 or len(source_fit) == 0:
        raise ValueError("source_fit must be a nonempty [B,C,H,W] tensor")
    trainer = Finetuner(base, controller, hard_reward, config, decode=decode, smooth_reward=smooth_reward)
    source_rng = torch.Generator(device=source_fit.device).manual_seed(config.seed + 3)
    records, trace = [], []

    def assess(index: int) -> None:
        if evaluate is None:
            return
        metrics = evaluate(trainer, index)
        trainer.counters["evaluation_reward_queries"] += int(metrics.get("reward_queries", 0))
        trace.append({"batch": index, "queries": trainer.counters["training_reward_queries"],
                      "optimizer_updates": trainer.counters["optimizer_updates"],
                      "training_seconds": trainer.counters["training_seconds"], "metrics": metrics})

    assess(0)
    for index in range(1, config.batches + 1):
        rows = torch.randint(len(source_fit), (config.groups,), generator=source_rng, device=source_fit.device)
        records.append(trainer.train_batch(source_fit[rows], index))
        if index % config.eval_every == 0 or index == config.batches:
            assess(index)
    if state_hash(base) != trainer.base_hash:
        raise RuntimeError("base weights changed during fine-tuning")
    result = {"status": "complete", "config": asdict(config), "trace": trace, "batches": records,
              "counters": dict(trainer.counters), "base_hash": trainer.base_hash,
              "controller_parameters": parameter_count(controller),
              "reward_access": "smooth_terminal_privileged" if config.method == "am" else "binary_terminal_only",
              "source_distribution_preserved_by_sampling": True,
              "global_endpoint_tilt_guaranteed": False}
    if outdir is not None:
        directory = Path(outdir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (directory / "updates.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
        torch.save(trainer.state_dict(), directory / "controller.pt")
    return result
