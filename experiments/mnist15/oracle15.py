"""Privileged target-data bridge matching for the MNIST15 pilot.

This module never loads data. The caller must pass the FIT partition only.
It fits the same residual controller used by RL, leaving the supplied bridge
and its deterministic final transition frozen. See oracle_notes15.md.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable

import torch


@torch.no_grad()
def select_oracle_subset(
    pixels: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    task: dict,
    reward_model: torch.nn.Module | None = None,
    batch_size: int = 256,
) -> tuple[torch.Tensor, dict]:
    """Return FIT row indices satisfying the target class and fixed attribute.

    When reward_model is supplied, its hard argmax criterion is imposed as well.
    This makes every oracle target acceptable to the exact RL terminal scorer.
    The true class label is an extra privileged restriction. Classifier calls
    here belong to oracle setup, never to a zero-information RL update.
    """
    if task.get('attribute', 'mean_ink') != 'mean_ink':
        raise ValueError('This oracle implements the precommitted mean_ink task')
    target = int(task['target_label'])
    threshold = float(task['threshold'])
    ink = pixels.flatten(1).mean(1)
    true_target = labels == target
    mask = true_target & (ink >= threshold)
    candidate_rows = mask.nonzero(as_tuple=True)[0]
    oracle_setup_classifier_evals = 0
    if reward_model is not None:
        reward_model.eval()
        accepted = []
        for rows in candidate_rows.split(batch_size):
            logits = reward_model(pixels[rows])
            accepted.append(logits.argmax(-1) == target)
            oracle_setup_classifier_evals += int(rows.numel())
        if accepted:
            candidate_rows = candidate_rows[torch.cat(accepted)]
    if not len(candidate_rows):
        raise ValueError('No FIT target samples satisfy the fixed oracle criterion')
    selected_original = indices[candidate_rows].to(torch.int64).cpu().numpy()
    metadata = {
        'partition': 'fit',
        'target_label': target,
        'attribute': 'mean_ink',
        'threshold': threshold,
        'comparison': '>=',
        'true_target_count': int(true_target.sum()),
        'true_target_attribute_count': int(mask.sum()),
        'selected_count': int(candidate_rows.numel()),
        'frozen_reward_argmax_filter': reward_model is not None,
        'oracle_setup_classifier_evaluations': oracle_setup_classifier_evals,
        'selected_original_indices_sha256': hashlib.sha256(
            selected_original.tobytes()).hexdigest(),
    }
    return candidate_rows, metadata


def reference_parameters(task: dict) -> dict:
    """Actual upstream one-step noise and matching reference diffusivity."""
    steps = int(task.get('steps', 30))
    eps = float(task.get('eps', 10.0))
    mode = task.get('noise_mode', 'upstream')
    if steps < 2 or eps <= 0:
        raise ValueError('Need >=2 steps and positive stochastic variance')
    h = 1.0 / steps
    if mode == 'upstream':
        s = math.sqrt(eps) * h
    elif mode in ('em', 'euler', 'standard_em'):
        s = math.sqrt(eps * h)
    else:
        raise ValueError(mode)
    return dict(steps=steps, h=h, stochastic_std=s,
                stochastic_variance=s*s, reference_diffusivity=s*s/h,
                final_transition='frozen deterministic map',
                final_control_used=False)


class GTBridgeMatching:
    """One-sided Brownian-bridge drift regression with privileged target data.

    Independent endpoint coupling is used. There is no alternating DSBM/IPF,
    no test access, and no claim that this is a converged SB solver. We sample
    only times k/N, k in [0,N-2], where the deployment controller is active.
    """

    def __init__(
        self,
        task: dict,
        source_pixels: torch.Tensor,
        target_pixels: torch.Tensor,
        source_indices: torch.Tensor,
        target_indices: torch.Tensor,
        normalize_fn: Callable[[torch.Tensor], torch.Tensor],
    ):
        if len(source_pixels) == 0 or len(target_pixels) == 0:
            raise ValueError('Source and target FIT pools must be nonempty')
        self.task = dict(task)
        self.ref = reference_parameters(task)
        self.source = normalize_fn(source_pixels).detach().reshape(len(source_pixels), -1)
        self.target = normalize_fn(target_pixels).detach().reshape(len(target_pixels), -1)
        if self.source.shape[1] != self.target.shape[1]:
            raise ValueError('Source and target dimensions differ')
        if not torch.isfinite(self.source).all() or not torch.isfinite(self.target).all():
            raise ValueError('Nonfinite normalized FIT samples')
        self.source_indices = source_indices.detach().to(torch.int64)
        self.target_indices = target_indices.detach().to(torch.int64)
        self.updates = 0
        self.source_exposures = 0
        self.target_exposures = 0

    def step(
        self,
        control: torch.nn.Module,
        base: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        generator: torch.Generator,
        batch_size: int,
        max_grad_norm: float = 1.0,
        control_call: Callable | None = None,
    ) -> dict:
        """One optimizer update. No task reward or reward gradient is queried.

        control_call, when supplied, has signature (control, flat_x, local_t),
        with local_t a [B] tensor. By default control(flat_x, local_t) is used.
        The base adapter receives global time = stage + local_t.
        """
        device = self.source.device
        if device.type != 'cpu':
            raise ValueError('This audited pilot sampler is CPU-only')
        h = self.ref['h']
        s = self.ref['stochastic_std']
        D = self.ref['reference_diffusivity']
        N = self.ref['steps']
        stage = int(self.task['stage'])
        source_rows = torch.randint(len(self.source), (batch_size,), generator=generator)
        target_rows = torch.randint(len(self.target), (batch_size,), generator=generator)
        k = torch.randint(N - 1, (batch_size,), generator=generator)
        t = k.to(self.source.dtype) * h
        x0 = self.source[source_rows]
        y = self.target[target_rows]
        z = torch.randn(x0.shape, dtype=x0.dtype, generator=generator)
        tc = t[:, None]
        xt = (1 - tc) * x0 + tc * y + torch.sqrt(D * tc * (1 - tc)) * z
        target_drift = (y - xt) / (1 - tc)
        base.eval()
        with torch.no_grad():
            drift = base.drift(xt, stage + tc, stage)
            target_u = (h / s) * (target_drift - drift)
        control.train()
        optimizer.zero_grad(set_to_none=True)
        pred_u = control(xt, t) if control_call is None else control_call(control, xt, t)
        pred_u = pred_u.reshape_as(target_u)
        loss = (pred_u - target_u).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite GT-BM loss')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(control.parameters(), max_grad_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError('Nonfinite GT-BM gradient-clipping norm')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in control.parameters()):
            raise FloatingPointError('Nonfinite GT-BM controller parameter')
        self.updates += 1
        self.source_exposures += batch_size
        self.target_exposures += batch_size
        return {
            'loss': float(loss.detach()),
            'gradient_norm': float(grad_norm),
            'target_u_rms': float(target_u.square().mean().sqrt()),
            'prediction_u_rms': float(pred_u.detach().square().mean().sqrt()),
            'base_drift_rms': float(drift.square().mean().sqrt()),
            'target_drift_rms': float(target_drift.square().mean().sqrt()),
            'optimizer_updates': self.updates,
            'source_sample_exposures': self.source_exposures,
            'target_sample_exposures': self.target_exposures,
            'task_reward_queries': 0,
            'intermediate_task_rewards': 0,
            'bridge_training_points': self.target_exposures,
        }

    def metadata(self) -> dict:
        return {
            'method': 'gt_bridge_matching',
            'privileged': True,
            'training_partition': 'fit',
            'endpoint_coupling': 'independent real FIT source and target draws',
            'trained_parameters': 'same residual CNN as RL methods',
            'frozen_base': True,
            'source_pool_size': len(self.source),
            'target_pool_size': len(self.target),
            'reference': self.ref,
            'loss': 'mean squared whitened residual drift regression',
            'time_grid': 'k/N for k=0,...,N-2; deterministic last map not trained',
            'task_reward_queries': 0,
            'optimizer_updates': self.updates,
            'source_sample_exposures': self.source_exposures,
            'target_sample_exposures': self.target_exposures,
            'caveat': ('Brownian interpolation matches the stochastic-step diffusivity, '
                       'not the full pretrained law or its frozen deterministic last map. '
                       'This is one-sided target-data matching, not full alternating DSBM '
                       'and not a guaranteed performance upper bound.'),
        }
