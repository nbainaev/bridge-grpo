"""Scientific checks for the Gaussian-Euler bridge pilot.

These are functional / estimator checks, not a claim that the finite-basis
corrector solves a general Schrodinger bridge exactly.  In particular, the
finite-step discrepancy of the published Local RAM target is EXPECTED and is
reported, rather than silently changing that algorithm to make it disappear.
Only aggregate diagnostics are written; Monte Carlo samples are not saved.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

import core


def _normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _mean_se(values: torch.Tensor) -> tuple[float, float]:
    return float(values.mean()), float(values.std(unbiased=True) / math.sqrt(values.numel()))


def run_checks() -> dict:
    torch.set_num_threads(1)
    rng = core.generator(130013)
    results = {}

    # Exact expectation of the *binary* terminal oracle under one Euler step.
    # d E[-5 + 5 I(Y > 0)] / du = 5 sqrt(h) phi(mu / (sigma sqrt(h))).
    # No derivative is taken through hard_reward: LR only uses scalar values.
    mc_n = 1_000_000
    h, sigma, x0, u = core.DT, core.SIGMA, 0.05, 0.1
    eps = torch.randn(mc_n, dtype=torch.float64, generator=rng)
    mu = x0 + sigma * h * u
    sd = sigma * math.sqrt(h)
    z = mu / sd
    y = torch.zeros(mc_n, 2, dtype=torch.float64)
    y[:, 1] = mu + sd * eps
    reward = core.hard_reward(y).double()
    mean_reward = -2.5 * math.erfc(z / math.sqrt(2.0))
    score_estimates = (reward - mean_reward) * math.sqrt(h) * eps
    observed, se = _mean_se(score_estimates)
    exact = 5.0 * math.sqrt(h) * _normal_pdf(z)
    error = observed - exact
    results['binary_terminal_lr_gradient'] = {
        'passed': abs(error) <= 5.0 * se,
        'samples': mc_n,
        'terminal_reward_values': sorted(float(v) for v in torch.unique(reward)),
        'dt': h, 'sigma': sigma, 'x0': x0, 'u': u,
        'exact_gradient': exact, 'mc_gradient': observed,
        'mc_standard_error': se, 'error_in_standard_errors': error / se,
        'baseline': 'analytic scalar expected reward; independent of innovation',
        'reward_gradient_used': False,
    }

    # The published Local RAM target reduces exactly to the score estimator
    # when the reference transition Jacobian is I.  Include beta != 1 so the
    # check can detect accidental reward/temperature scaling changes.
    class ZeroDrift(torch.nn.Module):
        def forward(self, states, times):
            return states * 0.0

    states = torch.randn(97, 2, generator=rng)
    times = torch.rand(97, 1, generator=rng)
    eps2 = torch.randn(97, 2, generator=rng)
    advantages = torch.randn(97, generator=rng)
    beta = 1.7
    actual = core.ram_local_target(ZeroDrift(), states, times, eps2, advantages, beta=beta)
    wanted = eps2 * advantages[:, None] / (beta * math.sqrt(core.DT))
    max_error = float((actual - wanted).abs().max())
    results['local_ram_identity_reference_jacobian'] = {
        'passed': torch.allclose(actual, wanted, rtol=2e-6, atol=2e-6),
        'dt': core.DT, 'beta': beta, 'max_absolute_error': max_error,
        'interpretation': 'pointwise reduction to epsilon * advantage / (beta sqrt(dt))',
    }

    # Finite-step analytic counterexample, intentionally retained in the report.
    # X1=(1+h*kappa)x + sigma*h*u + sigma*sqrt(h)epsilon, R=c*X1.
    # Exact DISCRETE optimum = sigma*c/beta.  Local RAM's expected regression
    # target is (1+h*kappa)*sigma*c/beta.  The error is O(h), not an index bug.
    kappa, slope, beta_linear = 2.0, 0.8, 1.0
    exact_optimum = sigma * slope / beta_linear
    linear_rows = []
    for step in (0.1, 0.05, 0.025):
        jacobian = 1.0 + step * kappa
        centered_reward = slope * sigma * math.sqrt(step) * eps
        target = jacobian * eps * centered_reward / (beta_linear * math.sqrt(step))
        mc_target, target_se = _mean_se(target)
        expected_target = jacobian * exact_optimum
        linear_rows.append({
            'dt': step, 'reference_step_jacobian': jacobian,
            'exact_discrete_optimal_u': exact_optimum,
            'expected_published_local_ram_target': expected_target,
            'mc_local_ram_target': mc_target, 'mc_standard_error': target_se,
            'expected_bias': expected_target - exact_optimum,
            'relative_expected_bias': jacobian - 1.0,
            'mc_matches_published_formula': abs(mc_target - expected_target) <= 5.0 * target_se,
        })

    class LinearDrift(torch.nn.Module):
        def forward(self, states, times):
            return kappa * states

    # Check the real core implementation at its configured step separately.
    actual_linear = core.ram_local_target(LinearDrift(), states, times, eps2, advantages)
    expected_linear = ((1.0 + core.DT * kappa) * eps2 * advantages[:, None]
                       / math.sqrt(core.DT))
    core_linear_ok = bool(torch.allclose(actual_linear, expected_linear, rtol=3e-6, atol=3e-6))
    results['local_ram_expected_finite_step_bias'] = {
        'passed': core_linear_ok and all(row['mc_matches_published_formula'] for row in linear_rows),
        'status': 'EXPECTED APPROXIMATION, not exact discrete policy gradient',
        'kappa': kappa, 'terminal_linear_reward_slope': slope,
        'beta': beta_linear, 'samples_per_dt': mc_n,
        'core_formula_matches_at_configured_dt': core_linear_ok,
        'core_max_absolute_error': float((actual_linear - expected_linear).abs().max()),
        'rows': linear_rows,
    }

    # Compare algebraic Gaussian transition ratios and analytic reference KL
    # with independent torch.distributions calculations in double precision.
    count = 211
    x = torch.randn(count, 2, generator=rng, dtype=torch.float64)
    drift = torch.randn(count, 2, generator=rng, dtype=torch.float64)
    old = torch.randn(count, 2, generator=rng, dtype=torch.float64)
    new = old + 0.3 * torch.randn(count, 2, generator=rng, dtype=torch.float64)
    noise = torch.randn(count, 2, generator=rng, dtype=torch.float64)
    mean_ref = x + h * drift
    mean_old = mean_ref + sigma * h * old
    mean_new = mean_ref + sigma * h * new
    next_x = mean_old + sd * noise
    delta = math.sqrt(h) * (new - old)
    algebra_log_ratio = (noise * delta).sum(-1) - 0.5 * delta.square().sum(-1)
    p_old = torch.distributions.Independent(torch.distributions.Normal(mean_old, sd), 1)
    p_new = torch.distributions.Independent(torch.distributions.Normal(mean_new, sd), 1)
    p_ref = torch.distributions.Independent(torch.distributions.Normal(mean_ref, sd), 1)
    distribution_log_ratio = p_new.log_prob(next_x) - p_old.log_prob(next_x)
    algebra_kl = 0.5 * h * new.square().sum(-1)
    distribution_kl = torch.distributions.kl_divergence(p_new, p_ref)
    ratio_error = float((algebra_log_ratio - distribution_log_ratio).abs().max())
    kl_error = float((algebra_kl - distribution_kl).abs().max())
    results['gaussian_transition_ratio_and_reference_kl'] = {
        'passed': ratio_error < 1e-11 and kl_error < 1e-11,
        'examples': count, 'max_log_ratio_absolute_error': ratio_error,
        'max_kl_absolute_error': kl_error,
        'comparison': 'independent torch.distributions.Normal log_prob and KL',
    }

    # All 25 conservative-potential feature derivatives, including anisotropic
    # scaling and flattened direction/knot order; no training fit is required.
    potential = core.Potential(center=[1.8, -0.3], scale=[0.7, 1.3])
    points = (2.0 * torch.randn(83, 2, generator=rng)).requires_grad_(True)
    features = potential.features(points)
    autodiff = torch.stack([
        torch.autograd.grad(features[:, j].sum(), points, retain_graph=j < 24)[0]
        for j in range(25)
    ], dim=-1)
    analytic = potential.gradients(points).detach()
    per_feature_error = (analytic - autodiff).abs().amax(dim=(0, 1))
    potential_ok = bool(torch.allclose(analytic, autodiff, rtol=3e-6, atol=3e-6))
    results['potential_all_25_feature_gradients'] = {
        'passed': potential_ok,
        'points': len(points), 'features': features.shape[1],
        'analytic_shape': list(analytic.shape),
        'max_absolute_error': float(per_feature_error.max()),
        'per_feature_max_absolute_error': per_feature_error.tolist(),
    }

    terminal = torch.tensor([[3.0, -1.0], [1.0, 0.0], [-4.0, 1.0]], requires_grad=True)
    terminal_scores = core.hard_reward(terminal)
    detached = not terminal_scores.requires_grad and terminal_scores.grad_fn is None
    values_ok = bool(torch.equal(terminal_scores, torch.tensor([-5.0, -5.0, 0.0])))
    results['hard_terminal_reward_interface'] = {
        'passed': detached and values_ok,
        'input_requires_grad': terminal.requires_grad,
        'output_requires_grad': terminal_scores.requires_grad,
        'output_has_grad_fn': terminal_scores.grad_fn is not None,
        'scores_at_negative_zero_positive_y': terminal_scores.tolist(),
        'interpretation': 'two-valued terminal score, including boundary y=0 as failure',
    }

    return {
        'schema_version': 1,
        'torch_version': torch.__version__,
        'threads': torch.get_num_threads(),
        'seed': 130013,
        'all_passed': all(bool(item['passed']) for item in results.values()),
        'checks': results,
        'scope': 'Estimator identities and implementation checks; no general TSBM convergence claim.',
    }


if __name__ == '__main__':
    report = run_checks()
    destination = core.ROOT / 'results' / 'checks.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not report['all_passed']:
        raise SystemExit('Scientific checks failed; inspect results/checks.json')
