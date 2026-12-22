"""Small mathematical and adapter checks; no checkpoint optimization or test data."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'vendor/mnist_sb_light'
sys.path.insert(0, str(VENDOR))
from bridge_cpu import FrozenBridge, normalize, denormalize  # noqa: E402


def implementation_checks():
    import core15 as c
    class FakeBase:
        def drift(self, x, t, stage):
            if not torch.is_tensor(t):
                t = torch.full((len(x), 1), float(t), dtype=x.dtype)
            elif t.ndim == 1:
                t = t[:, None]
            return .03*x + .02*t + float(stage)*.01
    class FakeCtrl:
        def __call__(self, x, t):
            if not torch.is_tensor(t):
                t = torch.full((len(x), 1), float(t), dtype=x.dtype)
            elif t.ndim == 1:
                t = t[:, None]
            return .01*x + .02*t
    base, ctrl = FakeBase(), FakeCtrl()
    g = torch.Generator().manual_seed(15131)
    x = torch.randn(2, 1024, generator=g, dtype=torch.float64)
    eps = torch.randn(2, 3, c.K, 1024, generator=g, dtype=torch.float64)
    paths, controls, end = c.rollout(base, ctrl, x, eps, stage=1)
    assert paths.shape == (2, 3, 31, 1024)
    assert controls.shape == (2, 3, 29, 1024)
    assert torch.equal(paths[:, :, 0], x[:, None].expand(2, 3, 1024))
    errors = []
    for k in range(c.K):
        state = paths[:, :, k].reshape(6, 1024)
        expected = c.ref_map(base, state, k, 1) + c.SD * (
            ctrl(state, k*c.H) + eps[:, :, k].reshape(6, 1024))
        errors.append((expected - paths[:, :, k+1].reshape(6, 1024)).abs().max().item())
    assert max(errors) == 0
    assert torch.equal(c.ref_map(base, paths[:, :, -2].reshape(6, 1024), c.K, 1),
                       end.reshape(6, 1024))
    selected = torch.tensor([0, 5, 11, 28])
    states = paths[:, :, selected].reshape(-1, 1024)
    times = (selected.double()*c.H).repeat(6)
    noise = eps[:, :, selected].reshape(-1, 1024)
    advantage = torch.randn(len(states), generator=g, dtype=torch.float64)
    actual = c.local_ram_target(base, states, times, noise, advantage, .02, stage=1)
    expected = noise*(1+c.H*.03)*advantage[:, None]/.02
    error = (actual-expected).abs().max().item()
    assert error < 1e-10
    from evaluators15 import smooth_reward
    class ToyReward(torch.nn.Module):
        def forward(self, image):
            logits = torch.zeros(len(image), 10, dtype=image.dtype)
            logits[:, 7] = 3*image.flatten(1).mean(1)
            return logits
    reward_model = ToyReward()
    task = dict(stage=1, target_label=7, threshold=.1)
    actual_am = c.adjoint_targets(base, paths, reward_model, task, .02, selected)
    y = paths.reshape(6, 31, 1024)[:, -1].detach().requires_grad_(True)
    smooth = smooth_reward(c.denormalize(y), reward_model, 7, .1)
    terminal_gradient = torch.autograd.grad(smooth.sum()/.02, y)[0]
    expected_am = torch.stack([c.SD*(1+c.H*.03)**(c.N-int(k))*terminal_gradient
                               for k in selected], 1)
    am_error = (actual_am-expected_am).abs().max().item()
    assert am_error < 1e-10
    return dict(status='passed', dtype='float64 synthetic drift/control',
                bgt_layout=True, recurrent_equation_max_abs_error=max(errors),
                source_exactly_preserved=True, deterministic_final_exact=True,
                ram_scaling_error=error, am_current_state_scaling_error=am_error,
                controller_parameters=sum(p.numel() for p in c.Controller().parameters()))


def main():
    torch.set_num_threads(1)
    out = {}
    sha = []
    for line in (VENDOR / 'SHA256SUMS').read_text().splitlines():
        expected, rel = line.split()
        actual = hashlib.sha256((VENDOR / rel).read_bytes()).hexdigest()
        assert actual == expected
        sha.append(dict(file=rel, sha256=actual, passed=True))
    out['manifest_hash_checks'] = sha

    g = torch.Generator().manual_seed(151511)
    n, d = 4096, 17
    u_old = .1 * torch.randn(n, d, generator=g, dtype=torch.float64)
    u_new = .1 * torch.randn(n, d, generator=g, dtype=torch.float64)
    mean = torch.randn(n, d, generator=g, dtype=torch.float64)
    eps = torch.randn(n, d, generator=g, dtype=torch.float64)
    step = 1 / 30
    sd = math.sqrt(10) * step
    y = mean + sd * (u_old + eps)
    log_old = torch.distributions.Normal(mean + sd * u_old, sd).log_prob(y).sum(1)
    log_new = torch.distributions.Normal(mean + sd * u_new, sd).log_prob(y).sum(1)
    delta = u_new - u_old
    analytic = (eps * delta - .5 * delta.square()).sum(1)
    error = (analytic - (log_new - log_old)).abs().max().item()
    assert error < 1e-10
    out['whitened_likelihood_ratio_max_abs_error'] = error

    # Forward KL expectation under the new Gaussian has an analytic standard error.
    eps_kl = torch.randn(100000, d, generator=g, dtype=torch.float64)
    u_kl = .08 * torch.arange(1, d + 1, dtype=torch.float64) / d
    sampled_logratio = (eps_kl * u_kl).sum(1) + .5 * u_kl.square().sum()
    exact_kl = .5 * u_kl.square().sum().item()
    estimated_kl = sampled_logratio.mean().item()
    se = math.sqrt(2 * exact_kl / len(eps_kl))
    assert abs(estimated_kl - exact_kl) < 6 * se
    out['conditional_gaussian_kl'] = dict(exact=exact_kl, monte_carlo=estimated_kl,
                                         standard_error=se, dimensions=d)

    # A deterministic terminal map contributes no KL when shared by both laws,
    # but must be included when taking smooth reward derivatives.
    z = torch.tensor([.2, -.3], dtype=torch.float64, requires_grad=True)
    A = torch.tensor([[1.1, .2], [-.1, .9]], dtype=torch.float64)
    target = torch.tensor([.5, -.8], dtype=torch.float64)
    end = A @ z + .1
    reward = -.5 * (end - target).square().sum()
    actual_grad = torch.autograd.grad(reward, z)[0]
    expected_grad = -A.T @ (end.detach() - target)
    assert torch.allclose(actual_grad, expected_grad, atol=1e-12, rtol=0)
    out['deterministic_final_vjp_max_abs_error'] = (actual_grad - expected_grad).abs().max().item()

    # RAM local target after changing from continuous u to a whitened step shift.
    # For q=sigma_eff^2*h, whitened_u=sqrt(h)*u_cont. Thus the s factors cancel.
    J = torch.tensor([[1.04, .02], [-.01, .98]], dtype=torch.float64)
    eps_small = torch.tensor([.7, -.4], dtype=torch.float64)
    value = 2.3
    for sd_test in [math.sqrt(10) * step, math.sqrt(10 * step)]:
        score_target = value / sd_test * (J.T @ eps_small)
        whitened_from_adjoint = sd_test * score_target
        whitened_direct = value * (J.T @ eps_small)
        assert torch.allclose(whitened_from_adjoint, whitened_direct, atol=1e-12, rtol=0)
    out['ram_local_whitened_scaling'] = 'passed; V*J_ref.T*eps, no extra 1/s'

    bridge = FrozenBridge(dtype=torch.float32, refined=True)
    count = sum(p.numel() for p in bridge.forward_net.parameters()) + sum(
        p.numel() for p in bridge.forward_time.parameters())
    assert count == 84529
    saved = torch.load(VENDOR / 'weights/finetuning_end.pt', map_location='cpu', weights_only=True)
    assert all(torch.equal(v, saved['v_back_copy'][k].float())
               for k, v in bridge.backward_net.state_dict().items())
    wrong_forward_distance = sum((v - saved['v_fore_copy'][k].float()).square().sum().item()
                                 for k, v in bridge.backward_net.state_dict().items())
    assert wrong_forward_distance > 0
    out['checkpoint_loading'] = dict(parameters_per_direction=count,
        backward_matches_backward_state=True,
        backward_squared_distance_to_wrong_forward_state=wrong_forward_distance)

    train = np.load(VENDOR / 'data/mnist_train.npz')
    rows = np.flatnonzero(train['labels'] == 1)[:4]
    img = torch.tensor(np.stack([np.asarray(Image.fromarray(train['images'][i]).resize(
        (32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255 for i in rows]))[:, None]
    start = normalize(img)
    roundtrip = (denormalize(start) - img).abs().max().item()
    assert roundtrip < 1e-6
    out['normalization_roundtrip_max_abs_error'] = roundtrip

    out['adapter_noise'] = {}
    with torch.no_grad():
        for mode, expected_variance in [('upstream', 10 * step**2), ('euler', 10 * step)]:
            path = bridge.rollout(start, stage=0, steps=30, eps=10, noise_mode=mode,
                                  generator=torch.Generator().manual_seed(15119))
            residuals = []
            for k in range(30):
                residuals.append(path[:, k+1] - path[:, k] - step * bridge.drift(path[:, k], k*step, 0))
            residuals = torch.stack(residuals, 1)
            actual_variance = residuals[:, :-1].double().var(unbiased=False).item()
            last_abs = residuals[:, -1].abs().max().item()
            assert abs(actual_variance / expected_variance - 1) < .03
            assert last_abs < 2e-6
            out['adapter_noise'][mode] = dict(expected_variance_nonfinal=expected_variance,
                empirical_variance_nonfinal=actual_variance, final_residual_max_abs=last_abs,
                final_step_is_noiseless=True,
                standard_em=False if mode == 'euler' else None)

    # Exact finite-state illustration of the fixed-source versus global-tilt gap.
    mu = np.array([.5, .5])
    kernel = np.array([[.99, .01], [.1, .9]])
    weights = np.array([1., 10.])
    z_x = kernel @ weights
    conditional = (mu[:, None] * kernel * weights[None, :] / z_x[:, None]).sum(0)
    global_endpoint = (mu @ kernel) * weights
    global_endpoint /= global_endpoint.sum()
    global_source = mu * z_x / (mu @ z_x)
    assert abs(conditional[1] - global_endpoint[1]) > .3
    assert not np.allclose(global_source, mu)
    out['tilt_counterexample'] = dict(source=mu.tolist(), transition=kernel.tolist(),
        conditional_tilt_endpoint=conditional.tolist(), global_tilt_endpoint=global_endpoint.tolist(),
        source_under_global_path_tilt=global_source.tolist(),
        interpretation='Keeping the source fixed and reward/path-KL optimization does not imply the global endpoint tilt.')

    out['implementation'] = implementation_checks()
    out['status'] = 'passed'
    out['scope'] = 'Mathematical/adapter checks on TRAIN inputs only; no model optimization, no test reads.'
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/checks15.json').write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
