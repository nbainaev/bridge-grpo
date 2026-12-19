"""Fixed-policy probe of inherited collisions at the reported branching depth."""

import argparse
import json
import math
from pathlib import Path

import diagnose as d
import torch


@torch.no_grad()
def simulate(bridge, start, noise, offset=0, shift=None):
    state = start
    path = [state]
    scale = d.BRIDGE.sigma * math.sqrt(d.BRIDGE.dt)
    for step in range(noise.shape[-2]):
        flat = state.flatten(0, -2)
        time = torch.full_like(flat[:, :1], (offset + step) * d.BRIDGE.dt)
        drift = bridge(flat, time).reshape_as(state)
        if shift is not None:
            drift = drift + d.BRIDGE.sigma * shift
        state = state + d.BRIDGE.dt * drift + scale * noise[..., step, :]
        path.append(state)
    return torch.stack(path, dim=-2)


@torch.no_grad()
def probe(bridge, starts, depth):
    initial = d.BRIDGE.sample(starts, d.BRIDGE.SRC)[:, None].expand(-1, 4, -1)
    prefix_noise = torch.randn(starts, 4, depth, 2)
    prefix = simulate(bridge, initial, prefix_noise).reshape(-1, depth + 1, 2)
    initial = prefix[:, -1, None].expand(-1, 3, -1)
    suffix_length = d.BRIDGE.N - depth
    pilots = simulate(bridge, initial, torch.randn(len(prefix), 3, suffix_length, 2), depth)
    noise = torch.randn(len(prefix), 3, suffix_length, 2)
    retry = simulate(bridge, initial, noise, depth)
    angle = torch.rand(len(prefix), 1) * 2 * math.pi + torch.arange(3)[None] * 2 * math.pi / 3
    shift = 2 * torch.stack((angle.cos(), angle.sin()), dim=-1)
    proposal = simulate(bridge, initial, noise, depth, shift)
    results = {}
    for name, rect in d.MAPS.items():
        prefix_hit = d.BRIDGE.collide(prefix[:, :-1], prefix[:, 1:], rect).any(1)

        def succeeded(path, rect, prefix_hit):
            _, safe_success, _, _ = d.metrics(path.flatten(0, 1), rect)
            return safe_success.reshape(-1, 3) & ~prefix_hit[:, None]

        pilots_failed = ~succeeded(pilots, rect, prefix_hit).any(dim=1)
        ordinary = succeeded(retry, rect, prefix_hit)
        shifted = succeeded(proposal, rect, prefix_hit)
        results[name] = {
            "prefixes": len(prefix),
            "failed_pilot_prefixes": int(pilots_failed.sum()),
            "inherited_collision": int((prefix_hit & pilots_failed).sum()),
            "failed_but_safe_prefixes": int((~prefix_hit & pilots_failed).sum()),
            "rescued_prefixes": int((pilots_failed & shifted.any(1) & ~ordinary.any(1)).sum()),
            "spoiled_prefixes": int((pilots_failed & ordinary.any(1) & ~shifted.any(1)).sum()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--starts", type=int, default=512)
    args = parser.parse_args()
    d.init_worker(args.archive)
    bridge, _ = d.BRIDGE.load()
    rows = []
    for seed in (42, 43, 44, 1042, 1043, 1044):
        for depth in (8, 16, 24):
            torch.manual_seed(seed)
            rows.append({"seed": seed, "depth": depth, "maps": probe(bridge, args.starts, depth)})
    d.atomic_json(args.output, rows)
    print(json.dumps({"completed": len(rows), "starts_per_seed_and_depth": args.starts}))


if __name__ == "__main__":
    main()
