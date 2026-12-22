"""Export paired particle paths from initialized, pretrained, and trained drifts."""

import argparse
import json
from pathlib import Path

import diagnose as d
import numpy as np
import torch


def select_methods(results, manifest):
    final = str(manifest["iterations"])
    winners = {}
    for name in manifest["maps"]:
        scores = {}
        for method in manifest["methods"]:
            rows = [
                json.loads((results / f"{name}__{method}__{seed}" / "metrics.json").read_text())
                for seed in manifest["seeds"]
            ]
            scores[method] = float(np.mean([row["held_out"][final]["spl"] for row in rows]))
        winners[name] = max(scores, key=scores.get)
    return winners


@torch.no_grad()
def sample(archive, results, output, particles, visual_seed, method=None):
    d.init_worker(archive)
    manifest = json.loads((results / "manifest.json").read_text())
    if method is not None and method not in manifest["methods"]:
        raise ValueError(f"{method} is absent from the run matrix")
    winners = dict.fromkeys(manifest["maps"], method) if method else select_methods(results, manifest)
    pretrained, _ = d.BRIDGE.load()
    # The archive's pretraining initializes the forward network from this seed.
    torch.manual_seed(2026)
    initialized = d.BRIDGE.Net(128, bridge=True).requires_grad_(False)
    rng = torch.Generator().manual_seed(2002)
    modes = torch.randint(len(d.BRIDGE.SRC), (particles,), generator=rng)
    start = d.BRIDGE.SRC[modes] + d.BRIDGE.std * torch.randn(particles, 2, generator=rng)
    noise = torch.randn(particles, 1, d.BRIDGE.N, 2, generator=rng)
    depths = torch.zeros(particles, dtype=torch.long)

    def simulate(bridge, control=None):
        return d.BRIDGE.rollout(bridge, control, start, depths, noise)[0][:, 0]

    before = simulate(initialized)
    after = simulate(pretrained)
    arrays = {
        "modes": modes.numpy(),
        "source": d.BRIDGE.SRC.numpy(),
        "target": d.BRIDGE.TGT.numpy(),
        "source_std": d.BRIDGE.std,
        "radius": d.BRIDGE.rad,
        "stages": np.asarray(
            ["Before DSBM pretraining", "After DSBM pretraining", "After navigation fine-tuning"]
        ),
        "map_names": np.asarray(manifest["maps"]),
        "visual_seed": visual_seed,
        "iterations": manifest["iterations"],
    }
    for name in manifest["maps"]:
        method = winners[name]
        path = results / f"{name}__{method}__{visual_seed}"
        control = d.BRIDGE.Net(64, zero=True).requires_grad_(False)
        control.load_state_dict(
            torch.load(path / f"controller_{manifest['iterations']:03d}.pt", weights_only=True)
        )
        paths = torch.stack((before, after, simulate(pretrained, control)))
        rect = d.MAPS[name]
        collisions = d.BRIDGE.collide(paths[..., :-1, :], paths[..., 1:, :], rect)
        collided = torch.nn.functional.pad(collisions.cumsum(-1) > 0, (1, 0))
        end = paths[:, :, -1].reshape(-1, 2)
        reached = (torch.cdist(end, d.BRIDGE.TGT).amin(1) < d.BRIDGE.rad).reshape(3, particles)
        arrays[f"{name}_paths"] = paths.numpy()
        arrays[f"{name}_collisions"] = collided.numpy()
        arrays[f"{name}_success"] = (reached & ~collided[..., -1]).numpy()
        arrays[f"{name}_rect"] = rect.numpy()
        arrays[f"{name}_method"] = method
    np.savez_compressed(output, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--particles", type=int, default=768)
    parser.add_argument("--visual-seed", type=int, default=42)
    parser.add_argument("--method", help="Use the same completed method for every map")
    args = parser.parse_args()
    sample(args.archive, args.results, args.output, args.particles, args.visual_seed, args.method)


if __name__ == "__main__":
    main()
