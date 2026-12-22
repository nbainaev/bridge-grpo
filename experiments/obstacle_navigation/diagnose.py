"""A matched ablation of archived EA on the terminal-reward navigation tasks."""

import argparse
import hashlib
import importlib
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path

GROUPS = 12
PILOTS = 8
ITERATIONS = 80
PASSES = 4
ARMS = {
    # (proposal amplitude, auxiliary loss weighting)
    "grpo": (0.0, "none"),
    "ea4": (4.0, "elite"),
    "ea4_no_aux": (4.0, "none"),
    "ea4_is_aux": (4.0, "importance"),
    "ea4_batch_aux": (4.0, "batch"),
    "ea2": (2.0, "elite"),
}

ARCHIVE = None
BRIDGE = None
TERMINAL = None
MAPS = None


def init_worker(archive):
    global ARCHIVE, BRIDGE, TERMINAL, MAPS
    ARCHIVE = archive
    sys.path.insert(0, str(archive))
    BRIDGE = importlib.import_module("run")
    TERMINAL = importlib.import_module("nav_terminal")
    BRIDGE.beta = 0.1
    MAPS = {name: torch.tensor(rectangles) for name, rectangles in BRIDGE.MAPS.items()}
    MAPS["deep_wall"] = TERMINAL.e.MAP
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def metrics(path, rect):
    hits = BRIDGE.collide(path[:, :-1], path[:, 1:], rect).sum(dim=1)
    goal = torch.cdist(path[:, -1], BRIDGE.TGT).amin(dim=1) < BRIDGE.rad
    length = (path[:, 1:] - path[:, :-1]).norm(dim=-1).sum(dim=1)
    reward = (
        3 * goal.float()
        - BRIDGE.hit_coef * hits
        - BRIDGE.length_coef * (torch.round(length / 0.25) * 0.25)
    )
    return reward, goal & (hits == 0), hits, length


def shortest(start, rect, name):
    if name == "deep_wall":
        return TERMINAL.e.shortest(start)
    # Archived visibility-graph convention for these two maps.
    lower, upper = rect[:, :2], rect[:, 2:]
    corners = torch.stack((lower, rect[:, [0, 3]], rect[:, [2, 1]], upper), dim=1)
    corners += 1e-4 * corners.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    vertices = corners.reshape(-1, 2)
    embedded = ((vertices[:, None] >= lower) & (vertices[:, None] <= upper)).all(dim=-1).any(dim=-1)
    vertices = torch.cat((vertices[~embedded], BRIDGE.TGT))
    edges = torch.cdist(vertices, vertices)
    edges[BRIDGE.collide(vertices[:, None], vertices[None], rect)] = torch.inf
    edges.fill_diagonal_(0)
    tail = torch.as_tensor(shortest_path(edges.numpy(), directed=False), dtype=start.dtype)
    tail = tail[:, -2:].amin(dim=1)
    distances = torch.cdist(start, vertices)
    distances[BRIDGE.collide(start[:, None], vertices[None], rect)] = torch.inf
    return ((distances + tail).amin(dim=1) - BRIDGE.rad).clamp_min(0)


@torch.no_grad()
def evaluate(bridge, control, rect, name, seed, size):
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        start = BRIDGE.sample(size // BRIDGE.G, BRIDGE.SRC)
        noise = torch.randn(len(start), BRIDGE.G, BRIDGE.N, 2)
        paths, drift, _ = BRIDGE.rollout(
            bridge, control, start, torch.zeros(len(start), dtype=torch.long), noise
        )
        paths = paths.flatten(0, 1)
        reward, success, hits, length = metrics(paths, rect)
        distance = shortest(paths[:, 0], rect, name)
        valid = success & distance.isfinite()
        spl = torch.where(valid, distance / length.clamp_min(1e-8), 0).clamp(0, 1)
        kl = 0.5 * BRIDGE.dt * drift.square().sum(dim=(-1, -2))
        return {
            "spl": float(spl.mean()),
            "success": float(success.float().mean()),
            "collision": float((hits > 0).float().mean()),
            "hits": float(hits.float().mean()),
            "reward": float(reward.mean()),
            "kl": float(kl.mean()),
            "success_path_length": float(length[success].mean()) if success.any() else None,
        }
    finally:
        torch.random.set_rng_state(state)


def returns(path, control, rect):
    reward, success, hits, _ = metrics(path.flatten(0, 1), rect)
    leading = path.shape[:2]
    cost = 0.5 * BRIDGE.dt * control.square().sum(-1)
    continuation = reward.reshape(*leading, 1) - BRIDGE.beta * (BRIDGE.suffix(cost) - cost)
    return continuation, success.reshape(leading), reward.reshape(leading), hits.reshape(leading)


@torch.no_grad()
def collect(bridge, control, rect, amplitude):
    start = BRIDGE.sample(GROUPS, BRIDGE.SRC)
    first_noise = torch.randn(GROUPS, PILOTS, BRIDGE.N, 2)
    zero = torch.zeros_like(first_noise)
    first_path, first_u = TERMINAL.roll(bridge, control, start, first_noise, zero)
    first_value, first_success, _, _ = returns(first_path, first_u, rect)
    fail = ~first_success.any(1)
    angles = torch.rand(GROUPS, 1) * 2 * math.pi + torch.arange(4)[None] * math.pi / 2
    directions = amplitude * torch.stack((angles.cos(), angles.sin()), dim=-1)
    directions *= fail[:, None, None]
    window = (torch.arange(BRIDGE.N) * BRIDGE.dt < 0.55).float()
    shifts = directions[:, :, None] * window[None, None, :, None]
    proposal = torch.cat((zero[:, :4], shifts), dim=1)
    retry_noise = torch.randn_like(first_noise)
    retry_path, retry_u = TERMINAL.roll(bridge, control, start, retry_noise, proposal)
    retry_value, retry_success, retry_reward, retry_hits = returns(retry_path, retry_u, rect)
    standardized = retry_noise + math.sqrt(BRIDGE.dt) * proposal
    term = torch.einsum("bgnd,bknd->bgk", standardized, shifts) * math.sqrt(BRIDGE.dt)
    term -= 0.5 * BRIDGE.dt * shifts.square().sum((2, 3))[:, None]
    log_density = torch.cat(
        (torch.full((*term.shape[:2], 1), math.log(0.5)), term + math.log(0.125)), dim=-1
    ).logsumexp(-1)
    retry_weight = (-log_density).exp()
    shifted = proposal.square().sum((2, 3)) > 0
    elite = retry_success & fail[:, None] & shifted
    baseline = first_value.mean(1, keepdim=True)
    advantage = torch.cat(
        ((first_value - baseline) * PILOTS / (PILOTS - 1), retry_value - baseline), dim=1
    )
    return {
        "states": torch.cat((first_path[:, :, :-1], retry_path[:, :, :-1]), dim=1).reshape(-1, 2),
        "time": (torch.arange(BRIDGE.N).repeat(GROUPS * PILOTS * 2) * BRIDGE.dt).reshape(-1, 1),
        "old": torch.cat((first_u, retry_u), dim=1).reshape(-1, 2),
        "noise": torch.cat((first_noise, standardized), dim=1).reshape(-1, 2),
        "advantage": advantage.flatten(),
        "weights": torch.cat((torch.ones_like(retry_weight), retry_weight), dim=1)
        .repeat_interleave(BRIDGE.N, dim=1)
        .flatten(),
        "elite_mask": torch.cat((torch.zeros_like(first_success), elite), dim=1)
        .repeat_interleave(BRIDGE.N, dim=1)
        .flatten(),
        "shift": torch.cat((zero, proposal), dim=1).reshape(-1, 2),
        "fail": fail,
        "shifted": shifted,
        "elite": elite,
        "retry_weight": retry_weight,
        "retry_success": retry_success,
        "retry_reward": retry_reward,
        "retry_hits": retry_hits,
        "start": start,
        "retry_noise": retry_noise,
    }


def losses(control, batch, auxiliary):
    current = control(batch["states"], batch["time"])
    displacement = math.sqrt(BRIDGE.dt) * (current - batch["old"])
    log_ratio = (batch["noise"] * displacement).sum(-1) - 0.5 * displacement.square().sum(-1)
    ratio = log_ratio.exp()
    advantage = batch["advantage"]
    clipped = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    regularizer = 0.5 * BRIDGE.beta * BRIDGE.dt * current.square().sum(dim=-1)
    rl_loss = (batch["weights"] * (-clipped + regularizer)).mean()
    residual = current - batch["old"] - batch["shift"]
    mask = batch["elite_mask"]
    if auxiliary == "importance":
        mask = mask * batch["weights"]
    if auxiliary == "batch":
        denominator = current.shape[0]
    else:
        denominator = batch["elite_mask"].sum().clamp_min(1)
    aux_loss = 0.5 * BRIDGE.dt * (residual.square().sum(-1) * mask).sum() / denominator
    return rl_loss, aux_loss


def gradient_stats(control, rl_loss, aux_loss):
    parameters = tuple(control.parameters())
    rl = torch.cat(
        [grad.flatten() for grad in torch.autograd.grad(rl_loss, parameters, retain_graph=True)]
    )
    aux = torch.cat(
        [grad.flatten() for grad in torch.autograd.grad(aux_loss, parameters, retain_graph=True)]
    )
    norm_rl, norm_aux = rl.norm(), aux.norm()
    return {
        "pg_norm": float(norm_rl),
        "aux_norm": float(norm_aux),
        "aux_to_pg_norm": float(norm_aux / norm_rl) if norm_rl > 0 else None,
        "gradient_cosine": float(rl @ aux / (norm_rl * norm_aux))
        if norm_rl > 0 and norm_aux > 0
        else None,
    }


@torch.no_grad()
def paired_probe(bridge, control, batch, rect):
    fail, shifted = batch["fail"], batch["shifted"]
    if not shifted.any():
        return None
    eps = batch["retry_noise"][fail, 4:]
    original, _ = TERMINAL.roll(bridge, control, batch["start"][fail], eps, torch.zeros_like(eps))
    r, s, h, _ = metrics(original.flatten(0, 1), rect)
    weights = batch["retry_weight"][fail]
    elite = batch["elite"]
    return {
        "paths": int(shifted.sum()),
        "shift_success": int(batch["retry_success"][shifted].sum()),
        "same_noise_success": int(s.sum()),
        "shift_only_success": int((batch["retry_success"][shifted] & ~s).sum()),
        "retry_only_success": int((~batch["retry_success"][shifted] & s).sum()),
        "reward_delta_sum": float((batch["retry_reward"][shifted] - r).sum()),
        "hit_delta_sum": float((batch["retry_hits"][shifted] - h).sum()),
        "shift_weight_sum": float(batch["retry_weight"][shifted].sum()),
        "elite_count": int(elite.sum()),
        "elite_weight_sum": float(batch["retry_weight"][elite].sum()),
        "mean_mixture_ess_fraction": float(
            (weights.sum(dim=1).square() / weights.square().sum(dim=1) / PILOTS).mean()
        ),
    }


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(job):
    name, arm, seed, out, iterations = job
    file = out / f"{name}__{arm}__{seed}.json"
    if file.exists():
        return file.name
    rect = MAPS[name]
    torch.manual_seed(seed)
    bridge, _ = BRIDGE.load()
    control = BRIDGE.Net(64, zero=True)
    optimizer = torch.optim.Adam(control.parameters(), lr=0.001)
    amplitude, auxiliary = ARMS[arm]
    trace = [{"update": 0, "transitions": 0, **evaluate(bridge, control, rect, name, 1001, 1024)}]
    probes, diagnostics = [], []
    training_cpu = train_wall = 0.0
    for i in range(iterations):
        clock, cpu = time.perf_counter(), time.process_time()
        batch = collect(bridge, control, rect, amplitude)
        diagnostic = {
            "update": i + 1,
            "failed_groups": int(batch["fail"].sum()),
            "shifted_paths": int(batch["shifted"].sum()),
            "elites": int(batch["elite"].sum()),
        }
        sampled = i % 10 == 0 or i == iterations - 1
        if sampled:
            # Freeze probe paths before changing the controller.
            probe_clock, probe_cpu = time.perf_counter(), time.process_time()
            probe = paired_probe(bridge, control, batch, rect)
            clock += time.perf_counter() - probe_clock
            cpu += time.process_time() - probe_cpu
            if probe is not None:
                probes.append({"update": i + 1, **probe})
        for step in range(PASSES):
            rl_loss, aux_loss = losses(control, batch, auxiliary)
            if auxiliary == "none":
                loss = rl_loss
            else:
                loss = rl_loss + aux_loss
            if step == 0 and sampled and diagnostic["elites"]:
                diagnostic.update(gradient_stats(control, rl_loss, aux_loss))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        train_wall += time.perf_counter() - clock
        training_cpu += time.process_time() - cpu
        diagnostics.append(diagnostic)
        if (i + 1) % 10 == 0 or i == iterations - 1:
            trace.append(
                {
                    "update": i + 1,
                    "transitions": (i + 1) * GROUPS * 16 * BRIDGE.N,
                    **evaluate(bridge, control, rect, name, 1001, 1024),
                }
            )
    auc = np.trapezoid([row["spl"] for row in trace], [row["transitions"] for row in trace])
    result = {
        "map": name,
        "arm": arm,
        "seed": seed,
        "iterations": iterations,
        "auc_spl": float(auc / trace[-1]["transitions"]),
        "optimizer_updates": iterations * PASSES,
        "final": evaluate(bridge, control, rect, name, 2002, 4096),
        "trace": trace,
        "batch_diagnostics": diagnostics,
        "paired_probes": probes,
        "train_cpu_seconds": training_cpu,
        "train_wall_seconds": train_wall,
    }
    atomic_json(file, result)
    print(
        f"{file.name} AUC {result['auc_spl']:.4f} final SPL {result['final']['spl']:.4f}",
        flush=True,
    )
    return file.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--maps", nargs="+", default=["zigzag", "u_trap", "deep_wall"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 1042, 1043, 1044])
    args = parser.parse_args()
    if not 1 <= args.workers <= min(20, len(os.sched_getaffinity(0))) or args.iterations < 1:
        parser.error("Use a positive iteration count and no more than 20 available CPU workers")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = {
        "archive_base_sha256": hashlib.sha256((args.archive / "base.pt").read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "workers": args.workers,
        "iterations": args.iterations,
        "maps": args.maps,
        "arms": args.arms,
        "seeds": args.seeds,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError(f"{manifest} belongs to a different experiment")
    atomic_json(manifest, spec)
    jobs = [
        (name, arm, seed, args.output, args.iterations)
        for name, arm, seed in itertools.product(args.maps, args.arms, args.seeds)
    ]
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)), initializer=init_worker, initargs=(args.archive,)
    ) as pool:
        for _ in pool.map(run, jobs):
            pass
    print(f"Finished {len(jobs)} matched jobs.", flush=True)


if __name__ == "__main__":
    main()
