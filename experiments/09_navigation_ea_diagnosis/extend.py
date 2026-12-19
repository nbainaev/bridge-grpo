"""Long-budget navigation comparison and retained visualization checkpoints."""

import argparse
import hashlib
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import diagnose as d
import numpy as np
import torch

BRANCH_ARMS = ("branch_grpo", "branch_ea")
METHODS = (*d.ARMS, "am", "ram", *BRANCH_ARMS)
STAGES = (80, 160, 240)


@torch.no_grad()
def full_path(bridge, batch):
    states = batch["states"].reshape(-1, d.BRIDGE.N, 2)
    last = states[:, -1]
    t = torch.full_like(last[:, :1], 1 - d.BRIDGE.dt)
    drift = batch["old"].reshape_as(states)[:, -1]
    noise = batch["noise"].reshape_as(states)[:, -1]
    terminal = last + d.BRIDGE.dt * (bridge(last, t) + d.BRIDGE.sigma * drift)
    terminal += d.BRIDGE.sigma * math.sqrt(d.BRIDGE.dt) * noise
    return torch.cat((states, terminal[:, None]), dim=1)


def ram_target(bridge, batch):
    states = batch["states"].detach().requires_grad_()
    step = states + d.BRIDGE.dt * bridge(states, batch["time"])
    (gradient,) = torch.autograd.grad((step * batch["noise"]).sum(), states)
    scale = d.BRIDGE.beta * math.sqrt(d.BRIDGE.dt)
    return (gradient * batch["advantage"][:, None] / scale).detach()


@torch.no_grad()
def rollout_section(bridge, control, start, noise, offset=0, proposal=None):
    state = start
    path = [state]
    controls = []
    scale = d.BRIDGE.sigma * math.sqrt(d.BRIDGE.dt)
    for index in range(noise.shape[-2]):
        flat = state.flatten(0, -2)
        time = torch.full_like(flat[:, :1], (offset + index) * d.BRIDGE.dt)
        u = control(flat, time).reshape_as(state)
        drift = bridge(flat, time).reshape_as(state) + d.BRIDGE.sigma * u
        if proposal is not None:
            drift += d.BRIDGE.sigma * proposal
        state = state + d.BRIDGE.dt * drift + scale * noise[..., index, :]
        path.append(state)
        controls.append(u)
    return torch.stack(path, dim=-2), torch.stack(controls, dim=-2)


def flatten_segment(states, control, noise, advantage, offsets):
    time = torch.arange(offsets, offsets + states.shape[-2], dtype=states.dtype)
    time = time.expand(states.shape[:-1]).reshape(-1, 1) * d.BRIDGE.dt
    return (
        states.reshape(-1, 2),
        time,
        control.reshape(-1, 2),
        noise.reshape(-1, 2),
        advantage.flatten(),
    )


def baseline(value, mask):
    count = mask.sum(1, keepdim=True)
    total = (value * mask[:, :, None]).sum(1, keepdim=True)
    return value - (total - value * mask[:, :, None]) / (count[:, :, None] - 1).clamp_min(1)


@torch.no_grad()
def branch_batch(bridge, control, rect, exploration):
    depth, prefixes, leaves = 16, 4, 6
    end = d.BRIDGE.N - depth
    groups = d.GROUPS
    start = d.BRIDGE.sample(groups, d.BRIDGE.SRC)[:, None].expand(-1, prefixes, -1)
    first_noise = torch.randn(groups, prefixes, depth, 2)
    head, head_u = rollout_section(bridge, control, start, first_noise)
    head = head.flatten(0, 1)
    head_u = head_u.flatten(0, 1)
    initial = head[:, -1, None].expand(-1, leaves, -1)
    inherited = head[:, None, :-1].expand(-1, leaves, -1, -1)
    noise = torch.randn(len(head), leaves, end, 2)
    ordinary = torch.ones((len(head), leaves), dtype=torch.bool)
    offset = torch.zeros((len(head), leaves, 2))
    if exploration:
        pivots, pilot_u = rollout_section(bridge, control, initial[:, :3], noise[:, :3], depth)
        pilot_paths = torch.cat((inherited[:, :3], pivots), dim=2)
        _, success, _, _ = d.metrics(pilot_paths.flatten(0, 1), rect)
        fail = ~success.reshape(-1, 3).any(1)
        angle = torch.rand(len(head), 1) * 2 * math.pi + torch.arange(3)[None] * 2 * math.pi / 3
        offset[:, 3:] = 2 * torch.stack((angle.cos(), angle.sin()), dim=-1) * fail[:, None, None]
        ordinary[:, 3:] = ~fail[:, None]
        retries, retry_u = rollout_section(
            bridge, control, initial[:, 3:], noise[:, 3:], depth, offset[:, 3:]
        )
        suffix = torch.cat((pivots, retries), dim=1)
        suffix_u = torch.cat((pilot_u, retry_u), dim=1)
    else:
        suffix, suffix_u = rollout_section(bridge, control, initial, noise, depth)
    full = torch.cat((inherited, suffix), dim=2)

    reward, success, _, _ = d.metrics(full.flatten(0, 1), rect)
    head_cost = 0.5 * d.BRIDGE.dt * head_u.square().sum(-1)
    tail_cost = 0.5 * d.BRIDGE.dt * suffix_u.square().sum(-1)
    all_cost = torch.cat((head_cost[:, None].expand(-1, leaves, -1), tail_cost), dim=2)
    values = reward.reshape(-1, leaves, 1) - d.BRIDGE.beta * (d.BRIDGE.suffix(all_cost) - all_cost)
    head_value = (values[:, :, :depth] * ordinary[:, :, None]).sum(1) / ordinary.sum(1)[:, None]
    head_value = head_value.reshape(groups, prefixes, depth)
    head_a = (head_value - head_value.mean(1, keepdim=True)) * prefixes / (prefixes - 1)
    tail_a = baseline(values[:, :, depth:], ordinary)

    head_rows = flatten_segment(
        head[:, :-1], head_u, first_noise.flatten(0, 1), head_a.flatten(0, 1), 0
    )
    tail_rows = flatten_segment(suffix[:, :, :-1], suffix_u, noise, tail_a, depth)
    batch = dict(
        zip(
            ("states", "time", "old", "noise", "advantage"),
            (torch.cat(items) for items in zip(head_rows, tail_rows, strict=True)),
            strict=True,
        )
    )
    batch["weights"] = torch.cat(
        (torch.ones(len(head) * depth), ordinary.repeat_interleave(end, dim=1).flatten())
    )
    elite = ~ordinary & success.reshape(-1, leaves)
    batch["elite_mask"] = torch.cat(
        (
            torch.zeros(len(head) * depth, dtype=torch.bool),
            elite.repeat_interleave(end, dim=1).flatten(),
        )
    )
    batch["shift"] = torch.cat(
        (
            torch.zeros(len(head) * depth, 2),
            offset[:, :, None].expand(-1, -1, end, -1).reshape(-1, 2),
        )
    )
    return batch


def next_loss(control, method, batch, target):
    if target is not None:
        return (control(batch["states"], batch["time"]) - target).square().sum(-1).mean()
    if method in BRANCH_ARMS:
        policy, imitation = d.losses(control, batch, "elite")
        return policy + imitation if method == "branch_ea" else policy
    _, auxiliary = d.ARMS[method]
    policy, imitation = d.losses(control, batch, auxiliary)
    return policy if auxiliary == "none" else policy + imitation


def checkpoints(output, control, update):
    path = output / f"controller_{update:03d}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(control.state_dict(), temporary)
    temporary.replace(path)


def run(job):
    name, method, seed, directory, iterations = job
    output = directory / f"{name}__{method}__{seed}"
    output.mkdir(exist_ok=True)
    result = output / "metrics.json"
    if result.exists():
        return result

    torch.manual_seed(seed)
    bridge, _ = d.BRIDGE.load()
    control = d.BRIDGE.Net(64, zero=True)
    optimizer = torch.optim.Adam(control.parameters(), lr=0.001)
    rect = d.MAPS[name]
    trace = [{"update": 0, "transitions": 0, **d.evaluate(bridge, control, rect, name, 1001, 1024)}]
    held_out = {"0": d.evaluate(bridge, control, rect, name, 2002, 4096)}
    training_cpu = train_wall = 0.0
    for i in range(iterations):
        clock, cpu = time.perf_counter(), time.process_time()
        if method in BRANCH_ARMS:
            batch = branch_batch(bridge, control, rect, method == "branch_ea")
        else:
            amplitude = d.ARMS.get(method, (0.0, "none"))[0]
            batch = d.collect(bridge, control, rect, amplitude)

        target = None
        if method == "am":
            target = d.BRIDGE.adj_target(bridge, full_path(bridge, batch), rect, 10.0).reshape(
                -1, 2
            )
        elif method == "ram":
            target = ram_target(bridge, batch)

        for _ in range(d.PASSES):
            loss = next_loss(control, method, batch, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

        train_wall += time.perf_counter() - clock
        training_cpu += time.process_time() - cpu
        update = i + 1
        if update % 10 == 0 or update == iterations:
            trace.append(
                {
                    "update": update,
                    "transitions": update * d.GROUPS * 16 * d.BRIDGE.N,
                    **d.evaluate(bridge, control, rect, name, 1001, 1024),
                }
            )
        if update in STAGES or update == iterations:
            held_out[str(update)] = d.evaluate(bridge, control, rect, name, 2002, 4096)
            checkpoints(output, control, update)

    auc = np.trapezoid([row["spl"] for row in trace], [row["transitions"] for row in trace])
    data = {
        "map": name,
        "method": method,
        "seed": seed,
        "batches": iterations,
        "optimizer_updates": iterations * d.PASSES,
        "transitions": trace[-1]["transitions"],
        "auc_spl": float(auc / trace[-1]["transitions"]),
        "held_out": held_out,
        "trace": trace,
        "train_cpu_seconds": training_cpu,
        "train_wall_seconds": train_wall,
    }
    d.atomic_json(result, data)
    print(
        f"{output.name} {held_out[str(iterations)]['spl']:.4f} AUC {data['auc_spl']:.4f}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--maps",
        nargs="+",
        choices=("zigzag", "u_trap", "deep_wall"),
        default=["zigzag", "u_trap", "deep_wall"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 1042, 1043, 1044])
    args = parser.parse_args()
    if args.iterations < 1 or not 1 <= args.workers <= min(20, len(os.sched_getaffinity(0))):
        parser.error("Use a positive iteration count and at most 20 available CPU workers")
    args.output.mkdir(parents=True, exist_ok=True)
    spec = {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "diagnose_sha256": hashlib.sha256(Path(d.__file__).read_bytes()).hexdigest(),
        "archive_base_sha256": hashlib.sha256((args.archive / "base.pt").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "workers": args.workers,
        "iterations": args.iterations,
        "methods": args.methods,
        "maps": args.maps,
        "seeds": args.seeds,
    }
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError(f"{manifest} belongs to a different experiment")
    d.atomic_json(manifest, spec)
    jobs = [
        (name, method, seed, args.output, args.iterations)
        for name, method, seed in itertools.product(args.maps, args.methods, args.seeds)
    ]
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)),
        initializer=d.init_worker,
        initargs=(args.archive,),
    ) as executor:
        for _ in executor.map(run, jobs):
            pass
    print(f"Finished {len(jobs)} extended jobs.", flush=True)


if __name__ == "__main__":
    main()
