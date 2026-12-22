"""Train the visual DSBM baseline and compare PushT TSBM controllers on CUDA."""

import argparse
import hashlib
import json
import os
import sys
import time
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from bridge_grpo.io import environment_info, git_commit, utc_now

from .bridge import Bridge, normal
from .controllers import RewardSurrogate, correctors, train_controller
from .data import load_demonstrations
from .probe import collect_reference, compare_marginal
from .simulator import (
    contexts,
    environments,
    evaluate,
    evaluation_metrics,
    play_chunks,
    sample_branch_groups,
    sample_ea_groups,
    test_resets,
)

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiments/push_t/results"


def json_write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checkpoint_write(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def rng_for(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def init_run(path, spec, resume):
    from importlib.metadata import version

    path.mkdir(parents=True, exist_ok=True)
    identity = path / "config.json"
    if identity.exists():
        if not resume or json.loads(identity.read_text())["spec"] != spec:
            raise ValueError(f"{path} exists. Resume requires the original specification.")
    elif any(path.iterdir()):
        raise ValueError(f"Existing files in uninitialized run directory: {path}")
    else:
        info = environment_info()
        for name in (
            "gym-pusht",
            "gymnasium",
            "opencv-python",
            "pygame",
            "pymunk",
            "shapely",
            "pyarrow",
            "huggingface-hub",
        ):
            info["packages"][name] = version(name)
        json_write(
            identity,
            {
                "spec": spec,
                "origin_date": utc_now(),
                "command": sys.argv,
                "git_commit": git_commit(ROOT),
                "environment": info,
                "gpu": torch.cuda.get_device_name(),
                "visible_cpu_count": os.cpu_count(),
            },
        )


def device_guard():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Connect a Colab GPU runtime before this experiment.")
    available, total = torch.cuda.mem_get_info()
    print(
        f"{torch.cuda.get_device_name()}: {available / 2**30:.1f}/{total / 2**30:.1f} GiB free",
        flush=True,
    )
    if available < 6 * 2**30:
        raise SystemExit("The PushT profiles require at least 6 GiB free CUDA memory.")
    threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    torch.set_num_threads(min(2, threads or 1))
    return torch.device("cuda")


def train_drift(model, loader, iterations, optimizer, device, generator, reverse, epoch):
    total_loss, samples = 0.0, 0
    for pixels, agent, expert in islice(loader, iterations):
        pixels, agent, expert = [
            item.to(device, non_blocking=True) for item in (pixels, agent, expert)
        ]
        with torch.no_grad():
            if reverse:
                prior = normal(expert.shape, expert, generator)
                other_condition = model.condition(pixels, agent)
                start = model.sample(other_condition, generator, start=prior, controlled=False)
                end = prior
            else:
                start = normal(expert.shape, expert, generator)
                if epoch:
                    other_condition = model.condition(pixels, agent, reverse=True)
                    start = model.sample(
                        other_condition, generator, start=expert, reverse=True, controlled=False
                    )
                end = expert
        condition = model.condition(pixels, agent, reverse=reverse)
        loss = model.matching_loss(start, end, condition, generator, reverse=reverse)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            optimizer.param_groups[0]["params"],
            1.0,
            error_if_nonfinite=True,
        )
        optimizer.step()
        total_loss += float(loss.detach()) * len(expert)
        samples += len(expert)
    return total_loss / samples


@torch.no_grad()
def validation_mae(model, data, batches, device, rng):
    error, count = 0.0, 0
    for pixels, agent, expert in islice(data, batches):
        pixels, agent, expert = [
            item.to(device, non_blocking=True) for item in (pixels, agent, expert)
        ]
        endpoint = model.sample(model.condition(pixels, agent), rng, controlled=False)
        error += float((endpoint.tanh() - expert.tanh()).abs().sum())
        count += expert.numel()
    return 256 * error / count


def pretrain(model, directory, config, profile, cache, seed, device):
    checkpoint = directory / "resume.pt"
    base = directory / "base.pt"
    state = (
        torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else {}
    )
    history = state.get("history", [])
    if len(history) == profile["pretrain_epochs"]:
        if not base.exists():
            checkpoint_write(
                base,
                {
                    "model": state["model"],
                    "epoch": len(history),
                    "validation_episode_ids": state["validation_episode_ids"],
                },
            )
        return
    train, valid, validation_ids = load_demonstrations(config["dataset"], cache, model.horizon)
    options = config["pretrain"]
    forward = torch.optim.AdamW(
        [*model.encoder.parameters(), *model.forward_drift.parameters()],
        lr=options["learning_rate"],
    )
    backward = torch.optim.AdamW(
        [*model.backward_encoder.parameters(), *model.backward_drift.parameters()],
        lr=options["learning_rate"],
    )
    if state:
        model.load_state_dict(state["model"])
        forward.load_state_dict(state["forward"])
        backward.load_state_dict(state["backward"])
    kwargs = {"batch_size": options["batch_size"], "pin_memory": True}
    valid_loader = DataLoader(valid, **kwargs)
    for epoch in range(len(history), profile["pretrain_epochs"]):
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        generator = rng_for(device, seed + epoch)
        values = {}
        for reverse, optimizer in ((False, forward), (True, backward)):
            loader = DataLoader(
                train,
                generator=torch.Generator().manual_seed(seed + 2 * epoch + reverse),
                shuffle=True,
                **kwargs,
            )
            values["backward_loss" if reverse else "forward_loss"] = train_drift(
                model,
                loader,
                profile["pretrain_batches"],
                optimizer,
                device,
                generator,
                reverse,
                epoch,
            )
        row = {
            "epoch": epoch + 1,
            **values,
            "validation_action_mae_px": validation_mae(
                model,
                valid_loader,
                profile["pretrain_batches"],
                device,
                rng_for(device, seed + 70000),
            ),
            "wall_seconds": time.perf_counter() - start_wall,
            "cpu_seconds": time.process_time() - start_cpu,
        }
        history.append(row)
        checkpoint_write(
            checkpoint,
            {
                "history": history,
                "model": model.state_dict(),
                "forward": forward.state_dict(),
                "backward": backward.state_dict(),
                "validation_episode_ids": validation_ids,
            },
        )
        json_write(directory / "trace.json", history)
        print(f"DSBM seed {seed}: {json.dumps(row)}", flush=True)
    checkpoint_write(
        base,
        {
            "model": model.state_dict(),
            "epoch": len(history),
            "validation_episode_ids": validation_ids,
        },
    )


def save_evaluation(model, envs, resets, seed, directory, update):
    rows = evaluate(model, envs, resets, seed + 400_000)
    json_write(directory / f"evaluation_{update:04d}.json", rows)
    return evaluation_metrics(rows)


def auc(history, axis, metric, limit=None):
    points = [(row[axis], row["eval"][metric]) for row in history if "eval" in row]
    bound = points[-1][0] if limit is None else min(limit, points[-1][0])
    area = 0.0
    for (x1, y1), (x2, y2) in pairwise(points):
        if x1 >= bound:
            break
        end = min(bound, x2)
        value = y1 + (y2 - y1) * (end - x1) / (x2 - x1)
        area += (end - x1) * (y1 + value) / 2
    return area / (bound - points[0][0]) if bound > points[0][0] else None


def finetune(
    model, directory, config, profile, method, objective, envs, resets, frozen, reference, seed
):
    options = config["training"]
    device = next(model.parameters()).device
    model.requires_grad_(False)
    model.adapter.requires_grad_(True)
    optimizer = torch.optim.Adam(model.adapter.parameters(), lr=options["learning_rate"])
    surrogate = RewardSurrogate(model) if method == "am_tsbm" else None
    path = directory / "resume.pt"
    state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else {}
    if state:
        model.adapter.load_state_dict(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        if surrogate:
            surrogate.network.load_state_dict(state["reward_model"])
            surrogate.optimizer.load_state_dict(state["reward_optimizer"])
            surrogate.x, surrogate.y = (tensor.to(device) for tensor in state["reward_examples"])
    history = state.get(
        "history",
        [
            {
                "update": 0,
                "optimizer_updates": 0,
                "simulator_steps": 0,
                "warmup_steps": 0,
                "bridge_steps": 0,
                "corrector_steps": 0,
                "training_wall_seconds": 0.0,
                "training_cpu_seconds": 0.0,
                "eval": frozen,
            }
        ],
    )
    group, groups = options["group_size"], options["groups"]
    for update in range(len(history), profile["updates"] + 1):
        previous = history[-1]
        rng = rng_for(device, seed + update)
        warmup_rng = rng_for(device, seed + 100_000 + update)
        reset_start = options["reset_seed"] + update * groups + seed * 1000
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        condition, initial_coverage, warmup_steps = contexts(
            model, envs, range(reset_start, reset_start + groups), group, options, warmup_rng
        )
        correction, corrector_steps = None, 0
        if method.endswith("_tsbm"):
            old, current, corrector_steps = correctors(
                model, condition, options, rng_for(device, seed + 200_000 + update)
            )
            correction = old, current
        weights = condition.new_ones((len(condition), model.steps))
        failures = None
        bridge_steps = len(condition) * model.steps
        if method.startswith("ea_"):
            rollout, records, failures = sample_ea_groups(
                model,
                condition,
                envs,
                initial_coverage,
                options,
                objective,
                rng,
                boosted=method == "ea_grpo_tsbm",
            )
        else:
            if method == "branching_grpo_tsbm":
                rollout, weights, bridge_steps = sample_branch_groups(model, condition, rng, group)
            else:
                rollout = model.sample(condition, rng, trace=True)
            records = play_chunks(model, envs, range(len(condition)), rollout.endpoint)
        reward = torch.tensor(
            [record[objective] for record in records], device=device, dtype=torch.float32
        )
        stats = train_controller(
            model,
            optimizer,
            method,
            condition,
            rollout,
            reward,
            weights,
            failures,
            correction,
            surrogate,
            options,
            rng,
            update,
        )
        torch.cuda.synchronize()
        row = {
            "update": update,
            "optimizer_updates": update * options["optimizer_passes"],
            "simulator_steps": previous["simulator_steps"] + sum(ep["steps"] for ep in records),
            "warmup_steps": previous["warmup_steps"] + warmup_steps,
            "bridge_steps": previous["bridge_steps"] + bridge_steps,
            "corrector_steps": previous["corrector_steps"] + corrector_steps,
            "training_wall_seconds": previous["training_wall_seconds"]
            + time.perf_counter()
            - start_wall,
            "training_cpu_seconds": previous["training_cpu_seconds"]
            + time.process_time()
            - start_cpu,
            "train_mean_reward": float(reward.mean()),
            "train_chunk_success": float(np.mean([record["success"] for record in records])),
            **stats,
        }
        row["mean_process_cpu_percent"] = (
            100 * row["training_cpu_seconds"] / row["training_wall_seconds"]
        )
        if failures is not None:
            row["ea_failed_pilot_fraction"] = float(failures.float().mean())
        if update % profile["evaluation_interval"] == 0 or update == profile["updates"]:
            row["eval"] = save_evaluation(
                model,
                envs[:16],
                resets,
                seed,
                directory,
                update,
            )
            row["eval"]["marginal"] = compare_marginal(
                model, reference, objective, options["beta"], rng_for(device, seed + 600_000)
            )
        history.append(row)
        payload = {
            "history": history,
            "adapter": model.adapter.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if surrogate:
            payload.update(
                reward_model=surrogate.network.state_dict(),
                reward_optimizer=surrogate.optimizer.state_dict(),
                reward_examples=(surrogate.x, surrogate.y),
            )
        checkpoint_write(path, payload)
        json_write(directory / "trace.json", history)
        print(f"{method}/{objective}/seed{seed}: {json.dumps(row)}", flush=True)
    json_write(
        directory / "metrics.json",
        {
            **history[-1],
            "success_auc_per_sim_step": auc(history, "simulator_steps", "success_rate"),
            "coverage_auc_per_sim_step": auc(history, "simulator_steps", "mean_final_coverage"),
            "success_auc_per_wall_second": auc(history, "training_wall_seconds", "success_rate"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pusht.yaml")
    parser.add_argument("--profile", default="pilot", choices=("smoke", "pilot", "study"))
    parser.add_argument("--phase", default="all", choices=("all", "pretrain", "finetune"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".scratch/pusht/dataset")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--method", action="append", help="Repeat to select individual controllers."
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    profile = config["profiles"][args.profile]
    methods = args.method or config["methods"]
    if set(methods) - set(config["methods"]) or len(set(methods)) != len(methods):
        parser.error("Choose distinct methods from configs/pusht.yaml")
    group, groups = (config["training"][key] for key in ("group_size", "groups"))
    if group * groups < profile["probe_samples"]:
        parser.error("The frozen endpoint probe needs at least one environment per sample")
    if group < 4 or group % 2 or groups < 2 or groups % 2 or config["model"]["steps"] < 2:
        parser.error("Need even group size >= 4, even group count >= 2, and >= 2 bridge steps")
    if config["training"]["beta"] <= 0 or config["model"]["sigma"] <= 0:
        parser.error("The KL coefficient and diffusion standard deviation must be positive")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    device = device_guard()
    args.cache.mkdir(parents=True, exist_ok=True)
    output = args.output or RESULTS / args.profile
    source = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(Path(__file__).parent.glob("*.py"))
    }
    spec = {key: value for key, value in config.items() if key not in {"profiles", "methods"}}
    spec.update(profile=profile, source_sha256=source)

    for seed in profile["seeds"]:
        torch.manual_seed(seed)
        directory = output / f"seed{seed}"
        baseline = directory / "dsbm"
        if args.phase != "finetune":
            init_run(baseline, {**spec, "seed": seed, "phase": "pretrain"}, args.resume)
            pretrain(
                Bridge(**config["model"]).to(device),
                baseline,
                config,
                profile,
                args.cache,
                seed,
                device,
            )
        if args.phase == "pretrain":
            continue

        checkpoint = baseline / "base.pt"
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = Bridge(**config["model"]).to(device)
        pretrained = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(pretrained)
        model.eval()
        envs = environments(config, group * groups, profile["max_episode_steps"])
        try:
            resets = test_resets(envs[0], config["evaluation"], profile["eval_per_stratum"])
            protocol = {
                **spec,
                "seed": seed,
                "base_sha256": checkpoint_hash,
                "resets": [list(reset) for reset in resets],
            }
            frozen_dir = directory / "frozen_dsbm"
            init_run(frozen_dir, {**protocol, "method": "frozen_dsbm"}, args.resume)
            frozen_file = frozen_dir / "metrics.json"
            if frozen_file.exists():
                frozen = json.loads(frozen_file.read_text())
            else:
                frozen = save_evaluation(model, envs[:16], resets, seed, frozen_dir, 0)
                json_write(frozen_file, frozen)
                print(f"Frozen DSBM seed {seed}: {json.dumps(frozen)}", flush=True)
            probe_path = frozen_dir / "endpoint_reference.pt"
            if probe_path.exists():
                reference = torch.load(probe_path, map_location=device, weights_only=True)
            else:
                reference = collect_reference(
                    model,
                    envs,
                    resets,
                    profile["probe_samples"],
                    rng_for(device, seed + 500_000),
                )
                checkpoint_write(probe_path, reference)
            for reward in profile["rewards"]:
                frozen_result = {
                    **frozen,
                    "marginal": compare_marginal(
                        model,
                        reference,
                        reward,
                        config["training"]["beta"],
                        rng_for(device, seed + 600_000),
                    ),
                }
                json_write(frozen_dir / f"marginal_{reward}.json", frozen_result["marginal"])
                for method in methods:
                    run = directory / reward / method
                    init_run(run, {**protocol, "method": method, "reward": reward}, args.resume)
                    model.load_state_dict(pretrained)
                    finetune(
                        model,
                        run,
                        config,
                        profile,
                        method,
                        reward,
                        envs,
                        resets,
                        frozen_result,
                        reference,
                        seed,
                    )
        finally:
            for env in envs:
                env.close()


if __name__ == "__main__":
    main()
