"""Summarize longer navigation runs and render measured diffusion paths."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

MAP_LABEL = {"zigzag": "Zigzag", "u_trap": "U-trap", "deep_wall": "Deep Wall"}
METHOD_LABEL = {
    "grpo": "GRPO",
    "ea4": "Archived AE",
    "ea4_no_aux": "AE without imitation",
    "ea4_is_aux": "AE with IS-weighted imitation",
    "ea4_batch_aux": "AE with batch-normalized imitation",
    "ea2": "AE with half-sized shift",
    "am": "Adjoint Matching",
    "ram": "RAM",
    "branch_grpo": "Branching GRPO",
    "branch_ea": "Branching GRPO + AE",
}
SOURCE_COLORS = np.asarray(["#c96b32", "#316b9a", "#a9b0ba"])
INK = "#263549"
BORDER = "#c8d1dc"
GOAL = "#227b69"


def read_matrix(path):
    manifest = json.loads((path / "manifest.json").read_text())
    rows = {}
    for name in manifest["maps"]:
        for arm in manifest["methods"]:
            for seed in manifest["seeds"]:
                row = json.loads((path / f"{name}__{arm}__{seed}" / "metrics.json").read_text())
                identity = (row["map"], row["method"], row["seed"], row["batches"])
                if identity != (name, arm, seed, manifest["iterations"]):
                    raise ValueError(f"Unexpected run identity: {identity}")
                expected = manifest["iterations"]
                if (
                    row["transitions"] != expected * 7680
                    or row["optimizer_updates"] != expected * 4
                ):
                    raise ValueError(f"Training budget mismatch: {identity}")
                rows[name, arm, seed] = row
    return manifest, rows


def read_seed_extension(original_path, additional_path):
    original, original_rows = read_matrix(original_path)
    additional, additional_rows = read_matrix(additional_path)
    matching_keys = (
        "maps",
        "iterations",
        "source_sha256",
        "diagnose_sha256",
        "archive_base_sha256",
        "torch",
        "numpy",
    )
    for key in matching_keys:
        if original[key] != additional[key]:
            raise ValueError(f"Seed extension does not match the original run on {key}")
    if not set(additional["methods"]) <= set(original["methods"]):
        raise ValueError("The additional runs contain a method absent from the original run")
    if set(original["seeds"]) & set(additional["seeds"]):
        raise ValueError("Original and additional seed lists overlap")

    methods = additional["methods"]
    manifest = {**original, "methods": methods, "seeds": original["seeds"] + additional["seeds"]}
    rows = {key: value for key, value in original_rows.items() if key[1] in methods}
    rows.update(additional_rows)
    return manifest, rows


def summary(manifest, rows, out, *, filename="extended_summary.csv"):
    rng = np.random.default_rng(20261219)
    final = str(manifest["iterations"])
    table = []
    for name in manifest["maps"]:
        for method in manifest["methods"]:
            runs = [rows[name, method, seed] for seed in manifest["seeds"]]
            short = np.asarray([row["held_out"]["80"]["spl"] for row in runs])
            full = np.asarray([row["held_out"][final]["spl"] for row in runs])
            difference = full - short
            bootstrap = rng.choice(difference, size=(20_000, len(difference)), replace=True)
            lo, hi = np.quantile(bootstrap.mean(axis=1), (0.025, 0.975))
            success = np.asarray([row["held_out"][final]["success"] for row in runs])
            efficiency = full[success > 0] / success[success > 0]
            table.append(
                {
                    "map": name,
                    "method": method,
                    "seeds": len(runs),
                    "spl_80": short.mean(),
                    "spl_160": np.mean([r["held_out"]["160"]["spl"] for r in runs]),
                    "spl_final": full.mean(),
                    "spl_delta": difference.mean(),
                    "delta_ci_low": lo,
                    "delta_ci_high": hi,
                    "success_final": success.mean(),
                    "collision_final": np.mean([r["held_out"][final]["collision"] for r in runs]),
                    "conditional_path_efficiency": efficiency.mean() if len(efficiency) else None,
                    "success_path_length": np.mean(
                        [
                            r["held_out"][final]["success_path_length"]
                            for r in runs
                            if r["held_out"][final]["success_path_length"] is not None
                        ]
                    )
                    if success.any()
                    else None,
                    "normalized_auc_spl": np.mean([r["auc_spl"] for r in runs]),
                    "median_training_cpu_seconds": np.median(
                        [r["train_cpu_seconds"] for r in runs]
                    ),
                }
            )
    with (out / filename).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return table


def curves(manifest, rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.65), sharey=True)
    styles = {
        "grpo": ("#0067b1", "-"),
        "am": ("#c44900", "--"),
        "ram": ("#00836b", "-."),
    }
    for ax, name in zip(axes, manifest["maps"], strict=True):
        for method, (color, linestyle) in styles.items():
            if method not in manifest["methods"]:
                continue
            runs = [rows[name, method, seed]["trace"] for seed in manifest["seeds"]]
            x = np.asarray([item["update"] for item in runs[0]])
            y = np.asarray([[item["spl"] for item in run] for run in runs])
            y_mean = y.mean(axis=0)
            sem = y.std(axis=0, ddof=1) / np.sqrt(len(y))
            ax.plot(x, y_mean, color=color, linestyle=linestyle, label=METHOD_LABEL[method], lw=1.9)
            ax.fill_between(x, y_mean - sem, y_mean + sem, color=color, alpha=0.07, linewidth=0)
        ax.set_title(MAP_LABEL[name], loc="left", fontweight="bold", color=INK)
        ax.set_xlabel("Training batches", color=INK)
        ax.set_xticks([0, 80, 160, 240])
        ax.grid(axis="y", color=BORDER, alpha=0.45, linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Held-out SPL", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.text(0.055, 0.947, "Longer navigation training", fontsize=17, weight="bold", color=INK)
    fig.text(
        0.055,
        0.9,
        f"{len(manifest['seeds'])} paired seeds · shading shows one standard error",
        color=INK,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.23, wspace=0.16)
    fig.savefig(out / "extended_learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)


def setup_map(ax, cloud, name):
    ax.set_facecolor("#f8fafc")
    for x1, y1, x2, y2 in cloud[f"{name}_rect"]:
        ax.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, fc="#364557", ec="none", alpha=0.88, zorder=1)
        )
    for index, (x, y) in enumerate(cloud["source"]):
        ax.add_patch(
            Circle(
                (x, y),
                1.65 * float(cloud["source_std"]),
                ec=SOURCE_COLORS[index],
                fc="none",
                lw=1,
                ls=(0, (3, 2)),
                zorder=2,
            )
        )
    for x, y in cloud["target"]:
        ax.add_patch(
            Circle(
                (x, y), float(cloud["radius"]), ec=GOAL, fc="#a7dbd0", lw=1.4, alpha=0.7, zorder=2
            )
        )
        ax.scatter(x, y, marker="+", s=32, color=GOAL, linewidths=1, zorder=5)
    ax.set(xlim=(-3, 3), ylim=(-2.6, 2.6), aspect="equal")
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.tick_params(labelsize=8, length=2.5, colors=INK)
    for spine in ax.spines.values():
        spine.set_color(BORDER)


def particle_colors(mode, collided, alpha=0.68):
    rgb = matplotlib.colors.to_rgba_array(SOURCE_COLORS[np.where(collided, 2, mode)])
    rgb[:, 3] = np.where(collided, 0.26, alpha)
    return rgb


def stages_figure(cloud, out):
    fig, axes = plt.subplots(3, 3, figsize=(11.8, 9.3), sharex=True, sharey=True)
    modes = cloud["modes"]
    sample = np.random.default_rng(42).choice(len(modes), size=20, replace=False)
    for col, stage in enumerate(cloud["stages"]):
        axes[0, col].set_title(stage, fontsize=12, weight="bold", color=INK, pad=10)
    for row, name in enumerate(cloud["map_names"]):
        paths, collided, success = (
            cloud[f"{name}_{key}"] for key in ("paths", "collisions", "success")
        )
        for stage, ax in enumerate(axes[row]):
            setup_map(ax, cloud, name)
            for index in sample:
                xy = paths[stage, index]
                ax.plot(
                    xy[:, 0],
                    xy[:, 1],
                    lw=0.6,
                    color=SOURCE_COLORS[2 if collided[stage, index, -1] else modes[index]],
                    alpha=0.20,
                    zorder=3,
                )
            xy = paths[stage, :, -1]
            colors = particle_colors(modes, collided[stage, :, -1])
            ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=9, linewidths=0, zorder=4)
            ax.text(
                0.03,
                0.04,
                f"{100 * success[stage].mean():.1f}% success",
                transform=ax.transAxes,
                ha="left",
                fontsize=8.5,
                color=INK,
                zorder=6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.8, "alpha": 0.9},
            )
        axes[row, 0].set_ylabel(MAP_LABEL[name], fontsize=11, weight="bold", color=INK)
        method = METHOD_LABEL[str(cloud[f"{name}_method"])]
        axes[row, 2].text(
            0.98,
            0.04,
            method,
            transform=axes[row, 2].transAxes,
            ha="right",
            fontsize=8,
            color=INK,
            zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.8, "alpha": 0.9},
        )
    legend = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=6,
            color=SOURCE_COLORS[0],
            label="Lower source mode",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=6,
            color=SOURCE_COLORS[1],
            label="Upper source mode",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=6,
            color=SOURCE_COLORS[2],
            label="Collision along path",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=7,
            markerfacecolor="none",
            color=GOAL,
            label="Goal region",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.021),
        frameon=False,
        ncol=4,
        fontsize=9,
    )
    fig.text(
        0.07,
        0.957,
        "What the bridge learns before and after navigation training",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.921,
        "Terminal particle clouds with selected trajectories · identical starts and noise across stages",
        fontsize=9.5,
        color=INK,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.865, bottom=0.08, hspace=0.12, wspace=0.09)
    fig.savefig(out / "bridge_before_after.png", dpi=180, facecolor="white")
    fig.savefig(out / "bridge_before_after.pdf", facecolor="white")
    plt.close(fig)


def diffusion_gif(cloud, out, name):
    paths = cloud[f"{name}_paths"]
    collided = cloud[f"{name}_collisions"]
    success = cloud[f"{name}_success"]
    modes = cloud["modes"]
    method = METHOD_LABEL[str(cloud[f"{name}_method"])]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), sharex=True, sharey=True)
    plots = []
    subtitles = []
    for index, ax in enumerate(axes):
        setup_map(ax, cloud, name)
        label = cloud["stages"][index] if index < 2 else method + " after fine-tuning"
        ax.set_title(label, fontsize=10.4, color=INK, weight="bold", pad=8)
        plots.append(ax.scatter([], [], s=10, linewidths=0, zorder=4))
        subtitles.append(
            ax.text(
                0.035,
                0.045,
                "",
                transform=ax.transAxes,
                fontsize=8.5,
                color=INK,
                zorder=6,
                bbox={"fc": "white", "ec": "none", "alpha": 0.86},
            )
        )
    fig.text(
        0.055,
        0.94,
        f"{MAP_LABEL[name]} · diffusion of the particle cloud",
        fontsize=16,
        color=INK,
        weight="bold",
    )
    time = fig.text(0.965, 0.942, "", ha="right", fontsize=9, color=INK)
    fig.text(
        0.055,
        0.04,
        "Orange and blue mark source modes. Gray particles have collided. Green disks mark the goal zones.",
        fontsize=8.8,
        color=INK,
    )
    fig.subplots_adjust(left=0.055, right=0.98, top=0.82, bottom=0.13, wspace=0.1)
    last = paths.shape[-2] - 1

    def draw(step):
        time.set_text(f"Diffusion time  {step / last:.2f}")
        for index, plot in enumerate(plots):
            plot.set_offsets(paths[index, :, step])
            plot.set_facecolors(particle_colors(modes, collided[index, :, step], alpha=0.78))
            subtitles[index].set_text(
                f"{100 * success[index].mean():.1f}% success" if step == last else ""
            )
        return [time, *plots, *subtitles]

    frames = [0] * 4 + list(range(1, last + 1)) + [last] * 10
    movie = animation.FuncAnimation(fig, draw, frames=frames, interval=100, blit=False)
    movie.save(out / f"{name}_diffusion.gif", writer=animation.PillowWriter(fps=10), dpi=98)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--additional-results", type=Path)
    parser.add_argument("--cloud", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--gif-map",
        choices=MAP_LABEL,
        action="append",
        help="Render selected maps instead of all maps",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.additional_results:
        manifest, rows = read_seed_extension(args.results, args.additional_results)
        filename = f"extended_summary_{len(manifest['seeds'])}_seeds.csv"
    else:
        manifest, rows = read_matrix(args.results)
        filename = "extended_summary.csv"
    summary(manifest, rows, args.output, filename=filename)
    curves(manifest, rows, args.output)
    if args.cloud:
        with np.load(args.cloud) as cloud:
            stages_figure(cloud, args.output)
            for name in args.gif_map or manifest["maps"]:
                diffusion_gif(cloud, args.output, name)


if __name__ == "__main__":
    main()
