"""Summarize paired EA ablations, paired replay, and gradient diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def bootstrap(delta, rng):
    samples = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
    return float(np.mean(delta)), *np.quantile(samples, (0.025, 0.975)).tolist()


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def collect(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = {}
    for name in manifest["maps"]:
        for arm in manifest["arms"]:
            for seed in manifest["seeds"]:
                path = directory / f"{name}__{arm}__{seed}.json"
                row = json.loads(path.read_text())
                if (row["map"], row["arm"], row["seed"], row["iterations"]) != (
                    name,
                    arm,
                    seed,
                    manifest["iterations"],
                ):
                    raise ValueError(f"{path} does not match the run manifest")
                rows[name, arm, seed] = row
    return manifest, rows


def summarize(manifest, rows):
    rng = np.random.default_rng(20261219)
    for name in manifest["maps"]:
        seeds = manifest["seeds"]
        baseline = np.array([rows[name, "grpo", seed]["auc_spl"] for seed in seeds])
        archived = np.array([rows[name, "ea4", seed]["auc_spl"] for seed in seeds])
        for arm in manifest["arms"]:
            runs = [rows[name, arm, seed] for seed in seeds]
            aucs = np.array([run["auc_spl"] for run in runs])
            vs_grpo = bootstrap(aucs - baseline, rng)
            vs_ea = bootstrap(aucs - archived, rng)
            probes = [probe for run in runs for probe in run["paired_probes"]]
            diagnostic = [d for run in runs for d in run["batch_diagnostics"]]
            paths = sum(p["paths"] for p in probes)
            elites = sum(p["elite_count"] for p in probes)
            grad_ratio = [
                d["aux_to_pg_norm"] for d in diagnostic if d.get("aux_to_pg_norm") is not None
            ]
            cosines = [
                d["gradient_cosine"] for d in diagnostic if d.get("gradient_cosine") is not None
            ]
            yield {
                "map": name,
                "arm": arm,
                "seeds": len(seeds),
                "mean_auc_spl": float(aucs.mean()),
                "mean_final_spl": float(np.mean([run["final"]["spl"] for run in runs])),
                "mean_final_success": float(np.mean([run["final"]["success"] for run in runs])),
                "mean_final_collision": float(np.mean([run["final"]["collision"] for run in runs])),
                "auc_vs_grpo": vs_grpo[0],
                "grpo_ci_low": vs_grpo[1],
                "grpo_ci_high": vs_grpo[2],
                "auc_vs_ea4": vs_ea[0],
                "ea4_ci_low": vs_ea[1],
                "ea4_ci_high": vs_ea[2],
                "trigger_rate": sum(d["failed_groups"] for d in diagnostic)
                / (12 * len(diagnostic)),
                "probe_paths": paths,
                "same_noise_success": ratio(sum(p["same_noise_success"] for p in probes), paths),
                "shift_success": ratio(sum(p["shift_success"] for p in probes), paths),
                "shift_only_success": ratio(sum(p["shift_only_success"] for p in probes), paths),
                "retry_only_success": ratio(sum(p["retry_only_success"] for p in probes), paths),
                "reward_delta": ratio(sum(p["reward_delta_sum"] for p in probes), paths),
                "hit_delta": ratio(sum(p["hit_delta_sum"] for p in probes), paths),
                "shift_weight": ratio(sum(p["shift_weight_sum"] for p in probes), paths),
                "elite_weight": ratio(sum(p["elite_weight_sum"] for p in probes), elites),
                "mixture_ess_fraction": float(
                    np.mean([p["mean_mixture_ess_fraction"] for p in probes])
                )
                if probes
                else None,
                "aux_to_pg_median": float(np.median(grad_ratio)) if grad_ratio else None,
                "aux_pg_cos_median": float(np.median(cosines)) if cosines else None,
                "opposing_gradient_fraction": float(np.mean(np.array(cosines) < 0))
                if cosines
                else None,
                "train_cpu_median": float(np.median([run["train_cpu_seconds"] for run in runs])),
                "train_wall_median": float(np.median([run["train_wall_seconds"] for run in runs])),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, rows = collect(args.directory)
    summary = list(summarize(manifest, rows))
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
