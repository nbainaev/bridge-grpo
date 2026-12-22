"""Held-out evaluation for the bridge13 experiment.

Target coordinates exist only in this module.  Optimizers must not import or
consume the reference endpoints, projected quantiles, or ideal target sampler.
``refs_*.npz`` are evaluation caches, not report/archive deliverables.

The primary target is the *actual frozen model's* unconditional terminal law
weighted by exp(hard_reward).  The ideal GMM is a secondary diagnostic.  These
are different targets when the pretrained bridge has approximation error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from core import (
    ROOT, DT, N, SIGMA, generator, hard_reward, load_base, rollout,
    sample_paths, source,
    root_for,
)

SCHEMA_VERSION = 1
REFERENCE_SEEDS = {"val": 7001, "test": 7002}
TGT = np.asarray([[1.4, -1.2], [2.6, -1.2],
                  [1.4, 1.2], [2.6, 1.2]], dtype=np.float64)
TGT_STD = 0.19
IDEAL_BASE_WEIGHTS = np.full(4, 0.25)
IDEAL_TILT_WEIGHTS = np.asarray([math.exp(-5), math.exp(-5), 1., 1.])
IDEAL_TILT_WEIGHTS /= IDEAL_TILT_WEIGHTS.sum()
DIRECTIONS = np.stack((np.cos(np.arange(32)*math.pi/32),
                       np.sin(np.arange(32)*math.pi/32)), axis=1)


def _fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _mode_ids(y):
    return ((y[:, None, :] - TGT[None, :, :])**2).sum(-1).argmin(1)


def _mode_mass(y, weights=None):
    count = np.bincount(_mode_ids(y), weights=weights, minlength=4)
    return count / count.sum()


def _ideal_sample(n, seed, weights):
    """Finite-tilt GMM: weights e^-5,e^-5,1,1, normalized.

    This is exactly the declared finite-weight GMM benchmark.  Its distinction
    from tilting the tiny opposite-half-plane tails of each Gaussian is recorded
    in metadata; at std=.19 and |mean_y|=1.2 that mass is below 1.4e-10.
    """
    rng = np.random.default_rng(seed)
    component = rng.choice(4, size=n, p=weights)
    return TGT[component] + TGT_STD * rng.standard_normal((n, 2))


def _project(y, weights=None):
    """Sorted projection values and centered weighted empirical CDFs."""
    y = np.asarray(y, dtype=np.float64)
    projected = (y @ DIRECTIONS.T).T
    order = np.argsort(projected, axis=1)
    values = np.take_along_axis(projected, order, axis=1)
    if weights is None:
        cdf = (np.arange(len(y), dtype=np.float64)+0.5)/len(y)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if (weights < 0).any() or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("Invalid reference weights")
        ordered_w = weights[order]
        cdf = (np.cumsum(ordered_w, axis=1)-0.5*ordered_w)/weights.sum()
    return values, cdf


def _quantiles(values, cdf, n):
    grid = (np.arange(n, dtype=np.float64)+0.5)/n
    return np.stack([np.interp(grid, cdf if cdf.ndim == 1 else cdf[j], values[j])
                     for j in range(len(values))])


def _reference_distance(left, right, n):
    return float(np.abs(_quantiles(*left, n)-_quantiles(*right, n)).mean())


def prepare_evaluation(base, n_ref=65536, force=False,base_id='legacy'):
    """Create independent val/test reference caches and evaluation_refs.json.

    ``n_ref`` can be lowered only for a smoke run; the intended study uses 65536.
    It is recorded and checked, preventing accidental reuse of a smoke cache.
    Returns the JSON-serializable metadata dictionary.
    """
    fingerprint = _fingerprint(base)
    report = {"schema_version": SCHEMA_VERSION, "n_ref_per_split": int(n_ref),
              "checkpoint_sha256": fingerprint,
              "primary_target": "frozen_model_endpoint * exp(hard_reward), unconditional",
              "reward": "-5 * indicator(y <= 0); beta=1",
              "projection_directions": 32,
              "ideal_base_weights": IDEAL_BASE_WEIGHTS.tolist(),
              "ideal_finite_tilt_weights": IDEAL_TILT_WEIGHTS.tolist(),
              "ideal_note": "Finite-weight GMM; opposite-half-plane component tails <1.4e-10.",
              "splits": {}}
    for split, seed in REFERENCE_SEEDS.items():
        path = root_for(base_id) / f"refs_{split}.npz"
        if path.exists() and not force:
            with np.load(path, allow_pickle=False) as old:
                valid = (str(old["checkpoint_sha256"]) == fingerprint
                         and int(old["n_ref"]) == n_ref
                         and int(old["schema_version"]) == SCHEMA_VERSION)
                if valid:
                    report["splits"][split] = json.loads(str(old["stats_json"]))
                    continue
            raise ValueError(f"Stale evaluation cache {path.name}; pass force=True to rebuild")
        paths, controls, _ = sample_paths(base, None, n_ref, seed)
        y = paths[:, -1].double().numpy()
        del paths, controls
        reward = hard_reward(torch.from_numpy(y)).double().numpy()
        weight = np.exp(reward)
        actual_values, actual_cdf = _project(y, weight)
        uniform_cdf = (np.arange(n_ref, dtype=np.float64)+0.5)/n_ref
        ideal_tilt_y = _ideal_sample(n_ref, seed+100000, IDEAL_TILT_WEIGHTS)
        ideal_tilt_ref = _project(ideal_tilt_y)
        ideal_base_ref = _project(_ideal_sample(n_ref, seed+200000, IDEAL_BASE_WEIGHTS))
        actual_mass = _mode_mass(y)
        tilted_mass = _mode_mass(y, weight)
        ess = float(weight.sum()**2/(weight@weight))
        stats = {
            "seed": seed, "n_ref": int(n_ref),
            "actual_base_mode_masses": actual_mass.tolist(),
            "actual_tilt_mode_masses": tilted_mass.tolist(),
            "ideal_tilt_empirical_mode_masses": _mode_mass(ideal_tilt_y).tolist(),
            "base_mode_tv_to_ideal": float(0.5*np.abs(actual_mass-IDEAL_BASE_WEIGHTS).sum()),
            "tilt_mode_tv_to_ideal": float(0.5*np.abs(tilted_mass-IDEAL_TILT_WEIGHTS).sum()),
            "base_upper": float((y[:, 1] > 0).mean()),
            "tilt_upper": float(np.average(y[:, 1] > 0, weights=weight)),
            "base_mean_reward": float(reward.mean()),
            "tilt_mean_reward": float(np.average(reward, weights=weight)),
            "tilt_normalizer": float(weight.mean()), "tilt_ess": ess,
            "tilt_ess_fraction": ess/n_ref,
            "sw1_base_vs_ideal": _reference_distance((actual_values, uniform_cdf), ideal_base_ref, n_ref),
            "sw1_tilt_vs_ideal": _reference_distance((actual_values, actual_cdf), ideal_tilt_ref, n_ref),
        }
        np.savez_compressed(
            path, schema_version=np.int64(SCHEMA_VERSION),
            checkpoint_sha256=np.asarray(fingerprint), n_ref=np.int64(n_ref),
            seed=np.int64(seed), directions=DIRECTIONS,
            frozen_endpoints=y.astype(np.float32),
            actual_projection_values=actual_values.astype(np.float32),
            actual_projection_cdf=actual_cdf,
            ideal_projection_values=ideal_tilt_ref[0].astype(np.float32),
            ideal_projection_cdf=ideal_tilt_ref[1],
            actual_tilt_mode_masses=tilted_mass,
            stats_json=np.asarray(json.dumps(stats)),
        )
        report["splits"][split] = stats
    (root_for(base_id)/"evaluation_refs.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


class Evaluator:
    def __init__(self, split="val", n_eval=1024,base_id='legacy'):
        if split not in REFERENCE_SEEDS:
            raise ValueError("split must be 'val' or 'test'")
        self.split = split
        self.n_eval = int(n_eval)
        with np.load(root_for(base_id)/f"refs_{split}.npz", allow_pickle=False) as data:
            if int(data["schema_version"]) != SCHEMA_VERSION:
                raise ValueError("Evaluation cache schema mismatch")
            self.fingerprint = str(data["checkpoint_sha256"])
            self.actual_values = data["actual_projection_values"].astype(np.float64)
            self.actual_cdf = data["actual_projection_cdf"]
            self.ideal_values = data["ideal_projection_values"].astype(np.float64)
            self.ideal_cdf = data["ideal_projection_cdf"]
            self.target_mode_mass = data["actual_tilt_mode_masses"]
            self.reference_stats = json.loads(str(data["stats_json"]))
        self._quantile_cache = {}

    def _references(self, n):
        if n not in self._quantile_cache:
            self._quantile_cache[n] = (
                _quantiles(self.actual_values, self.actual_cdf, n),
                _quantiles(self.ideal_values, self.ideal_cdf, n),
            )
        return self._quantile_cache[n]

    def endpoint_metrics(self, y, source_ids=None):
        """Metrics for external samplers; deliberately supplies no path-KL."""
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all():
            raise ValueError("Expected finite (n,2) endpoints")
        ref_actual, ref_ideal = self._references(len(y))
        projection = np.sort((y @ DIRECTIONS.T).T, axis=1)
        mass = _mode_mass(y)
        result = {
            "n_eval": int(len(y)),
            "sw1": float(np.abs(projection-ref_actual).mean()),
            "sw1_ideal": float(np.abs(projection-ref_ideal).mean()),
            "mode_tv": float(0.5*np.abs(mass-self.target_mode_mass).sum()),
            "mode_tv_ideal": float(0.5*np.abs(mass-IDEAL_TILT_WEIGHTS).sum()),
            "upper": float((y[:, 1] > 0).mean()),
            "masses": mass.tolist(),
            "reward": float((-5.0*(y[:, 1] <= 0)).mean()),
        }
        if source_ids is not None:
            source_ids = np.asarray(source_ids, dtype=np.int64)
            joint = np.bincount(4*source_ids+_mode_ids(y), minlength=16).reshape(4,4)
            counts = joint.sum(1)
            conditional = np.divide(joint, counts[:, None],
                                    out=np.zeros((4,4), dtype=np.float64),
                                    where=counts[:, None] > 0)
            result["source_counts"] = counts.tolist()
            result["source_to_output"] = conditional.tolist()
            result["source_output_joint"] = (joint/len(y)).tolist()
        return result

    @torch.no_grad()
    def assess(self, base, ctrl, seed, potential=None, coeff=None, delta=None, n=None):
        """Unique fresh source draw per trajectory; common seed across methods.

        Corrector coefficients only add held-out diagnostics, never target data
        to the optimizer.  ``kl`` is the mean discrete Gaussian path KL.
        """
        if _fingerprint(base) != self.fingerprint:
            raise ValueError("Evaluator reference was produced by a different frozen base")
        count = self.n_eval if n is None else int(n)
        paths, control, ids = sample_paths(base, ctrl, count, seed)
        y = paths[:, -1]
        result = self.endpoint_metrics(y.numpy(), ids.numpy())
        per_path_kl = 0.5*DT*control.square().sum(dim=(-1,-2))
        result["kl"] = float(per_path_kl.mean())
        result["J"] = result["reward"]-result["kl"]
        result["evaluation_seed"] = int(seed)
        if potential is not None and coeff is not None:
            coef = torch.as_tensor(coeff, dtype=y.dtype)
            score = potential.gradients(y)@coef
            pair_score = (paths[:, 0]-y)/(SIGMA*SIGMA)
            result["heldout_score_mse"] = float((score-pair_score).square().mean())
            result["heldout_score_target_mean_square"] = float(pair_score.square().mean())
        if potential is not None and delta is not None:
            correction = potential.features(y)@torch.as_tensor(delta, dtype=y.dtype)
            result["terminal_correction_mean"] = float(correction.mean())
            result["terminal_correction_std"] = float(correction.std(unbiased=False))
        return result


@torch.no_grad()
def conditional_snis(base, evaluator, ks=(8,32,128), n=1024, seed=87001, chunk=32):
    """Conditional SNIS with nested candidate sets at fixed source samples.

    K candidates are drawn from P(.|x0), weighted by exp(R), then one is chosen.
    This approximates a *conditional* tilt, not the global marginal target.
    The selected path is not a base-distributed path: control=0 does NOT justify
    reporting path-KL=0.  Thus KL/J are unavailable here.  Index-distribution KL
    is only a descriptive statistic, labeled explicitly as such.
    """
    ks = sorted(set(map(int, ks)))
    if not ks or ks[0] < 1:
        raise ValueError("Positive candidate counts required")
    rng = generator(seed)
    starts, ids = source(n, rng)
    max_k = max(ks)
    noise = torch.randn(n,max_k,N,2,generator=rng)
    endpoint_chunks = []
    for start in range(0,n,chunk):
        paths, _ = rollout(base,None,starts[start:start+chunk],noise[start:start+chunk])
        endpoint_chunks.append(paths[:,:,-1])
    endpoints = torch.cat(endpoint_chunks).numpy().astype(np.float64)
    all_rewards = hard_reward(torch.from_numpy(endpoints)).double().numpy()
    uniform = np.random.default_rng(seed+1).random(n)
    results = []
    for k in ks:
        y = endpoints[:, :k]
        reward = all_rewards[:, :k]
        weights = np.exp(reward)
        weights /= weights.sum(1,keepdims=True)
        cdf = np.cumsum(weights,axis=1)
        cdf[:,-1] = 1.0
        pick = (uniform[:,None] > cdf).sum(1)
        selected = y[np.arange(n),pick]
        metrics = evaluator.endpoint_metrics(selected,ids.numpy())
        ess = 1./np.square(weights).sum(1)
        metrics.update({
            "method": "CondSNIS", "K": k, "seed": int(seed),
            "reward_queries": int(n*k), "sde_transitions": int(n*k*N),
            "ess_mean": float(ess.mean()), "ess_median": float(np.median(ess)),
            "ess_fraction": float(ess.mean()/k),
            "no_success_groups": float((reward < 0).all(1).mean()),
            "candidate_index_kl": float((weights*np.log(weights*k)).sum(1).mean()),
            "kl": None, "J": None,
        })
        results.append(metrics)
    return {
        "method": "Conditional self-normalized importance resampling",
        "warning": "Conditional tilt generally differs from unconditional terminal marginal tilt.",
        "candidate_index_kl_note": "KL over finite candidate indices; not path-law KL.",
        "shared_candidate_pool": True,
        "actual_total_reward_queries": int(n*max_k),
        "actual_total_sde_transitions": int(n*max_k*N),
        "split": evaluator.split, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--snis", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--n-ref", type=int, default=65536)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--split", choices=["val","test"], default="test")
    parser.add_argument("--seed", type=int, default=87001)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--base-id", default="legacy")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    base = load_base(args.base_id)
    if args.prepare:
        print(json.dumps(prepare_evaluation(base,n_ref=args.n_ref,force=args.force,base_id=args.base_id),indent=2),flush=True)
    if args.snis:
        result = conditional_snis(base,Evaluator(args.split,base_id=args.base_id),n=args.n,seed=args.seed)
        output = root_for(args.base_id)/f"snis_{args.split}.json"
        output.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2),flush=True)
    if not args.prepare and not args.snis:
        parser.error("Choose --prepare and/or --snis")


if __name__ == "__main__":
    main()
