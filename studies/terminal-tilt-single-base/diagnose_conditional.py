"""Frozen-model diagnostic: conditional versus marginal terminal reward tilt.

No fine-tuning, target samples, gradient rewards, or controller are used.
Candidate sets are nested over K; the same source inputs as the CondSNIS pilot
are used (first n of its 1024-source pool, seed 87001).  Candidate noise is a new
independent pool, so it is not the previous CondSNIS candidate realization.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from scipy.stats import beta as beta_distribution

from core import ROOT, N, generator, hard_reward, load_base, rollout, source

FAILURE_WEIGHT = float(np.exp(-5.0))


def transform(p):
    p = np.asarray(p, dtype=np.float64)
    return p / (FAILURE_WEIGHT+(1.0-FAILURE_WEIGHT)*p)


def _bootstrap_mean(values, rng, draws=4000):
    values = np.asarray(values, dtype=np.float64)
    indices = rng.integers(len(values), size=(draws,len(values)))
    means = values[indices].mean(1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def _simultaneous_binomial_bounds(counts, k, alpha=.05):
    """Bonferroni Clopper-Pearson: simultaneous 1-alpha for fixed input set.

    This covers Bernoulli success probabilities, hence their monotone tilt
    transforms, without assuming that K is large enough for convergence.
    It does not cover uncertainty from the source-input distribution.
    """
    counts = np.asarray(counts)
    tail = alpha/(2*len(counts))
    lower = np.zeros(len(counts),dtype=np.float64)
    upper = np.ones(len(counts),dtype=np.float64)
    nonzero = counts>0
    nonfull = counts<k
    lower[nonzero] = beta_distribution.ppf(tail,counts[nonzero],k-counts[nonzero]+1)
    upper[nonfull] = beta_distribution.ppf(1-tail,counts[nonfull]+1,k-counts[nonfull])
    return lower,upper


def _summarize(counts, k, source_ids, bootstrap_seed):
    p = counts.astype(np.float64)/k
    z = FAILURE_WEIGHT+(1.0-FAILURE_WEIGHT)*p
    conditional = transform(p)
    global_upper = float(p.mean()/z.mean())
    rng = np.random.default_rng(bootstrap_seed)
    p_lower,p_upper = _simultaneous_binomial_bounds(counts,k)
    conditional_lower = float(transform(p_lower).mean())
    conditional_upper = float(transform(p_upper).mean())
    global_lower = float(transform(p_lower.mean()))
    global_upper_bound = float(transform(p_upper.mean()))
    mc_variance = ((1-FAILURE_WEIGHT)**2*p*(1-p)/(k-1)).mean() if k>1 else None
    observed_variance = float(z.var(ddof=1))
    modewise = []
    for mode in range(4):
        mask = source_ids==mode
        modewise.append({
            "source_mode": mode, "n_sources": int(mask.sum()),
            "base_success": float(p[mask].mean()),
            "Z_mean": float(z[mask].mean()),
            "Z_std_across_sources": float(z[mask].std(ddof=1)),
            "conditional_upper": float(conditional[mask].mean()),
            "zero_success_groups": float((counts[mask]==0).mean()),
        })
    return {
        "K": int(k), "n_sources": len(counts),
        "logical_reward_queries": int(len(counts)*k),
        "logical_sde_transitions": int(len(counts)*k*N),
        "base_success": float(p.mean()),
        "Z_mean": float(z.mean()),
        "Z_variance_across_sources": observed_variance,
        "Z_std_across_sources": float(z.std(ddof=1)),
        "Z_coefficient_of_variation": float(z.std(ddof=1)/z.mean()),
        "Z_quantiles_0_10_25_50_75_90_100": np.quantile(z,[0,.1,.25,.5,.75,.9,1]).tolist(),
        "Z_mean_within_source_MC_variance": None if mc_variance is None else float(mc_variance),
        "Z_noise_corrected_between_source_variance": None if mc_variance is None else max(0.,observed_variance-float(mc_variance)),
        "conditional_upper_plugin": float(conditional.mean()),
        "conditional_upper_plugin_source_bootstrap95": _bootstrap_mean(conditional,rng),
        "global_marginal_tilt_upper_plugin": global_upper,
        "global_minus_conditional_upper_plugin": global_upper-float(conditional.mean()),
        "zero_success_groups": float((counts==0).mean()),
        "all_success_groups": float((counts==k).mean()),
        "conditional_upper_true_fixed_sources_simultaneous95": [conditional_lower,conditional_upper],
        "global_upper_true_fixed_sources_simultaneous95": [global_lower,global_upper_bound],
        "global_minus_conditional_gap_conservative_lower95_fixed_sources": global_lower-conditional_upper,
        "source_modewise": modewise,
        "global_tilt_source_mode_masses_plugin": [float(z[source_ids==j].sum()/z.sum()) for j in range(4)],
    }


@torch.no_grad()
def diagnose(n_sources=512, max_k=1024, source_seed=87001, noise_seed=87002,
             source_pool_size=1024, chunk=16):
    if not 1<=n_sources<=source_pool_size:
        raise ValueError("n_sources must be in [1,source_pool_size]")
    ks = [k for k in (8,32,128,512,1024) if k<=max_k]
    if max_k not in ks:
        ks.append(max_k)
    ks = sorted(ks)
    torch.set_num_threads(1)
    base = load_base()
    starts,ids = source(source_pool_size,generator(source_seed))
    starts,ids = starts[:n_sources],ids[:n_sources]
    rng = generator(noise_seed)
    counts = {k:np.zeros(n_sources,dtype=np.int64) for k in ks}
    started = time.monotonic()
    for offset in range(0,n_sources,chunk):
        batch = min(chunk,n_sources-offset)
        eps = torch.randn(batch,max_k,N,2,generator=rng)
        paths,_ = rollout(base,None,starts[offset:offset+batch],eps)
        success = (hard_reward(paths[:,:,-1])==0).numpy()
        cumulative = np.cumsum(success,axis=1,dtype=np.int64)
        for k in ks:
            counts[k][offset:offset+batch] = cumulative[:,k-1]
        if offset==0 or offset+batch>=n_sources or (offset+batch)%(chunk*8)==0:
            print(f"completed_sources={offset+batch}/{n_sources}",flush=True)
        del paths,eps,success,cumulative
    elapsed = time.monotonic()-started
    source_ids = ids.numpy()
    result = {
        "description": "Independent frozen bridge diagnostic, nested K candidates at identical source inputs",
        "n_sources": n_sources, "source_pool_size": source_pool_size,
        "source_seed": source_seed, "noise_seed": noise_seed,
        "source_selection": "first n_sources of the original CondSNIS 1024-source pool",
        "candidate_pool": "new independent candidate noise; nested across K within this diagnostic",
        "source_mode_counts": np.bincount(source_ids,minlength=4).tolist(),
        "source_mode_masses": (np.bincount(source_ids,minlength=4)/n_sources).tolist(),
        "max_K": max_k, "actual_reward_queries": n_sources*max_k,
        "actual_sde_transitions": n_sources*max_k*N,
        "threads": 1, "sampling_wall_seconds": elapsed,
        "formulas": {
            "p": "P_base(Y>0 | X0=x)",
            "Z": "exp(-5)+(1-exp(-5))*p",
            "conditional_upper": "E_source[p/Z]",
            "global_marginal_tilt_upper": "E_source[p]/E_source[Z]",
            "global_tilt_source_law": "p0(x)*Z(x)/E_source[Z]",
        },
        "uncertainty_notes": [
            "Finite K plug-in estimates are not claims of convergence to conditional tilt.",
            "Because p/(a+(1-a)*p) is concave, finite-K plug-in conditional success is downward biased in expectation.",
            "Bootstrap interval resamples source inputs; it does not correct finite-K bias or pretrained-model uncertainty.",
            "Bonferroni Clopper-Pearson bounds are simultaneous 95% for the fixed source set, over candidate noise; they do not cover the population of source inputs.",
            "Per-K confidence bounds are not jointly adjusted across the five K comparisons.",
            "No output resampling is used: conditional success is computed from all weighted candidates, avoiding selection noise.",
        ],
        "results": [_summarize(counts[k],k,source_ids,91000+k) for k in ks],
    }
    output = ROOT/"diagnostic_conditional.json"
    output.write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sources",type=int,default=512)
    parser.add_argument("--max-k",type=int,default=1024)
    parser.add_argument("--chunk",type=int,default=16)
    args = parser.parse_args()
    result = diagnose(n_sources=args.n_sources,max_k=args.max_k,chunk=args.chunk)
    print(json.dumps({
        "n_sources": result["n_sources"],
        "actual_reward_queries": result["actual_reward_queries"],
        "actual_sde_transitions": result["actual_sde_transitions"],
        "sampling_wall_seconds": result["sampling_wall_seconds"],
        "summary": [{key:r[key] for key in (
            "K","Z_mean","Z_std_across_sources","conditional_upper_plugin",
            "global_marginal_tilt_upper_plugin","zero_success_groups",
            "conditional_upper_true_fixed_sources_simultaneous95",
            "global_minus_conditional_gap_conservative_lower95_fixed_sources")}
            for r in result["results"]],
    },indent=2),flush=True)


if __name__=="__main__":
    main()
