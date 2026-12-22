"""Evaluation is independent of optimizer data; all image coordinates matter."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from .data import state_to_pixels
from .evaluators import feature_tensor
from .rewards import attribute_mask, attribute_value

def feature_sw1(features: torch.Tensor, reference: torch.Tensor, stats: dict) -> float:
    """Mean of exact empirical 1D W1 distances over fixed feature projections.

    Unequal sample counts use the union of inverse-CDF breakpoints, not
    interpolated quantile order statistics. Feature statistics/projections
    must have been frozen using FIT, never fitted to this evaluation batch.
    """
    if features.ndim != 2 or reference.ndim != 2 or features.shape[1] != reference.shape[1]:
        raise ValueError("features and reference must be [samples,same_feature_dimension]")
    if not len(features) or not len(reference):
        raise ValueError("SW1 needs nonempty generated and reference samples")
    f0, r0 = features.detach().cpu().double(), reference.detach().cpu().double()
    mean, std, projections = (stats[key].detach().cpu().double() for key in ("mean", "std", "projections"))
    d = features.shape[1]
    if mean.shape != (d,) or std.shape != (d,) or projections.ndim != 2 or projections.shape[0] != d or not projections.shape[1]:
        raise ValueError("frozen feature statistics have incompatible dimensions")
    if not all(bool(torch.isfinite(value).all()) for value in (f0, r0, mean, std, projections)) or not bool((std > 0).all()):
        raise ValueError("SW1 requires finite features/statistics and positive feature scales")
    f = (((f0 - mean) / std) @ projections).sort(dim=0).values
    r = (((r0 - mean) / std) @ projections).sort(dim=0).values
    n, m = len(f), len(r)
    boundaries = torch.cat((torch.arange(n + 1, dtype=torch.float64) / n,
                            torch.arange(m + 1, dtype=torch.float64) / m)).unique(sorted=True)
    widths = boundaries[1:] - boundaries[:-1]
    middle = (boundaries[1:] + boundaries[:-1]) * 0.5
    fi = (middle * n).floor().long().clamp_max(n - 1)
    ri = (middle * m).floor().long().clamp_max(m - 1)
    return float((widths[:, None] * (f[fi] - r[ri]).abs()).sum(dim=0).mean())

def normalized_auc(trace: list[dict], x: str, y: str) -> float | None:
    if len(trace) < 2:
        return None
    xs = np.asarray([row[x] for row in trace],dtype=float)
    ys = np.asarray([row[y] for row in trace],dtype=float)
    if not np.isfinite(xs).all() or not np.isfinite(ys).all() or np.any(np.diff(xs)<0):
        raise ValueError("AUC requires finite, ordered observations; failed runs are not silently dropped")
    span = xs[-1]-xs[0]
    return float(np.sum((ys[1:]+ys[:-1])*.5*np.diff(xs))/span) if span > 0 else None

def group_diagnostics(rewards: torch.Tensor) -> dict:
    if rewards.ndim != 2 or not rewards.shape[0] or rewards.shape[1] < 2:
        raise ValueError("grouped [sources,rollouts] binary rewards required")
    if not torch.isfinite(rewards).all() or not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError("group diagnostics require finite, strictly binary rewards")
    p = rewards.float().mean(1)
    g = rewards.shape[1]
    marginal = float(p.mean())
    return {"groups": len(p), "group_size": g, "samples": rewards.numel(),
            "success_rate": marginal, "mixed_fraction": float(((p>0)&(p<1)).float().mean()),
            "all_fail_fraction": float((p==0).float().mean()), "all_success_fraction": float((p==1).float().mean()),
            "source_success_quantiles": torch.quantile(p,p.new_tensor([0.,.25,.5,.75,1.])).tolist(),
            "iid_marginal_mixed_heuristic": 1-marginal**g-(1-marginal)**g,
            "note": "The iid marginal heuristic is not a prediction for heterogeneous shared sources."}

@torch.no_grad()
def image_metrics(states: torch.Tensor, evaluators, target_classes: list[int],
                  reference_pixels: torch.Tensor, *, reward=None) -> dict:
    if not torch.isfinite(states).all():
        raise FloatingPointError("nonfinite outputs; metrics cannot hide failed runs")
    device = next(evaluators.independent.parameters()).device
    pixels = state_to_pixels(states).to(device)
    pred = torch.cat([evaluators.independent(x).argmax(1) for x in pixels.split(256)])
    wanted = torch.tensor(target_classes,device=device)
    valid_class = torch.isin(pred,wanted)
    features = feature_tensor(evaluators.independent,pixels)
    ref_features = feature_tensor(evaluators.independent,reference_pixels)
    reference_pred = torch.cat([evaluators.independent(x.to(device)).argmax(1) for x in reference_pixels.split(256)])
    probs = torch.stack([(pred==c).float().mean() for c in range(10)])
    target_mass = torch.zeros(10,device=device)
    target_mass[wanted] = 1/len(target_classes)
    raw_pixels=(states+1)/2
    metrics={"samples":len(states), "class_accuracy":float(valid_class.float().mean()),
             "real_class_accuracy":float(torch.isin(reference_pred,wanted).float().mean()),
             "class_mass":probs.cpu().tolist(), "class_mass_tv":float(.5*(probs-target_mass).abs().sum()),
             "sw1":feature_sw1(features,ref_features,evaluators.stats),
             "real_real_sw1":feature_sw1(ref_features[::2],ref_features[1::2],evaluators.stats),
             "clip_mae":float((raw_pixels-raw_pixels.clamp(0,1)).abs().mean()),
             "out_of_range_fraction":float(((states < -1)|(states > 1)).float().mean()),
             "finite_fraction":1.0, "mean_ink":float(pixels.mean())}
    if reward is not None:
        r=reward(pixels)
        attribute=attribute_mask(pixels,reward.spec)
        metrics.update(reward=float(r.mean()), reward_queries=len(states),
                       independent_success=float((valid_class&attribute).float().mean()),
                       attribute_rate=float(attribute.float().mean()),
                       attribute_mean=float(attribute_value(pixels,reward.spec["attribute"]["kind"]).mean()))
    return metrics

def translation_grid(source_pixels, output_states, path: str | Path, *, labels=("Source","Output"), count=16):
    source=source_pixels[:count].detach().cpu()
    output=state_to_pixels(output_states[:count].detach().cpu())
    count=min(len(source),len(output))
    if count < 1:
        raise ValueError("empty visualization")
    side=64
    canvas=Image.new("RGB",(80+count*side,2*side+20),"white")
    draw=ImageDraw.Draw(canvas)
    for row,(images,label) in enumerate(zip((source,output),labels)):
        draw.text((4,20+row*side),label,fill="black")
        for col,image in enumerate(images):
            tile=Image.fromarray((image[0].clamp(0,1).numpy()*255).astype(np.uint8)).resize((side,side))
            canvas.paste(tile,(80+col*side,10+row*side))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)
