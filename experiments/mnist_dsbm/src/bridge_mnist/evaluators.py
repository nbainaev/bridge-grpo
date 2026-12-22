"""Two separately fitted, frozen CNNs: reward oracle and independent features."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .data import MNISTData, Partition
from .io import json_hash, save_torch, tensor_hash, write_json
from .models import state_hash


class RewardCNN(nn.Module):
    def __init__(self, width: int = 16, feature_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(width, 2*width, 3, padding=1), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d((4, 4)))
        self.embedding = nn.Linear(32*width, feature_dim)
        self.head = nn.Linear(feature_dim, 10)

    def features(self, x):
        return F.relu(self.embedding(self.conv(x).flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))


class IndependentCNN(nn.Module):
    def __init__(self, width: int = 16, feature_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, width, 5, padding=2), nn.SiLU(),
                                  nn.Conv2d(width, 2*width, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Conv2d(2*width, 3*width, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.AdaptiveAvgPool2d((2, 2)))
        self.embedding = nn.Linear(12*width, feature_dim)
        self.head = nn.Linear(feature_dim, 10)

    def features(self, x):
        return torch.tanh(self.embedding(self.conv(x).flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def classifier_metrics(model: nn.Module, data: Partition, batch_size: int = 256) -> dict:
    model.eval()
    device = next(model.parameters()).device
    predictions = torch.cat([model(x.to(device)).argmax(1).cpu() for x in data.pixels.split(batch_size)])
    correct = predictions == data.labels
    per_class = {str(c): float(correct[data.labels == c].float().mean())
                 for c in range(10) if bool((data.labels == c).any())}
    return {"samples": len(data), "accuracy": float(correct.float().mean()),
            "balanced_accuracy": sum(per_class.values())/len(per_class),
            "per_class_accuracy": per_class, "partition": data.name}


@torch.no_grad()
def feature_tensor(model: nn.Module, pixels: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    device = next(model.parameters()).device
    return torch.cat([model.features(x.to(device)).cpu() for x in pixels.split(batch_size)])


@dataclass
class FrozenEvaluators:
    reward: nn.Module
    independent: nn.Module
    stats: dict
    metadata: dict
    fingerprint: str


def _fit(model, fit, val, cfg, seed):
    if fit.name != "fit" or val.name != "val":
        raise ValueError("evaluator fitting requires FIT and VAL only")
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 1e-3)))
    labels = sorted(set(fit.labels.tolist()))
    pools = [(fit.labels == c).nonzero().flatten() for c in labels]
    best, best_score, trace = None, -1.0, []
    start = time.perf_counter()
    steps = int(cfg["steps"])
    for step in range(1, steps+1):
        choices = torch.randint(len(pools), (int(cfg["batch_size"]),), generator=generator)
        rows = torch.stack([pools[int(c)][torch.randint(len(pools[int(c)]), (), generator=generator)] for c in choices])
        model.train()
        loss = F.cross_entropy(model(fit.pixels[rows].to(device)), fit.labels[rows].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % int(cfg.get("eval_every", 100)) == 0 or step == steps:
            metrics = classifier_metrics(model, val)
            trace.append({"step": step, "loss": float(loss.detach()), **metrics})
            if metrics["balanced_accuracy"] > best_score:
                best_score = metrics["balanced_accuracy"]
                best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval().requires_grad_(False)
    return trace, time.perf_counter()-start


def train_evaluators(data: MNISTData, config: dict, output: str | Path, *, test_only: bool = False) -> FrozenEvaluators:
    cfg = config["evaluators"]
    fit = data.partition("fit", limit=cfg.get("fit_limit"))
    val = data.partition("val", purpose="selection", limit=cfg.get("val_limit"))
    model_config = dict(width=int(cfg.get("width", 16)), feature_dim=int(cfg.get("feature_dim", 64)))
    device = str(cfg.get("device", "cpu"))
    seed = int(cfg.get("seed", 1601))
    torch.manual_seed(seed)
    reward = RewardCNN(**model_config).to(device)
    trace_r, time_r = _fit(reward, fit, val, cfg, seed+1)
    torch.manual_seed(seed+100)
    independent = IndependentCNN(**model_config).to(device)
    trace_i, time_i = _fit(independent, fit, val, cfg, seed+101)
    features = feature_tensor(independent, fit.pixels[:int(cfg.get("feature_samples", 4096))])
    gen = torch.Generator().manual_seed(seed+200)
    projections = torch.randn(model_config["feature_dim"], int(cfg.get("projections", 64)), generator=gen)
    projections /= projections.norm(dim=0, keepdim=True)
    stats = {"mean": features.mean(0), "std": features.std(0).clamp_min(.05), "projections": projections}
    metadata = {"format": "bridge_mnist_evaluators_v1", "test_only": bool(test_only),
                "data_hash": data.fingerprint, "fit": fit.summary(), "val": val.summary(),
                "config": config, "model_config": model_config,
                "reward_metrics": classifier_metrics(reward, val),
                "independent_metrics": classifier_metrics(independent, val),
                "optimizer_updates": 2*int(cfg["steps"]), "wall_seconds": time_r+time_i}
    fingerprint = json_hash({"reward": state_hash(reward), "independent": state_hash(independent),
                             "stats": {k: tensor_hash(v) for k,v in stats.items()}, "metadata": metadata})
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    save_torch(path/"evaluators.pt", {"reward": reward.cpu().state_dict(), "independent": independent.cpu().state_dict(),
                                     "stats": stats, "metadata": metadata, "fingerprint": fingerprint})
    write_json(path/"evaluators.json", {**metadata, "fingerprint": fingerprint, "reward_trace": trace_r, "independent_trace": trace_i})
    return FrozenEvaluators(reward.to(device), independent.to(device), stats, metadata, fingerprint)


def load_evaluators(path: str | Path, device: str = "cpu") -> FrozenEvaluators:
    a = torch.load(path, map_location="cpu", weights_only=True)
    if a.get("metadata", {}).get("format") != "bridge_mnist_evaluators_v1":
        raise ValueError("not a bridge_mnist evaluator bundle")
    cfg = a["metadata"]["model_config"]
    reward, independent = RewardCNN(**cfg), IndependentCNN(**cfg)
    reward.load_state_dict(a["reward"])
    independent.load_state_dict(a["independent"])
    expected = json_hash({"reward": state_hash(reward), "independent": state_hash(independent),
                         "stats": {k: tensor_hash(v) for k,v in a["stats"].items()}, "metadata": a["metadata"]})
    if expected != a["fingerprint"]:
        raise ValueError("evaluator content/provenance digest mismatch")
    reward.to(device).eval().requires_grad_(False)
    independent.to(device).eval().requires_grad_(False)
    return FrozenEvaluators(reward, independent, a["stats"], a["metadata"], expected)
