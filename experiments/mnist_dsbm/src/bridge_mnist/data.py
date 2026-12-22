"""Offline MNIST; TRAIN split into FIT/VAL, TEST is evaluation-only.

Original indices are local to the original MNIST split, not globally unique.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import numpy as np
from PIL import Image
import torch
from .io import json_hash, sha256_file

DATA_HASHES = {
    "mnist_train.npz": "463a0439adb1ce0bbe1acd5d9fea6e5f509e983080c85637d5aaa245c5ff4658",
    "mnist_test.npz": "aa2ae2b9d184a54aeb901c5f8adc008c4e385e606f3ce0b8655b197e5f467fc6",
}

def pixels_to_state(pixels: torch.Tensor) -> torch.Tensor:
    return 2.0 * pixels - 1.0

def state_to_pixels(state: torch.Tensor) -> torch.Tensor:
    """Clip for evaluator/display only, never inside the stochastic sampler."""
    return ((state + 1.0) / 2.0).clamp(0, 1)

@dataclass
class Partition:
    pixels: torch.Tensor
    labels: torch.Tensor
    original_indices: torch.Tensor
    name: str
    fingerprint: str

    @property
    def states(self) -> torch.Tensor:
        return pixels_to_state(self.pixels)

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, mask: torch.Tensor) -> "Partition":
        idx = self.original_indices[mask]
        return Partition(self.pixels[mask], self.labels[mask], idx, self.name,
                         json_hash({"parent": self.fingerprint, "indices": idx.tolist()}))

    def summary(self) -> dict:
        labels, counts = self.labels.unique(return_counts=True)
        return {"partition": self.name, "count": len(self), "fingerprint": self.fingerprint,
                "class_counts": {str(int(k)): int(v) for k, v in zip(labels, counts)}}

class MNISTData:
    def __init__(self, config: dict, *, verify_hashes: bool = True):
        self.config = dict(config)
        self.root = Path(config.get("root", "data/mnist"))
        self.seed = int(config.get("split_seed", 1601))
        self.val_fraction = float(config.get("val_fraction", 0.15))
        self.image_size = int(config.get("image_size", 32))
        if not 0 < self.val_fraction < 0.5 or self.image_size < 8:
            raise ValueError("val_fraction must be in (0,.5), image_size >= 8")
        self.file_hashes = {}
        for name, expected in DATA_HASHES.items():
            path = self.root / name
            actual = sha256_file(path)
            if verify_hashes and actual != expected:
                raise ValueError(f"dataset SHA256 mismatch: {path}")
            self.file_hashes[name] = actual
        self._arrays, self._pixel_cache = {}, {}
        self._read("train")
        labels = self._arrays["train"]["labels"]
        ids = self._arrays["train"]["original_indices"]
        fit, val = [], []
        for label in range(10):
            candidates = np.flatnonzero(labels == label)
            candidates = candidates[np.argsort(ids[candidates])]
            np.random.default_rng(self.seed + 1009 * label).shuffle(candidates)
            n_val = max(1, int(round(len(candidates) * self.val_fraction)))
            if len(candidates) < 2:
                raise ValueError("each label needs >=2 TRAIN images")
            val.extend(candidates[:n_val].tolist())
            fit.extend(candidates[n_val:].tolist())
        self.rows = {"fit": np.array(sorted(fit)), "val": np.array(sorted(val))}
        self.fingerprint = json_hash({"files": self.file_hashes, "split_seed": self.seed,
                                      "val_fraction": self.val_fraction, "image_size": self.image_size,
                                      "normalization": "2*pixels-1", "resize": "PIL bilinear"})

    def _read(self, split: str) -> None:
        if split in self._arrays:
            return
        with np.load(self.root / f"mnist_{split}.npz", allow_pickle=False) as archive:
            a = {name: archive[name].copy() for name in ("images", "labels", "original_indices")}
        if a["images"].dtype != np.uint8 or a["images"].shape[1:] != (28, 28):
            raise ValueError("expected uint8 MNIST images [N,28,28]")
        if len(set(a["original_indices"].tolist())) != len(a["images"]):
            raise ValueError("duplicate original indices within one original MNIST split")
        self._arrays[split] = a

    def partition(self, name: str, classes: Iterable[int] | None = None, *,
                  purpose: str = "training", balanced: bool = False,
                  limit: int | None = None) -> Partition:
        if name not in {"fit", "val", "test"}:
            raise ValueError("partition must be fit, val or test")
        if name == "test" and purpose != "evaluation":
            raise ValueError("TEST is evaluation-only; fitting and calibration are forbidden")
        if name == "val" and purpose == "training":
            raise ValueError("VAL is for selection/calibration/evaluation, not optimizer updates")
        split = "test" if name == "test" else "train"
        self._read(split)
        arr = self._arrays[split]
        rows = np.arange(len(arr["labels"])) if name == "test" else self.rows[name].copy()
        wanted = sorted(set(range(10) if classes is None else map(int, classes)))
        if not wanted or any(c < 0 or c > 9 for c in wanted):
            raise ValueError("nonempty classes in 0..9 required")
        rows = rows[np.isin(arr["labels"][rows], wanted)]
        rng = np.random.default_rng(self.seed + {"fit": 11, "val": 13, "test": 17}[name])
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise ValueError("limit must be a positive integer")
        if balanced:
            per_class = [rows[arr["labels"][rows] == c] for c in wanted]
            count = min(map(len, per_class))
            if limit is not None:
                # `limit` is an upper bound; retain exact class balance even
                # when it is not divisible by the number of requested classes.
                count = min(count, limit // len(wanted))
            if not count:
                raise ValueError("empty requested class")
            selected = []
            for pool in per_class:
                pool = pool.copy()
                rng.shuffle(pool)
                selected.extend(pool[:count].tolist())
            rows = np.array(selected, dtype=np.int64)
        rng.shuffle(rows)
        if limit is not None and not balanced:
            rows = rows[:limit]
        if not len(rows):
            raise ValueError("empty partition")
        pixels = []
        for row in rows:
            key = (split, int(row))
            if key not in self._pixel_cache:
                im = Image.fromarray(arr["images"][row]).resize(
                    (self.image_size, self.image_size), Image.Resampling.BILINEAR)
                self._pixel_cache[key] = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).unsqueeze(0)
            pixels.append(self._pixel_cache[key])
        ids = arr["original_indices"][rows]
        fp = json_hash({"dataset": self.fingerprint, "partition": name,
                        "original_split": split, "indices": ids.tolist()})
        return Partition(torch.stack(pixels), torch.from_numpy(arr["labels"][rows].astype(np.int64)),
                         torch.from_numpy(ids.copy()), name, fp)

    def audit(self) -> dict:
        ids = self._arrays["train"]["original_indices"]
        overlap = set(ids[self.rows["fit"]]) & set(ids[self.rows["val"]])
        return {"sha256": self.file_hashes, "fingerprint": self.fingerprint,
                "fit_count": len(self.rows["fit"]), "val_count": len(self.rows["val"]),
                "fit_val_overlap": len(overlap), "normalization": "fixed 2*pixels-1",
                "test_loaded": "test" in self._arrays}
