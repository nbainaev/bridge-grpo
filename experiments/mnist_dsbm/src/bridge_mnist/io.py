"""Explicit artifact helpers; no implicit downloading or training."""
from __future__ import annotations
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any
import numpy as np
import torch

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def tensor_hash(x: torch.Tensor) -> str:
    x = x.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(x.shape), str(x.dtype))).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def read_json(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        result = json.load(f)
    if not isinstance(result, dict):
        raise ValueError(f"expected JSON object in {path}")
    return result

def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def save_torch(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)

def environment() -> dict:
    return {"python": sys.version.split()[0], "torch": str(torch.__version__),
            "numpy": str(np.__version__), "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()}

def require_research_artifact(artifact: dict, name: str) -> None:
    metadata = artifact.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"{name} has malformed metadata")
    markers = [obj["test_only"] for obj in (artifact, metadata) if "test_only" in obj]
    if not markers or any(marker is not False for marker in markers):
        raise ValueError(f"{name} is test_only or has no explicit research provenance")
