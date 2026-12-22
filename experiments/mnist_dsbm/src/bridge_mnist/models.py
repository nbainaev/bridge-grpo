"""Independent image networks. Both directions take increasing elapsed time."""
from __future__ import annotations

import hashlib
import math
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


def _time_batch(t: Tensor | float, x: Tensor) -> Tensor:
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    if t.ndim == 0:
        t = t.expand(x.shape[0])
    if t.shape != (x.shape[0],):
        raise ValueError(f"time must be scalar or [batch], got {tuple(t.shape)}")
    return t


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError("time_dim must be an even integer >= 4")
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(dim // 2) / (dim // 2 - 1))
        self.register_buffer("frequencies", frequencies)
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: Tensor) -> Tensor:
        angles = 1000.0 * t[:, None] * self.frequencies[None]
        return self.net(torch.cat((angles.sin(), angles.cos()), dim=-1))


class TimeResidualBlock(nn.Module):
    def __init__(self, incoming: int, outgoing: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(incoming), incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.time = nn.Linear(time_dim, outgoing)
        self.norm2 = nn.GroupNorm(_groups(outgoing), outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)

    def forward(self, x: Tensor, embedding: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(embedding))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return (h + self.skip(x)) / math.sqrt(2.0)


class TimeUNet(nn.Module):
    """Two-downsampling U-Net; returns an unconstrained shape-preserving drift."""

    def __init__(self, image_channels: int = 1, base_channels: int = 24, time_dim: int = 64):
        super().__init__()
        if image_channels < 1 or base_channels < 2:
            raise ValueError("positive image_channels and base_channels >= 2 required")
        self.model_config = dict(image_channels=image_channels, base_channels=base_channels, time_dim=time_dim)
        w = base_channels
        self.time_embed = TimeEmbedding(time_dim)
        self.input = nn.Conv2d(image_channels, w, 3, padding=1)
        self.enc1 = TimeResidualBlock(w, w, time_dim)
        self.down1 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1)
        self.enc2 = TimeResidualBlock(2 * w, 2 * w, time_dim)
        self.down2 = nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1)
        self.middle = TimeResidualBlock(4 * w, 4 * w, time_dim)
        self.dec2 = TimeResidualBlock(6 * w, 2 * w, time_dim)
        self.dec1 = TimeResidualBlock(3 * w, w, time_dim)
        self.output_norm = nn.GroupNorm(_groups(w), w)
        self.output = nn.Conv2d(w, image_channels, 3, padding=1)

    def forward(self, x: Tensor, t: Tensor | float) -> Tensor:
        if x.ndim != 4 or min(x.shape[-2:]) < 4:
            raise ValueError("TimeUNet expects [B,C,H,W] with H,W >= 4")
        embedding = self.time_embed(_time_batch(t, x))
        a = self.enc1(self.input(x), embedding)
        b = self.enc2(self.down1(a), embedding)
        h = self.middle(self.down2(b), embedding)
        h = self.dec2(torch.cat((F.interpolate(h, size=b.shape[-2:], mode="nearest"), b), dim=1), embedding)
        h = self.dec1(torch.cat((F.interpolate(h, size=a.shape[-2:], mode="nearest"), a), dim=1), embedding)
        return self.output(F.silu(self.output_norm(h)))


class ResidualController(nn.Module):
    """Small CNN in diffusion-control units v; zero output preserves the base."""

    def __init__(self, width: int = 12, image_channels: int = 1):
        super().__init__()
        if width < 1 or image_channels < 1:
            raise ValueError("width and image_channels must be positive")
        self.model_config = dict(width=width, image_channels=image_channels)
        self.net = nn.Sequential(
            nn.Conv2d(image_channels + 1, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, image_channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor, t: Tensor | float) -> Tensor:
        time = _time_batch(t, x)[:, None, None, None].expand(-1, 1, x.shape[-2], x.shape[-1])
        return self.net(torch.cat((x, time), dim=1))


def parameter_count(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def state_hash(model_or_state: nn.Module | Mapping[str, Tensor]) -> str:
    """Content digest for freeze/resume audits, distinct from a file digest."""
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        cpu = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
