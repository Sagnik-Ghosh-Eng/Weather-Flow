"""Continuous sinusoidal time embeddings and 2D spatial positional encodings."""

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Differentiable continuous sinusoidal projection for scalar timestamps."""

    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
        return emb


class DualTimeEmbedding(nn.Module):
    """Decoupled embeddings for flow time s in [0, 1] and physical lead time delta_tau > 0."""

    def __init__(self, time_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.sinusoid = SinusoidalTimeEmbedding(time_dim)
        self.flow_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.lead_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, s: torch.Tensor, delta_tau: torch.Tensor) -> torch.Tensor:
        emb_s = self.flow_mlp(self.sinusoid(s * 1000.0))
        emb_dt = self.lead_mlp(self.sinusoid(delta_tau))
        return emb_s + emb_dt


def get_2d_sincos_pos_embed(grid_size: int, dim: int) -> torch.Tensor:
    """Create fixed 2D sinusoidal positional embeddings of shape (1, grid_size*grid_size, dim)."""
    assert dim % 4 == 0, "hidden_dim must be divisible by 4 for 2D sin-cos pos embed."
    half_dim = dim // 2
    quarter_dim = half_dim // 2
    omega = torch.exp(
        -math.log(10000.0) * torch.arange(quarter_dim, dtype=torch.float32) / max(quarter_dim, 1)
    )
    coords = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pos.unsqueeze(0)  # (1, grid_size*grid_size, dim)
