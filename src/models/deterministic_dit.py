"""Deterministic L2-regression DiT baseline sharing the same backbone as FlowDiT."""

import torch
import torch.nn as nn

from src.models.dit import ContextEncoder, DiTBlock, FinalVelocityHead, PatchEmbed2D
from src.models.embeddings import SinusoidalTimeEmbedding, get_2d_sincos_pos_embed


class DeterministicLatentDiT(nn.Module):
    """Directly predicts clean latent z_1 under MSE loss for thesis comparison."""

    def __init__(
        self,
        latent_channels: int = 8,
        latent_size: int = 16,
        patch_size: int = 2,
        hidden_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        time_embed_dim: int = 128,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.patch_embed = PatchEmbed2D(latent_channels, patch_size, hidden_dim)
        grid_tokens = latent_size // patch_size
        self.register_buffer("pos_embed", get_2d_sincos_pos_embed(grid_tokens, hidden_dim))
        self.lead_sin = SinusoidalTimeEmbedding(time_embed_dim)
        self.lead_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.context_encoder = ContextEncoder(
            latent_channels=latent_channels,
            latent_size=latent_size,
            patch_size=patch_size,
            hidden_dim=hidden_dim,
            time_embed_dim=time_embed_dim,
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    qk_norm=qk_norm,
                )
                for _ in range(depth)
            ]
        )
        self.final_head = FinalVelocityHead(
            hidden_dim=hidden_dim,
            patch_size=patch_size,
            out_ch=latent_channels,
            latent_size=latent_size,
        )

    def forward(
        self,
        z_past: torch.Tensor,
        past_lags: torch.Tensor,
        delta_tau: torch.Tensor,
    ) -> torch.Tensor:
        bsz = z_past.shape[0]
        zero_grid = torch.zeros(
            bsz,
            self.latent_channels,
            self.latent_size,
            self.latent_size,
            device=z_past.device,
            dtype=z_past.dtype,
        )
        h = self.patch_embed(zero_grid) + self.pos_embed
        e_time = self.lead_mlp(self.lead_sin(delta_tau))
        c_past = self.context_encoder(z_past, past_lags)
        for block in self.blocks:
            h = block(h, e_time, c_past)
        return self.final_head(h, e_time)
