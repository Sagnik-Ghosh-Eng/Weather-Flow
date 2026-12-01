"""Conditional Flow-Matching Diffusion Transformer (FlowDiT) with adaLN-Zero and QK-Norm."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.embeddings import (
    DualTimeEmbedding,
    SinusoidalTimeEmbedding,
    get_2d_sincos_pos_embed,
)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PatchEmbed2D(nn.Module):
    """2D patchification via strided convolution."""

    def __init__(self, in_ch: int = 8, patch_size: int = 2, hidden_dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, hidden_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, N_tokens, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention or cross-attention with optional QK-Norm."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        qk_norm: bool = True,
        is_cross: bool = False,
    ) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout
        self.is_cross = is_cross

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        kv_in = context if (self.is_cross and context is not None) else x
        bsz, n_q, dim = x.shape
        n_kv = kv_in.shape[1]

        q = self.q_proj(x).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, n_q, dim)
        return self.out_proj(out)


class DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning and cross-attention to past context."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(hidden_dim, num_heads, dropout, qk_norm, is_cross=False)

        self.norm_ca = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.cross_attn = MultiHeadAttention(hidden_dim, num_heads, dropout, qk_norm, is_cross=True)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )
        # Zero-initialize adaLN-Zero gates
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self, h: torch.Tensor, e_time: torch.Tensor, c_past: torch.Tensor
    ) -> torch.Tensor:
        beta1, gamma1, alpha1, beta2, gamma2, alpha2 = self.adaLN_modulation(e_time).chunk(6, dim=-1)
        h = h + alpha1.unsqueeze(1) * self.self_attn(modulate(self.norm1(h), beta1, gamma1))
        h = h + self.cross_attn(self.norm_ca(h), context=c_past)
        h = h + alpha2.unsqueeze(1) * self.mlp(modulate(self.norm2(h), beta2, gamma2))
        return h


class ContextEncoder(nn.Module):
    """Encodes scaled past latents (B, T_past, C_z, H_z, W_z) + past_lags into context tokens."""

    def __init__(
        self,
        latent_channels: int = 8,
        latent_size: int = 16,
        patch_size: int = 2,
        hidden_dim: int = 256,
        time_embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed2D(latent_channels, patch_size, hidden_dim)
        grid_tokens = latent_size // patch_size
        self.register_buffer("pos_embed", get_2d_sincos_pos_embed(grid_tokens, hidden_dim))
        self.lag_sin = SinusoidalTimeEmbedding(time_embed_dim)
        self.lag_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, z_past: torch.Tensor, past_lags: torch.Tensor) -> torch.Tensor:
        bsz, t_past, c_z, h_z, w_z = z_past.shape
        tokens = self.patch_embed(z_past.reshape(bsz * t_past, c_z, h_z, w_z))
        tokens = tokens.view(bsz, t_past, -1, tokens.shape[-1])
        tokens = tokens + self.pos_embed.unsqueeze(1)
        lag_emb = self.lag_mlp(self.lag_sin(past_lags.reshape(-1))).view(bsz, t_past, 1, -1)
        tokens = tokens + lag_emb
        return tokens.reshape(bsz, t_past * tokens.shape[2], -1)


class FinalVelocityHead(nn.Module):
    """Adaptive LayerNorm + linear unpatchify head with zero initialization."""

    def __init__(self, hidden_dim: int, patch_size: int = 2, out_ch: int = 8, latent_size: int = 16) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.out_ch = out_ch
        self.grid_tokens = latent_size // patch_size
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self.proj = nn.Linear(hidden_dim, patch_size * patch_size * out_ch)

        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, e_time: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN(e_time).chunk(2, dim=-1)
        h = self.proj(modulate(self.norm(h), shift, scale))
        bsz = h.shape[0]
        p = self.patch_size
        g = self.grid_tokens
        h = h.view(bsz, g, g, p, p, self.out_ch)
        h = h.permute(0, 5, 1, 3, 2, 4).contiguous()
        return h.view(bsz, self.out_ch, g * p, g * p)


class FlowDiT(nn.Module):
    """Latent Conditional Flow-Matching Diffusion Transformer."""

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
        self.patch_embed = PatchEmbed2D(latent_channels, patch_size, hidden_dim)
        grid_tokens = latent_size // patch_size
        self.register_buffer("pos_embed", get_2d_sincos_pos_embed(grid_tokens, hidden_dim))
        self.time_embed = DualTimeEmbedding(time_embed_dim, hidden_dim)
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

    def encode_context(self, z_past: torch.Tensor, past_lags: torch.Tensor) -> torch.Tensor:
        return self.context_encoder(z_past, past_lags)

    def forward_with_context(
        self,
        z_s: torch.Tensor,
        s: torch.Tensor,
        delta_tau: torch.Tensor,
        c_past: torch.Tensor,
    ) -> torch.Tensor:
        h = self.patch_embed(z_s) + self.pos_embed
        e_time = self.time_embed(s, delta_tau)
        for block in self.blocks:
            h = block(h, e_time, c_past)
        return self.final_head(h, e_time)

    def forward(
        self,
        z_s: torch.Tensor,
        s: torch.Tensor,
        delta_tau: torch.Tensor,
        z_past: torch.Tensor,
        past_lags: torch.Tensor,
    ) -> torch.Tensor:
        c_past = self.encode_context(z_past, past_lags)
        return self.forward_with_context(z_s, s, delta_tau, c_past)
