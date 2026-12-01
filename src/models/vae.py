"""2D Spatial Variational Autoencoder (WeatherVAE) for 4x spatial compression."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock2D(nn.Module):
    """Residual 2D convolutional block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class WeatherVAE(nn.Module):
    """Compresses (B, 4, 64, 64) weather maps into (B, 8, 16, 16) latents."""

    def __init__(
        self,
        in_channels: int = 4,
        latent_channels: int = 8,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # Encoder: 64x64 -> 32x32 -> 16x16
        self.enc_in = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)
        self.enc_block1 = ResBlock2D(c1, c1)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc_block2 = ResBlock2D(c2, c2)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc_block3 = ResBlock2D(c3, c3)
        self.enc_norm = nn.GroupNorm(8, c3)
        self.enc_out = nn.Conv2d(c3, 2 * latent_channels, kernel_size=3, padding=1)

        # Decoder: 16x16 -> 32x32 -> 64x64 (bilinear upsample + Conv2d, no ConvTranspose2d)
        self.dec_in = nn.Conv2d(latent_channels, c3, kernel_size=3, padding=1)
        self.dec_block1 = ResBlock2D(c3, c3)
        self.up1_conv = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.dec_block2 = ResBlock2D(c2, c2)
        self.up2_conv = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec_block3 = ResBlock2D(c1, c1)
        self.dec_norm = nn.GroupNorm(8, c1)
        self.dec_out = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)

        self.register_buffer("scale_factor", torch.tensor(1.0, dtype=torch.float32))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_block1(self.enc_in(x))
        h = self.enc_block2(self.down1(h))
        h = self.enc_block3(self.down2(h))
        stats = self.enc_out(F.silu(self.enc_norm(h)))
        mu, logvar = torch.chunk(stats, 2, dim=1)
        logvar = torch.clamp(logvar, min=-20.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_block1(self.dec_in(z))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.dec_block2(self.up1_conv(h))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.dec_block3(self.up2_conv(h))
        return self.dec_out(F.silu(self.dec_norm(h)))

    def encode_scaled(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic scaled latent encoding for Stage 2 FlowDiT."""
        mu, _ = self.encode(x)
        return mu * self.scale_factor

    def decode_scaled(self, z_scaled: torch.Tensor) -> torch.Tensor:
        """Decode scaled latent without disabling autograd (supports Phase 2 PINN)."""
        return self.decode(z_scaled / self.scale_factor)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar

    def freeze(self) -> "WeatherVAE":
        """Freeze all VAE weights and set eval mode."""
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self


def vae_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_beta: float = 1.0e-5,
) -> Tuple[torch.Tensor, dict]:
    """Compute Stage 1 VAE reconstruction + KL loss."""
    mse = F.mse_loss(x_hat, x)
    l1 = F.l1_loss(x_hat, x)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - torch.exp(logvar))
    total = mse + 0.1 * l1 + kl_beta * kl
    return total, {
        "loss": float(total.detach()),
        "mse": float(mse.detach()),
        "l1": float(l1.detach()),
        "kl": float(kl.detach()),
    }
