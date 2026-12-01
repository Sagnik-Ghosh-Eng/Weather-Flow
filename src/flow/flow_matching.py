"""Optimal Transport Conditional Flow Matching utilities."""

from typing import Tuple

import torch
import torch.nn.functional as F


class OptimalTransportFlow:
    """Straight-line Optimal Transport interpolant: z_s = (1 - s) * z_0 + s * z_1."""

    @staticmethod
    def sample_interpolant(
        z_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = z_1.shape[0]
        z_0 = torch.randn_like(z_1)
        s = torch.rand(bsz, device=z_1.device, dtype=z_1.dtype)
        s_view = s[:, None, None, None]
        z_s = (1.0 - s_view) * z_0 + s_view * z_1
        v_target = z_1 - z_0
        return z_0, z_s, s, v_target

    @staticmethod
    def predict_clean_latent(
        z_s: torch.Tensor, s: torch.Tensor, v_pred: torch.Tensor
    ) -> torch.Tensor:
        return z_s + (1.0 - s[:, None, None, None]) * v_pred

    @staticmethod
    def compute_loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(v_pred, v_target)
