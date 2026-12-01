"""Forecast verification metrics: RMSE, CRPS, Spread-Skill Ratio, and Radial PSD."""

from typing import Tuple

import numpy as np
import torch


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute root mean squared error. If pred has ensemble dim (M, B, ...), uses ensemble mean."""
    if pred.ndim == target.ndim + 1:
        pred = pred.mean(dim=0)
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).item())


def crps_ensemble(ensemble_preds: torch.Tensor, target: torch.Tensor) -> float:
    """Unbiased ensemble CRPS estimator for ensemble_preds of shape (M, B, C, H, W)."""
    m = ensemble_preds.shape[0]
    term1 = torch.abs(ensemble_preds - target.unsqueeze(0)).mean(dim=0)
    if m < 2:
        return float(term1.mean().item())
    # Pairwise |x^(m) - x^(m')|
    diffs = torch.abs(ensemble_preds.unsqueeze(0) - ensemble_preds.unsqueeze(1))
    term2 = diffs.sum(dim=(0, 1)) / (2.0 * m * (m - 1))
    return float((term1 - term2).mean().item())


def spread_skill_ratio(ensemble_preds: torch.Tensor, target: torch.Tensor) -> float:
    """Compute sqrt((M+1)/M) * (RMSE_spread / RMSE_mean)."""
    m = ensemble_preds.shape[0]
    ens_mean = ensemble_preds.mean(dim=0)
    rmse_mean = torch.sqrt(torch.mean((ens_mean - target) ** 2))
    # Ensemble variance across members (unbiased ddof=1)
    spread = torch.sqrt(torch.mean(ensemble_preds.var(dim=0, unbiased=True)))
    factor = np.sqrt((m + 1.0) / m)
    return float((factor * spread / rmse_mean.clamp(min=1e-8)).item())


def radially_averaged_psd(field: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2D FFT power spectrum radially binned by wavenumber k.

    Args:
        field: Tensor of shape (..., H, W).
    Returns:
        k_bins: 1D numpy array of wavenumbers
        psd: 1D numpy array of radially averaged power
    """
    arr = field.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr[None, ...]
    else:
        arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])

    h, w = arr.shape[-2], arr.shape[-1]
    fft2 = np.fft.fftshift(np.fft.fft2(arr, axes=(-2, -1)), axes=(-2, -1))
    power = np.abs(fft2) ** 2 / (h * w)
    mean_power = power.mean(axis=0)

    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_int = np.floor(r).astype(int)
    max_k = min(cx, cy)

    psd = np.zeros(max_k, dtype=np.float64)
    for k in range(max_k):
        mask = r_int == k
        if np.any(mask):
            psd[k] = mean_power[mask].mean()
    return np.arange(max_k), psd
