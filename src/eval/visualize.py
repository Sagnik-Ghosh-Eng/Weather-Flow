"""Matplotlib visualization helpers for weather map forecasts."""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


CHANNEL_NAMES = ["2m Temperature", "10m U-Wind", "10m V-Wind", "MSL Pressure"]
CHANNEL_CMAPS = ["RdBu_r", "coolwarm", "coolwarm", "viridis"]


def plot_forecast_comparison(
    x_target: torch.Tensor,
    flow_ensemble: torch.Tensor,
    det_pred: Optional[torch.Tensor] = None,
    lead_time: float = 1.0,
    channel_idx: int = 0,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Ground Truth, Deterministic L2 (optional), FlowDiT Member 0, and FlowDiT Mean & Spread."""
    gt = x_target[channel_idx].detach().cpu().numpy()
    ens_m0 = flow_ensemble[0, channel_idx].detach().cpu().numpy()
    ens_mean = flow_ensemble[:, channel_idx].mean(dim=0).detach().cpu().numpy()
    ens_std = flow_ensemble[:, channel_idx].std(dim=0).detach().cpu().numpy()

    vmin = float(min(gt.min(), ens_m0.min(), ens_mean.min()))
    vmax = float(max(gt.max(), ens_m0.max(), ens_mean.max()))
    cmap = CHANNEL_CMAPS[channel_idx % len(CHANNEL_CMAPS)]

    ncols = 5 if det_pred is not None else 4
    fig, axes = plt.subplots(1, ncols, figsize=(3.6 * ncols, 3.4), dpi=130)

    col = 0
    im0 = axes[col].imshow(gt, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[col].set_title(f"Ground Truth\n(ΔT={lead_time:.2f})")
    plt.colorbar(im0, ax=axes[col], fraction=0.046, pad=0.04)
    col += 1

    if det_pred is not None:
        det = det_pred[channel_idx].detach().cpu().numpy()
        im_det = axes[col].imshow(det, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes[col].set_title("Deterministic L2 DiT")
        plt.colorbar(im_det, ax=axes[col], fraction=0.046, pad=0.04)
        col += 1

    im1 = axes[col].imshow(ens_m0, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[col].set_title("FlowDiT Member #1")
    plt.colorbar(im1, ax=axes[col], fraction=0.046, pad=0.04)
    col += 1

    im2 = axes[col].imshow(ens_mean, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[col].set_title("FlowDiT Ens. Mean")
    plt.colorbar(im2, ax=axes[col], fraction=0.046, pad=0.04)
    col += 1

    im3 = axes[col].imshow(ens_std, origin="lower", cmap="magma")
    axes[col].set_title("FlowDiT Ens. Spread")
    plt.colorbar(im3, ax=axes[col], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{CHANNEL_NAMES[channel_idx]} Forecast Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig
