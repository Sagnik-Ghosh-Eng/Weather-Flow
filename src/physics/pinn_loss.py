"""Phase 2 Differentiable PINN PDE residual loss on decoded weather fields."""

from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F


def grad_x(f: torch.Tensor, dx: float) -> torch.Tensor:
    """2nd-order central finite difference in x on interior grid [..., 1:-1, 1:-1]."""
    return (f[..., 1:-1, 2:] - f[..., 1:-1, :-2]) / (2.0 * dx)


def grad_y(f: torch.Tensor, dy: float) -> torch.Tensor:
    """2nd-order central finite difference in y on interior grid [..., 1:-1, 1:-1]."""
    return (f[..., 2:, 1:-1] - f[..., :-2, 1:-1]) / (2.0 * dy)


def laplacian(f: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """2nd-order central finite difference Laplacian on interior grid [..., 1:-1, 1:-1]."""
    d2x = (f[..., 1:-1, 2:] - 2.0 * f[..., 1:-1, 1:-1] + f[..., 1:-1, :-2]) / (dx * dx)
    d2y = (f[..., 2:, 1:-1] - 2.0 * f[..., 1:-1, 1:-1] + f[..., :-2, 1:-1]) / (dy * dy)
    return d2x + d2y


def compute_pinn_loss(
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    z_s: torch.Tensor,
    s: torch.Tensor,
    delta_tau: torch.Tensor,
    dx: float = 0.1,
    nu: float = 0.01,
    time_weight_power: float = 2.0,
    dt_method: str = "jvp",
    eps: float = 1.0e-3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute flow-time weighted continuity and advection-diffusion PDE residuals.

    Args:
        decode_fn: Callable mapping delta_tau -> (x_hat, v_pred) where x_hat = D_frozen(z_1_hat / alpha).
        z_s: Noisy latent (B, C_z, H_z, W_z).
        s: Flow time (B,).
        delta_tau: Continuous physical lead time (B,).
    """
    if dt_method == "jvp":
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            tangent = torch.ones_like(delta_tau)
            with sdpa_kernel(SDPBackend.MATH):
                x_hat, dxdt = torch.func.jvp(decode_fn, (delta_tau,), (tangent,))
        except (NotImplementedError, RuntimeError):
            x_hat = decode_fn(delta_tau)
            x_plus = decode_fn(delta_tau + eps)
            x_minus = decode_fn(delta_tau - eps)
            dxdt = (x_plus - x_minus) / (2.0 * eps)
    else:
        x_hat = decode_fn(delta_tau)
        x_plus = decode_fn(delta_tau + eps)
        x_minus = decode_fn(delta_tau - eps)
        dxdt = (x_plus - x_minus) / (2.0 * eps)

    phi = x_hat[:, 0]
    u = x_hat[:, 1]
    v = x_hat[:, 2]
    dphi_dt = dxdt[:, 0, 1:-1, 1:-1]

    r_cont = grad_x(u, dx) + grad_y(v, dx)
    r_adv = (
        dphi_dt
        + u[:, 1:-1, 1:-1] * grad_x(phi, dx)
        + v[:, 1:-1, 1:-1] * grad_y(phi, dx)
        - nu * laplacian(phi, dx, dx)
    )

    weight = s.pow(time_weight_power)[:, None, None]
    loss_cont = torch.mean(weight * r_cont.pow(2))
    loss_adv = torch.mean(weight * r_adv.pow(2))
    loss_phys = loss_cont + loss_adv
    return loss_phys, {
        "loss_phys": float(loss_phys.detach()),
        "loss_cont": float(loss_cont.detach()),
        "loss_adv": float(loss_adv.detach()),
    }
