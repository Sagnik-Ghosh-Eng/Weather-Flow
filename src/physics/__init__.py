"""Physics-Informed Neural Network (PINN) PDE residual helpers."""

from src.physics.pinn_loss import compute_pinn_loss, grad_x, grad_y, laplacian

__all__ = ["compute_pinn_loss", "grad_x", "grad_y", "laplacian"]
