"""Euler and Heun 2nd-order ODE samplers over flow time s in [0, 1]."""

from typing import Optional

import torch

from src.models.dit import FlowDiT


class ODESampler:
    """Integrates dz/ds = v_theta(z, s; c_past, delta_tau) from s=0 to s=1."""

    @staticmethod
    @torch.no_grad()
    def sample_ensemble(
        model: FlowDiT,
        z_past: torch.Tensor,
        past_lags: torch.Tensor,
        delta_tau: torch.Tensor,
        num_members: int = 16,
        num_steps: int = 20,
        solver: str = "heun",
        z_0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return predicted clean scaled latents of shape (M, B, C_z, H_z, W_z)."""
        assert solver in ("euler", "heun"), f"Unsupported solver: {solver}"
        model.eval()
        bsz, _, c_z, h_z, w_z = z_past.shape
        device = z_past.device
        dtype = z_past.dtype

        c_past = model.encode_context(z_past, past_lags)
        # Tile context and delta_tau across M ensemble members
        c_past_rep = c_past.unsqueeze(0).expand(num_members, -1, -1, -1).reshape(
            num_members * bsz, c_past.shape[1], c_past.shape[2]
        )
        dt_rep = delta_tau.unsqueeze(0).expand(num_members, -1).reshape(num_members * bsz)

        if z_0 is None:
            z = torch.randn(num_members * bsz, c_z, h_z, w_z, device=device, dtype=dtype)
        else:
            if z_0.ndim == 4:
                z = z_0.unsqueeze(0).expand(num_members, -1, -1, -1, -1).reshape(
                    num_members * bsz, c_z, h_z, w_z
                )
            else:
                z = z_0.reshape(num_members * bsz, c_z, h_z, w_z)

        ds = 1.0 / float(num_steps)
        for k in range(num_steps):
            s_k = torch.full((num_members * bsz,), k * ds, device=device, dtype=dtype)
            v1 = model.forward_with_context(z, s_k, dt_rep, c_past_rep)
            if solver == "euler" or k == num_steps - 1:
                z = z + ds * v1
            else:
                s_next = torch.full((num_members * bsz,), (k + 1) * ds, device=device, dtype=dtype)
                z_pred = z + ds * v1
                v2 = model.forward_with_context(z_pred, s_next, dt_rep, c_past_rep)
                z = z + 0.5 * ds * (v1 + v2)

        return z.view(num_members, bsz, c_z, h_z, w_z)
