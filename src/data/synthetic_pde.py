"""Continuous-time 2D advection-diffusion + vortex PDE weather dataset."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _periodic_grad_x(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1)) / (2.0 * dx)


def _periodic_grad_y(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=-2) - np.roll(f, 1, axis=-2)) / (2.0 * dx)


def _periodic_laplacian(f: np.ndarray, dx: float) -> np.ndarray:
    return (
        np.roll(f, -1, axis=-1)
        + np.roll(f, 1, axis=-1)
        + np.roll(f, -1, axis=-2)
        + np.roll(f, 1, axis=-2)
        - 4.0 * f
    ) / (dx * dx)


def simulate_pde_trajectories(
    num_trajectories: int,
    grid_size: int = 64,
    total_time: float = 16.0,
    dt_sim: float = 0.05,
    dx: float = 0.1,
    nu: float = 0.01,
    seed: int = 42,
    stochastic_forcing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate a batch of 2D incompressible vortex/shear advection-diffusion trajectories.

    Channels: [temperature (phi), u_wind, v_wind, pressure (p)].
    Returns:
        trajectories: float32 array of shape (N, T_steps, 4, H, W)
        times: float32 array of shape (T_steps,)
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_time / dt_sim)) + 1
    times = np.linspace(0.0, total_time, n_steps, dtype=np.float32)

    coords = np.linspace(0.0, 2.0 * np.pi, grid_size, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    # Initialize streamfunction psi -> incompressible (u, v) = (-dpsi/dy, dpsi/dx)
    psi = np.zeros((num_trajectories, grid_size, grid_size), dtype=np.float32)
    phi = np.zeros((num_trajectories, grid_size, grid_size), dtype=np.float32)

    for k in range(1, 4):
        amp_psi = rng.normal(0.0, 0.35 / k, size=(num_trajectories, 1, 1)).astype(np.float32)
        phase_x = rng.uniform(0.0, 2.0 * np.pi, size=(num_trajectories, 1, 1)).astype(np.float32)
        phase_y = rng.uniform(0.0, 2.0 * np.pi, size=(num_trajectories, 1, 1)).astype(np.float32)
        psi += amp_psi * np.sin(k * xx[None] + phase_x) * np.cos(k * yy[None] + phase_y)

        amp_phi = rng.normal(0.0, 0.5 / k, size=(num_trajectories, 1, 1)).astype(np.float32)
        p_x = rng.uniform(0.0, 2.0 * np.pi, size=(num_trajectories, 1, 1)).astype(np.float32)
        p_y = rng.uniform(0.0, 2.0 * np.pi, size=(num_trajectories, 1, 1)).astype(np.float32)
        phi += amp_phi * np.cos(k * xx[None] + p_x) * np.sin(k * yy[None] + p_y)

    # Pre-build smooth large-scale stochastic forcing modes for branching futures
    fx_mode = np.sin(xx[None] + rng.uniform(0, 2 * np.pi, (num_trajectories, 1, 1))).astype(np.float32)
    fy_mode = np.cos(yy[None] + rng.uniform(0, 2 * np.pi, (num_trajectories, 1, 1))).astype(np.float32)

    trajectories = np.zeros((num_trajectories, n_steps, 4, grid_size, grid_size), dtype=np.float32)

    u = -_periodic_grad_y(psi, dx)
    v = _periodic_grad_x(psi, dx)
    # Diagnostic pressure proxy from streamfunction & temperature
    p = -0.5 * (u * u + v * v) + 0.3 * phi

    for step in range(n_steps):
        trajectories[:, step, 0] = phi
        trajectories[:, step, 1] = u
        trajectories[:, step, 2] = v
        trajectories[:, step, 3] = p

        if step == n_steps - 1:
            break

        # RK2 / Heun step for phi and psi
        def rhs(phi_cur: np.ndarray, psi_cur: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            u_cur = -_periodic_grad_y(psi_cur, dx)
            v_cur = _periodic_grad_x(psi_cur, dx)
            dphi = (
                -u_cur * _periodic_grad_x(phi_cur, dx)
                - v_cur * _periodic_grad_y(phi_cur, dx)
                + nu * _periodic_laplacian(phi_cur, dx)
            )
            dpsi = (
                -u_cur * _periodic_grad_x(psi_cur, dx)
                - v_cur * _periodic_grad_y(psi_cur, dx)
                + 0.5 * nu * _periodic_laplacian(psi_cur, dx)
            )
            return dphi, dpsi

        dphi1, dpsi1 = rhs(phi, psi)
        phi_mid = phi + dt_sim * dphi1
        psi_mid = psi + dt_sim * dpsi1
        dphi2, dpsi2 = rhs(phi_mid, psi_mid)

        phi = phi + 0.5 * dt_sim * (dphi1 + dphi2)
        psi = psi + 0.5 * dt_sim * (dpsi1 + dpsi2)

        if stochastic_forcing and times[step] >= 3.0:
            # Smooth stochastic regime perturbation creating multimodal branching
            noise_scale = 0.015 * np.sqrt(dt_sim)
            bif = rng.normal(0.0, noise_scale, size=(num_trajectories, 1, 1)).astype(np.float32)
            psi = psi + bif * fx_mode * fy_mode

        u = -_periodic_grad_y(psi, dx)
        v = _periodic_grad_x(psi, dx)
        p = -0.5 * (u * u + v * v) + 0.3 * phi

    return trajectories, times


class SyntheticWeatherDataset(Dataset):
    """PyTorch Dataset for continuous-time 2D synthetic PDE weather forecasting."""

    def __init__(
        self,
        num_trajectories: int = 128,
        grid_size: int = 64,
        t_past: int = 4,
        past_dt: float = 1.0,
        min_lead_time: float = 0.25,
        max_lead_time: float = 12.0,
        dt_sim: float = 0.05,
        dx: float = 0.1,
        nu: float = 0.01,
        mode: str = "forecast",
        stats: Optional[Dict[str, torch.Tensor]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert mode in ("frame", "forecast"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.t_past = t_past
        self.past_dt = past_dt
        self.min_lead_time = min_lead_time
        self.max_lead_time = max_lead_time
        self.dt_sim = dt_sim

        past_span = (t_past - 1) * past_dt
        total_time = past_span + max_lead_time + 1.0

        trajs, times = simulate_pde_trajectories(
            num_trajectories=num_trajectories,
            grid_size=grid_size,
            total_time=total_time,
            dt_sim=dt_sim,
            dx=dx,
            nu=nu,
            seed=seed,
        )
        self.times = times
        data = torch.from_numpy(trajs)  # (N, T_steps, 4, H, W)

        if stats is None:
            mean = data.mean(dim=(0, 1, 3, 4))
            std = data.std(dim=(0, 1, 3, 4)).clamp(min=1e-6)
            self.stats = {"mean": mean, "std": std}
        else:
            self.stats = {
                "mean": stats["mean"].clone().float(),
                "std": stats["std"].clone().float(),
            }

        self.data = (data - self.stats["mean"][None, None, :, None, None]) / self.stats["std"][
            None, None, :, None, None
        ]
        self.num_trajectories, self.num_steps = self.data.shape[:2]
        self.past_span_steps = int(round(past_span / dt_sim))
        self.past_stride_steps = max(1, int(round(past_dt / dt_sim)))
        self.rng = np.random.default_rng(seed + 999)

    def get_stats(self) -> Dict[str, torch.Tensor]:
        return self.stats

    def __len__(self) -> int:
        if self.mode == "frame":
            return self.num_trajectories * self.num_steps
        return self.num_trajectories * 16

    def _interp_frame(self, traj_idx: int, target_time: float) -> torch.Tensor:
        """Linearly interpolate a continuous-time frame from fine simulation substeps."""
        pos = target_time / self.dt_sim
        idx0 = int(np.floor(pos))
        idx0 = max(0, min(idx0, self.num_steps - 2))
        idx1 = idx0 + 1
        alpha = float(pos - idx0)
        return (1.0 - alpha) * self.data[traj_idx, idx0] + alpha * self.data[traj_idx, idx1]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor] | torch.Tensor:
        if self.mode == "frame":
            traj_idx = idx // self.num_steps
            step_idx = idx % self.num_steps
            return self.data[traj_idx, step_idx]

        traj_idx = idx % self.num_trajectories
        # Anchor t_0 at the end of the past window
        t0 = (self.t_past - 1) * self.past_dt
        past_lags = torch.tensor(
            [-((self.t_past - 1 - i) * self.past_dt) for i in range(self.t_past)],
            dtype=torch.float32,
        )
        past_indices = [i * self.past_stride_steps for i in range(self.t_past)]
        x_past = self.data[traj_idx, past_indices]  # (T_past, 4, H, W)

        delta_tau = float(self.rng.uniform(self.min_lead_time, self.max_lead_time))
        x_target = self._interp_frame(traj_idx, t0 + delta_tau)

        return {
            "x_past": x_past,
            "past_lags": past_lags,
            "delta_tau": torch.tensor(delta_tau, dtype=torch.float32),
            "x_target": x_target,
        }
