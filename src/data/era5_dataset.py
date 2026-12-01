"""PyTorch Dataset for regional ERA5 NetCDF/Zarr or cached .pt weather crops."""

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


DEFAULT_ERA5_VARS = (
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
)


class ERA5WeatherDataset(Dataset):
    """Regional 64x64 ERA5 dataset matching SyntheticWeatherDataset's exact dictionary contract."""

    def __init__(
        self,
        data_path: str | Path,
        t_past: int = 4,
        time_step_hours: float = 6.0,
        min_lead_time: float = 6.0,
        max_lead_time: float = 48.0,
        mode: str = "forecast",
        stats: Optional[Dict[str, torch.Tensor]] = None,
        variables: Sequence[str] = DEFAULT_ERA5_VARS,
        lat_bounds: tuple[float, float] = (6.0, 38.0),
        lon_bounds: tuple[float, float] = (68.0, 100.0),
        grid_size: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert mode in ("frame", "forecast"), f"Unsupported mode: {mode}"
        self.mode = mode
        self.t_past = t_past
        self.time_step_hours = float(time_step_hours)
        self.min_lead_time = float(min_lead_time)
        self.max_lead_time = float(max_lead_time)
        self.rng = np.random.default_rng(seed)

        path = Path(data_path)
        if path.suffix == ".pt":
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(payload, dict):
                self.data = payload["data"].float()
                self.time_step_hours = float(payload.get("time_step_hours", time_step_hours))
                file_stats = payload.get("stats")
            else:
                self.data = payload.float()
                file_stats = None
        else:
            self.data = self._load_from_xarray(path, variables, lat_bounds, lon_bounds, grid_size)
            file_stats = None

        # Ensure normalization if raw data was loaded without stats
        if stats is not None:
            self.stats = {
                "mean": stats["mean"].clone().float(),
                "std": stats["std"].clone().float(),
            }
            if file_stats is None:
                self.data = (self.data - self.stats["mean"][None, :, None, None]) / self.stats["std"][
                    None, :, None, None
                ]
        elif file_stats is not None:
            self.stats = file_stats
        else:
            mean = self.data.mean(dim=(0, 2, 3))
            std = self.data.std(dim=(0, 2, 3)).clamp(min=1e-6)
            self.stats = {"mean": mean, "std": std}
            self.data = (self.data - mean[None, :, None, None]) / std[None, :, None, None]

        self.num_frames = self.data.shape[0]
        self.max_lead_steps = int(np.ceil(self.max_lead_time / self.time_step_hours))
        self.valid_start = self.t_past - 1
        self.valid_end = self.num_frames - self.max_lead_steps - 1
        if self.mode == "forecast" and self.valid_end <= self.valid_start:
            raise ValueError(
                f"Not enough ERA5 frames ({self.num_frames}) for t_past={self.t_past} "
                f"and max_lead_time={self.max_lead_time}h."
            )

    @staticmethod
    def _load_from_xarray(
        path: Path,
        variables: Sequence[str],
        lat_bounds: tuple[float, float],
        lon_bounds: tuple[float, float],
        grid_size: int,
    ) -> torch.Tensor:
        import xarray as xr

        ds = xr.open_zarr(str(path)) if path.suffix == ".zarr" else xr.open_dataset(str(path))
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        lats = ds[lat_name].values
        lat_slice = (
            slice(lat_bounds[1], lat_bounds[0])
            if lats[0] > lats[-1]
            else slice(lat_bounds[0], lat_bounds[1])
        )
        lon_slice = slice(lon_bounds[0], lon_bounds[1])
        ds_crop = ds.sel({lat_name: lat_slice, lon_name: lon_slice})

        arrays = [ds_crop[var].values.astype(np.float32) for var in variables]
        tensor = torch.from_numpy(np.stack(arrays, axis=1))  # (T, 4, H, W)
        if tensor.shape[-2:] != (grid_size, grid_size):
            tensor = F.interpolate(tensor, size=(grid_size, grid_size), mode="bilinear", align_corners=False)
        return tensor

    def get_stats(self) -> Dict[str, torch.Tensor]:
        return self.stats

    def __len__(self) -> int:
        if self.mode == "frame":
            return self.num_frames
        return max(1, self.valid_end - self.valid_start)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor] | torch.Tensor:
        if self.mode == "frame":
            return self.data[idx]

        t0_idx = self.valid_start + (idx % (self.valid_end - self.valid_start))
        past_indices = list(range(t0_idx - self.t_past + 1, t0_idx + 1))
        x_past = self.data[past_indices]  # (T_past, 4, H, W)
        past_lags = torch.tensor(
            [-((self.t_past - 1 - i) * self.time_step_hours) for i in range(self.t_past)],
            dtype=torch.float32,
        )

        delta_tau = float(self.rng.uniform(self.min_lead_time, self.max_lead_time))
        step_offset = delta_tau / self.time_step_hours
        idx0 = t0_idx + int(np.floor(step_offset))
        idx1 = min(idx0 + 1, self.num_frames - 1)
        alpha = float(step_offset - np.floor(step_offset))
        x_target = (1.0 - alpha) * self.data[idx0] + alpha * self.data[idx1]

        return {
            "x_past": x_past,
            "past_lags": past_lags,
            "delta_tau": torch.tensor(delta_tau, dtype=torch.float32),
            "x_target": x_target,
        }
