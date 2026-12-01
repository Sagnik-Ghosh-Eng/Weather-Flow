"""Stream a 64x64 India crop from WeatherBench 2 ERA5 Zarr and save normalized cache."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.seed import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache WeatherBench 2 ERA5 India 64x64 slice.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--max_train_frames", type=int, default=1460, help="Max 6h train frames (~1 year)")
    parser.add_argument("--max_val_frames", type=int, default=360, help="Max 6h val frames (~3 months)")
    args = parser.parse_args()

    import xarray as xr

    cfg = load_config(args.config)
    era5_cfg = cfg["era5"]
    grid_size = int(cfg["data"]["grid_size"])
    cache_dir = Path(era5_cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Opening public WeatherBench 2 Zarr store: {era5_cfg['zarr_url']}")
    ds = xr.open_zarr(era5_cfg["zarr_url"], storage_options={"token": era5_cfg["token"]}, consolidated=True)

    lats = ds["latitude"].values
    lat_min, lat_max = float(era5_cfg["lat_min"]), float(era5_cfg["lat_max"])
    lon_min, lon_max = float(era5_cfg["lon_min"]), float(era5_cfg["lon_max"])
    lat_slice = slice(lat_max, lat_min) if lats[0] > lats[-1] else slice(lat_min, lat_max)
    lon_slice = slice(lon_min, lon_max)

    variables = list(era5_cfg["variables"])
    ds_india = ds[variables].sel(latitude=lat_slice, longitude=lon_slice)

    def _load_split(start_date: str, end_date: str, max_frames: int) -> torch.Tensor:
        sub = ds_india.sel(time=slice(start_date, end_date)).isel(time=slice(0, max_frames))
        print(f"Streaming {len(sub.time)} frames ({start_date} -> {end_date})...", flush=True)
        arrays = []
        for v in variables:
            print(f"  Fetching {v}...", flush=True)
            arr = sub[v].values.astype(np.float32)
            arrays.append(arr)
        tensor = torch.from_numpy(np.stack(arrays, axis=1))  # (T, 4, H, W)
        # Ensure south-to-north orientation if latitude was descending
        if lats[0] > lats[-1]:
            tensor = torch.flip(tensor, dims=[-2])
        if tensor.shape[-2:] != (grid_size, grid_size):
            tensor = F.interpolate(
                tensor, size=(grid_size, grid_size), mode="bilinear", align_corners=False
            )
        return tensor

    train_raw = _load_split(era5_cfg["train_start"], era5_cfg["train_end"], args.max_train_frames)
    val_raw = _load_split(era5_cfg["val_start"], era5_cfg["val_end"], args.max_val_frames)

    mean = train_raw.mean(dim=(0, 2, 3))
    std = train_raw.std(dim=(0, 2, 3)).clamp(min=1e-6)
    stats = {
        "mean": mean,
        "std": std,
        "variables": variables,
        "lat_bounds": (lat_min, lat_max),
        "lon_bounds": (lon_min, lon_max),
        "time_step_hours": float(era5_cfg["time_step_hours"]),
    }

    train_norm = (train_raw - mean[None, :, None, None]) / std[None, :, None, None]
    val_norm = (val_raw - mean[None, :, None, None]) / std[None, :, None, None]

    torch.save(
        {"data": train_norm, "stats": stats, "time_step_hours": float(era5_cfg["time_step_hours"])},
        cache_dir / "train.pt",
    )
    torch.save(
        {"data": val_norm, "stats": stats, "time_step_hours": float(era5_cfg["time_step_hours"])},
        cache_dir / "val.pt",
    )
    torch.save(stats, cache_dir / "stats.pt")
    torch.save(stats, ckpt_dir / "stats.pt")
    print(f"Saved ERA5 India cache to {cache_dir} and stats.pt to {ckpt_dir}.")
    print(f"Train shape: {tuple(train_norm.shape)}, Val shape: {tuple(val_norm.shape)}")
    print(f"Channel means: {mean.tolist()}")
    print(f"Channel stds:  {std.tolist()}")


if __name__ == "__main__":
    main()
