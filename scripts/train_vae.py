"""Stage 1: Train 2D Spatial WeatherVAE and calibrate latent scale_factor."""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import ERA5WeatherDataset, SyntheticWeatherDataset
from src.models import WeatherVAE, vae_loss
from src.utils.seed import get_device, load_config, set_seed


def build_frame_datasets(cfg: dict, dataset_override: str | None = None):
    ds_name = dataset_override or cfg["data"]["dataset"]
    if ds_name == "era5_cache":
        cache_dir = Path(cfg["era5"]["cache_dir"])
        train_ds = ERA5WeatherDataset(cache_dir / "train.pt", mode="frame")
        val_ds = ERA5WeatherDataset(cache_dir / "val.pt", mode="frame", stats=train_ds.get_stats())
        return train_ds, val_ds
    train_ds = SyntheticWeatherDataset(
        num_trajectories=cfg["data"]["num_train_trajectories"],
        grid_size=cfg["data"]["grid_size"],
        t_past=cfg["data"]["t_past"],
        past_dt=cfg["data"]["past_dt"],
        min_lead_time=cfg["data"]["min_lead_time"],
        max_lead_time=cfg["data"]["max_lead_time"],
        dx=cfg["data"]["dx"],
        nu=cfg["data"]["nu"],
        mode="frame",
        seed=cfg["seed"],
    )
    val_ds = SyntheticWeatherDataset(
        num_trajectories=cfg["data"]["num_val_trajectories"],
        grid_size=cfg["data"]["grid_size"],
        t_past=cfg["data"]["t_past"],
        past_dt=cfg["data"]["past_dt"],
        min_lead_time=cfg["data"]["min_lead_time"],
        max_lead_time=cfg["data"]["max_lead_time"],
        dx=cfg["data"]["dx"],
        nu=cfg["data"]["nu"],
        mode="frame",
        stats=train_ds.get_stats(),
        seed=cfg["seed"] + 100,
    )
    return train_ds, val_ds


@torch.no_grad()
def calibrate_scale_factor(vae: WeatherVAE, loader: DataLoader, device: torch.device) -> float:
    vae.eval()
    mus = []
    for batch in loader:
        x = batch.to(device)
        mu, _ = vae.encode(x)
        mus.append(mu.cpu())
    all_mu = torch.cat(mus, dim=0)
    scale = float(1.0 / all_mu.std().clamp(min=1e-6).item())
    vae.scale_factor.fill_(scale)
    return scale


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 WeatherVAE.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None, choices=["synthetic_pde", "era5_cache"])
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    train_ds, val_ds = build_frame_datasets(cfg, args.dataset)
    vae_cfg = cfg["vae"]
    epochs = args.epochs or int(vae_cfg["epochs"])

    train_loader = DataLoader(
        train_ds, batch_size=vae_cfg["batch_size"], shuffle=True, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=vae_cfg["batch_size"], shuffle=False)

    vae = WeatherVAE(
        in_channels=vae_cfg["in_channels"],
        latent_channels=vae_cfg["latent_channels"],
        base_channels=vae_cfg["base_channels"],
    ).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=vae_cfg["lr"], weight_decay=1e-4)

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(train_ds.get_stats(), ckpt_dir / "stats.pt")

    best_val_mse = float("inf")
    for epoch in range(1, epochs + 1):
        vae.train()
        train_mse = 0.0
        for batch in tqdm(train_loader, desc=f"VAE Epoch {epoch}/{epochs}", leave=False):
            x = batch.to(device)
            x_hat, mu, logvar = vae(x)
            loss, metrics = vae_loss(x_hat, x, mu, logvar, kl_beta=vae_cfg["kl_beta"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_mse += metrics["mse"] * x.shape[0]
        train_mse /= len(train_ds)

        vae.eval()
        val_mse = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch.to(device)
                x_hat, mu, logvar = vae(x)
                _, metrics = vae_loss(x_hat, x, mu, logvar, kl_beta=vae_cfg["kl_beta"])
                val_mse += metrics["mse"] * x.shape[0]
        val_mse /= len(val_ds)

        print(f"[Epoch {epoch:03d}/{epochs:03d}] train_mse={train_mse:.5f} val_mse={val_mse:.5f}", flush=True)
        torch.save(
            {"model_state": vae.state_dict(), "config": vae_cfg, "epoch": epoch},
            ckpt_dir / "vae_latest.pt",
        )
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {"model_state": vae.state_dict(), "config": vae_cfg, "epoch": epoch},
                ckpt_dir / "vae.pt",
            )

    # Load best checkpoint and calibrate scale_factor on training split
    best_ckpt = torch.load(ckpt_dir / "vae.pt", map_location=device, weights_only=True)
    vae.load_state_dict(best_ckpt["model_state"])
    scale = calibrate_scale_factor(vae, train_loader, device)
    torch.save(
        {"model_state": vae.state_dict(), "config": vae_cfg, "scale_factor": scale},
        ckpt_dir / "vae.pt",
    )
    print(f"Calibrated VAE scale_factor = {scale:.5f} | Saved {ckpt_dir / 'vae.pt'}")


if __name__ == "__main__":
    main()
