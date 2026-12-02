"""Stage 2: Train Latent Conditional Flow-Matching Diffusion Transformer (FlowDiT)."""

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
from src.flow import OptimalTransportFlow
from src.models import FlowDiT, WeatherVAE
from src.physics import compute_pinn_loss
from src.utils.ema import EMA
from src.utils.seed import get_device, load_config, set_seed


def build_forecast_datasets(cfg: dict, dataset_override: str | None = None):
    ds_name = dataset_override or cfg["data"]["dataset"]
    if ds_name == "era5_cache":
        cache_dir = Path(cfg["era5"]["cache_dir"])
        train_ds = ERA5WeatherDataset(
            cache_dir / "train.pt",
            t_past=cfg["data"]["t_past"],
            time_step_hours=cfg["era5"]["time_step_hours"],
            min_lead_time=cfg["era5"]["min_lead_time"],
            max_lead_time=cfg["era5"]["max_lead_time"],
            mode="forecast",
            seed=cfg["seed"],
        )
        val_ds = ERA5WeatherDataset(
            cache_dir / "val.pt",
            t_past=cfg["data"]["t_past"],
            time_step_hours=cfg["era5"]["time_step_hours"],
            min_lead_time=cfg["era5"]["min_lead_time"],
            max_lead_time=cfg["era5"]["max_lead_time"],
            mode="forecast",
            stats=train_ds.get_stats(),
            seed=cfg["seed"] + 100,
        )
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
        mode="forecast",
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
        mode="forecast",
        stats=train_ds.get_stats(),
        seed=cfg["seed"] + 100,
    )
    return train_ds, val_ds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 FlowDiT.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--vae_ckpt", type=str, default="checkpoints/vae.pt")
    parser.add_argument("--dataset", type=str, default=None, choices=["synthetic_pde", "era5_cache"])
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    train_ds, val_ds = build_forecast_datasets(cfg, args.dataset)
    tr_cfg = cfg["training"]
    epochs = args.epochs or int(tr_cfg["epochs"])

    train_loader = DataLoader(train_ds, batch_size=tr_cfg["batch_size"], shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=tr_cfg["batch_size"], shuffle=False)

    # Load and freeze Stage 1 VAE
    vae_cfg = cfg["vae"]
    vae = WeatherVAE(
        in_channels=vae_cfg["in_channels"],
        latent_channels=vae_cfg["latent_channels"],
        base_channels=vae_cfg["base_channels"],
    ).to(device)
    vae_ckpt = torch.load(args.vae_ckpt, map_location=device, weights_only=True)
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.freeze()

    dit_cfg = cfg["dit"]
    model = FlowDiT(**dit_cfg).to(device)
    ema = EMA(model, decay=tr_cfg["ema_decay"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"]
    )
    use_amp = bool(tr_cfg["use_amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(tr_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    phys_cfg = cfg["physics"]

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"FlowDiT Epoch {epoch}/{epochs}", leave=False):
            x_past = batch["x_past"].to(device)
            past_lags = batch["past_lags"].to(device)
            delta_tau = batch["delta_tau"].to(device)
            x_target = batch["x_target"].to(device)

            with torch.no_grad():
                bsz, t_past = x_past.shape[:2]
                z_past = vae.encode_scaled(x_past.view(bsz * t_past, *x_past.shape[2:])).view(
                    bsz, t_past, dit_cfg["latent_channels"], dit_cfg["latent_size"], dit_cfg["latent_size"]
                )
                z_1 = vae.encode_scaled(x_target)

            _, z_s, s, v_target = OptimalTransportFlow.sample_interpolant(z_1)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                if phys_cfg["enabled"]:
                    delta_tau = delta_tau.detach().requires_grad_(True)
                v_pred = model(z_s, s, delta_tau, z_past, past_lags)
                loss = OptimalTransportFlow.compute_loss(v_pred, v_target)

                if phys_cfg["enabled"]:
                    def _decode_from_dt(dt_tensor: torch.Tensor) -> torch.Tensor:
                        vp = model(z_s, s, dt_tensor, z_past, past_lags)
                        z1_hat = OptimalTransportFlow.predict_clean_latent(z_s, s, vp)
                        return vae.decode_scaled(z1_hat)

                    loss_phys, _ = compute_pinn_loss(
                        decode_fn=_decode_from_dt,
                        z_s=z_s,
                        s=s,
                        delta_tau=delta_tau,
                        dx=phys_cfg["dx"],
                        nu=phys_cfg["nu"],
                        time_weight_power=phys_cfg["time_weight_power"],
                        dt_method=phys_cfg.get("dt_method", "jvp"),
                    )
                    loss = loss + phys_cfg["lambda_phys"] * loss_phys

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            train_loss += float(loss.detach()) * x_target.shape[0]
        train_loss /= len(train_ds)

        ema.shadow.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x_past = batch["x_past"].to(device)
                past_lags = batch["past_lags"].to(device)
                delta_tau = batch["delta_tau"].to(device)
                x_target = batch["x_target"].to(device)
                bsz, t_past = x_past.shape[:2]
                z_past = vae.encode_scaled(x_past.view(bsz * t_past, *x_past.shape[2:])).view(
                    bsz, t_past, dit_cfg["latent_channels"], dit_cfg["latent_size"], dit_cfg["latent_size"]
                )
                z_1 = vae.encode_scaled(x_target)
                _, z_s, s, v_target = OptimalTransportFlow.sample_interpolant(z_1)
                v_pred = ema.shadow(z_s, s, delta_tau, z_past, past_lags)
                val_loss += float(OptimalTransportFlow.compute_loss(v_pred, v_target)) * x_target.shape[0]
        val_loss /= len(val_ds)

        print(f"[Epoch {epoch:03d}/{epochs:03d}] train_fm={train_loss:.5f} val_fm={val_loss:.5f}", flush=True)
        torch.save(
            {"model_state": model.state_dict(), "config": dit_cfg, "epoch": epoch},
            ckpt_dir / "flow_dit_latest.pt",
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_state": model.state_dict(), "config": dit_cfg, "epoch": epoch},
                ckpt_dir / "flow_dit.pt",
            )
            torch.save(
                {"model_state": ema.state_dict(), "config": dit_cfg, "epoch": epoch},
                ckpt_dir / "flow_dit_ema.pt",
            )

    print(f"Training complete. Best val_fm={best_val_loss:.5f} | Saved checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
