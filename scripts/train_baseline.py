"""Train Deterministic L2-regression DiT baseline for thesis comparison."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_flow import build_forecast_datasets
from src.models import DeterministicLatentDiT, WeatherVAE
from src.utils.seed import get_device, load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Deterministic L2 DiT Baseline.")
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

    train_loader = DataLoader(train_ds, batch_size=tr_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=tr_cfg["batch_size"], shuffle=False)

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
    model = DeterministicLatentDiT(**dit_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr_cfg["lr"], weight_decay=tr_cfg["weight_decay"]
    )

    ckpt_dir = Path(tr_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"DetDiT Epoch {epoch}/{epochs}", leave=False):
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

            z_pred = model(z_past, past_lags, delta_tau)
            loss = F.mse_loss(z_pred, z_1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg["grad_clip"])
            optimizer.step()
            train_loss += float(loss.detach()) * x_target.shape[0]
        train_loss /= len(train_ds)

        model.eval()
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
                z_pred = model(z_past, past_lags, delta_tau)
                val_loss += float(F.mse_loss(z_pred, z_1)) * x_target.shape[0]
        val_loss /= len(val_ds)

        print(f"[Epoch {epoch:03d}/{epochs:03d}] train_l2={train_loss:.5f} val_l2={val_loss:.5f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "config": dit_cfg}, ckpt_dir / "det_dit.pt")

    print(f"Baseline training complete. Best val_l2={best_val_loss:.5f}")


if __name__ == "__main__":
    main()
