"""End-to-end evaluation across arbitrary real lead times delta_T."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_flow import build_forecast_datasets
from src.eval import (
    crps_ensemble,
    plot_forecast_comparison,
    radially_averaged_psd,
    rmse,
    spread_skill_ratio,
)
from src.flow import ODESampler
from src.models import DeterministicLatentDiT, FlowDiT, WeatherVAE
from src.utils.seed import get_device, load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FlowDiT vs Deterministic DiT.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--vae_ckpt", type=str, default="checkpoints/vae.pt")
    parser.add_argument("--flow_ckpt", type=str, default="checkpoints/flow_dit_ema.pt")
    parser.add_argument("--baseline_ckpt", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None, choices=["synthetic_pde", "era5_cache"])
    parser.add_argument("--lead_times", type=float, nargs="+", default=[0.5, 1.56793573, 3.0, 6.0, 12.0])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    _, val_ds = build_forecast_datasets(cfg, args.dataset)
    vae_cfg = cfg["vae"]
    dit_cfg = cfg["dit"]
    samp_cfg = cfg["sampling"]

    vae = WeatherVAE(
        in_channels=vae_cfg["in_channels"],
        latent_channels=vae_cfg["latent_channels"],
        base_channels=vae_cfg["base_channels"],
    ).to(device)
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location=device, weights_only=True)["model_state"])
    vae.freeze()

    flow_model = FlowDiT(**dit_cfg).to(device)
    flow_model.load_state_dict(
        torch.load(args.flow_ckpt, map_location=device, weights_only=True)["model_state"]
    )
    flow_model.eval()

    det_model = None
    if args.baseline_ckpt and Path(args.baseline_ckpt).exists():
        det_model = DeterministicLatentDiT(**dit_cfg).to(device)
        det_model.load_state_dict(
            torch.load(args.baseline_ckpt, map_location=device, weights_only=True)["model_state"]
        )
        det_model.eval()

    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    sample = val_ds[0]
    x_past = sample["x_past"].unsqueeze(0).to(device)
    past_lags = sample["past_lags"].unsqueeze(0).to(device)
    bsz, t_past = x_past.shape[:2]

    with torch.no_grad():
        z_past = vae.encode_scaled(x_past.view(bsz * t_past, *x_past.shape[2:])).view(
            bsz, t_past, dit_cfg["latent_channels"], dit_cfg["latent_size"], dit_cfg["latent_size"]
        )

    for dt in args.lead_times:
        dt_tensor = torch.tensor([dt], device=device, dtype=torch.float32)
        with torch.no_grad():
            z_ens = ODESampler.sample_ensemble(
                flow_model,
                z_past,
                past_lags,
                dt_tensor,
                num_members=samp_cfg["ensemble_size"],
                num_steps=samp_cfg["num_steps"],
                solver=samp_cfg["solver"],
            )
            m, b, c_z, h_z, w_z = z_ens.shape
            x_ens = vae.decode_scaled(z_ens.view(m * b, c_z, h_z, w_z)).view(
                m, b, vae_cfg["in_channels"], cfg["data"]["grid_size"], cfg["data"]["grid_size"]
            )
            det_x = None
            if det_model is not None:
                det_z = det_model(z_past, past_lags, dt_tensor)
                det_x = vae.decode_scaled(det_z)

        # Compare against a validation target frame if SyntheticWeatherDataset
        if hasattr(val_ds, "_interp_frame"):
            t0 = (cfg["data"]["t_past"] - 1) * cfg["data"]["past_dt"]
            x_gt = val_ds._interp_frame(0, t0 + dt).unsqueeze(0).to(device)
        else:
            x_gt = sample["x_target"].unsqueeze(0).to(device)

        m_dict = {
            "flow_rmse": rmse(x_ens, x_gt),
            "flow_crps": crps_ensemble(x_ens, x_gt),
            "spread_skill_ratio": spread_skill_ratio(x_ens, x_gt),
        }
        if det_x is not None:
            m_dict["det_rmse"] = rmse(det_x, x_gt)

        _, psd_flow = radially_averaged_psd(x_ens[0, 0, 0])
        m_dict["high_k_power"] = float(psd_flow[-4:].mean())
        report[f"dt_{dt}"] = m_dict

        plot_forecast_comparison(
            x_target=x_gt[0],
            flow_ensemble=x_ens[:, 0],
            det_pred=det_x[0] if det_x is not None else None,
            lead_time=dt,
            channel_idx=0,
            save_path=out_dir / f"forecast_dt_{dt:.4f}.png",
        )
        print(f"Lead ΔT={dt:.4f}: {m_dict}")

    with open(out_dir / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved evaluation report and plots to {out_dir}")


if __name__ == "__main__":
    main()
