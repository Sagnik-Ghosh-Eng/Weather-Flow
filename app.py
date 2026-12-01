"""Beginner-friendly Gradio Web UI for LatentFlowDiT-Weather."""

from pathlib import Path
from typing import Tuple

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import ERA5WeatherDataset, SyntheticWeatherDataset
from src.flow import ODESampler
from src.models import FlowDiT, WeatherVAE
from src.utils.seed import get_device, load_config


CHANNEL_LABELS = [
    ("2m Temperature (°C)", "RdBu_r"),
    ("10m U-Wind (m/s)", "coolwarm"),
    ("10m V-Wind (m/s)", "coolwarm"),
    ("MSL Pressure (hPa)", "viridis"),
]


class WeatherForecasterApp:
    """Loads checkpoints and serves continuous-time ensemble weather maps."""

    def __init__(self, config_path: str = "configs/default.yaml") -> None:
        self.cfg = load_config(config_path)
        self.device = get_device(self.cfg["device"])
        ckpt_dir = Path(self.cfg["training"]["checkpoint_dir"])

        vae_cfg = self.cfg["vae"]
        dit_cfg = self.cfg["dit"]

        self.vae = WeatherVAE(
            in_channels=vae_cfg["in_channels"],
            latent_channels=vae_cfg["latent_channels"],
            base_channels=vae_cfg["base_channels"],
        ).to(self.device)
        self.flow_model = FlowDiT(**dit_cfg).to(self.device)

        vae_path = ckpt_dir / "vae.pt"
        ema_path = ckpt_dir / "flow_dit_ema.pt"
        raw_path = ckpt_dir / "flow_dit.pt"
        flow_path = ema_path if ema_path.exists() else raw_path
        stats_path = ckpt_dir / "stats.pt"

        self.checkpoints_loaded = False
        if vae_path.exists() and flow_path.exists():
            self.vae.load_state_dict(
                torch.load(vae_path, map_location=self.device, weights_only=True)["model_state"]
            )
            self.flow_model.load_state_dict(
                torch.load(flow_path, map_location=self.device, weights_only=True)["model_state"]
            )
            self.checkpoints_loaded = True
            self.status_msg = f"Loaded trained checkpoints from `{ckpt_dir}` on `{self.device}`."
        else:
            self.status_msg = (
                "Demo Mode (checkpoints not found in `checkpoints/`). "
                "Train on Google Colab using `run_on_colab.ipynb` and place "
                "`vae.pt`, `flow_dit.pt` (or `flow_dit_ema.pt`), and `stats.pt` in `checkpoints/`."
            )

        self.vae.freeze()
        self.flow_model.eval()

        # Load normalization stats if available
        if stats_path.exists():
            self.stats = torch.load(stats_path, map_location="cpu", weights_only=True)
        else:
            self.stats = None

        # Load initial condition window (prefer cached ERA5 India val split if present)
        val_era5 = Path(self.cfg["era5"]["cache_dir"]) / "val.pt"
        if val_era5.exists():
            ds = ERA5WeatherDataset(
                val_era5,
                t_past=self.cfg["data"]["t_past"],
                time_step_hours=self.cfg["era5"]["time_step_hours"],
                min_lead_time=self.cfg["era5"]["min_lead_time"],
                max_lead_time=self.cfg["era5"]["max_lead_time"],
                mode="forecast",
            )
            sample = ds[0]
            self.data_source = "ERA5 India Validation Crop (64×64)"
        else:
            ds = SyntheticWeatherDataset(num_trajectories=4, mode="forecast", seed=42)
            sample = ds[0]
            self.data_source = "Synthetic 2D PDE Sample (64×64)"

        self.x_past = sample["x_past"].unsqueeze(0).to(self.device)
        self.past_lags = sample["past_lags"].unsqueeze(0).to(self.device)
        with torch.no_grad():
            bsz, t_past = self.x_past.shape[:2]
            self.z_past = self.vae.encode_scaled(
                self.x_past.view(bsz * t_past, *self.x_past.shape[2:])
            ).view(
                bsz,
                t_past,
                dit_cfg["latent_channels"],
                dit_cfg["latent_size"],
                dit_cfg["latent_size"],
            )

    def _to_physical(self, tensor: torch.Tensor, channel_idx: int) -> np.ndarray:
        arr = tensor.detach().cpu().numpy()
        if self.stats is not None and "mean" in self.stats and "std" in self.stats:
            mean = float(self.stats["mean"][channel_idx].item())
            std = float(self.stats["std"][channel_idx].item())
            arr = arr * std + mean
            if channel_idx == 0 and mean > 150.0:  # Kelvin -> Celsius
                arr = arr - 273.15
            elif channel_idx == 3 and mean > 10000.0:  # Pa -> hPa
                arr = arr / 100.0
        return arr

    @torch.no_grad()
    def predict(
        self, delta_t: float, ensemble_count: int, num_steps: int, var_name: str, seed: int
    ) -> Tuple[plt.Figure, str]:
        channel_idx = [lbl for lbl, _ in CHANNEL_LABELS].index(var_name)
        cmap = CHANNEL_LABELS[channel_idx][1]

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        dit_cfg = self.cfg["dit"]
        z_0 = torch.randn(
            int(ensemble_count),
            1,
            dit_cfg["latent_channels"],
            dit_cfg["latent_size"],
            dit_cfg["latent_size"],
            device=self.device,
            generator=gen,
        )
        dt_tensor = torch.tensor([float(delta_t)], device=self.device, dtype=torch.float32)

        z_ens = ODESampler.sample_ensemble(
            self.flow_model,
            self.z_past,
            self.past_lags,
            dt_tensor,
            num_members=int(ensemble_count),
            num_steps=int(num_steps),
            solver=self.cfg["sampling"]["solver"],
            z_0=z_0,
        )
        m, b, c_z, h_z, w_z = z_ens.shape
        x_ens = self.vae.decode_scaled(z_ens.view(m * b, c_z, h_z, w_z)).view(
            m, b, self.cfg["vae"]["in_channels"], self.cfg["data"]["grid_size"], self.cfg["data"]["grid_size"]
        )

        # Convert selected channel to physical units if stats.pt is available
        ens_ch = self._to_physical(x_ens[:, 0, channel_idx], channel_idx)
        m0 = ens_ch[0]
        ens_mean = ens_ch.mean(axis=0)
        ens_std = ens_ch.std(axis=0) if ensemble_count > 1 else np.zeros_like(ens_mean)

        vmin = float(min(m0.min(), ens_mean.min()))
        vmax = float(max(m0.max(), ens_mean.max()))

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=130)
        im0 = axes[0].imshow(m0, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes[0].set_title(f"Ensemble Member #1\n(ΔT = {delta_t:.2f} h)")
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(ens_mean, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes[1].set_title(f"Ensemble Mean (M={int(ensemble_count)})")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(ens_std, origin="lower", cmap="magma")
        axes[2].set_title("Ensemble Uncertainty (Std)")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.set_xlabel("Longitude (68°E – 100°E)")
            ax.set_ylabel("Latitude (6°N – 38°N)")

        fig.suptitle(f"India 64×64 Forecast — {var_name}", fontsize=13, fontweight="bold")
        fig.tight_layout()

        summary = (
            f"**Source:** {self.data_source} | **Lead Time ΔT:** {delta_t:.2f} hours | "
            f"**Mean:** {ens_mean.mean():.2f} | **Min / Max:** {ens_mean.min():.2f} / {ens_mean.max():.2f} | "
            f"**Avg Spread:** {ens_std.mean():.3f}"
        )
        return fig, summary


def build_ui() -> gr.Blocks:
    app = WeatherForecasterApp()
    with gr.Blocks(title="LatentFlowDiT-Weather (India)") as demo:
        gr.Markdown("# 🌦️ LatentFlowDiT-Weather — Interactive India Forecast")
        gr.Markdown(f"**Status:** {app.status_msg}")

        with gr.Row():
            with gr.Column(scale=1):
                delta_t = gr.Slider(
                    minimum=0.5, maximum=48.0, value=6.0, step=0.25, label="Future Lead Time ΔT (hours)"
                )
                ensemble_count = gr.Slider(
                    minimum=1, maximum=16, value=6, step=1, label="Ensemble Count (M)"
                )
                num_steps = gr.Slider(
                    minimum=5, maximum=40, value=20, step=5, label="Heun ODE Steps (K)"
                )
                var_name = gr.Dropdown(
                    choices=[lbl for lbl, _ in CHANNEL_LABELS],
                    value=CHANNEL_LABELS[0][0],
                    label="Weather Variable",
                )
                seed = gr.Number(value=42, precision=0, label="Noise Seed")
                run_btn = gr.Button("Generate Forecast", variant="primary")

            with gr.Column(scale=3):
                plot_out = gr.Plot(label="Predicted Weather Maps")
                summary_out = gr.Markdown()

        inputs = [delta_t, ensemble_count, num_steps, var_name, seed]
        run_btn.click(fn=app.predict, inputs=inputs, outputs=[plot_out, summary_out])
        delta_t.release(fn=app.predict, inputs=inputs, outputs=[plot_out, summary_out])
        demo.load(fn=app.predict, inputs=inputs, outputs=[plot_out, summary_out])

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
