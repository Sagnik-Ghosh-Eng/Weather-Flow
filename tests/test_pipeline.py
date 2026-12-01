"""Comprehensive unit and gradient-flow verification suite for LatentFlowDiT-Weather."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import ERA5WeatherDataset, SyntheticWeatherDataset
from src.eval import crps_ensemble, radially_averaged_psd, rmse, spread_skill_ratio
from src.flow import ODESampler, OptimalTransportFlow
from src.models import FlowDiT, WeatherVAE, vae_loss
from src.physics import compute_pinn_loss


def test_vae_roundtrip_and_loss():
    vae = WeatherVAE(in_channels=4, latent_channels=8, base_channels=32)
    x = torch.randn(2, 4, 64, 64)
    x_hat, mu, logvar = vae(x)
    assert mu.shape == (2, 8, 16, 16)
    assert logvar.shape == (2, 8, 16, 16)
    assert x_hat.shape == (2, 4, 64, 64)
    loss, metrics = vae_loss(x_hat, x, mu, logvar)
    assert torch.isfinite(loss)
    assert metrics["mse"] >= 0.0


def test_vae_scale_factor_calibration():
    vae = WeatherVAE(in_channels=4, latent_channels=8, base_channels=32)
    x = torch.randn(8, 4, 64, 64)
    with torch.no_grad():
        mu, _ = vae.encode(x)
        scale = 1.0 / mu.std().clamp(min=1e-6).item()
        vae.scale_factor.fill_(scale)
        z_scaled = vae.encode_scaled(x)
    assert abs(z_scaled.std().item() - 1.0) < 1e-4


def test_flow_dit_forward_and_zero_init():
    model = FlowDiT(latent_channels=8, latent_size=16, patch_size=2, hidden_dim=128, depth=2, num_heads=4)
    z_s = torch.randn(2, 8, 16, 16)
    s = torch.rand(2)
    delta_tau = torch.tensor([1.5, 6.0])
    z_past = torch.randn(2, 4, 8, 16, 16)
    past_lags = torch.tensor([[-3.0, -2.0, -1.0, 0.0], [-3.0, -2.0, -1.0, 0.0]])

    v_pred = model(z_s, s, delta_tau, z_past, past_lags)
    assert v_pred.shape == (2, 8, 16, 16)
    # Zero-initialized final projection yields zero initial velocity
    assert torch.allclose(v_pred, torch.zeros_like(v_pred), atol=1e-6)


def test_ode_sampler_ensemble_diversity():
    model = FlowDiT(latent_channels=8, latent_size=16, patch_size=2, hidden_dim=64, depth=2, num_heads=4)
    # Perturb final_head proj weights so velocity is non-zero
    with torch.no_grad():
        model.final_head.proj.weight.normal_(0.0, 0.02)

    z_past = torch.randn(1, 4, 8, 16, 16)
    past_lags = torch.tensor([[-3.0, -2.0, -1.0, 0.0]])
    delta_tau = torch.tensor([2.5])

    ens = ODESampler.sample_ensemble(
        model, z_past, past_lags, delta_tau, num_members=4, num_steps=4, solver="heun"
    )
    assert ens.shape == (4, 1, 8, 16, 16)
    assert ens.std(dim=0).mean().item() > 0.0


def test_continuous_time_evaluation_and_smoothness():
    model = FlowDiT(latent_channels=8, latent_size=16, patch_size=2, hidden_dim=64, depth=2, num_heads=4)
    with torch.no_grad():
        model.final_head.proj.weight.normal_(0.0, 0.02)

    z_past = torch.randn(1, 4, 8, 16, 16)
    past_lags = torch.tensor([[-3.0, -2.0, -1.0, 0.0]])
    z_0 = torch.randn(1, 8, 16, 16)

    z_arb = ODESampler.sample_ensemble(
        model, z_past, past_lags, torch.tensor([1.56793573]), num_members=1, num_steps=4, z_0=z_0
    )
    z_a = ODESampler.sample_ensemble(
        model, z_past, past_lags, torch.tensor([1.56]), num_members=1, num_steps=4, z_0=z_0
    )
    z_b = ODESampler.sample_ensemble(
        model, z_past, past_lags, torch.tensor([1.57]), num_members=1, num_steps=4, z_0=z_0
    )
    assert z_arb.shape == (1, 1, 8, 16, 16)
    assert torch.isfinite(z_arb).all()
    diff = (z_b - z_a).abs().mean().item()
    assert 0.0 <= diff < 0.5


def test_phase2_pinn_gradient_flow():
    vae = WeatherVAE(in_channels=4, latent_channels=8, base_channels=16).freeze()
    model = FlowDiT(latent_channels=8, latent_size=16, patch_size=2, hidden_dim=64, depth=2, num_heads=4)
    with torch.no_grad():
        model.final_head.proj.weight.normal_(0.0, 0.02)

    z_s = torch.randn(2, 8, 16, 16)
    s = torch.rand(2).clamp(min=0.2)
    delta_tau = torch.tensor([1.5, 3.0], requires_grad=True)
    z_past = torch.randn(2, 4, 8, 16, 16)
    past_lags = torch.tensor([[-3.0, -2.0, -1.0, 0.0], [-3.0, -2.0, -1.0, 0.0]])
    v_target = torch.randn(2, 8, 16, 16)

    v_pred = model(z_s, s, delta_tau, z_past, past_lags)
    loss_fm = OptimalTransportFlow.compute_loss(v_pred, v_target)

    def _decode_fn(dt: torch.Tensor) -> torch.Tensor:
        vp = model(z_s, s, dt, z_past, past_lags)
        z1_hat = OptimalTransportFlow.predict_clean_latent(z_s, s, vp)
        return vae.decode_scaled(z1_hat)

    loss_phys, _ = compute_pinn_loss(_decode_fn, z_s, s, delta_tau, dt_method="jvp")
    loss_total = loss_fm + 0.05 * loss_phys
    loss_total.backward()

    # FlowDiT must receive non-zero gradients
    dit_grad_norm = sum(
        p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None
    )
    assert dit_grad_norm > 0.0

    # Frozen WeatherVAE must have strictly None gradients
    for name, p in vae.named_parameters():
        assert p.grad is None, f"VAE parameter {name} unexpectedly received a gradient!"


def test_metrics_and_datasets(tmp_path):
    target = torch.randn(2, 4, 64, 64)
    ens = target.unsqueeze(0) + 0.2 * torch.randn(6, 2, 4, 64, 64)

    r = rmse(ens, target)
    c = crps_ensemble(ens, target)
    ssr = spread_skill_ratio(ens, target)
    k, psd = radially_averaged_psd(ens[0, 0, 0])

    assert r > 0.0 and c > 0.0 and ssr > 0.0
    assert len(k) == len(psd) == 32

    # Synthetic PDE dataset check
    syn = SyntheticWeatherDataset(num_trajectories=4, mode="forecast", seed=7)
    item = syn[0]
    assert item["x_past"].shape == (4, 4, 64, 64)
    assert item["past_lags"].shape == (4,)
    assert item["delta_tau"].ndim == 0
    assert item["x_target"].shape == (4, 64, 64)

    # Cached ERA5 dataset check
    fake_era5 = torch.randn(20, 4, 64, 64)
    cache_file = tmp_path / "train.pt"
    torch.save({"data": fake_era5, "time_step_hours": 6.0}, cache_file)
    era5_ds = ERA5WeatherDataset(
        cache_file, t_past=4, time_step_hours=6.0, min_lead_time=6.0, max_lead_time=48.0, mode="forecast"
    )
    e_item = era5_ds[0]
    assert e_item["x_past"].shape == (4, 4, 64, 64)
    assert e_item["x_target"].shape == (4, 64, 64)
