"""Unit tests for Sink-Filtered Closed-Form Ridge (R^2 > 0.99), Sidecar Builder & Tier-2 Motion Polish CLI."""
from __future__ import annotations

import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from lora_hub.sidecar import (
    filter_attention_sink_tokens,
    fit_diagonal_plus_lowrank_ridge,
    fit_neighbor_block_ridge,
)
from scripts.build_lora_bridge_sidecar import build_sidecar
from scripts.turbo_polish_motion_lora import polish_motion_lora_file


def test_sink_filtered_closed_form_ridge_achieves_r2_gt_099_with_outlier_channels():
    torch.manual_seed(0)
    B, T, D = 8, 64, 32
    x_src = torch.randn(B, T, D)
    # Construct anisotropic diagonal scaling + rank-4 rotation (MiniMax-H3 outlier channel regime)
    true_d = torch.linspace(0.4, 3.2, D)
    U_true = torch.randn(D, 4) * 0.25
    V_true = torch.randn(D, 4) * 0.25
    x_dst = x_src * true_d.view(1, 1, -1) + (x_src @ V_true) @ U_true.T

    # Inject massive Token-0 attention sink + outlier spike that would ruin naive Procrustes/OLS!
    x_src[:, 0, :] = 500.0
    x_dst[:, 0, :] = -800.0

    xs_clean, xd_clean = filter_attention_sink_tokens(x_src, x_dst, drop_token0=True)
    assert xs_clean.shape[0] < B * T
    assert float(xs_clean.abs().max().item()) < 50.0

    d_vec, U_out, V_out, r2 = fit_diagonal_plus_lowrank_ridge(
        x_src, x_dst, rank=8, ridge_lambda=1e-4, drop_token0=True
    )
    assert r2 > 0.99
    assert d_vec.shape == (D,)
    assert U_out.shape == (D, 8)
    assert V_out.shape == (D, 8)


def test_neighbor_block_ridge_routing():
    torch.manual_seed(1)
    B, T, D = 4, 48, 24
    x_prev = torch.randn(B, T, D)
    x_curr = torch.randn(B, T, D)
    x_next = torch.randn(B, T, D)
    # Target depends on a mixture of current and neighbor block activations
    x_dst = (0.7 * x_curr + 0.3 * x_prev) * 1.4
    d_vec, U_out, V_out, weights, r2 = fit_neighbor_block_ridge(
        [x_prev, x_curr, x_next], x_dst, rank=6, ridge_lambda=1e-3
    )
    assert len(weights) == 3
    assert r2 > 0.98
    assert d_vec.shape == (D,)


def test_sidecar_builder_and_tier2_motion_polish_cli_roundtrip(tmp_path: pathlib.Path):
    torch.manual_seed(42)
    base_sd = {
        "diffusion_model.blocks.0.attn.qkv_proj.weight": torch.randn(96, 32),
        "diffusion_model.blocks.0.mlp.fc1.weight": torch.randn(64, 32),
        "diffusion_model.blocks.1.mlp.fc1.weight": torch.randn(64, 32),
    }
    turbo_sd = {k: v + 0.15 * torch.randn_like(v) for k, v in base_sd.items()}
    base_fp = tmp_path / "base.safetensors"
    turbo_fp = tmp_path / "turbo.safetensors"
    sidecar_fp = tmp_path / "bridge_sidecar.safetensors"
    save_file(base_sd, str(base_fp))
    save_file(turbo_sd, str(turbo_fp))

    # Build sidecar
    stats = build_sidecar(
        base_path=base_fp,
        turbo_path=turbo_fp,
        out_path=sidecar_fp,
        rank=8,
        architecture="minimax_h3",
        device_str="cpu",
    )
    assert stats["processed_layers"] == 3
    assert sidecar_fp.is_file()
    with safe_open(str(sidecar_fp), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        assert meta["architecture"] == "minimax_h3"
        assert meta["model_fingerprint"].startswith("minimax_h3_")

    # Create synthetic extreme multi-step motion LoRA & run Tier-2 polish
    lora_fp = tmp_path / "extreme_motion.safetensors"
    polished_fp = tmp_path / "extreme_motion_polished.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": torch.randn(4, 32) * 0.5,
            "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": torch.randn(64, 4) * 0.5,
            "diffusion_model.blocks.0.mlp.fc1.alpha": torch.tensor(4.0),
        },
        str(lora_fp),
    )
    pol_res = polish_motion_lora_file(
        lora_path=lora_fp,
        out_path=polished_fp,
        sidecar_path=sidecar_fp,
        nullspace_lambda=0.80,
        max_spectral_norm=0.45,
        steps=25,
        device_str="cpu",
    )
    assert pol_res["polished_layers"] == 1
    assert polished_fp.is_file()
    pol_sd = load_file(str(polished_fp))
    assert "diffusion_model.blocks.0.mlp.fc1.lora_A.weight" in pol_sd
    assert pol_res["final_loss"] <= pol_res["init_loss"] + 1e-4
