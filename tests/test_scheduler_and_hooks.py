"""Unit tests for Stage 3 (Live `sample_sigmas` / `x.shape` Scheduler) & Stage 4 (Runtime Stability Hooks)."""
from __future__ import annotations

import time

import pytest
import torch

from lora_hub.math_ops import LayerOpItem
from lora_hub.presets import LoRARole, build_config
from lora_hub.runtime_hooks import (
    apply_anisotropic_channel_rms_clamp,
    apply_parallel_trajectory_rejection,
    install_runtime_controller,
)
from lora_hub.scheduler import LiveScheduleTracker
from tests.conftest import MockModelPatcher, MockModelPatcherDynamic


def test_scheduler_adapts_across_3p1_8p3_and_30step(h3_patcher: MockModelPatcher):
    cfg = build_config("balanced")
    tracker = LiveScheduleTracker(cfg)

    # 3+1 / 4-step schedule: sigmas [0.96, 0.72, 0.48, 0.25, 0.0]
    sigmas_4 = torch.tensor([0.96, 0.72, 0.48, 0.25, 0.0])
    x_low = torch.randn(1, 32, 8, 8)
    x_hi = torch.randn(1, 32, 16, 16)

    ctx0 = tracker.inspect(h3_patcher, x_low, torch.tensor([0.96]), {"transformer_options": {"sample_sigmas": sigmas_4}})
    assert ctx0.schedule_regime == "few_step"
    assert tracker.role_multiplier(LoRARole.DISTILL, ctx0) == 1.0
    assert abs(tracker.role_multiplier(LoRARole.MOTION, ctx0) - 1.00) < 1e-5
    assert abs(tracker.role_multiplier(LoRARole.STYLE, ctx0) - 1.00) < 1e-5
    assert abs(tracker.role_multiplier(LoRARole.VFX, ctx0) - 0.70) < 1e-5

    # Mid step
    ctx1 = tracker.inspect(h3_patcher, x_low, torch.tensor([0.72]), {"transformer_options": {"sample_sigmas": sigmas_4}})
    assert abs(tracker.role_multiplier(LoRARole.MOTION, ctx1) - 1.00) < 1e-5
    assert abs(tracker.role_multiplier(LoRARole.STYLE, ctx1) - 1.00) < 1e-5

    # Stage 2 high-res latent jump!
    ctx_s2 = tracker.inspect(h3_patcher, x_hi, torch.tensor([0.25]), {"transformer_options": {"sample_sigmas": sigmas_4}})
    assert ctx_s2.is_stage2_highres is True
    assert abs(tracker.role_multiplier(LoRARole.MOTION, ctx_s2) - 0.55) < 1e-5
    assert abs(tracker.role_multiplier(LoRARole.VFX, ctx_s2) - 1.00) < 1e-5

    # Fresh 30-step schedule resets Stage 2 latch & automatically falls back near-flat (~0.85..1.0)!
    sigmas_30 = torch.linspace(1.0, 0.0, 31)
    ctx_30 = tracker.inspect(h3_patcher, x_low, torch.tensor([1.0]), {"transformer_options": {"sample_sigmas": sigmas_30}})
    assert ctx_30.is_stage2_highres is False
    assert ctx_30.schedule_regime == "standard_multistep"
    assert tracker.role_multiplier(LoRARole.STYLE, ctx_30) > 0.85
    assert tracker.role_multiplier(LoRARole.VFX, ctx_30) > 0.85


def test_online_parallel_trajectory_rejection_keeps_100pct_orthogonal():
    torch.manual_seed(0)
    y = torch.randn(4, 16, 32)
    # Construct delta = 2.0 * y_hat (parallel) + delta_orth (strictly orthogonal to y)
    y_norm = y / y.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    raw_orth = torch.randn_like(y)
    delta_orth = raw_orth - (raw_orth * y_norm).sum(dim=-1, keepdim=True) * y_norm
    delta = 2.0 * y_norm + delta_orth

    out = apply_parallel_trajectory_rejection(delta, y, rejection_strength=1.0, deadzone=0.0)
    assert torch.allclose(out, delta_orth, atol=1e-4)

    # Deadzone overshoot-only mode: normal parallel shift <= deadzone is 100.0% identity!
    delta_small = 0.15 * y + delta_orth
    out_dz = apply_parallel_trajectory_rejection(delta_small, y, rejection_strength=0.45, deadzone=0.25)
    assert torch.allclose(out_dz, delta_small, atol=1e-5)

    # Runaway parallel overshoot (1.25 * y) trims ONLY the excess above deadzone while keeping 100% of delta_orth!
    delta_big = 1.25 * y + delta_orth
    out_big = apply_parallel_trajectory_rejection(delta_big, y, rejection_strength=1.0, deadzone=0.25)
    assert torch.allclose(out_big, 0.25 * y + delta_orth, atol=1e-4)


def test_online_anisotropic_channel_rms_clamp_is_proportional():
    torch.manual_seed(0)
    y = torch.randn(2, 32, 16)
    delta = torch.ones_like(y) * 100.0  # Extreme spike

    c1 = apply_anisotropic_channel_rms_clamp(delta, y, base_clamp_ratio=0.35, intensity_scale=1.0)
    c3 = apply_anisotropic_channel_rms_clamp(delta, y, base_clamp_ratio=0.35, intensity_scale=3.0)
    # At 3.0 intensity, clamped output scales proportionally 3x!
    assert abs(float(c3.abs().mean() / c1.abs().mean()) - 3.0) < 0.05

    # Normal signal below deadzone knee (0.70 * 1.5 * rms_y) must be 100.0% identity (zero LoRA dimming!)
    normal_delta = torch.ones_like(y) * 0.25
    c_normal = apply_anisotropic_channel_rms_clamp(normal_delta, y, base_clamp_ratio=1.50, intensity_scale=1.0)
    assert torch.allclose(c_normal, normal_delta, atol=1e-5)

    # OFF (0.0) leaves delta completely untouched
    c_off = apply_anisotropic_channel_rms_clamp(delta, y, base_clamp_ratio=0.0, intensity_scale=1.0)
    assert torch.allclose(c_off, delta)


@pytest.mark.parametrize("use_dynamic", [False, True])
def test_runtime_hooks_work_on_modelpatcher_and_dynamic_with_zero_leak(
    use_dynamic: bool,
    h3_patcher: MockModelPatcher,
    h3_dynamic_patcher: MockModelPatcherDynamic,
):
    patcher = h3_dynamic_patcher if use_dynamic else h3_patcher
    torch.manual_seed(5)
    op = LayerOpItem(
        lora_index=0,
        lora_name="style_a",
        role=LoRARole.STYLE,
        comfy_weight_key="diffusion_model.blocks.0.attn.qkv_proj.weight",
        module_path="blocks.0.attn.qkv_proj",
        offset=(0, 0, 32),  # Sliced Q inside fused QKV!
        A=torch.randn(4, 32, dtype=torch.float16) * 0.2,
        B=torch.randn(32, 4, dtype=torch.float16) * 0.2,
        user_strength=1.0,
        alpha_scale=1.0,
        effective_scale=1.0,
        rank=4,
    )
    cfg = build_config("balanced")
    patched = install_runtime_controller(patcher, [op], config=cfg)

    x = torch.randn(2, 8, 32)
    sigmas = torch.tensor([0.96, 0.65, 0.25, 0.0])
    y_base = patcher.apply_model(x, torch.tensor([0.65]), transformer_options={"sample_sigmas": sigmas})
    y_lora = patched.apply_model(x, torch.tensor([0.65]), transformer_options={"sample_sigmas": sigmas})

    assert not torch.allclose(y_base, y_lora)
    # Verify zero dangling forward hooks remain after APPLY_MODEL!
    qkv_mod = patched.model.diffusion_model.blocks[0].attn.qkv_proj
    assert len(qkv_mod._forward_hooks) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_runtime_hooks_gpu_execution_and_speed():
    patcher = MockModelPatcherDynamic(arch="minimax_h3", dim=128, num_blocks=4, has_dwd=True)
    patcher.model.diffusion_model.to("cuda", dtype=torch.float16)

    ops = []
    for i in range(4):
        ops.append(
            LayerOpItem(
                lora_index=0,
                lora_name="gpu_style",
                role=LoRARole.STYLE,
                comfy_weight_key=f"diffusion_model.blocks.{i}.mlp.fc1.weight",
                module_path=f"blocks.{i}.mlp.fc1",
                offset=None,
                A=torch.randn(8, 128, dtype=torch.float16) * 0.1,
                B=torch.randn(256, 8, dtype=torch.float16) * 0.1,
                user_strength=1.0,
                alpha_scale=1.0,
                effective_scale=1.0,
                rank=8,
            )
        )
    patched = install_runtime_controller(patcher, ops, config=build_config("balanced"))
    x = torch.randn(1, 256, 128, device="cuda", dtype=torch.float16)
    sigmas = torch.tensor([0.96, 0.65, 0.25, 0.0], device="cuda")

    # Warm up cuBLAS & lazy GPU cache
    for _ in range(5):
        _ = patcher.apply_model(x, torch.tensor([0.65], device="cuda"), transformer_options={"sample_sigmas": sigmas})
        _ = patched.apply_model(x, torch.tensor([0.65], device="cuda"), transformer_options={"sample_sigmas": sigmas})
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(10):
        y = patched.apply_model(x, torch.tensor([0.65], device="cuda"), transformer_options={"sample_sigmas": sigmas})
    torch.cuda.synchronize()
    hooked_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    assert y.device.type == "cuda"
    assert y.dtype == torch.float16
    assert torch.isfinite(y).all()
    assert len(patched.model.diffusion_model.blocks[0].mlp.fc1._forward_hooks) == 0
    assert hooked_ms < 250.0  # generous bound even under heavy background GPU load
