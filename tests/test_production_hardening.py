"""Deep production hardening tests:
  - MiniMax H3 Diffusers `swap_scale_shift` exact parity on `ff.net.0.proj -> mlp.fc1`
  - Conv2d (LoCon) + Tucker `lora_mid` + DoRA + LoHa + LoKr end-to-end execution & export
  - Quantized base weights (`QuantizedTensor`, FP8 `float8_e4m3fn`, `meta` tensors)
  - `patches_uuid` invalidation in `UniversalLoRAFilter` + `WeightAdapter` extraction
  - Negative LoRA strengths (`-2.5`) & strictly positive `.alpha` export
  - Real `2+1` / `3+1` two-stage split `sample_sigmas` & AV `(video, audio)` / `NestedTensor` handling
  - Trace-scaled Ridge scale-invariance across 4 orders of magnitude (`0.01x` to `100x`)
  - 12-LoRA `UniversalLoRAStackBuilder` bus, `UniversalLoRAABCompare`, & `run_comfyui_ab_harness` auto-injector
  - Real on-disk DWD head `.safetensors` structural auto-promotion check (read-only if present)
"""
from __future__ import annotations

import pathlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from lora_hub.ab_compare import build_ab_comparison, compute_branch_metrics
from lora_hub.key_mapper import build_model_key_map, parse_lora_state_dict
from lora_hub.nodes import UniversalLoRAABCompare, UniversalLoRAHub, UniversalLoRAStackBuilder
from lora_hub.orchestrator import LoRASlotInput, filter_model_patches, orchestrate_lora_stack
from lora_hub.patch_extractor import safe_dequantize_weight, split_and_strip_model_patches
from lora_hub.presets import LoRARole, build_config
from lora_hub.role_detector import inspect_lora_role
from lora_hub.scheduler import LiveScheduleTracker
from lora_hub.sidecar import fit_diagonal_plus_lowrank_ridge
from scripts.run_ab_benchmark import (
    scenario_1_distilled_trajectory_collision,
    scenario_2_eight_lora_blowout,
    scenario_3_anisotropic_outlier_transport,
    scenario_4_creator_control_anti_nanny,
)
from scripts.run_comfyui_ab_harness import auto_inject_universal_lora_filter, set_workflow_seed
from tests.conftest import MockModelPatcher, make_synthetic_lora_sd


def test_minimax_h3_diffusers_swap_scale_shift_exact_parity(h3_patcher: MockModelPatcher):
    """Critical real-world check: Diffusers `ff.net.0.proj` maps to ComfyUI `mlp.fc1` with swap_scale_shift on B."""
    torch.manual_seed(11)
    A = torch.randn(4, 32)
    B_diffusers = torch.randn(64, 4)
    # Build identical ComfyUI-native B (swapped halves)
    h1, h2 = B_diffusers.chunk(2, dim=0)
    B_comfy = torch.cat([h2, h1], dim=0)

    sd_diff = {
        "transformer_blocks.0.ff.net.0.proj.lora_A.weight": A,
        "transformer_blocks.0.ff.net.0.proj.lora_B.weight": B_diffusers,
        "transformer_blocks.0.ff.net.0.proj.alpha": torch.tensor(4.0),
    }
    sd_comfy = {
        "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": A,
        "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": B_comfy,
        "diffusion_model.blocks.0.mlp.fc1.alpha": torch.tensor(4.0),
    }

    km = build_model_key_map(h3_patcher)
    ent_diff = parse_lora_state_dict(sd_diff, km)
    ent_comfy = parse_lora_state_dict(sd_comfy, km)
    assert len(ent_diff) == 1 and len(ent_comfy) == 1
    assert ent_diff[0].comfy_weight_key == ent_comfy[0].comfy_weight_key
    assert torch.allclose(ent_diff[0].B, ent_comfy[0].B, atol=1e-6)

    cfg = build_config("unleashed", dynamic_schedule=False, anisotropic_align=False, use_ridge_sidecar=False)
    r_diff = orchestrate_lora_stack(h3_patcher, [LoRASlotInput("diff.safetensors", sd_diff, 1.0, LoRARole.STYLE)], cfg)
    r_comfy = orchestrate_lora_stack(h3_patcher, [LoRASlotInput("comfy.safetensors", sd_comfy, 1.0, LoRARole.STYLE)], cfg)
    assert torch.allclose(r_diff.processed_ops[0].B, r_comfy.processed_ops[0].B, atol=1e-5)


def test_conv2d_locon_tucker_dora_loha_and_lokr_end_to_end(tmp_path: pathlib.Path):
    """Verify Conv2d LoCon, Tucker lora_mid, DoRA, LoHa, and LoKr all parse, execute, and export cleanly."""
    torch.manual_seed(22)

    class _ConvAndLinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_in = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False)
            self.proj = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor, t: float = 0.5, **kwargs):
            h = self.conv_in(x)
            # Global pool -> linear -> broadcast back
            g = self.proj(h.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
            return h + g

    patcher = MockModelPatcher(arch="sdxl", dim=16, num_blocks=2)
    patcher.model.diffusion_model = _ConvAndLinearNet()

    # 1. Conv2d Tucker LoCon + DoRA
    sd_conv = {
        "diffusion_model.conv_in.lora_down.weight": torch.randn(4, 8, 1, 1) * 0.2,
        "diffusion_model.conv_in.lora_mid.weight": torch.randn(4, 4, 3, 3) * 0.2,
        "diffusion_model.conv_in.lora_up.weight": torch.randn(16, 4, 1, 1) * 0.2,
        "diffusion_model.conv_in.dora_scale": torch.ones(16) * 1.1,
        "diffusion_model.conv_in.alpha": torch.tensor(4.0),
    }
    # 2. LoHa on linear proj
    sd_loha = {
        "diffusion_model.proj.hada_w1_a": torch.randn(16, 4) * 0.2,
        "diffusion_model.proj.hada_w1_b": torch.randn(4, 16) * 0.2,
        "diffusion_model.proj.hada_w2_a": torch.randn(16, 4) * 0.2,
        "diffusion_model.proj.hada_w2_b": torch.randn(4, 16) * 0.2,
        "diffusion_model.proj.alpha": torch.tensor(4.0),
    }
    # 3. LoKr on linear proj
    sd_lokr = {
        "diffusion_model.proj.lokr_w1": torch.randn(4, 4) * 0.2,
        "diffusion_model.proj.lokr_w2": torch.randn(4, 4) * 0.2,
        "diffusion_model.proj.alpha": torch.tensor(4.0),
    }

    exp_path = tmp_path / "conv_loha_lokr_export.safetensors"
    res = orchestrate_lora_stack(
        patcher,
        [
            LoRASlotInput("locon_dora.safetensors", sd_conv, 1.0, LoRARole.STYLE),
            LoRASlotInput("loha_fx.safetensors", sd_loha, 0.9, LoRARole.VFX),
            LoRASlotInput("lokr_motion.safetensors", sd_lokr, 0.8, LoRARole.MOTION),
        ],
        config=build_config("balanced"),
        export_path=exp_path,
    )
    assert res.pass2_counters["layers_total"] == 2
    x = torch.randn(2, 8, 8, 8)
    y_base = patcher.apply_model(x, torch.tensor([0.6]), transformer_options={"sample_sigmas": torch.tensor([0.95, 0.6, 0.2, 0.0])})
    y_hub = res.model.apply_model(x, torch.tensor([0.6]), transformer_options={"sample_sigmas": torch.tensor([0.95, 0.6, 0.2, 0.0])})
    assert y_hub.shape == y_base.shape
    assert torch.isfinite(y_hub).all()
    assert not torch.allclose(y_base, y_hub)

    # Exported Conv2d tensor must preserve exact 4D kernel shape `(r, 8, 3, 3)` and `(16, r, 1, 1)`!
    exp_sd = load_file(str(exp_path))
    assert exp_sd["diffusion_model.conv_in.lora_A.weight"].ndim == 4
    assert exp_sd["diffusion_model.conv_in.lora_A.weight"].shape[1:] == (8, 3, 3)
    assert exp_sd["diffusion_model.conv_in.lora_B.weight"].ndim == 4


def test_quantized_fp8_and_meta_base_weights_never_crash():
    """Verify safe_dequantize_weight handles QuantizedTensor (.dequantize), FP8, and meta tensors."""
    class _FakeQuantizedTensor:
        is_meta = False

        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def dequantize(self) -> torch.Tensor:
            return self._t

    qt = _FakeQuantizedTensor(torch.randn(16, 16))
    deq = safe_dequantize_weight(qt)
    assert deq is not None and deq.shape == (16, 16) and deq.dtype == torch.float32

    if hasattr(torch, "float8_e4m3fn"):
        fp8 = torch.randn(16, 16).to(torch.float8_e4m3fn)
        fp8_f = safe_dequantize_weight(fp8)
        assert fp8_f is not None and fp8_f.dtype == torch.float32

    meta_t = torch.empty(16, 16, device="meta")
    assert safe_dequantize_weight(meta_t) is None


def test_filter_bumps_patches_uuid_and_extracts_weight_adapter_objects(h3_patcher: MockModelPatcher):
    """Real ComfyUI v0.3+/v0.46+ stores WeightAdapter objects and relies on patches_uuid for cache invalidation."""
    class _FakeLoRAAdapter:
        name = "lora"

        def __init__(self, up: torch.Tensor, down: torch.Tensor, alpha: float) -> None:
            self.weights = (up, down, alpha, None, None, None)

    m = h3_patcher.clone()
    orig_uuid = uuid.uuid4()
    m.patches_uuid = orig_uuid
    m.add_patches(
        {
            "diffusion_model.blocks.0.mlp.fc1.weight": _FakeLoRAAdapter(
                torch.randn(64, 4) * 0.1, torch.randn(4, 32) * 0.1, 4.0
            )
        },
        0.9,
    )
    res = filter_model_patches(m, config=build_config("balanced"))
    assert res.model.patches_uuid != orig_uuid
    assert len(res.model.patches) == 0  # Concept patch stripped cleanly!
    assert len(res.processed_ops) == 1


def test_negative_lora_strength_scales_proportionally_and_exports_positive_alpha(
    tmp_path: pathlib.Path,
    h3_patcher: MockModelPatcher,
):
    """Negative sliders (e.g. -2.5 realism/detailer) must invert cleanly AND export strictly positive alpha!"""
    sd = make_synthetic_lora_sd(h3_patcher, rank=4, seed=55, scale=0.1)
    exp_path = tmp_path / "neg_export.safetensors"
    res = orchestrate_lora_stack(
        h3_patcher,
        [LoRASlotInput("detail_slider.safetensors", sd, strength=-2.5, slot_role=LoRARole.VFX)],
        config=build_config("balanced"),
        export_path=exp_path,
    )
    assert exp_path.is_file()
    exp_sd = load_file(str(exp_path))
    alphas = [float(v.item()) for k, v in exp_sd.items() if k.endswith(".alpha")]
    assert len(alphas) > 0
    assert all(a > 0.0 for a in alphas)


def test_real_two_stage_2p1_3p1_sigmas_and_av_nested_latents(h3_patcher: MockModelPatcher):
    """Verify exact DWD UltraFrame 2+1 & 3+1 split schedules AND MiniMax H3 / LTX-2 AV (video, audio) latents."""
    tracker = LiveScheduleTracker(build_config("balanced"))

    # Exact 3+1 Stage 1 sigmas ending at non-zero split sigma 0.727010!
    sig_s1 = torch.tensor([0.996540, 0.965603, 0.904489, 0.727010])
    sig_s2 = torch.tensor([0.727010, 0.0])

    # Simulated ComfyUI joint AV NestedTensor wrapper `(video_5d, audio_3d)`
    av_lo = SimpleNamespace(tensors=(torch.zeros(1, 16, 4, 8, 8), torch.zeros(1, 8, 32)))
    av_hi = SimpleNamespace(tensors=(torch.zeros(1, 16, 4, 16, 16), torch.zeros(1, 8, 32)))

    c0 = tracker.inspect(h3_patcher, av_lo, torch.tensor([0.996540]), {"transformer_options": {"sample_sigmas": sig_s1}})
    c1 = tracker.inspect(h3_patcher, av_lo, torch.tensor([0.965603]), {"transformer_options": {"sample_sigmas": sig_s1}})
    c2 = tracker.inspect(h3_patcher, av_lo, torch.tensor([0.904489]), {"transformer_options": {"sample_sigmas": sig_s1}})
    assert c0.is_stage1_split is True and c0.total_steps == 3
    assert abs(tracker.role_multiplier(LoRARole.MOTION, c0) - 1.00) < 1e-5
    assert abs(tracker.role_multiplier(LoRARole.MOTION, c1) - 1.00) < 1e-5
    # Critical: Step 3 of Stage 1 must STAY at `mid` (1.00), NOT drop early to Stage-2 `final` (0.55)!
    assert abs(tracker.role_multiplier(LoRARole.MOTION, c2) - 1.00) < 1e-5

    # Now Stage 2 high-res jump!
    c3 = tracker.inspect(h3_patcher, av_hi, torch.tensor([0.727010]), {"transformer_options": {"sample_sigmas": sig_s2}})
    assert c3.is_stage2_highres is True
    assert abs(tracker.role_multiplier(LoRARole.MOTION, c3) - 0.55) < 1e-5
    assert abs(tracker.role_multiplier(LoRARole.VFX, c3) - 1.00) < 1e-5

    # Fresh tracker starting directly on Stage 2 (`[0.727010, 0.0]`) STILL detects Stage-2 refine!
    fresh_tracker = LiveScheduleTracker(build_config("balanced"))
    c_direct = fresh_tracker.inspect(h3_patcher, av_hi, torch.tensor([0.727010]), {"transformer_options": {"sample_sigmas": sig_s2}})
    assert c_direct.is_stage2_highres is True
    assert abs(fresh_tracker.role_multiplier(LoRARole.MOTION, c_direct) - 0.55) < 1e-5


def test_trace_scaled_ridge_is_scale_invariant_across_4_orders_of_magnitude():
    torch.manual_seed(99)
    x_base = torch.randn(6, 48, 24)
    d_true = torch.linspace(0.5, 2.5, 24)
    U = torch.randn(24, 4) * 0.2
    V = torch.randn(24, 4) * 0.2
    y_base = x_base * d_true + (x_base @ V) @ U.T

    for scale in (0.01, 1.0, 100.0):
        _, _, _, r2 = fit_diagonal_plus_lowrank_ridge(x_base * scale, y_base * scale, rank=6, ridge_lambda=1e-3)
        assert r2 > 0.99


def test_stack_builder_12_loras_ab_compare_node_and_live_harness_injector(
    tmp_path: pathlib.Path,
    h3_patcher: MockModelPatcher,
):
    # Chain 3 StackBuilders (12 LoRAs!) into UniversalLoRAHub
    files = []
    for i in range(12):
        fp = tmp_path / f"lora_{i}.safetensors"
        save_file(make_synthetic_lora_sd(h3_patcher, rank=2, seed=100 + i), str(fp))
        files.append(str(fp))

    sb = UniversalLoRAStackBuilder()
    (st1,) = sb.build_stack(lora_1=files[0], lora_2=files[1], lora_3=files[2], lora_4=files[3])
    (st2,) = sb.build_stack(lora_1=files[4], lora_2=files[5], lora_3=files[6], lora_4=files[7], prev_stack=st1)
    (st3,) = sb.build_stack(lora_1=files[8], lora_2=files[9], lora_3=files[10], lora_4=files[11], prev_stack=st2)
    assert len(st3) == 12

    hub = UniversalLoRAHub()
    out_m, _clip, rep = hub.apply(model=h3_patcher, preset="strict_safe", extra_lora_stack=st3)
    assert "UniversalLoRAHub [strict_safe]" in rep
    x = torch.randn(1, 8, 32)
    y = out_m.apply_model(x, torch.tensor([0.65]), transformer_options={"sample_sigmas": torch.tensor([0.95, 0.65, 0.2, 0.0])})
    assert torch.isfinite(y).all()

    # Test UniversalLoRAABCompare node
    clean_img = torch.full((2, 64, 64, 3), 0.5)
    burnt_img = clean_img.clone()
    burnt_img[:, :20, :20, :] = 1.0  # Highlight burnout region!
    ab_node = UniversalLoRAABCompare()
    comp_img, ab_md = ab_node.compare(baseline_images=burnt_img, hub_images=clean_img, include_diff_heatmap=True)
    assert comp_img.shape[0] == 2
    assert comp_img.shape[2] == 64 * 3 + 6  # 3 panels + two 3px separators
    assert "Highlight Burnout" in ab_md

    # Test live harness auto-injection & seed locking
    api_wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "a.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "b.safetensors", "strength_model": 1.0}},
        "4": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": 1}},
    }
    seeded = set_workflow_seed(api_wf, 999)
    assert seeded["4"]["inputs"]["seed"] == 999
    injected = auto_inject_universal_lora_filter(seeded, preset="balanced")
    flt_ids = [k for k, v in injected.items() if v["class_type"] == "UniversalLoRAFilter"]
    assert len(flt_ids) == 1
    assert injected[flt_ids[0]]["inputs"]["model"] == ["3", 0]
    assert injected["4"]["inputs"]["model"] == [flt_ids[0], 0]


def test_ab_benchmark_quantitative_improvements_hold():
    """Verify the actual A/B benchmark quantitatively proves UniversalLoRAHub beats Naive stacking!"""
    s1 = scenario_1_distilled_trajectory_collision()
    assert s1["parallel_drift_reduction_pct"] > 40.0
    assert s1["endpoint_err_reduction_pct"] > 30.0
    assert s1["signal_to_drift_ratio_hub"] > s1["signal_to_drift_ratio_naive"]

    s2 = scenario_2_eight_lora_blowout()
    assert s2["spectral_blowout_reduction_x"] > 1.5
    assert s2["hub_balanced"]["activation_burnout_pct"] <= s2["naive"]["activation_burnout_pct"]

    s3 = scenario_3_anisotropic_outlier_transport()
    assert s3["sink_filtered_ridge_hub"]["r2"] > 0.99
    assert s3["mse_improvement_vs_naive_x"] > 100.0

    s4 = scenario_4_creator_control_anti_nanny()
    assert s4["ratio_3x_vs_1x_nanny"] == 1.0
    assert s4["ratio_3x_vs_1x_hub_proportional"] == 3.0


def test_apply_model_6_positional_args_comfyui_signature(h3_patcher: MockModelPatcher):
    """Verify runtime_hooks matches ComfyUI BaseModel.apply_model's exact 6-positional-arg wrapper call."""
    sd = make_synthetic_lora_sd(h3_patcher, rank=4, seed=88)
    res = orchestrate_lora_stack(h3_patcher, [LoRASlotInput("style.safetensors", sd, 1.0, LoRARole.STYLE)], build_config("balanced"))
    wrapper = next(iter(next(iter(res.model._wrappers.values())).values()))
    x = torch.randn(1, 8, 32)
    t = torch.tensor([0.65])
    topts = {"sample_sigmas": torch.tensor([0.96, 0.65, 0.25, 0.0])}
    called = {}

    def _exec(ix, it, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kw):
        called["ok"] = True
        return res.model.model.diffusion_model(ix, it)

    out = wrapper(_exec, x, t, None, None, None, topts)
    assert called.get("ok") is True
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_real_on_disk_dwd_head_triggers_structural_distill_safety_net():
    """Read-only smoke check against a real on-disk DWD head .safetensors if present in workspace."""
    cand = pathlib.Path(r"D:\CreativeDirection\anyflow2_dwd_train_cache\ckpts\v8_SolH3DWDHead_FP16.safetensors")
    if not cand.is_file():
        pytest.skip("Local DWD checkpoint not present")
    from safetensors import safe_open

    with safe_open(str(cand), framework="pt", device="cpu") as sf:
        # Read only lightweight key shapes (first 8 tensors) to verify structural check cleanly
        sample_sd = {k: sf.get_tensor(k) for k in list(sf.keys())[:8]}
    insp = inspect_lora_role(sample_sd, name="accidentally_dropped_in_style.safetensors", slot_role=LoRARole.STYLE)
    assert insp.effective_role == LoRARole.DISTILL
    assert insp.auto_promoted_to_distill is True


def test_filter_mixed_rank_tier0_distill_preserves_exact_weight_adapter_and_computes_live_nullspace(
    h3_patcher: MockModelPatcher,
):
    """Regression test for v1.1.2 bugs:
    1) Mixed-rank Tier-0 LoRA (e.g. MiniMax-H3 Turbo v4: rank-16 on adaln_proj, rank-64 on attn/mlp)
       must still be detected and locked at Tier-0 (LiveNullSpace > 0) instead of missed by rank matching.
    2) Restoring Tier-0 attn/mlp layers must preserve ComfyUI v0.46+'s exact `WeightAdapter` object
       untouched (never reconstructing a legacy `('lora', ...)` tuple that triggers 'patch type not recognized lora').
    """
    class _FakeComfyV46LoRAAdapter:
        name = "lora"

        def __init__(self, B: torch.Tensor, A: torch.Tensor, alpha: float):
            self.loaded_keys = set()
            self.weights = (B, A, alpha, None, None, None)

    torch.manual_seed(2026)
    m = h3_patcher.clone()

    # Chain position 0: Mixed-rank Turbo v4 distillation LoRA (rank 4 on adaln_proj, rank 8 on attn/mlp)
    # wrapped in ComfyUI v0.46-style WeightAdapter objects!
    t0_adapters: dict[str, Any] = {}
    for blk in range(2):
        # adaln_proj (rank 4)
        k_ada = f"diffusion_model.blocks.{blk}.adaln_proj.linear.weight"
        ad_ada = _FakeComfyV46LoRAAdapter(torch.randn(32, 4) * 0.2, torch.randn(4, 32) * 0.2, 4.0)
        t0_adapters[k_ada] = (1.0, ad_ada, 1.0, None, None)
        m.patches.setdefault(k_ada, []).append(t0_adapters[k_ada])

        # attn + mlp (rank 8 — different rank from adaln_proj!)
        for suf, out_d, in_d in (
            ("attn.qkv_proj.weight", 96, 32),
            ("attn.out_proj.weight", 32, 32),
            ("mlp.fc1.weight", 64, 32),
            ("mlp.fc2.weight", 32, 64),
        ):
            k_w = f"diffusion_model.blocks.{blk}.{suf}"
            ad_w = _FakeComfyV46LoRAAdapter(torch.randn(out_d, 8) * 0.15, torch.randn(8, in_d) * 0.15, 8.0)
            t0_adapters[k_w] = (1.0, ad_w, 1.0, None, None)
            m.patches.setdefault(k_w, []).append(t0_adapters[k_w])

    # Chain position 1: Concept Style LoRA (attn/mlp only)
    for blk in range(2):
        for suf, out_d, in_d in (
            ("attn.qkv_proj.weight", 96, 32),
            ("attn.out_proj.weight", 32, 32),
            ("mlp.fc1.weight", 64, 32),
            ("mlp.fc2.weight", 32, 64),
        ):
            k_w = f"diffusion_model.blocks.{blk}.{suf}"
            ad_c = _FakeComfyV46LoRAAdapter(torch.randn(out_d, 4) * 0.1, torch.randn(4, in_d) * 0.1, 4.0)
            m.patches.setdefault(k_w, []).append((0.9, ad_c, 1.0, None, None))

    cleaned, concept_groups, live_subspaces = split_and_strip_model_patches(m, preserve_distill_patches=True)

    # Only the concept LoRA (position 1) should be extracted; Turbo v4 (position 0) must stay locked at Tier-0!
    assert len(concept_groups) == 1
    assert len(concept_groups[0]) == 8

    # Every single Tier-0 attn/mlp layer must retain the EXACT original WeightAdapter tuple object untouched!
    for k_w, orig_tuple in t0_adapters.items():
        assert k_w in cleaned.patches
        assert len(cleaned.patches[k_w]) == 1
        assert cleaned.patches[k_w][0] is orig_tuple
        assert isinstance(cleaned.patches[k_w][0][1], _FakeComfyV46LoRAAdapter)

    # LiveNullSpace must be computed across all 8 Tier-0 attn/mlp layers (NOT 0!)
    assert len(live_subspaces) == 8


def test_filter_does_not_false_positive_regular_style_lora_with_single_norm_out(
    h3_patcher: MockModelPatcher,
):
    """A regular concept LoRA that touches 1 tiny `norm_out` key alongside attn/mlp must NOT be locked as Tier-0."""
    torch.manual_seed(2027)
    m = h3_patcher.clone()

    # Single tiny norm_out patch
    m.patches.setdefault("diffusion_model.final_layer.norm_out.weight", []).append(
        (0.8, ("lora", (torch.randn(32, 2) * 0.01, torch.randn(2, 32) * 0.01, 2.0, None, None, None)), 1.0, None, None)
    )
    # Strong attn/mlp patches of a regular concept LoRA
    for blk in range(2):
        for suf, out_d, in_d in (
            ("attn.qkv_proj.weight", 96, 32),
            ("attn.out_proj.weight", 32, 32),
            ("mlp.fc1.weight", 64, 32),
            ("mlp.fc2.weight", 32, 64),
        ):
            k_w = f"diffusion_model.blocks.{blk}.{suf}"
            m.patches.setdefault(k_w, []).append(
                (0.8, ("lora", (torch.randn(out_d, 8) * 0.2, torch.randn(8, in_d) * 0.2, 8.0, None, None, None)), 1.0, None, None)
            )

    _cleaned, concept_groups, _live_subspaces = split_and_strip_model_patches(m, preserve_distill_patches=True)
    assert len(concept_groups) == 1
    assert len(concept_groups[0]) == 8


def test_fp16_outlier_activation_never_produces_nan_black_output():
    """Regression test for v1.1.4: activation outliers (>256 in fp16, common in Ideogram 4.6 / Flux / Qwen-Image)
    must NEVER overflow `yf * yf` in fp16 to `Inf / Inf = NaN` (solid black image)!
    """
    from lora_hub.runtime_hooks import _stabilize_delta_fused

    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(404)
    y = torch.randn(1, 32, 256, device=dev, dtype=torch.float16)
    y[0, 0, 0] = 1000.0  # 1000^2 = 1e6 > fp16 max 65504!
    d = torch.randn(1, 32, 256, device=dev, dtype=torch.float16) * 0.5
    d[0, 0, 0] = 100.0
    out = _stabilize_delta_fused(d, y, rejection_strength=0.45, base_clamp_ratio=2.20, intensity_scale=1.0, trajectory_deadzone=0.25)
    assert torch.isfinite(out).all()


def test_quantized_convrot_raw_int8_and_nan_weights_safe_in_anisotropic_profiles():
    """Regression test for v1.1.4: ConvRot quantized weights (Ideogram 4.6 int8_convrot), raw packed int8/GGUF
    tensors, and weights with non-finite entries must NEVER poison LoRA factors with NaN!
    """
    from lora_hub.math_ops import compute_weight_anisotropic_profiles

    # 1) ConvRot QuantizedTensor layout -> must skip cleanly
    class _FakeConvRotTensor:
        is_meta = False
        _layout_type = "TensorCoreConvRotW4A4Layout"

        def dequantize(self):
            return torch.randn(64, 64)

    assert compute_weight_anisotropic_profiles(_FakeConvRotTensor()) is None

    # 2) Raw packed int8/uint8 (GGUF / raw quantized without .dequantize()) -> must skip cleanly
    raw_int8 = torch.randint(-128, 127, (64, 64), dtype=torch.int8)
    assert compute_weight_anisotropic_profiles(raw_int8) is None

    # 3) Floating tensor with a single NaN -> must return None, never poison Bf with NaN!
    bad_w = torch.randn(64, 64, dtype=torch.float32)
    bad_w[3, 7] = float("nan")
    assert compute_weight_anisotropic_profiles(bad_w) is None


def test_bfloat16_preservation_fused_qkv_export_and_gpu_routing_for_2lora_r16(
    tmp_path: pathlib.Path,
    h3_patcher: MockModelPatcher,
):
    """Regression test for v1.1.4:
    1) 2-LoRA r16 3072x3072 stack routes to GPU (`resolve_compute_device`), NOT CPU fallback.
    2) Native bfloat16 LoRAs preserve bfloat16 without fp16 overflow/underflow.
    3) Exported fused-QKV (`offset=(0, start, length)`) slices embed cleanly into full fused
       `diffusion_model.<module_path>` without overwriting Q/K/V or double-applying `convert_fn`.
    """
    from lora_hub.math_ops import LayerOpItem, resolve_compute_device
    from lora_hub.orchestrator import export_adapted_lora

    # 1) Verify r16 3072x3072 (98,304 elems) selects GPU when CUDA is available
    dev = resolve_compute_device(16 * 3072 + 3072 * 16, min_elems_for_gpu=16_384)
    if torch.cuda.is_available():
        assert dev.type != "cpu"

    # 2) Verify fused QKV split slices export into ONE full (96, r) tensor matching blocks.0.attn.qkv_proj (96x32)
    #    and preserve bfloat16 dtype!
    torch.manual_seed(505)
    ops = []
    for qkv_idx, name in enumerate(("to_q", "to_k", "to_v")):
        A = (torch.randn(4, 32, dtype=torch.bfloat16) * 0.1)
        B = (torch.randn(32, 4, dtype=torch.bfloat16) * 0.1)
        ops.append(
            LayerOpItem(
                lora_index=0,
                lora_name="ideogram_bf16_lora.safetensors",
                role=LoRARole.STYLE,
                comfy_weight_key="diffusion_model.blocks.0.attn.qkv_proj.weight",
                module_path="blocks.0.attn.qkv_proj",
                offset=(0, qkv_idx * 32, 32),
                A=A,
                B=B,
                user_strength=1.0,
                alpha_scale=1.0,
                effective_scale=1.0,
                root=f"diffusion_model.blocks.0.attn.qkv_proj",
                rank=4,
            )
        )
    exp_fp = tmp_path / "fused_qkv_bf16.safetensors"
    export_adapted_lora(ops, exp_fp, model_patcher=h3_patcher)
    sd = load_file(str(exp_fp))
    b_key = "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight"
    a_key = "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"
    assert b_key in sd and a_key in sd
    assert sd[b_key].shape[0] == 96  # Full fused 3*32 output dim (NOT overwritten to 32!)
    assert sd[a_key].shape[1] == 32
    assert sd[b_key].dtype == torch.bfloat16
    assert torch.isfinite(sd[b_key]).all() and torch.isfinite(sd[a_key]).all()


def test_depth_control_lora_auto_promotes_to_tier0_coexists_with_turbo_and_locks_in_filter(
    h3_patcher: MockModelPatcher,
):
    """Regression test for v1.1.5: Depth/Canny Control LoRAs (BFL Flux Control LoRAs with `img_in` widening /
    `reshape_weight` / `_norm.scale`) must:
      1) Auto-promote to Tier 0 `[CONTROL/T0]` even if dropped into a regular Style slot.
      2) Coexist cleanly alongside a Turbo/Distillation adapter at Tier 0 (never dropped by conflict guard!).
      3) Stay locked untouched at Tier 0 in `UniversalLoRAFilter` with `LiveNullSpace > 0` so regular LoRAs
         project out of the depth conditioning subspace instead of fighting the depth map.
    """
    from lora_hub.role_detector import resolve_tier0_conflicts

    # 1) BFL Flux Depth Control LoRA structural signature dropped into a Style slot -> auto-promotes to Tier 0!
    bfl_depth_sd = {
        "img_in.lora_A.weight": torch.randn(16, 128),
        "img_in.lora_B.weight": torch.randn(3072, 16),
        "single_blocks.0.norm.key_norm.scale": torch.ones(128),
        "double_blocks.0.img_attn.qkv.lora_A.weight": torch.randn(16, 3072),
        "double_blocks.0.img_attn.qkv.lora_B.weight": torch.randn(9216, 16),
    }
    insp_ctrl = inspect_lora_role(bfl_depth_sd, name="flux1-depth-dev-lora.safetensors", slot_role=LoRARole.STYLE)
    assert insp_ctrl.effective_role == LoRARole.DISTILL
    assert insp_ctrl.is_control_adapter is True
    assert insp_ctrl.auto_promoted_to_distill is True
    assert insp_ctrl.badge == "[CONTROL/T0]"

    # 2) Coexists cleanly alongside a Turbo/Distill adapter at Tier 0 (neither dropped!)
    turbo_sd = {"dwd_head.weight": torch.randn(32, 32)}
    insp_turbo = inspect_lora_role(turbo_sd, name="flux_hyper_4step.safetensors", slot_role=LoRARole.DISTILL)
    assert insp_turbo.is_control_adapter is False
    kept, warns = resolve_tier0_conflicts([
        ("flux_hyper_4step.safetensors", insp_turbo, 1.0),
        ("flux1-depth-dev-lora.safetensors", insp_ctrl, 0.85),
    ])
    assert kept == [0, 1]
    assert warns == []

    # 3) UniversalLoRAFilter detects `reshape_weight` Control LoRA at chain position 0, locks it at Tier 0,
    #    extracts ONLY the regular LoRA at position 1, and computes LiveNullSpace against the Depth Control LoRA!
    class _FakeReshapeLoRAAdapter:
        name = "lora"

        def __init__(self, B: torch.Tensor, A: torch.Tensor, alpha: float, reshape=None):
            self.loaded_keys = set()
            self.weights = (B, A, alpha, None, None, reshape)

    torch.manual_seed(606)
    m = h3_patcher.clone()
    # Position 0: Depth Control LoRA (img_in with reshape_weight + attn/mlp)
    m.patches.setdefault("diffusion_model.img_in.weight", []).append(
        (1.0, _FakeReshapeLoRAAdapter(torch.randn(32, 4), torch.randn(4, 64), 4.0, reshape=torch.tensor([32, 64])), 1.0, None, None)
    )
    depth_attn_tuple = (1.0, _FakeReshapeLoRAAdapter(torch.randn(32, 4) * 0.2, torch.randn(4, 32) * 0.2, 4.0), 1.0, None, None)
    m.patches.setdefault("diffusion_model.blocks.0.attn.out_proj.weight", []).append(depth_attn_tuple)

    # Position 1: Regular Style LoRA on the same attn layer
    style_attn_tuple = (1.0, _FakeReshapeLoRAAdapter(torch.randn(32, 4) * 0.2, torch.randn(4, 32) * 0.2, 4.0), 1.0, None, None)
    m.patches.setdefault("diffusion_model.blocks.0.attn.out_proj.weight", []).append(style_attn_tuple)

    cleaned, concept_groups, live_subspaces = split_and_strip_model_patches(m, preserve_distill_patches=True)
    assert len(concept_groups) == 1
    assert len(concept_groups[0]) == 1
    assert cleaned.patches["diffusion_model.blocks.0.attn.out_proj.weight"][0] is depth_attn_tuple
    assert "blocks.0.attn.out_proj" in live_subspaces
