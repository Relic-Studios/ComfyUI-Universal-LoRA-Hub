"""End-to-end tests for Orchestrator, UniversalLoRAHub, UniversalLoRAFilter, 8 Architectures & Exporter."""
from __future__ import annotations

import pathlib

import pytest
import torch
from safetensors.torch import load_file, save_file

from lora_hub.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    UniversalLoRAFilter,
    UniversalLoRAHub,
    UniversalLoRAScheduleOverride,
)
from lora_hub.orchestrator import LoRASlotInput, filter_model_patches, orchestrate_lora_stack
from lora_hub.presets import LoRARole, build_config
from tests.conftest import MockModelPatcher, make_synthetic_lora_sd


@pytest.mark.parametrize(
    "arch",
    ["minimax_h3", "wan", "flux", "sdxl", "sd35", "qwen_image", "chroma", "ltx2"],
)
def test_architecture_agnostic_orchestration_all_8_families(arch: str):
    patcher = MockModelPatcher(arch=arch, dim=32, num_blocks=4)
    turbo_sd = make_synthetic_lora_sd(patcher, rank=4, seed=10, include_adaln=True)
    motion_sd = make_synthetic_lora_sd(patcher, rank=4, seed=11, only_attn=True)
    style_sd = make_synthetic_lora_sd(patcher, rank=4, seed=12)
    vfx_sd = make_synthetic_lora_sd(patcher, rank=4, seed=13, only_mlp=True)

    # Deliberately pass Turbo LAST to verify Tier-0 Distillation-First ordering!
    slots = [
        LoRASlotInput("motion.safetensors", motion_sd, strength=1.0, slot_role=LoRARole.MOTION),
        LoRASlotInput("style.safetensors", style_sd, strength=0.9, slot_role=LoRARole.STYLE),
        LoRASlotInput("vfx.safetensors", vfx_sd, strength=0.8, slot_role=LoRARole.VFX),
        LoRASlotInput("turbo_lightning.safetensors", turbo_sd, strength=1.0, slot_role=LoRARole.DISTILL),
    ]
    res = orchestrate_lora_stack(patcher, slots, config=build_config("balanced"))

    assert res.architecture == arch
    assert res.pass2_counters["layers_total"] > 0
    assert res.pass2_counters["nullspace_applied"] > 0  # Extracted live from Tier-0 model.patches!
    assert res.elapsed_sec < 2.0

    x = torch.randn(1, 8, 32)
    sigmas = torch.tensor([0.96, 0.65, 0.25, 0.0])
    y = res.model.apply_model(x, torch.tensor([0.65]), transformer_options={"sample_sigmas": sigmas})
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_universal_lora_filter_strips_naive_chain_and_preserves_tier0(h3_patcher: MockModelPatcher):
    # Simulate a user's existing workflow: DWDUltraFrameLoader (set patch) + 3 stock Load LoRA nodes!
    m = h3_patcher.clone()
    w0 = m.model.diffusion_model.blocks[0].mlp.fc1.weight.clone() + 0.05
    m.add_patches({"diffusion_model.blocks.0.mlp.fc1.weight": ("set", (w0,))}, 1.0)

    for seed in (1, 2, 3):
        sd = make_synthetic_lora_sd(m, rank=4, seed=seed)
        for k in list(sd.keys()):
            if k.endswith(".lora_A.weight"):
                root = k[: -len(".lora_A.weight")]
                m.add_patches(
                    {f"{root}.weight": ("lora", (sd[root + ".lora_B.weight"], sd[root + ".lora_A.weight"], 4.0, None, None, None))},
                    0.85,
                )

    assert len(m.patches["diffusion_model.blocks.0.mlp.fc1.weight"]) == 4  # 1 set + 3 concept LoRAs

    res = filter_model_patches(m, config=build_config("balanced"), preserve_distill_patches=True)
    # Naive additive concept LoRA patches were stripped; Tier-0 `set` patch was preserved!
    remaining = res.model.patches.get("diffusion_model.blocks.0.mlp.fc1.weight", [])
    assert len(remaining) == 1
    assert remaining[0][1][0] == "set"
    assert res.pass2_counters["layers_total"] > 0
    assert res.pass2_counters["nullspace_applied"] > 0

    x = torch.randn(1, 8, 32)
    y = res.model.apply_model(x, torch.tensor([0.65]), transformer_options={"sample_sigmas": torch.tensor([0.96, 0.65, 0.25, 0.0])})
    assert torch.isfinite(y).all()


def test_export_adapted_lora_and_silent_sidecar_discovery(tmp_path: pathlib.Path, h3_patcher: MockModelPatcher):
    # Create a matching sidecar in a temporary lora_bridges directory
    from lora_hub.key_mapper import compute_model_fingerprint

    fp = compute_model_fingerprint(h3_patcher)
    sidecar_dir = tmp_path / "lora_bridges"
    sidecar_dir.mkdir()
    sidecar_file = sidecar_dir / f"{fp}.safetensors"
    save_file(
        {
            "blocks.0.mlp.fc1.ridge_d_out": torch.full((64,), 1.1, dtype=torch.float16),
            "blocks.0.mlp.fc1.ridge_d_in": torch.full((32,), 0.9, dtype=torch.float16),
        },
        str(sidecar_file),
        metadata={"model_fingerprint": fp, "architecture": "minimax_h3"},
    )

    sd1 = make_synthetic_lora_sd(h3_patcher, rank=4, seed=21)
    sd2 = make_synthetic_lora_sd(h3_patcher, rank=4, seed=22)
    export_fp = tmp_path / "exported_adapted.safetensors"

    res = orchestrate_lora_stack(
        h3_patcher,
        [
            LoRASlotInput("style1.safetensors", sd1, strength=1.0, slot_role=LoRARole.STYLE),
            LoRASlotInput("style2.safetensors", sd2, strength=0.8, slot_role=LoRARole.STYLE),
        ],
        config=build_config("balanced"),
        extra_sidecar_dirs=[str(sidecar_dir)],
        export_path=export_fp,
    )
    assert res.sidecar_used == str(sidecar_file)
    assert res.pass2_counters["ridge_sidecar_applied"] >= 1
    assert export_fp.is_file()
    exported_sd = load_file(str(export_fp))
    assert any(k.endswith(".lora_A.weight") for k in exported_sd)
    assert any(k.endswith(".lora_B.weight") for k in exported_sd)


def test_comfyui_nodes_schema_and_execution(tmp_path: pathlib.Path, h3_patcher: MockModelPatcher):
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "UniversalLoRAHub",
        "UniversalLoRAFilter",
        "UniversalLoRAStackBuilder",
        "UniversalLoRAScheduleOverride",
        "UniversalLoRAABCompare",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())

    hub_types = UniversalLoRAHub.INPUT_TYPES()
    # Verify Creator Control unrestricted sliders (-4.0 to +4.0)
    assert hub_types["required"]["style_strength_1"][1]["min"] == -4.0
    assert hub_types["required"]["style_strength_1"][1]["max"] == 4.0
    assert hub_types["required"]["preset"][0] == ["balanced", "video_motion", "strict_safe", "unleashed"]

    # Save 2 temp safetensors LoRAs and pass absolute paths into UniversalLoRAHub node!
    l1 = tmp_path / "anime_style.safetensors"
    l2 = tmp_path / "sakuga_motion.safetensors"
    save_file(make_synthetic_lora_sd(h3_patcher, seed=31), str(l1))
    save_file(make_synthetic_lora_sd(h3_patcher, seed=32, only_attn=True), str(l2))

    sched_node = UniversalLoRAScheduleOverride()
    (sched_payload,) = sched_node.build(flat_all_1_0=False, motion_step1=0.70, motion_mid=1.0, motion_final=0.25)

    hub = UniversalLoRAHub()
    out_model, out_clip, report = hub.apply(
        model=h3_patcher,
        preset="balanced",
        style_lora_1=str(l1),
        style_strength_1=1.2,
        motion_lora_1=str(l2),
        motion_strength_1=0.9,
        schedule_override=sched_payload,
    )
    assert out_clip is None
    assert "UniversalLoRAHub [balanced]" in report
    assert "[STYLE]" in report and "[MOTION]" in report

    # Also test UniversalLoRAFilter node directly
    flt = UniversalLoRAFilter()
    flt_model, flt_report = flt.filter_chain(model=h3_patcher, preset="unleashed")
    assert flt_model is not None
    assert "UniversalLoRAFilter" in flt_report


def test_stage2_lru_cache_hit_on_export_toggle_and_invalidation(tmp_path: pathlib.Path, h3_patcher: MockModelPatcher):
    from lora_hub.orchestrator import clear_stage2_cache

    clear_stage2_cache()
    sd1 = make_synthetic_lora_sd(h3_patcher, seed=51)
    sd2 = make_synthetic_lora_sd(h3_patcher, seed=52)
    slots = [
        LoRASlotInput("style1.safetensors", sd1, strength=1.2, slot_role=LoRARole.STYLE),
        LoRASlotInput("style2.safetensors", sd2, strength=1.1, slot_role=LoRARole.STYLE),
    ]
    cfg = build_config("balanced")

    # 1st run: cold Stage 2
    res1 = orchestrate_lora_stack(h3_patcher, slots, config=cfg)
    assert "[stage2=CACHED]" not in res1.summary

    # 2nd run: user forgot to enable export_adapted_lora, toggles export ON -> instant Stage-2 cache HIT!
    export_fp = tmp_path / "cached_export.safetensors"
    res2 = orchestrate_lora_stack(h3_patcher, slots, config=cfg, export_path=export_fp)
    assert "[stage2=CACHED]" in res2.summary
    assert export_fp.is_file()
    assert len(res2.processed_ops) == len(res1.processed_ops)

    # 3rd run: changing a LoRA strength invalidates the Stage-2 cache cleanly
    slots_changed = [
        LoRASlotInput("style1.safetensors", sd1, strength=1.5, slot_role=LoRARole.STYLE),
        LoRASlotInput("style2.safetensors", sd2, strength=1.1, slot_role=LoRARole.STYLE),
    ]
    res3 = orchestrate_lora_stack(h3_patcher, slots_changed, config=cfg)
    assert "[stage2=CACHED]" not in res3.summary


def test_video_motion_preset_preserves_attention_vectors_while_filtering_mlp(h3_patcher: MockModelPatcher):
    """Verify `video_motion` keeps 100% of attention-layer motion vectors intact while running
    full anti-corruption de-collision (TIES / nullspace / aniso / ortho) on MLP/FFN layers!
    """
    from lora_hub.math_ops import is_attention_layer
    from lora_hub.orchestrator import clear_stage2_cache

    clear_stage2_cache()
    torch.manual_seed(303)
    sd_pos = make_synthetic_lora_sd(h3_patcher, rank=4, seed=301)
    # Create an opposing-sign LoRA to force conflict (TIES) on BOTH attn and mlp layers!
    sd_neg = {}
    for k, v in sd_pos.items():
        if k.endswith(".lora_B.weight"):
            sd_neg[k] = -v.clone() + torch.randn_like(v) * 0.005
        elif k.endswith(".lora_A.weight"):
            sd_neg[k] = v.clone() + torch.randn_like(v) * 0.005
        else:
            sd_neg[k] = v.clone()

    slots = [
        LoRASlotInput("camera_motion.safetensors", sd_pos, strength=1.0, slot_role=LoRARole.MOTION),
        LoRASlotInput("style_conflict.safetensors", sd_neg, strength=1.0, slot_role=LoRARole.STYLE),
    ]
    cfg = build_config("video_motion")
    assert cfg.preserve_attention_motion is True

    res = orchestrate_lora_stack(h3_patcher, slots, config=cfg)
    assert res.pass2_counters["attn_motion_preserved"] >= 4
    # MLP layers still ran TIES & anisotropic alignment, while attn layers were preserved!
    assert res.pass2_counters["ties_applied"] >= 1
    assert res.pass2_counters["anisotropic_aligned"] >= 1
    assert res.pass2_counters["ties_applied"] < res.pass2_counters["layers_total"]
    assert "AttnMotionPreserved=" in res.summary

    # Verify attention ops kept exact original direction (cosine ~ 1.0 vs source A/B)
    attn_ops_l0 = [
        op for op in res.processed_ops if op.lora_index == 0 and is_attention_layer(op.comfy_weight_key)
    ]
    assert len(attn_ops_l0) >= 4
    for op in attn_ops_l0:
        orig_A = sd_pos[f"{op.root}{op.suf_a}"].float()
        orig_B = sd_pos[f"{op.root}{op.suf_b}"].float()
        cos_a = float(torch.nn.functional.cosine_similarity(op.A.float().reshape(1, -1), orig_A.reshape(1, -1)).item())
        cos_b = float(torch.nn.functional.cosine_similarity(op.B.float().reshape(1, -1), orig_B.reshape(1, -1)).item())
        assert cos_a > 0.999
        assert cos_b > 0.999
