"""Unit tests for Stage 1: Labeled Role Slots + Structural Tier-0 Safety Net & Conflict Guard."""
from __future__ import annotations

import torch

from lora_hub.presets import LoRARole
from lora_hub.role_detector import inspect_lora_role, resolve_tier0_conflicts
from tests.conftest import MockModelPatcher, make_synthetic_lora_sd


def test_structural_safety_net_promotes_dwd_adapter_from_style_slot(h3_patcher: MockModelPatcher):
    sd = make_synthetic_lora_sd(h3_patcher, seed=1, include_dwd=True)
    insp = inspect_lora_role(sd, name="mystery_file.safetensors", slot_role=LoRARole.STYLE)
    assert insp.effective_role == LoRARole.DISTILL
    assert insp.auto_promoted_to_distill is True
    assert insp.is_full_adapter is True
    assert insp.badge == "[DISTILL]"


def test_structural_safety_net_promotes_comfy_quant_and_dominant_adaln(h3_patcher: MockModelPatcher):
    # Case 1: comfy_quant tensor
    sd_q = {
        "blocks.0.attn.qkv_proj.weight": torch.zeros((96, 32)),
        "blocks.0.attn.qkv_proj.comfy_quant": torch.tensor([1], dtype=torch.uint8),
    }
    insp_q = inspect_lora_role(sd_q, name="quant_turbo.safetensors", slot_role=LoRARole.MOTION)
    assert insp_q.effective_role == LoRARole.DISTILL
    assert insp_q.auto_promoted_to_distill is True

    # Case 2: Dominant adaln/time_embed energy (>= 35%)
    sd_time = {
        "blocks.0.adaln_proj.linear.lora_A.weight": torch.ones((4, 32)) * 2.0,
        "blocks.0.adaln_proj.linear.lora_B.weight": torch.ones((32, 4)) * 2.0,
        "blocks.0.mlp.fc1.lora_A.weight": torch.ones((4, 32)) * 0.1,
        "blocks.0.mlp.fc1.lora_B.weight": torch.ones((64, 4)) * 0.1,
    }
    insp_t = inspect_lora_role(sd_time, name="custom_adapter.safetensors", slot_role=LoRARole.STYLE)
    assert insp_t.effective_role == LoRARole.DISTILL
    assert insp_t.auto_promoted_to_distill is True


def test_creator_control_honors_slot_and_manual_override(h3_patcher: MockModelPatcher):
    sd = make_synthetic_lora_sd(h3_patcher, seed=2)
    # Auto-detects MOTION from filename
    insp_auto = inspect_lora_role(sd, name="sakuga_combat_v3.safetensors", slot_role=LoRARole.AUTO)
    assert insp_auto.effective_role == LoRARole.MOTION
    assert insp_auto.badge == "[MOTION]"

    # User explicitly overrides to VFX -> honored!
    insp_ovr = inspect_lora_role(
        sd,
        name="sakuga_combat_v3.safetensors",
        slot_role=LoRARole.MOTION,
        explicit_override=LoRARole.VFX,
    )
    assert insp_ovr.effective_role == LoRARole.VFX
    assert insp_ovr.badge == "[VFX]"


def test_auto_role_detection_badges_and_weight_distribution(h3_patcher: MockModelPatcher):
    sd_attn = make_synthetic_lora_sd(h3_patcher, seed=3, only_attn=True)
    sd_mlp = make_synthetic_lora_sd(h3_patcher, seed=4, only_mlp=True)
    assert inspect_lora_role(sd_attn, name="untitled_a.safetensors").effective_role == LoRARole.MOTION
    assert inspect_lora_role(sd_mlp, name="untitled_b.safetensors").effective_role == LoRARole.VFX
    assert inspect_lora_role(sd_mlp, name="studio_anime_style.safetensors").effective_role == LoRARole.STYLE
    assert inspect_lora_role(sd_attn, name="wan_lightning_4step.safetensors").effective_role == LoRARole.DISTILL


def test_tier0_conflict_guard_resolves_duplicate_distill_adapters(h3_patcher: MockModelPatcher):
    sd_full = make_synthetic_lora_sd(h3_patcher, seed=1, include_dwd=True)
    sd_lora = make_synthetic_lora_sd(h3_patcher, seed=2)
    insp_full = inspect_lora_role(sd_full, name="DWD_Ultraframe.safetensors")
    insp_lora = inspect_lora_role(sd_lora, name="Wan_Lightning_4step.safetensors")

    keep, warnings = resolve_tier0_conflicts(
        [
            ("Wan_Lightning_4step.safetensors", insp_lora, 1.0),
            ("DWD_Ultraframe.safetensors", insp_full, 1.0),
        ]
    )
    # Full DWD adapter wins priority over LoRA-only turbo adapter regardless of slot order
    assert keep == [1]
    assert len(warnings) == 1
    assert "Conflict Guard" in warnings[0]
