"""ComfyUI Nodes for Universal LoRA Hub.

Provides three self-documenting, Creator-Control-First nodes:
  1. `UniversalLoRAHub` — Single drop-in labeled 9-slot stack node (Turbo + 2 Motion + 3 Style + 2 VFX + 1 Mixed)
     with unrestricted `-4.0..+4.0` sliders, `[DISTILL]/[MOTION]/[STYLE]/[VFX]/[MIXED]` role badges & overrides,
     presets (`balanced` / `strict_safe` / `unleashed`), proportional guards with `0.0` OFF knobs,
     silent Ridge sidecar lookup, and 1-click `.safetensors` export.
  2. `UniversalLoRAFilter` — Companion Inline Chain Filter node: drop right after ANY existing chain of stock
     `Load LoRA` / `DWDUltraFrameLoader` nodes with zero workflow rewiring!
  3. `UniversalLoRAScheduleOverride` — Optional manual per-role Step 1 / Mid / Final curve customizer.
"""
from __future__ import annotations

import logging
import os
import pathlib
from typing import Any

import torch

try:
    import folder_paths as _folder_paths
    import comfy.sd as _comfy_sd
    import comfy.utils as _comfy_utils
except Exception:  # pragma: no cover - allows standalone unit tests without ComfyUI runtime
    _folder_paths = None
    _comfy_sd = None
    _comfy_utils = None

try:
    from safetensors import safe_open as _safe_open
    from safetensors.torch import load_file as _st_load_file
except Exception:  # pragma: no cover
    _safe_open = None
    _st_load_file = None

from .ab_compare import build_ab_comparison
from .key_mapper import install_minimax_h3_lora_keys_hook
from .orchestrator import LoRASlotInput, filter_model_patches, orchestrate_lora_stack
from .presets import DEFAULT_ROLE_CURVES, LoRARole, RoleScheduleCurve, build_config

install_minimax_h3_lora_keys_hook()

# Register ComfyUI/models/lora_bridges folder automatically
def register_lora_bridges_folder() -> str | None:
    if _folder_paths is None:
        return None
    try:
        bridges_dir = os.path.join(_folder_paths.models_dir, "lora_bridges")
        os.makedirs(bridges_dir, exist_ok=True)
        _folder_paths.add_model_folder_path("lora_bridges", bridges_dir)
        return bridges_dir
    except Exception:
        return None


_BRIDGES_DIR = register_lora_bridges_folder()

_ROLE_CHOICES = ["auto", "motion", "style", "vfx", "mixed", "distill"]
_PRESET_CHOICES = ["balanced", "video_motion", "strict_safe", "unleashed"]


def _get_lora_choices() -> list[str]:
    if _folder_paths is None:
        return ["none"]
    try:
        names = list(_folder_paths.get_filename_list("loras") or [])
    except Exception:
        names = []
    return ["none"] + names


def _get_sidecar_choices() -> list[str]:
    choices = ["auto", "none"]
    if _folder_paths is not None:
        try:
            for p in _folder_paths.get_folder_paths("lora_bridges"):
                if p and os.path.isdir(p):
                    for fn in sorted(os.listdir(p)):
                        if fn.endswith(".safetensors") and fn not in choices:
                            choices.append(fn)
        except Exception:
            pass
    return choices


def _load_lora_file_and_meta(lora_name: str) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any]]:
    """Resolve and load a LoRA file from ComfyUI's loras folder (or direct file path)."""
    if not lora_name or lora_name == "none":
        return None, {}

    path: str | None = None
    if os.path.isfile(lora_name):
        path = lora_name
    elif _folder_paths is not None:
        try:
            path = _folder_paths.get_full_path("loras", lora_name)
        except Exception:
            path = None

    if not path or not os.path.isfile(path):
        logging.warning("[UniversalLoRAHub] LoRA file not found: %s", lora_name)
        return None, {}

    meta: dict[str, Any] = {}
    if path.endswith(".safetensors") and _safe_open is not None:
        try:
            with _safe_open(path, framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
        except Exception:
            meta = {}

    if _comfy_utils is not None and hasattr(_comfy_utils, "load_torch_file"):
        sd = _comfy_utils.load_torch_file(path, safe_load=True)
    elif path.endswith(".safetensors") and _st_load_file is not None:
        sd = _st_load_file(path, device="cpu")
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    return sd, meta


def _resolve_export_path(export_enabled: bool, export_filename: str) -> pathlib.Path | None:
    if not export_enabled:
        return None
    fn = (export_filename or "adapted_stack.safetensors").strip()
    if not fn.endswith(".safetensors"):
        fn += ".safetensors"
    p = pathlib.Path(fn)
    if p.is_absolute():
        return p
    if _folder_paths is not None:
        try:
            loras_dirs = _folder_paths.get_folder_paths("loras")
            if loras_dirs:
                return pathlib.Path(loras_dirs[0]) / "universal_lora_hub_exports" / fn
        except Exception:
            pass
    return pathlib.Path("universal_lora_hub_exports") / fn


def _override_or_none(val: float) -> float | None:
    """Convention: `-1.0` means 'use preset default'; `>= 0.0` explicitly overrides (`0.0` = OFF)."""
    return None if float(val) < 0.0 else float(val)


def _apply_clip_loras(clip: Any, slots: list[LoRASlotInput]) -> Any:
    """Optionally apply CLIP weights from active LoRAs for image architectures (Flux / SDXL / SD3.5)."""
    if clip is None or _comfy_sd is None or not hasattr(_comfy_sd, "load_lora_for_models"):
        return clip
    cur_clip = clip
    for s in slots:
        if not s.state_dict or abs(float(s.strength)) < 1e-6:
            continue
        has_te = any(
            k.startswith(("lora_te", "text_encoder", "clip", "te1", "te2"))
            for k in s.state_dict
        )
        if not has_te:
            continue
        try:
            _, cur_clip = _comfy_sd.load_lora_for_models(None, cur_clip, s.state_dict, 0.0, float(s.strength))
        except Exception as exc:
            logging.debug("[UniversalLoRAHub] CLIP patch skipped for %s: %s", s.name, exc)
    return cur_clip


class UniversalLoRAScheduleOverride:
    """Optional manual per-role Step 1 / Mid / Final schedule curve override (zero black-box lock-in)."""

    @classmethod
    def INPUT_TYPES(cls):
        m = DEFAULT_ROLE_CURVES[LoRARole.MOTION]
        s = DEFAULT_ROLE_CURVES[LoRARole.STYLE]
        v = DEFAULT_ROLE_CURVES[LoRARole.VFX]
        x = DEFAULT_ROLE_CURVES[LoRARole.MIXED]
        return {
            "required": {
                "flat_all_1_0": ("BOOLEAN", {"default": False}),
                "motion_step1": ("FLOAT", {"default": m.step1, "min": 0.0, "max": 2.0, "step": 0.05}),
                "motion_mid": ("FLOAT", {"default": m.mid, "min": 0.0, "max": 2.0, "step": 0.05}),
                "motion_final": ("FLOAT", {"default": m.final, "min": 0.0, "max": 2.0, "step": 0.05}),
                "style_step1": ("FLOAT", {"default": s.step1, "min": 0.0, "max": 2.0, "step": 0.05}),
                "style_mid": ("FLOAT", {"default": s.mid, "min": 0.0, "max": 2.0, "step": 0.05}),
                "style_final": ("FLOAT", {"default": s.final, "min": 0.0, "max": 2.0, "step": 0.05}),
                "vfx_step1": ("FLOAT", {"default": v.step1, "min": 0.0, "max": 2.0, "step": 0.05}),
                "vfx_mid": ("FLOAT", {"default": v.mid, "min": 0.0, "max": 2.0, "step": 0.05}),
                "vfx_final": ("FLOAT", {"default": v.final, "min": 0.0, "max": 2.0, "step": 0.05}),
                "mixed_step1": ("FLOAT", {"default": x.step1, "min": 0.0, "max": 2.0, "step": 0.05}),
                "mixed_mid": ("FLOAT", {"default": x.mid, "min": 0.0, "max": 2.0, "step": 0.05}),
                "mixed_final": ("FLOAT", {"default": x.final, "min": 0.0, "max": 2.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("LORA_HUB_SCHEDULE",)
    RETURN_NAMES = ("schedule_override",)
    FUNCTION = "build"
    CATEGORY = "loaders/UniversalLoRAHub"

    def build(
        self,
        flat_all_1_0: bool = False,
        motion_step1: float = 1.00,
        motion_mid: float = 1.00,
        motion_final: float = 0.55,
        style_step1: float = 1.00,
        style_mid: float = 1.00,
        style_final: float = 0.85,
        vfx_step1: float = 0.70,
        vfx_mid: float = 1.00,
        vfx_final: float = 1.00,
        mixed_step1: float = 0.90,
        mixed_mid: float = 1.00,
        mixed_final: float = 0.80,
    ):
        payload = {
            "flat_all_1_0": bool(flat_all_1_0),
            "curves": {
                LoRARole.MOTION: RoleScheduleCurve(motion_step1, motion_mid, motion_final),
                LoRARole.STYLE: RoleScheduleCurve(style_step1, style_mid, style_final),
                LoRARole.VFX: RoleScheduleCurve(vfx_step1, vfx_mid, vfx_final),
                LoRARole.MIXED: RoleScheduleCurve(mixed_step1, mixed_mid, mixed_final),
            },
        }
        return (payload,)


class UniversalLoRAHub:
    """Drop-in Architecture-Agnostic Multi-LoRA Stack Orchestrator (1 to 9 Labeled Slots).

    Plug any combination of Turbo/Distillation, Motion/Action, Style/Character, VFX/Detail,
    and Mixed LoRAs into ONE node with zero second model loaded, ~1s load time, Creator-Control
    unrestricted `-4.0..+4.0` sliders, automatic Tier-0 safety net, Two-Pass Streaming TIES +
    Distillation Null-Space + Anisotropic Ridge Alignment + Per-Role Live `sample_sigmas`
    Scheduling + Online Parallel-Trajectory Rejection & Channel-RMS Clamp.
    """

    @classmethod
    def INPUT_TYPES(cls):
        loras = _get_lora_choices()
        sidecars = _get_sidecar_choices()
        strength_cfg = {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (_PRESET_CHOICES, {"default": "balanced"}),
                # ⚡ Tier 0 Turbo / Distillation Slot (optional)
                "turbo_distill_lora": (loras, {"default": "none"}),
                "turbo_strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}),
                # 🎬 Motion / Action Slots (1–2)
                "motion_lora_1": (loras, {"default": "none"}),
                "motion_strength_1": ("FLOAT", strength_cfg),
                "motion_role_1": (_ROLE_CHOICES, {"default": "motion"}),
                "motion_lora_2": (loras, {"default": "none"}),
                "motion_strength_2": ("FLOAT", strength_cfg),
                "motion_role_2": (_ROLE_CHOICES, {"default": "motion"}),
                # 🎨 Style / Character Slots (1–3)
                "style_lora_1": (loras, {"default": "none"}),
                "style_strength_1": ("FLOAT", strength_cfg),
                "style_role_1": (_ROLE_CHOICES, {"default": "style"}),
                "style_lora_2": (loras, {"default": "none"}),
                "style_strength_2": ("FLOAT", strength_cfg),
                "style_role_2": (_ROLE_CHOICES, {"default": "style"}),
                "style_lora_3": (loras, {"default": "none"}),
                "style_strength_3": ("FLOAT", strength_cfg),
                "style_role_3": (_ROLE_CHOICES, {"default": "style"}),
                # ✨ VFX / Lighting / Detail Slots (1–2)
                "vfx_lora_1": (loras, {"default": "none"}),
                "vfx_strength_1": ("FLOAT", strength_cfg),
                "vfx_role_1": (_ROLE_CHOICES, {"default": "vfx"}),
                "vfx_lora_2": (loras, {"default": "none"}),
                "vfx_strength_2": ("FLOAT", strength_cfg),
                "vfx_role_2": (_ROLE_CHOICES, {"default": "vfx"}),
                # 🔀 Mixed / General Slot (optional, auto-detects role badge)
                "mixed_lora_1": (loras, {"default": "none"}),
                "mixed_strength_1": ("FLOAT", strength_cfg),
                "mixed_role_1": (_ROLE_CHOICES, {"default": "auto"}),
            },
            "optional": {
                "clip": ("CLIP",),
                "extra_lora_stack": ("LORA_HUB_STACK",),
                "schedule_override": ("LORA_HUB_SCHEDULE",),
                "dynamic_schedule": ("BOOLEAN", {"default": True}),
                "flat_schedule_1_0": ("BOOLEAN", {"default": False}),
                "nullspace_lambda": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "spectral_cap": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 4.0, "step": 0.05}),
                "mutual_ortho_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "trajectory_rejection": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "channel_rms_clamp": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 4.0, "step": 0.05}),
                "bridge_sidecar": (sidecars, {"default": "auto"}),
                "export_adapted_lora": ("BOOLEAN", {"default": False}),
                "export_filename": ("STRING", {"default": "adapted_stack.safetensors"}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("model", "clip", "hub_report")
    FUNCTION = "apply"
    CATEGORY = "loaders/UniversalLoRAHub"

    def apply(
        self,
        model,
        preset: str = "balanced",
        turbo_distill_lora: str = "none",
        turbo_strength: float = 1.0,
        motion_lora_1: str = "none",
        motion_strength_1: float = 1.0,
        motion_role_1: str = "motion",
        motion_lora_2: str = "none",
        motion_strength_2: float = 1.0,
        motion_role_2: str = "motion",
        style_lora_1: str = "none",
        style_strength_1: float = 1.0,
        style_role_1: str = "style",
        style_lora_2: str = "none",
        style_strength_2: float = 1.0,
        style_role_2: str = "style",
        style_lora_3: str = "none",
        style_strength_3: float = 1.0,
        style_role_3: str = "style",
        vfx_lora_1: str = "none",
        vfx_strength_1: float = 1.0,
        vfx_role_1: str = "vfx",
        vfx_lora_2: str = "none",
        vfx_strength_2: float = 1.0,
        vfx_role_2: str = "vfx",
        mixed_lora_1: str = "none",
        mixed_strength_1: float = 1.0,
        mixed_role_1: str = "auto",
        clip=None,
        extra_lora_stack=None,
        schedule_override=None,
        dynamic_schedule: bool = True,
        flat_schedule_1_0: bool = False,
        nullspace_lambda: float = -1.0,
        spectral_cap: float = -1.0,
        mutual_ortho_strength: float = -1.0,
        trajectory_rejection: float = -1.0,
        channel_rms_clamp: float = -1.0,
        bridge_sidecar: str = "auto",
        export_adapted_lora: bool = False,
        export_filename: str = "adapted_stack.safetensors",
    ):
        raw_slot_specs = [
            (turbo_distill_lora, turbo_strength, LoRARole.DISTILL, LoRARole.DISTILL),
            (motion_lora_1, motion_strength_1, LoRARole.MOTION, LoRARole(motion_role_1)),
            (motion_lora_2, motion_strength_2, LoRARole.MOTION, LoRARole(motion_role_2)),
            (style_lora_1, style_strength_1, LoRARole.STYLE, LoRARole(style_role_1)),
            (style_lora_2, style_strength_2, LoRARole.STYLE, LoRARole(style_role_2)),
            (style_lora_3, style_strength_3, LoRARole.STYLE, LoRARole(style_role_3)),
            (vfx_lora_1, vfx_strength_1, LoRARole.VFX, LoRARole(vfx_role_1)),
            (vfx_lora_2, vfx_strength_2, LoRARole.VFX, LoRARole(vfx_role_2)),
            (mixed_lora_1, mixed_strength_1, LoRARole.MIXED, LoRARole(mixed_role_1)),
        ]

        slots: list[LoRASlotInput] = []
        if isinstance(extra_lora_stack, list):
            slots.extend(extra_lora_stack)
        for lname, lstrength, srole, r_override in raw_slot_specs:
            if not lname or lname == "none" or abs(float(lstrength)) < 1e-6:
                continue
            sd, meta = _load_lora_file_and_meta(lname)
            if sd:
                slots.append(
                    LoRASlotInput(
                        name=os.path.basename(lname),
                        state_dict=sd,
                        strength=float(lstrength),
                        slot_role=srole,
                        role_override=r_override,
                        metadata=meta,
                    )
                )

        custom_curves = {}
        flat_sched = bool(flat_schedule_1_0)
        if isinstance(schedule_override, dict):
            custom_curves = dict(schedule_override.get("curves", {}))
            if schedule_override.get("flat_all_1_0"):
                flat_sched = True

        config = build_config(
            preset=preset,
            dynamic_schedule=bool(dynamic_schedule),
            flat_schedule_override=flat_sched,
            custom_curves=custom_curves,
            nullspace_lambda=_override_or_none(nullspace_lambda),
            spectral_cap=_override_or_none(spectral_cap),
            mutual_ortho_strength=_override_or_none(mutual_ortho_strength),
            trajectory_rejection=_override_or_none(trajectory_rejection),
            channel_rms_clamp=_override_or_none(channel_rms_clamp),
            sidecar_override=str(bridge_sidecar),
            use_ridge_sidecar=(str(bridge_sidecar) != "none"),
        )

        out_clip = _apply_clip_loras(clip, slots)
        export_path = _resolve_export_path(export_adapted_lora, export_filename)
        result = orchestrate_lora_stack(
            model=model,
            slots=slots,
            config=config,
            clip=out_clip,
            export_path=export_path,
        )
        return (result.model, result.clip, result.summary)


class UniversalLoRAFilter:
    """Companion Inline Chain Filter Node — Zero Workflow Rewiring!

    Drop right after ANY existing chain of stock `Load LoRA` / `DWDUltraFrameLoader` nodes.
    Reads `model.patches`, preserves Tier-0 distillation patches, strips the naive additive
    concept LoRA sum, extracts live Tier-0 SVD null-space, and applies the full Two-Pass
    Streaming TIES + Null-Space + Anisotropic Ridge + Per-Role `sample_sigmas` Scheduling +
    Online Parallel-Trajectory Rejection & Channel-RMS Clamp pipeline!
    """

    @classmethod
    def INPUT_TYPES(cls):
        sidecars = _get_sidecar_choices()
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (_PRESET_CHOICES, {"default": "balanced"}),
                "default_role": (["auto", "motion", "style", "vfx", "mixed"], {"default": "auto"}),
                "preserve_distill_patches": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "schedule_override": ("LORA_HUB_SCHEDULE",),
                "dynamic_schedule": ("BOOLEAN", {"default": True}),
                "flat_schedule_1_0": ("BOOLEAN", {"default": False}),
                "nullspace_lambda": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "spectral_cap": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 4.0, "step": 0.05}),
                "mutual_ortho_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "trajectory_rejection": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "channel_rms_clamp": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 4.0, "step": 0.05}),
                "bridge_sidecar": (sidecars, {"default": "auto"}),
                "export_adapted_lora": ("BOOLEAN", {"default": False}),
                "export_filename": ("STRING", {"default": "filtered_stack.safetensors"}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "filter_report")
    FUNCTION = "filter_chain"
    CATEGORY = "loaders/UniversalLoRAHub"

    def filter_chain(
        self,
        model,
        preset: str = "balanced",
        default_role: str = "auto",
        preserve_distill_patches: bool = True,
        schedule_override=None,
        dynamic_schedule: bool = True,
        flat_schedule_1_0: bool = False,
        nullspace_lambda: float = -1.0,
        spectral_cap: float = -1.0,
        mutual_ortho_strength: float = -1.0,
        trajectory_rejection: float = -1.0,
        channel_rms_clamp: float = -1.0,
        bridge_sidecar: str = "auto",
        export_adapted_lora: bool = False,
        export_filename: str = "filtered_stack.safetensors",
    ):
        custom_curves = {}
        flat_sched = bool(flat_schedule_1_0)
        if isinstance(schedule_override, dict):
            custom_curves = dict(schedule_override.get("curves", {}))
            if schedule_override.get("flat_all_1_0"):
                flat_sched = True

        config = build_config(
            preset=preset,
            dynamic_schedule=bool(dynamic_schedule),
            flat_schedule_override=flat_sched,
            custom_curves=custom_curves,
            nullspace_lambda=_override_or_none(nullspace_lambda),
            spectral_cap=_override_or_none(spectral_cap),
            mutual_ortho_strength=_override_or_none(mutual_ortho_strength),
            trajectory_rejection=_override_or_none(trajectory_rejection),
            channel_rms_clamp=_override_or_none(channel_rms_clamp),
            sidecar_override=str(bridge_sidecar),
            use_ridge_sidecar=(str(bridge_sidecar) != "none"),
        )

        export_path = _resolve_export_path(export_adapted_lora, export_filename)
        result = filter_model_patches(
            model=model,
            config=config,
            default_role=LoRARole(default_role),
            preserve_distill_patches=bool(preserve_distill_patches),
            export_path=export_path,
        )
        return (result.model, result.summary)


class UniversalLoRAStackBuilder:
    """Chainable 4-Slot Expansion Bus for 10–16+ LoRA Stacks.

    Connect one or more `UniversalLoRAStackBuilder` nodes into `UniversalLoRAHub.extra_lora_stack`
    so ALL stacked LoRAs run through ONE unified Two-Pass Streaming TIES + Null-Space + Mutual
    Orthogonalization + Proportional Spectral Budget pass!
    """

    @classmethod
    def INPUT_TYPES(cls):
        loras = _get_lora_choices()
        strength_cfg = {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}
        return {
            "required": {
                "lora_1": (loras, {"default": "none"}),
                "strength_1": ("FLOAT", strength_cfg),
                "role_1": (_ROLE_CHOICES, {"default": "auto"}),
                "lora_2": (loras, {"default": "none"}),
                "strength_2": ("FLOAT", strength_cfg),
                "role_2": (_ROLE_CHOICES, {"default": "auto"}),
                "lora_3": (loras, {"default": "none"}),
                "strength_3": ("FLOAT", strength_cfg),
                "role_3": (_ROLE_CHOICES, {"default": "auto"}),
                "lora_4": (loras, {"default": "none"}),
                "strength_4": ("FLOAT", strength_cfg),
                "role_4": (_ROLE_CHOICES, {"default": "auto"}),
            },
            "optional": {
                "prev_stack": ("LORA_HUB_STACK",),
            },
        }

    RETURN_TYPES = ("LORA_HUB_STACK",)
    RETURN_NAMES = ("lora_stack",)
    FUNCTION = "build_stack"
    CATEGORY = "loaders/UniversalLoRAHub"

    def build_stack(
        self,
        lora_1: str = "none",
        strength_1: float = 1.0,
        role_1: str = "auto",
        lora_2: str = "none",
        strength_2: float = 1.0,
        role_2: str = "auto",
        lora_3: str = "none",
        strength_3: float = 1.0,
        role_3: str = "auto",
        lora_4: str = "none",
        strength_4: float = 1.0,
        role_4: str = "auto",
        prev_stack=None,
    ):
        stack: list[LoRASlotInput] = list(prev_stack) if isinstance(prev_stack, list) else []
        for lname, lstrength, rstr in (
            (lora_1, strength_1, role_1),
            (lora_2, strength_2, role_2),
            (lora_3, strength_3, role_3),
            (lora_4, strength_4, role_4),
        ):
            if not lname or lname == "none" or abs(float(lstrength)) < 1e-6:
                continue
            sd, meta = _load_lora_file_and_meta(lname)
            if sd:
                role = LoRARole(rstr)
                stack.append(
                    LoRASlotInput(
                        name=os.path.basename(lname),
                        state_dict=sd,
                        strength=float(lstrength),
                        slot_role=role,
                        role_override=role,
                        metadata=meta,
                    )
                )
        return (stack,)


class UniversalLoRAABCompare:
    """In-ComfyUI Side-by-Side A/B Visual & Metrics Comparator (Naive Stack vs Universal LoRA Hub).

    Wire identical-seed outputs from a Naive `Load LoRA` chain (`baseline_images`) and from
    `UniversalLoRAHub` / `UniversalLoRAFilter` (`hub_images`) to produce labeled side-by-side
    comparison frames, an optional 4x diff/burnout heatmap, and a quantitative A/B report!
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "baseline_images": ("IMAGE",),
                "hub_images": ("IMAGE",),
                "label_a": ("STRING", {"default": "A: NAIVE ADDITIVE STACK"}),
                "label_b": ("STRING", {"default": "B: UNIVERSAL LORA HUB"}),
                "include_diff_heatmap": ("BOOLEAN", {"default": True}),
                "diff_gain": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 16.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("ab_comparison", "ab_report")
    FUNCTION = "compare"
    CATEGORY = "loaders/UniversalLoRAHub"

    def compare(
        self,
        baseline_images,
        hub_images,
        label_a: str = "A: NAIVE ADDITIVE STACK",
        label_b: str = "B: UNIVERSAL LORA HUB",
        include_diff_heatmap: bool = True,
        diff_gain: float = 4.0,
    ):
        side_by_side, report_md, _ = build_ab_comparison(
            baseline_images=baseline_images,
            hub_images=hub_images,
            label_a=label_a,
            label_b=label_b,
            include_diff_heatmap=bool(include_diff_heatmap),
            diff_gain=float(diff_gain),
        )
        return (side_by_side, report_md)


NODE_CLASS_MAPPINGS = {
    "UniversalLoRAHub": UniversalLoRAHub,
    "UniversalLoRAFilter": UniversalLoRAFilter,
    "UniversalLoRAStackBuilder": UniversalLoRAStackBuilder,
    "UniversalLoRAScheduleOverride": UniversalLoRAScheduleOverride,
    "UniversalLoRAABCompare": UniversalLoRAABCompare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UniversalLoRAHub": "Universal LoRA Hub (Multi-LoRA Stack Orchestrator)",
    "UniversalLoRAFilter": "Universal LoRA Filter (Inline Chain Optimizer)",
    "UniversalLoRAStackBuilder": "Universal LoRA Stack Builder (10+ Expansion Bus)",
    "UniversalLoRAScheduleOverride": "Universal LoRA Schedule Override (Custom Curves)",
    "UniversalLoRAABCompare": "Universal LoRA A/B Visual Compare (Naive vs Hub)",
}
