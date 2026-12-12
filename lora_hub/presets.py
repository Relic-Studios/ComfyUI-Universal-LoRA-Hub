"""Presets, role definitions, and Creator-Control proportional guard scaling.

Design principle:
  - Unrestricted strength sliders (-4.0 to +4.0).
  - Default safety guards scale *proportionally* with the user's requested strength
    so pushing a LoRA to 3.0 actually hits ~3x harder instead of being silently clipped flat.
  - Every guard has a direct 0.0 / OFF setting.
  - Explicit presets: `balanced`, `strict_safe`, `unleashed`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LoRARole(str, Enum):
    AUTO = "auto"
    DISTILL = "distill"
    MOTION = "motion"
    STYLE = "style"
    VFX = "vfx"
    MIXED = "mixed"


ROLE_BADGES: dict[LoRARole, str] = {
    LoRARole.DISTILL: "[DISTILL]",
    LoRARole.MOTION: "[MOTION]",
    LoRARole.STYLE: "[STYLE]",
    LoRARole.VFX: "[VFX]",
    LoRARole.MIXED: "[MIXED]",
    LoRARole.AUTO: "[AUTO]",
}


@dataclass(frozen=True)
class RoleScheduleCurve:
    """Three-anchor denoising schedule curve: Step 1 (high sigma) -> Mid -> Final (low sigma / high-res)."""

    step1: float
    mid: float
    final: float

    def blended_with_flat(self, flat_weight: float) -> "RoleScheduleCurve":
        """Blend toward flat (1.0, 1.0, 1.0) for standard 20-50 step schedules."""
        w = max(0.0, min(1.0, float(flat_weight)))
        inv = 1.0 - w
        return RoleScheduleCurve(
            step1=inv * self.step1 + w * 1.0,
            mid=inv * self.mid + w * 1.0,
            final=inv * self.final + w * 1.0,
        )


DEFAULT_ROLE_CURVES: dict[LoRARole, RoleScheduleCurve] = {
    LoRARole.DISTILL: RoleScheduleCurve(step1=1.00, mid=1.00, final=1.00),
    # Full 1.00 on Step 1 & Mid so combat, cuts, camera choreography & art style transform from Frame 1;
    # gentle taper ONLY on Stage-2 final pixel-decode step to keep edges/DWD head razor clean!
    LoRARole.MOTION: RoleScheduleCurve(step1=1.00, mid=1.00, final=0.55),
    LoRARole.STYLE: RoleScheduleCurve(step1=1.00, mid=1.00, final=0.85),
    LoRARole.VFX: RoleScheduleCurve(step1=0.70, mid=1.00, final=1.00),
    LoRARole.MIXED: RoleScheduleCurve(step1=0.90, mid=1.00, final=0.80),
}


@dataclass
class HubConfig:
    """Complete configuration for UniversalLoRAHub & UniversalLoRAFilter."""

    preset: str = "balanced"
    # Stage 2: Norm-preserving directional de-collision (rotates out collisions without shrinking energy!)
    nullspace_lambda: float = 0.50
    nullspace_rank: int = 16
    preserve_norm_after_projection: bool = True
    protect_trajectory_layers: bool = True
    preserve_attention_motion: bool = False
    anisotropic_align: bool = True
    use_ridge_sidecar: bool = True
    sidecar_override: str = "auto"
    ties_enabled: bool = True
    ties_density: float = 0.85
    auto_strength: bool = True
    mutual_ortho_strength: float = 0.50
    # `spectral_cap` = Pythagorean orthogonal-sum budget multiplier (`1.0 * sqrt(sum_i s_i^2)` in balanced):
    # preserves 100% of independent LoRA amplitude while stripping ONLY constructive-collision blowout!
    spectral_cap: float = 1.05
    # Stage 3: Live step scheduling
    dynamic_schedule: bool = True
    flat_schedule_override: bool = False
    custom_curves: dict[LoRARole, RoleScheduleCurve] = field(default_factory=dict)
    # Stage 4: Deadzone overshoot-only stability controller (100% transparent on normal signal!)
    trajectory_rejection: float = 0.45
    trajectory_deadzone: float = 0.25
    channel_rms_clamp: float = 2.20
    # Memory & streaming
    streaming_chunk_rows: int = 512
    free_vram_between_passes: bool = True


PRESET_CONFIGS: dict[str, dict[str, object]] = {
    "balanced": {
        "nullspace_lambda": 0.50,
        "nullspace_rank": 16,
        "preserve_norm_after_projection": True,
        "protect_trajectory_layers": True,
        "preserve_attention_motion": False,
        "anisotropic_align": True,
        "use_ridge_sidecar": True,
        "ties_enabled": True,
        "ties_density": 0.85,
        "auto_strength": True,
        "mutual_ortho_strength": 0.50,
        "spectral_cap": 1.05,
        "dynamic_schedule": True,
        "trajectory_rejection": 0.45,
        "trajectory_deadzone": 0.25,
        "channel_rms_clamp": 2.20,
    },
    "video_motion": {
        # Video Motion-Preserving Anti-Corruption: preserves 100% of attention-layer camera/motion
        # vectors (skips TIES, nullspace, mutual-ortho, anisotropic-align, and early-block attenuation
        # on attention layers) while running FULL anti-corruption de-collision on MLP/FFN texture layers
        # plus proportional spectral cap and Stage-4 deadzone velocity/RMS clamps across ALL layers.
        "nullspace_lambda": 0.45,
        "nullspace_rank": 16,
        "preserve_norm_after_projection": True,
        "protect_trajectory_layers": True,
        "preserve_attention_motion": True,
        "anisotropic_align": True,
        "use_ridge_sidecar": True,
        "ties_enabled": True,
        "ties_density": 0.85,
        "auto_strength": True,
        "mutual_ortho_strength": 0.40,
        "spectral_cap": 1.15,
        "dynamic_schedule": True,
        "trajectory_rejection": 0.45,
        "trajectory_deadzone": 0.30,
        "channel_rms_clamp": 2.20,
    },
    "strict_safe": {
        "nullspace_lambda": 0.70,
        "nullspace_rank": 24,
        "preserve_norm_after_projection": True,
        "protect_trajectory_layers": True,
        "anisotropic_align": True,
        "use_ridge_sidecar": True,
        "ties_enabled": True,
        "ties_density": 0.75,
        "auto_strength": True,
        "mutual_ortho_strength": 0.70,
        "spectral_cap": 0.90,
        "dynamic_schedule": True,
        "trajectory_rejection": 0.65,
        "trajectory_deadzone": 0.15,
        "channel_rms_clamp": 1.50,
    },
    "unleashed": {
        # Creator Control First: disables energy clamps & auto-strength so 2.5-4.0 pushes hit full force,
        # while still preserving Tier 0 Turbo load ordering & optional dynamic scheduling.
        "nullspace_lambda": 0.0,
        "nullspace_rank": 16,
        "preserve_norm_after_projection": False,
        "protect_trajectory_layers": False,
        "anisotropic_align": False,
        "use_ridge_sidecar": True,
        "ties_enabled": False,
        "ties_density": 1.0,
        "auto_strength": False,
        "mutual_ortho_strength": 0.0,
        "spectral_cap": 0.0,
        "dynamic_schedule": True,
        "trajectory_rejection": 0.0,
        "trajectory_deadzone": 0.0,
        "channel_rms_clamp": 0.0,
    },
}


def build_config(preset: str = "balanced", **overrides: object) -> HubConfig:
    """Create a HubConfig from a named preset plus explicit user overrides.

    Any override whose value is `None` leaves the preset value intact.
    """
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {sorted(PRESET_CONFIGS)}.")
    params = dict(PRESET_CONFIGS[preset])
    params["preset"] = preset
    for k, v in overrides.items():
        if v is not None and hasattr(HubConfig, k):
            params[k] = v
    return HubConfig(**params)


def proportional_guard_scale(requested_strengths: list[float]) -> float:
    """Return proportional intensity multiplier >= 1.0 derived from user-requested strengths.

    - If all LoRAs are <= 1.0 (e.g. eight stacked 0.8 LoRAs), returns 1.0 so the combined
      stack budget still protects against 8-LoRA contrast blowout.
    - If the user intentionally pushes a LoRA to 3.0, returns 3.0 so spectral_cap and
      channel_rms_clamp scale proportionally instead of silently nanny-clamping 3.0 down to 1.0!
    """
    if not requested_strengths:
        return 1.0
    max_abs = max(abs(float(s)) for s in requested_strengths)
    return max(1.0, max_abs)
