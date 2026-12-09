"""Stage 3 — Per-Role Live Stage-Aware Scheduling (Auto-Matched to Live `sample_sigmas`).

Inspects at runtime on every `APPLY_MODEL` call:
  - Live `sample_sigmas` (handles BOTH single-stage schedules ending at `0.0` AND real ComfyUI
    two-stage split schedules like `2+1` / `3+1` / `8+3`, where Stage 1 ends at a non-zero split
    sigma like `[0.9965, 0.9656, 0.9045, 0.7270]` and Stage 2 runs `[0.7270, 0.0]`!)
  - Live `x.shape` (supports 4D image latents, 5D video latents, AND ComfyUI AV `NestedTensor` /
    `(video, audio)` tuples used by MiniMax H3 and LTX-2!)
  - CFG mode (`cond_or_uncond` length)
  - `model.additional_models` / `model_options` (e.g. Zero-VAE DWD head)

Automatically adapts across:
  - `1+1` (2 steps), `2+1` (3 steps), `3+1` (4 steps), `4-step` distilled schedules -> full per-role curves
  - `8+3` / `8-step` medium distilled schedules -> smoothly blended mid-steepness curves
  - `20-50 step` standard schedules -> smooth fallback to near-flat curves (0.85..1.0)
  - Full manual override / flat `1.0` support (zero black-box lock-in).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .presets import DEFAULT_ROLE_CURVES, HubConfig, LoRARole, RoleScheduleCurve


@dataclass
class LiveStepContext:
    """Snapshot of the live denoising state inspected inside `APPLY_MODEL`."""

    sigma: float
    total_steps: int  # 0 if unknown
    step_index: int  # 0-based index into active schedule
    progress: float  # normalized 0.0 (start/highest sigma) -> 1.0 (end/lowest sigma)
    is_stage2_highres: bool
    is_stage1_split: bool  # True when sample_sigmas ends at non-zero split sigma (e.g. 2+1 / 3+1 Stage 1)
    is_cfg: bool
    has_dwd_head: bool
    schedule_regime: str  # "few_step" | "medium_step" | "standard_multistep"


def _extract_primary_spatial_elements(x: Any) -> int:
    """Safely extract spatial H*W from 4D image, 5D video, tuple/list `(video, audio)`, or ComfyUI `NestedTensor`."""
    if isinstance(x, (tuple, list)) and len(x) > 0:
        return _extract_primary_spatial_elements(x[0])
    # ComfyUI NestedTensor (MiniMax H3 / LTX-2 joint AV) implements .unbind() or .tensors
    if hasattr(x, "tensors") and isinstance(x.tensors, (tuple, list)) and len(x.tensors) > 0:
        return _extract_primary_spatial_elements(x.tensors[0])
    if isinstance(x, torch.Tensor):
        if getattr(x, "is_nested", False):
            try:
                parts = x.unbind()
                if parts:
                    return _extract_primary_spatial_elements(parts[0])
            except Exception:
                return 0
        if x.ndim >= 4:
            return int(x.shape[-2] * x.shape[-1])
    return 0


def _extract_scalar_sigma(t: Any) -> float:
    """Extract primary video/image sigma cleanly from scalar, 1D tensor, or AV NestedTensor/tuple `t`."""
    if isinstance(t, (tuple, list)) and len(t) > 0:
        return _extract_scalar_sigma(t[0])
    if hasattr(t, "tensors") and isinstance(t.tensors, (tuple, list)) and len(t.tensors) > 0:
        return _extract_scalar_sigma(t.tensors[0])
    if isinstance(t, torch.Tensor):
        if getattr(t, "is_nested", False):
            try:
                parts = t.unbind()
                if parts:
                    return _extract_scalar_sigma(parts[0])
            except Exception:
                pass
        return float(t.flatten()[0].detach().float().item())
    return float(t)


class LiveScheduleTracker:
    """Stateful per-model tracker handling single-stage AND real two-stage (`2+1`, `3+1`, `8+3`) pipelines."""

    def __init__(self, config: HubConfig) -> None:
        self.config = config
        self._last_spatial_elements: int | None = None
        self._stage2_latched: bool = False
        self._last_sigma: float | None = None

    def _detect_dwd_head(self, model_patcher: Any) -> bool:
        additional = getattr(model_patcher, "additional_models", None) or {}
        if any("dwd" in str(k).lower() for k in additional):
            return True
        opts = getattr(model_patcher, "model_options", None) or {}
        topts = opts.get("transformer_options", {}) or {}
        if any("dwd" in str(k).lower() for k in topts):
            return True
        return False

    def inspect(
        self,
        model_patcher: Any,
        x: Any,
        t: Any,
        kwargs: dict[str, Any],
    ) -> LiveStepContext:
        sigma_val = _extract_scalar_sigma(t)

        # Reset Stage 2 latch when a fresh generation begins (sigma jumps back up significantly)
        if self._last_sigma is not None and sigma_val > self._last_sigma + 0.15:
            self._stage2_latched = False
            self._last_spatial_elements = None

        # Detect Stage 1 low-res -> Stage 2 high-res spatial jump from x.shape (4D, 5D, or AV NestedTensor)
        spatial_elems = _extract_primary_spatial_elements(x)
        if self._last_spatial_elements is not None and spatial_elems > int(self._last_spatial_elements * 1.25):
            self._stage2_latched = True
        if spatial_elems > 0:
            self._last_spatial_elements = spatial_elems

        self._last_sigma = sigma_val

        c_dict = kwargs.get("c", {}) if isinstance(kwargs.get("c"), dict) else {}
        topts = kwargs.get("transformer_options") or c_dict.get("transformer_options") or {}
        sample_sigmas = topts.get("sample_sigmas")
        cond_or_uncond = topts.get("cond_or_uncond")
        is_cfg = isinstance(cond_or_uncond, (list, tuple)) and len(cond_or_uncond) > 1
        has_dwd = self._detect_dwd_head(model_patcher)

        total_steps = 0
        step_idx = 0
        progress = 0.5
        is_stage1_split = False
        inferred_stage2_refine = False

        if isinstance(sample_sigmas, torch.Tensor) and sample_sigmas.numel() >= 2:
            sig_list = sample_sigmas.detach().float().flatten()
            # In ComfyUI SamplerCustomAdvanced, `sample_sigmas` ALWAYS has length N_steps + 1:
            # sig_list[:-1] are the N_steps active start sigmas, sig_list[-1] is the end sigma
            # (0.0 for full/Stage-2 passes, or > 0.05 e.g. 0.727 for Stage-1 split passes!).
            end_sigma = float(sig_list[-1].item())
            active_sigmas = sig_list[:-1]
            total_steps = max(1, int(active_sigmas.numel()))
            diffs = (active_sigmas - sigma_val).abs()
            step_idx = int(torch.argmin(diffs).item())

            if end_sigma > 0.05:
                # Real two-stage Stage 1 pass (e.g. 2+1 `[0.9965, 0.9404, 0.7198]` or 3+1 `[0.9965, 0.9656, 0.9045, 0.7270]`)
                is_stage1_split = True
                # Stage 1 covers [step 0 .. N-1] of an (N + 1)-step trajectory (Stage 2 is the final step)
                progress = float(step_idx) / float(max(1, total_steps))
            else:
                # Ends at 0.0: either a full single-stage schedule OR a 1-step Stage-2 refine pass (`[0.727, 0.0]`)
                start_sigma = float(active_sigmas[0].item())
                if total_steps == 1 and start_sigma < 0.88:
                    # Resumed or direct 1-step Stage-2 refine pass even without prior Stage-1 state!
                    inferred_stage2_refine = True
                    progress = 1.0
                elif total_steps > 1:
                    progress = float(step_idx) / float(total_steps - 1)
                else:
                    progress = 1.0 if self._stage2_latched else 0.0
        else:
            if sigma_val <= 1.05:
                progress = max(0.0, min(1.0, 1.0 - sigma_val))
            else:
                progress = max(0.0, min(1.0, 1.0 - (sigma_val / 14.65)))
            total_steps = 4 if (has_dwd or self._stage2_latched) else 0

        is_stage2 = self._stage2_latched or inferred_stage2_refine

        if total_steps == 0:
            regime = "few_step" if (has_dwd or is_stage2) else "medium_step"
        elif total_steps <= 6:
            regime = "few_step"
        elif total_steps <= 14:
            regime = "medium_step"
        else:
            regime = "standard_multistep"

        return LiveStepContext(
            sigma=sigma_val,
            total_steps=total_steps,
            step_index=step_idx,
            progress=progress,
            is_stage2_highres=is_stage2,
            is_stage1_split=is_stage1_split,
            is_cfg=is_cfg,
            has_dwd_head=has_dwd,
            schedule_regime=regime,
        )

    def role_multiplier(self, role: LoRARole, ctx: LiveStepContext) -> float:
        """Compute exact multiplier for `role` at the current denoising step."""
        if role == LoRARole.DISTILL:
            return 1.0
        if not self.config.dynamic_schedule or self.config.flat_schedule_override:
            return 1.0

        curve = self.config.custom_curves.get(role) or DEFAULT_ROLE_CURVES.get(role, DEFAULT_ROLE_CURVES[LoRARole.MIXED])

        has_custom = role in self.config.custom_curves
        if not has_custom:
            if ctx.schedule_regime == "standard_multistep":
                curve = curve.blended_with_flat(0.85)
            elif ctx.schedule_regime == "medium_step":
                curve = curve.blended_with_flat(0.35)

        # Stage 2 high-res refine (e.g. 2+1 / 3+1 / 8+3 final pass) anchors cleanly to `curve.final`!
        if ctx.is_stage2_highres:
            return float(curve.final)

        # Real two-stage Stage 1 (`is_stage1_split=True`): Step 0 -> curve.step1, Steps 1..N-1 -> curve.mid!
        # (Never prematurely drops to curve.final during Stage 1 because Stage 2 is the final pass!)
        if ctx.is_stage1_split and ctx.schedule_regime in ("few_step", "medium_step"):
            if ctx.step_index == 0:
                return float(curve.step1)
            return float(curve.mid)

        # Single-stage few-step schedule (e.g. 4-step `[0.96, 0.72, 0.48, 0.25, 0.0]`):
        if ctx.total_steps >= 2 and ctx.schedule_regime == "few_step":
            if ctx.step_index == 0:
                return float(curve.step1)
            if ctx.step_index >= ctx.total_steps - 1:
                return float(curve.final)
            return float(curve.mid)

        # Piecewise-linear interpolation along normalized progress [0.0 -> 0.5 -> 1.0]
        p = max(0.0, min(1.0, ctx.progress))
        if p <= 0.15:
            return float(curve.step1)
        if p < 0.45:
            alpha = (p - 0.15) / 0.30
            return float((1.0 - alpha) * curve.step1 + alpha * curve.mid)
        if p <= 0.78:
            return float(curve.mid)
        alpha = (p - 0.78) / 0.22
        return float((1.0 - alpha) * curve.mid + alpha * curve.final)
