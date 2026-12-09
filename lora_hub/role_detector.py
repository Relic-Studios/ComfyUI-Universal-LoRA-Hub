"""Stage 1 — Labeled Role Slots + Hard Structural Safety Net & Conflict Guard.

Provides:
  1. Hard structural Turbo/Distillation detection (`dwd_*` keys, full-weight `set` / `comfy_quant`
     tensors, or dominant `adaln`/`time_embed` deltas) that auto-promotes mis-slotted Turbo
     adapters to Tier 0 `[DISTILL]` with a clear console note so they can never break the trajectory.
  2. Automatic role detection (`[DISTILL]`, `[MOTION]`, `[STYLE]`, `[VFX]`, `[MIXED]`) from
     weight structure + filename/metadata hints when a slot is left on `auto`.
  3. Tier-0 conflict guard detecting when two conflicting step-distillation adapters are enabled
     simultaneously and resolving cleanly with a warning.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch

from .key_mapper import LORA_COMPANION_SUFFIXES, LORA_SUFFIX_PAIRS
from .presets import LoRARole, ROLE_BADGES

_DISTILL_STRUCTURAL_TOKENS = (
    "dwd_",
    "dwd_head",
    "comfy_quant",
    "scale_weight",
    "weight_scale",
)

_TIME_MODULATION_TOKENS = (
    "adaln",
    "time_embed",
    "timestep",
    "temb",
    "t_embedder",
    "guidance_in",
    "norm_out.linear",
)

_DISTILL_NAME_HINTS = (
    "dwd",
    "ultraframe",
    "lightning",
    "causvid",
    "hyper",
    "dmd2",
    "dmd",
    "lcm",
    "turbo",
    "lcm_lora",
    "4step",
    "2step",
    "8step",
    "anyflow",
    "pcm",
    "tcd",
    "accvideo",
    "self_forcing",
    "lightx2v",
)

_MOTION_NAME_HINTS = (
    "motion",
    "action",
    "combat",
    "sakuga",
    "camera",
    "physics",
    "dance",
    "fight",
    "kinetic",
    "zoom",
    "pan",
    "orbit",
    "dolly",
    "speed",
    "dasiwa",
    "choreo",
    "walk",
    "run",
)

_VFX_NAME_HINTS = (
    "vfx",
    "light",
    "lighting",
    "detail",
    "detailer",
    "realism",
    "grain",
    "spark",
    "strobe",
    "flash",
    "glow",
    "bloom",
    "fire",
    "smoke",
    "lens",
    "bokeh",
    "sharp",
    "texture",
    "slider",
    "contrast",
    "crown",
)

_STYLE_NAME_HINTS = (
    "style",
    "anime",
    "char",
    "character",
    "portrait",
    "face",
    "cel",
    "oil",
    "watercolor",
    "cyberpunk",
    "noir",
    "ghibli",
    "mappa",
    "ufotable",
    "trigger",
    "comic",
    "manga",
    "pixel",
    "cinematic",
)


@dataclass
class RoleInspection:
    """Result of inspecting a LoRA's structure and metadata."""

    detected_role: LoRARole
    effective_role: LoRARole
    auto_promoted_to_distill: bool
    is_full_adapter: bool
    reason: str
    badge: str


def _has_lora_roots(sd: dict[str, torch.Tensor]) -> tuple[set[str], list[str]]:
    """Separate LoRA roots from non-LoRA (full-weight / quantized / head) keys."""
    lora_roots: set[str] = set()
    for k in sd:
        for suf_a, suf_b in LORA_SUFFIX_PAIRS:
            if k.endswith(suf_a):
                root = k[: -len(suf_a)]
                if root + suf_b in sd:
                    lora_roots.add(root)
                    break

    full_keys: list[str] = []
    for k in sd:
        matched_lora = False
        for suf in LORA_COMPANION_SUFFIXES:
            if k.endswith(suf) and k[: -len(suf)] in lora_roots:
                matched_lora = True
                break
        if not matched_lora:
            full_keys.append(k)
    return lora_roots, full_keys


def _structural_distill_check(
    sd: dict[str, torch.Tensor],
) -> tuple[bool, bool, str]:
    """Hard structural safety check for Turbo / Distillation adapters.

    Returns `(is_distill, is_full_adapter, reason)`.
    Triggers when ANY of:
      1. `dwd_*` head / Zero-VAE keys exist.
      2. Quantized full-weight tensors (`comfy_quant` / full `set` weights alongside or without LoRA) exist.
      3. Timestep / AdaLN modulation layers (`adaln`, `time_embed`, `guidance_in`) carry a dominant
         share of the adapter's delta energy (>= 35% of sampled Frobenius energy).
    """
    keys = list(sd.keys())
    if not keys:
        return False, False, ""

    low_keys = [k.lower() for k in keys]
    if any("dwd_" in lk or "dwd_head" in lk for lk in low_keys):
        return True, True, "structural: contains dwd_* Zero-VAE / DWD head tensors"

    if any(lk.endswith(".comfy_quant") for lk in low_keys):
        return True, True, "structural: contains comfy_quant full-weight adapter tensors"

    lora_roots, full_keys = _has_lora_roots(sd)
    # Significant non-LoRA 2D weight tensors (e.g. full-weight distillation replacement layers)
    full_2d = [k for k in full_keys if k.endswith(".weight") and sd[k].ndim == 2]
    if len(full_2d) >= 4:
        return True, True, f"structural: contains {len(full_2d)} full-weight replacement tensors"

    # Measure energy share in time/adaln modulation layers vs total LoRA energy
    if lora_roots:
        time_energy = 0.0
        total_energy = 0.0
        for root in lora_roots:
            low_r = root.lower()
            pair_a = pair_b = None
            for sa, sb in LORA_SUFFIX_PAIRS:
                if root + sa in sd and root + sb in sd:
                    pair_a, pair_b = sd[root + sa], sd[root + sb]
                    break
            if pair_a is None or pair_b is None:
                continue
            try:
                e = float(pair_a.detach().float().norm().item()) * float(pair_b.detach().float().norm().item())
            except Exception:
                continue
            total_energy += e
            if any(tok in low_r for tok in _TIME_MODULATION_TOKENS):
                time_energy += e

        if total_energy > 1e-8 and (time_energy / total_energy) >= 0.35:
            pct = 100.0 * time_energy / total_energy
            return True, False, f"structural: dominant adaln/time_embed energy ({pct:.1f}%)"

    return False, False, ""


def inspect_lora_role(
    lora_sd: dict[str, torch.Tensor],
    name: str = "",
    slot_role: LoRARole = LoRARole.AUTO,
    explicit_override: LoRARole = LoRARole.AUTO,
    metadata: dict[str, Any] | None = None,
) -> RoleInspection:
    """Inspect a LoRA and determine its effective role with the unbreakable Tier-0 safety net.

    Precedence:
      1. Hard structural safety net: ALWAYS promotes structural Turbo/Distill adapters (`dwd_*`,
         `comfy_quant`, full-weight `set` adapters, or dominant `adaln`/`time_embed` deltas) to
         Tier 0 `[DISTILL]` even if dropped into a Motion/Style/VFX slot!
      2. Explicit manual override (`explicit_override != AUTO`).
      3. Labeled slot role (`slot_role != AUTO`).
      4. Auto-detection from name/metadata + layer distribution (`attn` vs `mlp`/depth).
    """
    is_struct_distill, is_full_adapter, struct_reason = _structural_distill_check(lora_sd)
    requested_role = explicit_override if explicit_override != LoRARole.AUTO else slot_role

    if is_struct_distill:
        promoted = requested_role not in (LoRARole.AUTO, LoRARole.DISTILL)
        if promoted:
            logging.warning(
                "[UniversalLoRAHub] Safety Net: Auto-promoted '%s' from %s -> [DISTILL] Tier 0 (%s).",
                name or "unnamed_lora",
                ROLE_BADGES[requested_role],
                struct_reason,
            )
        return RoleInspection(
            detected_role=LoRARole.DISTILL,
            effective_role=LoRARole.DISTILL,
            auto_promoted_to_distill=promoted,
            is_full_adapter=is_full_adapter,
            reason=struct_reason,
            badge=ROLE_BADGES[LoRARole.DISTILL],
        )

    # Filename + metadata heuristic detection
    stem = os.path.basename(name or "").lower()
    meta_blob = " ".join(str(v).lower() for v in (metadata or {}).values())
    text = f"{stem} {meta_blob}"

    detected = _detect_role_from_hints_and_weights(text, lora_sd)

    # Filename-based distill adapter dropped into an auto slot gets DISTILL; if user explicitly
    # placed a non-structural LoRA into a labeled slot, honor their slot label (Creator Control First!)
    if requested_role != LoRARole.AUTO:
        effective = requested_role
        reason = f"slot/override={effective.value} (auto-detected={detected.value})"
    else:
        effective = detected
        reason = f"auto-detected={detected.value}"

    return RoleInspection(
        detected_role=detected,
        effective_role=effective,
        auto_promoted_to_distill=False,
        is_full_adapter=is_full_adapter,
        reason=reason,
        badge=ROLE_BADGES[effective],
    )


def _detect_role_from_hints_and_weights(text: str, lora_sd: dict[str, torch.Tensor]) -> LoRARole:
    """Infer role from filename/metadata tokens and fallback to structural attention/MLP ratio."""
    if any(tok in text for tok in _DISTILL_NAME_HINTS):
        return LoRARole.DISTILL
    if any(tok in text for tok in _MOTION_NAME_HINTS):
        return LoRARole.MOTION
    if any(tok in text for tok in _VFX_NAME_HINTS):
        return LoRARole.VFX
    if any(tok in text for tok in _STYLE_NAME_HINTS):
        return LoRARole.STYLE

    # Fallback: examine attention vs MLP / late-block bias
    lora_roots, _ = _has_lora_roots(lora_sd)
    if not lora_roots:
        return LoRARole.MIXED

    attn_count = sum(1 for r in lora_roots if any(t in r.lower() for t in ("attn", "to_q", "to_k", "to_v", "qkv")))
    mlp_count = sum(1 for r in lora_roots if any(t in r.lower() for t in ("mlp", "ff.", "fc1", "fc2", "feed_forward")))
    total = max(1, len(lora_roots))
    if attn_count / total >= 0.80:
        return LoRARole.MOTION
    if mlp_count / total >= 0.75:
        return LoRARole.VFX
    return LoRARole.STYLE


def resolve_tier0_conflicts(
    distill_items: list[tuple[str, RoleInspection, float]],
) -> tuple[list[int], list[str]]:
    """Detect if multiple conflicting step-distillation adapters are enabled simultaneously.

    Returns `(keep_indices, warnings)`. Keeps the highest-priority Tier 0 adapter (full/DWD
    adapters take precedence over LoRA-only turbo adapters, then first slot order) and drops
    conflicting duplicate step-distillation adapters cleanly with an actionable warning.
    """
    if len(distill_items) <= 1:
        return list(range(len(distill_items))), []

    # Prefer full/DWD adapter over LoRA-only distill adapter; tie-break by slot order
    ranked = sorted(
        range(len(distill_items)),
        key=lambda i: (0 if distill_items[i][1].is_full_adapter else 1, i),
    )
    winner = ranked[0]
    winner_name = distill_items[winner][0]
    warnings: list[str] = []
    for loser in ranked[1:]:
        loser_name = distill_items[loser][0]
        msg = (
            f"[UniversalLoRAHub] Tier-0 Conflict Guard: Multiple step-distillation adapters detected "
            f"('{winner_name}' and '{loser_name}'). Keeping '{winner_name}' as primary Tier-0 trajectory "
            f"and skipping conflicting distillation adapter '{loser_name}'."
        )
        logging.warning(msg)
        warnings.append(msg)
    return [winner], warnings
