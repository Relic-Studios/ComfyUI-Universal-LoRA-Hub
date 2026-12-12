"""High-level 4-Stage Multi-LoRA Stack Orchestrator, Inline Chain Filter, and 1-Click Exporter.

Ties together:
  - Stage 1: Labeled Role Slots + Structural Tier-0 Auto-Promotion & Conflict Guard
  - Stage 2: Tier-0 First Ordering + Live `model.patches` SVD + Two-Pass Streaming TIES +
             Distillation Null-Space + Source-Free Anisotropic / Silent Ridge Sidecar +
             Mutual Orthogonalization + Proportional Spectral Budget
  - Stage 3: Per-Role Live `sample_sigmas` / `x.shape` Stage-Aware Scheduling
  - Stage 4: Live Runtime Stability Controller (Parallel-Trajectory Rejection + Channel-RMS Clamp)
"""
from __future__ import annotations

import logging
import os
import pathlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch

try:
    from safetensors.torch import save_file as _save_safetensors
except Exception:  # pragma: no cover
    _save_safetensors = None

try:
    import comfy.sd as _comfy_sd
except Exception:  # pragma: no cover
    _comfy_sd = None

from .key_mapper import (
    LORA_COMPANION_SUFFIXES,
    LORA_SUFFIX_PAIRS,
    build_model_key_map,
    canonical_layer_name,
    compute_model_fingerprint,
    detect_architecture,
    parse_lora_state_dict,
    total_block_count,
)
from .math_ops import (
    LayerOpItem,
    StreamingPass1Report,
    execute_pass2_streaming_decollision,
    layer_multiplier_for_role,
    resolve_compute_device,
    run_pass1_streaming_analysis,
    safe_storage_dtype,
)
from .patch_extractor import (
    ExtractedConceptPatch,
    extract_live_distill_subspaces,
    get_base_weight,
    make_lora_patch_value,
    split_and_strip_model_patches,
)
from .presets import HubConfig, LoRARole, ROLE_BADGES
from .role_detector import RoleInspection, inspect_lora_role, resolve_tier0_conflicts
from .runtime_hooks import install_runtime_controller
from .sidecar import discover_sidecar_path, load_sidecar_state_dict


# Lightweight LRU cache for Stage-2 aligned ops (keyed by model fingerprint, patches, Stage-2 config, and LoRA stack).
# Prevents re-running Stage-2 alignment when the user toggles `export_adapted_lora`, changes Stage-3/4 knobs, or re-queues!
_STAGE2_CACHE: OrderedDict[tuple[Any, ...], tuple[StreamingPass1Report, list[LayerOpItem], dict[str, int], int, pathlib.Path | None]] = OrderedDict()
_STAGE2_CACHE_MAX = 2


def clear_stage2_cache() -> None:
    """Clear the Stage-2 aligned-ops LRU cache (useful for tests or freeing RAM)."""
    _STAGE2_CACHE.clear()


def _stage2_config_signature(config: HubConfig) -> tuple[Any, ...]:
    """Tuple of ONLY the Stage-2 math settings (Stage-3/4 runtime knobs & export flags do NOT invalidate Stage-2!)."""
    return (
        config.preset,
        bool(config.auto_strength),
        bool(config.ties_enabled),
        round(float(config.ties_density), 6),
        round(float(config.nullspace_lambda), 6),
        int(config.nullspace_rank),
        bool(config.use_ridge_sidecar),
        str(config.sidecar_override),
        bool(config.anisotropic_align),
        round(float(config.mutual_ortho_strength), 6),
        round(float(config.spectral_cap), 6),
        bool(config.protect_trajectory_layers),
        bool(config.preserve_attention_motion),
        bool(config.preserve_norm_after_projection),
        int(config.streaming_chunk_rows),
    )


def _tensor_quick_sig(t: torch.Tensor) -> tuple[Any, ...]:
    flat = t.detach().reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return (tuple(t.shape), 0.0)
    step = max(1, n // 16)
    s = float(flat[::step][:16].float().sum().item())
    return (tuple(t.shape), round(s, 5))


def _state_dict_quick_signature(sd: dict[str, torch.Tensor]) -> tuple[Any, ...]:
    if not sd:
        return (0,)
    keys = sorted(sd.keys())
    n = len(keys)
    pick_idxs = sorted({0, n // 2, n - 1})
    samples = []
    for pi in pick_idxs:
        k = keys[pi]
        v = sd[k]
        if isinstance(v, torch.Tensor):
            samples.append((k, _tensor_quick_sig(v)))
        else:
            samples.append((k, str(type(v))))
    return (n, tuple(samples))


def _model_patches_signature(model: Any) -> tuple[Any, ...]:
    uuid = getattr(model, "patches_uuid", None)
    patches = getattr(model, "patches", None)
    patch_cnt = sum(len(v) for v in patches.values()) if isinstance(patches, dict) else 0
    return (str(uuid) if uuid is not None else None, patch_cnt)


def _stage2_cache_get(key: tuple[Any, ...]):
    hit = _STAGE2_CACHE.get(key)
    if hit is not None:
        _STAGE2_CACHE.move_to_end(key)
    return hit


def _stage2_cache_put(
    key: tuple[Any, ...],
    value: tuple[StreamingPass1Report, list[LayerOpItem], dict[str, int], int, pathlib.Path | None],
) -> None:
    _STAGE2_CACHE[key] = value
    _STAGE2_CACHE.move_to_end(key)
    while len(_STAGE2_CACHE) > _STAGE2_CACHE_MAX:
        _STAGE2_CACHE.popitem(last=False)


@dataclass
class LoRASlotInput:
    """One active LoRA slot supplied to `orchestrate_lora_stack`."""

    name: str
    state_dict: dict[str, torch.Tensor]
    strength: float = 1.0
    slot_role: LoRARole = LoRARole.AUTO
    role_override: LoRARole = LoRARole.AUTO
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestrationResult:
    """Outputs & rich diagnostics from running the 4-stage pipeline."""

    model: Any
    clip: Any
    architecture: str
    fingerprint: str
    elapsed_sec: float
    inspections: list[tuple[str, RoleInspection, float]]
    warnings: list[str]
    pass1_report: StreamingPass1Report | None
    pass2_counters: dict[str, int]
    processed_ops: list[LayerOpItem]
    sidecar_used: str | None
    exported_path: str | None
    summary: str


def _dequantize_comfy_quant_group(
    layer_name: str,
    full_sd: dict[str, torch.Tensor],
    diff_model: Any,
) -> torch.Tensor | None:
    """Safely dequantize a ComfyUI `comfy_quant` (e.g. DWD INT8 ConvRot) layer if ComfyUI ops are available."""
    try:
        import comfy.ops
        import comfy.utils

        old = comfy.utils.get_attr(diff_model, layer_name)
        linear = comfy.ops.mixed_precision_ops().Linear(old.in_features, old.out_features, bias=False, device="cpu")
        sub_sd = {
            k[len(layer_name) + 1 :]: full_sd.pop(k)
            for k in list(full_sd)
            if k.rpartition(".")[0] == layer_name and k.rpartition(".")[2] != "bias"
        }
        linear.load_state_dict(sub_sd, strict=False, assign=True)
        return linear.weight.dequantize()
    except Exception:
        # Clean fallback if running outside ComfyUI or simple scaled weight
        w = full_sd.get(layer_name + ".weight")
        scale = full_sd.get(layer_name + ".weight_scale") or full_sd.get(layer_name + ".scale_weight")
        if isinstance(w, torch.Tensor):
            wf = w.detach().float()
            if isinstance(scale, torch.Tensor):
                try:
                    wf = wf * scale.detach().float()
                except Exception:
                    pass
            return wf
        return None


def _apply_tier0_adapter_to_model(
    model: Any,
    slot: LoRASlotInput,
    key_map: dict[str, Any],
    strength: float,
) -> Any:
    """Load a Tier-0 Turbo/Distillation OR Control/Depth adapter into `model.patches`.

    For standard LoRA / Control LoRA adapters (including BFL Flux Depth/Canny Control LoRAs with
    `img_in.reshape_weight`, `_norm.scale`, `diff_b`, and `set_weight`), delegates the FULL unsplit
    state dict straight to `comfy.sd.load_lora_for_models` so `comfy.lora_convert.convert_lora`
    and channel-widening work 100% natively!
    """
    sd = slot.state_dict
    patched = model.clone()

    # Fast native ComfyUI path for LoRA / Control LoRA adapters (keeps convert_lora_bfl_control / reshape_weight intact!)
    has_comfy_quant = any(k.endswith(".comfy_quant") for k in sd)
    has_dwd_keys = any("dwd_" in k.lower() for k in sd)
    if (
        not has_comfy_quant
        and not has_dwd_keys
        and _comfy_sd is not None
        and hasattr(_comfy_sd, "load_lora_for_models")
    ):
        try:
            patched, _ = _comfy_sd.load_lora_for_models(patched, None, sd, float(strength), 0.0)
            return patched
        except Exception as exc:
            logging.debug("[UniversalLoRAHub] Native Tier-0 load_lora_for_models fallback for '%s': %s", slot.name, exc)

    lora_roots: set[str] = set()
    for k in sd:
        for sa, sb in LORA_SUFFIX_PAIRS:
            if k.endswith(sa) and (k[: -len(sa)] + sb) in sd:
                lora_roots.add(k[: -len(sa)])
                break

    lora_sd: dict[str, torch.Tensor] = {}
    full_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        is_lora_key = any(k.endswith(s) and k[: -len(s)] in lora_roots for s in LORA_COMPANION_SUFFIXES)
        if is_lora_key:
            lora_sd[k] = v
        else:
            full_sd[k] = v

    # Apply any full-weight / comfy_quant / Diffusers-mapped replacement tensors as "set" patches
    if full_sd:
        inner = getattr(patched, "model", patched)
        diff_model = getattr(inner, "diffusion_model", None)
        model_sd = diff_model.state_dict() if (diff_model is not None and hasattr(diff_model, "state_dict")) else {}
        work_full = dict(full_sd)

        # Dequantize any comfy_quant layers cleanly
        quant_layers = {k[: -len(".comfy_quant")] for k in list(work_full) if k.endswith(".comfy_quant")}
        for q_layer in quant_layers:
            deq = _dequantize_comfy_quant_group(q_layer, work_full, diff_model)
            if deq is not None:
                work_full[q_layer + ".weight"] = deq

        assembled: dict[str, torch.Tensor] = {}
        for k, v in work_full.items():
            if not isinstance(v, torch.Tensor):
                continue
            mapped = key_map.get(k) or key_map.get(k[: -len(".weight")] if k.endswith(".weight") else k)
            offset = None
            convert_fn = None
            if isinstance(mapped, str):
                target_k = mapped
            elif mapped is not None:
                target_k = mapped[0]
                offset = mapped[1] if len(mapped) > 1 else None
                convert_fn = mapped[2] if len(mapped) > 2 else None
            else:
                target_k = k

            rel_k = target_k[len("diffusion_model."):] if target_k.startswith("diffusion_model.") else target_k
            if rel_k not in model_sd:
                continue
            val = convert_fn(v) if callable(convert_fn) else v
            if offset is not None:
                base_buf = assembled.get(rel_k)
                if base_buf is None:
                    base_buf = model_sd[rel_k].detach().clone()
                if base_buf.shape[offset[0]] >= offset[1] + offset[2]:
                    base_buf.narrow(offset[0], offset[1], offset[2]).copy_(val.to(dtype=base_buf.dtype))
                    assembled[rel_k] = base_buf
            elif val.shape == model_sd[rel_k].shape:
                assembled[rel_k] = val

        if assembled and hasattr(patched, "add_patches"):
            patched.add_patches({"diffusion_model." + rk: ("set", (rv,)) for rk, rv in assembled.items()}, 1.0)

    # Apply LoRA portion via ComfyUI native loader (or direct ModelPatcher.add_patches fallback)
    if lora_sd:
        if _comfy_sd is not None and hasattr(_comfy_sd, "load_lora_for_models"):
            try:
                patched, _ = _comfy_sd.load_lora_for_models(patched, None, lora_sd, float(strength), 0.0)
                return patched
            except Exception as exc:
                logging.debug("[UniversalLoRAHub] Falling back to direct ModelPatcher patches for Tier 0: %s", exc)

        entries = parse_lora_state_dict(lora_sd, key_map)
        for ent in entries:
            if not hasattr(patched, "add_patches"):
                continue
            patch_val = make_lora_patch_value(ent.B, ent.A, ent.alpha)
            if ent.offset is None:
                patched.add_patches({ent.comfy_weight_key: patch_val}, float(strength))
            else:
                patched.patches.setdefault(ent.comfy_weight_key, []).append(
                    (float(strength), patch_val, 1.0, ent.offset, None)
                )

    return patched


def _reshape_op_for_export(A: torch.Tensor, B: torch.Tensor, op: LayerOpItem) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore Conv2d (4D) / Conv3d (5D) kernel shapes when exporting or static-merging."""
    r = int(A.shape[0])
    if op.conv_ndim == 4 and op.conv_in_channels > 0 and len(op.kernel_shape) == 2:
        return (
            A.reshape(r, op.conv_in_channels, op.kernel_shape[0], op.kernel_shape[1]),
            B.reshape(B.shape[0], r, 1, 1),
        )
    if op.conv_ndim == 5 and op.conv_in_channels > 0 and len(op.kernel_shape) == 3:
        return (
            A.reshape(r, op.conv_in_channels, *op.kernel_shape),
            B.reshape(B.shape[0], r, 1, 1, 1),
        )
    return A, B


def _merge_ops_statically(model: Any, ops: list[LayerOpItem]) -> Any:
    """Zero-runtime-overhead static patch merge when dynamic schedule & Stage 4 hooks are all OFF."""
    patched = model.clone()
    if not ops:
        return patched

    for op in ops:
        rank = int(op.A.shape[0])
        sign = -1.0 if op.effective_scale < 0.0 else 1.0
        alpha = abs(float(op.effective_scale)) * float(max(1, rank))
        A_t, B_t = _reshape_op_for_export(op.A, op.B * sign, op)
        if hasattr(patched, "add_patches"):
            patch_val = make_lora_patch_value(B_t, A_t, alpha, dora_scale=op.dora_scale)
            if op.offset is None:
                patched.add_patches({op.comfy_weight_key: patch_val}, 1.0)
            else:
                patched.patches.setdefault(op.comfy_weight_key, []).append(
                    (1.0, patch_val, 1.0, op.offset, None)
                )
    return patched


def export_adapted_lora(
    ops: list[LayerOpItem],
    out_path: str | pathlib.Path,
    metadata: dict[str, str] | None = None,
    model_patcher: Any = None,
) -> str:
    """Export adapted (de-collided, Ridge-aligned, orthogonalized) ops to a clean `.safetensors` LoRA.

    Guarantees:
      - Canonical ComfyUI native keys (`diffusion_model.<module_path>`) so `weight_convert_fn` (e.g.,
        `swap_scale_shift`) is NEVER double-applied on reload and mixed-prefix LoRAs merge cleanly!
      - Fused-QKV / sliced-offset ops (`offset=(0, start, length)`) are embedded into the full fused
        target dimension whenever `model_patcher` exposes the target shape (never overwriting Q/K/V!).
      - Preserves native `bfloat16` (Ideogram 4.6 / Flux / Qwen-Image) and guarantees strictly finite
        weights & strictly positive `.alpha` (folding negative signs into `lora_B.weight`)!
    """
    out_fp = pathlib.Path(out_path)
    out_fp.parent.mkdir(parents=True, exist_ok=True)

    # Group by canonical target weight key first so mixed prefixes & fused/split QKV merge cleanly
    by_target: dict[str, list[LayerOpItem]] = {}
    for op in ops:
        tgt_key = op.comfy_weight_key or (f"diffusion_model.{op.module_path}.weight" if op.module_path else op.root)
        by_target.setdefault(tgt_key, []).append(op)

    # Build final export buckets: `(export_root, bucket_ops, pad_full_out_dim_or_None)`
    final_buckets: list[tuple[str, list[LayerOpItem], int | None]] = []
    for tgt_key, t_ops in by_target.items():
        canon_root = f"diffusion_model.{t_ops[0].module_path}" if t_ops[0].module_path else (t_ops[0].root or tgt_key)
        has_offsets = any(o.offset is not None for o in t_ops)
        if not has_offsets:
            final_buckets.append((canon_root, t_ops, None))
            continue

        # Offset-sliced ops (e.g., split to_q/to_k/to_v -> fused qkv, or UniversalLoRAFilter exports):
        # Embed into full fused ComfyUI native tensor if dim==0 and base weight out_dim is known!
        all_dim0 = all(o.offset is None or o.offset[0] == 0 for o in t_ops)
        base_w = get_base_weight(model_patcher, tgt_key) if model_patcher is not None else None
        full_out_dim = int(base_w.shape[0]) if (base_w is not None and base_w.ndim >= 2) else None
        if all_dim0 and full_out_dim is not None:
            valid_fit = all(
                (o.offset is None and int(o.B.shape[0]) == full_out_dim)
                or (o.offset is not None and o.offset[1] + o.offset[2] <= full_out_dim and int(o.B.shape[0]) == o.offset[2])
                for o in t_ops
            )
            if valid_fit:
                final_buckets.append((canon_root, t_ops, full_out_dim))
                continue

        # Fallback when full base weight isn't provided: group by `(root, offset)` without colliding roots
        sub_map: dict[tuple[str, tuple[int, int, int] | None], list[LayerOpItem]] = {}
        for o in t_ops:
            r_key = o.root if (o.root and o.root != canon_root) else canon_root
            sub_map.setdefault((r_key, o.offset), []).append(o)
        seen_roots: set[str] = set()
        for (r_key, off), b_ops in sub_map.items():
            if r_key in seen_roots:
                # Never silently overwrite an existing Q/K/V slice on the same key!
                logging.warning("[UniversalLoRAHub] Skipping colliding offset export key %s (offset=%s).", r_key, off)
                continue
            seen_roots.add(r_key)
            final_buckets.append((r_key, b_ops, None))

    export_sd: dict[str, torch.Tensor] = {}
    for key_root, bucket, pad_out_dim in final_buckets:
        ref_op = bucket[0]
        pref_dtype = (
            torch.bfloat16
            if any(o.B.dtype == torch.bfloat16 or o.A.dtype == torch.bfloat16 for o in bucket)
            else torch.float16
        )

        if len(bucket) == 1 and pad_out_dim is None:
            op = bucket[0]
            rank = int(op.A.shape[0])
            sign = -1.0 if op.effective_scale < 0.0 else 1.0
            A_f = op.A.detach().float()
            B_f = op.B.detach().float() * sign
            if not (torch.isfinite(A_f).all() and torch.isfinite(B_f).all()):
                logging.warning("[UniversalLoRAHub] Skipping non-finite layer during export: %s", key_root)
                continue
            out_dt = safe_storage_dtype(pref_dtype, A_f, B_f)
            A_cpu = A_f.to(device="cpu", dtype=out_dt).contiguous()
            B_cpu = B_f.to(device="cpu", dtype=out_dt).contiguous()
            A_cpu, B_cpu = _reshape_op_for_export(A_cpu, B_cpu, op)
            export_sd[f"{key_root}.lora_A.weight"] = A_cpu.contiguous()
            export_sd[f"{key_root}.lora_B.weight"] = B_cpu.contiguous()
            export_sd[f"{key_root}.alpha"] = torch.tensor(float(abs(op.effective_scale) * max(1, rank)), dtype=torch.float32)
            if isinstance(op.dora_scale, torch.Tensor) and torch.isfinite(op.dora_scale).all():
                export_sd[f"{key_root}.dora_scale"] = op.dora_scale.detach().to(device="cpu").contiguous()
        else:
            est_elems = sum(int(o.B.numel()) + int(o.A.numel()) for o in bucket)
            work_dev = resolve_compute_device(est_elems, min_elems_for_gpu=16_384)
            in_dim_ref = int(ref_op.A.shape[1])
            Bs: list[torch.Tensor] = []
            As: list[torch.Tensor] = []
            for o in bucket:
                if int(o.A.shape[1]) != in_dim_ref:
                    continue
                Af = o.A.detach().to(device=work_dev).float()
                Bf = o.B.detach().to(device=work_dev).float() * float(o.effective_scale)
                if not (torch.isfinite(Af).all() and torch.isfinite(Bf).all()):
                    continue
                if pad_out_dim is not None and o.offset is not None and o.offset[0] == 0:
                    full_B = torch.zeros((pad_out_dim, Bf.shape[1]), device=work_dev, dtype=torch.float32)
                    full_B.narrow(0, o.offset[1], o.offset[2]).copy_(Bf)
                    Bf = full_B
                elif pad_out_dim is None and int(Bf.shape[0]) != int(ref_op.B.shape[0]):
                    continue
                Bs.append(Bf)
                As.append(Af)

            if not Bs:
                continue

            B_cat = torch.cat(Bs, dim=1)
            A_cat = torch.cat(As, dim=0)
            Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
            Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
            u_c, s_c, vh_c = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            max_r = min(64, int((s_c > 1e-6).sum().item()), int(u_c.shape[1]))
            max_r = max(1, max_r)
            sq = s_c[:max_r].clamp(min=0.0).sqrt()
            B_out = (Qb @ u_c[:, :max_r]) * sq.unsqueeze(0)
            A_out = sq.unsqueeze(1) * (vh_c[:max_r, :] @ Qa.T)
            if not (torch.isfinite(A_out).all() and torch.isfinite(B_out).all()):
                logging.warning("[UniversalLoRAHub] Skipping non-finite merged layer during export: %s", key_root)
                del Bs, As, B_cat, A_cat, Qb, Rb, Qa, Ra, u_c, s_c, vh_c, sq, B_out, A_out
                continue
            out_dt = safe_storage_dtype(pref_dtype, A_out, B_out)
            A_cpu = A_out.to(dtype=out_dt).cpu().contiguous()
            B_cpu = B_out.to(dtype=out_dt).cpu().contiguous()
            del Bs, As, B_cat, A_cat, Qb, Rb, Qa, Ra, u_c, s_c, vh_c, sq, B_out, A_out
            A_cpu, B_cpu = _reshape_op_for_export(A_cpu, B_cpu, ref_op)
            export_sd[f"{key_root}.lora_A.weight"] = A_cpu.contiguous()
            export_sd[f"{key_root}.lora_B.weight"] = B_cpu.contiguous()
            export_sd[f"{key_root}.alpha"] = torch.tensor(float(max_r), dtype=torch.float32)

    meta_str = {str(k): str(v) for k, v in (metadata or {}).items()}
    meta_str.setdefault("format", "universal_lora_hub_adapted_v1")
    if _save_safetensors is not None:
        _save_safetensors(export_sd, str(out_fp), metadata=meta_str)
    else:
        torch.save(export_sd, str(out_fp))
    logging.info("[UniversalLoRAHub] Exported adapted LoRA (%d tensors) -> %s", len(export_sd), out_fp)
    return str(out_fp)


def orchestrate_lora_stack(
    model: Any,
    slots: list[LoRASlotInput],
    config: HubConfig,
    clip: Any = None,
    extra_sidecar_dirs: list[str] | None = None,
    export_path: str | pathlib.Path | None = None,
) -> OrchestrationResult:
    """Run the complete 4-Stage Universal LoRA Hub pipeline on 1 to 8+ LoRA slots."""
    t0 = time.perf_counter()
    arch = detect_architecture(model)
    fingerprint = compute_model_fingerprint(model)
    num_blocks = total_block_count(model)
    key_map = build_model_key_map(model)

    active_slots = [s for s in slots if s.state_dict and abs(float(s.strength)) > 1e-6]
    if not active_slots:
        return OrchestrationResult(
            model=model,
            clip=clip,
            architecture=arch,
            fingerprint=fingerprint,
            elapsed_sec=time.perf_counter() - t0,
            inspections=[],
            warnings=[],
            pass1_report=None,
            pass2_counters={},
            processed_ops=[],
            sidecar_used=None,
            exported_path=None,
            summary=f"UniversalLoRAHub ({arch}): no active LoRAs.",
        )

    # ------------------------------------------------------------------
    # Stage 1: Inspect roles + Structural Tier-0 Safety Net
    # ------------------------------------------------------------------
    inspections: list[tuple[str, RoleInspection, float]] = []
    tier0_entries: list[tuple[LoRASlotInput, RoleInspection]] = []
    concept_entries: list[tuple[int, LoRASlotInput, RoleInspection]] = []

    for idx, slot in enumerate(active_slots):
        insp = inspect_lora_role(
            slot.state_dict,
            name=slot.name,
            slot_role=slot.slot_role,
            explicit_override=slot.role_override,
            metadata=slot.metadata,
        )
        inspections.append((slot.name, insp, float(slot.strength)))
        if insp.effective_role == LoRARole.DISTILL:
            tier0_entries.append((slot, insp))
        else:
            concept_entries.append((idx, slot, insp))

    # Tier-0 Conflict Guard & Distillation-First Loading
    warnings: list[str] = []
    working_model = model
    if tier0_entries:
        keep_idxs, t0_warnings = resolve_tier0_conflicts(
            [(s.name, insp, float(s.strength)) for s, insp in tier0_entries]
        )
        warnings.extend(t0_warnings)
        for ki in keep_idxs:
            t0_slot, t0_insp = tier0_entries[ki]
            # Control/Depth LoRAs honor the user's exact requested strength (e.g. 0.85 or 1.0);
            # step-distillation Turbo adapters load at locked 1.0 (unless unleashed).
            t0_strength = (
                float(t0_slot.strength)
                if (t0_insp.is_control_adapter or config.preset == "unleashed")
                else 1.0
            )
            working_model = _apply_tier0_adapter_to_model(working_model, t0_slot, key_map, strength=t0_strength)

    # If only Tier-0 adapter was provided, return cleanly right away
    if not concept_entries:
        elapsed = time.perf_counter() - t0
        summary = (
            f"UniversalLoRAHub [{config.preset}] ({arch}) | Tier-0 only ({len(tier0_entries)} adapter) | {elapsed:.2f}s"
        )
        return OrchestrationResult(
            model=working_model,
            clip=clip,
            architecture=arch,
            fingerprint=fingerprint,
            elapsed_sec=elapsed,
            inspections=inspections,
            warnings=warnings,
            pass1_report=None,
            pass2_counters={},
            processed_ops=[],
            sidecar_used=None,
            exported_path=None,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Stage 2: Instant LRU Cache Check -> else Parse, Live SVD, Pass 1 + Pass 2
    # ------------------------------------------------------------------
    concept_slots_sig = tuple(
        (
            slot.name,
            round(float(slot.strength), 6),
            insp.effective_role.value,
            _state_dict_quick_signature(slot.state_dict),
        )
        for _idx, slot, insp in concept_entries
    )
    stage2_cache_key = (
        "hub",
        fingerprint,
        _model_patches_signature(working_model),
        _stage2_config_signature(config),
        tuple(extra_sidecar_dirs or ()),
        concept_slots_sig,
    )
    cached_stage2 = _stage2_cache_get(stage2_cache_key)
    cache_hit = cached_stage2 is not None
    muted_traj_layers = 0

    if cached_stage2 is not None:
        pass1_report, processed_ops, pass2_counters, live_distill_cnt, sidecar_path = cached_stage2
        muted_traj_layers = int(pass2_counters.get("muted_traj_layers", 0))
    else:
        grouped_ops: dict[str, list[LayerOpItem]] = {}
        lora_user_strengths: dict[int, float] = {}

        for idx, slot, insp in concept_entries:
            lora_user_strengths[idx] = float(slot.strength)
            parsed = parse_lora_state_dict(slot.state_dict, key_map)
            if not parsed:
                msg = f"[UniversalLoRAHub] '{slot.name}' ({insp.badge}) had 0 matching keys for architecture '{arch}'."
                logging.warning(msg)
                warnings.append(msg)
                continue
            for ent in parsed:
                if ent.A.ndim != 2 or ent.B.ndim != 2:
                    continue
                # Validate 2D linear shape compatibility against target weight when available (never corrupt mismatched layers!)
                if ent.conv_ndim == 2:
                    base_w = get_base_weight(working_model, ent.comfy_weight_key)
                    if base_w is not None and base_w.ndim == 2:
                        exp_in = int(base_w.shape[1])
                        exp_out = int(ent.offset[2]) if (ent.offset is not None and ent.offset[0] == 0) else int(base_w.shape[0])
                        if int(ent.A.shape[1]) != exp_in or int(ent.B.shape[0]) != exp_out:
                            logging.warning(
                                "[UniversalLoRAHub] Skipping shape-mismatched LoRA layer %s in '%s': "
                                "got B=%s A=%s vs target (%d, %d).",
                                ent.comfy_weight_key,
                                slot.name,
                                tuple(ent.B.shape),
                                tuple(ent.A.shape),
                                exp_out,
                                exp_in,
                            )
                            continue
                prof_mult = layer_multiplier_for_role(
                    ent.comfy_weight_key,
                    insp.effective_role,
                    protect_trajectory=config.protect_trajectory_layers,
                    num_blocks=num_blocks,
                    preserve_attention_motion=config.preserve_attention_motion,
                )
                if prof_mult <= 0.0:
                    muted_traj_layers += 1
                    continue
                eff_sc = float(ent.base_scale) * float(slot.strength) * prof_mult
                grouped_ops.setdefault(ent.comfy_weight_key, []).append(
                    LayerOpItem(
                        lora_index=idx,
                        lora_name=slot.name,
                        role=insp.effective_role,
                        comfy_weight_key=ent.comfy_weight_key,
                        module_path=ent.module_path,
                        offset=ent.offset,
                        A=ent.A,
                        B=ent.B,
                        user_strength=float(slot.strength),
                        alpha_scale=float(ent.base_scale),
                        effective_scale=eff_sc,
                        root=ent.root,
                        suf_a=ent.suf_a,
                        suf_b=ent.suf_b,
                        rank=ent.rank,
                        conv_ndim=ent.conv_ndim,
                        conv_in_channels=ent.conv_in_channels,
                        kernel_shape=ent.kernel_shape,
                        dora_scale=ent.dora_scale,
                    )
                )

        # Silently discover optional precomputed Ridge/SVD sidecar FIRST so we skip redundant live SVD!
        sidecar_path = None
        bridge_sd = None
        if config.use_ridge_sidecar:
            sidecar_path = discover_sidecar_path(
                model_fingerprint=fingerprint,
                architecture=arch,
                sidecar_override=config.sidecar_override,
                extra_dirs=extra_sidecar_dirs,
            )
            bridge_sd = load_sidecar_state_dict(sidecar_path)

        # Extract live Tier-0 distillation subspaces from `working_model.patches` ONLY for layers not already in sidecar!
        if bridge_sd is not None:
            needed_live_keys = {
                ck for ck in grouped_ops.keys()
                if f"{canonical_layer_name(ck)}.U_k" not in bridge_sd
            }
        else:
            needed_live_keys = set(grouped_ops.keys())

        if needed_live_keys:
            max_elems = max((int(v[0].B.shape[0]) * int(v[0].A.shape[1]) for v in grouped_ops.values() if v), default=0)
            svd_dev = resolve_compute_device(max_elems, min_elems_for_gpu=16_384)
            live_distill_subspaces = extract_live_distill_subspaces(
                working_model,
                target_keys=needed_live_keys,
                rank=config.nullspace_rank,
                device=svd_dev,
            )
        else:
            live_distill_subspaces = {}
        live_distill_cnt = len(live_distill_subspaces)

        # Pass 1: Two-Pass Streaming Analysis
        pass1_report = run_pass1_streaming_analysis(
            grouped_ops=grouped_ops,
            lora_user_strengths=lora_user_strengths,
            auto_strength_enabled=config.auto_strength,
        )

        # Pass 2: Streaming De-Collision, Alignment, Orthogonalization & Proportional Spectral Budget
        processed_ops, pass2_counters = execute_pass2_streaming_decollision(
            model_patcher=working_model,
            grouped_ops=grouped_ops,
            pass1_report=pass1_report,
            config=config,
            live_distill_subspaces=live_distill_subspaces,
            bridge_sd=bridge_sd,
            model_fingerprint=fingerprint,
        )
        pass2_counters["muted_traj_layers"] = muted_traj_layers
        _stage2_cache_put(
            stage2_cache_key,
            (pass1_report, processed_ops, dict(pass2_counters), live_distill_cnt, sidecar_path),
        )

    # Optional 1-click export of adapted .safetensors LoRA
    exported_str: str | None = None
    if export_path:
        exported_str = export_adapted_lora(
            processed_ops,
            out_path=export_path,
            metadata={
                "architecture": arch,
                "model_fingerprint": fingerprint,
                "preset": config.preset,
                "sources": ", ".join(f"{s.name}:{insp.badge}@{s.strength:.2f}" for _, s, insp in concept_entries),
            },
            model_patcher=working_model,
        )

    # ------------------------------------------------------------------
    # Stage 3 & Stage 4: Live Runtime Controller OR Static Merge
    # ------------------------------------------------------------------
    needs_live_hooks = (
        config.dynamic_schedule
        or config.trajectory_rejection > 0.0
        or config.channel_rms_clamp > 0.0
    )
    if needs_live_hooks:
        final_model = install_runtime_controller(working_model, processed_ops, config=config)
    else:
        final_model = _merge_ops_statically(working_model, processed_ops)

    elapsed = time.perf_counter() - t0
    badges_str = ", ".join(f"{insp.badge} {name} ({st:+.2f})" for name, insp, st in inspections)
    cache_tag = " [stage2=CACHED]" if cache_hit else ""
    summary = (
        f"UniversalLoRAHub [{config.preset}] ({arch} | fp={fingerprint}) in {elapsed:.2f}s{cache_tag}\n"
        f"  Stack: {badges_str}\n"
        f"  Layers: {pass2_counters.get('layers_total', 0)} active "
        f"(unique={pass1_report.unique_layers}, coop={pass1_report.cooperative_layers}, "
        f"conflict={pass1_report.conflict_layers}, muted_traj={muted_traj_layers})\n"
        f"  De-Collision: TIES={pass2_counters.get('ties_applied', 0)}, "
        f"LiveNullSpace={live_distill_cnt}, RidgeSidecar={sidecar_path.name if sidecar_path else 'none'}, "
        f"AnisoAlign={pass2_counters.get('anisotropic_aligned', 0)}, "
        f"SpecBudget={pass2_counters.get('spectral_capped', 0)}, "
        f"AttnMotionPreserved={pass2_counters.get('attn_motion_preserved', 0)}\n"
        f"  Runtime: dynamic_schedule={config.dynamic_schedule}, "
        f"traj_rej={config.trajectory_rejection:.2f}, rms_clamp={config.channel_rms_clamp:.2f}"
    )
    logging.info(summary)

    return OrchestrationResult(
        model=final_model,
        clip=clip,
        architecture=arch,
        fingerprint=fingerprint,
        elapsed_sec=elapsed,
        inspections=inspections,
        warnings=warnings,
        pass1_report=pass1_report,
        pass2_counters=pass2_counters,
        processed_ops=processed_ops,
        sidecar_used=str(sidecar_path) if sidecar_path else None,
        exported_path=exported_str,
        summary=summary,
    )


def filter_model_patches(
    model: Any,
    config: HubConfig,
    default_role: LoRARole = LoRARole.AUTO,
    preserve_distill_patches: bool = True,
    extra_sidecar_dirs: list[str] | None = None,
    export_path: str | pathlib.Path | None = None,
) -> OrchestrationResult:
    """Companion Inline Chain Filter (`UniversalLoRAFilter`): drop right after any chain of stock
    `Load LoRA` / `DWDUltraFrameLoader` nodes with ZERO workflow rewiring!

    Reads `model.patches`, strips the naive additive concept patches while preserving Tier-0
    distillation patches, extracts live Tier-0 SVD subspaces, and runs full Stages 2-4!
    """
    t0 = time.perf_counter()
    arch = detect_architecture(model)
    fingerprint = compute_model_fingerprint(model)
    num_blocks = total_block_count(model)

    cleaned_model, concept_groups, live_distill_subspaces = split_and_strip_model_patches(
        model,
        preserve_distill_patches=preserve_distill_patches,
    )
    if not concept_groups:
        elapsed = time.perf_counter() - t0
        return OrchestrationResult(
            model=cleaned_model,
            clip=None,
            architecture=arch,
            fingerprint=fingerprint,
            elapsed_sec=elapsed,
            inspections=[],
            warnings=[],
            pass1_report=None,
            pass2_counters={},
            processed_ops=[],
            sidecar_used=None,
            exported_path=None,
            summary=f"UniversalLoRAFilter ({arch}): no concept LoRA patches found on model.patches.",
        )

    filter_groups_sig = tuple(
        (
            len(grp),
            round(sum(ep.strength for ep in grp) / float(max(1, len(grp))), 6),
            grp[0].comfy_weight_key,
            _tensor_quick_sig(grp[0].A),
            _tensor_quick_sig(grp[-1].B),
        )
        for grp in concept_groups
        if grp
    )
    stage2_cache_key = (
        "filter",
        fingerprint,
        _model_patches_signature(cleaned_model),
        default_role.value,
        bool(preserve_distill_patches),
        _stage2_config_signature(config),
        tuple(extra_sidecar_dirs or ()),
        filter_groups_sig,
    )
    cached_stage2 = _stage2_cache_get(stage2_cache_key)
    cache_hit = cached_stage2 is not None

    inspections: list[tuple[str, RoleInspection, float]] = []
    muted_traj_layers = 0
    for g_idx, grp in enumerate(concept_groups):
        grp_name = f"inline_lora_{g_idx + 1}"
        if default_role == LoRARole.AUTO:
            attn_cnt = sum(1 for ep in grp if any(t in ep.comfy_weight_key.lower() for t in ("attn", "qkv", "to_q", "to_k", "to_v")))
            mlp_cnt = sum(1 for ep in grp if any(t in ep.comfy_weight_key.lower() for t in ("mlp", "ff.", "fc1", "fc2")))
            tot = max(1, len(grp))
            if attn_cnt / tot >= 0.80:
                role = LoRARole.MOTION
            elif mlp_cnt / tot >= 0.75:
                role = LoRARole.VFX
            else:
                role = LoRARole.STYLE
        else:
            role = default_role

        avg_strength = sum(ep.strength for ep in grp) / float(max(1, len(grp)))
        insp = RoleInspection(
            detected_role=role,
            effective_role=role,
            auto_promoted_to_distill=False,
            is_full_adapter=False,
            reason=f"inline chain position {g_idx + 1} ({role.value})",
            badge=ROLE_BADGES[role],
        )
        inspections.append((grp_name, insp, avg_strength))

    if cached_stage2 is not None:
        pass1_report, processed_ops, pass2_counters, live_distill_cnt, sidecar_path = cached_stage2
        muted_traj_layers = int(pass2_counters.get("muted_traj_layers", 0))
    else:
        grouped_ops: dict[str, list[LayerOpItem]] = {}
        lora_user_strengths: dict[int, float] = {}
        for g_idx, (grp, (grp_name, insp, avg_strength)) in enumerate(zip(concept_groups, inspections)):
            role = insp.effective_role
            lora_user_strengths[g_idx] = avg_strength
            for ep in grp:
                prof_mult = layer_multiplier_for_role(
                    ep.comfy_weight_key,
                    role,
                    protect_trajectory=config.protect_trajectory_layers,
                    num_blocks=num_blocks,
                    preserve_attention_motion=config.preserve_attention_motion,
                )
                if prof_mult <= 0.0:
                    muted_traj_layers += 1
                    continue
                eff_sc = float(ep.alpha_scale) * float(ep.strength) * prof_mult
                grouped_ops.setdefault(ep.comfy_weight_key, []).append(
                    LayerOpItem(
                        lora_index=g_idx,
                        lora_name=grp_name,
                        role=role,
                        comfy_weight_key=ep.comfy_weight_key,
                        module_path=ep.module_path,
                        offset=ep.offset,
                        A=ep.A,
                        B=ep.B,
                        user_strength=float(ep.strength),
                        alpha_scale=float(ep.alpha_scale),
                        effective_scale=eff_sc,
                        root=f"diffusion_model.{ep.module_path}",
                        rank=int(ep.A.shape[0]),
                    )
                )

        sidecar_path = None
        bridge_sd = None
        if config.use_ridge_sidecar:
            sidecar_path = discover_sidecar_path(
                model_fingerprint=fingerprint,
                architecture=arch,
                sidecar_override=config.sidecar_override,
                extra_dirs=extra_sidecar_dirs,
            )
            bridge_sd = load_sidecar_state_dict(sidecar_path)

        pass1_report = run_pass1_streaming_analysis(
            grouped_ops=grouped_ops,
            lora_user_strengths=lora_user_strengths,
            auto_strength_enabled=config.auto_strength,
        )
        processed_ops, pass2_counters = execute_pass2_streaming_decollision(
            model_patcher=cleaned_model,
            grouped_ops=grouped_ops,
            pass1_report=pass1_report,
            config=config,
            live_distill_subspaces=live_distill_subspaces,
            bridge_sd=bridge_sd,
            model_fingerprint=fingerprint,
        )
        live_distill_cnt = len(live_distill_subspaces)
        pass2_counters["muted_traj_layers"] = muted_traj_layers
        _stage2_cache_put(
            stage2_cache_key,
            (pass1_report, processed_ops, dict(pass2_counters), live_distill_cnt, sidecar_path),
        )

    exported_str: str | None = None
    if export_path:
        exported_str = export_adapted_lora(
            processed_ops,
            out_path=export_path,
            metadata={"architecture": arch, "model_fingerprint": fingerprint, "mode": "inline_filter"},
            model_patcher=cleaned_model,
        )

    needs_live_hooks = (
        config.dynamic_schedule
        or config.trajectory_rejection > 0.0
        or config.channel_rms_clamp > 0.0
    )
    if needs_live_hooks:
        final_model = install_runtime_controller(cleaned_model, processed_ops, config=config, wrapper_tag="universal_lora_filter")
    else:
        final_model = _merge_ops_statically(cleaned_model, processed_ops)

    elapsed = time.perf_counter() - t0
    cache_tag = " [stage2=CACHED]" if cache_hit else ""
    summary = (
        f"UniversalLoRAFilter [{config.preset}] ({arch} | fp={fingerprint}) in {elapsed:.2f}s{cache_tag}\n"
        f"  Extracted {len(concept_groups)} stacked concept LoRA(s) from model.patches "
        f"(LiveNullSpace={live_distill_cnt} layers, muted_traj={muted_traj_layers})\n"
        f"  Regions: unique={pass1_report.unique_layers}, coop={pass1_report.cooperative_layers}, "
        f"conflict={pass1_report.conflict_layers} | TIES={pass2_counters.get('ties_applied', 0)}"
        f" | AttnMotionPreserved={pass2_counters.get('attn_motion_preserved', 0)}"
    )
    logging.info(summary)

    return OrchestrationResult(
        model=final_model,
        clip=None,
        architecture=arch,
        fingerprint=fingerprint,
        elapsed_sec=elapsed,
        inspections=inspections,
        warnings=[],
        pass1_report=pass1_report,
        pass2_counters=pass2_counters,
        processed_ops=processed_ops,
        sidecar_used=str(sidecar_path) if sidecar_path else None,
        exported_path=exported_str,
        summary=summary,
    )
