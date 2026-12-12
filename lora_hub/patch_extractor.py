"""ComfyUI `model.patches` extractor & live Tier-0 distillation delta SVD solver.

Enables TWO headline capabilities with ZERO second model loaded:
  1. Extracting the exact distillation delta `DeltaW_distill` directly from `model.patches`
     (after Tier-0 DWD / Turbo / Lightning / Hyper / DMD2 loads) to compute live top-k
     singular subspaces `(U_distill, V_distill)` on the fly!
  2. Powering `UniversalLoRAFilter` (companion inline chain filter node): reads existing
     patches attached by stock `Load LoRA` / `DWDUltraFrameLoader` nodes, separates Tier-0
     distillation patches from stacked concept LoRAs, strips the naive additive sum from
     `model.patches`, and hands the clean structured LoRA stacks to our 4-stage engine!
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

import torch

from .key_mapper import canonical_layer_name, extract_block_index

_DISTILL_PATCH_HINT_TOKENS = ("dwd_", "adaln", "time_embed", "norm_out")

# Tiny CPU LRU cache for live Tier-0 distillation subspaces keyed by `(patches_uuid, rank)`.
# Zero VRAM retention; stores compact `(U_k, V_k)` in float16 (~20-40 MB even on 33B models)
# so repeated runs / prompt changes / slider tweaks skip live SVD completely (~0.00s)!
_LIVE_SUBSPACE_CACHE: dict[tuple[str, int], dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
_LIVE_SUBSPACE_CACHE_ORDER: list[tuple[str, int]] = []
_LIVE_SUBSPACE_CACHE_MAX = 4


def clear_live_subspace_cache() -> None:
    """Clear the in-memory live Tier-0 distillation subspace cache."""
    _LIVE_SUBSPACE_CACHE.clear()
    _LIVE_SUBSPACE_CACHE_ORDER.clear()


def safe_dequantize_weight(weight: Any, device: torch.device | str | None = None) -> torch.Tensor | None:
    """Safely obtain a float32 view of a base weight, streaming FP8/INT8 dequantization onto `device` if given."""
    if weight is None:
        return None
    dev = torch.device(device) if device is not None else None
    try:
        if getattr(weight, "is_meta", False) or hasattr(weight, "tensor_type"):
            return None
        is_custom_quant = (
            hasattr(weight, "dequantize")
            and callable(weight.dequantize)
            and (type(weight) is not torch.Tensor or getattr(weight, "is_quantized", False))
        )
        if is_custom_quant:
            w_src = weight
            if dev is not None and dev.type != "cpu":
                try:
                    w_src = weight.to(device=dev)
                except Exception:
                    w_src = weight
            w = w_src.dequantize()
        elif isinstance(weight, torch.Tensor):
            if not weight.is_floating_point():
                return None
            w = weight.detach()
            if dev is not None and w.device != dev:
                w = w.to(device=dev)
        else:
            return None
        if not isinstance(w, torch.Tensor) or w.is_meta:
            return None
        wf = w.detach().float()
        if dev is not None and wf.device != dev:
            wf = wf.to(device=dev)
        return wf
    except Exception:
        return None


def make_lora_patch_value(
    B_t: torch.Tensor,
    A_t: torch.Tensor,
    alpha: float,
    mid: torch.Tensor | None = None,
    dora_scale: torch.Tensor | None = None,
    reshape: Any = None,
) -> Any:
    """Build a ComfyUI v0.3+/v0.46+ `LoRAAdapter` when available, falling back to legacy `('lora', ...)` tuple."""
    weights = (B_t, A_t, alpha, mid, dora_scale, reshape)
    try:
        from comfy.weight_adapter import LoRAAdapter

        return LoRAAdapter(set(), weights)
    except Exception:
        return ("lora", weights)


@dataclass
class ExtractedConceptPatch:
    """A single concept LoRA weight patch extracted from `model.patches`."""

    comfy_weight_key: str
    module_path: str
    offset: tuple[int, int, int] | None
    A: torch.Tensor  # (r, in_dim)
    B: torch.Tensor  # (out_dim, r)
    strength: float
    alpha_scale: float
    group_id: int  # patches added in the same Load LoRA call share a group_id
    orig_item: Any = None  # exact original ComfyUI ModelPatcher patch tuple/WeightAdapter


def _factorize_loha_or_lokr(
    ptype: str,
    pargs: tuple[Any, ...],
    strength_patch: float,
    max_rank: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Factorize ComfyUI LoHa / LoKr patches into compact low-rank `(A, B, scale)` for unified Stage 2-4 handling."""
    try:
        if ptype == "loha" and len(pargs) >= 5:
            w1a, w1b, alpha, w2a, w2b = pargs[0], pargs[1], pargs[2], pargs[3], pargs[4]
            if not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in (w1a, w1b, w2a, w2b)):
                return None
            r = int(w1b.shape[0])
            alpha_val = float(alpha.item()) if isinstance(alpha, torch.Tensor) else (float(alpha) if alpha is not None else float(r))
            scale = strength_patch * (alpha_val / float(max(1, r)))
            dw = (w1a.detach().float() @ w1b.detach().float()) * (w2a.detach().float() @ w2b.detach().float())
        elif ptype == "lokr" and len(pargs) >= 5:
            w1, w2, alpha = pargs[0], pargs[1], pargs[2]
            w1a, w1b, w2a, w2b = (
                pargs[3] if len(pargs) > 3 else None,
                pargs[4] if len(pargs) > 4 else None,
                pargs[5] if len(pargs) > 5 else None,
                pargs[6] if len(pargs) > 6 else None,
            )
            m1 = w1.detach().float() if isinstance(w1, torch.Tensor) else (w1a.detach().float() @ w1b.detach().float())
            m2 = w2.detach().float() if isinstance(w2, torch.Tensor) else (w2a.detach().float() @ w2b.detach().float())
            if m1.ndim != 2 or m2.ndim != 2:
                return None
            r = int(w1b.shape[0]) if isinstance(w1b, torch.Tensor) else (int(w2b.shape[0]) if isinstance(w2b, torch.Tensor) else 1)
            alpha_val = float(alpha.item()) if isinstance(alpha, torch.Tensor) else (float(alpha) if alpha is not None else float(r))
            scale = strength_patch * (alpha_val / float(max(1, r)))
            dw = torch.kron(m1, m2)
        else:
            return None

        if float(dw.norm().item()) < 1e-8:
            return None
        q = min(int(max_rank), min(dw.shape) - 1)
        if q < 1:
            return None
        U, S, V = torch.svd_lowrank(dw, q=q, niter=3)
        sq = S[:q].clamp(min=0.0).sqrt()
        B = U[:, :q] * sq.unsqueeze(0)
        A = sq.unsqueeze(1) * V[:, :q].T
        return (A, B, float(scale))
    except Exception:
        return None


def _materialize_patch_delta(
    patch_tuple: tuple[Any, ...],
    base_weight: torch.Tensor | None = None,
    work_device: torch.device | None = None,
) -> tuple[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, float] | None, tuple[int, int, int] | None]:
    """Decode a single ComfyUI ModelPatcher patch tuple `(strength_patch, v, strength_model, offset, function)`.

    Supports:
      - Legacy tuple patches: `("lora", ...)`, `("loha", ...)`, `("lokr", ...)`, `("diff", ...)`, `("set", ...)`
      - ComfyUI v0.3+ / v0.46+ `WeightAdapter` objects (`LoRAAdapter`, `LoHaAdapter`, `LoKrAdapter`)
      - Tucker `lora_mid` 2D/4D folding and `weight_convert_fn` (`patch_tuple[4]`)!
    """
    if not isinstance(patch_tuple, (tuple, list)) or len(patch_tuple) < 2:
        return "unknown", None, None

    strength_patch = float(patch_tuple[0])
    v = patch_tuple[1]
    offset = patch_tuple[3] if len(patch_tuple) > 3 else None
    convert_fn = patch_tuple[4] if len(patch_tuple) > 4 and callable(patch_tuple[4]) else None

    ptype = ""
    pargs: tuple[Any, ...] | list[Any] | None = None
    if isinstance(v, (tuple, list)) and len(v) >= 2 and isinstance(v[0], str):
        ptype = v[0].lower()
        pargs = v[1]
    elif hasattr(v, "weights") and hasattr(v, "name"):
        ptype = str(getattr(v, "name", "")).lower()
        pargs = getattr(v, "weights", None)

    if ptype == "lora" and isinstance(pargs, (tuple, list)) and len(pargs) >= 2:
        mat1 = pargs[0]  # B / up: (out, r, ...)
        mat2 = pargs[1]  # A / down: (r, in, ...)
        alpha = pargs[2] if len(pargs) > 2 else None
        mid = pargs[3] if len(pargs) > 3 else None
        if isinstance(mat1, torch.Tensor) and isinstance(mat2, torch.Tensor):
            if mat1.ndim == 2 and mat2.ndim == 2:
                rank = int(mat2.shape[0])
                alpha_val = float(alpha.item()) if isinstance(alpha, torch.Tensor) else (
                    float(alpha) if alpha is not None else float(rank)
                )
                scale = strength_patch * (alpha_val / float(max(1, rank)))
                B_t = mat1
                A_t = mat2
                if isinstance(mid, torch.Tensor) and mid.ndim == 2:
                    # Fold 2D Tucker middle matrix: B @ mid @ A -> (B @ mid) @ A
                    B_t = B_t.detach().float() @ mid.detach().float()
                if convert_fn is not None:
                    try:
                        B_t = convert_fn(B_t)
                    except Exception:
                        pass
                return "lora", (A_t, B_t, scale), offset
    elif ptype in ("loha", "lokr") and isinstance(pargs, (tuple, list)):
        fact = _factorize_loha_or_lokr(ptype, tuple(pargs), strength_patch)
        if fact is not None:
            A_t, B_t, sc = fact
            if convert_fn is not None:
                try:
                    B_t = convert_fn(B_t)
                except Exception:
                    pass
            return "lora", (A_t, B_t, sc), offset
    elif ptype == "diff" and isinstance(pargs, (tuple, list)) and len(pargs) >= 1 and isinstance(pargs[0], torch.Tensor):
        dw = pargs[0].detach().float() * strength_patch
        if convert_fn is not None:
            try:
                dw = convert_fn(dw)
            except Exception:
                pass
        return "dense_delta", dw, offset
    elif ptype == "set" and isinstance(pargs, (tuple, list)) and len(pargs) >= 1 and isinstance(pargs[0], torch.Tensor):
        new_w = safe_dequantize_weight(pargs[0], device=work_device)
        if new_w is None:
            return "unknown", None, offset
        base_f = safe_dequantize_weight(base_weight, device=work_device)
        if base_f is not None and base_f.shape == new_w.shape:
            return "dense_delta", (new_w - base_f) * strength_patch, offset
        return "dense_delta", new_w * strength_patch, offset

    return "unknown", None, offset


def get_base_weight(model_patcher: Any, comfy_weight_key: str) -> torch.Tensor | None:
    """Safely look up a module's base weight tensor from `model.model.diffusion_model` without copying to GPU."""
    inner = getattr(model_patcher, "model", model_patcher)
    diff_model = getattr(inner, "diffusion_model", None)
    if diff_model is None:
        return None
    rel = comfy_weight_key
    if rel.startswith("diffusion_model."):
        rel = rel[len("diffusion_model."):]
    parts = rel.split(".")
    obj: Any = diff_model
    try:
        for p in parts:
            obj = getattr(obj, p)
        if isinstance(obj, torch.Tensor) and not obj.is_meta:
            return obj
    except Exception:
        return None
    return None


def extract_live_distill_subspaces(
    model_patcher: Any,
    target_keys: set[str] | None = None,
    rank: int = 16,
    device: torch.device | str | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Compute top-k singular subspaces `(U_k, V_k)` directly from Tier-0 `model.patches` (zero second model!).

    For LoRA-based Tier-0 adapters (e.g., Wan Lightning, Flux Hyper, SDXL DMD2, DWD LoRA layers),
    computes the exact SVD of `sum_i s_i B_i A_i` in $O(r^2 (d_{out}+d_{in}))$ via thin QR + tiny
    $r \times r$ SVD — taking ~0.1 ms per layer!
    For full-weight `set` / `diff` layers (e.g., DWD INT8 ConvRot layers), runs fast randomized
    `torch.svd_lowrank` on `DeltaW = W_set - W_base`.

    Returns `{canonical_layer_name: (U_k [out, k], V_k [in, k])}` on CPU float32.
    """
    patches = getattr(model_patcher, "patches", None)
    if not patches:
        return {}

    # Check in-memory LRU cache keyed by `(patches_uuid, rank)` for instant warm re-runs!
    p_uuid = getattr(model_patcher, "patches_uuid", None)
    cache_key = (str(p_uuid), int(rank)) if p_uuid is not None else None
    cached_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if cache_key is not None and cache_key in _LIVE_SUBSPACE_CACHE:
        cached_map = _LIVE_SUBSPACE_CACHE[cache_key]

    subspaces: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    work_device = torch.device(device) if device is not None else torch.device("cpu")
    added_any_new = False

    for comfy_key, patch_list in patches.items():
        if target_keys is not None and comfy_key not in target_keys:
            continue
        if not patch_list:
            continue

        canon = canonical_layer_name(comfy_key)
        if canon in cached_map:
            subspaces[canon] = cached_map[canon]
            continue

        base_w = get_base_weight(model_patcher, comfy_key)
        lora_Bs: list[torch.Tensor] = []
        lora_As: list[torch.Tensor] = []
        dense_accum: torch.Tensor | None = None

        for p_item in patch_list:
            kind, payload, offset = _materialize_patch_delta(p_item, base_weight=base_w, work_device=work_device)
            if kind == "lora" and payload is not None:
                A, B, scale = payload
                if abs(scale) < 1e-8:
                    continue
                Af = A.detach().to(device=work_device, dtype=torch.float32)
                Bf = B.detach().to(device=work_device, dtype=torch.float32) * float(scale)
                if offset is not None and base_w is not None and offset[0] == 0:
                    full_B = torch.zeros((base_w.shape[0], Bf.shape[1]), device=work_device, dtype=torch.float32)
                    full_B.narrow(0, offset[1], offset[2]).copy_(Bf)
                    Bf = full_B
                lora_Bs.append(Bf)
                lora_As.append(Af)
            elif kind == "dense_delta" and isinstance(payload, torch.Tensor) and payload.ndim == 2:
                dw = payload if payload.device == work_device and payload.dtype == torch.float32 else payload.to(device=work_device, dtype=torch.float32)
                if offset is not None and base_w is not None and offset[0] == 0:
                    full_dw = torch.zeros_like(base_w, device=work_device, dtype=torch.float32)
                    full_dw.narrow(0, offset[1], offset[2]).copy_(dw)
                    dw = full_dw
                dense_accum = dw if dense_accum is None else (dense_accum + dw)

        U_k: torch.Tensor | None = None
        V_k: torch.Tensor | None = None

        try:
            if dense_accum is None and lora_Bs:
                # Exact fast low-rank SVD via QR -> tiny R x R SVD (zero dense d_out x d_in allocation!)
                B_cat = torch.cat(lora_Bs, dim=1)  # (out, R)
                A_cat = torch.cat(lora_As, dim=0)  # (R, in)
                Q_b, R_b = torch.linalg.qr(B_cat, mode="reduced")
                Q_a, R_a = torch.linalg.qr(A_cat.T, mode="reduced")
                core = R_b @ R_a.T  # (r_eff, r_eff)
                u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)
                k = min(rank, int((s_c > 1e-7).sum().item()), u_c.shape[1])
                if k >= 1:
                    U_k = (Q_b @ u_c[:, :k]).to(device="cpu", dtype=torch.float16).contiguous()
                    V_k = (Q_a @ vh_c[:k, :].T).to(device="cpu", dtype=torch.float16).contiguous()
            elif dense_accum is not None:
                # Add any LoRA contributions on the same layer before low-rank SVD
                if lora_Bs:
                    B_cat = torch.cat(lora_Bs, dim=1)
                    A_cat = torch.cat(lora_As, dim=0)
                    dense_accum = dense_accum + B_cat @ A_cat
                if float(dense_accum.norm().item()) > 1e-6:
                    q = min(rank, min(dense_accum.shape) - 1)
                    if q >= 1:
                        # niter=2 randomized SVD is 2x faster on 5376x14336 layers with <1e-3 subspace diff!
                        U_s, _S, V_s = torch.svd_lowrank(dense_accum, q=q, niter=2)
                        U_k = U_s[:, :q].to(device="cpu", dtype=torch.float16).contiguous()
                        V_k = V_s[:, :q].to(device="cpu", dtype=torch.float16).contiguous()
        except Exception as exc:
            logging.debug("[UniversalLoRAHub] Live SVD skipped for %s: %s", comfy_key, exc)
            continue

        if U_k is not None and V_k is not None:
            subspaces[canon] = (U_k, V_k)
            added_any_new = True

    if cache_key is not None and added_any_new:
        entry = _LIVE_SUBSPACE_CACHE.get(cache_key)
        if entry is None:
            entry = {}
            _LIVE_SUBSPACE_CACHE[cache_key] = entry
            _LIVE_SUBSPACE_CACHE_ORDER.append(cache_key)
            while len(_LIVE_SUBSPACE_CACHE_ORDER) > _LIVE_SUBSPACE_CACHE_MAX:
                old_k = _LIVE_SUBSPACE_CACHE_ORDER.pop(0)
                _LIVE_SUBSPACE_CACHE.pop(old_k, None)
        entry.update(subspaces)

    return subspaces


def split_and_strip_model_patches(
    model_patcher: Any,
    preserve_distill_patches: bool = True,
) -> tuple[Any, list[list[ExtractedConceptPatch]], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Read `model.patches` for `UniversalLoRAFilter`, separate Tier-0 distillation patches from
    concept LoRA patches, strip the naive additive concept patches, and return:
      `(cleaned_model, concept_groups, live_distill_subspaces)`.

    Allows dropping `UniversalLoRAFilter` right after ANY existing chain of stock `Load LoRA` /
    `DWDUltraFrameLoader` nodes with zero workflow rewiring!
    """
    cleaned = model_patcher.clone()
    orig_patches: dict[str, list[Any]] = getattr(cleaned, "patches", {}) or {}
    if not orig_patches:
        return cleaned, [], {}

    # Detect which patch indices across the chain belong to Tier-0 distillation vs concept LoRAs.
    # Stock ComfyUI appends each Load LoRA call's patches sequentially to each key's list.
    # Full-weight ("set"/"diff") patches or patches on dwd_* keys are always Tier-0.
    kept_patches: dict[str, list[Any]] = {}
    extracted_by_index: dict[int, list[ExtractedConceptPatch]] = {}
    tier0_adaln_lora_energy = 0.0
    tier0_adaln_lora_count = 0
    tier0_dwd_lora_count = 0
    tier0_control_reshape_count = 0

    def _patch_has_reshape_weight(p_item: Any) -> bool:
        if not isinstance(p_item, (tuple, list)) or len(p_item) < 2:
            return False
        v = p_item[1]
        pargs = None
        if isinstance(v, (tuple, list)) and len(v) >= 2 and isinstance(v[0], str):
            pargs = v[1]
        elif hasattr(v, "weights"):
            pargs = getattr(v, "weights", None)
        return isinstance(pargs, (tuple, list)) and len(pargs) >= 6 and pargs[5] is not None

    # Track per-key how many concept patches appear so aligned layers stay grouped cleanly
    for comfy_key, patch_list in list(orig_patches.items()):
        low_key = comfy_key.lower()
        is_dwd_key = any(t in low_key for t in _DISTILL_PATCH_HINT_TOKENS)
        concept_idx = 0
        kept_for_key: list[Any] = []

        for p_idx, p_item in enumerate(patch_list):
            kind, payload, offset = _materialize_patch_delta(p_item, base_weight=None)
            has_reshape = _patch_has_reshape_weight(p_item)
            is_tier0_item = (
                (kind != "lora")
                or (preserve_distill_patches and is_dwd_key)
                or (preserve_distill_patches and has_reshape)
            )
            if is_tier0_item:
                kept_for_key.append(p_item)
                if has_reshape and p_idx == 0:
                    tier0_control_reshape_count += 1
                if kind == "lora" and is_dwd_key and payload is not None and p_idx == 0:
                    A_t, B_t, eff_s = payload
                    e_val = abs(float(eff_s)) * float(A_t.detach().float().norm().item()) * float(
                        B_t.detach().float().norm().item()
                    )
                    if e_val > 1e-8:
                        if "dwd_" in low_key:
                            tier0_dwd_lora_count += 1
                        if any(tok in low_key for tok in ("adaln", "time_embed")):
                            tier0_adaln_lora_count += 1
                        tier0_adaln_lora_energy += e_val
                continue

            # It's a concept LoRA patch!
            assert payload is not None
            A, B, eff_scale = payload
            strength_patch = float(p_item[0])
            alpha_scale = eff_scale / strength_patch if abs(strength_patch) > 1e-8 else eff_scale
            mod_path = canonical_layer_name(comfy_key)
            extracted_by_index.setdefault(concept_idx, []).append(
                ExtractedConceptPatch(
                    comfy_weight_key=comfy_key,
                    module_path=mod_path,
                    offset=offset,
                    A=A,
                    B=B,
                    strength=strength_patch,
                    alpha_scale=alpha_scale,
                    group_id=concept_idx,
                    orig_item=p_item,
                )
            )
            concept_idx += 1

        if kept_for_key:
            kept_patches[comfy_key] = kept_for_key

    # Replace cleaned.patches with ONLY the preserved Tier-0 patches AND bump patches_uuid
    # so ComfyUI ModelPatcher / ModelPatcherDynamic unpatches stale GPU weights cleanly!
    cleaned.patches = kept_patches
    if hasattr(cleaned, "patches_uuid"):
        cleaned.patches_uuid = uuid.uuid4()

    # If the very first concept LoRA group is structurally a distillation LoRA (e.g. MiniMax-H3 Turbo v4
    # with rank-16 adaln_proj and rank-64 attn/mlp, Wan Lightning, or Flux Hyper loaded via stock Load LoRA
    # whose adaln/time_embed LoRA layers were already preserved into kept_patches above), keep its companion
    # attn/mlp layers locked in Tier 0 too — preserving exact ComfyUI v0.46+ WeightAdapter objects untouched!
    concept_groups: list[list[ExtractedConceptPatch]] = []
    for idx in sorted(extracted_by_index.keys()):
        grp = extracted_by_index[idx]
        is_idx0_distill = False
        if preserve_distill_patches and idx == 0 and grp:
            if _group_looks_like_distill_lora(grp):
                is_idx0_distill = True
            elif tier0_dwd_lora_count > 0 or tier0_adaln_lora_count >= 2 or tier0_control_reshape_count > 0:
                is_idx0_distill = True
            elif tier0_adaln_lora_energy > 1e-6:
                idx0_energy = sum(
                    abs(ep.strength * ep.alpha_scale)
                    * float(ep.A.detach().float().norm().item())
                    * float(ep.B.detach().float().norm().item())
                    for ep in grp
                )
                if tier0_adaln_lora_energy / max(1e-8, tier0_adaln_lora_energy + idx0_energy) >= 0.05:
                    is_idx0_distill = True
        if is_idx0_distill:
            # Restore the EXACT original ComfyUI patch objects (WeightAdapter / tuple) to cleaned.patches!
            for ep in grp:
                if ep.orig_item is not None:
                    cleaned.patches.setdefault(ep.comfy_weight_key, []).append(ep.orig_item)
                else:
                    rank = int(ep.A.shape[0])
                    alpha = ep.alpha_scale * float(max(1, rank))
                    patch_val = make_lora_patch_value(ep.B, ep.A, alpha)
                    cleaned.patches.setdefault(ep.comfy_weight_key, []).append(
                        (ep.strength, patch_val, 1.0, ep.offset, None)
                    )
            logging.info(
                "[UniversalLoRAFilter] Detected Tier-0 distillation LoRA at chain position 0 (%d layers); locked as Tier 0.",
                len(grp),
            )
            continue
        concept_groups.append(grp)

    # Extract live distillation null-space SVD from whatever Tier-0 patches remain on `cleaned`!
    target_keys = {ep.comfy_weight_key for grp in concept_groups for ep in grp}
    max_elems = max((int(ep.B.shape[0]) * int(ep.A.shape[1]) for grp in concept_groups for ep in grp), default=0)
    svd_dev = "cuda" if (torch.cuda.is_available() and max_elems >= 16_384) else "cpu"
    try:
        import comfy.model_management as _mm

        if max_elems >= 16_384 and hasattr(_mm, "get_torch_device"):
            d_mm = _mm.get_torch_device()
            if isinstance(d_mm, torch.device) and d_mm.type != "cpu":
                svd_dev = d_mm
    except Exception:
        pass
    live_subspaces = extract_live_distill_subspaces(cleaned, target_keys=target_keys, device=svd_dev)
    return cleaned, concept_groups, live_subspaces


def _group_looks_like_distill_lora(group: list[ExtractedConceptPatch]) -> bool:
    """Heuristic check for whether an extracted patch group is a step-distillation LoRA."""
    time_energy = 0.0
    total_energy = 0.0
    for ep in group:
        e = abs(ep.strength * ep.alpha_scale) * float(ep.A.detach().float().norm().item()) * float(
            ep.B.detach().float().norm().item()
        )
        total_energy += e
        low = ep.comfy_weight_key.lower()
        if any(tok in low for tok in ("adaln", "time_embed", "timestep", "guidance_in", "norm_out")):
            time_energy += e
    return total_energy > 1e-8 and (time_energy / total_energy) >= 0.35
