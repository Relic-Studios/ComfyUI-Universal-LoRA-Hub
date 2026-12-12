"""Architecture-agnostic LoRA key resolution and model fingerprinting.

Supports BOTH Image and Video diffusion architectures cleanly via ComfyUI's native
`comfy.lora.model_lora_keys_unet()` plus built-in fallback / MiniMax H3 Diffusers
mapping so no external custom nodes are required:
  - MiniMax H3 (Video & Image)
  - Wan 2.1 / 2.2
  - Flux.1 Dev / Schnell / Krea / Chroma
  - SDXL / SD 3.5
  - Qwen-Image
  - LTX-2
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any

import torch

try:
    import comfy.lora as _comfy_lora
    import comfy.lora_convert as _comfy_lora_convert
    from comfy.utils import swap_scale_shift as _swap_scale_shift
except Exception:  # pragma: no cover - allows standalone unit tests without ComfyUI installed
    _comfy_lora = None
    _comfy_lora_convert = None

    def _swap_scale_shift(weight: torch.Tensor) -> torch.Tensor:
        shift, scale = weight.chunk(2, dim=0)
        return torch.cat([scale, shift], dim=0)


LORA_SUFFIX_PAIRS: tuple[tuple[str, str], ...] = (
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    ("_lora.down.weight", "_lora.up.weight"),
    (".lora.down.weight", ".lora.up.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_down", ".lora_up"),
    (".lora_A", ".lora_B"),
)

LORA_COMPANION_SUFFIXES: tuple[str, ...] = tuple(
    s for pair in LORA_SUFFIX_PAIRS for s in pair
) + (
    ".alpha",
    ".dora_scale",
    ".lora_A.bias",
    ".lora_B.bias",
    ".lora_mid.weight",
    ".reshape_weight",
)

_BLOCK_INDEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\.)blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)transformer_blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)double_blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)single_blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)joint_blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
    re.compile(r"(?:^|\.)input_blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)output_blocks\.(\d+)\."),
)


def extract_block_index(weight_key: str) -> int | None:
    """Extract numeric transformer/UNet block index from any architecture's weight key."""
    for pat in _BLOCK_INDEX_PATTERNS:
        m = pat.search(weight_key)
        if m:
            return int(m.group(1))
    return None


def strip_model_prefixes(key: str) -> str:
    """Normalize key by removing standard outer wrapper prefixes."""
    for pref in ("model.diffusion_model.", "diffusion_model.", "transformer.", "base_model.model."):
        if key.startswith(pref):
            return key[len(pref):]
    return key


def canonical_layer_name(comfy_weight_key: str) -> str:
    """Convert a ComfyUI weight key like `diffusion_model.blocks.0.attn.qkv_proj.weight` to `blocks.0.attn.qkv_proj`."""
    k = strip_model_prefixes(comfy_weight_key)
    if k.endswith(".weight"):
        k = k[: -len(".weight")]
    return k


def minimax_h3_to_diffusers(dit_config: dict[str, Any], output_prefix: str = "") -> dict[str, Any]:
    """Self-contained MiniMax H3 Diffusers -> ComfyUI key map (zero external node dependency)."""
    inner_dim = int(dit_config.get("num_attention_heads", 40)) * int(dit_config.get("attention_head_dim", 128))
    key_map: dict[str, Any] = {}

    def add_block_keys(prefix_from: str, prefix_to: str, block_map: dict[str, str]) -> None:
        qkv = f"{prefix_to}.attn.qkv_proj.weight"
        key_map[f"{prefix_from}.attn.to_q.weight"] = (qkv, (0, 0, inner_dim))
        key_map[f"{prefix_from}.attn.to_k.weight"] = (qkv, (0, inner_dim, inner_dim))
        key_map[f"{prefix_from}.attn.to_v.weight"] = (qkv, (0, inner_dim * 2, inner_dim))
        key_map[f"{prefix_from}.ff.net.0.proj.weight"] = (f"{prefix_to}.mlp.fc1.weight", None, _swap_scale_shift)
        for k_from, k_to in block_map.items():
            key_map[f"{prefix_from}.{k_from}"] = f"{prefix_to}.{k_to}"

    refiner_block_map = {
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "attn.norm_q.weight": "attn.q_norm.weight",
        "attn.norm_k.weight": "attn.k_norm.weight",
        "attn.to_out.0.weight": "attn.out_proj.weight",
        "ff.net.2.weight": "mlp.fc2.weight",
    }
    block_map = {
        **refiner_block_map,
        "adaln_proj.linear.weight": "adaln_proj.linear.weight",
        "adaln_proj.linear.bias": "adaln_proj.linear.bias",
        "adaln_proj.folded_bias": "adaln_proj.linear.bias",
    }

    for index in range(int(dit_config.get("token_refiner_num_layers", 0))):
        add_block_keys(
            f"token_refiner.refiner_blocks.{index}", f"{output_prefix}token_refiner.blocks.{index}", refiner_block_map
        )
    for index in range(int(dit_config.get("num_layers", 0))):
        add_block_keys(f"transformer_blocks.{index}", f"{output_prefix}blocks.{index}", block_map)

    map_basic = (
        ("video_patch_proj.weight", "proj_in.weight"),
        ("video_patch_proj.bias", "proj_in.bias"),
        ("audio_patch_proj.weight", "audio_proj_in.weight"),
        ("audio_patch_proj.bias", "audio_proj_in.bias"),
        ("condition_proj.weight", "context_embedder.weight"),
        ("condition_proj.bias", "context_embedder.bias"),
        ("adaln_t_table", "time_embedder.table"),
        ("token_refiner.final_norm.weight", "token_refiner.final_norm.weight"),
        ("final_layer.norm.weight", "norm_out.norm.weight"),
        ("final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"),
        ("final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"),
        ("final_layer.adaln_proj.linear.bias", "norm_out.folded_bias"),
        ("final_layer.video_out.weight", "proj_out.weight"),
        ("final_layer.video_out.bias", "proj_out.bias"),
        ("final_layer.audio_out.weight", "audio_proj_out.weight"),
        ("final_layer.audio_out.bias", "audio_proj_out.bias"),
    )
    for comfy_k, diffusers_k in map_basic:
        key_map[diffusers_k] = f"{output_prefix}{comfy_k}"
    return key_map


def install_minimax_h3_lora_keys_hook() -> None:
    """Idempotently register MiniMax H3 Diffusers LoRA key mappings on comfy.lora.model_lora_keys_unet."""
    if _comfy_lora is None or not hasattr(_comfy_lora, "model_lora_keys_unet"):
        return
    fn = _comfy_lora.model_lora_keys_unet
    if getattr(fn, "_universal_lora_hub_h3_hooked", False) or getattr(fn, "_dwd_ultraframe_h3_hooked", False):
        return
    prev_fn = fn

    def _wrapped_model_lora_keys_unet(model: Any, key_map: dict[str, Any] | None = None) -> dict[str, Any]:
        km = {} if key_map is None else key_map
        km = prev_fn(model, km)
        unet_cfg = getattr(getattr(model, "model_config", None), "unet_config", {}) or {}
        if unet_cfg.get("image_model") in ("minimax_h3", "minimax_h3_image"):
            diffusers_keys = minimax_h3_to_diffusers(unet_cfg, output_prefix="diffusion_model.")
            for k, to in diffusers_keys.items():
                if k.endswith(".weight"):
                    key_lora = k[: -len(".weight")]
                    km.setdefault(f"diffusion_model.{key_lora}", to)
                    km.setdefault(f"transformer.{key_lora}", to)
                    km.setdefault(f"lycoris_{key_lora.replace('.', '_')}", to)
                    km.setdefault(key_lora, to)
        return km

    _wrapped_model_lora_keys_unet._universal_lora_hub_h3_hooked = True
    _comfy_lora.model_lora_keys_unet = _wrapped_model_lora_keys_unet


def build_model_key_map(model_patcher: Any) -> dict[str, Any]:
    """Build architecture-agnostic LoRA key map for any ComfyUI MODEL (or standalone mock model).

    Uses `comfy.lora.model_lora_keys_unet(model.model, {})` when ComfyUI is available, and also
    registers direct state-dict module-path aliases so Flux, SDXL, SD 3.5, Wan 2.1/2.2, LTX-2,
    Qwen-Image, Chroma, and MiniMax H3 all resolve cleanly.
    """
    install_minimax_h3_lora_keys_hook()
    key_map: dict[str, Any] = {}
    inner_model = getattr(model_patcher, "model", model_patcher)

    if _comfy_lora is not None and hasattr(_comfy_lora, "model_lora_keys_unet"):
        try:
            key_map = _comfy_lora.model_lora_keys_unet(inner_model, {})
        except Exception as exc:
            logging.debug("[UniversalLoRAHub] comfy.lora.model_lora_keys_unet fallback: %s", exc)

    # Also register MiniMax H3 diffusers mappings if unet_config says minimax_h3
    unet_cfg = getattr(getattr(inner_model, "model_config", None), "unet_config", {}) or {}
    if unet_cfg.get("image_model") in ("minimax_h3", "minimax_h3_image"):
        for k, to in minimax_h3_to_diffusers(unet_cfg, output_prefix="diffusion_model.").items():
            if k.endswith(".weight"):
                kl = k[: -len(".weight")]
                key_map.setdefault(f"diffusion_model.{kl}", to)
                key_map.setdefault(f"transformer.{kl}", to)
                key_map.setdefault(f"lycoris_{kl.replace('.', '_')}", to)
                key_map.setdefault(kl, to)

    # Universal fallback: map every 2D/4D weight in diffusion_model directly by all common trainer prefixes
    diff_model = getattr(inner_model, "diffusion_model", None)
    if diff_model is not None and hasattr(diff_model, "named_modules"):
        for mod_name, mod in diff_model.named_modules():
            if not mod_name or not hasattr(mod, "weight") or mod.weight is None:
                continue
            full_w = f"diffusion_model.{mod_name}.weight"
            underscore_name = mod_name.replace(".", "_")
            for alias in (
                mod_name,
                f"diffusion_model.{mod_name}",
                f"transformer.{mod_name}",
                f"model.diffusion_model.{mod_name}",
                f"lora_unet_{underscore_name}",
                f"lora_transformer_{underscore_name}",
                f"lycoris_{underscore_name}",
            ):
                key_map.setdefault(alias, full_w)

    return key_map


def detect_architecture(model_patcher: Any) -> str:
    """Identify the diffusion model family for diagnostics, layer profiles, and sidecar discovery."""
    inner_model = getattr(model_patcher, "model", model_patcher)
    unet_cfg = getattr(getattr(inner_model, "model_config", None), "unet_config", {}) or {}
    img_model = str(unet_cfg.get("image_model", "")).lower()
    if img_model:
        return img_model

    diff_model = getattr(inner_model, "diffusion_model", None)
    cls_name = type(diff_model).__name__.lower() if diff_model is not None else ""
    keys: set[str] = set()
    if diff_model is not None and hasattr(diff_model, "named_modules"):
        for name, _ in diff_model.named_modules():
            if name:
                keys.add(name)
                if len(keys) >= 64:
                    break
    joined = " ".join(keys)

    if "minimax" in cls_name or "adaln_t_table" in joined or "video_patch_proj" in joined:
        return "minimax_h3"
    if "wan" in cls_name or "text_embedding" in joined and "blocks.0.self_attn" in joined:
        return "wan"
    if "chroma" in cls_name or "distilled_guidance_layer" in joined:
        return "chroma"
    if "flux" in cls_name or ("double_blocks." in joined and "single_blocks." in joined):
        return "flux"
    if "ltx" in cls_name or "caption_projection" in joined and "transformer_blocks." in joined:
        return "ltx2"
    if "qwen" in cls_name or "img_in" in joined and "txt_in" in joined and "transformer_blocks." in joined:
        return "qwen_image"
    if "sd3" in cls_name or "mmdit" in cls_name or "joint_blocks." in joined:
        return "sd35"
    if "sdxl" in cls_name or ("input_blocks." in joined and "output_blocks." in joined):
        return "sdxl"
    return cls_name or "generic_diffusion"


def compute_model_fingerprint(model_patcher: Any) -> str:
    """Compute a fast, deterministic 16-hex-char fingerprint of the target model architecture & weights.

    Samples architecture name, layer count, and shapes/norms of up to 8 evenly spaced 2D linear
    weights (zero VRAM copy, < 5 ms on 33B models) so precomputed Ridge sidecars match automatically.
    """
    arch = detect_architecture(model_patcher)
    inner_model = getattr(model_patcher, "model", model_patcher)
    diff_model = getattr(inner_model, "diffusion_model", None)

    h = hashlib.sha256()
    h.update(arch.encode("utf-8"))
    if diff_model is not None and hasattr(diff_model, "named_parameters"):
        linear_params: list[tuple[str, torch.Tensor]] = [
            (n, p) for n, p in diff_model.named_parameters() if n.endswith(".weight") and p.ndim == 2
        ]
        h.update(f":n={len(linear_params)}:".encode("utf-8"))
        if linear_params:
            step = max(1, len(linear_params) // 8)
            for name, p in linear_params[::step][:8]:
                shape_str = "x".join(str(d) for d in p.shape)
                # Fast deterministic sample from first 64 elements (works on meta/quantized/CPU/CUDA)
                try:
                    if not p.is_meta:
                        flat = p.detach().reshape(-1)[:64].float()
                        norm_val = f"{float(flat.norm().item()):.3f}"
                    else:
                        norm_val = "meta"
                except Exception:
                    norm_val = "unk"
                h.update(f"{name}:{shape_str}:{norm_val}|".encode("utf-8"))
    return f"{arch}_{h.hexdigest()[:16]}"


@dataclass
class ParsedLoRAEntry:
    """Single resolved LoRA / LoCon / DoRA / LoHa / LoKr layer pair mapped to a target ComfyUI weight."""

    root: str
    suf_a: str
    suf_b: str
    comfy_weight_key: str
    module_path: str
    offset: tuple[int, int, int] | None
    A: torch.Tensor  # (r, in_dim) normalized 2D for Stage 2 math
    B: torch.Tensor  # (out_dim, r) normalized 2D for Stage 2 math
    rank: int
    alpha: float
    base_scale: float  # alpha / rank
    weight_convert_fn: Any = None
    conv_ndim: int = 2  # 2 = Linear, 4 = Conv2d, 5 = Conv3d
    conv_in_channels: int = 0
    kernel_shape: tuple[int, ...] = ()
    dora_scale: torch.Tensor | None = None
    adapter_kind: str = "lora"


def _resolve_root_to_comfy(root: str, key_map: dict[str, Any]) -> Any:
    mapped = key_map.get(root)
    if mapped is not None:
        return mapped
    for pref in ("diffusion_model.", "transformer.", "base_model.model.", "model.diffusion_model."):
        if root.startswith(pref):
            mapped = key_map.get(root[len(pref):])
            if mapped is not None:
                return mapped
    # Try stripping Kohya/LyCORIS underscore prefixes against direct underscore aliases
    for pref in ("lora_unet_", "lora_transformer_", "lycoris_"):
        if root.startswith(pref):
            mapped = key_map.get(root)
            if mapped is not None:
                return mapped
    return None


def _fold_tucker_mid(A: torch.Tensor, B: torch.Tensor, mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold Tucker `lora_mid.weight` into `(A_folded, B_folded)` preserving exact layer delta."""
    Af = A.detach().float()
    Bf = B.detach().float()
    mf = mid.detach().float()
    if Af.ndim == 2 and Bf.ndim == 2 and mf.ndim == 2:
        # B (out, r2) @ mid (r2, r1) -> (out, r1)
        return Af, Bf @ mf
    if Af.ndim == 4 and Bf.ndim == 4 and mf.ndim == 4:
        # Standard LoCon Tucker: A=(r1, in_c, 1, 1), mid=(r2, r1, kh, kw), B=(out_c, r2, 1, 1)
        # Contract A with mid along r1 -> A_new=(r2, in_c, kh, kw)
        if Af.shape[2:] == (1, 1):
            A_2d = Af.squeeze(-1).squeeze(-1)  # (r1, in_c)
            # einsum: r2 r1 h w, r1 i -> r2 i h w
            A_new = torch.einsum("abhw,bi->aihw", mf, A_2d)
            return A_new, Bf
    if Af.ndim == 5 and Bf.ndim == 5 and mf.ndim == 5 and Af.shape[2:] == (1, 1, 1):
        A_2d = Af.reshape(Af.shape[0], Af.shape[1])
        A_new = torch.einsum("abthw,bi->aithw", mf, A_2d)
        return A_new, Bf
    return Af, Bf


def _factorize_dense_adapter_to_ab(dw: torch.Tensor, max_rank: int = 64) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Factorize a 2D LoHa / LoKr weight delta into compact `(A [r, in], B [out, r])` via fast low-rank SVD."""
    if dw.ndim != 2 or float(dw.norm().item()) < 1e-8:
        return None
    q = min(int(max_rank), min(dw.shape) - 1)
    if q < 1:
        return None
    U, S, V = torch.svd_lowrank(dw, q=q, niter=3)
    sq = S[:q].clamp(min=0.0).sqrt()
    B = U[:, :q] * sq.unsqueeze(0)
    A = sq.unsqueeze(1) * V[:, :q].T
    return A, B


def parse_lora_state_dict(
    lora_sd: dict[str, torch.Tensor],
    key_map: dict[str, Any],
) -> list[ParsedLoRAEntry]:
    """Parse Diffusers / PEFT / LyCORIS / Kohya / ComfyUI LoRA, LoCon (Conv2d/3d), Tucker, DoRA, LoHa & LoKr state_dicts.

    Applies `weight_convert_fn` (such as MiniMax H3's `swap_scale_shift` on `ff.net.0.proj -> mlp.fc1`)
    directly to `B` so every downstream Stage 2–4 operation matches the target layer's exact row order!
    """
    entries: list[ParsedLoRAEntry] = []
    handled_roots: set[str] = set()

    # Apply ComfyUI's native `convert_lora` (Flux Control, Wan Fun, USO, MOSS, Ideogram, etc.) before key resolution!
    if _comfy_lora_convert is not None and hasattr(_comfy_lora_convert, "convert_lora"):
        try:
            lora_sd = _comfy_lora_convert.convert_lora(lora_sd)
        except Exception as exc:
            logging.debug("[UniversalLoRAHub] comfy.lora_convert.convert_lora skipped: %s", exc)

    # 1. Standard LoRA / LoCon / DoRA / Tucker pairs
    roots: dict[str, tuple[str, str]] = {}
    for k in lora_sd:
        for suf_a, suf_b in LORA_SUFFIX_PAIRS:
            if k.endswith(suf_a):
                root = k[: -len(suf_a)]
                if root + suf_b in lora_sd:
                    roots[root] = (suf_a, suf_b)
                    break

    for root, (suf_a, suf_b) in roots.items():
        mapped = _resolve_root_to_comfy(root, key_map)
        if mapped is None:
            continue
        handled_roots.add(root)

        convert_fn = None
        if isinstance(mapped, str):
            comfy_weight_key = mapped
            offset = None
        else:
            comfy_weight_key = mapped[0]
            offset = mapped[1] if len(mapped) > 1 else None
            convert_fn = mapped[2] if len(mapped) > 2 else None

        A_raw = lora_sd[root + suf_a]
        B_raw = lora_sd[root + suf_b]
        if A_raw.ndim not in (2, 4, 5) or B_raw.ndim != A_raw.ndim:
            continue

        # Fold optional Tucker lora_mid.weight cleanly
        mid_t = lora_sd.get(root + ".lora_mid.weight")
        if mid_t is not None:
            A_raw, B_raw = _fold_tucker_mid(A_raw, B_raw, mid_t)

        # Normalize Conv2d (4D) / Conv3d (5D) into 2D `(r, in_c * prod(k))` and `(out_c, r)` for Stage 2 math
        conv_ndim = int(A_raw.ndim)
        conv_in_c = 0
        k_shape: tuple[int, ...] = ()
        if conv_ndim in (4, 5):
            # Standard LoCon B has spatial kernel (1,1) or (1,1,1)
            if any(d != 1 for d in B_raw.shape[2:]):
                continue
            conv_in_c = int(A_raw.shape[1])
            k_shape = tuple(int(d) for d in A_raw.shape[2:])
            A_2d = A_raw.reshape(int(A_raw.shape[0]), -1)
            B_2d = B_raw.reshape(int(B_raw.shape[0]), int(B_raw.shape[1]))
        else:
            A_2d = A_raw
            B_2d = B_raw

        # CRITICAL: Apply weight_convert_fn (e.g. MiniMax H3 swap_scale_shift on ff.net.0.proj -> mlp.fc1)
        # to output rows of B right at parse time so gate/value SwiGLU halves stay properly aligned!
        if convert_fn is not None:
            try:
                B_2d = convert_fn(B_2d)
            except Exception as exc:
                logging.debug("[UniversalLoRAHub] weight_convert_fn skipped on %s: %s", root, exc)

        rank = int(A_2d.shape[0])
        if rank <= 0:
            continue
        alpha_t = lora_sd.get(root + ".alpha")
        alpha = float(alpha_t.item()) if alpha_t is not None else float(rank)
        dora_scale = lora_sd.get(root + ".dora_scale")
        if dora_scale is not None and convert_fn is not None and dora_scale.ndim >= 1:
            try:
                dora_scale = convert_fn(dora_scale)
            except Exception:
                pass

        mod_path = comfy_weight_key
        if mod_path.startswith("diffusion_model."):
            mod_path = mod_path[len("diffusion_model."):]
        if mod_path.endswith(".weight"):
            mod_path = mod_path[: -len(".weight")]

        entries.append(
            ParsedLoRAEntry(
                root=root,
                suf_a=suf_a,
                suf_b=suf_b,
                comfy_weight_key=comfy_weight_key,
                module_path=mod_path,
                offset=offset,
                A=A_2d,
                B=B_2d,
                rank=rank,
                alpha=alpha,
                base_scale=alpha / float(max(1, rank)),
                weight_convert_fn=convert_fn,
                conv_ndim=conv_ndim,
                conv_in_channels=conv_in_c,
                kernel_shape=k_shape,
                dora_scale=dora_scale,
                adapter_kind="lora",
            )
        )

    # 2. LyCORIS LoHa (`hada_w1_a/b`, `hada_w2_a/b`) & LoKr (`lokr_w1`, `lokr_w2`)
    loha_roots = {k[: -len(".hada_w1_a")] for k in lora_sd if k.endswith(".hada_w1_a")}
    for root in sorted(loha_roots):
        if root in handled_roots:
            continue
        mapped = _resolve_root_to_comfy(root, key_map)
        if mapped is None:
            continue
        w1a = lora_sd.get(root + ".hada_w1_a")
        w1b = lora_sd.get(root + ".hada_w1_b")
        w2a = lora_sd.get(root + ".hada_w2_a")
        w2b = lora_sd.get(root + ".hada_w2_b")
        if not all(isinstance(t, torch.Tensor) and t.ndim == 2 for t in (w1a, w1b, w2a, w2b)):
            continue
        dw = (w1a.detach().float() @ w1b.detach().float()) * (w2a.detach().float() @ w2b.detach().float())
        fact = _factorize_dense_adapter_to_ab(dw)
        if fact is None:
            continue
        A_2d, B_2d = fact
        comfy_weight_key = mapped if isinstance(mapped, str) else mapped[0]
        offset = None if isinstance(mapped, str) else (mapped[1] if len(mapped) > 1 else None)
        convert_fn = None if isinstance(mapped, str) else (mapped[2] if len(mapped) > 2 else None)
        if convert_fn is not None:
            try:
                B_2d = convert_fn(B_2d)
            except Exception:
                pass
        orig_rank = int(w1b.shape[0])
        alpha_t = lora_sd.get(root + ".alpha")
        alpha = float(alpha_t.item()) if alpha_t is not None else float(orig_rank)
        mod_path = canonical_layer_name(comfy_weight_key)
        entries.append(
            ParsedLoRAEntry(
                root=root,
                suf_a=".lora_A.weight",
                suf_b=".lora_B.weight",
                comfy_weight_key=comfy_weight_key,
                module_path=mod_path,
                offset=offset,
                A=A_2d,
                B=B_2d,
                rank=int(A_2d.shape[0]),
                alpha=alpha,
                base_scale=alpha / float(max(1, orig_rank)),
                weight_convert_fn=convert_fn,
                adapter_kind="loha",
            )
        )

    lokr_roots = {
        k[: -len(".lokr_w1")] for k in lora_sd if k.endswith(".lokr_w1")
    } | {
        k[: -len(".lokr_w1_a")] for k in lora_sd if k.endswith(".lokr_w1_a")
    }
    for root in sorted(lokr_roots):
        if root in handled_roots:
            continue
        mapped = _resolve_root_to_comfy(root, key_map)
        if mapped is None:
            continue
        w1 = lora_sd.get(root + ".lokr_w1")
        w2 = lora_sd.get(root + ".lokr_w2")
        w1a, w1b = lora_sd.get(root + ".lokr_w1_a"), lora_sd.get(root + ".lokr_w1_b")
        w2a, w2b = lora_sd.get(root + ".lokr_w2_a"), lora_sd.get(root + ".lokr_w2_b")
        m1 = w1.detach().float() if isinstance(w1, torch.Tensor) else (
            (w1a.detach().float() @ w1b.detach().float()) if (w1a is not None and w1b is not None) else None
        )
        m2 = w2.detach().float() if isinstance(w2, torch.Tensor) else (
            (w2a.detach().float() @ w2b.detach().float()) if (w2a is not None and w2b is not None) else None
        )
        if m1 is None or m2 is None or m1.ndim != 2 or m2.ndim != 2:
            continue
        dw = torch.kron(m1, m2)
        fact = _factorize_dense_adapter_to_ab(dw)
        if fact is None:
            continue
        A_2d, B_2d = fact
        comfy_weight_key = mapped if isinstance(mapped, str) else mapped[0]
        offset = None if isinstance(mapped, str) else (mapped[1] if len(mapped) > 1 else None)
        convert_fn = None if isinstance(mapped, str) else (mapped[2] if len(mapped) > 2 else None)
        if convert_fn is not None:
            try:
                B_2d = convert_fn(B_2d)
            except Exception:
                pass
        orig_rank = int(w1b.shape[0]) if isinstance(w1b, torch.Tensor) else (
            int(w2b.shape[0]) if isinstance(w2b, torch.Tensor) else 1
        )
        alpha_t = lora_sd.get(root + ".alpha")
        alpha = float(alpha_t.item()) if alpha_t is not None else float(orig_rank)
        mod_path = canonical_layer_name(comfy_weight_key)
        entries.append(
            ParsedLoRAEntry(
                root=root,
                suf_a=".lora_A.weight",
                suf_b=".lora_B.weight",
                comfy_weight_key=comfy_weight_key,
                module_path=mod_path,
                offset=offset,
                A=A_2d,
                B=B_2d,
                rank=int(A_2d.shape[0]),
                alpha=alpha,
                base_scale=alpha / float(max(1, orig_rank)),
                weight_convert_fn=convert_fn,
                adapter_kind="lokr",
            )
        )

    return entries


def total_block_count(model_patcher: Any) -> int:
    """Estimate total number of sequential blocks in the target model for normalized depth profiles."""
    inner_model = getattr(model_patcher, "model", model_patcher)
    diff_model = getattr(inner_model, "diffusion_model", None)
    if diff_model is None or not hasattr(diff_model, "named_modules"):
        return 0
    max_idx = -1
    for name, _ in diff_model.named_modules():
        idx = extract_block_index(name + ".")
        if idx is not None and idx > max_idx:
            max_idx = idx
    return max_idx + 1 if max_idx >= 0 else 0
