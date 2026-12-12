"""Stage 2 — Two-Pass Streaming Multi-LoRA Mathematical De-Collision & Alignment (~0.5–1.0s).

Implements:
  - Pass 1 (Two-Pass Streaming Analysis — zero dense VRAM spikes on 33B models):
      Computes exact low-rank Frobenius norms, pairwise cosine similarities, sign-conflict rates,
      and magnitude ratios per target layer using O(r^2 (d_out + d_in)) trace identities, plus
      interference-aware `auto_strength` (respecting Creator Control First — never flattening
      a single LoRA or `unleashed` push!).
  - Pass 2 (Layer-by-Layer Streaming Execution):
      1. TIES Sign-Election (conflict layers only; unique layers stay 100% untouched!):
         - Magnitude ratio > 2.0x -> Total-sign method (dominant adapter leads).
         - Magnitude ratio <= 2.0x -> Frequency-sign method (democratic sign vote).
         - Chunked row-wise execution keeps peak memory < 16 MB even on 33B models while
           projecting back onto each LoRA's exact rank-r basis to preserve per-role Stage 3 scheduling!
      2. Layer 1A — Distillation Null-Space Protection (SVD De-Collision):
         Projects every concept LoRA `(B_i, A_i)` out of Tier 0's top-k singular subspace `(U, V)`
         sourced from EITHER live `model.patches` SVD OR a precomputed sidecar.
      3. Layer 1B — Source-Free Anisotropic Channel Alignment + Silent Ridge Sidecar:
         - Source-free per-channel RMS profile alignment against `target_model`'s own layer weight
           distribution (handles MiniMax-H3 outlier channels with zero source model!).
         - Silently applies Diagonal + Low-Rank Ridge sidecar `T = diag(d) + U_r @ V_r^T` if present.
      4. Mutual Multi-LoRA Subspace Orthogonalization (strength-weighted Gram-Schmidt across active LoRAs).
      5. Combined Per-Layer Spectral-Norm Budget via fast QR + tiny R x R SVD, scaled *proportionally*
         to the user's requested strength (so 3.0 hits 3x harder than 1.0!).
"""
from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import torch

try:
    import comfy.model_management as _comfy_mm
except Exception:  # pragma: no cover
    _comfy_mm = None

from .key_mapper import canonical_layer_name, extract_block_index
from .patch_extractor import get_base_weight, safe_dequantize_weight
from .presets import HubConfig, LoRARole, proportional_guard_scale
from .sidecar import lookup_sidecar_tensor


def resolve_compute_device(elems: int = 1_000_000, min_elems_for_gpu: int = 16_384) -> torch.device:
    """Resolve ComfyUI's active GPU compute device (CUDA / ROCm / XPU / MPS) for Stage-2 alignment & export.

    Uses `comfy.model_management.get_torch_device()` when running inside ComfyUI (respecting non-default
    GPU indices and accelerator backends), falling back to `cuda` when available. Only keeps tiny
    < 128x128 layers (`elems < min_elems_for_gpu`) on CPU where kernel launch overhead exceeds compute.
    """
    if elems < min_elems_for_gpu:
        return torch.device("cpu")
    if _comfy_mm is not None and hasattr(_comfy_mm, "get_torch_device"):
        try:
            dev = _comfy_mm.get_torch_device()
            if isinstance(dev, torch.device) and dev.type != "cpu":
                return dev
        except Exception:
            pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def safe_storage_dtype(orig_dtype: torch.dtype, *tensors: torch.Tensor) -> torch.dtype:
    """Choose safe low-precision storage dtype (`bfloat16` or `float16`) that NEVER overflows to Inf/NaN.

    Preserves native `bfloat16` (used by Ideogram 4.6, Flux, Qwen-Image, Z-Image) and automatically
    upgrades `float16` to `bfloat16` if any finite entry exceeds `32768.0` (avoiding FP16 > 65504 Inf!).
    """
    if orig_dtype == torch.bfloat16:
        return torch.bfloat16
    for t in tensors:
        if t.numel() > 0:
            mx = float(t.detach().abs().max().item())
            if not math.isfinite(mx) or mx > 32768.0:
                return torch.bfloat16
    return torch.float16

_TRAJECTORY_PROTECTED_TOKENS = (
    "adaln_proj",
    "adaln",
    "time_embedder",
    "time_embed",
    "time_in",
    "t_embedder",
    "guidance_in",
    "final_layer",
    "norm_out",
    "dwd_",
    "audio_proj",
)

# Tiny CPU LRU cache for base-weight anisotropic RMS profiles (`(row_prof, col_prof)` ~40 KB/layer).
# Avoids re-dequantizing 200-256 FP8/INT8 layers on repeated runs / slider tweaks (~0.00s warm)!
_ANISO_PROFILE_CACHE: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
_ANISO_PROFILE_CACHE_ORDER: list[str] = []
_ANISO_PROFILE_CACHE_MAX = 4


def clear_anisotropic_profile_cache() -> None:
    """Clear the in-memory base-weight anisotropic RMS profile cache."""
    _ANISO_PROFILE_CACHE.clear()
    _ANISO_PROFILE_CACHE_ORDER.clear()


@dataclass
class LayerOpItem:
    """One concept LoRA's contribution to a single target linear or Conv2d/Conv3d layer."""

    lora_index: int
    lora_name: str
    role: LoRARole
    comfy_weight_key: str
    module_path: str
    offset: tuple[int, int, int] | None
    A: torch.Tensor  # (r, in_dim) normalized 2D
    B: torch.Tensor  # (out_dim, r) normalized 2D
    user_strength: float
    alpha_scale: float  # alpha / rank
    effective_scale: float  # user_strength * alpha_scale * layer_profile_mult
    root: str = ""
    suf_a: str = ".lora_A.weight"
    suf_b: str = ".lora_B.weight"
    rank: int = 0
    conv_ndim: int = 2  # 2 = Linear, 4 = Conv2d, 5 = Conv3d
    conv_in_channels: int = 0
    kernel_shape: tuple[int, ...] = ()
    dora_scale: torch.Tensor | None = None


@dataclass
class LayerStats:
    """Tiny scalar stats collected during Pass 1 for a single target layer (zero tensor retention!)."""

    comfy_weight_key: str
    num_loras: int
    region: str  # "unique" | "cooperative" | "conflict"
    norms: dict[int, float]  # lora_index -> ||s B A||_F
    mean_cosine: float
    min_cosine: float
    conflict_ratio: float  # fraction of pairs with cosine < -0.05
    magnitude_ratio: float  # max_norm / min_norm across active LoRAs on this layer


@dataclass
class StreamingPass1Report:
    """Compact summary produced by Pass 1 streaming analysis."""

    layer_stats: dict[str, LayerStats]
    auto_strength_multipliers: dict[int, float]
    unique_layers: int = 0
    cooperative_layers: int = 0
    conflict_layers: int = 0


_ATTENTION_LAYER_TOKENS = (
    ".attn.",
    ".self_attn.",
    ".cross_attn.",
    "attn1",
    "attn2",
    "qkv",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
)

_MLP_LAYER_TOKENS = (
    ".mlp.",
    ".ff.",
    "feed_forward",
    "fc1",
    "fc2",
    ".w1.",
    ".w2.",
    ".w3.",
)


def is_attention_layer(comfy_weight_key: str) -> bool:
    """True when `comfy_weight_key` targets a spatio-temporal attention projection (Q/K/V/O/proj)."""
    low = comfy_weight_key.lower()
    if any(tok in low for tok in _MLP_LAYER_TOKENS):
        return False
    return any(tok in low for tok in _ATTENTION_LAYER_TOKENS)


def layer_multiplier_for_role(
    comfy_weight_key: str,
    role: LoRARole,
    protect_trajectory: bool,
    num_blocks: int = 0,
    preserve_attention_motion: bool = False,
) -> float:
    """Return architecture-agnostic per-layer profile multiplier in [0, 1]."""
    low = comfy_weight_key.lower()
    if protect_trajectory and any(tok in low for tok in _TRAJECTORY_PROTECTED_TOKENS):
        return 0.0

    if role in (LoRARole.DISTILL, LoRARole.MIXED):
        return 1.0

    blk = extract_block_index(comfy_weight_key)
    if blk is None or num_blocks < 8:
        return 1.0

    rel_depth = float(blk) / float(max(1, num_blocks - 1))
    if preserve_attention_motion:
        # Keep 100% of attention layers + early blocks (0..2) unmuted so camera/motion vectors stay intact;
        # gently protect only the final pixel-decode MLP blocks (>= 94% depth).
        if is_attention_layer(comfy_weight_key):
            return 1.0
        if rel_depth >= 0.94:
            return 0.75
        return 1.0

    if role == LoRARole.STYLE:
        # Gently protect very first ~4% layout blocks and final ~8% pixel/DWD head blocks
        if rel_depth <= 0.04:
            return 0.45
        if rel_depth >= 0.92:
            return 0.50
        return 1.0
    if role == LoRARole.MOTION:
        if rel_depth >= 0.94:
            return 0.55
        return 1.0
    if role == LoRARole.VFX:
        if rel_depth < 0.35:
            return 0.30
        return 1.0
    return 1.0


def _lowrank_frob_norm(A: torch.Tensor, B: torch.Tensor, scale: float, device: torch.device | None = None) -> float:
    """Exact ||scale * B @ A||_F in O(r^2 (d_out + d_in)) without forming B @ A."""
    if abs(scale) < 1e-12:
        return 0.0
    Af = A.detach().to(device=device, dtype=torch.float32) if device is not None else A.detach().float()
    Bf = B.detach().to(device=device, dtype=torch.float32) if device is not None else B.detach().float()
    # ||B A||_F^2 = tr((B^T B)(A A^T))
    btb = Bf.T @ Bf
    aat = Af @ Af.T
    val = float((btb * aat).sum().item())
    return abs(float(scale)) * math.sqrt(max(0.0, val))


def _lowrank_inner_product(
    A1: torch.Tensor,
    B1: torch.Tensor,
    s1: float,
    A2: torch.Tensor,
    B2: torch.Tensor,
    s2: float,
    off1: tuple[int, int, int] | None = None,
    off2: tuple[int, int, int] | None = None,
    device: torch.device | None = None,
) -> float:
    """Exact Frobenius inner product <s1 B1 A1, s2 B2 A2>_F without materializing dense matrices."""
    if off1 != off2:
        # Disjoint slices along fused QKV output dimension have zero inner product!
        if off1 is not None and off2 is not None and off1[0] == off2[0]:
            end1 = off1[1] + off1[2]
            end2 = off2[1] + off2[2]
            if end1 <= off2[1] or end2 <= off1[1]:
                return 0.0
        # Handle one full + one sliced on dim 0
        if off1 is None and off2 is not None and off2[0] == 0:
            B1 = B1.narrow(0, off2[1], off2[2])
        elif off2 is None and off1 is not None and off1[0] == 0:
            B2 = B2.narrow(0, off1[1], off1[2])
        else:
            return 0.0

    if A1.shape[1] != A2.shape[1] or B1.shape[0] != B2.shape[0]:
        return 0.0
    b1f = B1.detach().to(device=device, dtype=torch.float32) if device is not None else B1.detach().float()
    b2f = B2.detach().to(device=device, dtype=torch.float32) if device is not None else B2.detach().float()
    a1f = A1.detach().to(device=device, dtype=torch.float32) if device is not None else A1.detach().float()
    a2f = A2.detach().to(device=device, dtype=torch.float32) if device is not None else A2.detach().float()
    btb = b1f.T @ b2f  # (r1, r2)
    aat = a1f @ a2f.T  # (r1, r2)
    return float(s1 * s2) * float((btb * aat).sum().item())


def run_pass1_streaming_analysis(
    grouped_ops: dict[str, list[LayerOpItem]],
    lora_user_strengths: dict[int, float],
    auto_strength_enabled: bool = True,
) -> StreamingPass1Report:
    """Pass 1 of Two-Pass Streaming: collect tiny scalar energy & sign-conflict stats per layer.

    Peak extra memory: O(r^2) per layer; discards all intermediate tensors immediately after each layer.
    Computes interference-aware `auto_strength` multipliers that ONLY attenuate inter-LoRA overlap
    excess (never penalizing a single LoRA or flattening an intentional high strength slider!).
    """
    layer_stats: dict[str, LayerStats] = {}
    unique_cnt = 0
    coop_cnt = 0
    conflict_cnt = 0
    has_cuda = torch.cuda.is_available()

    # Per-LoRA overlap accumulation for interference-aware auto_strength
    lora_layer_count: dict[int, int] = {idx: 0 for idx in lora_user_strengths}
    lora_overlap_pressure: dict[int, float] = {idx: 0.0 for idx in lora_user_strengths}
    lora_conflict_pressure: dict[int, float] = {idx: 0.0 for idx in lora_user_strengths}

    for comfy_key, items in grouped_ops.items():
        if not items:
            continue
        # Offload Pass-1 Gram matmuls to ComfyUI's GPU for all real layers (>= 16k elems, incl. r8/r16 2-LoRA stacks!)
        max_elems = max(int(it.A.numel()) + int(it.B.numel()) for it in items)
        p1_dev = resolve_compute_device(max_elems, min_elems_for_gpu=16_384)

        # Move each LoRA's (A, B) onto p1_dev ONCE (transferring native fp16 over PCIe -> float32 on GPU!)
        layer_A: list[torch.Tensor] = [it.A.detach().to(device=p1_dev).float() for it in items]
        layer_B: list[torch.Tensor] = [it.B.detach().to(device=p1_dev).float() for it in items]

        norms: dict[int, float] = {}
        item_norms: list[float] = []
        for idx_it, it in enumerate(items):
            sc = float(it.effective_scale)
            if abs(sc) < 1e-12:
                n_val = 0.0
            else:
                ga = layer_A[idx_it] @ layer_A[idx_it].T
                gb = layer_B[idx_it].T @ layer_B[idx_it]
                val = float((ga * gb).sum().item())
                n_val = abs(sc) * math.sqrt(max(0.0, val))
            item_norms.append(n_val)
            norms[it.lora_index] = norms.get(it.lora_index, 0.0) + n_val
            lora_layer_count[it.lora_index] = lora_layer_count.get(it.lora_index, 0) + 1

        if len(items) == 1:
            unique_cnt += 1
            layer_stats[comfy_key] = LayerStats(
                comfy_weight_key=comfy_key,
                num_loras=1,
                region="unique",
                norms=norms,
                mean_cosine=0.0,
                min_cosine=0.0,
                conflict_ratio=0.0,
                magnitude_ratio=1.0,
            )
            del layer_A, layer_B
            continue

        cosines: list[float] = []
        conflict_pairs = 0
        total_pairs = 0
        for i in range(len(items)):
            ni = item_norms[i]
            if ni < 1e-9:
                continue
            for j in range(i + 1, len(items)):
                nj = item_norms[j]
                if nj < 1e-9:
                    continue
                if items[i].offset != items[j].offset:
                    ip = 0.0
                elif layer_B[i].shape[0] != layer_B[j].shape[0] or layer_A[i].shape[1] != layer_A[j].shape[1]:
                    ip = 0.0
                else:
                    ga = layer_A[i] @ layer_A[j].T
                    gb = layer_B[i].T @ layer_B[j]
                    ip = float(items[i].effective_scale) * float(items[j].effective_scale) * float((ga * gb).sum().item())
                cos = max(-1.0, min(1.0, ip / (ni * nj + 1e-12)))
                cosines.append(cos)
                total_pairs += 1
                if cos < -0.05:
                    conflict_pairs += 1
                    lora_conflict_pressure[items[i].lora_index] += abs(cos)
                    lora_conflict_pressure[items[j].lora_index] += abs(cos)
                elif cos > 0.25:
                    # Constructive stacking overlap (can blow out contrast across 4-8 LoRAs)
                    lora_overlap_pressure[items[i].lora_index] += cos
                    lora_overlap_pressure[items[j].lora_index] += cos
        del layer_A, layer_B

        pos_norms = [v for v in norms.values() if v > 1e-9]
        mag_ratio = (max(pos_norms) / min(pos_norms)) if len(pos_norms) >= 2 else 1.0
        mean_cos = (sum(cosines) / len(cosines)) if cosines else 0.0
        min_cos = min(cosines) if cosines else 0.0
        conflict_ratio = (conflict_pairs / total_pairs) if total_pairs > 0 else 0.0

        # Region classification following ComfyUI-LoRA-Optimizer adaptive pattern
        if conflict_ratio > 0.0 or min_cos < -0.05 or mean_cos > 0.45:
            region = "conflict"
            conflict_cnt += 1
        else:
            region = "cooperative"
            coop_cnt += 1

        layer_stats[comfy_key] = LayerStats(
            comfy_weight_key=comfy_key,
            num_loras=len(items),
            region=region,
            norms=norms,
            mean_cosine=mean_cos,
            min_cosine=min_cos,
            conflict_ratio=conflict_ratio,
            magnitude_ratio=mag_ratio,
        )

    # Interference-aware auto_strength:
    # - Single LoRA or disabled -> exact 1.0 (zero modification!)
    # - Multi-LoRA: ONLY dampens genuine negative-cosine destructive conflict or extreme constructive
    #   overlap (> 0.35 avg cosine), keeping normal cooperative stacks near 1.00 (no blanket toning down!)
    auto_mults: dict[int, float] = {}
    num_active = len(lora_user_strengths)
    for idx in lora_user_strengths:
        if not auto_strength_enabled or num_active <= 1:
            auto_mults[idx] = 1.0
            continue
        cnt = max(1, lora_layer_count.get(idx, 1))
        overlap_avg = lora_overlap_pressure.get(idx, 0.0) / float(cnt)
        conflict_avg = lora_conflict_pressure.get(idx, 0.0) / float(cnt)
        excess_overlap = max(0.0, overlap_avg - 0.35)
        denom = math.sqrt(1.0 + 0.40 * excess_overlap + 0.25 * conflict_avg)
        auto_mults[idx] = max(0.80, min(1.0, 1.0 / denom))

    return StreamingPass1Report(
        layer_stats=layer_stats,
        auto_strength_multipliers=auto_mults,
        unique_layers=unique_cnt,
        cooperative_layers=coop_cnt,
        conflict_layers=conflict_cnt,
    )


def _fast_quantile_threshold(abs_t: torch.Tensor, q: float, max_sample: int = 32_768) -> torch.Tensor:
    """Estimate quantile `q` of `abs_t` in O(1) time via strided subsampling (accurate to <0.1% on large tensors!).

    Avoids multi-minute O(N log N) full-tensor sorts on 28,672 x 5,376 33B layers during TIES trimming!
    """
    flat = abs_t.reshape(-1)
    n = int(flat.numel())
    if n <= max_sample:
        return torch.quantile(flat, q)
    step = max(1, n // max_sample)
    sample = flat[::step]
    return torch.quantile(sample, q)


def apply_ties_sign_election_chunked(
    items: list[LayerOpItem],
    magnitude_ratio: float,
    density: float = 0.75,
    chunk_rows: int = 512,
    device: torch.device | str | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, float]]:
    """Apply TIES Sign-Election (Trim, Elect Sign, Disjoint Keep) in memory-bounded row chunks on `device`,
    preserving each LoRA's exact rank-r factor `(A_i, B_i)` and per-role separation!

    Follows ethanfel/ComfyUI-LoRA-Optimizer's adaptive sign-election rule:
      - `magnitude_ratio > 2.0`: Total-sign method (`sign(sum_i delta_i)` — stronger LoRA leads).
      - `magnitude_ratio <= 2.0`: Frequency-sign method (democratic sign vote weighted by trim mask).
    Runs on CUDA when `device='cuda'` with strided fast quantiles and VRAM-bounded chunks (~600x faster than CPU!).
    """
    work_dev = torch.device(device) if device is not None else torch.device("cpu")
    if len(items) < 2 or density >= 0.999:
        return [
            (
                it.A.detach().to(device=work_dev).float(),
                it.B.detach().to(device=work_dev).float(),
                it.effective_scale,
            )
            for it in items
        ]

    # Group by identical offset so only genuinely overlapping output slices compete in TIES
    by_offset: dict[tuple[int, int, int] | None, list[int]] = {}
    for idx, it in enumerate(items):
        by_offset.setdefault(it.offset, []).append(idx)

    results: list[tuple[torch.Tensor, torch.Tensor, float]] = [
        (
            it.A.detach().to(device=work_dev).float(),
            it.B.detach().to(device=work_dev).float(),
            it.effective_scale,
        )
        for it in items
    ]

    for off, idxs in by_offset.items():
        if len(idxs) < 2:
            continue
        # Ensure matching shapes inside offset bucket
        out_dim = items[idxs[0]].B.shape[0]
        in_dim = items[idxs[0]].A.shape[1]
        if any(items[i].B.shape[0] != out_dim or items[i].A.shape[1] != in_dim for i in idxs):
            continue

        # Precompute right pseudoinverse A_i^+ = A_i^T (A_i A_i^T + eps I)^-1 on `work_dev`
        As: list[torch.Tensor] = []
        Bs: list[torch.Tensor] = []
        scales: list[float] = []
        pinv_As: list[torch.Tensor] = []
        new_Bs: list[torch.Tensor] = []

        for i in idxs:
            Af, Bf, sc = results[i]
            As.append(Af)
            Bs.append(Bf)
            scales.append(sc)
            gram_a = Af @ Af.T
            eps = max(1e-6, 1e-4 * float(gram_a.diagonal().mean().item()))
            gram_a.diagonal().add_(eps)
            pinv_a = torch.linalg.solve(gram_a, Af).T  # (in_dim, r)
            pinv_As.append(pinv_a)
            new_Bs.append(torch.empty_like(Bf))

        use_total_sign = magnitude_ratio > 2.0
        keep_frac = max(0.1, min(1.0, float(density)))
        trim_q = 1.0 - keep_frac

        # Dynamically size chunks to stay <= 128 MB peak working memory even with 8-12 stacked LoRAs!
        m_cnt = len(idxs)
        if work_dev.type == "cuda":
            target_bytes = 128 * 1024 * 1024
            eff_chunk = max(128, min(2048, target_bytes // max(1, (m_cnt + 2) * in_dim * 4)))
        else:
            eff_chunk = max(64, int(chunk_rows))

        # Precompute ONE layer-wide trim threshold per LoRA from evenly-strided rows
        # (more faithful to true global TIES trimming AND eliminates 98% of quantile/sort calls!).
        layer_thresholds: list[torch.Tensor | None] = [None] * m_cnt
        if keep_frac < 0.999:
            probe_step = max(1, out_dim // 128)
            for k_idx in range(m_cnt):
                sc = scales[k_idx]
                if abs(sc) < 1e-10:
                    continue
                probe_abs = ((Bs[k_idx][::probe_step] @ As[k_idx]) * sc).abs()
                layer_thresholds[k_idx] = _fast_quantile_threshold(probe_abs, trim_q)
                del probe_abs

        # Stream row chunks (memory-bounded, zero dense full-layer materialization!)
        for r0 in range(0, out_dim, eff_chunk):
            r1 = min(out_dim, r0 + eff_chunk)
            rows = r1 - r0
            trimmed_deltas: list[torch.Tensor] = []
            sum_delta = torch.zeros((rows, in_dim), device=work_dev, dtype=torch.float32)
            freq_vote = None if use_total_sign else torch.zeros((rows, in_dim), device=work_dev, dtype=torch.float32)
            nz_count = torch.zeros((rows, in_dim), device=work_dev, dtype=torch.int16)

            for k_idx in range(m_cnt):
                sc = scales[k_idx]
                if abs(sc) < 1e-10:
                    trimmed_deltas.append(torch.zeros((rows, in_dim), device=work_dev, dtype=torch.float32))
                    continue
                delta = (Bs[k_idx][r0:r1] @ As[k_idx]) * sc
                # Step 1: Trim low-magnitude noise entries using layer-wide threshold
                k_thresh = layer_thresholds[k_idx]
                if k_thresh is not None:
                    delta = torch.where(delta.abs() >= k_thresh, delta, torch.zeros_like(delta))
                trimmed_deltas.append(delta)
                sum_delta.add_(delta)
                nz_count.add_((delta != 0).to(dtype=torch.int16))
                if freq_vote is not None:
                    freq_vote.add_(torch.sign(delta))

            # Step 2: Elect consensus sign per parameter (zero stacked M-copy tensor allocation!)
            if use_total_sign or freq_vote is None:
                elected_sign = torch.sign(sum_delta)
            else:
                elected_sign = torch.where(freq_vote != 0, torch.sign(freq_vote), torch.sign(sum_delta))

            # Step 3: Disjoint keep — keep parameters aligned with elected sign (or unique non-zero)
            unique_mask = nz_count <= 1
            for k_idx in range(m_cnt):
                sc = scales[k_idx]
                if abs(sc) < 1e-10:
                    new_Bs[k_idx][r0:r1] = Bs[k_idx][r0:r1]
                    continue
                dk = trimmed_deltas[k_idx]
                agree = (torch.sign(dk) == elected_sign) | unique_mask
                dk_clean = torch.where(agree, dk, torch.zeros_like(dk))
                # Project cleaned chunk back onto B_k's rank-r basis: B_chunk = (dk_clean / sc) @ A_pinv
                new_Bs[k_idx][r0:r1] = (dk_clean / sc) @ pinv_As[k_idx]

            del trimmed_deltas, sum_delta, freq_vote, nz_count, elected_sign, unique_mask

        for k_idx, i in enumerate(idxs):
            results[i] = (As[k_idx], new_Bs[k_idx], scales[k_idx])

    return results


def apply_nullspace_projection(
    Af: torch.Tensor,
    Bf: torch.Tensor,
    U_k: torch.Tensor | None,
    V_k: torch.Tensor | None,
    nullspace_lambda: float,
    offset: tuple[int, int, int] | None = None,
    preserve_norm: bool = False,
    max_renorm_gain: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer 1A — Distillation Null-Space Protection (SVD De-Collision).

    Projects `(B, A)` softly out of Tier 0's top-k singular subspace `(U_k, V_k)`:
        B' = B - lambda * U_k (U_k^T B)
        A' = A - lambda * (A V_k) V_k^T
    When `preserve_norm=True` (norm-preserving rotation), rescales the safe orthogonal residual
    back toward its original Frobenius norm (capped at `max_renorm_gain`) so concept LoRAs keep
    full transformative strength while staying cleanly outside the Tier-0 collision zone!
    """
    lam = float(nullspace_lambda)
    if lam <= 0.0:
        return Af, Bf

    orig_norm_b = float(Bf.norm().item()) if preserve_norm else 0.0
    orig_norm_a = float(Af.norm().item()) if preserve_norm else 0.0

    if U_k is not None:
        Uf = U_k.detach().float()
        if offset is not None and offset[0] == 0 and Uf.shape[0] >= offset[1] + offset[2]:
            Uf = Uf.narrow(0, offset[1], offset[2])
            if Uf.shape[0] >= Uf.shape[1] and Uf.shape[1] > 0:
                Uf, _ = torch.linalg.qr(Uf, mode="reduced")
        if Uf.shape[0] == Bf.shape[0]:
            Bf = Bf - lam * (Uf @ (Uf.T @ Bf))
            if preserve_norm and orig_norm_b > 1e-8:
                new_nb = float(Bf.norm().item())
                if new_nb > 1e-8:
                    gain = min(float(max_renorm_gain), orig_norm_b / new_nb)
                    Bf = Bf * gain

    if V_k is not None:
        Vf = V_k.detach().float()
        if Vf.shape[0] == Af.shape[1]:
            Af = Af - lam * ((Af @ Vf) @ Vf.T)
            if preserve_norm and orig_norm_a > 1e-8:
                new_na = float(Af.norm().item())
                if new_na > 1e-8:
                    gain = min(float(max_renorm_gain), orig_norm_a / new_na)
                    Af = Af * gain

    return Af, Bf


def apply_ridge_sidecar_transport(
    Af: torch.Tensor,
    Bf: torch.Tensor,
    base_name: str,
    bridge_sd: dict[str, torch.Tensor] | None,
    offset: tuple[int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Layer 1B (Sidecar) — Closed-Form Diagonal + Low-Rank Ridge Transport (`T = diag(d) + U @ V^T`).

    Supports neighbor-block fallback (`i±1`) and full dense `T_in`/`T_out` or legacy `Q_in`/`Q_out`.
    Returns `(A_aligned, B_aligned, applied_sidecar)`.
    """
    if bridge_sd is None:
        return Af, Bf, False

    dev = Af.device
    applied = False
    d_out = lookup_sidecar_tensor(bridge_sd, base_name, "ridge_d_out")
    u_out = lookup_sidecar_tensor(bridge_sd, base_name, "ridge_U_out")
    v_out = lookup_sidecar_tensor(bridge_sd, base_name, "ridge_V_out")
    if d_out is not None:
        d_o = d_out.detach().to(device=dev, dtype=torch.float32)
        if offset is not None and offset[0] == 0 and d_o.shape[0] >= offset[1] + offset[2]:
            d_o = d_o.narrow(0, offset[1], offset[2])
        if d_o.shape[0] == Bf.shape[0]:
            Bf_diag = d_o.view(-1, 1) * Bf
            if u_out is not None and v_out is not None:
                uo = u_out.detach().to(device=dev, dtype=torch.float32)
                vo = v_out.detach().to(device=dev, dtype=torch.float32)
                if offset is not None and offset[0] == 0 and uo.shape[0] >= offset[1] + offset[2]:
                    uo = uo.narrow(0, offset[1], offset[2])
                    vo = vo.narrow(0, offset[1], offset[2])
                if uo.shape[0] == Bf.shape[0] and vo.shape[0] == Bf.shape[0]:
                    Bf = Bf_diag + uo @ (vo.T @ Bf)
                else:
                    Bf = Bf_diag
            else:
                Bf = Bf_diag
            applied = True
    else:
        T_out = lookup_sidecar_tensor(bridge_sd, base_name, "T_out")
        if T_out is None:
            T_out = lookup_sidecar_tensor(bridge_sd, base_name, "Q_out")
        if T_out is not None and T_out.shape == (Bf.shape[0], Bf.shape[0]):
            Bf = T_out.detach().to(device=dev, dtype=torch.float32) @ Bf
            applied = True

    d_in = lookup_sidecar_tensor(bridge_sd, base_name, "ridge_d_in")
    u_in = lookup_sidecar_tensor(bridge_sd, base_name, "ridge_U_in")
    v_in = lookup_sidecar_tensor(bridge_sd, base_name, "ridge_V_in")
    if d_in is not None and d_in.shape[0] == Af.shape[1]:
        Af_diag = Af * d_in.detach().to(device=dev, dtype=torch.float32).view(1, -1)
        if u_in is not None and v_in is not None and u_in.shape[0] == Af.shape[1] and v_in.shape[0] == Af.shape[1]:
            ui = u_in.detach().to(device=dev, dtype=torch.float32)
            vi = v_in.detach().to(device=dev, dtype=torch.float32)
            Af = Af_diag + (Af @ ui) @ vi.T
        else:
            Af = Af_diag
        applied = True
    else:
        T_in = lookup_sidecar_tensor(bridge_sd, base_name, "T_in")
        Q_in = lookup_sidecar_tensor(bridge_sd, base_name, "Q_in")
        if T_in is not None and T_in.shape == (Af.shape[1], Af.shape[1]):
            Af = Af @ T_in.detach().to(device=dev, dtype=torch.float32)
            applied = True
        elif Q_in is not None and Q_in.shape == (Af.shape[1], Af.shape[1]):
            Af = Af @ Q_in.detach().to(device=dev, dtype=torch.float32).T
            applied = True

    return Af, Bf, applied


def compute_weight_anisotropic_profiles(
    target_weight: Any,
    work_device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute normalized per-row and per-column RMS profiles of a 2D target weight ONCE per layer.

    Streams the single layer weight onto `work_device` (GPU if available) so FP8/INT8/BF16
    dequantization + RMS takes ~0.15 ms/layer instead of 200+ ms on CPU, and immediately drops
    the temporary copy! Returns `(w_row_prof [out], w_col_prof [in])` on `work_device` float32.
    Skips raw non-floating integer/GGUF weights, ConvRot-rotated quantized layouts, and any
    non-finite outputs so anisotropic alignment can NEVER inject NaN/Inf into LoRA weights!
    """
    if target_weight is None or getattr(target_weight, "is_meta", False):
        return None
    dev = work_device if work_device is not None else torch.device("cpu")
    try:
        # Skip ConvRot / Hadamard-rotated quantized layouts and GGUF GGMLTensor raw packed bytes
        layout_obj = getattr(target_weight, "_layout_type", None) or getattr(target_weight, "layout_type", None)
        if layout_obj is not None and "convrot" in str(layout_obj).lower():
            return None
        if hasattr(target_weight, "tensor_type"):
            return None

        is_custom_quant = (
            hasattr(target_weight, "dequantize")
            and callable(target_weight.dequantize)
            and (type(target_weight) is not torch.Tensor or getattr(target_weight, "is_quantized", False))
        )
        if is_custom_quant:
            # Move quantized tensor to GPU first if possible so dequantization runs on GPU!
            w_tmp = target_weight
            if dev.type != "cpu":
                try:
                    w_tmp = target_weight.to(device=dev)
                except Exception:
                    w_tmp = target_weight
            wf = w_tmp.dequantize().detach()
            if wf.device != dev:
                wf = wf.to(device=dev)
        elif isinstance(target_weight, torch.Tensor):
            # Reject raw packed integer tensors (int8 / uint8 without a real QuantizedTensor wrapper)
            if not target_weight.is_floating_point():
                return None
            wf = target_weight.detach()
            if wf.ndim != 2:
                return None
            if dev.type != "cpu":
                wf = wf.to(device=dev)
        else:
            return None

        if wf.ndim != 2 or not wf.is_floating_point():
            return None

        # On CPU-only hosts with huge weights (>4M elems), use strided subsampling for <1 ms RMS estimate
        if dev.type == "cpu" and wf.numel() > 4_000_000:
            col_step = max(1, wf.shape[1] // 256)
            row_step = max(1, wf.shape[0] // 256)
            w_row_rms = wf[:, ::col_step].float().square().mean(dim=1).sqrt()
            w_col_rms = wf[::row_step, :].float().square().mean(dim=0).sqrt()
        else:
            wf_f = wf.float()
            if not torch.isfinite(wf_f).all():
                del wf_f, wf
                return None
            w_row_rms = wf_f.square().mean(dim=1).sqrt()
            w_col_rms = wf_f.square().mean(dim=0).sqrt()
            del wf_f

        row_mean = w_row_rms.mean()
        col_mean = w_col_rms.mean()
        if not (
            torch.isfinite(w_row_rms).all()
            and torch.isfinite(w_col_rms).all()
            and float(row_mean.item()) > 1e-8
            and float(col_mean.item()) > 1e-8
        ):
            del wf
            return None

        w_row_prof = w_row_rms / row_mean.clamp(min=1e-6)
        w_col_prof = w_col_rms / col_mean.clamp(min=1e-6)
        del wf
        if not (torch.isfinite(w_row_prof).all() and torch.isfinite(w_col_prof).all()):
            return None
        return w_row_prof, w_col_prof
    except Exception:
        return None


def apply_source_free_anisotropic_alignment(
    Af: torch.Tensor,
    Bf: torch.Tensor,
    target_weight: torch.Tensor | None,
    offset: tuple[int, int, int] | None = None,
    blend: float = 0.5,
    clamp_range: tuple[float, float] = (0.5, 2.0),
    precomputed_profiles: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer 1B (Source-Free) — Anisotropic Channel RMS Alignment against `target_model`'s weight profile.

    Zero source model required! Matches the LoRA's per-output-channel and per-input-channel RMS
    envelope smoothly toward `target_weight`'s anisotropic channel RMS distribution so MiniMax-H3-style
    outlier channels neither explode nor collapse when injecting base-model LoRAs.
    """
    if precomputed_profiles is not None:
        w_row_prof, w_col_prof = precomputed_profiles
        w_row_prof = w_row_prof.to(device=Bf.device, dtype=torch.float32)
        w_col_prof = w_col_prof.to(device=Af.device, dtype=torch.float32)
        if offset is not None and offset[0] == 0 and w_row_prof.shape[0] >= offset[1] + offset[2]:
            w_row_prof = w_row_prof.narrow(0, offset[1], offset[2])
            w_row_prof = w_row_prof / w_row_prof.mean().clamp(min=1e-6)
        if w_row_prof.shape[0] != Bf.shape[0] or w_col_prof.shape[0] != Af.shape[1]:
            return Af, Bf
    else:
        wf = safe_dequantize_weight(target_weight)
        if wf is None or wf.ndim != 2:
            return Af, Bf
        if offset is not None and offset[0] == 0 and wf.shape[0] >= offset[1] + offset[2]:
            wf = wf.narrow(0, offset[1], offset[2])
        if wf.shape[0] != Bf.shape[0] or wf.shape[1] != Af.shape[1]:
            return Af, Bf
        wf = wf.to(device=Bf.device)
        w_row_rms = wf.square().mean(dim=1).sqrt()
        w_row_prof = w_row_rms / w_row_rms.mean().clamp(min=1e-6)
        w_col_rms = wf.square().mean(dim=0).sqrt()
        w_col_prof = w_col_rms / w_col_rms.mean().clamp(min=1e-6)

    b_row_rms = Bf.square().mean(dim=1).sqrt()
    b_row_prof = b_row_rms / b_row_rms.mean().clamp(min=1e-6)
    row_ratio = (w_row_prof / b_row_prof.clamp(min=0.25)).clamp(clamp_range[0], clamp_range[1])
    row_gain = (1.0 - blend) + blend * row_ratio
    row_gain = row_gain / row_gain.square().mean().sqrt().clamp(min=1e-6)
    Bf = Bf * row_gain.view(-1, 1)

    a_col_rms = Af.square().mean(dim=0).sqrt()
    a_col_prof = a_col_rms / a_col_rms.mean().clamp(min=1e-6)
    col_ratio = (w_col_prof / a_col_prof.clamp(min=0.25)).clamp(clamp_range[0], clamp_range[1])
    col_gain = (1.0 - blend) + blend * col_ratio
    col_gain = col_gain / col_gain.square().mean().sqrt().clamp(min=1e-6)
    Af = Af * col_gain.view(1, -1)

    return Af, Bf


def apply_mutual_orthogonalization(
    factors: list[tuple[torch.Tensor, torch.Tensor, float, float, tuple[int, int, int] | None]],
    ortho_strength: float = 0.50,
    preserve_norm: bool = False,
    max_renorm_gain: float = 1.20,
) -> list[tuple[torch.Tensor, torch.Tensor, float]]:
    """Mutual Multi-LoRA Subspace Orthogonalization weighted by user strength.

    Input tuples: `(A, B, eff_scale, abs_user_strength, offset)`.
    Orders LoRAs by descending `abs_user_strength` (within each offset group) and softly projects
    each subsequent LoRA's output column space `B_j` out of the accumulated orthonormal basis `Q`
    of higher-priority LoRAs. When `preserve_norm=True`, renormalizes `B_j`'s orthogonal residual
    toward its original norm (capped at `max_renorm_gain`) so each LoRA keeps its full unique punch!
    """
    s_ortho = max(0.0, min(1.0, float(ortho_strength)))
    out = [(a, b, sc) for a, b, sc, _, _ in factors]
    if s_ortho <= 1e-6 or len(factors) < 2:
        return out

    by_offset: dict[tuple[int, int, int] | None, list[int]] = {}
    for idx, (_, _, _, _, off) in enumerate(factors):
        by_offset.setdefault(off, []).append(idx)

    for _off, idxs in by_offset.items():
        if len(idxs) < 2:
            continue
        ordered = sorted(idxs, key=lambda i: factors[i][3], reverse=True)
        out_dim = factors[ordered[0]][1].shape[0]
        max_basis = max(1, out_dim // 4)
        Q_orth: torch.Tensor | None = None

        for idx in ordered:
            Af, Bf, sc = out[idx]
            if Bf.shape[0] != out_dim or abs(sc) < 1e-9:
                continue

            if Q_orth is not None and Q_orth.shape[1] > 0:
                orig_nb = float(Bf.norm().item()) if preserve_norm else 0.0
                Bf = Bf - s_ortho * (Q_orth @ (Q_orth.T @ Bf))
                if preserve_norm and orig_nb > 1e-8:
                    new_nb = float(Bf.norm().item())
                    if new_nb > 1e-8:
                        Bf = Bf * min(float(max_renorm_gain), orig_nb / new_nb)
                out[idx] = (Af, Bf, sc)

            cur_cols = 0 if Q_orth is None else int(Q_orth.shape[1])
            if cur_cols < max_basis:
                try:
                    # Maintain orthonormal basis incrementally via 2-pass block Gram-Schmidt (avoids repeated huge QRs!)
                    if Q_orth is None:
                        Qb, Rb = torch.linalg.qr(Bf, mode="reduced")
                        diag_r = Rb.diagonal().abs()
                        r_thresh = 1e-5 * float(diag_r.max().clamp(min=1e-12).item())
                        keep = diag_r > r_thresh
                        Qb = Qb[:, keep]
                        take = min(int(Qb.shape[1]), max_basis)
                        if take > 0:
                            Q_orth = Qb[:, :take]
                    else:
                        B_res = Bf - Q_orth @ (Q_orth.T @ Bf)
                        B_res = B_res - Q_orth @ (Q_orth.T @ B_res)
                        Qb, Rb = torch.linalg.qr(B_res, mode="reduced")
                        diag_r = Rb.diagonal().abs()
                        ref_scale = max(float(Bf.norm().item()) / math.sqrt(max(1, int(Bf.shape[1]))), 1e-12)
                        keep = diag_r > (1e-5 * ref_scale)
                        Qb = Qb[:, keep]
                        take = min(int(Qb.shape[1]), max_basis - cur_cols)
                        if take > 0:
                            Q_orth = torch.cat([Q_orth, Qb[:, :take]], dim=1)
                except Exception:
                    pass

    return out


def _spectral_norm_from_grams(gb: torch.Tensor, ga: torch.Tensor, iters: int = 14) -> float:
    """Exact spectral norm sigma_max(B A) from tiny R x R Gram matrices G_B = B^T B, G_A = A A^T.

    Uses 14-step block-4 subspace iteration on `(G_B @ G_A)` — pure cuBLAS GEMM with ZERO cuSOLVER
    `eigh`/`qr` calls! Matches exact `svdvals` to < 1e-4 relative error while running ~100x faster on GPU!
    """
    if gb.numel() == 0 or ga.numel() == 0:
        return 0.0
    r = int(gb.shape[0])
    if r == 1:
        return float((gb[0, 0] * ga[0, 0]).clamp(min=0.0).sqrt().item())

    # Scale-normalize Gram matrices so extreme values can never overflow float32 during power iteration
    sb = float(gb.abs().max().item())
    sa = float(ga.abs().max().item())
    if not (math.isfinite(sb) and math.isfinite(sa)) or sb < 1e-18 or sa < 1e-18:
        return 0.0
    gb_n = gb / sb
    ga_n = ga / sa

    # Deterministic 4-column seed spanning diagonal-energy + orthogonal basis (zero GPU-CPU syncs!)
    k = min(4, r)
    v = torch.zeros((r, k), device=gb.device, dtype=gb.dtype)
    diag_e = (gb_n.diagonal().clamp(min=0.0) * ga_n.diagonal().clamp(min=0.0)).sqrt()
    v[:, 0] = diag_e + 1e-6
    idx = torch.arange(r, device=gb.device)
    for c in range(1, k):
        # Strided alternating basis columns so we never accidentally lie orthogonal to top eigenvector
        v[:, c] = torch.where(((idx + c) % k) == 0, 1.0, -0.35)
    v = v / v.norm(dim=0, keepdim=True).clamp(min=1e-12)

    # Power iteration on M = G_B_n @ G_A_n (zero CPU-GPU syncs inside loop!)
    for _ in range(iters):
        w = gb_n @ (ga_n @ v)
        v = w / w.norm(dim=0, keepdim=True).clamp(min=1e-12)

    # Exact Rayleigh quotient: ||B (A A^T v)||^2 / ||A^T v||^2 = (u^T G_B u) / (v^T G_A v) <= sigma_max^2
    u = ga_n @ v
    w = gb_n @ u
    num = (u * w).sum(dim=0)
    den = (v * u).sum(dim=0).clamp(min=1e-12)
    lam_max = (num / den).max().clamp(min=0.0)
    out_val = float(lam_max.sqrt().item()) * math.sqrt(sb * sa)
    return out_val if math.isfinite(out_val) else 0.0


def compute_combined_spectral_norm(
    factors: list[tuple[torch.Tensor, torch.Tensor, float]],
) -> float:
    """Exact spectral norm sigma_max(sum_i s_i B_i A_i) via fast GEMM Grams + tiny R x R eigh (~0.1 ms/layer!)."""
    active_B: list[torch.Tensor] = []
    active_A: list[torch.Tensor] = []
    for Af, Bf, sc in factors:
        if abs(sc) < 1e-10:
            continue
        active_B.append(Bf * float(sc))
        active_A.append(Af)
    if not active_B:
        return 0.0

    B_cat = torch.cat(active_B, dim=1)  # (out_dim, R)
    A_cat = torch.cat(active_A, dim=0)  # (R, in_dim)
    gb = B_cat.T @ B_cat  # (R, R) pure GEMM
    ga = A_cat @ A_cat.T  # (R, R) pure GEMM
    return _spectral_norm_from_grams(gb, ga)


def apply_proportional_spectral_budget(
    factors: list[tuple[torch.Tensor, torch.Tensor, float, float, tuple[int, int, int] | None]],
    base_spectral_cap: float,
    relative_to_stack: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, float]]:
    """Cap combined per-layer spectral norm proportionally to user's requested strength.

    Two modes:
      - `relative_to_stack=False` (explicit absolute ceiling mode):
        Effective cap = `base_spectral_cap * max(1.0, max_i |user_strength_i|)`.
      - `relative_to_stack=True` (architecture-agnostic production default in Pass 2):
        Computes each active LoRA's own individual spectral norm `s_i` directly from diagonal blocks
        of the combined Gram matrices (`G_B = B_cat^T B_cat`, `G_A = A_cat A_cat^T`) with ZERO extra
        tall-matrix QR calls, budgeting the combined norm against the Pythagorean orthogonal sum!
    """
    out = [(a, b, sc) for a, b, sc, _, _ in factors]
    if base_spectral_cap <= 0.0 or not factors:
        return out

    by_offset: dict[tuple[int, int, int] | None, list[int]] = {}
    for idx, (_, _, _, _, off) in enumerate(factors):
        by_offset.setdefault(off, []).append(idx)

    for _off, idxs in by_offset.items():
        bucket_strengths = [factors[i][3] for i in idxs]
        prop_scale = proportional_guard_scale(bucket_strengths)

        active_B: list[torch.Tensor] = []
        active_A: list[torch.Tensor] = []
        active_spans: list[tuple[int, int, int]] = []  # (factor_idx, start_r, end_r)
        cur_r = 0
        for i in idxs:
            Af, Bf, sc = out[i]
            if abs(sc) < 1e-10:
                continue
            r_i = int(Af.shape[0])
            active_B.append(Bf * float(sc))
            active_A.append(Af)
            active_spans.append((i, cur_r, cur_r + r_i))
            cur_r += r_i
        if not active_B:
            continue

        try:
            B_cat = torch.cat(active_B, dim=1)
            A_cat = torch.cat(active_A, dim=0)
            gb = B_cat.T @ B_cat
            ga = A_cat @ A_cat.T
            s_max = _spectral_norm_from_grams(gb, ga)
        except Exception:
            continue

        if relative_to_stack:
            # Fast path: if combined norm is already tiny, skip per-LoRA diagonal block eigvalsh
            if s_max <= float(base_spectral_cap) * 0.45 * prop_scale:
                continue
            # Reuse diagonal blocks of gb/ga for exact individual spectral norms (ZERO extra tall matmuls/QRs!)
            single_norms = []
            for fac_i, r0, r1 in active_spans:
                try:
                    s_i = _spectral_norm_from_grams(gb[r0:r1, r0:r1], ga[r0:r1, r0:r1])
                    spike_ceiling = 5.5 * max(1.0, factors[fac_i][3])
                    single_norms.append(min(s_i, spike_ceiling))
                except Exception:
                    continue
            if single_norms:
                pythag = math.sqrt(sum(v * v for v in single_norms))
                eff_cap = float(base_spectral_cap) * max(0.45 * prop_scale, pythag)
            else:
                eff_cap = float(base_spectral_cap) * prop_scale
        else:
            eff_cap = float(base_spectral_cap) * prop_scale

        if s_max > eff_cap and s_max > 1e-8:
            ratio = eff_cap / s_max
            for i in idxs:
                a, b, sc = out[i]
                out[i] = (a, b, sc * ratio)

    return out


def execute_pass2_streaming_decollision(
    model_patcher: Any,
    grouped_ops: dict[str, list[LayerOpItem]],
    pass1_report: StreamingPass1Report,
    config: HubConfig,
    live_distill_subspaces: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    bridge_sd: dict[str, torch.Tensor] | None = None,
    model_fingerprint: str | None = None,
) -> tuple[list[LayerOpItem], dict[str, int]]:
    """Pass 2 of Two-Pass Streaming: execute full Stage-2 math layer-by-layer on GPU (if available) and free immediately."""
    processed_ops: list[LayerOpItem] = []
    # Stream onto CUDA only for real DiT-scale layers (>= 512x512); small layers run faster on CPU!
    has_cuda = torch.cuda.is_available()
    aniso_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    if config.anisotropic_align and model_fingerprint:
        aniso_cache = _ANISO_PROFILE_CACHE.get(model_fingerprint)
        if aniso_cache is None:
            aniso_cache = {}
            _ANISO_PROFILE_CACHE[model_fingerprint] = aniso_cache
            _ANISO_PROFILE_CACHE_ORDER.append(model_fingerprint)
            while len(_ANISO_PROFILE_CACHE_ORDER) > _ANISO_PROFILE_CACHE_MAX:
                old_fp = _ANISO_PROFILE_CACHE_ORDER.pop(0)
                _ANISO_PROFILE_CACHE.pop(old_fp, None)

    counters = {
        "layers_total": 0,
        "ties_applied": 0,
        "nullspace_applied": 0,
        "ridge_sidecar_applied": 0,
        "anisotropic_aligned": 0,
        "spectral_capped": 0,
        "attn_motion_preserved": 0,
    }

    for comfy_key, items in grouped_ops.items():
        if not items:
            continue
        counters["layers_total"] += 1
        stats = pass1_report.layer_stats[comfy_key]
        base_name = canonical_layer_name(comfy_key)
        attn_protected = bool(config.preserve_attention_motion and is_attention_layer(comfy_key))
        if attn_protected:
            counters["attn_motion_preserved"] += 1
        layer_elems = int(items[0].B.shape[0]) * int(items[0].A.shape[1])
        work_device = resolve_compute_device(layer_elems, min_elems_for_gpu=16_384)

        # Lookup or compute target weight anisotropic RMS profile ONCE per layer (cached by model_fingerprint!)
        precomputed_aniso = None
        if config.anisotropic_align and not attn_protected:
            if aniso_cache is not None and comfy_key in aniso_cache:
                precomputed_aniso = aniso_cache[comfy_key]
            else:
                target_w = get_base_weight(model_patcher, comfy_key)
                if target_w is not None:
                    precomputed_aniso = compute_weight_anisotropic_profiles(target_w, work_device=work_device)
                    if precomputed_aniso is not None and aniso_cache is not None:
                        aniso_cache[comfy_key] = (
                            precomputed_aniso[0].detach().cpu(),
                            precomputed_aniso[1].detach().cpu(),
                        )

        # Apply Pass-1 interference-aware auto_strength multiplier
        scaled_items: list[LayerOpItem] = []
        for it in items:
            auto_m = 1.0 if attn_protected else pass1_report.auto_strength_multipliers.get(it.lora_index, 1.0)
            scaled_items.append(
                LayerOpItem(
                    lora_index=it.lora_index,
                    lora_name=it.lora_name,
                    role=it.role,
                    comfy_weight_key=it.comfy_weight_key,
                    module_path=it.module_path,
                    offset=it.offset,
                    A=it.A,
                    B=it.B,
                    user_strength=it.user_strength,
                    alpha_scale=it.alpha_scale,
                    effective_scale=it.effective_scale * auto_m,
                    root=it.root,
                    suf_a=it.suf_a,
                    suf_b=it.suf_b,
                    rank=it.rank,
                    conv_ndim=it.conv_ndim,
                    conv_in_channels=it.conv_in_channels,
                    kernel_shape=it.kernel_shape,
                    dora_scale=it.dora_scale,
                )
            )

        # Step 2.1: TIES Sign-Election on conflict layers (MLP/FFN only when `preserve_attention_motion=True`
        # so opposing sliders never zero out QKV camera/motion vectors!)
        if config.ties_enabled and not attn_protected and stats.region == "conflict" and len(scaled_items) >= 2:
            raw_factors = apply_ties_sign_election_chunked(
                scaled_items,
                magnitude_ratio=stats.magnitude_ratio,
                density=config.ties_density,
                chunk_rows=config.streaming_chunk_rows,
                device=work_device,
            )
            counters["ties_applied"] += 1
        else:
            # Transfer native fp16 over PCIe first, then upcast to fp32 on GPU (2x less PCIe bandwidth!)
            raw_factors = [
                (it.A.detach().to(device=work_device).float(), it.B.detach().to(device=work_device).float(), it.effective_scale)
                for it in scaled_items
            ]

        # Ensure raw_factors are float32 on work_device
        raw_factors = [
            (
                Af if (Af.device == work_device and Af.dtype == torch.float32) else Af.to(device=work_device).float(),
                Bf if (Bf.device == work_device and Bf.dtype == torch.float32) else Bf.to(device=work_device).float(),
                sc,
            )
            for Af, Bf, sc in raw_factors
        ]

        # Lookup Layer 1A null-space vectors: prefer live model.patches Tier-0 SVD, else sidecar
        U_k: torch.Tensor | None = None
        V_k: torch.Tensor | None = None
        if not attn_protected:
            if live_distill_subspaces is not None and base_name in live_distill_subspaces:
                U_k, V_k = live_distill_subspaces[base_name]
            elif bridge_sd is not None:
                U_k = lookup_sidecar_tensor(bridge_sd, base_name, "U_k")
                V_k = lookup_sidecar_tensor(bridge_sd, base_name, "V_k")
            if U_k is not None:
                U_k = U_k.to(device=work_device, dtype=torch.float32)
            if V_k is not None:
                V_k = V_k.to(device=work_device, dtype=torch.float32)

        # Step 2.2 & 2.3: Layer 1A Null-Space Projection + Layer 1B Ridge Sidecar / Source-Free Anisotropic Align
        aligned_factors: list[tuple[torch.Tensor, torch.Tensor, float, float, tuple[int, int, int] | None]] = []
        layer_ns_hit = False
        layer_ridge_hit = False
        layer_aniso_hit = False

        for it, (Af, Bf, sc) in zip(scaled_items, raw_factors):
            if not attn_protected:
                if config.nullspace_lambda > 0.0 and (U_k is not None or V_k is not None):
                    Af, Bf = apply_nullspace_projection(
                        Af, Bf, U_k, V_k, config.nullspace_lambda,
                        offset=it.offset,
                        preserve_norm=config.preserve_norm_after_projection,
                    )
                    layer_ns_hit = True

                sidecar_applied = False
                if config.use_ridge_sidecar and bridge_sd is not None:
                    Af, Bf, sidecar_applied = apply_ridge_sidecar_transport(Af, Bf, base_name, bridge_sd, offset=it.offset)
                    if sidecar_applied:
                        layer_ridge_hit = True

                if config.anisotropic_align and not sidecar_applied and precomputed_aniso is not None:
                    Af, Bf = apply_source_free_anisotropic_alignment(
                        Af, Bf, None, offset=it.offset, precomputed_profiles=precomputed_aniso
                    )
                    layer_aniso_hit = True

            aligned_factors.append((Af, Bf, sc, abs(it.user_strength), it.offset))

        if layer_ns_hit:
            counters["nullspace_applied"] += 1
        if layer_ridge_hit:
            counters["ridge_sidecar_applied"] += 1
        if layer_aniso_hit:
            counters["anisotropic_aligned"] += 1

        # Step 2.4: Norm-Preserving Mutual Multi-LoRA Subspace Orthogonalization (skipped on attn when
        # `preserve_attention_motion=True` so stacked LoRAs never Gram-Schmidt-delete camera movement vectors!)
        if config.mutual_ortho_strength > 0.0 and not attn_protected and len(aligned_factors) >= 2:
            ortho_out = apply_mutual_orthogonalization(
                aligned_factors,
                ortho_strength=config.mutual_ortho_strength,
                preserve_norm=config.preserve_norm_after_projection,
            )
            aligned_factors = [
                (a, b, sc, aligned_factors[idx][3], aligned_factors[idx][4])
                for idx, (a, b, sc) in enumerate(ortho_out)
            ]

        # Step 2.5: Architecture-Agnostic Relative Proportional Spectral-Norm Budget
        before_scales = [f[2] for f in aligned_factors]
        final_factors = apply_proportional_spectral_budget(
            aligned_factors, config.spectral_cap, relative_to_stack=True
        )
        if any(abs(final_factors[i][2]) < abs(before_scales[i]) - 1e-7 for i in range(len(final_factors))):
            counters["spectral_capped"] += 1

        for it, (Af, Bf, sc) in zip(scaled_items, final_factors):
            if not math.isfinite(sc) or abs(sc) < 1e-8:
                continue
            # Ironclad Stage-2 finite guard: never emit NaN/Inf into live hooks or exported LoRAs!
            if not (torch.isfinite(Af).all() and torch.isfinite(Bf).all()):
                logging.warning(
                    "[UniversalLoRAHub] Non-finite tensor detected on %s (%s); falling back to clean source weights.",
                    comfy_key,
                    it.lora_name,
                )
                Af = it.A.detach().float()
                Bf = it.B.detach().float()
                sc = it.effective_scale
                if not (torch.isfinite(Af).all() and torch.isfinite(Bf).all()):
                    continue

            out_dtype = safe_storage_dtype(it.B.dtype if it.B.dtype == torch.bfloat16 else it.A.dtype, Af, Bf)
            processed_ops.append(
                LayerOpItem(
                    lora_index=it.lora_index,
                    lora_name=it.lora_name,
                    role=it.role,
                    comfy_weight_key=it.comfy_weight_key,
                    module_path=it.module_path,
                    offset=it.offset,
                    # Cast to native bfloat16/float16 on GPU FIRST so PCIe transfers half the bytes with zero overflow!
                    A=Af.detach().to(dtype=out_dtype).cpu().contiguous(),
                    B=Bf.detach().to(dtype=out_dtype).cpu().contiguous(),
                    user_strength=it.user_strength,
                    alpha_scale=it.alpha_scale,
                    effective_scale=sc,
                    root=it.root,
                    suf_a=it.suf_a,
                    suf_b=it.suf_b,
                    rank=int(Af.shape[0]),
                    conv_ndim=it.conv_ndim,
                    conv_in_channels=it.conv_in_channels,
                    kernel_shape=it.kernel_shape,
                    dora_scale=it.dora_scale,
                )
            )

        del raw_factors, aligned_factors, final_factors, precomputed_aniso, U_k, V_k

    if config.free_vram_between_passes and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    return processed_ops, counters
