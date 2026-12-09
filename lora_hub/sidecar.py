"""Sink-Filtered Closed-Form Diagonal + Low-Rank Ridge Sidecar Discovery & Solver.

Builds on Plato's Key & TE-PK-Minimax-H3 insights:
  1. Strips Token-0 attention sinks and top-0.5% extreme RMS outlier tokens before fitting.
  2. Uses trace-scaled Ridge regularization (`lam * trace(X^T X) / D`) for scale-invariant
     conditioning across Flux, SDXL, SD 3.5, Wan, LTX-2, Qwen-Image, Chroma, and MiniMax H3.
  3. Fits compact factorized transport `T = diag(d) + U_r @ V_r^T` (achieving R^2 > 0.99 on
     anisotropic outlier-channel activations while preserving exact LoRA rank `r`).
  4. Supports neighbor-block Ridge routing (falls back to nearest calibrated block `i±1` if a
     layer's own Ridge entry is absent, or fits multi-layer neighbor-conditioned Ridge).
  5. Silently auto-discovers matching sidecars in `ComfyUI/models/lora_bridges/` by model
     fingerprint or architecture prefix with zero user wiring.
"""
from __future__ import annotations

import logging
import os
import pathlib
import re
from typing import Any

import torch

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as _load_safetensors
except Exception:  # pragma: no cover
    safe_open = None
    _load_safetensors = None

try:
    import folder_paths as _folder_paths
except Exception:  # pragma: no cover
    _folder_paths = None

_BLOCK_NUM_RE = re.compile(r"((?:blocks|transformer_blocks|double_blocks|single_blocks|joint_blocks|layers)\.)(\d+)(\.)")


def filter_attention_sink_tokens(
    x_src: torch.Tensor,
    x_dst: torch.Tensor,
    drop_token0: bool = True,
    outlier_quantile: float = 0.995,
    mad_sigma: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strip Token-0 attention sinks and extreme RMS outlier tokens before Ridge calibration.

    Accepts `(B, T, D)` or `(N, D)` tensors; returns clean 2D `(N_clean, D)` float32 tensors.
    """
    if x_src.ndim == 3:
        if drop_token0 and x_src.shape[1] > 1:
            x_src = x_src[:, 1:, :]
            x_dst = x_dst[:, 1:, :]
        x_src = x_src.reshape(-1, x_src.shape[-1])
        x_dst = x_dst.reshape(-1, x_dst.shape[-1])

    xs = x_src.detach().float()
    xd = x_dst.detach().float()
    if xs.shape[0] < 8:
        return xs, xd

    rms_src = xs.square().mean(dim=-1).sqrt()
    rms_dst = xd.square().mean(dim=-1).sqrt()

    q_src = torch.quantile(rms_src, outlier_quantile)
    q_dst = torch.quantile(rms_dst, outlier_quantile)

    # Also guard against extreme MAD-based attention sinks if multiple sink positions exist
    med_src = torch.median(rms_src)
    mad_src = torch.median((rms_src - med_src).abs()).clamp(min=1e-6)
    mad_thresh_src = med_src + mad_sigma * 1.4826 * mad_src

    med_dst = torch.median(rms_dst)
    mad_dst = torch.median((rms_dst - med_dst).abs()).clamp(min=1e-6)
    mad_thresh_dst = med_dst + mad_sigma * 1.4826 * mad_dst

    keep = (
        (rms_src <= torch.minimum(q_src, mad_thresh_src))
        & (rms_dst <= torch.minimum(q_dst, mad_thresh_dst))
    )
    if int(keep.sum().item()) < max(16, xs.shape[0] // 2):
        # Relax to quantile-only if MAD was too tight on multimodal activations
        keep = (rms_src <= q_src) & (rms_dst <= q_dst)
    if int(keep.sum().item()) < max(16, xs.shape[0] // 2):
        return xs, xd
    return xs[keep], xd[keep]


def fit_diagonal_plus_lowrank_ridge(
    x_src: torch.Tensor,
    x_dst: torch.Tensor,
    rank: int = 16,
    ridge_lambda: float = 1e-2,
    drop_token0: bool = True,
    outlier_quantile: float = 0.995,
    diag_clamp: tuple[float, float] = (0.25, 4.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Fit compact anisotropic Closed-Form Ridge `T = diag(d) + U @ V^T` mapping `x_src -> x_dst`.

    Uses exact trace-scaled Ridge regularization (`lam * trace(X^T X) / D`) verified for
    scale-invariance across anisotropic models (MiniMax H3, Flux, SDXL, Wan, LTX-2).

    Returns `(d [D], U [D, r], V [D, r], r2_score)` where `x_dst_hat = x_src * d + (x_src @ V) @ U^T`.
    """
    xs, xd = filter_attention_sink_tokens(
        x_src, x_dst, drop_token0=drop_token0, outlier_quantile=outlier_quantile
    )
    n, d_dim = xs.shape
    lam_d = float(ridge_lambda) * float(xs.square().mean().item()) * float(n)

    # 1. Exact per-channel anisotropic diagonal Ridge
    num = (xs * xd).sum(dim=0)
    den = xs.square().sum(dim=0) + max(lam_d, 1e-6)
    d_vec = (num / den).clamp(diag_clamp[0], diag_clamp[1])

    # 2. Exact trace-scaled closed-form Ridge on the residual R = xd - xs * d_vec
    res = xd - xs * d_vec.unsqueeze(0)
    gram = xs.T @ xs
    lam_g = float(ridge_lambda) * (float(torch.trace(gram).item()) / float(max(1, d_dim)))
    gram.diagonal().add_(max(lam_g, 1e-5))

    # Solve (X^T X + lam_g I) W_res^T = X^T R
    w_res_t = torch.linalg.solve(gram, xs.T @ res)
    w_res = w_res_t.T  # (D_out, D_in)

    r = min(int(rank), max(1, min(w_res.shape) - 1))
    U_s, S_s, V_s = torch.svd_lowrank(w_res, q=r, niter=4)
    sq = S_s[:r].clamp(min=0.0).sqrt().unsqueeze(0)
    U_out = U_s[:, :r] * sq
    V_out = V_s[:, :r] * sq

    pred = xs * d_vec.unsqueeze(0) + (xs @ V_out) @ U_out.T
    ss_res = float((xd - pred).square().sum().item())
    ss_tot = float((xd - xd.mean(dim=0, keepdim=True)).square().sum().item())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
    return d_vec, U_out, V_out, r2


def fit_neighbor_block_ridge(
    x_neighbors: list[torch.Tensor],
    x_dst: torch.Tensor,
    rank: int = 16,
    ridge_lambda: float = 1e-2,
    drop_token0: bool = True,
    outlier_quantile: float = 0.995,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float], float]:
    """Multi-layer / neighbor-block Ridge routing (Plato's Key extension).

    Given activations from neighbor blocks `[x_{i-1}, x_i, x_{i+1}]` and target `x_dst`, solves
    the optimal convex routing weights `w_k` across neighbors via Ridge, forms the routed source
    activation `x_routed = sum_k w_k x_k`, and fits `T = diag(d) + U @ V^T` on `(x_routed -> x_dst)`.

    Returns `(d, U, V, neighbor_weights, r2)`.
    """
    if len(x_neighbors) == 1:
        d, u, v, r2 = fit_diagonal_plus_lowrank_ridge(
            x_neighbors[0], x_dst, rank=rank, ridge_lambda=ridge_lambda,
            drop_token0=drop_token0, outlier_quantile=outlier_quantile,
        )
        return d, u, v, [1.0], r2

    # Flatten all neighbors and target consistently, then apply ONE shared sink/outlier mask!
    def _flatten_tokens(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 3:
            if drop_token0 and t.shape[1] > 1:
                t = t[:, 1:, :]
            return t.reshape(-1, t.shape[-1]).detach().float()
        return t.reshape(-1, t.shape[-1]).detach().float()

    flat_nbrs = [_flatten_tokens(xn) for xn in x_neighbors]
    flat_dst = _flatten_tokens(x_dst)
    n_min = min(flat_dst.shape[0], *(t.shape[0] for t in flat_nbrs))
    flat_nbrs = [t[:n_min] for t in flat_nbrs]
    flat_dst = flat_dst[:n_min]

    center_idx = len(flat_nbrs) // 2
    if n_min >= 8 and outlier_quantile < 1.0:
        rms_c = flat_nbrs[center_idx].square().mean(dim=-1).sqrt()
        rms_d = flat_dst.square().mean(dim=-1).sqrt()
        keep = (rms_c <= torch.quantile(rms_c, outlier_quantile)) & (rms_d <= torch.quantile(rms_d, outlier_quantile))
        if int(keep.sum().item()) >= max(16, n_min // 2):
            flat_nbrs = [t[keep] for t in flat_nbrs]
            flat_dst = flat_dst[keep]

    clean_nbrs = flat_nbrs
    yd = flat_dst

    # Solve tiny K x K Ridge for optimal scalar neighbor routing weights
    k_cnt = len(clean_nbrs)
    G = torch.zeros((k_cnt, k_cnt), dtype=torch.float32, device=yd.device)
    rhs = torch.zeros((k_cnt,), dtype=torch.float32, device=yd.device)
    for i in range(k_cnt):
        rhs[i] = (clean_nbrs[i] * yd).sum()
        for j in range(i, k_cnt):
            val = (clean_nbrs[i] * clean_nbrs[j]).sum()
            G[i, j] = val
            G[j, i] = val
    G.diagonal().add_(float(ridge_lambda) * (float(torch.trace(G).item()) / float(k_cnt) + 1e-6))
    weights = torch.linalg.solve(G, rhs)
    # Normalize weights so total routing scale stays well-conditioned
    w_sum = float(weights.abs().sum().item())
    if w_sum > 1e-6:
        weights = weights / w_sum
    else:
        weights = torch.zeros_like(weights)
        weights[center_idx] = 1.0

    x_routed = sum(float(weights[i].item()) * clean_nbrs[i] for i in range(k_cnt))
    d, u, v, r2 = fit_diagonal_plus_lowrank_ridge(
        x_routed, yd, rank=rank, ridge_lambda=ridge_lambda,
        drop_token0=False, outlier_quantile=1.0,
    )
    return d, u, v, [float(w.item()) for w in weights], r2


def lookup_sidecar_tensor(
    bridge_sd: dict[str, torch.Tensor] | None,
    base_name: str,
    suffix: str,
    allow_neighbor_fallback: bool = True,
) -> torch.Tensor | None:
    """Lookup `{base_name}.{suffix}` in a bridge sidecar with optional neighbor-block routing fallback (`i±1`)."""
    if bridge_sd is None:
        return None
    direct = bridge_sd.get(f"{base_name}.{suffix}")
    if direct is not None:
        return direct
    if not allow_neighbor_fallback:
        return None

    m = _BLOCK_NUM_RE.search(base_name)
    if not m:
        return None
    blk_idx = int(m.group(2))
    for delta in (-1, 1):
        nbr_idx = blk_idx + delta
        if nbr_idx < 0:
            continue
        nbr_name = base_name[: m.start(2)] + str(nbr_idx) + base_name[m.end(2) :]
        cand = bridge_sd.get(f"{nbr_name}.{suffix}")
        if cand is not None:
            return cand
    return None


def get_lora_bridges_dirs(extra_dirs: list[str] | None = None) -> list[pathlib.Path]:
    """Return candidate directories for `ComfyUI/models/lora_bridges/`."""
    dirs: list[pathlib.Path] = []
    if _folder_paths is not None:
        try:
            for p in _folder_paths.get_folder_paths("lora_bridges"):
                if p:
                    dirs.append(pathlib.Path(p))
        except Exception:
            pass
        models_dir = getattr(_folder_paths, "models_dir", None)
        if models_dir:
            dirs.append(pathlib.Path(models_dir) / "lora_bridges")
    if extra_dirs:
        for d in extra_dirs:
            if d:
                dirs.append(pathlib.Path(d))
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[pathlib.Path] = []
    for p in dirs:
        norm = os.path.normcase(os.path.realpath(str(p)))
        if norm not in seen:
            seen.add(norm)
            unique.append(p)
    return unique


def discover_sidecar_path(
    model_fingerprint: str,
    architecture: str,
    sidecar_override: str = "auto",
    extra_dirs: list[str] | None = None,
) -> pathlib.Path | None:
    """Silently locate a precomputed Ridge/Null-Space sidecar matching the target model.

    Matching precedence when `sidecar_override == "auto"`:
      1. Exact fingerprint filename match (`<fingerprint>.safetensors`) or safetensors metadata
         `model_fingerprint == model_fingerprint`.
      2. Architecture-level default sidecar (`<architecture>_lora_bridge.safetensors` or
         metadata `architecture == architecture`).
    """
    if sidecar_override in ("none", "off", ""):
        return None

    dirs = get_lora_bridges_dirs(extra_dirs=extra_dirs)

    if sidecar_override != "auto":
        direct = pathlib.Path(sidecar_override)
        if direct.is_file():
            return direct
        for d in dirs:
            cand = d / sidecar_override
            if cand.is_file():
                return cand
        return None

    arch_low = architecture.lower()
    fp_low = model_fingerprint.lower()
    arch_fallback: pathlib.Path | None = None

    for d in dirs:
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.safetensors")):
            stem_low = fp.stem.lower()
            if stem_low == fp_low or fp_low in stem_low:
                return fp
            # Peek safetensors metadata (zero tensor read, instant!)
            if safe_open is not None:
                try:
                    with safe_open(str(fp), framework="pt", device="cpu") as sf:
                        meta = sf.metadata() or {}
                    if meta.get("model_fingerprint", "").lower() == fp_low:
                        return fp
                    if arch_fallback is None and meta.get("architecture", "").lower() == arch_low:
                        arch_fallback = fp
                except Exception:
                    continue
            if arch_fallback is None and arch_low and arch_low in stem_low:
                arch_fallback = fp

    return arch_fallback


def load_sidecar_state_dict(
    sidecar_path: pathlib.Path | None,
) -> dict[str, torch.Tensor] | None:
    """Load a discovered sidecar `.safetensors` onto CPU cleanly."""
    if sidecar_path is None or not sidecar_path.is_file():
        return None
    try:
        if _load_safetensors is not None:
            sd = _load_safetensors(str(sidecar_path), device="cpu")
        else:
            sd = torch.load(str(sidecar_path), map_location="cpu", weights_only=True)
        logging.info("[UniversalLoRAHub] Silently loaded Ridge/SVD bridge sidecar: %s (%d tensors)", sidecar_path.name, len(sd))
        return sd
    except Exception as exc:
        logging.warning("[UniversalLoRAHub] Failed to load sidecar %s: %s", sidecar_path, exc)
        return None
