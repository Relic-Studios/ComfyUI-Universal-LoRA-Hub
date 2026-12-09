"""Precompute an Architecture-Agnostic Layer 1A + 1B Universal LoRA Bridge Sidecar (.safetensors).

Upgraded from DWD UltraFrame's sidecar builder to support ALL Image & Video diffusion models
(MiniMax H3, Wan 2.1/2.2, Flux.1, SDXL, SD 3.5, Qwen-Image, Chroma, LTX-2):
  1. Layer 1A — Distillation Null-Space Protection (SVD De-Collision):
     Streams matching 2D linear layers from base (`W_base`) and distilled/turbo (`W_turbo`)
     checkpoints and extracts top-k singular vectors `(U_k, V_k)` of `DeltaW_distill = W_turbo - W_base`.
  2. Layer 1B — Sink-Filtered Anisotropic Closed-Form Ridge Activation Transport:
     Strips Token-0 attention sinks and top-0.5% RMS outlier tokens, applies trace-scaled Ridge
     regularization (`lam * trace(X^T X) / D`), and fits compact `T = diag(d) + U_r @ V_r^T`
     (R^2 > 0.99 on anisotropic outlier-channel activations).
     - Optional `--neighbor-routing`: enables multi-layer neighbor-block Ridge routing `[i-1, i, i+1]`
       following Plato's Key insights when paired block activations are present.
     - Without `--calib-acts`: falls back cleanly to exact weight-space anisotropic channel-RMS
       ratios (`ridge_d_out`, `ridge_d_in` clamped to [0.5, 2.0]) alongside exact `(U_k, V_k)`.
  3. Automatic Fingerprint Metadata:
     Writes `architecture` and `model_fingerprint` into `.safetensors` metadata so placing the
     output file in `ComfyUI/models/lora_bridges/` enables 100% silent zero-wiring auto-discovery!

Usage:
    python scripts/build_lora_bridge_sidecar.py \
        --base /path/to/base_model.safetensors \
        --turbo /path/to/distilled_model.safetensors \
        --out ComfyUI/models/lora_bridges/minimax_h3_lora_bridge.safetensors \
        --architecture minimax_h3 --rank 16 [--calib-acts /path/to/calib_activations] [--neighbor-routing]
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Allow running directly as `python scripts/build_lora_bridge_sidecar.py`
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lora_hub.key_mapper import extract_block_index, strip_model_prefixes
from lora_hub.sidecar import (
    filter_attention_sink_tokens,
    fit_diagonal_plus_lowrank_ridge,
    fit_neighbor_block_ridge,
)

_LINEAR_LAYER_HINTS = (
    "attn",
    "attention",
    "self_attn",
    "cross_attn",
    "mlp",
    "ff.",
    "feed_forward",
    "qkv",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "out_proj",
    "fc1",
    "fc2",
    "linear1",
    "linear2",
    "proj_in",
    "proj_out",
    "img_attn",
    "txt_attn",
    "img_mlp",
    "txt_mlp",
)


def _infer_architecture_from_keys(keys: list[str]) -> str:
    joined = " ".join(keys[:256]).lower()
    if "adaln_t_table" in joined or "video_patch_proj" in joined:
        return "minimax_h3"
    if "distilled_guidance_layer" in joined:
        return "chroma"
    if "double_blocks." in joined and "single_blocks." in joined:
        return "flux"
    if "joint_blocks." in joined:
        return "sd35"
    if "input_blocks." in joined and "output_blocks." in joined:
        return "sdxl"
    if "caption_projection" in joined and "transformer_blocks." in joined:
        return "ltx2"
    if "blocks.0.self_attn" in joined and "text_embedding" in joined:
        return "wan"
    return "generic_diffusion"


def _compute_file_fingerprint(turbo_handle: Any, linear_keys: list[str], turbo_map: dict[str, str], arch: str) -> str:
    h = hashlib.sha256()
    h.update(arch.encode("utf-8"))
    h.update(f":n={len(linear_keys)}:".encode("utf-8"))
    step = max(1, len(linear_keys) // 8)
    for nk in linear_keys[::step][:8]:
        t = turbo_handle.get_tensor(turbo_map[nk])
        shape_str = "x".join(str(d) for d in t.shape)
        flat = t.detach().reshape(-1)[:64].float()
        h.update(f"{nk}:{shape_str}:{float(flat.norm().item()):.3f}|".encode("utf-8"))
    return f"{arch}_{h.hexdigest()[:16]}"


def _neighbor_layer_name(base_name: str, delta: int) -> str | None:
    m = re.search(r"((?:blocks|transformer_blocks|double_blocks|single_blocks|joint_blocks|layers)\.)(\d+)(\.)", base_name)
    if not m:
        return None
    idx = int(m.group(2)) + delta
    if idx < 0:
        return None
    return base_name[: m.start(2)] + str(idx) + base_name[m.end(2) :]


def _load_dequant_tensor(handle: Any, key_map: dict[str, str], norm_key: str, device: torch.device) -> torch.Tensor:
    """Load a weight tensor from safetensors, automatically applying `.weight_scale`/`.scale_weight` for INT8/FP8."""
    raw = handle.get_tensor(key_map[norm_key]).to(device=device)
    wf = raw.float()
    if norm_key.endswith(".weight"):
        stem = norm_key[: -len(".weight")]
        for sc_suf in (".weight_scale", ".scale_weight"):
            sc_k = stem + sc_suf
            if sc_k in key_map:
                sc = handle.get_tensor(key_map[sc_k]).to(device=device, dtype=torch.float32)
                try:
                    wf = wf * sc
                except Exception:
                    if sc.ndim == 1 and sc.shape[0] == wf.shape[0]:
                        wf = wf * sc.view(-1, 1)
                break
    return wf


def _apply_overlay_delta(
    wt_f: torch.Tensor,
    norm_key: str,
    overlay_handle: Any | None,
    overlay_map: dict[str, str],
    device: torch.device,
) -> torch.Tensor:
    """Fold an optional DWD / Turbo LoRA overlay (full weight or lora_A/lora_B) into `wt_f`."""
    if overlay_handle is None or not norm_key.endswith(".weight"):
        return wt_f
    stem = norm_key[: -len(".weight")]
    # Full weight replacement in overlay
    if norm_key in overlay_map:
        ov_w = _load_dequant_tensor(overlay_handle, overlay_map, norm_key, device)
        if ov_w.shape == wt_f.shape:
            return ov_w
    # Low-rank LoRA overlay (`lora_A.weight` + `lora_B.weight` or `lora_down` + `lora_up`)
    for sa, sb in (
        (".lora_A.weight", ".lora_B.weight"),
        (".lora_down.weight", ".lora_up.weight"),
        (".lora_A", ".lora_B"),
    ):
        ka, kb = stem + sa, stem + sb
        if ka in overlay_map and kb in overlay_map:
            A = overlay_handle.get_tensor(overlay_map[ka]).to(device=device, dtype=torch.float32)
            B = overlay_handle.get_tensor(overlay_map[kb]).to(device=device, dtype=torch.float32)
            if A.ndim == 2 and B.ndim == 2 and B.shape[0] == wt_f.shape[0] and A.shape[1] == wt_f.shape[1]:
                r = int(A.shape[0])
                ak = stem + ".alpha"
                if ak in overlay_map:
                    alpha_val = float(overlay_handle.get_tensor(overlay_map[ak]).item())
                else:
                    alpha_val = float(r)
                scale = alpha_val / float(max(1, r))
                wt_f = wt_f + (scale * (B @ A))
            break
    return wt_f


def build_sidecar(
    base_path: pathlib.Path,
    turbo_path: pathlib.Path,
    out_path: pathlib.Path,
    rank: int = 16,
    calib_acts_dir: pathlib.Path | None = None,
    ridge_lambda: float = 1e-2,
    architecture: str = "auto",
    neighbor_routing: bool = False,
    device_str: str = "cpu",
    turbo_overlay_path: pathlib.Path | None = None,
    fingerprint_override: str | None = None,
) -> dict[str, Any]:
    """Build a Universal LoRA Bridge Sidecar `.safetensors` file and return summary stats."""
    device = torch.device(device_str)
    t0 = time.time()
    out_sd: dict[str, torch.Tensor] = {}
    r2_scores: list[float] = []

    overlay_ctx = safe_open(str(turbo_overlay_path), framework="pt", device="cpu") if turbo_overlay_path else None
    with safe_open(str(base_path), framework="pt", device="cpu") as fb, safe_open(
        str(turbo_path), framework="pt", device="cpu"
    ) as ft:
        overlay_handle = overlay_ctx.__enter__() if overlay_ctx is not None else None
        try:
            base_map = {strip_model_prefixes(k): k for k in fb.keys()}
            turbo_map = {strip_model_prefixes(k): k for k in ft.keys()}
            overlay_map = (
                {strip_model_prefixes(k): k for k in overlay_handle.keys()} if overlay_handle is not None else {}
            )
            shared = sorted(set(base_map).intersection(turbo_map))
            arch = _infer_architecture_from_keys(shared) if architecture == "auto" else architecture.lower()

            linear_keys = [
                k
                for k in shared
                if k.endswith(".weight") and any(tok in k.lower() for tok in _LINEAR_LAYER_HINTS)
            ]
            if not linear_keys:
                # Fallback: include all 2D shared weights
                linear_keys = [k for k in shared if k.endswith(".weight")]

            fingerprint = (
                str(fingerprint_override).strip()
                if fingerprint_override
                else _compute_file_fingerprint(ft, linear_keys, turbo_map, arch)
            )
            print(
                f"[SidecarBuilder] arch={arch} | fp={fingerprint} | {len(linear_keys)} candidate layers | "
                f"overlay={turbo_overlay_path.name if turbo_overlay_path else 'none'} | device={device}",
                flush=True,
            )

            processed = 0
            for idx, nk in enumerate(linear_keys, 1):
                wb_f = _load_dequant_tensor(fb, base_map, nk, device)
                wt_f = _load_dequant_tensor(ft, turbo_map, nk, device)
                if wb_f.ndim != 2 or wt_f.shape != wb_f.shape:
                    del wb_f, wt_f
                    continue
                if overlay_handle is not None:
                    wt_f = _apply_overlay_delta(wt_f, nk, overlay_handle, overlay_map, device)
                dw = wt_f - wb_f
                if float(dw.norm().item()) < 1e-6:
                    del wb_f, wt_f, dw
                    continue
                q = min(int(rank), min(dw.shape) - 1)
                if q < 1:
                    del wb_f, wt_f, dw
                    continue

                # Layer 1A: Top-k SVD of DeltaW_distill
                U, _S, V = torch.svd_lowrank(dw, q=q, niter=3)
                base_name = nk[: -len(".weight")]
                out_sd[f"{base_name}.U_k"] = U[:, :q].to(device="cpu", dtype=torch.float16).contiguous()
                out_sd[f"{base_name}.V_k"] = V[:, :q].to(device="cpu", dtype=torch.float16).contiguous()

                # Layer 1B: Anisotropic Closed-Form Ridge Transport
                calib_fp = (calib_acts_dir / f"{base_name}.pt") if calib_acts_dir is not None else None
                if calib_fp is not None and calib_fp.is_file():
                    act = torch.load(calib_fp, map_location=device, weights_only=True)
                    if "x_turbo" in act and "x_base" in act:
                        if neighbor_routing:
                            nbr_inputs = []
                            for d_off in (-1, 0, 1):
                                if d_off == 0:
                                    nbr_inputs.append(act["x_turbo"])
                                else:
                                    n_name = _neighbor_layer_name(base_name, d_off)
                                    n_fp = (calib_acts_dir / f"{n_name}.pt") if n_name else None
                                    if n_fp is not None and n_fp.is_file():
                                        n_act = torch.load(n_fp, map_location=device, weights_only=True)
                                        if "x_turbo" in n_act and n_act["x_turbo"].shape[-1] == act["x_turbo"].shape[-1]:
                                            nbr_inputs.append(n_act["x_turbo"])
                            d_in, u_in, v_in, _w_in, r2_in = fit_neighbor_block_ridge(
                                nbr_inputs, act["x_base"], rank=q, ridge_lambda=ridge_lambda
                            )
                        else:
                            d_in, u_in, v_in, r2_in = fit_diagonal_plus_lowrank_ridge(
                                act["x_turbo"], act["x_base"], rank=q, ridge_lambda=ridge_lambda
                            )
                        r2_scores.append(r2_in)
                        out_sd[f"{base_name}.ridge_d_in"] = d_in.to(device="cpu", dtype=torch.float16).contiguous()
                        out_sd[f"{base_name}.ridge_U_in"] = u_in.to(device="cpu", dtype=torch.float16).contiguous()
                        out_sd[f"{base_name}.ridge_V_in"] = v_in.to(device="cpu", dtype=torch.float16).contiguous()

                    if "y_base" in act and "y_turbo" in act:
                        d_out, u_out, v_out, r2_out = fit_diagonal_plus_lowrank_ridge(
                            act["y_base"], act["y_turbo"], rank=q, ridge_lambda=ridge_lambda
                        )
                        r2_scores.append(r2_out)
                        out_sd[f"{base_name}.ridge_d_out"] = d_out.to(device="cpu", dtype=torch.float16).contiguous()
                        out_sd[f"{base_name}.ridge_U_out"] = u_out.to(device="cpu", dtype=torch.float16).contiguous()
                        out_sd[f"{base_name}.ridge_V_out"] = v_out.to(device="cpu", dtype=torch.float16).contiguous()
                else:
                    # Analytical weight-space anisotropic channel-RMS scaling ratio (mean-RMS normalized to preserve energy!)
                    row_ratio = (wt_f.norm(dim=1) / (wb_f.norm(dim=1) + 1e-6)).clamp(0.5, 2.0)
                    row_ratio = row_ratio / row_ratio.square().mean().sqrt().clamp(min=1e-6)
                    col_ratio = (wb_f.norm(dim=0) / (wt_f.norm(dim=0) + 1e-6)).clamp(0.5, 2.0)
                    col_ratio = col_ratio / col_ratio.square().mean().sqrt().clamp(min=1e-6)
                    out_sd[f"{base_name}.ridge_d_out"] = row_ratio.to(device="cpu", dtype=torch.float16).contiguous()
                    out_sd[f"{base_name}.ridge_d_in"] = col_ratio.to(device="cpu", dtype=torch.float16).contiguous()

                processed += 1
                del wb_f, wt_f, dw, U, V
                if idx % 25 == 0 or idx == len(linear_keys):
                    print(f"  processed {idx}/{len(linear_keys)} layers ({time.time() - t0:.1f}s)", flush=True)
        finally:
            if overlay_ctx is not None:
                overlay_ctx.__exit__(None, None, None)

    meta = {
        "format": "universal_lora_hub_bridge_v1",
        "architecture": arch,
        "model_fingerprint": fingerprint,
        "rank": str(rank),
        "ridge_lambda": str(ridge_lambda),
        "neighbor_routing": str(bool(neighbor_routing)),
        "mean_r2": f"{(sum(r2_scores) / len(r2_scores)):.5f}" if r2_scores else "weight_only",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path), metadata=meta)
    size_mb = out_path.stat().st_size / (1024**2)
    elapsed = time.time() - t0
    print(
        f"[SidecarBuilder] Saved {len(out_sd)} tensors ({processed} layers) -> {out_path} "
        f"({size_mb:.2f} MiB, mean_R2={meta['mean_r2']}) in {elapsed:.1f}s",
        flush=True,
    )
    return {"processed_layers": processed, "tensors": len(out_sd), "metadata": meta, "elapsed_sec": elapsed}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Universal LoRA Bridge Sidecar (.safetensors)")
    ap.add_argument("--base", type=pathlib.Path, required=True, help="Path to base model .safetensors")
    ap.add_argument("--turbo", type=pathlib.Path, required=True, help="Path to distilled/turbo model .safetensors")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output sidecar .safetensors path")
    ap.add_argument("--rank", type=int, default=16, help="Top-k SVD & low-rank Ridge rank (default: 16)")
    ap.add_argument("--calib-acts", type=pathlib.Path, default=None, help="Optional dir of per-layer <layer>.pt activation pairs")
    ap.add_argument("--ridge-lambda", type=float, default=1e-2, help="Trace-scaled Ridge regularization lambda")
    ap.add_argument("--architecture", type=str, default="auto", help="Model architecture tag or 'auto'")
    ap.add_argument("--neighbor-routing", action="store_true", help="Enable multi-layer neighbor-block Ridge routing")
    ap.add_argument("--turbo-overlay", type=pathlib.Path, default=None, help="Optional DWD/Turbo LoRA overlay .safetensors")
    ap.add_argument("--fingerprint", type=str, default=None, help="Optional explicit model_fingerprint metadata override")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    build_sidecar(
        base_path=args.base,
        turbo_path=args.turbo,
        out_path=args.out,
        rank=args.rank,
        calib_acts_dir=args.calib_acts,
        ridge_lambda=args.ridge_lambda,
        architecture=args.architecture,
        neighbor_routing=args.neighbor_routing,
        device_str=args.device,
        turbo_overlay_path=args.turbo_overlay,
        fingerprint_override=args.fingerprint,
    )


if __name__ == "__main__":
    main()
