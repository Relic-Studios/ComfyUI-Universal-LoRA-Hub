"""Production A/B Visual Comparison & Quantitative Diagnostics Engine.

Powers both:
  - The in-ComfyUI `UniversalLoRAABCompare` node (renders labeled Side-by-Side + optional 4x Diff/Clip
    Heatmap ComfyUI `IMAGE` frames plus a quantitative Markdown/JSON A/B report), and
  - The offline/live `scripts/run_comfyui_ab_harness.py` production harness.

Measures the exact visual failure modes caused by naive multi-LoRA stacking:
  1. Highlight Clipping / Burnout % (`rgb >= 0.985`) & Crushed Shadows % (`rgb <= 0.015`)
  2. Color Oversaturation % (extreme chroma clipping)
  3. High-Frequency Speckle / Crackle PPM (local 3x3 neighbor residual spikes)
  4. Laplacian Micro-Detail Sharpness
  5. Temporal Stability / Frame-to-Frame L1 Jump (for video batches `B > 1`)
  6. Branch-to-Branch Mean L1 Diff & Highlight Burnout Reduction %
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover
    Image = None
    ImageDraw = None


@dataclass
class BranchImageMetrics:
    highlight_clip_pct: float
    shadow_crush_pct: float
    oversat_pct: float
    speckle_ppm: float
    laplacian_sharpness: float
    dynamic_range_std: float
    temporal_jump_l1: float


def compute_branch_metrics(images: torch.Tensor) -> BranchImageMetrics:
    """Compute quantitative image/video quality metrics on a ComfyUI IMAGE tensor `(B, H, W, C)` in [0, 1]."""
    img = images.detach().float().clamp(0.0, 1.0)
    if img.ndim == 3:
        img = img.unsqueeze(0)
    b, h, w, c = img.shape
    rgb = img[..., :3] if c >= 3 else img.repeat(1, 1, 1, 3)

    # 1. Highlight burnout & crushed shadow percentages
    hi_clip = (rgb >= 0.985).any(dim=-1).float().mean().item() * 100.0
    lo_crush = (rgb <= 0.015).all(dim=-1).float().mean().item() * 100.0

    # 2. Extreme oversaturation (max - min > 0.92 and max > 0.95)
    cmax = rgb.max(dim=-1).values
    cmin = rgb.min(dim=-1).values
    oversat = ((cmax - cmin > 0.90) & (cmax > 0.95)).float().mean().item() * 100.0

    # Luminance (B, 1, H, W)
    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).unsqueeze(1)

    # 3. High-frequency impulse speckle / crackle PPM via exact 3x3 median filter residual
    #    (avoids false-positives on legitimate sharp photographic/anime edges!)
    if h >= 3 and w >= 3:
        padded = F.pad(luma, (1, 1, 1, 1), mode="reflect")
        patches = padded.unfold(2, 3, 1).unfold(3, 3, 1).reshape(b, 1, h, w, 9)
        local_med = patches.median(dim=-1).values
        residual = (luma - local_med).abs()
        speckle_ppm = float((residual > 0.18).float().mean().item()) * 1e6

        # 4. Laplacian micro-detail sharpness
        lap_kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=luma.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        lap = F.conv2d(luma, lap_kernel, padding=1)
        sharpness = float(lap.abs().mean().item()) * 100.0
    else:
        speckle_ppm = 0.0
        sharpness = 0.0

    dyn_std = float(luma.std().item())
    temporal_jump = float((rgb[1:] - rgb[:-1]).abs().mean().item()) if b > 1 else 0.0

    return BranchImageMetrics(
        highlight_clip_pct=round(hi_clip, 3),
        shadow_crush_pct=round(lo_crush, 3),
        oversat_pct=round(oversat, 3),
        speckle_ppm=round(speckle_ppm, 1),
        laplacian_sharpness=round(sharpness, 3),
        dynamic_range_std=round(dyn_std, 4),
        temporal_jump_l1=round(temporal_jump, 5),
    )


def _inferno_colormap(x: torch.Tensor) -> torch.Tensor:
    """Fast pure-PyTorch warm inferno-like heatmap for `[B, H, W]` scalar map in `[0, 1]` -> `[B, H, W, 3]`."""
    t = x.clamp(0.0, 1.0)
    r = (1.6 * t).clamp(0.0, 1.0)
    g = ((t - 0.25) * 1.8).clamp(0.0, 1.0)
    b = (0.35 * torch.sin(t * 3.14159) + (t - 0.7) * 3.0).clamp(0.0, 1.0)
    return torch.stack([r, g, b], dim=-1)


def _draw_banner_tensor(width: int, height: int, text: str, bg_rgb: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """Render a crisp top label banner `(height, width, 3)` float32 in [0, 1] using PIL if available."""
    if Image is not None and ImageDraw is not None:
        pil_img = Image.new("RGB", (width, height), bg_rgb)
        draw = ImageDraw.Draw(pil_img)
        draw.text((10, max(2, (height - 12) // 2)), text, fill=(245, 248, 255))
        raw = torch.tensor(list(pil_img.getdata()), dtype=torch.float32, device=device).reshape(height, width, 3) / 255.0
        return raw
    banner = torch.zeros((height, width, 3), dtype=torch.float32, device=device)
    banner[..., 0] = bg_rgb[0] / 255.0
    banner[..., 1] = bg_rgb[1] / 255.0
    banner[..., 2] = bg_rgb[2] / 255.0
    return banner


def build_ab_comparison(
    baseline_images: torch.Tensor,
    hub_images: torch.Tensor,
    label_a: str = "A: NAIVE ADDITIVE STACK",
    label_b: str = "B: UNIVERSAL LORA HUB",
    include_diff_heatmap: bool = True,
    diff_gain: float = 4.0,
    banner_height: int = 28,
) -> tuple[torch.Tensor, str, dict[str, Any]]:
    """Build labeled side-by-side (or 3-panel with diff/burnout heatmap) comparison & quantitative A/B report."""
    a = baseline_images.detach().float().clamp(0.0, 1.0)
    b = hub_images.detach().float().clamp(0.0, 1.0)
    if a.ndim == 3:
        a = a.unsqueeze(0)
    if b.ndim == 3:
        b = b.unsqueeze(0)

    # Match batch count & spatial size cleanly
    n_frames = min(a.shape[0], b.shape[0])
    a = a[:n_frames, :, :, :3]
    b = b[:n_frames, :, :, :3]
    if a.shape[1:3] != b.shape[1:3]:
        b_nchw = b.permute(0, 3, 1, 2)
        b_nchw = F.interpolate(b_nchw, size=(a.shape[1], a.shape[2]), mode="bilinear", align_corners=False)
        b = b_nchw.permute(0, 2, 3, 1)

    m_a = compute_branch_metrics(a)
    m_b = compute_branch_metrics(b)
    mean_l1 = float((a - b).abs().mean().item())
    max_diff = float((a - b).abs().max().item())

    h, w = int(a.shape[1]), int(a.shape[2])
    dev = a.device
    bh = max(0, int(banner_height))
    sep = torch.full((n_frames, h + bh, 3, 3), 0.12, dtype=torch.float32, device=dev)

    panels: list[torch.Tensor] = []
    if bh > 0:
        ban_a = _draw_banner_tensor(w, bh, f"{label_a} | clip={m_a.highlight_clip_pct:.1f}% spk={m_a.speckle_ppm:.0f}ppm", (130, 32, 32), dev)
        ban_b = _draw_banner_tensor(w, bh, f"{label_b} | clip={m_b.highlight_clip_pct:.1f}% spk={m_b.speckle_ppm:.0f}ppm", (24, 110, 62), dev)
        panels.append(torch.cat([ban_a.unsqueeze(0).expand(n_frames, -1, -1, -1), a], dim=1))
        panels.append(sep)
        panels.append(torch.cat([ban_b.unsqueeze(0).expand(n_frames, -1, -1, -1), b], dim=1))
    else:
        panels.extend([a, sep[:, :h], b])

    if include_diff_heatmap:
        diff_mag = (a - b).abs().mean(dim=-1) * float(diff_gain)
        heat = _inferno_colormap(diff_mag)
        if bh > 0:
            ban_d = _draw_banner_tensor(w, bh, f"{diff_gain:.0f}x DIFF MAP | L1={mean_l1:.4f}", (40, 48, 76), dev)
            panels.append(sep)
            panels.append(torch.cat([ban_d.unsqueeze(0).expand(n_frames, -1, -1, -1), heat], dim=1))
        else:
            panels.extend([sep[:, :h], heat])

    side_by_side = torch.cat(panels, dim=2).clamp(0.0, 1.0)

    clip_delta = m_b.highlight_clip_pct - m_a.highlight_clip_pct
    spk_delta = m_b.speckle_ppm - m_a.speckle_ppm
    report_dict = {
        "frames": n_frames,
        "resolution": f"{w}x{h}",
        "baseline_naive": m_a.__dict__,
        "universal_lora_hub": m_b.__dict__,
        "delta": {
            "mean_l1_diff": round(mean_l1, 5),
            "max_pixel_diff": round(max_diff, 5),
            "highlight_clip_pct_delta": round(clip_delta, 3),
            "speckle_ppm_delta": round(spk_delta, 1),
        },
    }
    report_md = (
        f"### Universal LoRA Hub — A/B Visual Comparison ({w}x{h}, {n_frames} frame(s))\n"
        f"| Metric | {label_a} | {label_b} | Delta (B - A) |\n"
        f"| :--- | :---: | :---: | :---: |\n"
        f"| Highlight Burnout (`>=0.985`) | {m_a.highlight_clip_pct:.2f}% | {m_b.highlight_clip_pct:.2f}% | {clip_delta:+.2f}% |\n"
        f"| Shadow Crush (`<=0.015`) | {m_a.shadow_crush_pct:.2f}% | {m_b.shadow_crush_pct:.2f}% | {m_b.shadow_crush_pct - m_a.shadow_crush_pct:+.2f}% |\n"
        f"| Oversaturation | {m_a.oversat_pct:.2f}% | {m_b.oversat_pct:.2f}% | {m_b.oversat_pct - m_a.oversat_pct:+.2f}% |\n"
        f"| High-Freq Speckle | {m_a.speckle_ppm:.1f} ppm | {m_b.speckle_ppm:.1f} ppm | {spk_delta:+.1f} ppm |\n"
        f"| Laplacian Sharpness | {m_a.laplacian_sharpness:.3f} | {m_b.laplacian_sharpness:.3f} | {m_b.laplacian_sharpness - m_a.laplacian_sharpness:+.3f} |\n"
        f"| Temporal L1 Jump | {m_a.temporal_jump_l1:.5f} | {m_b.temporal_jump_l1:.5f} | {m_b.temporal_jump_l1 - m_a.temporal_jump_l1:+.5f} |\n"
        f"| Branch Mean L1 Diff | — | — | {mean_l1:.5f} |\n\n"
        f"```json\n{json.dumps(report_dict, indent=2)}\n```"
    )
    return side_by_side, report_md, report_dict
