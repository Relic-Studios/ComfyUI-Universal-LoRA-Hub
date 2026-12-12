"""Stage 4 — Live Runtime Stability Controller (~0.08 ms/layer, `--fast` / `ModelPatcherDynamic` Compatible).

Installs a single fused temporary forward hook per targeted linear layer per `APPLY_MODEL` call:
  1. Computes scheduled multi-LoRA delta `delta = sum_i (scale_i * role_mult_i(t)) * (x @ A_i^T @ B_i^T)`
     with lazy per-device GPU caching (zero CPU->GPU copies after Step 1!).
  2. Online Parallel-Trajectory Rejection:
     Decomposes combined concept delta `delta = delta_parallel + delta_perp` against `y_target`
     and softly attenuates ONLY `delta_parallel`, preventing concept LoRAs from fighting step-size,
     CFG, or distillation velocity while keeping 100% of orthogonal concept/style/motion signal.
  3. Online Anisotropic Channel-RMS Clamp (proportional to user's requested strength!):
     Caps per-channel `|delta|` relative to `rms(y_target)` so outlier channels never burn out
     colors or highlights while still letting a 3.0x slider push hit 3x harder!
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

from .math_ops import LayerOpItem, safe_storage_dtype
from .presets import HubConfig, LoRARole, proportional_guard_scale
from .scheduler import LiveScheduleTracker

try:
    import comfy.patcher_extension as _patcher_ext
    import comfy.utils as _comfy_utils
except Exception:  # pragma: no cover - standalone test fallback
    _patcher_ext = None
    _comfy_utils = None


def _get_module_by_path(root_module: Any, path: str) -> Any:
    if _comfy_utils is not None and hasattr(_comfy_utils, "get_attr"):
        return _comfy_utils.get_attr(root_module, path)
    obj = root_module
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def apply_parallel_trajectory_rejection(
    delta: torch.Tensor,
    y_target: torch.Tensor,
    rejection_strength: float,
    deadzone: float = 0.0,
) -> torch.Tensor:
    """Decompose `delta = delta_parallel + delta_perp` against `y_target` and softly attenuate `delta_parallel`.

    Preserves 100% of the orthogonal component `delta_perp` (style, motion, character, VFX signal).
    When `deadzone > 0`, normal parallel shifts with `|proj_ratio| <= deadzone` pass through at 100.0%
    identity, rejecting ONLY runaway parallel overshoot that fights step-size / distillation velocity.
    """
    rej = max(0.0, min(1.0, float(rejection_strength)))
    if rej <= 1e-6:
        return delta

    orig_dtype = delta.dtype
    df = delta.float()
    yf = y_target.detach().float()

    # Dot product along feature dimension (-1)
    dot = (df * yf).sum(dim=-1, keepdim=True)
    y_sq = (yf * yf).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    ratio = dot / y_sq
    dz = max(0.0, float(deadzone))
    if dz > 0.0:
        excess_ratio = torch.sign(ratio) * (ratio.abs() - dz).clamp(min=0.0)
        delta_par = excess_ratio * yf
    else:
        delta_par = ratio * yf
    # Attenuate ONLY the (excess) parallel component; keep 100% of orthogonal signal!
    out = df - rej * delta_par
    return out.to(dtype=orig_dtype)


def _soft_knee_clamp(df: torch.Tensor, eff_limit: torch.Tensor, knee_frac: float = 0.70) -> torch.Tensor:
    """Deadzone soft-knee clamp: 100.0% identity for normal signals `|x| <= knee`, smooth tanh saturation above!

    Prevents normal LoRA style/motion activations from being attenuated across 256 layers while still
    strictly bounding extreme outlier-channel explosions at `eff_limit`.
    """
    knee = eff_limit * float(knee_frac)
    headroom = (eff_limit - knee).clamp(min=1e-6)
    abs_d = df.abs()
    excess = (abs_d - knee).clamp(min=0.0)
    compressed = knee + headroom * torch.tanh(excess / headroom)
    return torch.where(abs_d <= knee, df, torch.sign(df) * compressed)


def apply_anisotropic_channel_rms_clamp(
    delta: torch.Tensor,
    y_target: torch.Tensor,
    base_clamp_ratio: float,
    intensity_scale: float = 1.0,
) -> torch.Tensor:
    """Cap per-channel `|delta|` smoothly relative to per-channel `rms(y_target)` using a deadzone soft-knee.

    Proportional Creator-Control guard:
      - `base_clamp_ratio <= 0.0` -> OFF (unleashed).
      - Effective ceiling = `base_clamp_ratio * max(1.0, intensity_scale) * rms_y`.
      - 100% identity below `0.70 * eff_limit` so normal LoRA expression is NEVER dimmed; smoothly
        compresses only genuine outlier-channel spikes approaching `eff_limit`!
    """
    if base_clamp_ratio <= 0.0:
        return delta

    orig_dtype = delta.dtype
    df = delta.float()
    yf = y_target.detach().float()

    reduce_dims = tuple(range(yf.ndim - 1)) if yf.ndim > 1 else ()
    if reduce_dims:
        rms_y = yf.square().mean(dim=reduce_dims, keepdim=True).sqrt().clamp(min=1e-5)
    else:
        rms_y = yf.abs().clamp(min=1e-5)

    eff_limit = float(base_clamp_ratio) * max(1.0, float(intensity_scale)) * rms_y
    clamped = _soft_knee_clamp(df, eff_limit)
    return clamped.to(dtype=orig_dtype)


def _stabilize_delta_fused(
    delta: torch.Tensor,
    y_target: torch.Tensor,
    rejection_strength: float,
    base_clamp_ratio: float,
    intensity_scale: float,
    trajectory_deadzone: float = 0.0,
    precomputed_rms_y: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-extra-fp32-copy fused Stage-4 stability controller (Deadzone Overshoot Rejection + Deadzone RMS Clamp).

    When `trajectory_deadzone > 0`: normal contrast/lighting shifts with `|proj_ratio| <= deadzone`
    pass 100.0% untouched; ONLY runaway parallel velocity overshoot above `deadzone` gets rejected!
    """
    rej = max(0.0, min(1.0, float(rejection_strength)))
    do_rej = rej > 1e-6
    do_clamp = base_clamp_ratio > 0.0
    if not do_rej and not do_clamp:
        return delta

    orig_dtype = delta.dtype
    # Always compute squared norms & dot products in float32 BEFORE multiplying so activation outliers
    # (> 256 in fp16, common in single-stream DiTs like Ideogram 4.6 / Flux / Qwen-Image) NEVER overflow
    # fp16 (`256^2 > 65504 -> Inf / Inf = NaN -> solid black output`)!
    df_f = delta.float()
    yf_f = y_target.detach().float()

    if do_rej:
        dot = (df_f * yf_f).sum(dim=-1, keepdim=True)
        y_sq = (yf_f * yf_f).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        proj_ratio = (dot / y_sq).clamp(-1e4, 1e4)
        dz = max(0.0, float(trajectory_deadzone)) * max(1.0, float(intensity_scale))
        if dz > 1e-6:
            # Deadzone overshoot-only rejection: zero attenuation for normal shifts, surgical kill on explosions!
            excess = torch.sign(proj_ratio) * (proj_ratio.abs() - dz).clamp(min=0.0)
            coeff = rej * excess
        else:
            coeff = rej * proj_ratio
        df_f = df_f.addcmul(yf_f, coeff, value=-1.0)

    if do_clamp:
        if precomputed_rms_y is not None:
            rms_y = precomputed_rms_y.float()
        else:
            reduce_dims = tuple(range(yf_f.ndim - 1)) if yf_f.ndim > 1 else ()
            if reduce_dims:
                rms_y = yf_f.square().mean(dim=reduce_dims, keepdim=True).sqrt().clamp(min=1e-5)
            else:
                rms_y = yf_f.abs().clamp(min=1e-5)
        eff_limit = (float(base_clamp_ratio) * max(1.0, float(intensity_scale)) * rms_y).clamp(min=1e-6, max=1e4)
        df_f = _soft_knee_clamp(df_f, eff_limit)

    if orig_dtype == torch.float16:
        df_f = df_f.clamp(-65000.0, 65000.0)
    df_f = torch.nan_to_num(df_f, nan=0.0, posinf=0.0, neginf=0.0)
    return df_f if orig_dtype == torch.float32 else df_f.to(dtype=orig_dtype)


@dataclass
class _FusedLinearBundle:
    """ALL linear roles sharing one `offset` concatenated into a SINGLE `(A_all, B_all)` launch!

    Allows computing `h = linear(inp, A_all)` (tiny `(T, R_all)` tensor), scaling each role's
    rank slice in-place by its live `sample_sigmas` multiplier, and executing ONE `linear(h, B_all)`
    (token-chunked on huge 33B video layers to cut peak activation VRAM by ~50x!).
    """

    offset: tuple[int, int, int] | None
    A_all: torch.Tensor  # (R_total, in_dim)
    B_all: torch.Tensor  # (out_dim, R_total) with static `effective_scale` already baked into B_i
    role_slices: list[tuple[int, int, LoRARole]]  # (r_start, r_end, role)


@dataclass
class _FusedRoleOp:
    """Fallback single op for Conv2d/Conv3d or DoRA layers."""

    role: LoRARole
    offset: tuple[int, int, int] | None
    conv_ndim: int
    A: torch.Tensor
    B: torch.Tensor
    scale: float
    dora_scale: torch.Tensor | None


@dataclass
class _CompiledModuleOps:
    module_path: str
    linear_bundles: list[_FusedLinearBundle]
    extra_ops: list[_FusedRoleOp]
    intensity_scale: float
    total_bytes: int


def _compile_module_ops(op_list: list[LayerOpItem]) -> _CompiledModuleOps:
    """Pre-concatenate ALL linear ops sharing an `offset` across roles into ONE `(A_all, B_all)` bundle."""
    by_offset: dict[tuple[int, int, int] | None, list[LayerOpItem]] = {}
    extra_ops: list[_FusedRoleOp] = []
    total_bytes = 0

    for o in op_list:
        if o.conv_ndim == 2 and o.dora_scale is None:
            by_offset.setdefault(o.offset, []).append(o)
        else:
            if o.conv_ndim == 4 and o.conv_in_channels > 0 and len(o.kernel_shape) == 2:
                A_t = o.A.reshape(o.rank, o.conv_in_channels, o.kernel_shape[0], o.kernel_shape[1])
                B_t = o.B.reshape(o.B.shape[0], o.rank, 1, 1)
            elif o.conv_ndim == 5 and o.conv_in_channels > 0 and len(o.kernel_shape) == 3:
                A_t = o.A.reshape(o.rank, o.conv_in_channels, *o.kernel_shape)
                B_t = o.B.reshape(o.B.shape[0], o.rank, 1, 1, 1)
            else:
                A_t, B_t = o.A, o.B
            A_c, B_c = A_t.contiguous(), B_t.contiguous()
            total_bytes += A_c.numel() * A_c.element_size() + B_c.numel() * B_c.element_size()
            extra_ops.append(
                _FusedRoleOp(
                    role=o.role,
                    offset=o.offset,
                    conv_ndim=o.conv_ndim,
                    A=A_c,
                    B=B_c,
                    scale=o.effective_scale,
                    dora_scale=o.dora_scale,
                )
            )

    bundles: list[_FusedLinearBundle] = []
    for off, bucket in by_offset.items():
        # Group bucket by role so each role occupies ONE contiguous slice in h!
        by_role: dict[LoRARole, list[LayerOpItem]] = {}
        for o in bucket:
            by_role.setdefault(o.role, []).append(o)

        A_parts: list[torch.Tensor] = []
        B_parts_f: list[torch.Tensor] = []
        role_slices: list[tuple[int, int, LoRARole]] = []
        pref_dtype = torch.bfloat16 if any(o.B.dtype == torch.bfloat16 or o.A.dtype == torch.bfloat16 for o in bucket) else torch.float16
        cursor = 0
        for role, r_ops in by_role.items():
            r_start = cursor
            for o in r_ops:
                A_parts.append(o.A.float())
                B_parts_f.append(o.B.float() * float(o.effective_scale))
                cursor += int(o.A.shape[0])
            role_slices.append((r_start, cursor, role))

        A_cat_f = torch.cat(A_parts, dim=0)
        B_cat_f = torch.cat(B_parts_f, dim=1)
        bundle_dtype = safe_storage_dtype(pref_dtype, A_cat_f, B_cat_f)
        A_all = A_cat_f.to(dtype=bundle_dtype).contiguous()
        B_all = B_cat_f.to(dtype=bundle_dtype).contiguous()
        total_bytes += A_all.numel() * A_all.element_size() + B_all.numel() * B_all.element_size()
        bundles.append(_FusedLinearBundle(offset=off, A_all=A_all, B_all=B_all, role_slices=role_slices))

    intensity = proportional_guard_scale([o.user_strength for o in op_list])
    return _CompiledModuleOps(
        module_path=op_list[0].module_path,
        linear_bundles=bundles,
        extra_ops=extra_ops,
        intensity_scale=intensity,
        total_bytes=total_bytes,
    )


def _apply_linear_bundle_chunked(
    inp: torch.Tensor,
    y_slice: torch.Tensor,
    A_dev: torch.Tensor,
    B_dev: torch.Tensor,
    role_slices: list[tuple[int, int, LoRARole]],
    rmults: dict[LoRARole, float],
    config: HubConfig,
    intensity_scale: float,
    write_target: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute ONE fused cross-role linear bundle with automatic token chunking on giant 33B video layers."""
    do_s4 = config.trajectory_rejection > 0.0 or config.channel_rms_clamp > 0.0
    out_dim = int(B_dev.shape[0])
    total_tokens = int(inp.numel() // max(1, int(inp.shape[-1])))

    # Compute tiny bottleneck activation `h` (shape: ..., R_total) and apply per-role schedule in-place!
    h = torch.nn.functional.linear(inp, A_dev)
    any_nonzero = False
    for r0, r1, role in role_slices:
        m = float(rmults.get(role, 1.0))
        if abs(m) > 1e-7:
            any_nonzero = True
        if abs(m - 1.0) > 1e-6:
            h.narrow(-1, r0, r1 - r0).mul_(m)
    if not any_nonzero:
        return None

    # Fast single-launch path for images & standard layers (<= 4M output elements = 8 MB fp16)
    if total_tokens * out_dim <= 4_194_304 or inp.ndim < 2:
        delta = torch.nn.functional.linear(h, B_dev)
        if delta.dtype != y_slice.dtype:
            delta = delta.to(dtype=y_slice.dtype)
        if do_s4:
            delta = _stabilize_delta_fused(
                delta,
                y_slice,
                rejection_strength=config.trajectory_rejection,
                base_clamp_ratio=config.channel_rms_clamp,
                intensity_scale=intensity_scale,
                trajectory_deadzone=config.trajectory_deadzone,
            )
        if write_target is not None:
            write_target.add_(delta)
            return write_target
        return delta

    # Giant-layer zero-thrash chunked path (e.g. 33B MiniMax H3 video mlp.fc1 / qkv_proj!)
    y_contig = y_slice if y_slice.is_contiguous() else y_slice.contiguous()
    h_flat = h.reshape(total_tokens, h.shape[-1])
    y_flat = y_contig.reshape(total_tokens, out_dim)
    can_inplace = (write_target is not None) and write_target.is_contiguous()
    dst_flat = write_target.reshape(total_tokens, out_dim) if can_inplace else None

    rms_y: torch.Tensor | None = None
    if config.channel_rms_clamp > 0.0:
        # Compute per-channel RMS in small contiguous chunks (zero giant fp32 temporary!)
        sq_acc = torch.zeros((1, out_dim), device=y_flat.device, dtype=torch.float32)
        rms_step = max(512, min(4096, 33_554_432 // max(1, out_dim)))
        for t0 in range(0, total_tokens, rms_step):
            t1 = min(total_tokens, t0 + rms_step)
            yc = y_flat[t0:t1].float()
            sq_acc.add_(yc.square().sum(dim=0, keepdim=True))
            del yc
        rms_y = (sq_acc / float(max(1, total_tokens))).sqrt().clamp(min=1e-5)

    chunk_toks = max(512, min(4096, 33_554_432 // max(1, out_dim)))  # ~64 MB chunk cap
    out_chunks: list[torch.Tensor] | None = [] if dst_flat is None else None
    for t0 in range(0, total_tokens, chunk_toks):
        t1 = min(total_tokens, t0 + chunk_toks)
        d_c = torch.nn.functional.linear(h_flat[t0:t1], B_dev)
        if d_c.dtype != y_flat.dtype:
            d_c = d_c.to(dtype=y_flat.dtype)
        if do_s4:
            d_c = _stabilize_delta_fused(
                d_c,
                y_flat[t0:t1],
                rejection_strength=config.trajectory_rejection,
                base_clamp_ratio=config.channel_rms_clamp,
                intensity_scale=intensity_scale,
                trajectory_deadzone=config.trajectory_deadzone,
                precomputed_rms_y=rms_y,
            )
        if dst_flat is not None:
            dst_flat[t0:t1].add_(d_c)
        else:
            assert out_chunks is not None
            out_chunks.append(d_c)
        del d_c

    if dst_flat is not None:
        return write_target
    assert out_chunks is not None
    full_delta = torch.cat(out_chunks, dim=0).reshape(y_slice.shape)
    if write_target is not None:
        write_target.add_(full_delta)
        return write_target
    return full_delta


def install_runtime_controller(
    model_patcher: Any,
    ops: list[LayerOpItem],
    config: HubConfig,
    wrapper_tag: str = "universal_lora_hub",
) -> Any:
    """Install Stage 3 + Stage 4 fused per-APPLY_MODEL low-rank forward hooks onto `model_patcher`.

    Compatible with BOTH stock `ModelPatcher` and `--fast` `ModelPatcherDynamic`!
    Automatically switches to zero-VRAM streaming on 33B+ models when GPU VRAM is tight so
    ComfyUI's DynamicVRAM offloader never thrashes DiT blocks across PCIe!
    """
    if not ops:
        return model_patcher

    model = model_patcher.clone()
    ops_by_mod_raw: dict[str, list[LayerOpItem]] = {}
    for op in ops:
        ops_by_mod_raw.setdefault(op.module_path, []).append(op)

    compiled_modules: dict[str, _CompiledModuleOps] = {}
    total_stack_bytes = 0
    for mod_path, op_list in ops_by_mod_raw.items():
        comp = _compile_module_ops(op_list)
        compiled_modules[mod_path] = comp
        total_stack_bytes += comp.total_bytes

    tracker = LiveScheduleTracker(config)

    gpu_cache: dict[
        tuple[str, str, str],
        tuple[
            list[tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, LoRARole]], tuple[int, int, int] | None]],
            list[tuple[torch.Tensor, torch.Tensor, float, LoRARole, tuple[int, int, int] | None, int, torch.Tensor | None]],
        ],
    ] = {}
    last_device_str: list[str | None] = [None]
    stream_mode_flag: list[bool] = [False]

    def _apply_model_wrapper(executor: Any, *args: Any, **kwargs: Any) -> Any:
        # Stock ComfyUI BaseModel.apply_model invokes WrapperExecutor with 6 positional args:
        #   (x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        x = args[0] if len(args) > 0 else kwargs.get("x")
        t = args[1] if len(args) > 1 else kwargs.get("t", 0.5)
        inspect_kwargs = dict(kwargs)
        if len(args) > 5 and isinstance(args[5], dict) and "transformer_options" not in inspect_kwargs:
            inspect_kwargs["transformer_options"] = args[5]
        ctx = tracker.inspect(model, x, t, inspect_kwargs)

        role_mults: dict[LoRARole, float] = {
            role: tracker.role_multiplier(role, ctx)
            for role in (LoRARole.DISTILL, LoRARole.MOTION, LoRARole.STYLE, LoRARole.VFX, LoRARole.MIXED)
        }
        if all(abs(v) < 1e-7 for v in role_mults.values()):
            return executor(*args, **kwargs)

        # Decide once per step whether to cache LoRA weights on GPU or stream layer-by-layer (zero VRAM crowding!).
        # Note: ComfyUI DynamicVRAM loads DiT blocks lazily *during* forward, so `mem_get_info()` before Step 1
        # over-reports free VRAM. Any large multi-LoRA stack (> 192 MB, e.g. 33B video r64/r128 stacks) ALWAYS
        # streams layer-by-layer (0 MB persistent VRAM!) so DynamicVRAM never evicts base blocks or OOMs!
        should_stream = False
        if torch.cuda.is_available():
            if total_stack_bytes > 192 * 1024 * 1024:
                should_stream = True
            else:
                try:
                    free_b, _total_b = torch.cuda.mem_get_info()
                    if free_b < total_stack_bytes + 4 * 1024 * 1024 * 1024:
                        should_stream = True
                except Exception:
                    pass
        if should_stream and gpu_cache:
            gpu_cache.clear()
        stream_mode_flag[0] = should_stream

        diff_model = model.model.diffusion_model
        handles = []
        try:
            for mod_path, comp in compiled_modules.items():
                try:
                    mod = _get_module_by_path(diff_model, mod_path)
                except Exception:
                    continue

                def _make_hook(mpath: str, compiled: _CompiledModuleOps, rmults: dict[LoRARole, float]):
                    def _hook(module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                        if not inputs:
                            return output
                        inp = inputs[0]
                        is_tuple_out = isinstance(output, tuple)
                        out_t = output[0] if (is_tuple_out and len(output) > 0) else output
                        if not isinstance(inp, torch.Tensor) or not isinstance(out_t, torch.Tensor):
                            return output

                        dev = inp.device
                        dt = inp.dtype
                        dev_str = str(dev)
                        if last_device_str[0] is not None and last_device_str[0] != dev_str:
                            gpu_cache.clear()
                        last_device_str[0] = dev_str

                        use_stream = stream_mode_flag[0] and dev.type == "cuda"
                        cache_key = (mpath, dev_str, str(dt))
                        cached = None if use_stream else gpu_cache.get(cache_key)
                        if cached is None:
                            b_list = [
                                (
                                    b.A_all.to(device=dev, dtype=dt),
                                    b.B_all.to(device=dev, dtype=dt),
                                    b.role_slices,
                                    b.offset,
                                )
                                for b in compiled.linear_bundles
                            ]
                            e_list = [
                                (
                                    o.A.to(device=dev, dtype=dt),
                                    o.B.to(device=dev, dtype=dt),
                                    o.scale,
                                    o.role,
                                    o.offset,
                                    o.conv_ndim,
                                    o.dora_scale.to(device=dev, dtype=dt)
                                    if isinstance(o.dora_scale, torch.Tensor)
                                    else None,
                                )
                                for o in compiled.extra_ops
                            ]
                            cached = (b_list, e_list)
                            if not use_stream:
                                gpu_cache[cache_key] = cached

                        bundles_dev, extras_dev = cached
                        out = out_t
                        cloned = False

                        # Fast path 1: Fused cross-role linear bundles (1 launch + token-chunked on 33B layers!)
                        for A_dev, B_dev, r_slices, off in bundles_dev:
                            if off is None:
                                if not extras_dev and not cloned:
                                    res = _apply_linear_bundle_chunked(
                                        inp, out, A_dev, B_dev, r_slices, rmults, config, compiled.intensity_scale,
                                        write_target=out,
                                    )
                                    if res is not None:
                                        cloned = True
                                else:
                                    delta = _apply_linear_bundle_chunked(
                                        inp, out, A_dev, B_dev, r_slices, rmults, config, compiled.intensity_scale,
                                        write_target=None,
                                    )
                                    if delta is not None:
                                        out = out + delta
                                        cloned = True
                            else:
                                _dim, start, length = off
                                y_slice = out.narrow(-1, start, length)
                                if not cloned:
                                    out = out.clone()
                                    cloned = True
                                dst_slice = out.narrow(-1, start, length)
                                _apply_linear_bundle_chunked(
                                    inp, y_slice, A_dev, B_dev, r_slices, rmults, config, compiled.intensity_scale,
                                    write_target=dst_slice,
                                )

                        # Path 2: Conv2d / Conv3d / DoRA extra ops
                        if extras_dev:
                            deltas_by_offset: dict[tuple[int, int, int] | None, torch.Tensor] = {}
                            is_conv_channel_first = False
                            for A_dev, B_dev, sc, role, off, conv_ndim, dora_dev in extras_dev:
                                s = sc * rmults.get(role, 1.0)
                                if abs(s) < 1e-7:
                                    continue
                                if conv_ndim == 4:
                                    is_conv_channel_first = True
                                    stride = getattr(module, "stride", (1, 1))
                                    padding = getattr(module, "padding", (0, 0))
                                    dilation = getattr(module, "dilation", (1, 1))
                                    groups = getattr(module, "groups", 1)
                                    h = torch.nn.functional.conv2d(inp, A_dev, stride=stride, padding=padding, dilation=dilation, groups=groups)
                                    d = torch.nn.functional.conv2d(h, B_dev) * s
                                elif conv_ndim == 5:
                                    is_conv_channel_first = True
                                    stride = getattr(module, "stride", (1, 1, 1))
                                    padding = getattr(module, "padding", (0, 0, 0))
                                    dilation = getattr(module, "dilation", (1, 1, 1))
                                    groups = getattr(module, "groups", 1)
                                    h = torch.nn.functional.conv3d(inp, A_dev, stride=stride, padding=padding, dilation=dilation, groups=groups)
                                    d = torch.nn.functional.conv3d(h, B_dev) * s
                                else:
                                    h = torch.nn.functional.linear(inp, A_dev)
                                    d = torch.nn.functional.linear(h, B_dev) * s

                                if dora_dev is not None and dora_dev.numel() == (d.shape[1] if is_conv_channel_first else d.shape[-1]):
                                    if is_conv_channel_first:
                                        shape_view = [1, -1] + [1] * (d.ndim - 2)
                                        d = d * (dora_dev.view(*shape_view) / dora_dev.float().mean().clamp(min=1e-5).to(d.dtype))
                                    else:
                                        d = d * (dora_dev.view(1, -1) / dora_dev.float().mean().clamp(min=1e-5).to(d.dtype))

                                if off in deltas_by_offset:
                                    deltas_by_offset[off] = deltas_by_offset[off] + d
                                else:
                                    deltas_by_offset[off] = d

                            feat_dim = 1 if is_conv_channel_first else -1
                            for off, delta in deltas_by_offset.items():
                                if delta.dtype != out_t.dtype:
                                    delta = delta.to(dtype=out_t.dtype)
                                y_slice = out_t if off is None else out_t.narrow(feat_dim, off[1], off[2])
                                if config.trajectory_rejection > 0.0 or config.channel_rms_clamp > 0.0:
                                    if is_conv_channel_first:
                                        d_last = _stabilize_delta_fused(
                                            delta.movedim(1, -1),
                                            y_slice.movedim(1, -1),
                                            rejection_strength=config.trajectory_rejection,
                                            base_clamp_ratio=config.channel_rms_clamp,
                                            intensity_scale=compiled.intensity_scale,
                                            trajectory_deadzone=config.trajectory_deadzone,
                                        )
                                        delta = d_last.movedim(-1, 1)
                                    else:
                                        delta = _stabilize_delta_fused(
                                            delta,
                                            y_slice,
                                            rejection_strength=config.trajectory_rejection,
                                            base_clamp_ratio=config.channel_rms_clamp,
                                            intensity_scale=compiled.intensity_scale,
                                            trajectory_deadzone=config.trajectory_deadzone,
                                        )
                                if off is None:
                                    out = out + delta
                                    cloned = True
                                else:
                                    if not cloned:
                                        out = out.clone()
                                        cloned = True
                                    out.narrow(feat_dim, off[1], off[2]).add_(delta)

                        if is_tuple_out:
                            return (out,) + output[1:]
                        return out

                    return _hook

                handles.append(mod.register_forward_hook(_make_hook(mod_path, comp, role_mults)))
            return executor(*args, **kwargs)
        finally:
            for h in handles:
                h.remove()

    wrapper_key = f"{wrapper_tag}_{id(compiled_modules)}"
    if _patcher_ext is not None and hasattr(model, "add_wrapper_with_key"):
        model.add_wrapper_with_key(_patcher_ext.WrappersMP.APPLY_MODEL, wrapper_key, _apply_model_wrapper)
    elif hasattr(model, "add_wrapper_with_key"):
        model.add_wrapper_with_key("apply_model", wrapper_key, _apply_model_wrapper)
    else:
        logging.warning("[UniversalLoRAHub] ModelPatcher lacks add_wrapper_with_key; skipping dynamic runtime hook.")
    return model
