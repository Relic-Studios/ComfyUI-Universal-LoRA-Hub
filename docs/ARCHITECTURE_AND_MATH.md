# Architecture, Math & Tuning Reference

`ComfyUI-Universal-LoRA-Hub` replaces naive additive LoRA stacking (`W' = W + sum_i s_i B_i A_i`) with a **source-free, architecture-agnostic, 4-stage mathematical pipeline** designed around one rule:

> **Remove inter-LoRA & distillation collisions WITHOUT dimming the LoRAs back toward the base model.**

---

## Why Naive Multi-LoRA Stacking Breaks

When you chain 3–8 stock `Load LoRA` nodes onto a modern image or few-step video diffusion model (Krea 2, Kroma, Flux, MiniMax H3 `3+1`, Wan Lightning, SDXL DMD2):

1. **Distillation Trajectory Collision**: Concept LoRAs trained on a 40–50 step base model inject deltas aligned with the step-distillation velocity (`DeltaW_distill`) and `adaLN`/`time_embed` layers, fighting the 3+1 or 4-step trajectory and causing smear, blur, or temporal jumps.
2. **Sign & Subspace Interference**: Stacked style, lighting, and detailer LoRAs push overlapping attention/MLP channels with conflicting signs or constructive `3×–8×` norm spikes — causing **deep-fried speckle**, **crushed black shadows**, and **prompt mode collapse** (different prompts collapse into the exact same pose/palette template).
3. **Anisotropic Outlier Channels**: Large DiTs (especially 33B MiniMax H3 and Krea 2/Kroma) exhibit extreme per-channel RMS variance (`10×–50×` outlier channels + Token-0 attention sinks). Unaligned LoRA deltas blow out outlier channels into starbursts and color burnouts.
4. **Flat Step Injection**: Running heavy motion or high-frequency detailer LoRAs at flat `1.0` on a Zero-VAE Stage-2 pixel-decode step degrades edges and anatomy.

---

## The 4-Stage Pipeline

### Stage 1 — Labeled Role Slots + Structural Tier-0 Safety Net
- **Self-Documenting UI Slots**: `⚡ Turbo/Distill`, `🎬 Motion (1–2)`, `🎨 Style (1–3)`, `✨ VFX/Detail (1–2)`, `🔀 Mixed`, plus `UniversalLoRAStackBuilder` for 10–16+ LoRAs.
- **Unbreakable Structural Auto-Promotion** (`lora_hub/role_detector.py`): Even if a Turbo/Distillation adapter is accidentally dropped into a Style or Motion slot, hard structural inspection (`dwd_*` keys, full-weight `set` / `comfy_quant` tensors, or dominant `adaln`/`time_embed` energy) promotes it to **Tier 0** automatically and warns cleanly if two conflicting step-distillation adapters are active simultaneously.

### Stage 2 — Norm-Preserving Two-Pass Streaming De-Collision (`lora_hub/math_ops.py`)
Runs layer-by-layer with **zero dense `d_out × d_in` VRAM spikes** (on a 33B `5376 × 5376` layer with 8 rank-32 LoRAs, peak working memory is **84 MB** vs **7,056 MB** for naive dense materialization — an **84× reduction**):

1. **Tier-0 First Ordering & Live `model.patches` SVD (`lora_hub/patch_extractor.py`)**:
   - Tier-0 adapters load first, exposing `DeltaW_distill` directly from `model.patches` (zero second model loaded!).
   - Extracts top-$k$ singular subspaces $(U_k, V_k)$ via exact thin QR + tiny $r \times r$ SVD for LoRA Tier-0 adapters or CUDA randomized `torch.svd_lowrank` for full-weight `set`/`diff` adapters, cached in CPU RAM by `(patches_uuid, rank)`.
2. **Pass 1 — Streaming Scalar Analysis & Interference-Aware `auto_strength`**:
   - Computes exact Frobenius norms and pairwise cosines in $O(r^2 (d_{\text{out}} + d_{\text{in}}))$ using $\langle B_1 A_1, B_2 A_2 \rangle_F = \operatorname{tr}((B_1^\top B_2)(A_1 A_2^\top))$.
   - Classifies every layer as `unique`, `cooperative`, or `conflict`. Single LoRAs receive exact `auto_strength = 1.0`; cooperative multi-LoRA stacks only dampen excess overlap above `0.35` average cosine (floor `0.80`).
3. **Pass 2A — Chunked TIES Sign-Election (Conflict Layers Only)**:
   - On `conflict` layers, runs row-chunked Trim → Elect Sign (`total` vote when magnitude ratio `> 2.0×`, democratic `frequency` vote when `<= 2.0×`) → Disjoint Keep, then projects each cleaned chunk back onto its own rank-$r$ basis via right pseudoinverse $A_i^+$ so per-role Stage-3 scheduling remains intact.
4. **Pass 2B — Norm-Preserving Distillation Null-Space Rotation**:
   - Projects `(B, A)` out of Tier-0's top-$k$ singular subspace $(U_k, V_k)$:
     $$B' = B - \lambda U_k (U_k^\top B), \qquad A' = A - \lambda (A V_k) V_k^\top$$
   - **Norm-Preserving Rotation (`preserve_norm=True`)**: Restores the safe orthogonal residual toward its original Frobenius norm (capped at `1.25×` gain) so LoRA energy is **rotated out of collision** instead of thrown away.
5. **Pass 2C — Source-Free Anisotropic Channel Alignment + Silent Plato's Key Ridge Sidecar**:
   - **Source-Free Default**: Profiles `target_model`'s per-row and per-column RMS envelope (cached by `model_fingerprint`, cutting warm Kroma/Krea 2 loads by `5.1×`) and smoothly matches each LoRA's channel envelope (`blend = 0.5`).
   - **Optional Silent Sidecar (`ComfyUI/models/lora_bridges/`)**: If a precomputed Sink-Filtered Closed-Form Diagonal + Low-Rank Ridge sidecar ($T = \operatorname{diag}(d) + U_r V_r^\top$, $R^2 > 0.999$ on anisotropic outlier channels, with Token-0 attention-sink filtering and trace-scaled regularization) matches `model_fingerprint`, it loads silently with zero user wiring and skips redundant live SVD.
6. **Pass 2D — Norm-Preserving Mutual Orthogonalization**:
   - Orders stacked LoRAs by descending `|user_strength|` and softly projects lower-priority column spaces out of higher-priority orthonormal bases while rotating energy instead of shrinking it.
7. **Pass 2E — Pythagorean Orthogonal-Sum Spectral Budget**:
   - Budgets the combined per-layer spectral norm $\sigma_{\max}(\sum_i s_i B_i A_i)$ against:
     $$\text{cap} = \text{spectral\_cap} \times \sqrt{\sum_i \min\big(s_i,\; 5.5 \cdot \max(1, |\text{strength}_i|)\big)^2}$$
   - Preserves **100%** of independent LoRA amplitude while trimming only constructive-collision excess and extreme `> 5.5×` single-layer spike pathologies. Scales proportionally when a user pushes sliders to `2.0–4.0`.

### Stage 3 — Live `sample_sigmas` & `x.shape` Per-Role Scheduling (`lora_hub/scheduler.py`)
Inspects live `sample_sigmas`, latent spatial resolution jumps (`x.shape`, including joint AV `NestedTensor` video+audio latents), and `additional_models` (e.g., DWD Zero-VAE head) on every `APPLY_MODEL` step:

| Role | Few-Step (`2+1`, `3+1`, `4-step`, `8-step`) | Standard (`20–50 step`) | Purpose |
| :--- | :---: | :---: | :--- |
| `[DISTILL]` | `1.00 → 1.00 → 1.00` | `1.00` | Trajectory locked |
| `[MOTION]` | `1.00 → 1.00 → 0.55` | Auto-blends near flat (`~0.9–1.0`) | Full action/cuts from Frame 1; clean Stage-2 pixel decode |
| `[STYLE]` | `1.00 → 1.00 → 0.85` | Auto-blends near flat (`~0.95–1.0`) | Full style identity from Step 1; crisp edges |
| `[VFX]` | `0.70 → 1.00 → 1.00` | Auto-blends near flat (`~0.92–1.0`) | Lets layout form first, then full lighting/VFX punch |
| `[MIXED]` | `0.90 → 1.00 → 0.80` | Auto-blends near flat (`~0.95–1.0`) | Balanced hybrid curve |

Every curve can be manually overridden via `UniversalLoRAScheduleOverride` or locked flat `1.0` (`flat_schedule_1_0 = True`).

### Stage 4 — Cross-Role Fused Zero-VRAM Runtime Controller (`lora_hub/runtime_hooks.py`)
Installs temporary forward hooks per `APPLY_MODEL` call (compatible with both stock `ModelPatcher` and `--fast` `ModelPatcherDynamic`, zero leaked hooks):

- **Cross-Role Single-Launch Fusion**: Concatenates all linear roles sharing an offset into ONE `(A_all, B_all)` launch, scaling each role's tiny `(T, R)` bottleneck slice in-place by its live step multiplier.
- **Zero-Thrash Token Chunking & Zero-VRAM Streaming**: Automatically chunks giant video layers (`tokens × out_dim > 4M`, e.g., 33B MiniMax H3 `28,672`-wide `mlp.fc1`) into `~64 MB` tiles and streams large stacks (`> 192 MB`) layer-by-layer so ComfyUI's DynamicVRAM never evicts 33B DiT blocks (**`2.81×` faster Stage-1 sampling** on 33B MiniMax H3).
- **Deadzone Overshoot-Only Parallel Rejection** (`deadzone = 0.25`): Passes normal shifts `|proj_ratio| <= 0.25 × intensity` through at `100.0%` identity; rejects only runaway parallel velocity feedback loops while keeping `100%` of orthogonal concept signal.
- **Deadzone Soft-Knee Channel-RMS Clamp** (`2.20 × rms_y`, knee at `0.70 × limit`): `100.0%` linear identity below the knee; smoothly compresses only extreme outlier-channel burnouts.

---

## Presets & Creator-Control Tuning Cheat Sheet

| Preset | `nullspace_lambda` | `spectral_cap` | `mutual_ortho` | `traj_rej` (`dz`) | `rms_clamp` | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`balanced`** *(default)* | `0.50` | `1.05` | `0.50` | `0.45` (`0.25`) | `2.20` | Everyday 2–6 LoRA stacks (image & video) — maximum LoRA punch + clean artifacts |
| **`video_motion`** | `0.45` *(MLP only)* | `1.15` | `0.40` *(MLP only)* | `0.45` (`0.30`) | `2.20` | **Video camera/action/combat LoRAs** (MiniMax H3, Wan, LTX-2): preserves **100%** of spatio-temporal attention motion vectors untouched while running full anti-corruption filtering on MLP/texture layers + runtime clamps |
| **`strict_safe`** | `0.70` | `0.90` | `0.70` | `0.65` (`0.15`) | `1.50` | Extreme 6–12+ LoRA stacks, delicate macro/skin, or unstable third-party LoRAs |
| **`unleashed`** | `0.00` *(OFF)* | `0.00` *(OFF)* | `0.00` *(OFF)* | `0.00` *(OFF)* | `0.00` *(OFF)* | Extreme `2.0–4.0` stylized pushes with Tier-0 ordering + optional dynamic schedule |

> **Convention**: On `UniversalLoRAHub` and `UniversalLoRAFilter`, `-1.0` means *"use preset default"*, while `0.0` explicitly turns that individual guard **completely OFF**.

---

## Optional Plato's Key Bridge Sidecar & Tier-2 Motion Polish

While `UniversalLoRAHub` is **100% source-free by default** (and already achieves the highest prompt sensitivity without any sidecar!), power users running distilled video checkpoints can optionally precompute a lightweight ~80–160 MB bridge sidecar once:

```bash
# Supports BF16, FP8, INT8-scaled (weight * weight_scale), and optional --turbo-overlay DWD LoRAs!
python scripts/build_lora_bridge_sidecar.py \
    --base /path/to/minimax_h3_ref2va_pruned_bf16.safetensors \
    --turbo /path/to/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
    --turbo-overlay /path/to/exp1e_sa6_step0026_mixed_int8_fp16dwd.safetensors \
    --out ComfyUI/models/lora_bridges/minimax_h3_a747ddeb5fdf8678.safetensors \
    --architecture minimax_h3 \
    --fingerprint minimax_h3_a747ddeb5fdf8678 \
    --rank 16 \
    --device cuda
```

Drop the resulting `.safetensors` into `ComfyUI/models/lora_bridges/` — `UniversalLoRAHub` and `UniversalLoRAFilter` discover and apply it silently whenever `bridge_sidecar = "auto"`.
