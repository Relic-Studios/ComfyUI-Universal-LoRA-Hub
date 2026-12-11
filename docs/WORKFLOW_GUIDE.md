# ComfyUI Workflow & Node Setup Guide

`ComfyUI-Universal-LoRA-Hub` ships **5 drop-in nodes** under `loaders/UniversalLoRAHub` plus 4 ready-to-import JSON workflows in [`example_workflows/`](../example_workflows/).

---

## Quick Choice: Which Node Should I Use?

| Use Case | Recommended Node | Rewiring Needed? |
| :--- | :--- | :---: |
| Building a clean new multi-LoRA workflow (1–9 LoRAs) | **`UniversalLoRAHub`** | Replaces your entire LoRA chain with 1 node |
| Fixing an existing complex workflow full of `Load LoRA` / `DWDUltraFrameLoader` nodes | **`UniversalLoRAFilter`** | **Zero rewiring** — drop 1 node right before your sampler! |
| Stacking **10–16+ LoRAs** in one unified de-collision pass | **`UniversalLoRAStackBuilder`** → `UniversalLoRAHub.extra_lora_stack` | Chain as many 4-slot buses as needed |
| Fine-tuning Step 1 / Mid / Final role curves manually | **`UniversalLoRAScheduleOverride`** → `schedule_override` | Optional plug-in |
| Running instant identical-seed visual A/B checks inside ComfyUI | **`UniversalLoRAABCompare`** | Wire Naive + Hub `IMAGE` outputs |

---

## 1. `UniversalLoRAHub` — Slot Assignment Cheat Sheet

Connect `MODEL` (and optional `CLIP` for Flux/SDXL/SD 3.5) into `UniversalLoRAHub` and assign each LoRA to its matching labeled slot:

- **`⚡ turbo_distill_lora` (Tier 0 — optional)**:
  - Use for step-distillation adapters: `krea2_turbo_4step`, `Wan Lightning`, `CausVid`, `Flux Hyper`, `SDXL DMD2`, `DWD_Ultraframe`.
  - Leave `none` when using a baked distilled checkpoint (like **Kroma v0.3.1**, **Krea 2 Turbo**, or **Flux Schnell**) or a standard 20–50 step model — OR when `DWDUltraFrameLoader` already ran upstream (the Hub automatically detects upstream Tier-0 patches in `model.patches`!).
- **`🎬 motion_lora_1..2`**:
  - Combat choreography (`DaSiWa`, `kinetix_combat`, `wushu`), camera motion (`camera_motion`, `orb360`, `DutchAngle`), physics, speed sliders.
  - Default schedule: **`1.00` Step 1 → `1.00` Mid → `0.55` Final**.
- **`🎨 style_lora_1..3`**:
  - Art style (`MoriiMee`, `vibrant_outline`, `90s anime`, `colored pencil`), character identity, cinematic film look (`zy_Cinematic_Shot`, `cinematic_movie_still`, `ultra_real`), creature/landscape styles.
  - Default schedule: **`1.00` Step 1 → `1.00` Mid → `0.85` Final**.
- **`✨ vfx_lora_1..2`**:
  - Elemental combat VFX (`CROWN`), lighting/rays (`Afterlight`, `KGodRays`), detailers (`Detailer-KREA2`, `Krea2Sh4rpD3tails`, `zy_BackgroundDetail`).
  - Default schedule: **`0.70` Step 1 → `1.00` Mid → `1.00` Final**.
- **`🔀 mixed_lora_1`**:
  - Hybrid LoRAs (defaults to `auto` role detection with live badge display in the report).

> **Safety Net**: Putting a hybrid LoRA in a neighboring slot never breaks — every non-turbo slot still gets full Null-Space Rotation, Mutual Orthogonalization, Pythagorean Budgeting, and Stage-4 stability. And accidentally putting a Turbo/DWD adapter in a Style slot triggers automatic Tier-0 promotion!

---

## 2. `UniversalLoRAFilter` — Zero-Rewire Inline Mode

Already have a working graph with `UNETLoader → DWDUltraFrameLoader → Load LoRA × 4 → KSampler`?

1. Insert **`UniversalLoRAFilter`** right between the last `Load LoRA` node and your sampler (or `ModelSampling` / `CFGGuider`).
2. Leave `preserve_distill_patches = True` and `preset = "balanced"`.
3. Done — `UniversalLoRAFilter` reads `model.patches`, preserves Tier-0 distillation patches, strips the naive additive concept patches, bumps `patches_uuid` so GPU weight caches invalidate cleanly, and runs full Stages 2–4!

---

## 3. 1-Click Adapted `.safetensors` Export

Want to bake your de-collided, orthogonalized, Ridge-aligned multi-LoRA stack into a single portable `.safetensors` file that works in any standard loader?

1. On `UniversalLoRAHub` or `UniversalLoRAFilter`, set `export_adapted_lora = True` and give `export_filename` (e.g., `sakuga_combat_stack_v1.safetensors`).
2. Run once — the exported file is written to `ComfyUI/models/loras/universal_lora_hub_exports/` with strictly positive `.alpha` (negative slider signs safely folded into `lora_B`) and preserved 4D/5D `Conv2d`/`Conv3d` kernel shapes.

---

## 4. Automated Live ComfyUI A/B Harness (CLI)

Want to A/B test **any** existing ComfyUI API workflow JSON across multiple seeds automatically?

```bash
python scripts/run_comfyui_ab_harness.py \
    --server http://127.0.0.1:8188 \
    --workflow-naive my_workflow_api.json \
    --auto-inject-filter \
    --preset balanced \
    --seeds 42 1337 2026 \
    --out-dir ab_results/
```

The harness automatically splices `UniversalLoRAFilter` right before your sampler, runs identical seeds for Naive vs. Hub, saves labeled side-by-side + 4× diff-heatmap images, and generates a Markdown metrics report.

---

## 5. Included Example Workflows

Import any of these directly into ComfyUI (`File → Open` or drag-and-drop):

1. [`01_UniversalLoRAHub_MiniMaxH3_3plus1_MultiLoRA.json`](../example_workflows/01_UniversalLoRAHub_MiniMaxH3_3plus1_MultiLoRA.json) — 33B MiniMax H3 `3+1` multi-LoRA combat + camera + style + VFX stack.
2. [`02_UniversalLoRAHub_Flux_SDXL_Image_MultiLoRA.json`](../example_workflows/02_UniversalLoRAHub_Flux_SDXL_Image_MultiLoRA.json) — Krea 2 / Kroma / Flux / SDXL multi-LoRA image stack with CLIP pass-through.
3. [`03_UniversalLoRAFilter_Inline_ZeroRewire.json`](../example_workflows/03_UniversalLoRAFilter_Inline_ZeroRewire.json) — Zero-rewire drop-in `UniversalLoRAFilter` after a stock `Load LoRA` chain.
4. [`04_UniversalLoRAHub_AB_SideBySide_Compare.json`](../example_workflows/04_UniversalLoRAHub_AB_SideBySide_Compare.json) — Dual-branch identical-seed A/B graph wired into `UniversalLoRAABCompare`.

---

## 6. Troubleshooting & FAQ

- **"Will this work with [Z-Image Turbo / Flux / Pony / Illustrious / HunyuanVideo / Wan / LTX / Chroma / my custom checkpoint]?"**
  - **Yes!** `UniversalLoRAHub` and `UniversalLoRAFilter` resolve layer keys dynamically through ComfyUI's native `comfy.lora.model_lora_keys_unet()` instead of hardcoding architectures. If ComfyUI's stock `Load LoRA` supports a model, this supports it out of the box — and automatically detects its step schedule (`4-step`, `8-step`, `3+1`, or `20–50 step`) and block depth (`blocks.N`, `layers.N`, `double_blocks.N`, `transformer_blocks.N`, `input_blocks.N`, etc.). For sensitive 4–8 step distilled models like Z-Image Turbo, try `balanced` or `strict_safe` first (or drop `UniversalLoRAFilter` right after your existing `Load LoRA` chain with zero rewiring).
- **"My LoRA effect feels slightly stronger or softer than I want."**
  - Sliders run unrestricted from **`-4.0` to `+4.0`**. Push any individual slot to `1.3–2.5`, or switch `preset` to `unleashed` for zero energy caps!
- **"I'm running a 26–33B model on 24–32 GB VRAM and want zero OOM risk."**
  - Automatic **Zero-VRAM Streaming** kicks in automatically for stacks `> 192 MB` (or when `< 4 GB` headroom remains), keeping `0 MB` persistent LoRA VRAM while chunking giant `mlp.fc1` layers into `~64 MB` tiles.
- **"First run took a few seconds, is that normal?"**
  - On cold load, Stage 2 profiles base-weight anisotropic RMS across 200–256 layers (cached in CPU RAM by `model_fingerprint`). Warm runs drop by **`3×–5×`** (e.g., `13.5s → 2.66s` on 26.3 GB Kroma BF16).
- **"How do I verify my LoRA roles and de-collision stats?"**
  - Wire `UniversalLoRAHub`'s 3rd output (`hub_report` `STRING`) to any `Show Text` node or inspect the ComfyUI console log — it prints every slot's resolved badge (`[DISTILL]/[MOTION]/[STYLE]/[VFX]`), region counts (`unique/coop/conflict`), TIES count, live null-space layers, active sidecar, and spectral-budget count.
