# ComfyUI-Universal-LoRA-Hub

A standalone, **architecture-agnostic, 100% source-free** ComfyUI Multi-LoRA Stack Orchestrator, Zero-Rewire Inline Chain Filter, and A/B/C Verification Suite that **works with virtually EVERY ComfyUI Image and Video diffusion model out of the box**.

> **Universal Compatibility — Works With Virtually Every ComfyUI Image & Video Model Out of the Box**:  
> Because `UniversalLoRAHub` and `UniversalLoRAFilter` resolve layer keys dynamically through ComfyUI's native `comfy.lora.model_lora_keys_unet()` (plus built-in Diffusers & `swap_scale_shift` fallbacks) instead of hardcoding architectures, **if ComfyUI's stock `Load LoRA` supports a model, this works with it automatically — even if your specific model isn't pictured in our showcase galleries yet!** That includes **Z-Image Turbo**, **Flux.1 / Flux.2**, **Kroma**, **Krea 2** (Turbo & Raw), **SDXL / Pony / Illustrious**, **SD 3.5**, **Qwen-Image**, **Chroma**, **Lumina 2 / NextDiT**, **HiDream**, **MiniMax H3 + DWD UltraFrame** (`1+1` / `2+1` / `3+1` / `10-step`), **Wan 2.1 / 2.2**, **LTX-Video / LTX-2**, **HunyuanVideo**, **CogVideoX**, and new models as ComfyUI adds them.

- **Every Major Adapter Format**: Standard LoRA, LoCon (`Conv2d` / `Conv3d`), Tucker `lora_mid`, DoRA (`dora_scale`), LyCORIS LoHa & LoKr, full-weight / `comfy_quant` DWD adapters, and ComfyUI `WeightAdapter` objects
- **Every Step Schedule**: Automatically detects and adapts to few-step distilled models (`1+1`, `2+1`, `3+1`, `4-step`, `8-step`) as well as standard `20–50` step schedules via live `sample_sigmas`
- **Zero Second Model Loaded · Creator Control First (`-4.0..+4.0`, Zero Silent Nanny Clamping) · `--fast` `ModelPatcherDynamic` & Zero-VRAM Streaming Compatible**

---

## Documentation Hub

| Guide | What's Inside |
| :--- | :--- |
| **[Image Comparison Gallery (23 Real Strips)](docs/IMAGE_GALLERY.md)** | Full 3-way & 4-way RTX 5090 visual comparisons across **Kroma v0.3.1 BF16** & **Krea 2 Turbo** (cyberpunk neon, practical creatures, 90s dark fantasy anime, Sahara ruins, underwater trench, colored pencil, studio portrait, 4-step Turbo, prompt-variation anti-mode-collapse, `unleashed @ 2.5×`, and `UniversalLoRAFilter` zero-rewire parity) |
| **[33B MiniMax H3 + DWD UltraFrame Video Showcase (7 Live GIFs + 10 MP4s)](docs/VIDEO_SHOWCASE.md)** | Inline auto-playing 3-way & 4-way **DWD UltraFrame (`3+1` Zero-VAE)** video comparisons across **Wushu Rooftop Duel**, **360° Orbital Mech Hangar**, **KOF Arcade Street Combo**, **Cyan Shrine**, **Gold Daggers Snow Standoff**, **Emerald Daylight Orbit**, Source-Free vs. Plato's Key Sidecar A/B, and `2.81×` Stage-1 speedup metrics |
| **[Architecture, Math & Tuning Reference](docs/ARCHITECTURE_AND_MATH.md)** | Deep dive into all 4 stages (Tier-0 safety net, Two-Pass Streaming TIES, Norm-Preserving Distillation Null-Space Rotation, Pythagorean Orthogonal-Sum Budget, Plato's Key Ridge Sidecars, Live `sample_sigmas` Scheduling, Cross-Role Fused Zero-VRAM Stage-4 hooks) + preset/knob cheat sheet |
| **[Workflow & Node Setup Guide](docs/WORKFLOW_GUIDE.md)** | Slot assignment cheat sheet for all 5 nodes, zero-rewire `UniversalLoRAFilter` setup, 1-click `.safetensors` export, automated CLI A/B harness, and troubleshooting FAQ |
| **[Controlled 5-Scenario Quantitative Benchmark](benchmarks/ab_report.md)** | Reproducible mathematical A/B report (`80.2%` trajectory drift cut, `84×` 33B memory reduction, `R² = 0.99948` sink-filtered Ridge, exact `3.0×` proportional scaling) |

---

## Highlights — Real RTX 5090 Visual Proof (`BASE` vs. `NAIVE` vs. `UNIVERSAL LORA HUB`)

> Every hero example below uses **identical models, prompts, seeds, steps, and LoRA strengths**.

### 1. Real 33B MiniMax H3 + **DWD UltraFrame** (`3+1` Zero-VAE Video) — 4-Way Prompt Adherence (100% Source-Free + Optional Sidecar)
Engine: **DWD UltraFrame (`3+1`)** · Stack: `DaSiWa 1.0` + `camera_motion 0.85` + `H3_Ref2V_Anime_Slider 1.0` + `CROWN 1.25` · `864×1536`, `73f`, Seed `42`
- **Naive 4-LoRA (`B`)** blurs out faces (`0:00`), flattens warm golden-hour sunlight into grey (`luma=0.464`), turns the crystalline ice golem into dull grey stone, and suffers cross-prompt mode collapse (`0.3180`).
- **`UniversalLoRAHub` Source-Free (`C`, zero sidecar, `40.0s`)** achieves the **highest cross-variation prompt sensitivity of all LoRA stacks (`0.3421`)** while keeping **`82%–99.5%`** full 4-LoRA action/cuts, brightest emerald VFX (`7.79%`, `+44%` vs Naive), warm golden daylight (`luma=0.520`), `0.000%` shadow crush, and a gleaming frost-blue ice golem raising its crystal shield!
- See all **7 live animated DWD UltraFrame video comparisons & full 24 fps MP4s** in **[`docs/VIDEO_SHOWCASE.md`](docs/VIDEO_SHOWCASE.md)**.

![MiniMax H3 V3 4-Way Emerald Daylight Orbit](assets/real_minimax_h3_adherence/h3_4way_v3_emerald_daylight_orbit.gif)

### 2. Real 33B MiniMax H3 + **DWD UltraFrame** (`3+1`) — Neon Street Arcade Fighter Combo (`100%` Source-Free)
Engine: **DWD UltraFrame (`3+1`)** · Stack: `kinetix_combat_bridge_kof_pro_v2.1` (`1.05`) + `DaSiWa` (`0.95`) + `H3_Ref2V_Anime_Slider` (`1.0`) + `CROWN` (`1.2`) · Render time: **`39.0s`**
- **Naive (`B`)** drops the glowing electric-violet fist lightning in `0:00` and crops the rival's face off-screen at `0:02`.
- **`UniversalLoRAHub` (`C`)** retains **`103.1%` full 4-LoRA transformation (`2.25×` Base motion)** with crackling violet arcs around both taped fists and razor-sharp Studio-Trigger sakuga readability ([Full 24 fps MP4](assets/real_minimax_h3_showcases/h3_mega_m3_kof_arcade_combo.mp4)).

![MiniMax H3 KOF Arcade Combo 3-Way](assets/real_minimax_h3_showcases/h3_mega_m3_kof_arcade_combo.gif)

### 3. Real Krea 2 Turbo — Anti-Mode-Collapse Proof (`+81.5%` Higher Prompt Adherence, `100%` Source-Free)
Stack: `zy_Cinematic_Shot_K2 1.1` + `Afterlight 1.0` + `KGodRays 1.0` + `Detailer-KREA2 1.4` · Prompt: *Cold blue winter Tokyo rooftop dawn, crimson wool overcoat, falling snow, NO golden sunbeams*
- **Naive (`B`)** **hijacks the prompt completely** — repeating its generic fried dark-teal side-profile bun + glaring orange sun orb (`8,952 ppm` speckle) across completely different prompts (`-54%` sensitivity collapse!).
- **`UniversalLoRAHub` (`C`)** honors every prompt cue — true pale cold blue winter rooftop, crimson wool coat, cream scarf, falling snow, **zero fake sun orb**, **`-54.5%` less speckle**, and `0.0%` shadow crush!

![Krea 2 Prompt Adherence P2 Blue Snow Red Coat](assets/real_krea2_prompt_variations/krea2_pv_p2_blue_snow_redcoat.jpg)

### 4. Real Kroma v0.3.1 Turbo OPD (`26.3 GB` BF16) — Widescreen `1344×768` Cinema Stack (`100%` Source-Free)
Stack: `cinematic_movie_still_krea2 0.95` + `Fantastic_Landscapes_Krea 0.90` + `zy_BackgroundDetail_K2 0.85` + `Krea2Sh4rpD3tails 0.85` · Warm load: **`2.66s`** (`0` OOM!)
- **Naive (`B`)** over-crunches rock edges into harsh HDR noise (`30,504 ppm` speckle) under a flat grey lid.
- **`UniversalLoRAHub` (`C`)** keeps **`87.8%` full 4-LoRA worldbuilding shift** with glowing silver-blue morning mist and **`-26.8%` less sharpening crunch (`22,338 ppm`)**!
- Browse all **23 Kroma & Krea 2 comparisons** across 12+ environments in **[`docs/IMAGE_GALLERY.md`](docs/IMAGE_GALLERY.md)**.

![Kroma v0.3.1 Widescreen Nordic Fjord Citadel](assets/real_kroma_ab/kroma_3way_c1_widescreen_fjord_citadel.jpg)

### 5. Creator Control First — Zero Silent Nanny Clamping (`strict_safe` vs. `balanced` vs. `unleashed @ 2.5×`)
- Pushing sliders to `2.5×` in `unleashed` genuinely hits **`1.82×` harder** (`dBase = 0.159` vs `0.087` at `1.0×`) instead of getting silently clamped back down to `1.0`!

![Creator Control Presets 4-Panel Proof](assets/real_kroma_gallery/kroma_feat_creator_control_presets.jpg)

---

## Nodes Included (5 Nodes)

1. **`UniversalLoRAHub`** — All-in-one labeled 9-slot stack node (`⚡ Turbo/Distill`, `🎬 Motion 1–2`, `🎨 Style 1–3`, `✨ VFX/Detail 1–2`, `🔀 Mixed 1`), unrestricted `-4.0..+4.0` sliders, CLIP pass-through, silent Ridge sidecar discovery, and 1-click `.safetensors` adapted LoRA export.
2. **`UniversalLoRAFilter`** — Companion inline chain filter: drop right after **any** existing chain of stock `Load LoRA` / `DWDUltraFrameLoader` nodes with **zero workflow rewiring** ([visual proof](assets/real_kroma_gallery/kroma_feat_inline_filter.jpg)).
3. **`UniversalLoRAStackBuilder`** — Chainable 4-slot expansion bus for **10–16+ LoRA stacks** feeding into `UniversalLoRAHub.extra_lora_stack`.
4. **`UniversalLoRAScheduleOverride`** — Manual per-role Step 1 / Mid / Final curve customizer or flat `1.0` lock.
5. **`UniversalLoRAABCompare`** — In-ComfyUI side-by-side A/B visual comparator with `4×` diff/burnout heatmap and quantitative quality metrics.

---

## Controlled 5-Scenario Quantitative A/B Benchmark

![Controlled A/B Benchmark Overview](assets/ab_benchmark_overview.png)
![Live sample_sigmas Adaptation and A/B Visual Compare](assets/ab_schedule_and_visual_demo.png)

Reproduce the full controlled benchmark ([`benchmarks/ab_report.md`](benchmarks/ab_report.md)) anytime:
```bash
python scripts/run_ab_benchmark.py
```

---

## Installation & Quick Start

### Option 1: ComfyUI Registry / ComfyUI-Manager (1-Click Install — Live!)
1. Open **ComfyUI Manager → Custom Nodes Manager** (or ComfyUI Desktop).
2. Search **`ComfyUI-Universal-LoRA-Hub`** ([Comfy Registry Page](https://registry.comfy.org/publishers/relic-studios/nodes/comfyui-universal-lora-hub)) and click **Install**.
3. Restart ComfyUI.

### Option 2: `comfy-cli` (Comfy Registry)
```bash
comfy node registry-install comfyui-universal-lora-hub
```

### Option 3: Manual `git clone`
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Relic-Studios/ComfyUI-Universal-LoRA-Hub.git
```

Restart ComfyUI — find all 5 nodes under **`loaders/UniversalLoRAHub`** or import any workflow from [`example_workflows/`](example_workflows/).

Run the full 42-test CPU & CUDA GPU verification suite:
```bash
pytest -v
```

## License

GNU AGPL-3.0-or-later
