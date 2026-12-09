# ComfyUI-Universal-LoRA-Hub

A standalone, **architecture-agnostic, source-free** ComfyUI Multi-LoRA Stack Orchestrator, Inline Chain Filter, and A/B/C Verification Suite for **BOTH Image AND Video diffusion models**:

- **Video**: MiniMax H3 (`1+1` / `2+1` / `3+1` / `10-step`, including Diffusers `swap_scale_shift` & joint AV `NestedTensor` latents), Wan 2.1 / 2.2, LTX-2
- **Image**: Krea 2 (Turbo 8-step & 4-step / Raw), Flux.1 (Dev / Schnell / Krea), SDXL (including Conv2d / LoCon & Tucker `lora_mid`), SD 3.5, Qwen-Image, Chroma
- **Adapter Formats**: Standard LoRA, LoCon (`Conv2d` / `Conv3d`), Tucker `lora_mid`, DoRA (`dora_scale`), LyCORIS LoHa & LoKr, full-weight / `comfy_quant` DWD adapters, and ComfyUI `WeightAdapter` objects
- **Zero Second Model Loaded · Compatible with Stock `ModelPatcher`, `--fast` `ModelPatcherDynamic`, FP8, and INT8 Quantized Weights**

---

## Real 3-Way Production Proof — `BASE (0 LoRAs)` vs. `NAIVE STACK` vs. `UNIVERSAL LORA HUB`

Every comparison below was rendered on a live ComfyUI RTX 5090 instance with **identical models, prompts, seeds, steps, and LoRA strengths**:
- **Left (`A`)**: Bare Base Model with **0 concept LoRAs** (proves how much real LoRA expression is actually transferred!).
- **Middle (`B`)**: **Naive Additive `Load LoRA` Chain** (shows where multi-LoRA stacking deep-fries, crushes shadows, smears motion, or breaks trajectories).
- **Right (`C`)**: **`UniversalLoRAHub` (`balanced` — Norm-Preserving Directional De-Collision)** — preserves **66%–95.5% FULL LoRA transformation over Base** (real action, cuts, combat, camera choreography, and bold style!) while cleaning up Naive's deep-fry, shadow crush, and smear blowouts!

### 1. Real Krea 2 Turbo (8-Step) — 4 Heavy Photoreal / Lighting / Detailer LoRAs
Stack: `zy_Cinematic_Shot_K2` (`1.1`) + `Afterlight_v1` (`1.0`) + `KGodRays` (`1.0`) + `Detailer-KREA2` (`1.4`) · Seed `42` · `1024×1024`
- **Base (`A`)**: Clean neutral golden-hour rooftop portrait with zero LoRA stylization (`229 ppm` speckle).
- **Naive (`B`)**: Deep-fried neon-beaded hair halo, fried glare spots on collar, shattered skyline (`8,528 ppm` speckle).
- **`UniversalLoRAHub` (`C`)**: Bold `Afterlight` + `zy_Cinematic_Shot_K2` teal-and-gold color grade, volumetric `KGodRays` rain streaks & city bokeh, natural skin & wet leather (`L1 vs Base = 0.196`, **`65.9%` shift!**) with **`-53.7%` less speckle (`8,528 → 3,948 ppm`)** and **`0.025%` shadow crush**!

![Real Krea 2 Turbo 3-Way Photoreal 4-LoRA](assets/real_krea2_ab/krea2_3way_test1.jpg)

### 2. Real Krea 2 Turbo (8-Step) — 4 Competing Art-Style LoRAs
Stack: `MoriiMee_Krea_epoch_10` (`1.1`) + `Krea2VividlySurreal` (`1.0`) + `vibrant_outline_krea2` (`1.0`) + `AfterveilWornMemory` (`0.9`) · Seed `1337` · `1024×1024`
- **Base (`A`)**: Soft wide-shot misty bamboo forest illustration.
- **Naive (`B`)**: Posterized red/cyan clash, **`10.13%` crushed black torso**, floating broken lantern artifacts, and `2,726 ppm` speckle.
- **`UniversalLoRAHub` (`C`)**: Full dramatic `MoriiMee` + `VividlySurreal` + `vibrant_outline` graphic ink-and-ember transformation (`L1 vs Base = 0.116`, **`82.3%` shift!**) with crisp armor, kimono folds, and single glowing lantern — **`-55.7%` less shadow crush (`10.13% → 4.49%`)** and **`-47.9%` less speckle (`2,726 → 1,421 ppm`)**!

![Real Krea 2 Turbo 3-Way Stylized 4-LoRA](assets/real_krea2_ab/krea2_3way_test2.jpg)

### 3. Real Krea 2 Turbo + Tier-0 4-Step Distillation LoRA (`krea2_turbo_4step_r64_comfyui`) + 3 Concept LoRAs
Stack: Tier-0 `krea2_turbo_4step_r64_comfyui` (`1.0`, **`LiveNullSpace=224` layers extracted live from `model.patches`!**) + `ultra_real_krea2_v2` (`1.0`) + `zy_Cinematic_Shot_K2` (`1.0`) + `Detailer-KREA2` (`1.4`) · **4 Steps** · Seed `77`
- **Base 4-Step Only (`A`)**: Bare neutral silver watch dial.
- **Naive (`B`)**: Over-crunched metallic edges, `7.11%` crushed shadows, distorted lug join.
- **`UniversalLoRAHub` (`C`)**: Vivid sapphire-blue skeleton dial, gleaming gold balance wheel, warm sunset rim lighting (`L1 vs Base = 0.114`, **`73.2%` shift!**) with shadow crush restored all the way back to Base (`7.11% → 4.47%`)!

![Real Krea 2 4-Step Turbo 3-Way Macro](assets/real_krea2_ab/krea2_3way_test3.jpg)

### 4. Real 33B MiniMax H3 `DWD_Ultraframe` (`3+1` Zero-VAE Video) — 3 Heavy Combat / Anime / VFX LoRAs
Stack: Tier-0 `DWD_Ultraframe` (`Exp1E sa6`, **`LiveNullSpace=150` layers extracted live from `model.patches`!**) + `[MOTION]` `DaSiWa-MMH3-Motion-Combat-Reasoning_r128` (`1.0`) + `[STYLE]` `H3_Ref2V_Anime_Slider_v1` (`1.0`) + `[VFX]` `CROWN_H3_VFX_Combat_Boost_V2_r64` (`1.25`) · `1088×1920`, `73f` (`24 fps`), Seed `42`
- **Base (`A`, left)**: Static behind-the-back wide camera (`motion_energy = 0.044`), distant small demon, slow basic stance.
- **Naive (`B`, middle)**: Huge `DaSiWa` + `CROWN` sakuga camera cut & action boost (`motion_energy = 0.086`), **BUT** cramped opening crop cutting off the blade/stance, dark smeared dash frames, and blurry red fire-smudge melting both fighters at the climax (`5.83%` shadow crush).
- **`UniversalLoRAHub` (`C`, right)**: Retains **`95.5%` of the FULL LoRA transformation (`L1 vs Base = 0.211` vs Naive `0.221`)** and **`92.6%` of Naive's dynamic action/cuts (`motion_energy = 0.079`, 1.80× Base!)** — full heroic low-angle opening stance with billowing haori & glowing katana, razor-sharp horizontal dash slash, massive sweeping cyan crescent arc, and legible fiery oni clash with **`-51.4%` less shadow crush (`5.83% → 2.83%`)**!
- Full 3-way 24 fps video: [`assets/real_minimax_h3_ab/h3_3way_base_naive_hub.mp4`](assets/real_minimax_h3_ab/h3_3way_base_naive_hub.mp4)

![Real MiniMax H3 DWD UltraFrame 3-Way Video Strip](assets/real_minimax_h3_ab/h3_3way_base_naive_hub_strip.jpg)

### 5. Real 33B MiniMax H3 Prompt-Adherence & Slight-Variation Suite (Heavy 4-LoRA Stack + Plato's Key Sidecar)
Stack: `DaSiWa-MMH3-Motion-Combat-Reasoning_r128` (`1.00`) + `camera_motion_h3_lora_v1_3000_pruned` (`0.85`) + `H3_Ref2V_Anime_Slider_v1` (`1.00`) + `CROWN_H3_VFX_Combat_Boost_V2_r64` (`1.25`) + auto-discovered **157 MiB Plato's Key Bridge Sidecar** (`Base BF16 → Singularity INT8 + Exp1E sa6`, 208 layers built in `27.4s`) · `864×1536`, `73f` (`24 fps`), Seed `42`.

Tests whether stacking 4 heavy LoRAs causes Naive **prompt hijack / mode collapse** across 3 subtle prompt variations:

| Prompt Variation | `Base` Prompt Adherence | `Naive 4-LoRA` Failure Mode | **`UniversalLoRAHub + Sidecar`** |
| :--- | :--- | :--- | :--- |
| **V1 — Cyan Katana & Nocturnal Shrine**<br>[3-Way Video](assets/real_minimax_h3_adherence/h3_adherence_v1_cyan_shrine.mp4) · [Sidecar A/B](assets/real_minimax_h3_adherence/h3_v1_base_sf_sidecar.mp4) | Static rear wide shot | `0:01` turns into Vaseline blur; `0:02` oni collapses into muddy brown silhouette (`5.93%` shadow crush) | **`102.1%` full LoRA shift**, razor-sharp dash & fiery oni anatomy, **`-35%` shadow crush (`3.86%`)**; Sidecar alone cuts crush **`-36.8%`** vs Source-Free (`6.10% → 3.86%`)! |
| **V2 — Subtle Swap: Twin Gold Daggers + Snowy White Bamboo (NO Fire)**<br>[3-Way Video](assets/real_minimax_h3_adherence/h3_adherence_v2_gold_snow_standoff.mp4) | Clean snow (`19.6%`), static pose | Melts face into grey smudge (`0:00`), smears slide (`0:01`), crushes white snow down to `8.98%` (`-54%`) | **`107.5%` full kinetic LoRA shift**, razor-sharp face & twin curved gold daggers (`3.75×` gold cue), **`+41%` brighter white snow (`12.70%`)**, **`-65%` shadow crush**, zero fireball hijack! |
| **V3 — Subtle Swap: Emerald Naginata + Sunlit Golden-Hour Temple + 180° Crane Orbit vs Ice Golem**<br>[3-Way Video](assets/real_minimax_h3_adherence/h3_adherence_v3_emerald_daylight_orbit.mp4) | Warm daylight (`luma=0.620`), static overhead | Faceless blur at `0:00`, flattens golden hour into dull grey (`luma=0.464`), ice golem becomes dull grey stone | **`87.8%` full LoRA shift**, crisp anime face & soaring polearm spin, **richest emerald VFX (`7.11%`)**, true warm golden daylight (`luma=0.504`), gleaming crystalline blue ice golem, **`0.001%` shadow crush**! |

- **100% Source-Free (Zero Sidecar) vs Optional Sidecar (`4-Way Videos`)**:
  - [V1 4-Way](assets/real_minimax_h3_adherence/h3_4way_v1_cyan_shrine.mp4) · [V2 4-Way](assets/real_minimax_h3_adherence/h3_4way_v2_gold_snow_standoff.mp4) · [V3 4-Way](assets/real_minimax_h3_adherence/h3_4way_v3_emerald_daylight_orbit.mp4)
  - **`UniversalLoRAHub` Source-Free (NO sidecar!)** actually achieved the **highest cross-variation prompt sensitivity of all LoRA stacks (`0.3421` vs Naive `0.3180`, Sidecar `0.3332`)** in just **`40.0s`** warm, keeping crisp twin gold daggers + black iron club in V2 (`+50%` brighter clean snow, `-28.5%` less unwanted cyan bleed) and the gleaming frost-blue ice golem + translucent shield in V3 (`7.79%` emerald VFX, `0.000%` shadow crush)! Adding the optional Plato's Key Sidecar further cuts deep nocturnal shadow crush (`-37%` to `-63%`).
- **Zero-VRAM Streaming Speedup on 33B MiniMax H3**: Cross-role single-launch fusion + token-chunked Stage-4 hooks slashed Stage-1 sampling **`2.81×` faster** (`45.0s → 16.0s`, Step 1 `33.5s → 9.2s`) with zero DynamicVRAM OOM or block thrashing!

![MiniMax H3 V1-V3 Prompt Adherence Strips](assets/real_minimax_h3_adherence/h3_adherence_v3_emerald_daylight_orbit_strip.jpg)

### 6. Real Krea 2 Image Prompt-Variation Suite (100% Source-Free — Anti-Mode-Collapse Proof)
Tested **5 prompt variations** (3 Photoreal + 2 Stylized, identical seed per group, **zero sidecar**) under heavy 4-LoRA stacks to expose **Naive LoRA Mode Collapse**:
- **Photoreal 4-LoRA (`P1 Golden Rain` ↔ `P2 Cold Blue Snow + Red Coat` ↔ `P3 Bright Midday Greenhouse + White Dress`)**:
  - **Naive (`B`)** collapses cross-prompt sensitivity by **`-54%`** (`0.3205 → 0.1483`) — forcing **all 3 completely different prompts** into the exact same fried dark-teal side-profile pose with a glaring top-right orb (`8,210–9,436 ppm` speckle) and turning a crisp white linen dress into dark teal!
  - **`UniversalLoRAHub` Source-Free (`C`)** delivers **`+81.5%` higher cross-prompt sensitivity than Naive (`0.2691`)**, honoring cold blue snow + crimson wool coat in `P2` (`-54.5%` speckle, `0.0%` crush) and bright sunlit white linen + emerald ferns in `P3` (`86.3%` LoRA shift, `0.0%` crush)!
  - Strips: [P1 Golden Rain](assets/real_krea2_prompt_variations/krea2_pv_p1_golden_rain_leather.jpg) · [P2 Blue Snow Red Coat](assets/real_krea2_prompt_variations/krea2_pv_p2_blue_snow_redcoat.jpg) · [P3 Midday Greenhouse White](assets/real_krea2_prompt_variations/krea2_pv_p3_midday_greenhouse_white.jpg)
- **Stylized 4-LoRA (`S1 Dark Twilight Lantern` ↔ `S2 Bright Snowy Dawn Bridge, Silver-White Armor`)**:
  - **Naive (`B`)** collapses sensitivity by **`-59%`** (`0.5428 → 0.2228`), hijacking `S2`'s serene white snowy dawn into a dark red-eyed gothic figure with **`8.52%` pure-black crush**!
  - **`UniversalLoRAHub` Source-Free (`C`)** boosts cross-prompt sensitivity **`+42.7%`** (`0.3180`), keeping `S2`'s luminous pastel dawn, silver-white armor, and flowing white cape with **`-99.3%` less shadow crush (`8.52% → 0.06%`)** and full graphic ink style!
  - Strips: [S1 Twilight Lantern](assets/real_krea2_prompt_variations/krea2_pv_s1_twilight_lantern_bamboo.jpg) · [S2 Snowy Dawn Bridge](assets/real_krea2_prompt_variations/krea2_pv_s2_snowy_dawn_ice_bridge.jpg)

![Krea 2 Prompt Adherence Anti-Mode-Collapse Proof (P2 Blue Snow)](assets/real_krea2_prompt_variations/krea2_pv_p2_blue_snow_redcoat.jpg)
![Krea 2 Prompt Adherence Anti-Mode-Collapse Proof (S2 Snowy Dawn)](assets/real_krea2_prompt_variations/krea2_pv_s2_snowy_dawn_ice_bridge.jpg)

### 7. Real Kroma v0.3.1 Turbo OPD (`26.3 GB` BF16) — 6-Variation Suite (100% Source-Free)
- **Zero OOM** on a `26.3 GB` BF16 model (`2.66s` warm load time — `5.1×` faster than cold via `model_fingerprint` profile cache!).
- **Photoreal Trio (`P1↔P2↔P3`)**: Even on Kroma BF16, Naive collapses cross-prompt sensitivity `-38.3%` (`0.2745 → 0.1695`, repeating the same fried side-profile bun + sun orb across golden rain, cold blue snow, and midday greenhouse!). **`UniversalLoRAHub` restores `92.5%` of Base's prompt sensitivity (`0.2538`, `+49.7%` vs Naive!)** with `-22%` to `-38%` less speckle!
- **Stylized `S2` (`NO orange fire`)**: Naive sneaks glowing orange lanterns & dark buildings into the snowy dawn bridge; **`UniversalLoRAHub`** obeys `100%` (zero orange lanterns, `0.000%` shadow crush, full graphic ink style!).
- **Widescreen `1344×768` Cinema Stack (`C1 Nordic Fjord Citadel`)**: **`87.8%` full 4-LoRA worldbuilding transformation** while cutting Naive's `30,504 ppm` over-sharpened HDR crunch down **`-26.8%` (`22,338 ppm`)**!
- Strips: [P1](assets/real_kroma_ab/kroma_3way_p1_golden_rain_leather.jpg) · [P2](assets/real_kroma_ab/kroma_3way_p2_blue_snow_redcoat.jpg) · [P3](assets/real_kroma_ab/kroma_3way_p3_midday_greenhouse_white.jpg) · [S1](assets/real_kroma_ab/kroma_3way_s1_twilight_lantern_bamboo.jpg) · [S2](assets/real_kroma_ab/kroma_3way_s2_snowy_dawn_ice_bridge.jpg) · [C1 Widescreen](assets/real_kroma_ab/kroma_3way_c1_widescreen_fjord_citadel.jpg)

![Kroma v0.3.1 BF16 Widescreen 4-LoRA Cinema Landscape](assets/real_kroma_ab/kroma_3way_c1_widescreen_fjord_citadel.jpg)

---

## Controlled 5-Scenario Quantitative A/B Benchmark

![Controlled A/B Benchmark Overview](assets/ab_benchmark_overview.png)

### Live Stage-Aware Scheduling & In-ComfyUI A/B Visual Comparator

![Live sample_sigmas Adaptation and A/B Visual Compare](assets/ab_schedule_and_visual_demo.png)

Reproduce the full controlled benchmark report ([benchmarks/ab_report.md](benchmarks/ab_report.md)) and charts anytime:
```bash
python scripts/run_ab_benchmark.py
```

---

## Core Design Principle: Creator Control First (Zero Silent Nanny Clamping)

- **Unrestricted Strength Sliders (`-4.0` to `+4.0`)**: Never silently flattens a `3.0` stylized push (or `-2.5` detailer slider) back to `1.0`.
- **Norm-Preserving Directional De-Collision**: Null-space projection and mutual orthogonalization **rotate** LoRA energy out of distillation/stack collisions (preserving original Frobenius energy instead of dimming LoRAs down toward Base!).
- **Pythagorean Orthogonal-Sum Budget**: Multi-LoRA spectral budgeting caps combined energy at `spectral_cap × sqrt(sum_i s_i^2)` (`1.05×` in `balanced`), preserving `100%` of independent LoRA amplitude while trimming ONLY constructive-collision excess!
- **Deadzone Overshoot-Only Runtime Guards**: Both Parallel-Trajectory Rejection (`deadzone = 0.25`) and Soft-Knee Channel-RMS Clamp (`2.20 × rms_y`, knee at `0.70 × limit`) are `100.0%` linear identity for normal LoRA activations, catching **only** runaway feedback loops and outlier-channel blowouts!
- **Direct `0.0` OFF Knobs**: Every guard (`nullspace_lambda`, `spectral_cap`, `mutual_ortho_strength`, `trajectory_rejection`, `channel_rms_clamp`) supports `-1.0` (preset default) or `0.0` (completely OFF).
- **Explicit Presets**: `balanced` (vivid LoRA fidelity + clean stability), `strict_safe` (heavy 6–12+ stacks), and `unleashed` (disables energy clamps & `auto_strength` while preserving Tier-0 Turbo ordering + optional dynamic scheduling).

---

## Nodes Included (5 Nodes)

1. **`UniversalLoRAHub`** — All-in-one labeled 9-slot stack node (`⚡ Turbo/Distill`, `🎬 Motion 1–2`, `🎨 Style 1–3`, `✨ VFX/Detail 1–2`, `🔀 Mixed 1`), CLIP pass-through, silent Ridge sidecar discovery, and 1-click `.safetensors` adapted LoRA export.
2. **`UniversalLoRAFilter`** — Companion inline chain filter node: drop right after **any** existing chain of stock `Load LoRA` / `DWDUltraFrameLoader` nodes with zero workflow rewiring.
3. **`UniversalLoRAStackBuilder`** — Chainable 4-slot expansion bus for **10–16+ LoRA stacks** feeding into `UniversalLoRAHub.extra_lora_stack`.
4. **`UniversalLoRAScheduleOverride`** — Manual per-role Step 1 / Mid / Final curve customizer or flat `1.0` lock.
5. **`UniversalLoRAABCompare`** — In-ComfyUI Side-by-Side A/B visual comparator with `4×` diff/burnout heatmap and quantitative metrics (Highlight Burnout %, Shadow Crush %, Median-Residual Impulse Speckle PPM, Laplacian Sharpness, Temporal L1 Jump).

---

## Run Real Production A/B Comparisons on Your Live ComfyUI Server

```bash
# Auto-splices UniversalLoRAFilter into any existing ComfyUI API workflow JSON and runs identical-seed A/B!
python scripts/run_comfyui_ab_harness.py \
    --server http://127.0.0.1:8188 \
    --workflow-naive my_lora_chain_api.json \
    --auto-inject-filter \
    --preset balanced \
    --seeds 42 1337 \
    --out-dir ab_results/
```

---

## Optional Ridge Sidecar Builder & Tier-2 Motion Polish CLI

```bash
# Build a Sink-Filtered Closed-Form Ridge + SVD Sidecar (place in ComfyUI/models/lora_bridges/ for silent lookup)
python scripts/build_lora_bridge_sidecar.py \
    --base /path/to/base_model.safetensors \
    --turbo /path/to/distilled_model.safetensors \
    --out ComfyUI/models/lora_bridges/minimax_h3_lora_bridge.safetensors \
    --rank 16 [--calib-acts /path/to/calib_acts_dir] [--neighbor-routing]

# Tier-2 trajectory polish for extreme multi-step motion LoRAs
python scripts/turbo_polish_motion_lora.py \
    --lora /path/to/extreme_motion.safetensors \
    --out /path/to/extreme_motion_turbo_polished.safetensors \
    --sidecar ComfyUI/models/lora_bridges/minimax_h3_lora_bridge.safetensors \
    --steps 80
```

---

## Installation & Tests

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Relic-Studios/ComfyUI-Universal-LoRA-Hub.git
```

Run the full 42-test CPU & CUDA GPU verification suite:
```bash
pytest -v
```

## License

GNU AGPL-3.0-or-later
