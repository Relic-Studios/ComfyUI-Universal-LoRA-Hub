# Real 33B MiniMax H3 + **DWD UltraFrame** (`3+1` Zero-VAE) Video Showcase

> **Engine Used for Every Video Below**: **33B MiniMax H3 + `DWD UltraFrame` (`3+1` Zero-VAE, `Exp1E sa6`, `24 fps`, `73f`)** running live on an RTX 5090 with **identical prompts, seeds, models, and LoRA strengths**.  
> `UniversalLoRAHub` automatically detects upstream **DWD UltraFrame** patches in `model.patches` as **Tier 0**, extracts their exact distillation subspaces live (zero second model!), and schedules every concept LoRA cleanly across Stage 1 (`3` steps) and the Stage-2 DWD Zero-VAE pixel-refine step (`+1`).

Inline animated previews auto-play directly below; click the **Full 24 fps MP4** link under any showcase to download/watch full-resolution video with audio!

---

## Part 1 — DWD UltraFrame (`3+1`) Multi-Environment & Multi-LoRA Stack Showcases (100% Source-Free!)

### 1. Live-Action Hong Kong Wushu Rooftop Duel (4 Stacked Motion & Camera LoRAs)
Stack: `wushu_h3_r2v_v7_2000` (`1.0`) + `DaSiWa-MMH3-Motion-Combat-Reasoning_r128` (`0.9`) + `camera_motion_h3_lora_v1_3000` (`0.85`) + `H3_Dutch_Angle_Slider_v1` (`0.85`) · `864×1536`, `73f`, Seed `101` · Render time: **`43.0s`**
- **Base (`A`)**: Flat static camera; wooden bo staff bends into blur.
- **Naive 4-LoRA (`B`)**: Extreme `45°` Dutch-angle tilt chops off the opponent's head, makes the **wooden bo staff vanish completely**, and drops the opponent off-frame at the climax.
- **`UniversalLoRAHub` Source-Free (`C`)**: Clean Hong Kong cinema framing keeping **both fighters and the solid wooden bo staff legible from Frame 1 to Frame 73** with a motivated dynamic Dutch tilt (`78.8%` full LoRA shift).
- **Full 24 fps MP4 with audio**: [`h3_mega_m1_wushu_rooftop_duel.mp4`](../assets/real_minimax_h3_showcases/h3_mega_m1_wushu_rooftop_duel.mp4)

![MiniMax H3 Wushu Rooftop Duel 3-Way](../assets/real_minimax_h3_showcases/h3_mega_m1_wushu_rooftop_duel.gif)

---

### 2. Sci-Fi Mech Hangar — Continuous 360° Orbital Reveal (4 Camera / Speed / VFX LoRAs)
Stack: `minimax_h3_orb360_step1500` (`1.0`) + `camera_motion_h3_lora_v1_3000` (`0.85`) + `H3_speed_slider_1.1` (`0.9`) + `CROWN_H3_VFX_Combat_Boost_V2_r64` (`1.05`) · `864×1536`, `73f`, Seed `202` · Render time: **`62.2s`**
- **Base (`A`)**: Partial front/side move (`motion = 0.028`) — fails to execute a full 360° orbital sweep.
- **Naive 4-LoRA (`B`)**: Full 360° orbit (`motion = 0.051`), but smears the chest vents into blown-out white haze across the torso (`1,092 ppm` speckle).
- **`UniversalLoRAHub` Source-Free (`C`)**: **Full `93.2%` 360-degree orbital IMAX reveal (`1.81×` Base motion)** sweeping smoothly past both orange-suited technicians on the catwalk → blazing rear plasma thrusters → crisp heroic front silhouette with **clean glowing optical core & shoulder jets (`-28.8%` less speckle: `778 ppm`)**.
- **Full 24 fps MP4 with audio**: [`h3_mega_m2_orb360_mech_hangar.mp4`](../assets/real_minimax_h3_showcases/h3_mega_m2_orb360_mech_hangar.mp4)

![MiniMax H3 360 Orbital Mech Hangar 3-Way](../assets/real_minimax_h3_showcases/h3_mega_m2_orb360_mech_hangar.gif)

---

### 3. Neon Street Arcade Fighter Combo — KOF Pro + DaSiWa + Anime + CROWN
Stack: `kinetix_combat_bridge_kof_pro_v2.1` (`1.05`) + `DaSiWa-MMH3-Motion-Combat-Reasoning_r128` (`0.95`) + `H3_Ref2V_Anime_Slider_v1` (`1.0`) + `CROWN_H3_VFX_Combat_Boost_V2_r64` (`1.2`) · `864×1536`, `73f`, Seed `303` · Render time: **`39.0s`**
- **Base (`A`)**: Static wide shot (`motion = 0.037`) with no dynamic opening close-up cut.
- **Naive 4-LoRA (`B`)**: Loses the **glowing electric-violet fist lightning** in the opening close-up (`0:00`) and crops the rival fighter's face off-screen at the climax (`0:02`).
- **`UniversalLoRAHub` Source-Free (`C`)**: **`103.1%` full 4-LoRA sakuga transformation (`2.25×` Base motion)** — razor-sharp Studio-Trigger close-up with **crackling electric-violet arcs around both taped fists (`0:00`)**, snappy glowing dash-punch against the rival's guard (`0:01`), and an explosive leaping uppercut (`0:02`)!
- **Full 24 fps MP4 with audio**: [`h3_mega_m3_kof_arcade_combo.mp4`](../assets/real_minimax_h3_showcases/h3_mega_m3_kof_arcade_combo.mp4)

![MiniMax H3 KOF Pro Arcade Combo 3-Way](../assets/real_minimax_h3_showcases/h3_mega_m3_kof_arcade_combo.gif)

---

## Part 2 — DWD UltraFrame (`3+1`) 4-Way Prompt-Adherence & Source-Free vs. Plato's Key Sidecar Suite

Heavy 4-LoRA stack (`DaSiWa 1.0` + `camera_motion 0.85` + `H3_Ref2V_Anime_Slider 1.0` + `CROWN 1.25`) tested across **3 targeted prompt variations** (same Seed `42`, `864×1536`, `73f`):
- **Panel A**: `BASE (0 LoRAs)` — ground-truth prompt adherence
- **Panel B**: `NAIVE 4-LoRA` — stock additive chain
- **Panel C**: `HUB SOURCE-FREE` — **zero sidecar, zero second model** (`40.0s` warm!)
- **Panel D**: `HUB + SIDECAR` — optional silent 157 MiB Plato's Key Bridge Sidecar (`Base BF16 → Singularity INT8 + Exp1E sa6`)

| Metric | `BASE` | `NAIVE 4-LoRA` | **`HUB SOURCE-FREE`** | `HUB + SIDECAR` |
| :--- | :---: | :---: | :---: | :---: |
| **Cross-Variation Prompt Sensitivity (`V1↔V2↔V3`)** | `0.3863` | `0.3180` *(collapse)* | **`0.3421` *(best LoRA stack!)*** | `0.3332` |
| **V1 — Cyan Shrine** (`shift / crush`) | `0% / 7.07%` | `100% / 5.93%` *(blur `0:01`)* | **`99.5%` / `5.97%` *(sharp!)*** | **`102.1%` / `3.86%` *(-35%)*** |
| **V2 — Gold Daggers + Snow** (`snow / cyan bleed`) | `19.6% / 3.53%` | `8.98% / 8.29%` *(muddy)* | **`13.46%` (+50%) / `5.93%` (-29%)** | **`12.70%` / `0.26%` crush (-65%)** |
| **V3 — Emerald Daylight Orbit** (`luma / emerald / crush`) | `0.620 / 5.08% / 0%` | `0.464 / 5.41% / 0.19%` | **`0.520` / `7.79%` / `0.000%`** | **`0.504` / `7.11%` / `0.001%`** |

### V1 — Cyan Katana & Nocturnal Rain Shrine Clash (4-Way)
- Naive (`B`) turns `0:01` into Vaseline blur and collapses the oni into muddy brown smoke at `0:02`. Both **Source-Free (`C`)** and **Sidecar (`D`)** keep razor-sharp dash linework and a blazing detailed crimson oni; Sidecar cuts dark-scene shadow crush an extra `-36.8%` (`6.10% → 3.86%`).
- Full MP4s: [`h3_4way_v1_cyan_shrine.mp4`](../assets/real_minimax_h3_adherence/h3_4way_v1_cyan_shrine.mp4) · [`h3_adherence_v1_cyan_shrine.mp4`](../assets/real_minimax_h3_adherence/h3_adherence_v1_cyan_shrine.mp4) · [`h3_v1_base_sf_sidecar.mp4`](../assets/real_minimax_h3_adherence/h3_v1_base_sf_sidecar.mp4)

![MiniMax H3 V1 4-Way Cyan Shrine](../assets/real_minimax_h3_adherence/h3_4way_v1_cyan_shrine.gif)

---

### V2 — Subtle Prompt Swap: Twin Gold Daggers + Snowy White Bamboo (`NO Fire Explosion`)
- Naive (`B`) melts the character's face into a grey smudge (`0:00`), smears the iron club into red mush (`0:01`), and crushes white snow down `-54%` (`19.6% → 8.98%`).
- **Hub Source-Free (`C`)** keeps **both gleaming gold daggers**, the **clear black iron kanabo club**, **`+50%` brighter clean white snow (`13.46%`)**, and **`-28.5%` less unwanted cyan bleed** with zero fireball hijack!
- Full MP4s: [`h3_4way_v2_gold_snow_standoff.mp4`](../assets/real_minimax_h3_adherence/h3_4way_v2_gold_snow_standoff.mp4) · [`h3_adherence_v2_gold_snow_standoff.mp4`](../assets/real_minimax_h3_adherence/h3_adherence_v2_gold_snow_standoff.mp4)

![MiniMax H3 V2 4-Way Gold Snow Standoff](../assets/real_minimax_h3_adherence/h3_4way_v2_gold_snow_standoff.gif)

---

### V3 — Subtle Prompt Swap: Emerald Naginata + Sunlit Golden-Hour Temple + 180° Crane Orbit vs. Ice Golem
- Naive (`B`) blurs out the face at `0:00`, flattens warm golden-hour sunlight into grey (`luma=0.464`), and turns the crystalline ice golem into dull grey stone.
- **Hub Source-Free (`C`)** preserves **warm golden daylight (`luma=0.520`)**, **richest emerald wind ribbons (`7.79%`, `+44%` vs Naive)**, **`0.000%` shadow crush**, and a **gleaming translucent frost-blue ice golem raising its crystal shield**!
- Full MP4s: [`h3_4way_v3_emerald_daylight_orbit.mp4`](../assets/real_minimax_h3_adherence/h3_4way_v3_emerald_daylight_orbit.mp4) · [`h3_adherence_v3_emerald_daylight_orbit.mp4`](../assets/real_minimax_h3_adherence/h3_adherence_v3_emerald_daylight_orbit.mp4)

![MiniMax H3 V3 4-Way Emerald Daylight Orbit](../assets/real_minimax_h3_adherence/h3_4way_v3_emerald_daylight_orbit.gif)

---

## Part 3 — DWD UltraFrame (`3+1`) High-Res (`1088×1920`) 3-LoRA Shrine Sword Clash
Stack: `DaSiWa 1.0` + `H3_Ref2V_Anime_Slider 1.0` + `CROWN 1.25` · `1088×1920`, `73f`, Seed `42`
- **`95.5%` full LoRA shift (`L1 vs Base = 0.211` vs Naive `0.221`)**, **`1.80×` Base motion energy**, **`-51.4%` less shadow crush (`5.83% → 2.83%`)** vs Naive's cramped opening crop and melted red-smudge finale.
- Full MP4: [`h3_3way_base_naive_hub.mp4`](../assets/real_minimax_h3_ab/h3_3way_base_naive_hub.mp4)

![MiniMax H3 1088x1920 3-Way Shrine Clash](../assets/real_minimax_h3_ab/h3_3way_base_naive_hub.gif)

---

## Performance on 33B MiniMax H3 + DWD UltraFrame (`3+1`, RTX 5090 DynamicVRAM)

| Pipeline Stage | Before Zero-Thrash Fusion | After Cross-Role Fusion + Zero-VRAM Streaming | Speedup |
| :--- | :---: | :---: | :---: |
| Stage-1 Step 1 (`864×1536, 73f`, 4 LoRAs) | `33.5 s/it` | **`9.2 s/it`** | **`3.63×` faster** |
| Stage-1 Steps 2–3 | `15.0 s/it` | **`5.6 s/it`** | **`2.66×` faster** |
| Stage-1 Total (3 steps) | `45.0 s` | **`16.0 s`** | **`2.81×` faster** |
| End-to-End Warm Source-Free Render | `87.1 s` | **`39.0 – 40.1 s`** | **`2.18×` faster** *(0 OOM!)* |
