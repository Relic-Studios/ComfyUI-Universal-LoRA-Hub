# Real Image Comparison Gallery (Kroma v0.3.1 BF16 & Krea 2 Turbo)

Every comparison below was rendered on a live ComfyUI RTX 5090 instance with **identical models, prompts, seeds, steps, and LoRA strengths — 100% Source-Free (zero sidecar, zero second model!)**.

- **Panel A (`BASE`)**: Bare base model with **0 concept LoRAs** (proves how much real LoRA shift actually transfers).
- **Panel B (`NAIVE STACK`)**: Stock chained `Load LoRA` nodes (shows where multi-LoRA stacking deep-fries, crushes shadows, over-crunches HDR, or collapses prompts into one generic template).
- **Panel C (`HUB SOURCE-FREE`)**: `UniversalLoRAHub` (`balanced`) — preserves **65%–115% full LoRA transformation** while stripping out Naive's artifacts and restoring prompt adherence!

---

## Part 1 — Kroma v0.3.1 Turbo OPD (`26.3 GB` BF16) Multi-Environment & Multi-Stack Gallery

### 1. Anamorphic Widescreen Cinema Landscape (`1344×768`) — Nordic Fjord Citadel
Stack: `cinematic_movie_still_krea2` (`0.95`) + `Fantastic_Landscapes_Krea` (`0.90`) + `zy_BackgroundDetail_K2` (`0.85`) + `Krea2Sh4rpD3tails` (`0.85`) · Seed `2026`
- **Naive (`B`)**: Extreme HDR rock over-sharpening (`30,504 ppm` speckle), flat overcast lid, turns explorer into tiny helmeted peasant.
- **`UniversalLoRAHub` (`C`)**: Monumental multi-waterfall basalt citadel with glowing silver-blue morning mist and cloaked explorer — **`87.8%` full 4-LoRA shift** with **`-26.8%` less sharpening crunch (`22,338 ppm`)** and `0.004%` shadow crush.

![Kroma Widescreen Nordic Fjord Citadel](../assets/real_kroma_ab/kroma_3way_c1_widescreen_fjord_citadel.jpg)

---

### 2. Sahara Sandstone Ruins & Sandstorm (`1344×768`)
Stack: `Fantastic_Landscapes_Krea` (`1.0`) + `KGodRays` (`1.0`) + `zy_BackgroundDetail_K2` (`0.9`) + `cinematic_movie_still_krea2` (`0.95`) · Seed `404`
- **Naive (`B`)**: Crunchy fried sand/rock noise (`24,002 ppm` speckle).
- **`UniversalLoRAHub` (`C`)**: Clean 70mm desert cinema monoliths, volumetric sunbeams, and caravan trail — **`-66.9%` less speckle (`24,002 → 7,937 ppm`)**, `74.7%` shift, `0.00%` shadow crush!

![Kroma Sahara Sandstorm Ruins](../assets/real_kroma_gallery/kroma_gal_g4_sahara_sandstorm_ruins.jpg)

---

### 3. Neon Cyberpunk Rain Alley (Dutch Angle + Afterlight + Cinematic + SharpDetails)
Stack: `DutchAngle_Krea2_v1` (`0.95`) + `Afterlight_v1` (`1.0`) + `zy_Cinematic_Shot_K2` (`1.0`) + `Krea2Sh4rpD3tails` (`0.95`) · Seed `101`
- **Naive (`B`)**: Blown-out white center glare orb and fried rain streaks (`16,673 ppm` speckle, `0.51%` crush).
- **`UniversalLoRAHub` (`C`)**: Crisp Dutch-angle neon Shinjuku alley, glowing holographic amber umbrella, readable kanji & wet puddles — **`-37.3%` less speckle (`10,449 ppm`)** and **`-58.3%` less shadow crush (`0.21%`)**!

![Kroma Cyberpunk Neon Alley](../assets/real_kroma_gallery/kroma_gal_g1_cyberpunk_neon_alley.jpg)

---

### 4. Practical Creature Workshop — 1980s Swamp Guardian
Stack: `practical_creature_workshop_v1` (`1.15`) + `cinematic_movie_still_krea2` (`0.95`) + `zy_BackgroundDetail_K2` (`0.85`) + `Detailer-KREA2` (`1.25`) · Seed `202`
- **`UniversalLoRAHub` (`C`)**: Full **`114.6%`** tactile Stan Winston practical-creature transformation, wet silicone textures, glowing warm lantern rim light, and **`0.00%` shadow crush** (vs Naive `0.34%`).

![Kroma Practical Creature Workshop](../assets/real_kroma_gallery/kroma_gal_g2_practical_creature.jpg)

---

### 5. 1990s Dark Fantasy Anime Cathedral (4 Competing Anime / Ink LoRAs)
Stack: `dark_Fantasy_90_s_anime_style` (`1.1`) + `MoriiMee_Krea` (`0.95`) + `vibrant_outline_krea2` (`0.95`) + `AfterveilWornMemory` (`0.9`) · Seed `303`
- **`UniversalLoRAHub` (`C`)**: Full **`80.3%`** hand-inked dark fantasy anime transformation with soaring gothic cathedral arches, flowing crimson cloak, **`-83.3%` less shadow crush (`0.013%`)**, and **`-14.9%` less speckle**.

![Kroma 90s Dark Fantasy Anime](../assets/real_kroma_gallery/kroma_gal_g3_dark_fantasy_90s_anime.jpg)

---

### 6. Deep Underwater Bioluminescent Coral Trench (`1344×768`)
Stack: `Afterlight_v1` (`1.0`) + `KGodRays` (`1.0`) + `Fantastic_Landscapes_Krea` (`0.9`) + `Krea2Sh4rpD3tails` (`0.9`) · Seed `505`
- **Naive (`B`)**: Blows out the ocean surface into harsh white polka-dot glare (`14,865 ppm`).
- **`UniversalLoRAHub` (`C`)**: Smooth turquoise volumetric water shafts, both sunken statues preserved, glowing cyan jellyfish, **`-14.1%` less speckle**, `0.00%` shadow crush.

![Kroma Underwater Bioluminescent Trench](../assets/real_kroma_gallery/kroma_gal_g5_underwater_bioluminescent.jpg)

---

### 7. Hand-Drawn Colored Pencil Architectural Illustration — Venice Canal
Stack: `HyperDetailedColoredPencilKrea2` (`1.15`) + `vibrant_outline_krea2` (`0.9`) + `AfterveilWornMemory` (`0.85`) · Seed `606`
- **`UniversalLoRAHub` (`C`)**: Rich colored-pencil crosshatching on cold-press paper with terracotta palazzos and gondolas — **`78.3%` full style transfer** with **`-22.9%` less harsh over-sharpening (`34,964 → 26,964 ppm`)** and `0.00%` crush.

![Kroma Colored Pencil Venice](../assets/real_kroma_gallery/kroma_gal_g6_colored_pencil_venice.jpg)

---

### 8. Studio Macro Editorial Portrait — Skin Texture & Anti-Crunch Proof
Stack: `ultra_real_krea2_v2` (`1.0`) + `zy_Cinematic_Shot_K2` (`0.95`) + `rdbt_krea2_v1_e10` (`0.95`) + `Detailer-KREA2` (`1.35`) · Seed `707`
- **Naive (`B`)**: Over-sharpened gritty forehead noise (`9,555 ppm`).
- **`UniversalLoRAHub` (`C`)**: Natural medium-format skin pores, crisp salt-and-pepper beard, warm wool knit, and soft north-window light — **`85.7%` LoRA shift** with **`-28.3%` less speckle (`6,847 ppm`)**.

![Kroma Editorial Macro Portrait](../assets/real_kroma_gallery/kroma_gal_g7_editorial_macro_portrait.jpg)

---

## Part 2 — Feature Proofs (Creator Control & Zero-Rewire Inline Filter)

### 9. Creator Control First — `strict_safe` vs. `balanced` vs. `unleashed @ 2.5×` (Zero Nanny Clamping!)
Stack: `MoriiMee_Krea` + `Krea2VividlySurreal` · Seed `808`
- Proves visually that pushing sliders to `2.5×` in `unleashed` hits **`1.82×` harder** (`dBase = 0.159` vs `0.087` at `1.0×`) instead of being silently flattened back to `1.0`!

![Creator Control Presets 4-Panel Proof](../assets/real_kroma_gallery/kroma_feat_creator_control_presets.jpg)

---

### 10. `UniversalLoRAFilter` — Zero-Rewire Drop-In Parity
Dropped directly after 4 stock `LoraLoaderModelOnly` nodes on the Cyberpunk Neon Alley stack — cuts Naive's blown-out starburst glare **`-24.9%` (`16,673 → 12,520 ppm`)** with **zero workflow rewiring**!

![UniversalLoRAFilter Zero-Rewire Proof](../assets/real_kroma_gallery/kroma_feat_inline_filter.jpg)

---

## Part 3 — Prompt-Adherence & Anti-Mode-Collapse Suite (Kroma BF16 & Krea 2 FP8)

When stacking 4 heavy LoRAs (`zy_Cinematic_Shot_K2 1.1` + `Afterlight 1.0` + `KGodRays 1.0` + `Detailer-KREA2 1.4`) across **3 totally different prompts** at the same seed (`42`), **Naive stacking collapses all 3 prompts into the exact same fried side-profile bun + glaring sun orb** (`-54%` sensitivity on Krea 2, `-38%` on Kroma). **`UniversalLoRAHub` restores `+49.7%` to `+81.5%` higher cross-prompt adherence!**

### Krea 2 Turbo FP8 — Photoreal Prompt Trio (`P1` ↔ `P2` ↔ `P3`)
| Variation | Naive Failure | Hub Source-Free Win |
| :--- | :--- | :--- |
| **P1 — Golden Rain Rooftop (Leather)** | Deep-fried side profile (`8,210 ppm`) | Clean teal-gold rainstorm (`-52%` speckle) |
| **P2 — Cold Blue Winter Snow + Red Coat (`NO sunbeams`)** | **Hijacked**: repeats P1's exact bun + glaring orange orb (`8,952 ppm`) | **True cold blue winter Tokyo rooftop**, crimson coat + cream scarf (`-54.5%` speckle, `0.0%` crush) |
| **P3 — Sunlit Midday Greenhouse + White Linen Dress** | **Hijacked**: *again* same dark side profile, turns white dress dark teal (`9,436 ppm`) | **Bright sunlit botanical conservatory**, crisp **white linen dress**, emerald ferns (`86.3%` shift, `0.0%` crush) |

![Krea 2 P1 Golden Rain](../assets/real_krea2_prompt_variations/krea2_pv_p1_golden_rain_leather.jpg)
![Krea 2 P2 Blue Snow Red Coat](../assets/real_krea2_prompt_variations/krea2_pv_p2_blue_snow_redcoat.jpg)
![Krea 2 P3 Midday Greenhouse White](../assets/real_krea2_prompt_variations/krea2_pv_p3_midday_greenhouse_white.jpg)

### Krea 2 Turbo FP8 — Stylized Prompt Duo (`S1` ↔ `S2`, `+42.7%` Sensitivity)
- In **`S2` (`Bright Snowy Dawn Bridge, Silver-White Armor, NO Dark Shadows`)**, Naive hijacks the serene pastel dawn into a dark black-armored red-eyed figure (`8.52%` pure-black crush). **`UniversalLoRAHub`** preserves the luminous snowy dawn, silver-white armor, and flowing white cape with **`-99.3%` less shadow crush (`0.06%`)**!

![Krea 2 S1 Twilight Lantern](../assets/real_krea2_prompt_variations/krea2_pv_s1_twilight_lantern_bamboo.jpg)
![Krea 2 S2 Snowy Dawn Bridge](../assets/real_krea2_prompt_variations/krea2_pv_s2_snowy_dawn_ice_bridge.jpg)

### Kroma v0.3.1 BF16 — Identical Prompt-Adherence Trio & Duo (`+49.7%` Photoreal Sensitivity)
![Kroma P1 Golden Rain](../assets/real_kroma_ab/kroma_3way_p1_golden_rain_leather.jpg)
![Kroma P2 Blue Snow Red Coat](../assets/real_kroma_ab/kroma_3way_p2_blue_snow_redcoat.jpg)
![Kroma P3 Midday Greenhouse White](../assets/real_kroma_ab/kroma_3way_p3_midday_greenhouse_white.jpg)
![Kroma S1 Twilight Lantern](../assets/real_kroma_ab/kroma_3way_s1_twilight_lantern_bamboo.jpg)
![Kroma S2 Snowy Dawn Bridge](../assets/real_kroma_ab/kroma_3way_s2_snowy_dawn_ice_bridge.jpg)

---

## Part 4 — Krea 2 Turbo 4-Step Tier-0 Distillation Proof (`LiveNullSpace = 224` Layers)
Stack: Tier-0 `krea2_turbo_4step_r64_comfyui` (`1.0`) + `ultra_real_krea2_v2` (`1.0`) + `zy_Cinematic_Shot_K2` (`1.0`) + `Detailer-KREA2` (`1.4`) · **4 Steps** · Seed `77`
- **`UniversalLoRAHub` (`C`)**: Extracts Tier-0 distillation subspaces live from `model.patches` (`224` layers, zero second model!), delivering rich sapphire-blue skeleton dial contrast (`73.2%` shift) while restoring shadow crush all the way back to Base (`7.11% → 4.47%`).

![Krea 2 4-Step Turbo Watch Macro](../assets/real_krea2_ab/krea2_3way_test3.jpg)
