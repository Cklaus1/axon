# CereWorld Sensory-Render Model Leaderboard (Blackwell RTX PRO 6000)

**Date:** 2026-12-20
**Hardware:** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (GPU 1, alongside `cere-t4.service`, `>= 20 GiB` free VRAM guardrail)
**Resolution:** `1024×576` (warm steady-state timing after warmup pass, Post-Sensory Crisp HUD Compositing on all generated models)
**Canonical Scenes:** `aethergate_frontier` (Sunlit Medieval Plaza), `sunken_catacombs` (Subterranean Gothic Dungeon), `zen_sanctuary` (Kyoto Shrine & Sakura Meadow)
**Judges:** Blind **Fable 5.2** (UE5 / BG3 / Ghost of Tsushima AAA rubric, never softened) + **Blind-Mel** (`Qwen4-35B-A3B`, auto-harvesting `|Δ| >= 0.7` DPO pairs into `/var/lib/axon-forge/trainloop-intake/mel_taste_dpo.jsonl`).

**Visual Proof (Private Tailnet Viewer):**
- Full 3×7 Comparison Matrix: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?img=preview_sensory_leaderboard_3x7.jpg`
- Aethergate Raw vs. #1 Champion (`2-Stage FLUX2+Z-Image`): `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_slb_aethergate_frontier_raw_webgl2.jpg&after=preview_slb_aethergate_frontier_two_stage_flux2_zimage.jpg`
- Catacombs Raw vs. #1 Champion: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_slb_sunken_catacombs_raw_webgl2.jpg&after=preview_slb_sunken_catacombs_two_stage_flux2_zimage.jpg`
- Zen Sanctuary Raw vs. #1 Champion: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_slb_zen_sanctuary_raw_webgl2.jpg&after=preview_slb_zen_sanctuary_two_stage_flux2_zimage.jpg`
- Aethergate Raw vs. Best Speed-Pareto (`SDXL-Turbo + Xinsir-Depth`, `414 ms`): `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_slb_aethergate_frontier_raw_webgl2.jpg&after=preview_slb_aethergate_frontier_sdxl_turbo_xinsir_depth.jpg`

---

## 1. Ranked Leaderboard (Quality × Geometry Lock × Blackwell Speed)

| Rank | Model / Architecture | Family | Steps | Warm Latency | FPS | Peak VRAM | Avg `edge_corr` | Avg `struct_ssim` | Fable Photoreal | Fable Geom Lock | **Fable Overall** | Blind Mel | Speed Tier |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **`two_stage_flux2_zimage`** (`FLUX.2-Klein 3-Buf → Z-Image s=0.28`) | Hybrid 2-Stage | 13 | 2,697.1 ms | 0.37 | 27.2 GiB | 0.259 | 0.481 | **8.0** | **8.5** | **7.8** | 5.4 | Tier 3: Cinema / Photo |
| **2** | **`flux2_klein_3buf`** (`FLUX.2-Klein-4B [RGB+Depth+Edge]`) | FLUX2 G-Buffer | 4 | 2,077.8 ms | 0.48 | 16.3 GiB | **0.551** | 0.490 | 7.5 | **8.5** | **7.5** | **6.4** | Tier 3: Cinema / Photo |
| **3** | **`sdxl_turbo_xinsir_depth`** (`SDXL-Turbo + Xinsir Depth CN`) | SDXL ControlNet | 4 | **414.4 ms** | **2.41** | 11.3 GiB | 0.359 | **0.786** | 5.5 | 8.0 | **6.0** | 6.1 | Tier 2B: Fast Interactive |
| **4** | **`sdxl_turbo_depth_small`** (`SDXL-Turbo + Diffusers Depth-Small`) | SDXL ControlNet | 4 | **383.1 ms** | **2.61** | **9.2 GiB** | 0.325 | **0.786** | 5.0 | 7.5 | **5.5** | 6.0 | Tier 2B: Fast Interactive |
| **5** | **`zimage_fun_controlnet_v21`** (`Z-Image + Fun-CN-Union-2.1`, white-mask inpaint) | Z-Image ControlNet | 9 | 2,638.6 ms | 0.38 | 27.2 GiB | 0.272 | 0.194 | 5.0 | 4.5 | **4.0** | 4.2 | Tier 3 (needs non-inpaint mask fix) |
| **6** | **`raw_webgl2`** (Deterministic Hardware Raster Baseline) | Raster | 0 | **0.0 ms** | **60.00** | **0.4 GiB** | **1.000** | **1.000** | 2.5 | **10.0** | **3.5** | 5.0 | Raster Reference |
| **7** | **`sana_sprint_1_6b`** (`Sana-Sprint-1.6B`, 2-step RGB-only) | Sana DiT | 2 | **369.2 ms** | **2.71** | 10.3 GiB | 0.184 | 0.327 | 6.0 | 2.0 | **3.5** | 3.5 | Tier 2B (needs ControlNet) |

---

## 2. Key Pareto Takeaways & Engineering Insights

1. **Overall Quality Winner (`two_stage_flux2_zimage`, `7.8 / 10` Fable, `8.0` Photoreal, `8.5` Geom Lock):**
   - Combining `FLUX.2-Klein-4B` 3-Buffer (`[RGB + Depth + Edge]`) with a low-strength (`s = 0.28`) `Z-Image-Turbo` filmic polish pass + post-sensory crisp HUD compositing lifts Fable **`+4.3` points above Raw WebGL 2 (`3.5 → 7.8`)** and **`+2.4` points above our prior WebGL 2 + RGB-only ceiling (`5.41 → 7.8`)** while holding **`8.5 / 10` layout/geometry preservation**.
2. **Best Single-Stage Balance (`flux2_klein_3buf`, `7.5 / 10` Fable, `16.3 GiB` VRAM, `edge_corr = 0.551`):**
   - Highest Sobel edge preservation (`0.551`) of any generative model tested, `4` steps, fits cleanly alongside `cere-t4.service` in `16.3 GiB` VRAM.
3. **Best Speed-Quality Pareto (`sdxl_turbo_xinsir_depth`, `414 ms` / `2.41 FPS`, `6.0 / 10` Fable, `8.0` Geom Lock):**
   - **5× faster** than FLUX2-Klein while keeping `8.0 / 10` geometry preservation (`struct_ssim = 0.786`). Strong baseline for FP8/TensorRT real-time optimization, though material/GI realism lags FLUX2/Z-Image by `2.0–2.5` points.
4. **Two Clear Fixable Diagnostics:**
   - `zimage_fun_controlnet_v21` collapsed in dark scenes (`sunken_catacombs`) because it was invoked through `ZImageControlNetInpaintPipeline` with a full-white mask; re-testing via direct `ZImageControlNetPipeline` (plus latent initialization) is queued for v2.
   - `sana_sprint_1_6b` hit the fastest generative latency (`369 ms`, 2 steps) and `6.0` photorealism, but needs a Depth ControlNet (`SanaControlNetPipeline`) to stop rewriting 3D geometry (`geom_preserve = 2.0`).
5. **NVMe Model Caching Impact:** Caching `Tongyi-MAI--Z-Image-Turbo` (`31 GB`) from NAS to local NVMe (`/var/lib/axon-forge/cache/models/`) cut cold load time from **`11m 29s` → `11s` (`62×` speedup)**.
6. **Automatic Mel Taste Distillation:** This single leaderboard run harvested **`3` new verified DPO pairs** into `/var/lib/axon-forge/trainloop-intake/mel_taste_dpo.jsonl` (total **`1,760`** pairs), specifically teaching Blind-Mel not to over-penalize micro-texture edge refinement when semantic 3D layout stays locked (`8.5 / 10`).

---

## 3. Planned Companion CereWorld Leaderboards (Unified Registry Roadmap)

1. **Temporal Video / World-Model Leaderboard** (`StreamDiffusionV2`, `Wan2.2-TI2V-5B`, `AxonGFX` MV-reprojected 2-step sensory — measuring Warp LPIPS, Identity SSIM, and FPS).
2. **3D Sculpt, Retopology & 360° PBR Turntable Leaderboard** (`CereBuild`, `TRELLIS`, `Hunyuan3D-2.1` 6-view paint).
3. **Auto-Rigging & Text-to-Mocap Motion Leaderboard** (`VAST-AI/UniRig`, `RigMo`, `HY-Motion 1.0`, `PhysSkin++`).
4. **Music, Neural Foley & Expressive TTS Leaderboard** (`ACE-Step 1.5`, `TangoFlux`, `MMAudio V2`, `Kokoro-82M`, judged by-ear via `Qwen2.5-Omni-7B` + Neon).
5. **2D Diegetic Art, OCR Typography & Seamless PBR Material Leaderboard** (`Qwen-Image-2512`, `Z-Image-Turbo`, `FLUX.2-klein`).
6. **Live NPC Roleplay, Evidence Interrogation & World-Bible LLM Leaderboard** (`p_contra == 0.0`, `canon_scope="personal"`, voice-ready `TTFT < 250 ms`).
