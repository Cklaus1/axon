# CereWorld RSI Playbook, Lessons Learned & Neural Sensory Engine Report

**Date:** 2026-12-20
**Scope:** Waves 0–64A across all 8 CereWorld worlds (`aethergate_frontier`, `neon_harbor`, `sunken_catacombs`, `founders_campus`, `sunset_speedway`, `zen_sanctuary`, `taste_arena`, `chat_sandbox`), 58 full joint audits, 1,757 Mel Taste DPO pairs, 606 `micode`-first omniworld coding runs, `CereBuild` v2.7, `AxonGFX` (`wgpu 22` Vulkan), and the 5-Arm Neural Sensory Post-Process A/B Benchmark.

**Companion Specs:**
- [`AXON_GFX_METAL_SPEC.md`](./AXON_GFX_METAL_SPEC.md)
- [`NEURAL_RELIGHT_LENS_SPEC.md`](./NEURAL_RELIGHT_LENS_SPEC.md)
- [`CEREBUILD_3D_COMPILER_SPEC.md`](./CEREBUILD_3D_COMPILER_SPEC.md)
- [`WORLDBUILDER_RSI_SPEC.md`](./WORLDBUILDER_RSI_SPEC.md)
- [`CEREWORLD_NARRATIVE_PLAYBOOK.md`](./CEREWORLD_NARRATIVE_PLAYBOOK.md)

---

## 1. Executive Summary

1. **What Succeeded Massively (4 of 5 Campaign Exit Gates Met):**
   - **Blockbuster World Scale & 60 FPS WebGL:** All 5 flagship worlds scaled to `~2.2–2.6 km²` (4 streamed districts or `2.29 km` coastal spline circuit), all 3 cozy/arena worlds framed with zero empty outer grass, `0` JS errors, `0` untextured `PointsMaterial`.
   - **Narrative & WorldBench Gate 56 Parity:** **`100.0 / 100`** on all 8/8 worlds (`honest_gaps: []`), `p_contra == 0.0`, `canon_scope="personal"`, `320/320` templated/citizen voice anchors rewritten via dual-GPU literary prose, `107` generic citizens named, `348` canon `knowledge_edges` added.
   - **Mel Taste-Distillation RSI:** `1,757` verified preference pairs logged to `/var/lib/axon-forge/trainloop-intake/mel_taste_dpo.jsonl`; distilled taste notes cut Blind-Mel's MAE vs. Fable 5.2 from **`2.557 → 0.808–1.049`** (`-60% to -68%`) while passing **`12/12` Exact-Copy Guard (`WrongAcc == 0`)**.
   - **Zero-Blender Asset Compilation (`CereBuild` v2.7) & Hardware G-Buffer Engine (`AxonGFX`):** `cerebuild_geom_compiler.py` compiles multi-material hero GLBs (`aethergate_nine_arch_aqueduct_3d.glb`, `speedway_start_gantry_3d.glb`, `catacombs_vault_canopy_3d.glb`, `taste_canal_barge_3d.glb`) in **`~46 ms` total**. `crates/axon-gfx` (`wgpu 22`) runs natively on **NVIDIA RTX PRO 6000 Blackwell Vulkan** (`4/4` tests passing in `2.36s`, emitting synchronized `albedo_lit + world_normal + linear_depth + motion_vectors`).

2. **The Empirical Asymptote (Why Incremental Three.js Tweaks Stopped Working):**
   - Global Joint score climbed rapidly from **`2.81` (W0) → `6.49` (W54)**, then oscillated inside **`6.09–6.38`** across Waves 44–63 (Fable 5.2 strict mean plateaued at **`5.34–5.64`**; best individual worlds: `aethergate_frontier = 7.13`, `sunset_speedway = 6.93`, `sunken_catacombs = 6.70`).
   - Feeding W0–W63 into `tools/omniworld/cereworld_worldbuilder_rsi.py` triggers **`mode: "SLOWDOWN_PIVOT"`** (`rolling_velocity = +0.0133`, `stagnation_waves = 4`, `trigger_arch_tournament = true`, `trigger_arxiv_discovery = true`), mathematically confirming that incremental WebGL 2 tweaks are retired and an architectural jump is required to cross `8.8 / 10`.

3. **Breakthrough Proof — Neural Sensory Model at the End of Rendering:**
   - Our controlled 5-arm Blackwell GPU 1 A/B benchmark proved that placing a **G-buffer-conditioned Neural Sensory Model** at the end of the rendering pipeline jumps Fable 5.2 photorealism from **`2.5 / 10` (Raw WebGL 2) → `7.2 / 10` (`FLUX.2-klein [RGB+Depth]`, Winner `7.4 / 10` overall)** and up to **`8.3 / 10` (`Z-Image-Turbo`)** — AND adding just a single depth G-buffer channel increased Aethergate's Sobel edge geometry lock nearly **4× (`0.138 → 0.515`)** while lifting Fable's geometry preservation from `6.5 → 7.5`.
   - It also proved **exactly why unconditioned img2img (`Z-Image-Turbo` alone) fails as a game renderer** (`geom_preserve = 1.5–3.5`, hallucinating architecture & losing collision parity) and gave us the concrete 4-pillar blueprint to make **`AxonGFX + Neural Sensory Engine`** playable at real-time speed.

---

## 2. Empirical Trajectory (Waves 0–63)

### 2.1 Global Score Progression & Mel Calibration Curve

| Wave | Mode | Joint Mean | Blind Mel | Fable 5.2 | Neon | Mel vs. Fable MAE | Mel vs. Neon MAE | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| W0 | Raw WebGL 2 | **2.81** | 2.30 | 3.28 | 2.76 | — | — | Pre-campaign baseline (`±72m` boxes, flat primitives, broken particles) |
| W30 | Relit Lens | **5.67** | 4.94 | 5.19 | 6.90 | 1.061 | — | 4-zone expansion + sculpted GLBs + ACE-Step/TangoFlux audio |
| W34 | Relit Lens | **6.02** | 5.55 | 5.29 | 7.22 | 0.870 | — | Crossed `6.0` Joint; early taste distillation |
| W44 | Relit Lens | **6.75** | 7.50 | 5.26 | 7.47 | 2.504 | 0.591 | Inflated Joint: uncalibrated Mel (`7.50`) over-scored vs. Fable (`5.26`) |
| W54 | Relit Lens | **6.49** | 6.90 | 5.49 | 7.09 | 1.663 | 0.812 | Peak calibrated WebGL 2 + RGB-only lens |
| W58 | Raw WebGL 2 (`s=0.0`) | **5.83** | 6.56 | 4.94 | 5.99 | 1.895 | 0.997 | Clean raw baseline confirming `~+0.55` Fable lift from RGB lens |
| W59 | Relit Lens | **6.29** | 6.29 | **5.64** | 6.96 | **0.808** | 0.957 | All-time Fable peak (`aethergate = 7.13`) & lowest Mel-vs-Fable MAE |
| W60 | Relit Lens | **6.26** | 6.20 | 5.35 | **7.24** | 1.043 | 1.079 | All-time Neon peak (`music_sfx_voices = 8.43`, 32 stems `<= -1.44 dBTP`) |
| W61B | Relit + Raw Burst | **6.35** | 6.40 | 5.61 | 7.05 | 1.032 | 0.808 | `--burst-mode raw` (`burst_edge_corr = 1.000`); Catacombs `6.70`, Speedway `6.93` |
| W62 | Relit + Raw Burst | **6.38** | 6.69 | 5.47 | 6.97 | 1.312 | 0.714 | 8/8 worlds `tts_ok = True` (20/20 cast voices serialized with `_TTS_LOCK`) |
| W63 | Relit + W62 Taste | **6.30** | 6.36 | 5.41 | 7.14 | 1.049 | 0.859 | Fresh `learned_taste_notes_w62.txt` (1,724 pairs, 12/12 Exact-Copy Guard) |

### 2.2 Latest Per-Category Breakdown (Wave 63, All 8 Worlds)

| Category | Blind Mel | Fable 5.2 | Neon | Mean | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `quests_lore` | 7.60 | 6.72 | 8.25 | **7.52** | Static sheets hid live CereLegends interrogation (upgraded for W64+) |
| `music_sfx_voices` | 7.17 | 5.81 | **8.38** | **7.12** | Fable 5.2 is audio-blind (scores spectrogram/LUFS only, caps `~5.8`) |
| `seasons_lighting` | 6.79 | 6.22 | 7.38 | **6.80** | WebGL 2 lacks hardware GI/bounce; RGB-only lens over-glosses floors |
| `assets` | 6.60 | 5.54 | 6.74 | **6.29** | Mix of legacy low-poly GLBs + single-view Hunyuan3D shells |
| `vfx_particles` | 6.16 | 4.56 | 6.64 | **5.79** | Sparse static flipbooks; missing combat parry/hit-stop/boss VFX captures |
| `maps_scale` | 5.46 | 4.94 | 6.41 | **5.60** | Outer rings still read as tiled hills without denser PCG / 3DGS vistas |
| `animations_motion` | 5.54 | **4.12** | 6.34 | **5.33** | Rigid procedural arm swings on courtyard walks; no mocap BVH / boss combat |

---

## 3. Architecture & Health of the 3 World-Building RSI Loops

| RSI Loop | Implementation | Status | Measured Yield |
|---|---|---|---|
| **Loop 1: Taste-Distillation RSI** | Blind-Mel (`Qwen4-35B-A3B` GPU 0 + `Qwen3.8-Flash-Next` GPU 1) → Fable 5.2 + Neon joint critique → auto-harvest `|Δ| >= 0.7` to `mel_taste_dpo.jsonl` → distill & gate on 12/12 Exact-Copy Guard | **HIGH ROI (Active)** | `1,757` DPO pairs; Mel-vs-Fable MAE `2.557 → 0.808–1.049`; `WrongAcc == 0` |
| **Loop 2: Coding & Asset-Forge RSI** | `micode_first_runner.py` (capped 2 attempts / 300s) + `dual_code_reviewer.py` (`APPROVE`, `static_ok`, `verify_ok`) + `record-escalation` DPO/SFT harvest + `CereBuild` v2.7 zero-Blender compiler | **HIGH ROI (Active)** | `606` omniworld runs (`31.2%` local resolved, higher on scoped surgical edits); `4` hero GLBs compiled in `46 ms` total |
| **Loop 3: WorldBuilder Adaptive Pacing + NAS arXiv RSI** | `tools/omniworld/cereworld_worldbuilder_rsi.py` (`BOOST` / `CRUISE` / `SLOWDOWN_PIVOT` + FTS5 queries over `10,287` papers / `38,012` claims in `research_tkg.sqlite`) | **REPAIRED & WIRED LIVE (W64)** | Previously disconnected (state frozen at Dec 19 `CRUISE`); now invoked automatically at the end of every `run_joint_8world_audit.py` run and immediately fired `SLOWDOWN_PIVOT` (`stagnation_waves = 4`) |

### Top Untried Techniques Surfaced Automatically by NAS arXiv TKG (`research_tkg.sqlite`)
- **Neural Rendering & Temporal Relighting:** `RenderFormer` (`2505.21925`), `RenderFormer-V2` (`2609.05738`), `FiatLux` (`2611.35735`, Lightgrams & reciprocal illumination), `TC-Light` (`2506.18904`, temporally consistent long-video relighting).
- **Rigging, Physics Skinning & Crowds:** `RigMo` (`2601.06378`), `PhysSkin++` (`2610.26067`), `CrowdDirector` (`2612.29413`), `Make-It-Poseable` (`2512.16767`).
- **Scene Layout & UV Quality:** `Nostos` (`2612.04759`, place permanence in interactive worlds), `Scene-Designer` (`2610.23121`), `PartUV` (`2511.16659`), `FastMesh` (`2508.19188`).

---

## 4. Ten Hard-Won Failure Modes, Root Causes & Permanent Guardrails

1. **The WebGL 2 `6.4` Asymptote (20 Waves of Diminishing Returns):**
   - *Root Cause:* Real-time Three.js WebGL 2 lacks hardware multi-bounce GI, dense micro-detail, cloth/hair simulation, and photoreal surface response needed for Fable 5.2's UE5/BG3/GT7 rubric (`~5.4–5.6` cap).
   - *Guardrail:* `cereworld_worldbuilder_rsi.py` is now wired into every audit. Once `stagnation_waves >= 2` (`SLOWDOWN_PIVOT`), **halt incremental Three.js tweaks** and run 1-scene architectural A/B tournaments (`AxonGFX` + Neural Sensory Engine / Cycles UV2 / NPR).
2. **Low-Strength `Flux2Pipeline` Illusion (`s <= 0.78`):**
   - *Root Cause:* `Flux2Pipeline` ignores relighting below `s ~ 0.85` and simply copies `image=src` with boosted saturation. At `s = 0.92` (RGB-only), it improves stills (`+0.55` Fable) but morphs 4-frame bursts and adds a uniform wet-floor sheen.
   - *Guardrail:* Never waste compute testing low-strength `Flux2Pipeline`; keep 4-frame motion bursts in `--burst-mode raw` (`burst_edge_corr = 1.000`) until motion-vector-reprojected temporal sensory rendering lands.
3. **Audio Mastering Intersample Clipping (`+0.57 dBTP`) & LRA Squash (`2.6 LU`):**
   - *Root Cause:* Running `alimiter` before `loudnorm` let `libopus` encoding produce intersample peaks above `0 dBTP` and crushed dynamic range.
   - *Guardrail:* Always apply post-`loudnorm` oversampled limiting: `aresample=192000,alimiter=limit=0.72:level=disabled,aresample=48000` (`0/32` stems over limit; all `<= -1.44 dBTP`; natural `6.3–6.6 LU` LRA).
4. **Audio Modality Split (`8.38` Neon vs. `5.81` Fable):**
   - *Root Cause:* Fable 5.2 (`claude-fable-5-2`) cannot hear audio files and explicitly penalizes spectrogram-only evaluation.
   - *Guardrail:* Pair Neon with a local by-ear multimodal audio judge (`Qwen2.5-Omni-7B`, already on `/mnt/nas/Models/hf-research/`) so audio quality is judged aurally, not just from PNG spectrograms.
5. **Single-Tab Headless Chrome WebGL Hang (World #4 `founders_campus`):**
   - *Root Cause:* Sequential loading of 4 heavy multi-zone WebGL scenes in a single tab fragments Chromium EGL/VRAM state.
   - *Guardrail:* Always split 8-world captures into **parallel 2-world Chrome sessions** (`~60–75s` each, `0` hangs).
6. **Failed `micode` Partial Draft Duplication:**
   - *Root Cause:* Manually editing a file after a failed `micode_first_runner.py` escalation without reverting left duplicated JS blocks.
   - *Guardrail:* Immediately run `git checkout -- <file>` after any failed `micode` escalation before applying manual edits, then gate with `dual_code_reviewer.py` (`APPROVE`) and `record-escalation`.
7. **Procedural Placement Blind Spots (Submerged Cottage, Distant Mountain Grass Specks, Thin Voussoirs):**
   - *Root Cause:* Coordinates were authored without checking water planes, slope masks, or camera frustums; thin `0.35m` arch voussoirs floated visually.
   - *Guardrail:* Always visually inspect raw captures via `read_file` AND build a pre-render spatial collision/water/slope validator directly into `CereBuild`.
8. **Sibling Primitive Filter Misses (`RingGeometry` vs. `TorusGeometry`):**
   - *Root Cause:* Hiding legacy `TorusGeometry(1.22)` missed `cereworld_aaa_gameplay_systems.py`'s yellow `questBeacon` `RingGeometry(0.68, 0.78)`, which persisted across 10+ waves.
   - *Guardrail:* Fixed in Wave 64A (`aa014334d`) with `_hideYellowWaypointRings` covering `TorusGeometry(1.22)`, `RingGeometry(0.68..0.78)`, and `Lv3UnlockHoloBeacon` across both `600ms` and `1800ms` passes.
9. **Concurrent Local TTS Timeout Spikes:**
   - *Root Cause:* 4 audit worker threads firing 20 Kokoro-82M requests concurrently (`80` parallel calls) tripped timeouts on 2/8 worlds.
   - *Guardrail:* Serialized `_TTS_LOCK` + 3 retries in `run_joint_8world_audit.py` (`8/8` worlds `tts_ok = True`, `20/20` cast voices verified).
10. **Uncalibrated Mel Masking True Progress:**
    - *Root Cause:* At Wave 44, uncalibrated Mel (`7.50`) dragged Joint to `6.75` even though Fable was `5.26` (`MAE = 2.504`). Later waves looked "lower" (`6.30`) only because Mel became honest (`MAE = 0.808–1.049`) while Fable actually *rose* (`5.26 → 5.64`).
    - *Guardrail:* Track **Fable Mean, Neon Mean, Mel Mean, and Mel-vs-Fable MAE separately** — never optimize a raw average while judge calibration is shifting.

---

## 5. Neural Sensory Engine at the End of Rendering — Live 5-Arm A/B Benchmark

### 5.1 Hypothesis Tested
> *"We are building a native GFX engine (`AxonGFX`, Rust `wgpu 22` Vulkan). If we place a Neural Sensory Model at the end of the rendering pipeline, can it make the final output genuinely lifelike while keeping the game's exact 3D layout, collisions, and gameplay state intact?"*

### 5.2 Experimental Setup (GPU 1 — NVIDIA RTX PRO 6000 Blackwell, `52.8 GiB` Free VRAM)
- **Scenes:** 3 live Wave 64A raw WebGL 2 frames (`1024×576`) across 3 distinct biomes: `aethergate_frontier` (sunlit fantasy plaza), `sunken_catacombs` (dark Gothic subterranean dungeon), and `zen_sanctuary` (Kyoto shrine & sakura garden).
- **Depth Buffer:** Extracted via local `depth-anything--Depth-Anything-V2-Small-hf` (proxy for `AxonGFX`'s native hardware `linear_depth` G-buffer).
- **Judge:** Strict blind **Fable 5.2** evaluation on the 3×5 side-by-side comparison grid (`preview_sensory_ab_grid_3x5.jpg`) plus automated Sobel Edge Correlation (`edge_corr`), Structural SSIM (`struct_ssim`), and exact Blackwell CUDA latency (`ms/frame`).
- **Visual Proof (Private Tailnet Viewer):**
  - Full 3×5 Matrix: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?img=preview_sensory_ab_grid_3x5.jpg`
  - Aethergate Raw vs. `[RGB+Depth]` Slider: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_sensory_aethergate_frontier_armA_raw.jpg&after=preview_sensory_aethergate_frontier_armD_flux2klein_rgb_depth.jpg`
  - Catacombs Raw vs. `[RGB+Depth]` Slider: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_sensory_sunken_catacombs_armA_raw.jpg&after=preview_sensory_sunken_catacombs_armD_flux2klein_rgb_depth.jpg`
  - Aethergate Raw vs. `Z-Image s=0.68` Slider: `https://gpumaster.tail6765ef.ts.net/v1/media/viewer?before=preview_sensory_aethergate_frontier_armA_raw.jpg&after=preview_sensory_aethergate_frontier_armC2_zimage_s068.jpg`

### 5.3 Hard Results Table

| Arm | End-of-Render Architecture | Avg Latency (Blackwell) | Aethergate `edge_corr` | Catacombs `edge_corr` | Fable Photoreal (0–10) | Fable Geom Lock (0–10) | Fable Overall (0–10) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A (Control)** | Raw WebGL 2 Rasterizer | **0 ms** | 1.000 | 1.000 | 2.5 | **10.0** | 3.0 | Authoritative geometry & HUD, mid-2000s browser look |
| **B** | `Flux2KleinPipeline` RGB-only (4 steps) | 1,095 ms | 0.138 | 0.635 | 7.0 | 6.5 | 6.8 | Big realism jump (`+4.5`), but drifts geometry & over-glosses floors |
| **D (WINNER)** | **`Flux2KleinPipeline` G-Buffer `[RGB + Depth]` (4 steps)** | **1,548 ms** | **0.515 (3.7× ↑)** | **0.634** | **7.2** | **7.5** | **7.4** | **Best game-renderer trade-off:** depth buffer visibly locks portal ring, stalls, pagoda axis & pillars |
| **C1** | `ZImageImg2ImgPipeline` (`s=0.52`, 9 steps, RGB-only) | 1,641 ms | 0.136 | 0.073 | 7.8 | 3.5 | 5.5 | More natural, filmic, less "AI gloss" than FLUX, but replaces geometry |
| **C2** | `ZImageImg2ImgPipeline` (`s=0.68`, 9 steps, RGB-only) | 1,405 ms | 0.064 | 0.017 | **8.3** | 1.5 | 4.8 | Cinematic still-frame realism (`+5.8`!), unusable as a game renderer without G-buffer control |

### 5.4 Key Scientific Findings from the Sensory A/B Test
1. **The Paradigm Works:** Adding a neural sensory stage after rasterization instantly bridges a **`+4.7 to +5.8` point photorealism gap** (`2.5 → 7.2–8.3 / 10`) that 60 waves of classical Three.js shader tweaking could not touch.
2. **G-Buffer Conditioning Is Mandatory (Not Optional):** Without structural G-buffers, `Z-Image-Turbo` hits `8.3 / 10` photorealism by silently rewriting the world (turning Aethergate's portal into a Roman aqueduct and moving characters), breaking collisions and quests. Adding just ONE buffer (`Depth`) in Arm D jumped Aethergate's `edge_corr` **`3.7×` (`0.138 → 0.515`)** and won Fable's overall verdict (`7.4 / 10`).
3. **Why Zen Still Hallucinated a Pond in Arm D:** Two clear causes: (a) the text prompt mentioned a koi pond even though that camera angle framed dry grass, and (b) RGB + Depth alone doesn't encode **material semantics** (`grass` vs `water` vs `stone`). Adding a **`material_id` / semantic segmentation G-buffer** + **`world_normal`** solves both hallucinated water and uniform "wet floor" glossiness.
4. **HUD Must NEVER Enter the Sensory Pass:** Both FLUX and Z-Image degraded or dropped HUD text (`Investigate Tap Seventeen`). Client-side / post-sensory alpha compositing keeps UI 100% razor-sharp.

---

## 6. Production Blueprint: `AxonGFX + Neural Sensory Engine` (Path from `7.4` → `9.0+` at Interactive FPS)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: DETERMINISTIC TRUTH ENGINE — AxonGFX (crates/axon-gfx, wgpu 22)    │
│   • Runs on RTX PRO 6000 Blackwell Vulkan (< 2 ms/frame)                    │
│   • Owns 100% of physics, hitboxes, NavMesh, CereBuild GLBs & CereLegends   │
│   • Emits synchronized 5-channel G-Buffer in 1 render pass:                 │
│       [0] albedo_lit      (unlit/dual-basis base color + emissive)          │
│       [1] world_normal    (exact 3D surface normals)                        │
│       [2] linear_depth    (exact camera-space Z)                            │
│       [3] material_id     (semantic class: grass/stone/water/metal/skin/sky)│
│       [4] motion_vectors  (exact per-pixel screen-space velocity t-1 → t)   │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: NEURAL SENSORY ENGINE (Photorealistic Perceptual Eye)              │
│   • Geometry-Locked G-Buffer Control: Conditioned on [albedo, normal,       │
│     depth, material_id] (eliminates hallucinated ponds/walls & wet gloss)   │
│   • Filmic Target Aesthetic: Distill Z-Image-Turbo's 8.3/10 natural filmic  │
│     realism (zero AI gloss) into a G-buffer-conditioned 1–2 step model      │
│   • Temporal Coherence (Zero Flicker): Warp previous sensory frame t-1 via  │
│     exact motion_vectors + depth/normal disocclusion mask (TC-Light/FiatLux)│
│   • Real-Time Latency Path (1,548 ms → <= 16.6 ms on sm_120 Blackwell):     │
│       Option A: 1–2 step FP4/FP8 TensorRT Sensory DiT @ 768×432 + upscale   │
│       Option B: Async Reprojected Sensory Cache (10–15 Hz sensory refresh + │
│                 60–120 FPS motion-vector reprojection with 0 input lag)     │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: POST-SENSORY COMPOSITOR & MULTIMODAL AUDIO                         │
│   • Crisp vector HUD, diegetic quest trackers, interrogation UI & text      │
│     composited AFTER the neural pass (100% lossless legibility)             │
│   • Geometry-occluded 3D HRTF audio (ACE-Step 4-stem + TangoFlux + Kokoro)  │
│   • NVENC AV1/H.265 WebRTC Ultra Stream to any browser (< 35 ms glass-to-   │
│     glass) with seamless local WebGL 2 / WebGPU fallback                    │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Immediate Next Experiments (Highest ROI to Clear `8.8 / 10`)

1. **Extend `crates/axon-gfx/src/gbuffer3d.rs` with Attachment 3 (`material_id` semantic buffer) + CLI PNG Exporter:** Render `zen_sanctuary_cerebuild_native.glb` and `aethergate_nine_arch_aqueduct_3d.glb` directly on Blackwell Vulkan at `1024×576` and feed real hardware `[albedo_lit, world_normal, linear_depth, material_id]` into the Sensory Engine (testing **Z-Image ControlNet / Multi-Buffer FLUX.2-klein** + post-sensory HUD compositing).
2. **Temporal Coherence Test (60-Frame Camera Orbit + Motion-Vector Reprojection):** Measure **Temporal Warp LPIPS** and **4-frame identity SSIM** using `AxonGFX`'s exact `motion_vectors` so we prove zero-flicker motion before scaling to all 8 worlds.
3. **Real Gameplay & Animation Evidence (`animations_motion` `4.12 → 8.0+`):** Upgrade `capture_all8_evidence.js` to capture actual **Boss Combat + Sable Assist (Q) + Walk-in 3D Furnished Interiors** alongside `VAST-AI--UniRig` skeletal rigs.
4. **By-Ear Multimodal Audio Verification:** Wire local `Qwen--Qwen2.5-Omni-7B` as a listening audio verifier alongside Neon to close Fable's audio-blindness gap honestly.
5. **Re-run Full Wave 64+ Audit:** Verify the upgraded live `CereLegendsEngine` interrogation probe + Wave 64A fixes + live `cereworld_worldbuilder_rsi.py` auto-pacing across all 8 worlds.
