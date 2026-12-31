# Spec 4: Real-Time Blackwell Neural Style & Relighting Lens (`NEURAL_RELIGHT_LENS_SPEC.md`)

## 1. Vision (Category-Defining Differentiator)
Instead of fighting real-time rasterizers to hand-tune every blade of grass and cloud shader per art style, render a rock-solid 60 FPS geometric truth pass from **`Axon-GFX-Metal`** (`albedo`, `world_normal`, `linear_depth`, `roughness/metallic`, `screen-space motion vectors`) and pass it through a **distilled 2–4 step temporally-consistent neural relighting & style-transfer lens** running on RTX PRO 6000 Blackwell (`sm_120`, FP8/MXFP4 Tensor Cores).

Players and world creators can toggle live cinematic lenses on the **exact same interactive 3D world** with zero geometry rebuild:
- **Ghibli Watercolor Lens:** Painterly gouache foliage edges, soft cel-stepped warm sunlight, pastel mist atmospheric perspective.
- **Ghost of Tsushima Cinema Lens:** High-contrast golden-hour rim lighting, wind-swept specular grass glints, rich filmic grain & volumetric shafts.
- **Unreal 5 Photoreal Lens:** Path-traced glossy wet reflections, micro-surface PBR relief, soft contact shadows, reciprocal bounce illumination (inspired by **FiatLux** `2611.35735` & **RenderFormer** `2505.21925`).
- **Cyberpunk Neon Noir Lens:** Wet-asphalt anisotropic reflections, glowing volumetric rain shafts, crisp chromatic aberration.

## 2. Technical Architecture (Solving Flicker & Latency)
| Challenge | Solution |
|---|---|
| **Temporal Flicker** | Explicit **motion-vector latent reprojection**: warp frame `t-1` latent & denoised color via exact G-buffer screen-space motion vectors (`MV_t`), apply occlusion/disocclusion mask from depth+normal delta, and inject `0.75` warped history into the 2-step rectified-flow denoiser. |
| **Latency Budget (<= 16.6ms @ 60 FPS)** | Run neural lens at `960×540` latent-space FP8 on Blackwell Tensor Cores (`~5–7ms`), paired with fast GPU temporal super-resolution (`540p → 1080p`, `~1.2ms`) + NVENC WebRTC encode (`~4ms`) → **~12ms total glass-to-render**, leaving full headroom for 60 FPS interactive play! |
| **Exact Gameplay & UI Clarity** | HUD, dialogue overlays, diegetic quest text, and evidence clues composite **AFTER** the neural lens on the client (or final compositor layer) so text is always razor-sharp and never halluncinated/warped! |
| **World-State & Lighting Consistency** | Condition the lens directly on `CereBuild`'s **Dual-Basis Lightgram (`Day` / `Yozakura`)** + sun vector so shadows, lantern glow, and time-of-day transitions remain 100% physically anchored to the 3D scene. |

## 3. Prerequisites & Phased Delivery
1. **Prerequisite (Spec 3 Phase 2):** `axon-gfx` exports crisp synchronized `albedo + normal + depth + motion_vectors` offscreen textures.
2. **Milestone 1 (Offline 4-Frame Temporal Stability Proof):** Run 4-step G-buffer-conditioned relighter on a 60-frame `zen_sanctuary` camera flythrough; gate on **Temporal Warp LPIPS < 0.04**, **Fable 5.2 Visual Score >= 9.0/10**, and **0 geometric hallucination** (exact silhouette IoU >= 0.96 vs. depth mask).
3. **Milestone 2 (Real-Time FP8 TensorRT/Axon-Metal Deployment):** Compile the distilled 2-step UNet/DiT + temporal warp kernel via `axon-metal` `sm_120` onto GPU 1 (respecting `cere-t4.service` headroom) and expose `?lens=ghibli|cinema|photoreal|noir` on the WebRTC Ultra Stream endpoint.
