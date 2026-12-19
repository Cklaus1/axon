# Spec 3: Axon-GFX-Metal Engine (`AXON_GFX_METAL_SPEC.md`)

## 1. Objective
Build CereWorld's native high-speed, blockbuster-quality graphics engine directly on top of our existing Axon Rust crates — [`crates/axon-gfx`](../crates/axon-gfx) (`wgpu` offscreen renderer with forge-safe slab-handle ABI) and [`crates/axon-metal`](../crates/axon-metal) (`sm_120` Blackwell zero-LLVM ISA emitter + [`world_kernels.rs`](../crates/axon-metal/src/world_kernels.rs)) — delivering **5–20× higher geometric throughput**, **`< 2.5s` Blackwell GPU GI lightmap baking**, and **zero-install browser Ultra Mode** via sub-35ms NVENC WebRTC streaming.

## 2. Why Axon-GFX-Metal Beats WebGL 2 / Three.js
| Capability | Three.js WebGL 2 | Axon-GFX-Metal (`wgpu` + `sm_120`) |
|---|---|---|
| Draw-call / triangle ceiling (60 FPS) | ~250 calls / ~800k tris (JS CPU bound) | **10M+ tris**, GPU `multi_draw_indirect`, zero GC pauses |
| 2048×2048 Path-Traced GI Lightmap Bake | `26s` CPU Blender Cycles | **`~1.5–2.5s`** on RTX PRO 6000 Blackwell (`sm_120`) |
| Foliage / Crowd Simulation | Static vertex sway / 64 VAT agents | **500k+ compute grass blades** + 256 `CrowdDirector` agents |
| Reflections & Global Illumination | Equirectangular reflection approx | Hardware **SSR + GTAO + Dual-Basis DDGI / Lightgrams** |
| Delivery to Any Player Browser | Native WebGL 2 / WebGPU fallback | **Dual-Tier**: Local WebGL/WebGPU OR 60 FPS **NVENC AV1/HEVC WebRTC Ultra Stream** |

## 3. Phased Build Plan (Zero-Risk, Oracle-Verified)
### Phase 1: Blackwell GPU Path-Traced GI & AO Lightmap Baker (`tools/omniworld/axon_metal_gi_baker.py` + `sm_120` CUDA/Torch/Triton & `axon-metal` kernel path)
- Reads any compiled `world.glb` (`POSITION`, `NORMAL`, `TEXCOORD_1`) + light rig JSON (`golden_hour`, `yozakura_twilight`).
- Rasterizes UV2 texel world positions & normals directly on GPU 1 (`RTX PRO 6000 Blackwell`, respecting `cere-t4.service` VRAM guard >= 20 GiB free).
- Traces hemisphere AO + multi-light direct shadow rays + 1-bounce diffuse GI + edge-preserving bilateral/OIDN denoise in **`< 3 seconds`**.
- **Differential Gate (`WrongAcc == 0`):** Verified against Blender 5.0.1 CPU Cycles lightmaps (`SSIM / Pearson r` parity + `>= 8×` speedup).

### Phase 2: `axon-gfx` Native glTF PBR + Dual-Basis Lightmap + 3DGS Renderer
- Extends `crates/axon-gfx/src/lib.rs` with:
  1. glTF 2.0 + Meshopt + KTX2 loader into forge-safe slab handles.
  2. Unified PBR + Dual-Basis `UV2` GI/AO shader (`uTimeOfDayBlend` smoothly transitioning Day ↔ Twilight without popping).
  3. Built-in **G-Buffer export** (`albedo`, `world_normal`, `linear_depth`, `motion_vectors`) for Spec 4 (`Neural Relight Lens`) and headless Lavapipe/Vulkan CI verification.
  4. Native 3D Gaussian Splatting (`.spz` / `.splat`) compute bitonic sort + alpha-blend pass for distant mountain/city vistas (`r > 180m`).

### Phase 3: Zero-Install NVENC WebRTC Ultra Stream Gateway
- Integrates into `axon-fusen-router.service` (`/v1/media/ultra-stream?world=<id>`): spawns an isolated `axon-gfx` offscreen Vulkan surface per session, encodes via Blackwell NVENC AV1/H.265 (`< 8ms` encode), and streams 1080p/1440p 60 FPS over WebRTC DataChannel (input) + VideoTrack (output) with automatic fallback to local WebGL 2 / WebGPU.
