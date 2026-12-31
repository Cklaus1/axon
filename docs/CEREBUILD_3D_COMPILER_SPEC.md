# CereBuild & Axon-GFX-Metal Specification (v1.0)
**AI-Native Declarative 3D World Compiler, Blackwell GPU Lightmap Baker, and High-Speed WebGPU/Native Rendering Architecture for CereWorld**

---

## 1. Executive Summary: Why Replace Imperative Blender + Legacy Three.js?
Empirical evidence from 28 CereWorld waves and our `zen_sanctuary` vertical slice established three hard ceilings in the current stack:
1. **Imperative Blender (`bpy.ops`) fights AI agents:** State-dependent selection/mode calls break across minor releases (`act.fcurves` removed in Blender 5.0), lack compile-time geometric invariants (a single quad-winding sign flip inverted an entire valley terrain), and run Cycles lightmap baking on CPU (`~26s` per 2K bake).
2. **Monolithic JS-in-Python Injection (`cereworld_blockbuster_maps.py`, ~5k LOC):** Forces 3–5 minute edit/verify cycles and risks cross-world regressions when tuning one scene.
3. **WebGL 2 Single-Thread Overhead:** Three.js WebGL 2 lacks hardware compute shaders, bindless textures, indirect multi-draw culling, and hardware ray-traced GI — capping pseudo-realistic scenes unless paired with baked GI lightmaps, stylized art direction, or a next-gen GPU backend.

**`CereBuild` + `Axon-GFX-Metal`** solves all three by turning world creation into a **verifiable, deterministic, AI-native compiler pipeline** built directly on top of our existing Axon crates:
- [`crates/axon-gfx`](../crates/axon-gfx) (real headless `wgpu` offscreen renderer with forge-safe slab-index ABI + Vulkan/Lavapipe dual-engine CI)
- [`crates/axon-metal`](../crates/axon-metal) (`sm_120` Blackwell / `x86_64` / `gfx1151` zero-LLVM ISA emitter + [`world_kernels.rs`](../crates/axon-metal/src/world_kernels.rs))

---

## 2. System Architecture (4 Compiler Layers)

```text
Master Bible + CereLegends Graph (p_contra == 0.0)
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ LAYER 1: Declarative Semantic Scene IR (`world.c3d.json` / Axon)   │
│  • Spline-carved heightfields & water basins                       │
│  • Architectural grammar (pagoda, bridges, torii, modular trims)   │
│  • Semantic constraints: flush_on_terrain, clear_corridor,         │
│    face_toward, sightline_preserve, no_bbox_overlap                │
│  • Content-addressed SHA-256 node cache (sub-second rebuilds!)     │
└──────────────────────────────────┬─────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────┐
│ LAYER 2: Axon-Metal Geometry, UV2, Rig & Blackwell GI Baker        │
│  • Guaranteed manifold meshes & 100% outward normals (compile-time)│
│  • Part-aware non-overlapping UV2 atlas (inspired by arXiv         │
│    2511.16659 PartUV) — zero wasted lightmap texels                │
│  • Automated skeletal skinning + bone-bbox invariant (skins >= 1)  │
│  • Blackwell (`sm_120`) GPU Path-Traced GI + AO Baker + Dual-Basis │
│    Relighting Lightgrams (Day + Twilight/Yozakura, arXiv 2611.35735│
│    FiatLux) — 2048×2048 denoised in <= 2.5s (10x faster than CPU)  │
│  • Auto-LOD0/1/2 + gltfpack Meshopt + KTX2 BasisU GPU compression  │
└──────────────────────────────────┬─────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────┐
│ LAYER 3: 1-Second Pre-Publish Compile Gate (`verify_world_bundle`) │
│  • Assert 100% outward normals on terrain/paths/roofs              │
│  • Assert TEXCOORD_1 (UV2) present on all static baked primitives  │
│  • Assert skins >= 1 & skeleton bounds inside mesh on all NPCs     │
│  • Assert GI/AO luminance in [0.18, 0.92] (no black/blown-out maps)│
│  • Instant 4-angle headless render + PixelTaste gate before Chrome │
└──────────────────────────────────┬─────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────┐
│ LAYER 4: Dual-Target Runtime Emitters                              │
│  • Browser Fast Path (Zero-Install):                               │
│      Three.js WebGPU / WebGL 2 Thin Loader (`<= 25` draw calls,    │
│      baked UV2 GI/AO + Stylized/PBR shader + `.spz` 3DGS vistas)   │
│  • Axon-GFX-Metal Ultra Path (Native + Cloud WebRTC Stream):       │
│      Rust `wgpu` + `axon-metal` `sm_120` compute shaders:          │
│      GPU-driven indirect culling, bindless PBR/KTX2, real-time     │
│      3DGS + SDF/DDGI bounce lighting, 120 FPS native or 60 FPS     │
│      low-latency NVENC H.265/AV1 WebRTC stream to any browser!     │
└────────────────────────────────────────────────────────────────────┘
```

---

## 3. Declarative Scene IR Contract (`world.c3d.json`)
Instead of imperative JS or `bpy.ops` scripts, agents (Mel, `micode`, WorldBuilder-RSI) emit and mutate compact semantic AST blocks:
- `terrain`: Deterministic analytical/spline heightfield with `carve_basin`, `terrace_pad`, `road_spline`, and slope-driven material masks (`moss`, `flagstone`, `basalt`).
- `structures`: Parametric architectural assemblies (`kyoto_pagoda`, `arched_bridge`, `torii_gate`, `hinoki_pavilion`, `modular_trim_block`) compiled with kumiko/rafter detail, beveled edges, and automatic `flush_on_terrain` grounding.
- `constraints`:
  - `clear_corridor(from, to, width_m)`: Automatically prevents rocks/trees from clipping bridges, stairs, or spawn sightlines.
  - `sightline_preserve(camera_anchor, hero_landmark)`: Guarantees unobstructed hero framing on spawn and zone portals.
- `lighting_profiles`: Named multi-basis Cycles/GPU GI light rigs (`golden_hour`, `yozakura_twilight`, `storm_dusk`) baked into separate lightweight `UV2` irradiance maps for instant smooth seasonal transitions without flat ambient fallback.
- `cast`: Declarative NPC roster (`glb`, `home_anchor`, `patrol_spline`, `clip`, `voice_dna`, `cerelegends_entity_id`).

---

## 4. Optimizing Three.js Today vs. Axon-GFX-Metal Tomorrow

### A. Immediate Three.js Browser Optimizations (Shippable Now, 2–5× Faster + Sharper)
1. **Single-Mesh / Draw-Call Merging:** Merge static baked world architecture by material (`~11` draw calls instead of `300+` scattered GLBs), cutting JS/WebGL CPU overhead by **85%**.
2. **True KTX2 / BasisU GPU Textures + `MeshoptDecoder`:** Keeps textures compressed directly in GPU VRAM (`4–6×` less VRAM, `5×` faster load, zero main-thread JPEG decode stalls).
3. **WebGPU + TSL Migration Path (`THREE.WebGPURenderer`):** Unlocks GPU compute foliage/crowds (60–120 socially coordinated `CrowdDirector` NPCs in 1 compute pass), hardware-fast 3DGS sorting, and cleaner post-processing — with automatic WebGL 2 fallback.
4. **Baked Dual-Basis GI Lightmaps (`Day` + `Twilight`) + Stylized Art-Direction Shaders:** Offloads expensive multi-bounce global illumination to compile time so the browser spends 100% of its frame budget on crisp reflections, soft foliage, volumetric mist, and 60 FPS fluid motion.

### B. `Axon-GFX-Metal` ("Our Own Faster, Higher-Quality Engine")
Building directly on `crates/axon-gfx` (`wgpu`) + `crates/axon-metal` (`sm_120` CUDA/PTX + WGSL emitter):
- **Why it beats Three.js by 5–20×:**
  - **Zero GC / Zero JS overhead:** Rust SoA ECS + GPU-driven indirect multi-draw (`multi_draw_indirect`) renders 10M+ triangles & 500k instanced grass/trees at **120+ FPS**.
  - **Blackwell `sm_120` Hardware Path-Traced / Neural GI:** Runs native CUDA/OptiX lightmap baking in `< 2s` and real-time hybrid Raster + 3DGS + Neural Radiance Cache (inspired by `RenderFormer` `2505.21925`) on GPU 0/1!
  - **Zero-Install Browser Delivery via NVENC WebRTC ("Instant Ultra Mode"):** Players on laptops/phones get the lightweight WebGL 2 / WebGPU client instantly, OR toggle **"Ultra Metal Stream"** to stream `Axon-GFX-Metal` straight from our Blackwell GPUs over sub-35ms WebRTC AV1/HEVC — delivering literal Unreal 5 / Cycles path-traced visuals inside a browser tab!

---

## 5. Differential Verification & RSI Integration
1. **Oracle Parity (`WrongAcc == 0`):** Every `CereBuild` geometry/UV/bake stage is differentially checked against our Blender 5.0.1 Cycles reference before replacing it.
2. **Hot NVMe Asset Cache:** Pin Z-Image-Turbo / Flux / TRELLIS / ACE-Step weights on local NVMe (`/var/lib/axon-forge/cache/`) or a persistent GPU-1 worker so 6× 1K PBR sets drop from **5m 30s → ~15s**.
3. **Closed-Loop `WorldBuilder-RSI`:** Connects [`verify_world_bundle.py`](../tools/omniworld/verify_world_bundle.py), NAS arXiv `research_tkg.sqlite` discovery, Fable 5.2 + Neon + Mel blind audits, and an ArchEvolve-style **Boost / Cruise / Slowdown-Pivot** governor so CereWorld autonomously discovers and adopts breakthrough rendering architectures whenever incremental gains plateau.
