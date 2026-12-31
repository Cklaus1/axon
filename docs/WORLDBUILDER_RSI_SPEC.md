# Spec 2: Self-Healing Visual Compiler & WorldBuilder-RSI (`WORLDBUILDER_RSI_SPEC.md`)

## 1. Purpose
Eliminate manual screenshot babysitting and wasted diminishing-returns waves by turning CereWorld world construction into an autonomous, closed-loop **Self-Healing Visual Compiler** coupled to our NAS arXiv Research TKG (`research_tkg.sqlite`) and an ArchEvolve-style adaptive pacing governor.

## 2. Closed-Loop Architecture
```text
Declarative world.c3d.json
   │
   ▼
[1. CereBuild Compiler] ──► Dual-Basis GI/AO + GLB + Meshopt/KTX2
   │
   ▼
[2. 0.46s Compile Gate] ──► verify_world_bundle.py (WrongAcc == 0)
   │                        (UV2, outward normals, rig skin/bbox, LM exposure)
   ▼
[3. Live Multi-Angle Capture + Audio/Perf Telemetry]
   │                        (8-shot Chrome WebGL/WebGPU + PixelTaste + FPS)
   ▼
[4. Blind Joint Critique] ─► Mel (blind first) → Fable 5.2 + Neon
   │                        (harvests Mel Taste DPO/SFT when MAE >= 0.7)
   ▼
[5. Self-Healing Auto-Patcher]
   │  Maps verified defects → deterministic semantic IR patches on world.c3d.json:
   │    • camera_canopy_clip      → widen_tree_clearance(corridor, +4.0m)
   │    • terrain_tiling_stripes  → increase_macro_noise_variation + hillside_forest_density
   │    • flat_seasonal_panel     → bake_dual_basis_night_lightmap + dim_sky_dome
   │    • primitive_pole_lamps    → purge_generic_pcg_lamps_use_biome_lanterns
   │    • waterfall_hard_edge     → add_cliff_crest_overhang + plunge_mist_emitter
   │    • crossing_curb_artifacts → clip_path_endpoints_outside_terrace_bbox
   ▼
[6. ArchEvolve Adaptive Pacing Governor] (`cereworld_worldbuilder_rsi.py`)
      • BOOST          (Δ >= +0.40/wave): 2.5x cadence, scale winner to all 8 worlds
      • CRUISE         (+0.15 <= Δ < +0.40): 1.0x cadence, surgical fix on min category
      • SLOWDOWN_PIVOT (Δ < +0.10 for >= 2 waves): 0.25x incremental tweaks, HALT
                       micro-tweaks, query NAS research_tkg.sqlite for untried 3D/GI/
                       audio/crowd papers, run 1-scene Arch A/B/C/D Tournament!
```

## 3. Hard Safety & Verification Invariants
- **Blind Integrity:** Mel is NEVER shown internal fix lists or prompted to inflate scores; every DPO pair requires pixel/telemetry confirmation (`WrongAcc == 0`).
- **Atomic IR Rollback:** Every `world.c3d.json` mutation stores its SHA-256 parent hash; if a mutation regresses Joint Score or FPS (`< 55 FPS` or `js_errors > 0`), the controller automatically reverts bit-identically.
- **Frozen Baselines:** Never touches `/var/lib/axon-forge/telemetry/*baseline*.json`; keeps GPU 1 `cere-t4.service` active and respects `>= 20 GiB` free VRAM guard.

## 4. Reference Implementation Modules
- Compile Gate: [`tools/omniworld/verify_world_bundle.py`](../tools/omniworld/verify_world_bundle.py)
- Pacing & NAS arXiv Discovery: [`tools/omniworld/cereworld_worldbuilder_rsi.py`](../tools/omniworld/cereworld_worldbuilder_rsi.py)
- Declarative IR & Self-Healing Patcher: [`tools/omniworld/cerebuild_compiler.py`](../tools/omniworld/cerebuild_compiler.py)
