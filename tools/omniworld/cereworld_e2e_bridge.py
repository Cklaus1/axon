#!/usr/bin/env python3
"""Bridge B: End-to-End CereBuild -> AxonGFX (Blackwell Vulkan 4-Target G-Buffer) -> Sensory Engine v4 + Character Forge.

Connects our compiled Rust `axon_gfx_bridge` binary directly into Python `Sensory Engine v4`
and `CereBuild Character Forge` so ZERO estimated depth is needed when rendering CereBuild scenes:
  1. Executes `/home/cklaus/projects/axon/target/debug/axon_gfx_bridge` on Blackwell Vulkan.
  2. Reads exact hardware RGBA8 `[H, W, 4]` G-Buffer targets (`albedo`, `normal`, `depth_motion`,
     `material_id`) + GPU-baked `64x64` UV2 AO lightmap (`lightmap_ao`).
  3. Updates `PersistentSurfaceStateAtlas` (wetness + snowfall), runs `apply_cinematic_optics_pass`
     with the requested Creator Style Lens, validates edge/chroma coherence inline via
     `SensoryInferenceGuard`, and verifies live `CharacterForge` 52-channel ARKit lip-sync + 2-bone IK!
  4. Saves a 5-panel visual proof strip directly into `/var/lib/axon-forge/media/` for tailnet viewer inspection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path("/home/cklaus/projects/axon")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.omniworld.cerebuild_character_forge import (
    forge_parametric_character,
    phonemes_to_arkit_timeline,
    solve_two_bone_ik,
)
from tools.omniworld.cereworld_sensory_v3 import apply_cinematic_optics_pass
from tools.omniworld.cereworld_sensory_v4 import (
    PersistentSurfaceStateAtlas,
    SensoryInferenceGuard,
)

SCHEMA = "cereworld.e2e_bridge.v1"
BRIDGE_BIN_DEBUG = REPO / "target" / "debug" / "axon_gfx_bridge"
BRIDGE_BIN_RELEASE = REPO / "target" / "release" / "axon_gfx_bridge"


def _resolve_bridge_cmd(style: str, width: int, height: int, out_dir: Path) -> list[str]:
    if BRIDGE_BIN_RELEASE.is_file():
        return [str(BRIDGE_BIN_RELEASE), "--style", style, "--width", str(width), "--height", str(height), "--out-dir", str(out_dir)]
    if BRIDGE_BIN_DEBUG.is_file():
        return [str(BRIDGE_BIN_DEBUG), "--style", style, "--width", str(width), "--height", str(height), "--out-dir", str(out_dir)]
    return [
        "cargo", "run", "-p", "axon-gfx", "--bin", "axon_gfx_bridge", "--",
        "--style", style, "--width", str(width), "--height", str(height), "--out-dir", str(out_dir),
    ]


def run_axongfx_vulkan_frame(
    style: str = "cyber",
    width: int = 320,
    height: int = 180,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute native Blackwell Vulkan `axon_gfx_bridge` and return exact hardware G-Buffer arrays."""
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PATH"] = f"/home/cklaus/.cargo/bin:/root/.cargo/bin:{env.get('PATH', '')}"

    def _run_in(target_dir: Path) -> dict[str, Any]:
        cmd = _resolve_bridge_cmd(style, width, height, target_dir)
        subprocess.run(cmd, cwd=str(REPO), env=env, check=True, capture_output=True, text=True, timeout=120)
        meta = json.loads((target_dir / "gbuffer_meta.json").read_text(encoding="utf-8"))
        w, h = int(meta["width"]), int(meta["height"])
        albedo = np.frombuffer((target_dir / "albedo.raw").read_bytes(), dtype=np.uint8).reshape((h, w, 4))
        normal = np.frombuffer((target_dir / "normal.raw").read_bytes(), dtype=np.uint8).reshape((h, w, 4))
        depth_mv = np.frombuffer((target_dir / "depth_motion.raw").read_bytes(), dtype=np.uint8).reshape((h, w, 4))
        mat_id = np.frombuffer((target_dir / "material_id.raw").read_bytes(), dtype=np.uint8).reshape((h, w, 4))
        lm_w, lm_h = int(meta["lightmap_size"][0]), int(meta["lightmap_size"][1])
        lightmap = np.frombuffer((target_dir / "lightmap_ao.raw").read_bytes(), dtype=np.uint8).reshape((lm_h, lm_w, 4))
        return {
            "meta": meta,
            "albedo_rgba": albedo,
            "normal_rgba": normal,
            "depth_motion_rgba": depth_mv,
            "material_id_rgba": mat_id,
            "lightmap_ao_rgba": lightmap,
            "bridge_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        return _run_in(out_dir)
    with tempfile.TemporaryDirectory(prefix="axon_gfx_bridge_") as td:
        return _run_in(Path(td))


CLAYMATION_STYLES = frozenset({"claymation", "clay", "stopmotion", "claymation_diorama"})


def run_e2e_cerebuild_axongfx_sensory(
    style: str = "cyber",
    lens_id: str | None = None,
    width: int = 320,
    height: int = 180,
    save_preview: Path | None = None,
    t_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run the complete CereBuild -> AxonGFX Vulkan -> Sensory Engine v4 + Character Forge pipeline."""
    t0 = time.perf_counter()
    style_key = str(style or "cyber").strip().lower()
    is_clay = style_key in CLAYMATION_STYLES
    resolved_lens = (
        str(lens_id).strip()
        if lens_id
        else ("claymation_macro_tiltshift" if is_clay else "blade_runner_anamorphic")
    )
    stepped_clock_s = (
        math.floor(max(0.0, float(t_seconds)) * 12.0) / 12.0
        if is_clay
        else round(max(0.0, float(t_seconds)), 4)
    )
    hw = run_axongfx_vulkan_frame(style=style, width=width, height=height)
    albedo_rgb = hw["albedo_rgba"][:, :, :3]
    normal_rgb = hw["normal_rgba"][:, :, :3]
    depth_rgb = hw["depth_motion_rgba"][:, :, :3]
    mat_rgb = hw["material_id_rgba"][:, :, :3]

    # 1. Persistent Surface State Atlas (Sensory v4 weather & road wear persistence)
    atlas = PersistentSurfaceStateAtlas(world_id=f"e2e_{style}", grid_size=128, world_radius_m=120.0)
    atlas.apply_rain(intensity=0.72)
    atlas.stamp_tire_drift(0.0, 10.0, radius_m=5.0, strength=0.80)
    surf_state = atlas.sample_state(0.0, 10.0)

    # 2. Sensory v3/v4 Cinematic Optics driven directly by hardware albedo + exact G-buffer depth + material_id_rgba
    sensory_rgb, optics_meta = apply_cinematic_optics_pass(
        albedo_rgb,
        raw_rgb=albedo_rgb,
        depth_motion_rgba=hw["depth_motion_rgba"],
        material_id_rgba=hw["material_id_rgba"],
        lens_id=resolved_lens,
    )

    # 3. Inline Sensory Inference Guard (<2ms edge/chroma verification)
    guard = SensoryInferenceGuard()
    guard_res = guard.evaluate(
        raw_rgb=albedo_rgb,
        sensory_rgb=sensory_rgb,
        material_id_rgba=hw["material_id_rgba"],
        world_id=f"e2e_{style}",
    )

    # 4. Character Forge coupling (Parametric NPC + 52 ARKit Lip-Sync + 2-Bone Foot-IK)
    npc = forge_parametric_character(f"lead_{style}", wardrobe="trenchcoat" if style == "cyber" else "guild_tunic")
    lipsync = phonemes_to_arkit_timeline("Pier Four berth nine manifest is live on the grid.", 2.2, emotion="suspicious", trust_score=0.35)
    knee, ankle = solve_two_bone_ik(np.array([0.0, 0.95, 0.0]), np.array([0.04, 0.10, 0.25]), 0.48, 0.46)

    preview_bytes = 0
    if save_preview is not None:
        save_preview.parent.mkdir(parents=True, exist_ok=True)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", 13)
        except Exception:
            font = ImageFont.load_default()
        panels = [
            ("1. AxonGFX Hardware Albedo", albedo_rgb),
            ("2. Hardware World Normal", normal_rgb),
            ("3. Hardware Depth + MV", depth_rgb),
            ("4. Semantic Material-ID", mat_rgb),
            (f"5. Sensory v4 ({resolved_lens[:14]})", sensory_rgb),
        ]
        tw, th, hdr = width, height, 24
        strip = Image.new("RGB", (tw * len(panels), th + hdr), (10, 13, 22))
        dr = ImageDraw.Draw(strip)
        for idx, (lbl, arr) in enumerate(panels):
            x0 = idx * tw
            strip.paste(Image.fromarray(arr), (x0, hdr))
            dr.text((x0 + 6, 4), lbl, font=font, fill=(253, 224, 71))
        strip.save(save_preview, quality=92)
        preview_bytes = save_preview.stat().st_size

    return {
        "schema": SCHEMA,
        "ok": True,
        "style": style,
        "lens_id": resolved_lens,
        "fps_stepped": 12 if is_clay else 60,
        "stepped_clock_s": stepped_clock_s,
        "hardware_gbuffer": hw["meta"],
        "surface_state_at_road": surf_state,
        "optics_meta": optics_meta,
        "sensory_guard": guard_res,
        "character_forge": {
            "char_id": npc["char_id"],
            "arkit_channels": lipsync["channels"],
            "arkit_frames": len(lipsync["frames"]),
            "foot_ik_ankle_y": round(float(ankle[1]), 4),
            "foot_ik_knee_z": round(float(knee[2]), 4),
        },
        "preview_path": str(save_preview) if save_preview else None,
        "preview_bytes": preview_bytes,
        "total_e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_self_test() -> int:
    prev = Path("/var/lib/axon-forge/media/preview_e2e_cerebuild_axongfx_sensory_v4.jpg")
    res = run_e2e_cerebuild_axongfx_sensory(style="cyber", lens_id="blade_runner_anamorphic", width=320, height=180, save_preview=prev)
    assert res["ok"] is True
    assert int(res["hardware_gbuffer"].get("vertices", 0)) >= 24
    assert int(res["hardware_gbuffer"].get("triangles", 0)) >= 12
    assert int(res["character_forge"]["arkit_channels"]) == 52
    assert prev.is_file() and res["preview_bytes"] > 4000

    clay_prev = Path("/var/lib/axon-forge/media/preview_e2e_cerebuild_claymation_v4.jpg")
    clay_res = run_e2e_cerebuild_axongfx_sensory(style="claymation", width=320, height=180, save_preview=clay_prev, t_seconds=1.13)
    assert clay_res["ok"] is True
    assert clay_res["lens_id"] == "claymation_macro_tiltshift"
    assert clay_res["optics_meta"]["dof_applied"] is True
    assert clay_res["optics_meta"]["fx_tag"] == "claymation_macro_tiltshift"
    assert clay_res["fps_stepped"] == 12
    assert abs(clay_res["stepped_clock_s"] - (13.0 / 12.0)) < 1e-6
    assert clay_prev.is_file() and clay_res["preview_bytes"] > 4000
    print(json.dumps({"cyber": res, "claymation": clay_res}, indent=2, ensure_ascii=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CereBuild -> AxonGFX Vulkan -> Sensory v4 E2E Bridge")
    ap.add_argument("--style", default="cyber")
    ap.add_argument("--lens", default=None)
    ap.add_argument("--t-seconds", type=float, default=0.0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    res = run_e2e_cerebuild_axongfx_sensory(style=args.style, lens_id=args.lens, t_seconds=args.t_seconds)
    print(json.dumps(res, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
