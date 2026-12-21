#!/usr/bin/env python3
"""CereBuild Canonical Hero Identity Lock & 6-Angle Turntable Compiler (`cerebuild_identity_lock.py`).

Binds ONE canonical 3D character or vehicle GLB per world to:
  - A deterministic 6-angle PBR turntable camera manifest (0°, 60°, 120°, 180°, 240°, 300°)
  - A matched Close-Up portrait framing & exact costume/palette hash
  - Relight-only seasonal material overrides (`wetness`, `snow_dust`, `rim_tint` ONLY — forbidding
    geometry or costume swaps across Day/Winter/Night and enforcing `EC >= 0.85`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "cerebuild.identity_lock/1"

CANONICAL_HERO_IDENTITIES: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "hero_id": "kael_warden",
        "kind": "character",
        "canonical_glb": "kael_hero_3d.glb",
        "wardrobe_lock": "olive_khaki_cloak_and_brushed_steel_light_plate",
        "palette_rgb": [[92, 102, 74], [156, 162, 168], [72, 54, 40]],
        "height_m": 1.80,
    },
    "neon_harbor": {
        "hero_id": "vance_detective",
        "kind": "character",
        "canonical_glb": "vance_hero_3d.glb",
        "wardrobe_lock": "wet_charcoal_leather_trenchcoat_slate_trousers",
        "palette_rgb": [[46, 52, 58], [74, 82, 90], [28, 32, 38]],
        "height_m": 1.82,
    },
    "sunken_catacombs": {
        "hero_id": "vesper_delver",
        "kind": "character",
        "canonical_glb": "delver_hero_3d.glb",
        "wardrobe_lock": "forest_green_leather_jerkin_bronze_pauldrons_brown_boots",
        "palette_rgb": [[54, 82, 56], [128, 98, 64], [76, 52, 36]],
        "height_m": 1.78,
    },
    "founders_campus": {
        "hero_id": "cohort_founder",
        "kind": "character",
        "canonical_glb": "founder_hero_3d.glb",
        "wardrobe_lock": "charcoal_bomber_jacket_dark_slate_trousers_white_sneakers",
        "palette_rgb": [[62, 66, 70], [44, 48, 52], [232, 232, 228]],
        "height_m": 1.79,
    },
    "sunset_speedway": {
        "hero_id": "solaris_gt_07",
        "kind": "vehicle",
        "canonical_glb": "vehicle_sunset_speedway_solaris_gt_07.glb",
        "wardrobe_lock": "crimson_metallic_winged_gt_coupe_plate_07_white_roundels",
        "palette_rgb": [[194, 22, 26], [24, 24, 26], [244, 244, 244]],
        "height_m": 1.24,
    },
    "zen_sanctuary": {
        "hero_id": "sora_pilgrim",
        "kind": "character",
        "canonical_glb": "sora_hero_3d.glb",
        "wardrobe_lock": "slate_grey_blue_kimono_dark_hakama_straw_sandals",
        "palette_rgb": [[82, 96, 112], [44, 48, 56], [190, 174, 146]],
        "height_m": 1.74,
    },
    "taste_arena": {
        "hero_id": "chef_challenger",
        "kind": "character",
        "canonical_glb": "chef_hero_3d.glb",
        "wardrobe_lock": "olive_linen_chef_tunic_leather_apron_belt",
        "palette_rgb": [[112, 118, 86], [88, 62, 42], [230, 222, 206]],
        "height_m": 1.76,
    },
    "chat_sandbox": {
        "hero_id": "salon_guest",
        "kind": "character",
        "canonical_glb": "guest_hero_3d.glb",
        "wardrobe_lock": "indigo_haori_over_pleated_grey_hakama_black_tabi",
        "palette_rgb": [[54, 72, 118], [58, 62, 70], [28, 28, 32]],
        "height_m": 1.75,
    },
}


def compile_identity_lock_manifest(world_id: str, out_dir: Path | str | None = None) -> dict[str, Any]:
    """Build a canonical 6-angle turntable + relight-only seasonal material override lock."""
    spec = CANONICAL_HERO_IDENTITIES.get(world_id)
    if spec is None:
        raise ValueError(f"unknown world_id: {world_id}")

    cam_dist = 4.6 if spec["kind"] == "vehicle" else 2.8
    cam_y = 1.45 if spec["kind"] == "vehicle" else 1.35
    turntable_views = []
    for deg in (0, 60, 120, 180, 240, 300):
        rad = math.radians(deg)
        turntable_views.append({
            "angle_deg": deg,
            "camera_pos": [round(math.sin(rad) * cam_dist, 3), cam_y, round(math.cos(rad) * cam_dist, 3)],
            "look_at": [0.0, round(spec["height_m"] * 0.52, 3), 0.0],
        })

    identity_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    manifest = {
        "schema": SCHEMA,
        "ok": True,
        "world_id": world_id,
        "identity_hash": identity_hash,
        **spec,
        "min_edge_corr_invariant": 0.85,
        "forbid_costume_or_chassis_swap": True,
        "closeup_camera": {
            "fov_deg": 38.0,
            "camera_pos": [0.85, round(spec["height_m"] * 0.82, 3), 1.55] if spec["kind"] == "character" else [-2.2, 1.15, 2.8],
            "look_at": [0.0, round(spec["height_m"] * 0.78, 3), 0.0] if spec["kind"] == "character" else [0.0, 0.75, 0.0],
        },
        "turntable_views": turntable_views,
        "seasonal_material_overrides": {
            "day": {"wetness": 0.08, "snow_dust": 0.0, "roughness_mult": 1.0, "rim_tint": [1.0, 0.94, 0.84]},
            "winter": {"wetness": 0.35, "snow_dust": 0.28, "roughness_mult": 0.82, "rim_tint": [0.80, 0.90, 1.0]},
            "night_festival": {"wetness": 0.42, "snow_dust": 0.0, "roughness_mult": 0.74, "rim_tint": [1.0, 0.76, 0.45]},
        },
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        out_p = od / f"identity_lock_{world_id}.json"
        out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest["manifest_path"] = str(out_p)
    return manifest


def verify_cross_panel_identity(manifest: dict[str, Any], observed_hash: str, edge_corr: float) -> dict[str, Any]:
    """Verify a rendered panel preserves canonical identity hash and relight-only EC >= 0.85."""
    hash_ok = observed_hash == manifest.get("identity_hash")
    ec_ok = float(edge_corr) >= float(manifest.get("min_edge_corr_invariant", 0.85))
    return {
        "ok": bool(hash_ok and ec_ok),
        "hash_match": hash_ok,
        "edge_corr": round(float(edge_corr), 4),
        "edge_corr_pass": ec_ok,
    }


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        all_m = [compile_identity_lock_manifest(w, td) for w in sorted(CANONICAL_HERO_IDENTITIES)]
        assert len(all_m) == 8
        ss = next(m for m in all_m if m["world_id"] == "sunset_speedway")
        assert ss["kind"] == "vehicle" and len(ss["turntable_views"]) == 6
        v_ok = verify_cross_panel_identity(ss, ss["identity_hash"], 0.91)
        v_bad = verify_cross_panel_identity(ss, "wrong", 0.91)
        assert v_ok["ok"] and not v_bad["ok"]
    return {"schema": SCHEMA, "ok": True, "worlds_locked": len(all_m), "sample_hash": ss["identity_hash"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="CereBuild Canonical Hero Identity Lock & Turntable Compiler")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
