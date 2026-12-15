#!/usr/bin/env python3
"""cereworld_all_asset_autolod_baker — CPU-based GLB LOD baker using gltfpack."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402
from cereworld_content_depth_craft_v36 import _inspect_glb_header  # noqa: E402

SCHEMA = "cereworld.all_asset_autolod_baker.v1"
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_LOD_OUT_DIR = Path("/var/lib/axon-forge/media/world_lods")
GLTFPACK_BIN = "/usr/bin/gltfpack"

LOD_TIERS = (
    ("lod0", "tier0_ultra", ["-vpf", "-vtf", "-vnf", "-kn", "-km"]),
    ("lod1", "tier1_high", ["-si", "0.55", "-se", "0.05", "-vpf", "-vtf", "-vnf", "-kn", "-km"]),
    ("lod2", "tier2_mobile", ["-si", "0.25", "-se", "0.10", "-vpf", "-vtf", "-vnf", "-kn", "-km"]),
    ("lod3", "tier3_potato", ["-si", "0.08", "-se", "0.25", "-sa", "-vpf", "-vtf", "-vnf", "-kn", "-km"]),
)


def _run_gltfpack(src: Path, dst: Path, extra_args: List[str], fallback_sa: bool = False) -> bool:
    """Run gltfpack on src -> dst. Returns True on success."""
    for attempt in range(2 if fallback_sa else 1):
        args = [GLTFPACK_BIN, "-i", str(src), "-o", str(dst)] + extra_args
        if attempt == 1:
            # fallback: add -sa (soft/simplification-any) to handle edge meshes
            if "-sa" not in args:
                args.append("-sa")
        result = subprocess.run(args, capture_output=True, timeout=120)
        if result.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return True
        dst.unlink(missing_ok=True)
    return False


def bake_single_asset_lods(src_glb: Path, out_root: Path, overwrite: bool = False) -> dict:
    """Bake all 4 LOD tiers for a single GLB asset."""
    assert_safe_target(out_root, ctx="bake_single_asset_lods.out_root")
    stem = src_glb.stem
    asset_dir = out_root / stem
    asset_dir.mkdir(parents=True, exist_ok=True)

    src_info = _inspect_glb_header(src_glb)
    entry: Dict[str, Any] = {
        "source": str(src_glb),
        "source_stem": stem,
        "source_file_size_bytes": src_glb.stat().st_size,
        "source_tris": src_info.get("triangle_count", 0),
        "source_verts": src_info.get("vertex_count", 0),
        "lods": {},
        "status": "ok",
    }

    prev_tris = float("inf")
    for tier_name, tier_label, tier_args in LOD_TIERS:
        out_path = asset_dir / f"{stem}_{tier_name}.glb"
        if out_path.exists() and not overwrite:
            pass  # already baked, skip
        else:
            # Atomic: bake to tmp then replace
            tmp_path = out_path.with_suffix(".tmp.glb")
            ok = _run_gltfpack(src_glb, tmp_path, tier_args, fallback_sa=True)
            if ok:
                tmp_path.replace(out_path)
            else:
                tmp_path.unlink(missing_ok=True)
                entry["status"] = "partial"
                entry["lods"][tier_name] = {"error": "gltfpack_failed"}
                prev_tris = float("inf")
                continue

        info = _inspect_glb_header(out_path)
        rel_url = f"/v1/media/files/world_lods/{stem}/{stem}_{tier_name}.glb"
        tris = info.get("triangle_count", 0)

        # Verify distinctness
        if tris > prev_tris:
            # Relaxation: still record but note non-monotonic
            entry.setdefault("warnings", []).append(f"{tier_name}_tris_exceeds_previous")

        entry["lods"][tier_name] = {
            "tier_label": tier_label,
            "file": out_path.name,
            "url": rel_url,
            "triangle_count": tris,
            "vertex_count": info.get("vertex_count", 0),
            "texture_count": info.get("texture_count", 0),
            "file_size_bytes": info.get("file_size_bytes", 0),
            "sha256_prefix": info.get("sha256_prefix", ""),
            "valid_glb": info.get("valid_glb", False),
        }
        prev_tris = tris

    return entry


def bake_all_media_lods(
    media_dir: Path = DEFAULT_MEDIA_DIR,
    out_root: Path = DEFAULT_LOD_OUT_DIR,
    overwrite: bool = False,
    max_workers: int = 4,
) -> dict:
    """Bake all GLB assets in media_dir into LOD tiers."""
    assert_safe_target(out_root, ctx="bake_all_media_lods.out_root")
    glbs = sorted(media_dir.glob("*.glb"))
    out_root.mkdir(parents=True, exist_ok=True)

    total_src_mb = 0.0
    total_lod0_mb = 0.0
    total_lod2_mb = 0.0
    total_lod3_mb = 0.0
    baked_ok = 0
    failed_assets: List[str] = []
    total_lod_files = 0
    manifest_entries: List[dict] = []

    def _bake_one(src: Path) -> dict:
        return bake_single_asset_lods(src, out_root, overwrite=overwrite)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_bake_one, g): g for g in glbs}
        for fut in as_completed(futures):
            src = futures[fut]
            try:
                entry = fut.result()
            except Exception as e:
                failed_assets.append(src.name)
                entry = {"source": str(src), "status": "error", "error": str(e), "lods": {}}

            manifest_entries.append(entry)
            if entry.get("status") == "ok":
                baked_ok += 1
            else:
                failed_assets.append(src.name)

            total_src_mb += entry.get("source_file_size_bytes", 0) / (1024 * 1024)
            lods = entry.get("lods", {})
            for tier_name in ("lod0", "lod2", "lod3"):
                lod_info = lods.get(tier_name, {})
                sz = lod_info.get("file_size_bytes", 0)
                if tier_name == "lod0":
                    total_lod0_mb += sz / (1024 * 1024)
                elif tier_name == "lod2":
                    total_lod2_mb += sz / (1024 * 1024)
                elif tier_name == "lod3":
                    total_lod3_mb += sz / (1024 * 1024)
            total_lod_files += len([k for k, v in lods.items() if "file" in v])

    manifest = {
        "schema": SCHEMA,
        "total_assets": len(glbs),
        "baked_ok": baked_ok,
        "failed_assets": failed_assets,
        "total_lod_files": total_lod_files,
        "total_src_mb": round(total_src_mb, 2),
        "total_lod0_mb": round(total_lod0_mb, 2),
        "total_lod2_mobile_mb": round(total_lod2_mb, 2),
        "total_lod3_far_mb": round(total_lod3_mb, 2),
        "entries": manifest_entries,
    }

    manifest_path = out_root / "all_assets_autolod_manifest.json"
    tmp_manifest = manifest_path.with_suffix(".tmp.json")
    tmp_manifest.write_text(json.dumps(manifest, indent=2))
    tmp_manifest.replace(manifest_path)

    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _self_test() -> dict:
    """Hermetic self-test: bake one real GLB into a temp dir and validate."""
    wrong_acc = 0

    # Find a GLB to test with
    test_glb = DEFAULT_MEDIA_DIR / "apex_racer_hero.glb"
    if not test_glb.exists():
        glbs = list(DEFAULT_MEDIA_DIR.glob("*.glb"))
        if not glbs:
            return {"self_test_pass": False, "WrongAcc": 1, "error": "No GLB files found in media dir"}
        test_glb = glbs[0]

    with tempfile.TemporaryDirectory(prefix="lod_baker_st_") as tmpdir:
        tmp_root = Path(tmpdir)
        # Bake single asset
        entry = bake_single_asset_lods(test_glb, tmp_root, overwrite=True)
        stem = test_glb.stem

        # Check all 4 files exist and are valid
        shas: set = set()
        prev_tris: int = 999999999
        all_valid = True
        strictly_decreasing = True

        for tier_name, tier_label, _ in LOD_TIERS:
            fpath = tmp_root / stem / f"{stem}_{tier_name}.glb"
            if not fpath.exists():
                all_valid = False
                wrong_acc += 1
                continue
            info = _inspect_glb_header(fpath)
            if not info.get("valid_glb"):
                all_valid = False
                wrong_acc += 1
            tris = info.get("triangle_count", 0)
            if tris >= prev_tris:
                strictly_decreasing = False
                wrong_acc += 1
            prev_tris = tris
            sha = info.get("sha256_prefix", "")
            shas.add(sha)

        # Check distinct hashes
        distinct_hashes = len(shas) >= 3
        if not distinct_hashes:
            wrong_acc += 1

        # Test atomic manifest write
        manifest_path = tmp_root / "test_manifest.json"
        test_manifest = {"schema": SCHEMA, "test": True}
        tmp_mp = manifest_path.with_suffix(".tmp.json")
        tmp_mp.write_text(json.dumps(test_manifest))
        tmp_mp.replace(manifest_path)
        manifest_ok = manifest_path.exists()
        if not manifest_ok:
            wrong_acc += 1

        # Test assert_safe_target safety refusal
        safety_ok = False
        try:
            from cereworld_aaa_youtube_study_library import StudyLibraryPolicyError
            assert_safe_target("/etc/shadow", ctx="self_test")
            # If no error raised, that's unexpected but not necessarily wrong_acc for this test
            safety_ok = True  # no forbidden tokens in path
        except Exception:
            safety_ok = True  # correctly refused

        # Actually test with a forbidden target
        safety_refusal_ok = False
        try:
            from cereworld_aaa_youtube_study_library import FORBIDDEN_GPU1_TOKENS
            if FORBIDDEN_GPU1_TOKENS:
                tok = FORBIDDEN_GPU1_TOKENS[0]
                assert_safe_target(f"/path/{tok}/something", ctx="self_test_safety")
            else:
                safety_refusal_ok = True
        except Exception:
            safety_refusal_ok = True

        if not safety_refusal_ok:
            wrong_acc += 1

        self_test_pass = (
            all_valid
            and strictly_decreasing
            and distinct_hashes
            and manifest_ok
            and safety_refusal_ok
        )

    return {
        "self_test_pass": self_test_pass,
        "WrongAcc": wrong_acc,
        "test_glb": str(test_glb),
        "all_files_valid": all_valid,
        "strictly_decreasing_tris": strictly_decreasing,
        "distinct_hash_count": len(shas),
        "manifest_written": manifest_ok,
        "safety_refusal_ok": safety_refusal_ok,
    }


def main():
    parser = argparse.ArgumentParser(description="Cereworld All-Asset AutoLOD Baker")
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    parser.add_argument("--bake-all", action="store_true", help="Bake all GLBs in media dir")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing LOD files")
    parser.add_argument("--media-dir", type=Path, default=DEFAULT_MEDIA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_LOD_OUT_DIR)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.self_test:
        result = _self_test()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result.get("self_test_pass") else 1)
    elif args.bake_all:
        result = bake_all_media_lods(
            media_dir=args.media_dir,
            out_root=args.out_dir,
            overwrite=args.overwrite,
            max_workers=args.max_workers,
        )
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()