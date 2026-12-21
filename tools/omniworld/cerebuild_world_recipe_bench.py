#!/usr/bin/env python3
"""WorldRecipeBench — CereWorld Blockbuster Art Asset Recipe Benchmark & CI Gate.

Checks all 14 asset-recipe dimensions per world under a media root
(default /var/lib/axon-forge/media), scores each world 0-100, lists the
exact missing assets, and enforces a global blockbuster-parity gate
(score >= 95). Stdlib only.

Usage:
  python3 cerebuild_world_recipe_bench.py --media-dir /var/lib/axon-forge/media \
      --worlds all --out-json /var/lib/axon-forge/telemetry/cereworld_recipe_bench_latest.json
  python3 cerebuild_world_recipe_bench.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.world_recipe_bench/1"
DEFAULT_MEDIA_DIR = "/var/lib/axon-forge/media"
DEFAULT_OUT_JSON = "/var/lib/axon-forge/telemetry/cereworld_recipe_bench_latest.json"
PASS_THRESHOLD = 95

SEASONS = ("spring", "summer", "autumn", "fall", "winter")
BGM_STEMS = ("calm", "explore", "tension", "finale")


def _count(root: Path, subdir: str, pattern: str) -> int:
    d = root / subdir
    return len(list(d.glob(pattern))) if d.is_dir() else 0


def _frac(found: int, required: int) -> float:
    return min(found, required) / required if required else 1.0


def _missing_count(label: str, found: int, required: int) -> list[str]:
    return [f"{label}: have {found}, need {required}"] if found < required else []


def _world_files(media_dir: Path, world_id: str, subdir: str, suffix: str, *, contains: str = "") -> list[Path]:
    """Find files for a world in either per-world subdir (media_dir/<wid>/<subdir>/*) or shared prefixed dir (media_dir/<subdir>/<wid>_*)."""
    hits: list[Path] = []
    sub_per_world = media_dir / world_id / subdir
    if sub_per_world.is_dir():
        hits.extend(sorted(p for p in sub_per_world.glob(f"*{suffix}") if (not contains or contains in p.name.lower())))
    sub_shared = media_dir / subdir
    if sub_shared.is_dir():
        prefix = f"{world_id}_"
        hits.extend(sorted(p for p in sub_shared.glob(f"{prefix}*{suffix}") if (not contains or contains in p.name.lower())))
    # Deduplicate by resolved path
    seen: set[Path] = set()
    out: list[Path] = []
    for p in hits:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _valid_hdr(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.readline(64).startswith(b"#?RADIANCE")
    except OSError:
        return False


def check_world(world_id: str, media_dir: Path) -> dict[str, Any]:
    """Return per-world report: score 0-100, dimensions, missing list."""
    dims: list[dict[str, Any]] = []
    missing: list[str] = []

    def add(key: str, title: str, fraction: float, detail: dict[str, Any], miss: list[str]) -> None:
        dims.append({"key": key, "title": title, "fraction": round(fraction, 4),
                     "passed": fraction >= 1.0, "detail": detail})
        missing.extend(miss)

    # 1. HDRI domes >= 3, valid #?RADIANCE magic
    hdri_files = _world_files(media_dir, world_id, "hdri", ".hdr")
    valid = [p for p in hdri_files if _valid_hdr(p)]
    add("hdri_domes", "360-deg Radiance HDRI domes >= 3", _frac(len(valid), 3),
        {"found": len(valid), "required": 3, "invalid": len(hdri_files) - len(valid)},
        _missing_count("hdri/*.hdr (valid #?RADIANCE)", len(valid), 3))

    # 2. Hero-LOD0 seasonal trees >= 4 across 4 seasons, zero-pink winter
    trees = _world_files(media_dir, world_id, "foliage_lod0", ".glb", contains="_hero_tree_lod0_")
    seasons_found = {s for s in SEASONS if any(s in p.name.lower() for p in trees)}
    if "autumn" in seasons_found:
        seasons_found.discard("fall")
    winter = [p for p in trees if "winter_bare_snow" in p.name.lower()]
    pink = [p.name for p in winter if "pink" in p.name.lower() or "blossom" in p.name.lower()]
    tree_frac = min(_frac(len(trees), 4), _frac(len(seasons_found), 4))
    if pink:
        tree_frac = 0.0
    miss = _missing_count("foliage_lod0/*_hero_tree_lod0_*.glb", len(trees), 4)
    if len(seasons_found) < 4:
        miss.append(f"hero tree seasons: have {sorted(seasons_found)}, need 4 distinct seasons")
    if pink:
        miss.append(f"winter_bare_snow zero-pink violated: {pink}")
    add("hero_trees", "Hero-LOD0 seasonal trees >= 4 across 4 seasons (winter zero-pink)",
        tree_frac, {"found": len(trees), "required": 4, "seasons": sorted(seasons_found),
                    "winter_bare_snow": len(winter), "pink_violations": pink}, miss)

    # 3. Groundcover >= 6
    gc = len(_world_files(media_dir, world_id, "foliage_lod0", ".glb", contains="_groundcover_"))
    add("groundcover", "Groundcover GLBs >= 6", _frac(gc, 6), {"found": gc, "required": 6},
        _missing_count("foliage_lod0/*_groundcover_*.glb", gc, 6))

    # 4. VFX flipbook atlases >= 5 PNG + >= 5 KTX2
    v_png = len(_world_files(media_dir, world_id, "vfx_atlases", ".png"))
    v_ktx = len(_world_files(media_dir, world_id, "vfx_atlases", ".ktx2"))
    add("vfx_atlases", "8x8 VFX flipbook atlases >= 5 PNG + >= 5 KTX2",
        (_frac(v_png, 5) + _frac(v_ktx, 5)) / 2,
        {"png": v_png, "ktx2": v_ktx, "required_each": 5},
        _missing_count("vfx_atlases/*.png", v_png, 5) + _missing_count("vfx_atlases/*.ktx2", v_ktx, 5))

    # 5. PBR deferred decals >= 6 PNG + >= 6 KTX2
    d_png = len(_world_files(media_dir, world_id, "decals", ".png"))
    d_ktx = len(_world_files(media_dir, world_id, "decals", ".ktx2"))
    add("decals", "PBR deferred decals >= 6 PNG + >= 6 KTX2",
        (_frac(d_png, 6) + _frac(d_ktx, 6)) / 2,
        {"png": d_png, "ktx2": d_ktx, "required_each": 6},
        _missing_count("decals/*.png", d_png, 6) + _missing_count("decals/*.ktx2", d_ktx, 6))

    # 6. Tileable PBR trim sheets >= 20 KTX2
    trims = len(_world_files(media_dir, world_id, "ktx2_trims", ".ktx2"))
    add("ktx2_trims", "Tileable PBR trim sheets >= 20 KTX2", _frac(trims, 20),
        {"found": trims, "required": 20}, _missing_count("ktx2_trims/*.ktx2", trims, 20))

    # 7. Biome clutter >= 6
    clutter = len(_world_files(media_dir, world_id, "clutter_kits", ".glb"))
    add("clutter_kits", "Biome storytelling clutter GLBs >= 6", _frac(clutter, 6),
        {"found": clutter, "required": 6}, _missing_count("clutter_kits/*.glb", clutter, 6))

    # 8. Landmarks & walk-in interiors >= 3
    lm = len(_world_files(media_dir, world_id, "landmarks_interiors", ".glb"))
    add("landmarks_interiors", "Hero district landmarks & walk-in interiors >= 3 GLBs",
        _frac(lm, 3), {"found": lm, "required": 3},
        _missing_count("landmarks_interiors/*.glb", lm, 3))

    # 9. Hero-LOD0 vehicle >= 1
    veh = len(_world_files(media_dir, world_id, "vehicles_hero", ".glb"))
    add("vehicles_hero", "Hero-LOD0 vehicle GLB >= 1", _frac(veh, 1),
        {"found": veh, "required": 1}, _missing_count("vehicles_hero/*.glb", veh, 1))

    # 10. Personal-scar before/after pairs >= 6
    scars = len(_world_files(media_dir, world_id, "scars_hero", ".glb"))
    add("scars_hero", "Personal-scar before/after prop pairs >= 6 GLBs", _frac(scars, 6),
        {"found": scars, "required": 6}, _missing_count("scars_hero/*.glb", scars, 6))

    # 11. Wildlife GLBs >= 3 + VAT atlas >= 1 PNG
    w_glb = len(_world_files(media_dir, world_id, "wildlife", ".glb"))
    w_png = len(_world_files(media_dir, world_id, "wildlife", ".png", contains="vat"))
    add("wildlife", "Animated wildlife GLBs >= 3 + wildlife VAT atlas >= 1 PNG",
        (_frac(w_glb, 3) + _frac(w_png, 1)) / 2,
        {"glb": w_glb, "vat_png": w_png, "required_glb": 3, "required_vat_png": 1},
        _missing_count("wildlife/*.glb", w_glb, 3) + _missing_count("wildlife/*vat*.png", w_png, 1))

    # 12. 2D diegetic world map >= 1 PNG
    maps = len(_world_files(media_dir, world_id, "world_maps_2d", ".png"))
    add("world_maps_2d", "2D diegetic world map >= 1 PNG", _frac(maps, 1),
        {"found": maps, "required": 1}, _missing_count("world_maps_2d/*.png", maps, 1))

    # 13. NPC dialogue portraits >= 6 PNG
    portraits = len(_world_files(media_dir, world_id, "npc_portraits", ".png"))
    add("npc_portraits", "Canonical framed NPC dialogue portraits >= 6 PNG",
        _frac(portraits, 6), {"found": portraits, "required": 6},
        _missing_count("npc_portraits/*.png", portraits, 6))

    # 14. Core runtime media: 4 BGM stems + >= 1 3DGS vista (.spz / .splat)
    per_w = media_dir / world_id
    bgm_found = [
        s for s in BGM_STEMS
        if (media_dir / f"bgm_{world_id}_{s}.ogg").is_file()
        or (per_w.is_dir() and list(per_w.rglob(f"bgm_{world_id}_{s}.ogg")))
    ]
    vistas = (
        list(media_dir.glob(f"*{world_id}*.spz"))
        + list(media_dir.glob(f"*{world_id}*.splat"))
        + (list(per_w.rglob("*.spz")) + list(per_w.rglob("*.splat")) if per_w.is_dir() else [])
    )
    add("core_runtime_media", "4 adaptive BGM stems + >= 1 .spz/.splat 3DGS vista",
        (_frac(len(bgm_found), 4) + _frac(len(vistas), 1)) / 2,
        {"bgm_stems": bgm_found, "required_stems": list(BGM_STEMS), "vistas": len(vistas)},
        [f"bgm_{world_id}_{s}.ogg" for s in BGM_STEMS if s not in bgm_found]
        + ([] if vistas else ["3DGS vista: *.spz or *.splat"]))

    score = round(100.0 * sum(d["fraction"] for d in dims) / len(dims), 2)
    return {"world_id": world_id, "path": str(media_dir), "score": score,
            "passed": score >= PASS_THRESHOLD, "dimensions": dims, "missing": missing}


CANONICAL_WORLDS = [
    "aethergate_frontier", "neon_harbor", "sunken_catacombs", "founders_campus",
    "sunset_speedway", "zen_sanctuary", "taste_arena", "chat_sandbox",
]


def _discover_extra_worlds(media_dir: Path) -> set[str]:
    """Discover extra world IDs from canonical asset file patterns (not raw subdir scan)."""
    extra: set[str] = set()
    for p in (media_dir / "world_maps_2d").glob("*_world_map_2d.png") if (media_dir / "world_maps_2d").is_dir() else []:
        extra.add(p.stem.removesuffix("_world_map_2d"))
    for p in (media_dir / "hdri").glob("*_day_360.hdr") if (media_dir / "hdri").is_dir() else []:
        extra.add(p.stem.removesuffix("_day_360"))
    return extra


def discover_worlds(media_dir: Path, worlds_arg: str) -> list[str]:
    if worlds_arg.strip().lower() == "all":
        ids = set(CANONICAL_WORLDS)
        if media_dir.is_dir():
            ids |= _discover_extra_worlds(media_dir)
        return sorted(ids)
    return [w.strip() for w in worlds_arg.split(",") if w.strip()]


def run_bench(media_dir: Path, worlds_arg: str = "all") -> dict[str, Any]:
    worlds = discover_worlds(media_dir, worlds_arg)
    results = [check_world(w, media_dir) for w in worlds]
    overall = round(min((r["score"] for r in results), default=0.0), 2)
    return {"schema": SCHEMA, "media_dir": str(media_dir), "threshold": PASS_THRESHOLD,
            "worlds": results, "overall_score": overall,
            "passed": bool(results) and all(r["passed"] for r in results)}


def _touch(root: Path, rel: str, data: bytes = b"") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _build_passing_world(base: Path, wid: str) -> None:
    for i in range(3):
        _touch(base, f"hdri/dome_{i}.hdr", b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n")
    for season in ("spring", "summer", "autumn", "winter_bare_snow"):
        _touch(base, f"foliage_lod0/{wid}_hero_tree_lod0_{season}.glb")
    for i in range(6):
        _touch(base, f"foliage_lod0/{wid}_groundcover_{i}.glb")
    for i in range(5):
        _touch(base, f"vfx_atlases/vfx_{i}.png"); _touch(base, f"vfx_atlases/vfx_{i}.ktx2")
    for i in range(6):
        _touch(base, f"decals/decal_{i}.png"); _touch(base, f"decals/decal_{i}.ktx2")
    for i in range(20):
        _touch(base, f"ktx2_trims/trim_{i}.ktx2")
    for i in range(6):
        _touch(base, f"clutter_kits/clutter_{i}.glb")
    for i in range(3):
        _touch(base, f"landmarks_interiors/landmark_{i}.glb")
    _touch(base, "vehicles_hero/hero_vehicle.glb")
    for i in range(6):
        _touch(base, f"scars_hero/scar_{i}.glb")
    for i in range(3):
        _touch(base, f"wildlife/wild_{i}.glb")
    _touch(base, "wildlife/wildlife_vat.png")
    _touch(base, "world_maps_2d/world_map.png")
    for i in range(6):
        _touch(base, f"npc_portraits/npc_{i}.png")
    for stem in BGM_STEMS:
        _touch(base, f"bgm_{wid}_{stem}.ogg")
    _touch(base, "vista.spz")


def self_test() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        media = Path(td)
        _build_passing_world(media / "good_world", "good_world")
        (media / "bad_world").mkdir()
        good = check_world("good_world", media)
        bad = check_world("bad_world", media)
        assert good["score"] == 100, f"passing world scored {good['score']}: {good['missing']}"
        assert not good["missing"], good["missing"]
        assert bad["score"] < 50, f"incomplete world scored {bad['score']}"
        assert bad["missing"], "incomplete world must list missing assets"
        assert len(bad["dimensions"]) == 14, len(bad["dimensions"])
        print(f"self-test OK: good_world={good['score']} bad_world={bad['score']} "
              f"missing={len(bad['missing'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Blockbuster Art Asset Recipe Bench")
    ap.add_argument("--media-dir", default=DEFAULT_MEDIA_DIR)
    ap.add_argument("--worlds", default="all", help="comma-separated world ids or 'all'")
    ap.add_argument("--out-json", default=None, help=f"default report: {DEFAULT_OUT_JSON}")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    report = run_bench(Path(args.media_dir), args.worlds)
    for r in report["worlds"]:
        print(f"{r['world_id']}: {r['score']}/100 {'PASS' if r['passed'] else 'FAIL'} "
              f"({len(r['missing'])} missing)")
    print(f"overall: {report['overall_score']}/100 {'PASS' if report['passed'] else 'FAIL'}")
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
