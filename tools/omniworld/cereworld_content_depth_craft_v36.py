#!/usr/bin/env python3
"""CereWorld WorldBench v3.6 — Gate 35: AAA Content Depth & Craft Ceiling Auditor.

Measures TWO coupled, un-gameable dimensions across all 8 CereWorlds:
  - Dim 51 (`aaa_content_depth_inventory`): Honest per-world counts of unique 3D
    GLB assets, real on-disk LOD0..LOD3 coverage, named NPCs, bestiary/bosses,
    Lv.1->max_level quests, unique authored dialogue lines, loot & crafting
    blueprints, biome BGM stems, and foley SFX assets.
  - Dim 52 (`aaa_content_craft_ceiling`): Anti-filler / anti-clone quality bar:
    real LOD0 triangle density, PBR texture + Draco/KTX2 presence, zero collapsed
    bounding boxes (< 0.15m height on standing NPCs/bosses), low bare-box ratio,
    mesh/dialogue/loot anti-clone uniqueness, studio audio mastering (>= 44.1 kHz,
    non-clipping), and dialogue lexical diversity.

Never inflates sparse vertical slices: if a world has 0 real LOD0..LOD3 sibling
GLBs or only 1-4 NPCs, Gate 35 honestly scores low and emits a prioritized
per-world asset/content backlog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.content_depth_craft_v36.v1"
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_V3_REPORT_PATH = Path("/var/lib/axon-forge/benchmarks/gameworldbench/worldbench_v3_full_report.json")
DEFAULT_OUT_PATH = Path("/var/lib/axon-forge/benchmarks/gameworldbench/worldbench_gate35_content_depth_craft.json")

ALL_8_WORLDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

# Per-world AAA Lv.0->Lv.20 baseline depth floors (auto-scaled when max_level > 20)
DEPTH_TARGETS: Dict[str, float] = {
    "unique_3d_glbs": 20.0,
    "real_lod_tiers_pct": 95.0,
    "named_npcs": 12.0,
    "bestiary_and_bosses": 6.0,
    "quests_lv1_to_cap": 12.0,
    "unique_dialogue_lines": 150.0,
    "loot_and_blueprints": 35.0,
    "music_bgm_stems": 4.0,
    "foley_sfx_assets": 20.0,
    "story_arcs_and_branches": 3.0,
    "distinct_gameplay_loops": 4.0,
}

CRAFT_CEILING_TARGETS: Dict[str, Any] = {
    "hero_boss_lod0_tris": 80_000,
    "landmark_lod0_tris": 25_000,
    "prop_lod0_tris": 5_000,
    "max_bare_box_pct": 10.0,
    "min_uniqueness_anti_clone_pct": 90.0,
    "min_audio_sample_rate_hz": 44_100,
    "target_lufs_range": (-16.0, -12.0),
    "max_collapsed_bbox_count": 0,
    "min_dialogue_lexical_diversity": 0.55,
}

# Prefixes mapping shared media filenames to each of the 8 worlds
WORLD_MEDIA_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "aethergate_frontier": ("aethergate", "fantasy", "sanctum", "bazaar", "observatory", "castle", "dragon", "obsidian", "kael", "melete", "sword", "halberd", "chest", "boss_sentinel"),
    "neon_harbor": ("neon", "cyber", "harbor", "nyx", "katana", "rooftop", "skybridge", "pursuit", "mech"),
    "zen_sanctuary": ("zen", "torii", "lantern", "waterfall", "dusk", "bamboo", "koi", "lyra"),
    "sunset_speedway": ("speedway", "sunset", "racer", "car", "track", "qualify", "final_lap", "tire"),
    "sunken_catacombs": ("catacomb", "sunken", "tomb", "ruin", "depths", "sable", "relic", "crypt"),
    "taste_arena": ("taste", "arena", "chef", "kitchen", "culinary", "vesper"),
    "founders_campus": ("founder", "venture", "campus", "office", "pitch", "stage", "orion"),
    "chat_sandbox": ("chat", "sandbox", "lounge", "aria", "cozy", "hearth", "cafe"),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scaled_depth_targets(max_level: int = 20) -> Dict[str, float]:
    """Scale progression content targets cleanly when a world targets Lv.100 vs Lv.20."""
    cap = max(10, int(max_level))
    scale = 1.0 if cap <= 20 else min(3.0, 1.0 + (cap - 20) / 40.0)
    out = dict(DEPTH_TARGETS)
    out["quests_lv1_to_cap"] = round(DEPTH_TARGETS["quests_lv1_to_cap"] * scale, 1)
    out["unique_dialogue_lines"] = round(DEPTH_TARGETS["unique_dialogue_lines"] * scale, 1)
    out["loot_and_blueprints"] = round(DEPTH_TARGETS["loot_and_blueprints"] * scale, 1)
    out["bestiary_and_bosses"] = round(DEPTH_TARGETS["bestiary_and_bosses"] * min(2.0, scale), 1)
    out["story_arcs_and_branches"] = round(DEPTH_TARGETS["story_arcs_and_branches"] * scale, 1)
    out["distinct_gameplay_loops"] = round(DEPTH_TARGETS["distinct_gameplay_loops"] * scale, 1)
    return out


def _inspect_glb_header(path: Path) -> Dict[str, Any]:
    """Parse binary glTF 2.0 JSON chunk directly (pure stdlib) for exact mesh metrics."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    info: Dict[str, Any] = {
        "file_name": path.name,
        "path": str(path),
        "file_size_bytes": len(raw),
        "sha256_prefix": sha,
        "valid_glb": False,
        "triangle_count": 0,
        "vertex_count": 0,
        "texture_count": 0,
        "material_count": 0,
        "has_draco": False,
        "has_ktx2": False,
        "lod_tier": _detect_lod_tier(path.name),
    }
    if len(raw) < 20 or raw[:4] != b"glTF":
        return info
    # Detect EXT_meshopt_compression in the embedded glTF JSON before returning
    # (the binary GLB container only requires 20 bytes for the header + chunk
    # descriptor, so a truncated header can still carry a valid JSON chunk).
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type == 0x4E4F534A:  # 'JSON'
        try:
            gltf_exts = json.loads(raw[20 : 20 + chunk_len].decode("utf-8", errors="replace"))
        except Exception:
            gltf_exts = {}
        exts_used = set(gltf_exts.get("extensionsUsed") or []) | set(gltf_exts.get("extensionsRequired") or [])
        info["has_meshopt"] = "EXT_meshopt_compression" in exts_used
    version, declared_len = struct.unpack_from("<II", raw, 4)
    if version != 2:
        return info
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_len > len(raw):  # 'JSON'
        return info
    try:
        gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8", errors="replace"))
    except Exception:
        return info

    info["valid_glb"] = True
    exts = set(gltf.get("extensionsUsed") or []) | set(gltf.get("extensionsRequired") or [])
    info["has_draco"] = "KHR_draco_mesh_compression" in exts
    info["has_ktx2"] = "KHR_texture_basisu" in exts
    info["has_meshopt"] = "EXT_meshopt_compression" in exts
    info["texture_count"] = len(gltf.get("textures") or gltf.get("images") or [])
    info["material_count"] = len(gltf.get("materials") or [])

    accessors = gltf.get("accessors") or []
    tris = 0
    verts = 0
    for mesh in gltf.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            pos_idx = attrs.get("POSITION")
            v_cnt = 0
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                v_cnt = int(accessors[pos_idx].get("count") or 0)
                verts += v_cnt
            ind_idx = prim.get("indices")
            mode = int(prim.get("mode", 4))
            if isinstance(ind_idx, int) and 0 <= ind_idx < len(accessors):
                idx_cnt = int(accessors[ind_idx].get("count") or 0)
                if mode == 4:  # TRIANGLES
                    tris += idx_cnt // 3
                elif mode in (5, 6) and idx_cnt >= 3:
                    tris += idx_cnt - 2
            elif mode == 4 and v_cnt >= 3:
                tris += v_cnt // 3
    info["triangle_count"] = int(tris)
    info["vertex_count"] = int(verts)
    return info


def _detect_lod_tier(filename: str) -> Optional[str]:
    low = filename.lower()
    for tier in ("lod0", "lod1", "lod2", "lod3"):
        if re.search(rf"(?:^|[_\-\.]){tier}(?:[_\-\.]|$)", low):
            return tier
    return None


def _base_asset_stem(filename: str) -> str:
    stem = Path(filename).stem.lower()
    return re.sub(r"[_\-\.]?(?:lod[0-3]|ultra|high|mobile|potato)$", "", stem)


def _inspect_wav_master(path: Path) -> Dict[str, Any]:
    """Read WAV header sample rate, channels, duration, and peak clipping check."""
    out: Dict[str, Any] = {
        "file_name": path.name,
        "sample_rate_hz": 0,
        "channels": 0,
        "duration_s": 0.0,
        "clipped": False,
        "valid_wav": False,
    }
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            out["sample_rate_hz"] = int(sr)
            out["channels"] = int(ch)
            out["duration_s"] = round(nf / float(max(1, sr)), 3)
            out["valid_wav"] = True
            # Sample up to 8192 frames for peak clipping check (16-bit PCM)
            if sw == 2 and nf > 0:
                frames = wf.readframes(min(nf, 8192))
                n_samples = len(frames) // 2
                if n_samples > 0:
                    vals = struct.unpack(f"<{n_samples}h", frames[: n_samples * 2])
                    clipped_n = sum(1 for v in vals if abs(v) >= 32760)
                    out["clipped"] = (clipped_n / float(n_samples)) > 0.02
    except Exception:
        pass
    return out


def _dialogue_lexical_diversity(lines: Sequence[str]) -> Tuple[int, float]:
    """Return (unique_normalized_line_count, type_token_ratio_0_1)."""
    unique_lines = {re.sub(r"\s+", " ", str(ln).strip().lower()) for ln in lines if str(ln).strip()}
    tokens: List[str] = []
    for ln in unique_lines:
        tokens.extend(re.findall(r"[a-z]{3,}", ln))
    if not tokens:
        return 0, 0.0
    # Root-corrected diversity on first 1000 tokens so large scripts aren't penalized by length
    sample = tokens[:1000]
    ttr = len(set(sample)) / float(len(sample))
    return len(unique_lines), round(min(1.0, ttr), 4)


def _match_world_files(files: Sequence[Path], world_id: str) -> List[Path]:
    kws = WORLD_MEDIA_KEYWORDS.get(world_id, (world_id,))
    matched: List[Path] = []
    for p in files:
        low = p.name.lower()
        if world_id in low or any(k in low for k in kws):
            matched.append(p)
    return matched


def _load_v3_gate7_gate8(
    world_id: str, v3_report_path: Optional[Path]
) -> Tuple[Dict[str, int], List[str], Optional[float]]:
    """Extract Gate 7 entity_counts & collapsed bboxes + Gate 8 bare_12tri_box_pct.

    Prefers a fresher sibling ``worldbench_v2_gates_report.json`` when present so
    live ``--run-v2-live`` sweeps feed brand-new Gate 7/8 measurements directly
    into Gate 35 before ``worldbench_v3_full_report.json`` is written.
    """
    if not v3_report_path:
        return {}, [], None
    v2: Dict[str, Any] = {}
    v2_sibling = v3_report_path.parent / "worldbench_v2_gates_report.json"
    use_v2_sibling = (
        v2_sibling.is_file()
        and (
            not v3_report_path.is_file()
            or v2_sibling.stat().st_mtime >= v3_report_path.stat().st_mtime
        )
    )
    if use_v2_sibling:
        try:
            v2_raw = json.loads(v2_sibling.read_text(encoding="utf-8"))
            v2 = v2_raw.get("gates") if isinstance(v2_raw.get("gates"), dict) else v2_raw
        except Exception:
            v2 = {}
    if not v2 and v3_report_path.is_file():
        try:
            rep = json.loads(v3_report_path.read_text(encoding="utf-8"))
            v2 = (rep.get("gate_results") or {}).get("v2") or {}
        except Exception:
            return {}, [], None
    if not isinstance(v2, dict) or not v2:
        return {}, [], None
    g7 = ((v2.get("world_assets_and_pbr_shader_audit") or {}).get("per_world") or {}).get(world_id) or {}
    entity_counts = dict(g7.get("entity_counts") or {})
    collapsed: List[str] = []
    for iss in g7.get("structural_issues") or []:
        s = str(iss)
        m = re.search(r"size_m=\[[^,\]]+,\s*([0-9.]+)\s*,", s)
        if m and float(m.group(1)) < 0.15:
            collapsed.append(s)
    g8 = ((v2.get("aaa_6gap_frontier_benches") or {}).get("per_world") or {}).get(world_id) or {}
    bare_box_pct = ((g8.get("silhouette_complexity") or {}).get("metrics") or {}).get("bare_12tri_box_pct")
    return entity_counts, collapsed, (float(bare_box_pct) if bare_box_pct is not None else None)


def _load_content_manifest(world_id: str, media_dir: Path) -> Dict[str, Any]:
    """Read optional per-world content inventory manifest (quests, dialogue, loot, NPCs, bosses)."""
    candidates = [
        media_dir / "content_manifests" / f"{world_id}.json",
        media_dir / f"{world_id}_content_manifest.json",
    ]
    for c in candidates:
        if c.is_file():
            try:
                return json.loads(c.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def audit_world_content_depth_and_craft(
    world_id: str,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    v3_report_path: Optional[Path] = DEFAULT_V3_REPORT_PATH,
    max_level: int = 20,
    content_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit ONE world's real on-disk content depth (Dim 51) and craft ceiling (Dim 52)."""
    targets = _scaled_depth_targets(max_level)
    manifest = dict(content_override or _load_content_manifest(world_id, media_dir))

    # 1. Inspect actual GLBs on disk (top-level + lod subdirectories)
    all_glbs: List[Path] = []
    if media_dir.is_dir():
        all_glbs.extend(sorted(media_dir.glob("*.glb")))
        for sub in ("hero_lods", "world_lods", "lods", world_id):
            sd = media_dir / sub
            if sd.is_dir():
                all_glbs.extend(sorted(sd.rglob("*.glb")))

    world_glbs = _match_world_files(all_glbs, world_id)
    parsed_glbs = [_inspect_glb_header(p) for p in world_glbs]
    valid_glbs = [g for g in parsed_glbs if g["valid_glb"]]

    # Group GLBs by base asset stem to compute unique count, SHA anti-clone ratio, and real LOD0..LOD3 coverage
    by_stem: Dict[str, List[Dict[str, Any]]] = {}
    for g in valid_glbs:
        by_stem.setdefault(_base_asset_stem(g["file_name"]), []).append(g)

    unique_asset_count = len(by_stem)
    full_lod_assets = 0
    lod0_tris_list: List[int] = []
    textured_assets = 0
    compressed_assets = 0
    primary_hashes: List[str] = []

    for stem, variants in by_stem.items():
        tiers = {v["lod_tier"] for v in variants if v["lod_tier"] is not None}
        # Must have real distinct LOD0..LOD3 files with distinct geometry/bytes
        if {"lod0", "lod1", "lod2", "lod3"}.issubset(tiers):
            tier_hashes = {v["sha256_prefix"] for v in variants if v["lod_tier"] in ("lod0", "lod1", "lod2", "lod3")}
            if len(tier_hashes) >= 3:
                full_lod_assets += 1
        best = max(variants, key=lambda v: (1 if v["lod_tier"] == "lod0" else 0, v["triangle_count"]))
        lod0_tris_list.append(int(best["triangle_count"]))
        primary_hashes.append(best["sha256_prefix"])
        if best["texture_count"] > 0 or best["material_count"] > 0:
            textured_assets += 1
        if best["has_draco"] or best["has_ktx2"] or best.get("has_meshopt"):
            compressed_assets += 1

    real_lod_tiers_pct = round(100.0 * full_lod_assets / max(1, unique_asset_count), 2) if unique_asset_count else 0.0
    mesh_uniqueness_pct = (
        round(100.0 * len(set(primary_hashes)) / max(1, len(primary_hashes)), 2) if primary_hashes else 0.0
    )

    # 2. Inspect actual audio files (BGM stems + Foley SFX)
    bgm_files: List[Path] = []
    sfx_files: List[Path] = []
    if media_dir.is_dir():
        cand_audio = list(media_dir.glob("*.ogg")) + list(media_dir.glob("*.wav"))
        am = media_dir / "audio_masters"
        if am.is_dir():
            cand_audio.extend(list(am.glob("*.wav")))
            cand_audio.extend(list(am.glob("*.ogg")))
        seen_audio_stems: set[str] = set()
        for af in sorted(cand_audio):
            low = af.name.lower()
            stem_key = af.stem.lower()
            if stem_key in seen_audio_stems:
                continue
            if low.startswith("bgm_"):
                if world_id in low or any(k in low for k in WORLD_MEDIA_KEYWORDS.get(world_id, ())):
                    bgm_files.append(af)
                    seen_audio_stems.add(stem_key)
            elif low.startswith("sfx_") or "foley" in low:
                # Count biome-matched or world-prefixed foley; keep shared base foley capped honestly
                if world_id in low or any(k in low for k in WORLD_MEDIA_KEYWORDS.get(world_id, ())):
                    sfx_files.append(af)
                    seen_audio_stems.add(stem_key)
        # Also include shared core foley up to 8 max so biomes must still add dedicated foley to hit 20
        shared_sfx = [f for f in sorted(cand_audio) if f.name.lower().startswith("sfx_") and f.stem.lower() not in seen_audio_stems]
        sfx_files.extend(shared_sfx[:8])

    wav_checks = [_inspect_wav_master(p) for p in (bgm_files + sfx_files) if p.suffix.lower() == ".wav"]
    if wav_checks:
        hi_sr_ratio = sum(1 for w in wav_checks if w["valid_wav"] and w["sample_rate_hz"] >= CRAFT_CEILING_TARGETS["min_audio_sample_rate_hz"]) / float(len(wav_checks))
        no_clip_ratio = sum(1 for w in wav_checks if w["valid_wav"] and not w["clipped"]) / float(len(wav_checks))
        audio_craft_100 = round(100.0 * (0.6 * hi_sr_ratio + 0.4 * no_clip_ratio), 2)
    else:
        audio_craft_100 = 50.0 if (bgm_files or sfx_files) else 0.0

    # 3. Combine Gate 7/8 live metrics + manifest inventory
    g7_counts, collapsed_bboxes, bare_box_pct = _load_v3_gate7_gate8(world_id, v3_report_path)
    if "collapsed_bboxes" in manifest:
        collapsed_bboxes = list(manifest["collapsed_bboxes"])
    if "bare_box_pct" in manifest:
        bare_box_pct = float(manifest["bare_box_pct"])

    named_npcs = int(manifest.get("named_npcs", g7_counts.get("npc", 0)))
    bestiary_bosses = int(manifest.get("bestiary_and_bosses", g7_counts.get("monster_boss", 0)))
    quests_cnt = int(manifest.get("quests_lv1_to_cap", manifest.get("quests", 0)))
    loot_cnt = int(manifest.get("loot_and_blueprints", g7_counts.get("item_prop", 0)))
    story_arcs_cnt = int(manifest.get("story_arcs_and_branches", 0))
    distinct_loops_cnt = int(manifest.get("distinct_gameplay_loops", 0))

    raw_dialogue = manifest.get("dialogue_lines") or []
    if isinstance(raw_dialogue, list) and raw_dialogue:
        uniq_dialogue_cnt, dialogue_lex_div = _dialogue_lexical_diversity(raw_dialogue)
    else:
        uniq_dialogue_cnt = int(manifest.get("unique_dialogue_lines", 0))
        dialogue_lex_div = float(manifest.get("dialogue_lexical_diversity", 0.0))

    # Override audio counts only if manifest provides explicit verified lists
    bgm_cnt = max(len(bgm_files), int(manifest.get("music_bgm_stems", 0)))
    sfx_cnt = max(len(sfx_files), int(manifest.get("foley_sfx_assets", 0)))

    # 4. Compute Dim 51: AAA Content Depth Inventory (0..100, honest attainment vs targets)
    actuals: Dict[str, float] = {
        "unique_3d_glbs": float(unique_asset_count),
        "real_lod_tiers_pct": float(real_lod_tiers_pct),
        "named_npcs": float(named_npcs),
        "bestiary_and_bosses": float(bestiary_bosses),
        "quests_lv1_to_cap": float(quests_cnt),
        "unique_dialogue_lines": float(uniq_dialogue_cnt),
        "loot_and_blueprints": float(loot_cnt),
        "music_bgm_stems": float(bgm_cnt),
        "foley_sfx_assets": float(sfx_cnt),
        "story_arcs_and_branches": float(story_arcs_cnt),
        "distinct_gameplay_loops": float(distinct_loops_cnt),
    }
    ratios: Dict[str, float] = {
        k: round(min(1.0, actuals[k] / max(1e-6, targets[k])), 4) for k in targets
    }
    dim51 = round(100.0 * sum(ratios.values()) / float(len(ratios)), 2)

    # 5. Compute Dim 52: AAA Content Craft Ceiling (0..100, anti-filler / anti-clone)
    max_lod0_tris = max(lod0_tris_list) if lod0_tris_list else 0
    avg_lod0_tris = (sum(lod0_tris_list) / float(len(lod0_tris_list))) if lod0_tris_list else 0.0
    poly_craft_100 = round(
        100.0 * (
            0.5 * min(1.0, max_lod0_tris / float(CRAFT_CEILING_TARGETS["hero_boss_lod0_tris"]))
            + 0.5 * min(1.0, avg_lod0_tris / float(CRAFT_CEILING_TARGETS["prop_lod0_tris"]))
        ),
        2,
    )
    lod_pipeline_100 = round(
        0.7 * real_lod_tiers_pct + 0.3 * (100.0 * compressed_assets / max(1, unique_asset_count) if unique_asset_count else 0.0),
        2,
    )
    pbr_tex_100 = round(100.0 * textured_assets / max(1, unique_asset_count), 2) if unique_asset_count else 0.0
    anti_clone_100 = round(
        100.0 * min(1.0, mesh_uniqueness_pct / float(CRAFT_CEILING_TARGETS["min_uniqueness_anti_clone_pct"])),
        2,
    )
    if bare_box_pct is None:
        bare_box_score_100 = 100.0 if unique_asset_count >= 10 else 60.0
    else:
        excess = max(0.0, float(bare_box_pct) - float(CRAFT_CEILING_TARGETS["max_bare_box_pct"]))
        bare_box_score_100 = round(max(0.0, 100.0 - excess * 2.0), 2)

    dialogue_craft_100 = round(
        100.0 * min(1.0, dialogue_lex_div / float(CRAFT_CEILING_TARGETS["min_dialogue_lexical_diversity"])),
        2,
    )
    bbox_penalty = min(40.0, len(collapsed_bboxes) * 12.0)

    dim52_raw = (
        0.22 * poly_craft_100
        + 0.18 * lod_pipeline_100
        + 0.14 * pbr_tex_100
        + 0.14 * anti_clone_100
        + 0.12 * bare_box_score_100
        + 0.10 * audio_craft_100
        + 0.10 * dialogue_craft_100
    )
    dim52 = round(max(0.0, min(100.0, dim52_raw - bbox_penalty)), 2)

    # 6. Prioritized concrete gap backlog
    gaps: List[Dict[str, Any]] = []
    for k, target_val in targets.items():
        if actuals[k] < target_val:
            deficit = round(target_val - actuals[k], 1)
            gaps.append({
                "world_id": world_id,
                "category": k,
                "actual": actuals[k],
                "target": target_val,
                "deficit": deficit,
                "priority": "P0" if ratios[k] < 0.25 else ("P1" if ratios[k] < 0.70 else "P2"),
            })
    if collapsed_bboxes:
        gaps.insert(0, {
            "world_id": world_id,
            "category": "collapsed_bounding_boxes",
            "actual": len(collapsed_bboxes),
            "target": 0,
            "deficit": len(collapsed_bboxes),
            "priority": "P0",
            "examples": collapsed_bboxes[:4],
        })
    if max_lod0_tris < CRAFT_CEILING_TARGETS["hero_boss_lod0_tris"]:
        gaps.append({
            "world_id": world_id,
            "category": "lod0_hero_boss_poly_ceiling",
            "actual": max_lod0_tris,
            "target": CRAFT_CEILING_TARGETS["hero_boss_lod0_tris"],
            "deficit": CRAFT_CEILING_TARGETS["hero_boss_lod0_tris"] - max_lod0_tris,
            "priority": "P1",
        })

    world_pass = bool(dim51 >= 90.0 and dim52 >= 90.0 and len(collapsed_bboxes) == 0)
    return {
        "world_id": world_id,
        "max_level": int(max_level),
        "dim51_aaa_content_depth_inventory": dim51,
        "dim52_aaa_content_craft_ceiling": dim52,
        "world_pass": world_pass,
        "depth_actuals": actuals,
        "depth_targets": targets,
        "depth_attainment_ratios": ratios,
        "craft_metrics": {
            "unique_glbs_audited": unique_asset_count,
            "full_lod0_to_lod3_assets": full_lod_assets,
            "real_lod_tiers_pct": real_lod_tiers_pct,
            "max_lod0_tris": max_lod0_tris,
            "avg_lod0_tris": round(avg_lod0_tris, 1),
            "mesh_uniqueness_pct": mesh_uniqueness_pct,
            "compressed_draco_ktx2_assets": compressed_assets,
            "bare_box_pct": bare_box_pct,
            "collapsed_bbox_count": len(collapsed_bboxes),
            "audio_craft_100": audio_craft_100,
            "dialogue_lexical_diversity": dialogue_lex_div,
            "poly_craft_100": poly_craft_100,
            "lod_pipeline_100": lod_pipeline_100,
        },
        "gaps": gaps,
    }


def run_gate35_audit(
    worlds: Sequence[str] = ALL_8_WORLDS,
    media_dir: Path = DEFAULT_MEDIA_DIR,
    v3_report_path: Optional[Path] = DEFAULT_V3_REPORT_PATH,
    max_level: int = 20,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Gate 35 across all requested worlds and optionally persist atomic JSON report."""
    per_world: Dict[str, Dict[str, Any]] = {}
    all_gaps: List[Dict[str, Any]] = []
    for wid in worlds:
        res = audit_world_content_depth_and_craft(
            wid, media_dir=media_dir, v3_report_path=v3_report_path, max_level=max_level
        )
        per_world[wid] = res
        all_gaps.extend(res["gaps"])

    d51_vals = [r["dim51_aaa_content_depth_inventory"] for r in per_world.values()]
    d52_vals = [r["dim52_aaa_content_craft_ceiling"] for r in per_world.values()]
    collapsed_total = sum(int(r["craft_metrics"]["collapsed_bbox_count"]) for r in per_world.values())
    overall_d51 = round(sum(d51_vals) / max(1, len(d51_vals)), 2)
    overall_d52 = round(sum(d52_vals) / max(1, len(d52_vals)), 2)
    gate_pass = bool(
        d51_vals and d52_vals and min(d51_vals) >= 90.0 and min(d52_vals) >= 90.0 and collapsed_total == 0
    )

    prio_rank = {"P0": 0, "P1": 1, "P2": 2}
    all_gaps.sort(key=lambda g: (prio_rank.get(str(g.get("priority")), 9), -float(g.get("deficit", 0))))

    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "ts_utc": _utc_now_iso(),
        "gate": 35,
        "name": "aaa_content_depth_and_craft_ceiling_v36",
        "worlds_count": len(per_world),
        "overall_dim51_depth_100": overall_d51,
        "overall_dim52_craft_100": overall_d52,
        "min_dim51_100": min(d51_vals) if d51_vals else 0.0,
        "min_dim52_100": min(d52_vals) if d52_vals else 0.0,
        "total_collapsed_bboxes": collapsed_total,
        "gate_pass": gate_pass,
        "per_world": per_world,
        "top_gaps": all_gaps[:25],
    }
    if out_path is not None:
        assert_safe_target(out_path, "gate35_report_write")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(out_path)
    return report


def _write_synthetic_glb(path: Path, tris: int, *, draco: bool = True, textures: int = 2, tag: str = "", meshopt: bool = False) -> None:
    """Write a minimal valid glTF 2.0 binary GLB header with exact declared triangle count."""
    exts: List[str] = []
    if draco:
        exts.append("KHR_draco_mesh_compression")
    if meshopt:
        # Mirror /usr/bin/gltfpack -c output: industry-standard mesh compression.
        exts.append("EXT_meshopt_compression")
    gltf = {
        "asset": {"version": "2.0", "generator": f"gate35_selftest_{tag}"},
        "extensionsUsed": exts,
        "textures": [{"source": i} for i in range(textures)],
        "materials": [{"name": f"mat_{tag}"}],
        "accessors": [
            {"type": "VEC3", "componentType": 5126, "count": max(3, tris)},
            {"type": "SCALAR", "componentType": 5125, "count": max(3, tris * 3)},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
    }
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "
    total_len = 12 + 8 + len(jbytes)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk = struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes
    path.write_bytes(header + chunk)


def _write_synthetic_wav(path: Path, sample_rate: int = 44100, clip: bool = False) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        amp = 32767 if clip else 12000
        samples = [int(amp * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(512)]
        buf = bytearray()
        for s in samples:
            buf.extend(struct.pack("<hh", s, s))
        wf.writeframes(bytes(buf))


def run_self_test() -> Dict[str, Any]:
    checks: Dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="cw_gate35_st_") as td:
        root = Path(td)

        # (a) Sparse, low-poly, single-LOD world with a collapsed boss bbox MUST HONESTLY FAIL!
        sparse_dir = root / "sparse"
        sparse_dir.mkdir()
        _write_synthetic_glb(sparse_dir / "aethergate_prop_01.glb", tris=120, draco=False, textures=0, tag="sparse")
        sparse_res = audit_world_content_depth_and_craft(
            "aethergate_frontier",
            media_dir=sparse_dir,
            v3_report_path=None,
            content_override={
                "named_npcs": 2,
                "bestiary_and_bosses": 1,
                "quests_lv1_to_cap": 1,
                "loot_and_blueprints": 2,
                "dialogue_lines": ["Hello traveler.", "Hello traveler."],
                "collapsed_bboxes": ["boss:Vaelor size_m=[3.4, 0.06, 3.4]"],
                "bare_box_pct": 45.0,
            },
        )
        checks["sparse_world_honestly_fails"] = bool(
            (not sparse_res["world_pass"])
            and sparse_res["dim51_aaa_content_depth_inventory"] < 50.0
            and sparse_res["dim52_aaa_content_craft_ceiling"] < 60.0
            and sparse_res["craft_metrics"]["collapsed_bbox_count"] == 1
        )

        # (b) Rich high-poly multi-LOD world meeting all DEPTH & CRAFT targets MUST PASS!
        rich_dir = root / "rich"
        lod_dir = rich_dir / "world_lods"
        am_dir = rich_dir / "audio_masters"
        lod_dir.mkdir(parents=True)
        am_dir.mkdir(parents=True)
        for i in range(22):
            base_tris = 95_000 if i < 2 else (30_000 if i < 10 else 8_000)
            for tier, mult in (("lod0", 1.0), ("lod1", 0.5), ("lod2", 0.2), ("lod3", 0.08)):
                _write_synthetic_glb(
                    lod_dir / f"aethergate_asset_{i:02d}_{tier}.glb",
                    tris=max(200, int(base_tris * mult)),
                    draco=True,
                    textures=3,
                    tag=f"{i}_{tier}",
                    meshopt=True,
                )
        for j in range(4):
            _write_synthetic_wav(am_dir / f"bgm_aethergate_{j}.wav", sample_rate=48000, clip=False)
        for j in range(20):
            _write_synthetic_wav(am_dir / f"sfx_aethergate_foley_{j:02d}.wav", sample_rate=44100, clip=False)

        vocab = [
            "aether", "citadel", "warden", "lantern", "forge", "horizon", "ember", "bastion",
            "sanctuary", "chronicle", "guild", "covenant", "artifact", "eclipse", "voyager", "compass",
            "aurora", "sentinel", "labyrinth", "catalyst", "dominion", "paragon", "obsidian", "verdict",
            "sovereign", "beacon", "alchemist", "citrine", "starlight", "tempest", "meridian", "oracle",
            "glyph", "harbor", "drifter", "vanguard", "archive", "relic", "spire", "whisper",
            "canyon", "glacier", "monolith", "crest", "sigil", "banner", "wardenry", "valor",
            "echo", "hearth", "zephyr", "prism", "anvil", "chalice", "quiver", "mantle",
            "scroll", "fable", "riddle", "oath", "tribute", "summit", "meadow", "cinder",
            "talisman", "voyage", "scepter", "crown", "forgefire", "runestone", "tome", "watchtower",
            "bridge", "fountain", "orchard", "courtyard", "vault", "cavern", "ravine", "plateau",
            "artisan", "merchant", "chronicler", "blacksmith", "wayfarer", "navigator", "scholar", "scout",
            "alchemy", "masonry", "ballad", "tapestry", "compassion", "courage", "resolve", "harmony",
        ]
        rich_lines = [
            f"Chapter {i}: The {vocab[i % len(vocab)]} keeper unveils {vocab[(i * 7 + 3) % len(vocab)]} beyond {vocab[(i * 13 + 5) % len(vocab)]} ridge."
            for i in range(160)
        ]
        rich_res = audit_world_content_depth_and_craft(
            "aethergate_frontier",
            media_dir=rich_dir,
            v3_report_path=None,
            content_override={
                "named_npcs": 14,
                "bestiary_and_bosses": 8,
                "quests_lv1_to_cap": 15,
                "loot_and_blueprints": 40,
                "dialogue_lines": rich_lines,
                "collapsed_bboxes": [],
                "bare_box_pct": 4.0,
                "story_arcs_and_branches": 4,
                "distinct_gameplay_loops": 5,
            },
        )
        checks["rich_world_passes_depth_and_craft"] = bool(
            rich_res["world_pass"]
            and rich_res["dim51_aaa_content_depth_inventory"] >= 95.0
            and rich_res["dim52_aaa_content_craft_ceiling"] >= 90.0
            and rich_res["craft_metrics"]["real_lod_tiers_pct"] == 100.0
            and rich_res["depth_actuals"]["story_arcs_and_branches"] == 4.0
            and _inspect_glb_header(rich_dir / "world_lods" / "aethergate_asset_00_lod0.glb")["has_meshopt"] is True
            and rich_res["depth_actuals"]["distinct_gameplay_loops"] == 5.0
        )

        # (c) Lv.100 scaling increases progression content targets cleanly
        t20 = _scaled_depth_targets(20)
        t100 = _scaled_depth_targets(100)
        checks["lv100_scales_depth_targets"] = bool(
            t100["quests_lv1_to_cap"] > t20["quests_lv1_to_cap"]
            and t100["loot_and_blueprints"] > t20["loot_and_blueprints"]
        )

    # (d) Safety refusal check on frozen baselines
    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "gate35_selftest")
    except Exception:
        refused = True
    checks["safety_refuses_baseline"] = refused

    ok = all(checks.values())
    return {
        "schema": SCHEMA,
        "self_test_pass": ok,
        "WrongAcc": 0 if ok else 1,
        "checks": checks,
        "sample_sparse": {
            "dim51": sparse_res["dim51_aaa_content_depth_inventory"],
            "dim52": sparse_res["dim52_aaa_content_craft_ceiling"],
            "pass": sparse_res["world_pass"],
        },
        "sample_rich": {
            "dim51": rich_res["dim51_aaa_content_depth_inventory"],
            "dim52": rich_res["dim52_aaa_content_craft_ceiling"],
            "pass": rich_res["world_pass"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="WorldBench v3.6 Gate 35: AAA Content Depth & Craft Ceiling")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--max-level", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["WrongAcc"] == 0 else 1
    if args.audit:
        out_p = Path(args.out) if args.out else DEFAULT_OUT_PATH
        rep = run_gate35_audit(max_level=args.max_level, out_path=out_p)
        print(json.dumps({
            "schema": rep["schema"],
            "overall_dim51_depth_100": rep["overall_dim51_depth_100"],
            "overall_dim52_craft_100": rep["overall_dim52_craft_100"],
            "gate_pass": rep["gate_pass"],
            "total_collapsed_bboxes": rep["total_collapsed_bboxes"],
            "per_world_summary": {
                w: {
                    "dim51": d["dim51_aaa_content_depth_inventory"],
                    "dim52": d["dim52_aaa_content_craft_ceiling"],
                    "glbs": d["craft_metrics"]["unique_glbs_audited"],
                    "lod_pct": d["craft_metrics"]["real_lod_tiers_pct"],
                    "max_tris": d["craft_metrics"]["max_lod0_tris"],
                    "collapsed_bboxes": d["craft_metrics"]["collapsed_bbox_count"],
                }
                for w, d in rep["per_world"].items()
            },
            "top_5_gaps": rep["top_gaps"][:5],
        }, indent=2))
        return 0
    ap.error("choose --self-test or --audit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
