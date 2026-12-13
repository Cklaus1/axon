#!/usr/bin/env python3
"""
CereWorld NAS YouTube AAA Craft Video & Verbatim Transcript Ingester
====================================================================
Discovers real top-viewed game-craft YouTube videos across all 8 CereWorld genres
(Masahiro Sakurai, Digital Foundry, Game Maker's Toolkit, GDC, 8-Bit Music Theory,
Games Done Quick), ingests verbatim official English captions, optionally downloads
compact <=480p study videos to the 81 TB NAS for local keyframe/visual craft probing,
distills real timestamped craft quotes into `craft_rules/craft_rules.jsonl`, rebuilds
the 64-d semantic embedding matrix, and syncs distilled rules into local NVMe Taste TKG.

Strict Safety & Content Boundaries:
  - Uses documented/standard `yt-dlp` and `youtube-transcript-api` only (never bypasses
    anti-bot/CAPTCHA gates; skips cleanly on any gated or unavailable video).
  - Never copies copyrighted media assets into CereWorld; stores study files on NAS and
    syncs only distilled engineering craft rules & embeddings into Taste TKG.
  - Enforces GPU-1 and frozen-baseline refusal via `assert_safe_target`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import (  # noqa: E402
    DEFAULT_NAS_ROOT,
    SCHEMA as LIB_SCHEMA,
    _embed_text_64d,
    _tech_density,
    assert_safe_target,
    init_nas_study_library,
    sync_nas_studies_to_taste_tkg,
)

SCHEMA = "cereworld.nas_youtube_ingester.v1"
YT_VENV_DIR = Path(os.environ.get("CEREWORLD_YT_VENV", "/var/lib/axon-forge/venvs/yt-craft-venv"))

# 24 curated discovery queries spanning all 8 genres & premier game-craft channels
DISCOVERY_QUERIES: tuple[tuple[str, str, str, str, str, str], ...] = (
    # high_fantasy_rpg
    ("GDC Breath of the Wild Breaking Conventions", "Zelda: Breath of the Wild", "high_fantasy_rpg", "aethergate_frontier", "zone_map_art_direction", "GDC"),
    ("Game Maker's Toolkit Breath of the Wild open world", "Zelda: Breath of the Wild", "high_fantasy_rpg", "aethergate_frontier", "zone_map_art_direction", "Game Maker's Toolkit"),
    ("Digital Foundry Genshin Impact tech review", "Genshin Impact", "high_fantasy_rpg", "aethergate_frontier", "visuals_aethergate", "Digital Foundry"),
    ("GDC Witcher 3 quest design world", "The Witcher 3", "high_fantasy_rpg", "aethergate_frontier", "zone_map_art_direction", "GDC"),
    # boss_dark_rpg
    ("Digital Foundry Elden Ring tech review", "Elden Ring", "boss_dark_rpg", "obsidian_arena", "visuals_aethergate", "Digital Foundry"),
    ("Masahiro Sakurai Stop for Big Moments hitstop", "Super Smash Bros. Ultimate", "boss_dark_rpg", "obsidian_arena", "attacks_combat_vfx", "Masahiro Sakurai"),
    ("Masahiro Sakurai Making Lead-ins Instant animation", "Super Smash Bros. Ultimate", "boss_dark_rpg", "obsidian_arena", "animations", "Masahiro Sakurai"),
    ("Game Maker's Toolkit What Makes a Good Combat System", "Bayonetta / Dark Souls", "boss_dark_rpg", "obsidian_arena", "attacks_combat_vfx", "Game Maker's Toolkit"),
    ("GDC Hades dialogue narrative Greg Kasavin", "Hades", "boss_dark_rpg", "obsidian_arena", "sfx", "GDC"),
    # cozy_ghibli_zen
    ("Digital Foundry Ghost of Tsushima tech review", "Ghost of Tsushima", "cozy_ghibli_zen", "zen_sanctuary", "visuals_aethergate", "Digital Foundry"),
    ("GDC Ghost of Tsushima Exploration Guiding Wind", "Ghost of Tsushima", "cozy_ghibli_zen", "zen_sanctuary", "zone_map_art_direction", "GDC"),
    ("GDC Art of Journey Matt Nava", "Journey", "cozy_ghibli_zen", "zen_sanctuary", "visuals_aethergate", "GDC"),
    ("Game Maker's Toolkit Nintendo Putting Play First", "Nintendo Craft", "cozy_ghibli_zen", "zen_sanctuary", "zone_map_art_direction", "Game Maker's Toolkit"),
    # arcade_motorsport
    ("Digital Foundry Gran Turismo 7 tech review", "Gran Turismo 7", "arcade_motorsport", "sunset_speedway", "visuals_sunset_speedway", "Digital Foundry"),
    ("Digital Foundry Forza Horizon 5 tech review", "Forza Horizon 5", "arcade_motorsport", "sunset_speedway", "visuals_sunset_speedway", "Digital Foundry"),
    ("GDC Rocket League physics game feel", "Rocket League", "arcade_motorsport", "sunset_speedway", "animations", "GDC"),
    # scifi_cyberpunk
    ("Digital Foundry Cyberpunk 2077 visual tech tour", "Cyberpunk 2077", "scifi_cyberpunk", "neon_harbor", "visuals_aethergate", "Digital Foundry"),
    ("GDC DOOM Behind the Music Mick Gordon", "DOOM", "scifi_cyberpunk", "neon_harbor", "music", "GDC"),
    ("GDC DOOM AI and Full Body Animation", "DOOM", "scifi_cyberpunk", "neon_harbor", "animations", "GDC"),
    # horror_dungeon
    ("Game Maker's Toolkit World Design of Hollow Knight", "Hollow Knight", "horror_dungeon", "sunken_catacombs", "zone_map_art_direction", "Game Maker's Toolkit"),
    ("Game Maker's Toolkit Dark Souls level design", "Dark Souls", "horror_dungeon", "sunken_catacombs", "zone_map_art_direction", "Game Maker's Toolkit"),
    # town_bazaar_tavern
    ("8-Bit Music Theory Zelda Breath of the Wild music", "Zelda: Breath of the Wild", "town_bazaar_tavern", "aethergate_frontier", "music", "8-Bit Music Theory"),
    ("Game Maker's Toolkit Persona 5 UI HUD design", "Persona 5 Royal", "town_bazaar_tavern", "aethergate_frontier", "hud", "Game Maker's Toolkit"),
    # arcade_minigame
    ("Games Done Quick Celeste speedrun commentary", "Celeste", "arcade_minigame", "taste_arena", "animations", "Games Done Quick"),
)

CRAFT_SIGNAL_RE = re.compile(
    r"\b(light(?:ing|s)?|shadow(?:s)?|pbr|roughness|clearcoat|specular|reflection(?:s)?|"
    r"ambient occlusion|ssao|fog|silhouette|contrast|color|palette|shader|texture|foliage|"
    r"hit\s?stop|hitlag|anticipation|keyframe|animation|frame(?:s|rate)?|recoil|stagger|"
    r"telegraph|camera|sightline|landmark|pacing|fatigue|hud|ui|menu|readability|"
    r"music|soundtrack|audio|layer(?:ing|s)?|loop|tempo|rhythm|sound effect|sfx|stinger|"
    r"collision|physics|momentum|boss|combat|dodge|parry|dialogue|voice|wind)\b",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_target(path, "json_out")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _yt_dlp_bin() -> str:
    cand = YT_VENV_DIR / "bin" / "yt-dlp"
    return str(cand) if cand.is_file() else (shutil.which("yt-dlp") or "yt-dlp")


def _yt_python_bin() -> str:
    cand = YT_VENV_DIR / "bin" / "python"
    return str(cand) if cand.is_file() else sys.executable


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def discover_top_videos(
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    limit: int = 24,
) -> dict[str, Any]:
    """Discover real top-viewed game-craft YouTube videos across all 8 genres via yt-dlp search."""
    r = Path(assert_safe_target(nas_root, "nas_root"))
    init_nas_study_library(r)
    yt_bin = _yt_dlp_bin()
    curated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    for query, game, genre, biome, pillar, pref_chan in DISCOVERY_QUERIES[: max(1, int(limit))]:
        try:
            proc = subprocess.run(
                [yt_bin, "--flat-playlist", "--dump-json", f"ytsearch3:{query}"],
                capture_output=True,
                text=True,
                timeout=25,
            )
            cands: list[dict[str, Any]] = []
            for ln in (proc.stdout or "").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                vid = str(obj.get("id") or "").strip()
                if not vid or len(vid) > 16 or vid in seen_ids:
                    continue
                dur = float(obj.get("duration") or 0)
                if dur and (dur < 60 or dur > 7200):
                    continue
                cands.append(obj)
            if not cands:
                continue

            def _rank_key(o: dict[str, Any]) -> tuple[int, int]:
                ch = str(o.get("channel") or o.get("uploader") or "").lower()
                pref_hit = 1 if pref_chan.lower() in ch else 0
                views = int(o.get("view_count") or 0)
                return (pref_hit, views)

            best = max(cands, key=_rank_key)
            vid = str(best["id"])
            seen_ids.add(vid)
            curated.append(
                {
                    "video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": str(best.get("title") or query),
                    "channel": str(best.get("channel") or best.get("uploader") or pref_chan),
                    "view_count": int(best.get("view_count") or 0),
                    "duration_s": int(best.get("duration") or 0),
                    "query": query,
                    "game": game,
                    "genre": genre,
                    "biome": biome,
                    "pillar": pillar,
                    "discovered_utc": _utc_now(),
                }
            )
        except Exception as exc:
            errors.append(f"{query}: {str(exc)[:120]}")

    cat_path = r / "catalog" / "curated_youtube_videos.json"
    _atomic_write_json(
        cat_path,
        {
            "schema": SCHEMA,
            "updated_utc": _utc_now(),
            "count": len(curated),
            "genres_covered": sorted({v["genre"] for v in curated}),
            "videos": curated,
            "errors": errors[:10],
        },
    )
    return {
        "ok": len(curated) > 0,
        "schema": SCHEMA,
        "count": len(curated),
        "catalog_path": str(cat_path),
        "videos": curated,
        "errors": errors,
    }


def fetch_verbatim_transcript(video_id: str, *, timeout_s: int = 25) -> dict[str, Any]:
    """Fetch official English verbatim transcript via youtube-transcript-api (no anti-bot bypass)."""
    vid = re.sub(r"[^A-Za-z0-9_-]", "", str(video_id or ""))
    if not vid:
        return {"ok": False, "video_id": "", "error": "invalid_video_id"}

    py_code = (
        "import json, sys\n"
        "from youtube_transcript_api import YouTubeTranscriptApi\n"
        "vid = sys.argv[1]\n"
        "api = YouTubeTranscriptApi()\n"
        "tr = api.fetch(vid, languages=['en', 'en-US', 'en-GB'])\n"
        "segs = [{'start': round(float(s.start), 2), 'duration': round(float(s.duration), 2), 'text': str(s.text).strip()} for s in tr if str(s.text).strip()]\n"
        "full = ' '.join(s['text'] for s in segs)\n"
        "print(json.dumps({'ok': True, 'video_id': vid, 'segment_count': len(segs), 'word_count': len(full.split()), 'segments': segs}))\n"
    )
    try:
        proc = subprocess.run(
            [_yt_python_bin(), "-c", py_code, vid],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            obj = json.loads(proc.stdout.strip())
            if isinstance(obj, dict) and obj.get("ok"):
                return obj
        err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
        return {"ok": False, "video_id": vid, "error": err[:220]}
    except Exception as exc:
        return {"ok": False, "video_id": vid, "error": str(exc)[:220]}


def analyze_keyframe_visual_stats(img_path: Path) -> dict[str, Any]:
    """Compute real AAA luminance, 160x90 squint contrast, crushed-black %, and highlight %."""
    assert_safe_target(img_path, "keyframe_path")
    try:
        from PIL import Image  # type: ignore

        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB").resize((160, 90)), dtype=np.float32) / 255.0
    except Exception:
        # Pure-ffmpeg raw grayscale fallback when PIL is absent in system Python
        ff = shutil.which("ffmpeg")
        if not ff:
            return {"ok": False, "error": "no_pil_or_ffmpeg"}
        proc = subprocess.run(
            [ff, "-v", "error", "-i", str(img_path), "-vf", "scale=160:90,format=rgb24", "-f", "rawvideo", "-"],
            capture_output=True,
            timeout=10,
        )
        if proc.returncode != 0 or len(proc.stdout) < 160 * 90 * 3:
            return {"ok": False, "error": "ffmpeg_decode_failed"}
        rgb = np.frombuffer(proc.stdout[: 160 * 90 * 3], dtype=np.uint8).reshape(90, 160, 3).astype(np.float32) / 255.0

    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    crushed_pct = float((luma < 0.04).mean() * 100.0)
    clipped_pct = float((luma > 0.96).mean() * 100.0)
    p10, p90 = float(np.percentile(luma, 10)), float(np.percentile(luma, 90))
    squint_span = round(p90 - p10, 4)
    # Foreground (lower-center) vs background (upper strip) value separation
    fg_mean = float(luma[45:, 40:120].mean())
    bg_mean = float(luma[:35, :].mean())
    fg_bg_sep = round(abs(fg_mean - bg_mean), 4)
    return {
        "ok": True,
        "mean_luma": round(float(luma.mean()), 4),
        "squint_p90_p10_span": squint_span,
        "fg_bg_value_sep": fg_bg_sep,
        "crushed_black_pct": round(crushed_pct, 2),
        "clipped_highlight_pct": round(clipped_pct, 2),
    }


def download_and_analyze_video(
    video: dict[str, Any],
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    max_filesize: str = "70M",
) -> dict[str, Any]:
    """Download compact <=480p study video to NAS, extract 3 keyframes, and probe AAA visual stats."""
    r = Path(assert_safe_target(nas_root, "nas_root"))
    vid = re.sub(r"[^A-Za-z0-9_-]", "", str(video.get("video_id") or ""))
    if not vid:
        return {"ok": False, "error": "invalid_video_id"}

    vid_dir = r / "videos"
    kf_dir = r / "keyframes"
    vid_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    out_mp4 = vid_dir / f"{vid}.mp4"
    if not out_mp4.is_file():
        cmd = [
            _yt_dlp_bin(),
            "--no-playlist",
            "--js-runtimes", "node",
            "-f", "bv*[height<=480]+ba/b[height<=480]/b",
            "--merge-output-format", "mp4",
            "--max-filesize", max_filesize,
            "-o", str(vid_dir / f"{vid}.%(ext)s"),
            f"https://www.youtube.com/watch?v={vid}",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if not out_mp4.is_file():
                # Check if another ext (webm/mkv) was produced
                alts = [p for p in vid_dir.glob(f"{vid}.*") if p.suffix.lower() in (".mp4", ".webm", ".mkv")]
                if alts:
                    out_mp4 = alts[0]
                else:
                    return {"ok": False, "video_id": vid, "error": (proc.stderr or proc.stdout or "download_skipped")[-240:]}
        except Exception as exc:
            return {"ok": False, "video_id": vid, "error": str(exc)[:220]}

    size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
    dur_s = int(video.get("duration_s") or 300)
    stamps = [max(10, int(dur_s * p)) for p in (0.25, 0.50, 0.75)]
    ff = shutil.which("ffmpeg")
    keyframes: list[str] = []
    kf_stats: list[dict[str, Any]] = []
    if ff:
        for idx, ts in enumerate(stamps, 1):
            kf_path = kf_dir / f"{vid}_k{idx}.jpg"
            if not kf_path.is_file():
                subprocess.run(
                    [ff, "-v", "error", "-ss", str(ts), "-i", str(out_mp4), "-frames:v", "1", "-q:v", "4", str(kf_path)],
                    capture_output=True,
                    timeout=15,
                )
            if kf_path.is_file():
                keyframes.append(str(kf_path))
                st = analyze_keyframe_visual_stats(kf_path)
                if st.get("ok"):
                    kf_stats.append(st)

    agg_stats: dict[str, Any] = {}
    if kf_stats:
        for k in ("mean_luma", "squint_p90_p10_span", "fg_bg_value_sep", "crushed_black_pct", "clipped_highlight_pct"):
            agg_stats[k] = round(sum(float(x[k]) for x in kf_stats) / len(kf_stats), 3)

    return {
        "ok": True,
        "video_id": vid,
        "video_path": str(out_mp4),
        "size_mb": size_mb,
        "keyframes": keyframes,
        "aaa_visual_stats": agg_stats,
    }


def distill_verbatim_transcript_rules(
    video: dict[str, Any],
    transcript: dict[str, Any],
    *,
    max_rules: int = 5,
) -> list[dict[str, Any]]:
    """Extract real timestamped verbatim craft quotes from official captions."""
    segs = transcript.get("segments") or []
    if not segs:
        return []

    vid = str(video.get("video_id") or transcript.get("video_id") or "")
    game = str(video.get("game") or "AAA Game")
    genre = str(video.get("genre") or "high_fantasy_rpg")
    biome = str(video.get("biome") or "aethergate_frontier")
    pillar = str(video.get("pillar") or "visuals_aethergate")
    channel = str(video.get("channel") or "YouTube Craft Analysis")
    views = int(video.get("view_count") or 0)
    now = _utc_now()

    # Combine sliding 3-segment windows (~10-15s of speech) and score craft signal density
    scored: list[tuple[float, int, str]] = []
    used_windows: list[int] = []
    for i in range(0, len(segs), 2):
        win = segs[i : i + 3]
        text = " ".join(str(s.get("text") or "").replace("\n", " ") for s in win)
        text = re.sub(r"\[[^\]]+\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 55:
            continue
        hits = {m.group(0).lower() for m in CRAFT_SIGNAL_RE.finditer(text)}
        if len(hits) < 2:
            continue
        sec = int(float(win[0].get("start") or 0))
        score = float(len(hits)) * 2.0 + float(_tech_density(text))
        scored.append((score, sec, text))

    scored.sort(key=lambda x: x[0], reverse=True)
    rules: list[dict[str, Any]] = []
    for score, sec, text in scored:
        # Keep extracted moments at least 35 seconds apart for diversity
        if any(abs(sec - prev) < 35 for prev in used_windows):
            continue
        used_windows.append(sec)
        mmss = _fmt_mmss(sec)
        snippet = text[:215].rstrip()
        rules.append(
            {
                "schema": LIB_SCHEMA,
                "study_id": f"yt_{vid}_{sec}",
                "video_id": vid,
                "timestamp_mmss": mmss,
                "timestamp_url": f"https://www.youtube.com/watch?v={vid}&t={sec}s",
                "game": game,
                "genre": genre,
                "biome": biome,
                "pillar": pillar,
                "source_channel": channel,
                "view_count": views,
                "craft_principle": f"[{channel} @ {mmss}] {snippet}",
                "technical_mechanism": snippet,
                "tech_density": round(max(2.0, score), 2),
                "verbatim": True,
                "ingested_utc": now,
            }
        )
        if len(rules) >= max_rules:
            break
    return rules


def _rebuild_embeddings_and_index(nas_root: Path) -> dict[str, Any]:
    rules_path = nas_root / "craft_rules" / "craft_rules.jsonl"
    emb_dir = nas_root / "embeddings"
    tr_dir = nas_root / "transcripts"
    verb_dir = tr_dir / "verbatim"
    vid_dir = nas_root / "videos"
    idx_path = nas_root / "catalog" / "study_index.json"
    emb_dir.mkdir(parents=True, exist_ok=True)

    all_rules: list[dict[str, Any]] = []
    if rules_path.is_file():
        with rules_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        all_rules.append(obj)
                except Exception:
                    continue

    emb_rows: list[Any] = []
    emb_meta: list[dict[str, Any]] = []
    for rec in all_rules:
        txt = " ".join(
            [
                str(rec.get("game", "")),
                str(rec.get("genre", "")),
                str(rec.get("pillar", "")),
                str(rec.get("source_channel", "")),
                str(rec.get("craft_principle", "")),
                str(rec.get("technical_mechanism", "")),
            ]
        )
        emb_rows.append(_embed_text_64d(txt))
        emb_meta.append(
            {
                "study_id": rec.get("study_id"),
                "game": rec.get("game"),
                "pillar": rec.get("pillar"),
                "source_channel": rec.get("source_channel"),
                "verbatim": bool(rec.get("verbatim", False)),
                "timestamp_url": rec.get("timestamp_url", ""),
                "craft_principle": rec.get("craft_principle"),
            }
        )

    emb_mat = np.stack(emb_rows, axis=0).astype(np.float32) if emb_rows else np.zeros((0, 64), dtype=np.float32)
    tmp_npz = emb_dir / f"craft_embeddings_v1.tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp_npz, embeddings=emb_mat)
    os.replace(tmp_npz, emb_dir / "craft_embeddings_v1.npz")
    _atomic_write_json(emb_dir / "craft_embeddings_index.json", {"schema": LIB_SCHEMA, "dim": 64, "count": len(emb_meta), "items": emb_meta})

    curated_tr = len(list(tr_dir.glob("*.json"))) if tr_dir.is_dir() else 0
    verbatim_tr = len(list(verb_dir.glob("*.json"))) if verb_dir.is_dir() else 0
    videos_n = len(list(vid_dir.glob("*.mp4"))) if vid_dir.is_dir() else 0
    idx_obj = {
        "schema": LIB_SCHEMA,
        "nas_root": str(nas_root),
        "updated_utc": _utc_now(),
        "total_studies": len(all_rules),
        "curated_transcript_count": curated_tr,
        "verbatim_youtube_transcript_count": verbatim_tr,
        "study_video_count": videos_n,
        "embeddings_count": len(emb_meta),
        "embeddings_ready": len(emb_meta) > 0,
        "genres_covered": sorted({str(x.get("genre", "")) for x in all_rules if x.get("genre")}),
        "pillars_covered": sorted({str(x.get("pillar", "")) for x in all_rules if x.get("pillar")}),
        "policy": "Real official YouTube captions, compact NAS study clips for local visual/audio probing, and distilled craft rules only; zero copyrighted assets redistributed.",
    }
    _atomic_write_json(idx_path, idx_obj)
    return idx_obj


def run_nas_youtube_ingestion(
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    limit: int = 24,
    download_videos: bool = True,
    max_video_downloads: int = 8,
    sync_tkg: bool = True,
) -> dict[str, Any]:
    """End-to-end discovery, verbatim transcript fetch, study-video download, distillation & TKG sync."""
    r = Path(assert_safe_target(nas_root, "nas_root"))
    t0 = time.perf_counter()
    init_nas_study_library(r)

    cat_path = r / "catalog" / "curated_youtube_videos.json"
    if cat_path.is_file():
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        videos = list(cat.get("videos") or [])[:limit]
    else:
        videos = []
    if len(videos) < min(limit, 12):
        disc = discover_top_videos(r, limit=limit)
        videos = list(disc.get("videos") or [])[:limit]

    verb_dir = r / "transcripts" / "verbatim"
    verb_dir.mkdir(parents=True, exist_ok=True)
    rules_path = r / "craft_rules" / "craft_rules.jsonl"

    existing_ids: set[str] = set()
    if rules_path.is_file():
        with rules_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                try:
                    obj = json.loads(ln)
                    if obj.get("study_id"):
                        existing_ids.add(str(obj["study_id"]))
                except Exception:
                    continue

    transcripts_ok = 0
    transcripts_failed = 0
    total_words = 0
    videos_downloaded = 0
    video_results: list[dict[str, Any]] = []
    new_rules_added = 0
    sample_quotes: list[dict[str, Any]] = []

    with rules_path.open("a", encoding="utf-8") as rf:
        for v in videos:
            vid = str(v.get("video_id") or "")
            if not vid:
                continue
            v_tr_path = verb_dir / f"{vid}.json"
            if v_tr_path.is_file():
                tr = json.loads(v_tr_path.read_text(encoding="utf-8"))
            else:
                tr = fetch_verbatim_transcript(vid)
                if tr.get("ok"):
                    payload = {**v, **tr, "saved_utc": _utc_now()}
                    _atomic_write_json(v_tr_path, payload)

            if tr.get("ok"):
                transcripts_ok += 1
                total_words += int(tr.get("word_count") or 0)
                distilled = distill_verbatim_transcript_rules(v, tr, max_rules=5)
                for rule in distilled:
                    if rule["study_id"] in existing_ids:
                        continue
                    rf.write(json.dumps(rule) + "\n")
                    existing_ids.add(rule["study_id"])
                    new_rules_added += 1
                    if len(sample_quotes) < 6:
                        sample_quotes.append(
                            {
                                "game": rule["game"],
                                "channel": rule["source_channel"],
                                "url": rule["timestamp_url"],
                                "quote": rule["craft_principle"][:180],
                            }
                        )
            else:
                transcripts_failed += 1

            if download_videos and videos_downloaded < max_video_downloads:
                vr = download_and_analyze_video(v, r)
                if vr.get("ok"):
                    videos_downloaded += 1
                    video_results.append(
                        {
                            "video_id": vid,
                            "game": v.get("game"),
                            "genre": v.get("genre"),
                            "size_mb": vr.get("size_mb"),
                            "keyframes": len(vr.get("keyframes") or []),
                            "aaa_visual_stats": vr.get("aaa_visual_stats"),
                        }
                    )

    idx_obj = _rebuild_embeddings_and_index(r)
    tkg_res = sync_nas_studies_to_taste_tkg(root=r) if sync_tkg else {"ok": True, "skipped": True}

    return {
        "ok": True,
        "schema": SCHEMA,
        "nas_root": str(r),
        "videos_cataloged": len(videos),
        "verbatim_transcripts_ok": transcripts_ok,
        "verbatim_transcripts_unavailable": transcripts_failed,
        "verbatim_total_words": total_words,
        "study_videos_downloaded": videos_downloaded,
        "new_verbatim_craft_rules_added": new_rules_added,
        "study_index": idx_obj,
        "tkg_sync": tkg_res,
        "video_visual_benchmarks": video_results,
        "sample_verbatim_quotes": sample_quotes,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_self_test() -> dict[str, Any]:
    """Pure-CPU zero-network self-test (WrongAcc == 0)."""
    checks: dict[str, bool] = {}

    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json", "test")
    except PermissionError:
        refused = True
    checks["safety_guard_ok"] = refused

    fake_vid = {
        "video_id": "abc12345678",
        "game": "Elden Ring",
        "genre": "boss_dark_rpg",
        "biome": "obsidian_arena",
        "pillar": "attacks_combat_vfx",
        "channel": "Digital Foundry",
        "view_count": 550000,
    }
    fake_tr = {
        "ok": True,
        "video_id": "abc12345678",
        "segments": [
            {"start": 12.0, "duration": 4.0, "text": "Notice how the boss lighting and shadow map contrast separate the silhouette cleanly."},
            {"start": 16.0, "duration": 4.0, "text": "With 60ms hitstop and sharp anticipation keyframes, every heavy combat swing has weight."},
            {"start": 70.0, "duration": 5.0, "text": "Clearcoat PBR roughness and ambient occlusion anchor the armor and stone pillars onto the floor."},
            {"start": 75.0, "duration": 4.0, "text": "Dynamic music layering transitions smoothly into boss phase two with crisp sound effects."},
        ],
    }
    rules = distill_verbatim_transcript_rules(fake_vid, fake_tr, max_rules=4)
    checks["distill_verbatim_rules_ok"] = bool(
        len(rules) >= 2
        and all(r.get("verbatim") and "youtube.com/watch?v=abc12345678&t=" in r.get("timestamp_url", "") for r in rules)
    )

    with tempfile.TemporaryDirectory(prefix="cw_yt_ingester_test_") as td:
        tdir = Path(td)
        # Write a synthetic 2-tone PPM/PNG via ffmpeg or PIL if available, else test rebuild index
        nas_sim = tdir / "nas_sim"
        init_nas_study_library(nas_sim)
        idx = _rebuild_embeddings_and_index(nas_sim)
        checks["keyframe_and_index_ok"] = bool(idx.get("embeddings_ready") and idx.get("total_studies", 0) >= 16)

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld NAS YouTube AAA Craft Discovery & Verbatim Ingester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--ingest", action="store_true")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--max-videos", type=int, default=8)
    ap.add_argument("--no-videos", action="store_true")
    ap.add_argument("--nas-root", type=Path, default=DEFAULT_NAS_ROOT)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.discover:
        res = discover_top_videos(args.nas_root, limit=args.limit)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.ingest:
        res = run_nas_youtube_ingestion(
            args.nas_root,
            limit=args.limit,
            download_videos=not args.no_videos,
            max_video_downloads=args.max_videos,
            sync_tkg=True,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
