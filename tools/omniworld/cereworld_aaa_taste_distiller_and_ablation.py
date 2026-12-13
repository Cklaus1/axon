#!/usr/bin/env python3
"""
CereWorld AAA Craft Library — LLM Distiller, Multimodal Calibrator & Hard A/B Ablation Gate
===========================================================================================
Turns the raw NAS YouTube AAA Craft corpus into clean, empirically grounded, A/B-proven taste:

1. LLM-Distill & Denoise (`--distill-all`):
   - Verifies each video's real game/genre/biome from its actual YouTube title (catching query
     mismatches such as Digital Foundry's Elden Ring Ray Tracing video tagged as Genshin Impact).
   - Calls local GPU-0 sidecar (`http://127.0.0.1:18499/v1/chat/completions`, strictly GPU-0!)
     over all 21 verbatim transcripts to fix ASR errors ("rrac" -> "ray-traced") and distill
     clean structured `(defect_pattern, craft_principle, threejs_fix, numeric_target, pillar)`
     rules with verified `timestamp_url`s.
   - Prunes ALL 208 synthetic `bulk_*` templates and ALL raw noisy ASR `yt_*` regex fragments
     from `craft_rules/craft_rules.jsonl` and from `cereworld_taste_tkg.json` (`prune_stale=True`),
     rebuilding the 64-d semantic embedding matrix cleanly.

2. Multimodal AAA Video Calibration (`--calibrate-videos`):
   - Cleans incomplete `.part` and orphan audio-only `.f251.webm` files in NAS `videos/`, retries
     complete <=360p/<=480p `.mp4` downloads with `ffprobe` video-stream validation.
   - Runs 5D Taste Visual + 160x90 Squint Probes (`cereworld_5d_taste_probes.py`), V-JEPA 2 Motion
     (`cereomni_sensory_bus.py`, `cuda:0` only), and CLAP/AST + DSP Audio (`fusen_specialist_lanes.py`,
     `cuda:0`/CPU only) across real AAA footage to produce empirical per-genre AAA target bands.

3. Hard A/B Taste Ablation Gate (`--run-ablation`):
   - Benchmarks CereWorld's local visual & critique judges (`:18501` Pixel-Native Multimodal LoRA v4
     + `:18499` GPU-0 Visual-Taste LoRA) against Frontier Council ground truth (`fable_5_2`,
     `neon_frontier`, `astra_6_3`) across 3 controlled arms:
       Arm A: Baseline Taste TKG (zero NAS `aaa_study_*` rules)
       Arm B: Old Noisy NAS Library (raw ASR fragments + 208 `bulk_*` templates)
       Arm C: New Distilled NAS Library + Empirical Multimodal AAA Calibration Targets
   - Automatically prunes/demotes any distilled NAS rules for pillars where Arm C underperforms
     Arm A, keeping ONLY rules & calibrations that demonstrably hold or improve Frontier alignment.

Strict Safety Invariants:
  - GPU-1 (`cere-t4.service`, `:18307`, `:18308`, `cuda:1`) and frozen baselines strictly refused
    via `assert_safe_target`.
  - Documented yt-dlp/caption APIs only; never bypasses anti-bot/CAPTCHA gates; never redistributes
    copyrighted game media into CereWorld.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import (  # noqa: E402
    DEFAULT_NAS_ROOT,
    DEFAULT_TKG_PATH,
    SCHEMA as LIB_SCHEMA,
    _tech_density,
    assert_safe_target,
    init_nas_study_library,
    sync_nas_studies_to_taste_tkg,
)
from cereworld_nas_youtube_ingester import (  # noqa: E402
    CRAFT_SIGNAL_RE,
    _atomic_write_json,
    _fmt_mmss,
    _rebuild_embeddings_and_index,
    _yt_dlp_bin,
)
from cereworld_5d_taste_probes import (  # noqa: E402
    probe_lighting_materials,
    probe_squint_test_readability,
)
from cereomni_sensory_bus import run_slot_via_venv  # noqa: E402
from cereworld_taste_tkg import (  # noqa: E402
    _load_tkg,
    _save_tkg,
    query_taste_tkg,
)

SCHEMA = "cereworld.aaa_taste_distiller_ablation.v1"
DEFAULT_LLM_URL = "http://127.0.0.1:18499/v1/chat/completions"
DEFAULT_LLM_MODEL = "cereworld-visual-taste-lora"
DEFAULT_PIXEL_JUDGE_URL = "http://127.0.0.1:18501/v1/judge-pair"
DEFAULT_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/cereworld_visual_taste_dpo.jsonl")
DEFAULT_TELEMETRY_TARGETS = Path("/var/lib/axon-forge/telemetry/aaa_multimodal_genre_targets.json")
DEFAULT_ABLATION_BENCH_OUT = Path("/var/lib/axon-forge/benchmarks/gameworldbench/nas_aaa_library_ablation_report.json")
MEDIA_ROOT = Path("/var/lib/axon-forge/media")

VALID_PILLARS: frozenset[str] = frozenset(
    {
        "visuals_aethergate",
        "visuals_sunset_speedway",
        "visuals_zen_sanctuary",
        "animations",
        "attacks_combat_vfx",
        "hud",
        "music",
        "sfx",
        "zone_map_art_direction",
        "driving",
    }
)

# Authoritative title -> (game, genre, biome, default_pillar) overrides to prevent query mismatches
TITLE_GAME_RULES: tuple[tuple[str, str, str, str, str], ...] = (
    (r"\belden\s+ring\b", "Elden Ring", "boss_dark_rpg", "obsidian_arena", "visuals_aethergate"),
    (r"\bgenshin\s+impact\b", "Genshin Impact", "high_fantasy_rpg", "aethergate_frontier", "visuals_aethergate"),
    (r"\bbreath\s+of\s+the\s+wild\b|\bbotw\b", "Zelda: Breath of the Wild", "high_fantasy_rpg", "aethergate_frontier", "zone_map_art_direction"),
    (r"\bwitcher\s*3\b", "The Witcher 3", "high_fantasy_rpg", "aethergate_frontier", "zone_map_art_direction"),
    (r"\bsmash\b|\bsakurai\b", "Super Smash Bros. Ultimate", "boss_dark_rpg", "obsidian_arena", "attacks_combat_vfx"),
    (r"\bbayonetta\b", "Bayonetta / Dark Souls", "boss_dark_rpg", "obsidian_arena", "attacks_combat_vfx"),
    (r"\bdark\s+souls\b", "Dark Souls", "horror_dungeon", "sunken_catacombs", "zone_map_art_direction"),
    (r"\bhades\b", "Hades", "boss_dark_rpg", "obsidian_arena", "sfx"),
    (r"\bghost\s+of\s+tsushima\b", "Ghost of Tsushima", "cozy_ghibli_zen", "zen_sanctuary", "visuals_aethergate"),
    (r"\bjourney\b", "Journey", "cozy_ghibli_zen", "zen_sanctuary", "visuals_aethergate"),
    (r"\bgran\s+turismo\s*7\b|\bgt7\b", "Gran Turismo 7", "arcade_motorsport", "sunset_speedway", "visuals_sunset_speedway"),
    (r"\bforza\s+horizon\s*5\b", "Forza Horizon 5", "arcade_motorsport", "sunset_speedway", "visuals_sunset_speedway"),
    (r"\brocket\s+league\b", "Rocket League", "arcade_motorsport", "sunset_speedway", "animations"),
    (r"\bcyberpunk\s*2077\b", "Cyberpunk 2077", "scifi_cyberpunk", "neon_harbor", "visuals_aethergate"),
    (r"\bdoom\b", "DOOM", "scifi_cyberpunk", "neon_harbor", "animations"),
    (r"\bhollow\s+knight\b", "Hollow Knight", "horror_dungeon", "sunken_catacombs", "zone_map_art_direction"),
    (r"\bpersona\s*5\b", "Persona 5 Royal", "town_bazaar_tavern", "aethergate_frontier", "hud"),
    (r"\bceleste\b", "Celeste", "arcade_minigame", "taste_arena", "animations"),
)

ASR_GARBAGE_RE = re.compile(
    r"\b(rrac|ra\s+tracing|r\s+traced|uh+|um+)\b|(?:and yes if you're|then we|it's a|kind of like)$",
    re.IGNORECASE,
)

ASR_TYPO_FIXES: tuple[tuple[str, str], ...] = (
    (r"\brrac\b", "ray-traced"),
    (r"\bra\s+tracing\b", "ray tracing"),
    (r"\bR\s+traced\b", "ray-traced"),
    (r"\bambient\s+occlusion\s+and\s+yes\b", "ambient occlusion"),
)

DOMAIN_TO_BIOME: dict[str, str] = {
    "visuals_aethergate": "aethergate_frontier",
    "visuals_zen_sanctuary": "zen_sanctuary",
    "visuals_sunset_speedway": "sunset_speedway",
    "driving": "sunset_speedway",
    "attacks_combat_vfx": "obsidian_arena",
    "animations": "aethergate_frontier",
    "hud": "aethergate_frontier",
    "zone_map_art_direction": "aethergate_frontier",
}

DOMAIN_TO_GENRE: dict[str, str] = {
    "visuals_aethergate": "high_fantasy_rpg",
    "visuals_zen_sanctuary": "cozy_ghibli_zen",
    "visuals_sunset_speedway": "arcade_motorsport",
    "driving": "arcade_motorsport",
    "attacks_combat_vfx": "boss_dark_rpg",
    "animations": "high_fantasy_rpg",
    "hud": "town_bazaar_tavern",
    "zone_map_art_direction": "high_fantasy_rpg",
}

TECH_TOKENS_RE = re.compile(
    r"\b(pbr|roughness|metalness|clearcoat|emissive|shadow|ssao|rim\s*light|fog|albedo|specular|"
    r"silhouette|contrast|wcag|luminance|squint|horizon|camera|fov|headroom|ground|capsule|"
    r"hitstop|anticipation|recoil|keyframe|idle|easing|trail|spark|particle|vfx|exhaust|"
    r"hud|padding|overlap|typography|panel|backdrop|clutter|audio|bpm|loop|lufs|dynamic\s*range|"
    r"landmark|sightline|palette|foliage|bamboo|lantern|water|koi|asphalt|car|wheel|armor|face|uv)\b",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_url_safe(url: str) -> str:
    assert_safe_target(url, "endpoint_url")
    return url


def verify_video_game_from_title(video: dict[str, Any]) -> dict[str, Any]:
    """Verify and correct video game/genre/biome metadata from its actual YouTube title."""
    out = dict(video)
    title = str(out.get("title") or "").strip()
    if not title:
        return out
    tlow = title.lower()
    for pat, game, genre, biome, def_pillar in TITLE_GAME_RULES:
        if re.search(pat, title, re.IGNORECASE):
            orig_game = str(out.get("game") or "")
            out["game"] = game
            # Preserve music/hud/animations specialization if title explicitly mentions it
            if "music" in tlow or "soundtrack" in tlow:
                out["pillar"] = "music"
            elif "ui" in tlow or "hud" in tlow:
                out["pillar"] = "hud"
            elif "animation" in tlow or "lead-in" in tlow or "hitstop" in tlow:
                out["pillar"] = "attacks_combat_vfx" if "hitstop" in tlow else "animations"
            elif orig_game.lower() != game.lower():
                out["pillar"] = def_pillar
            if orig_game.lower() != game.lower():
                out["genre"] = genre
                out["biome"] = biome
                out["title_verified_override"] = f"{orig_game} -> {game}"
            else:
                out["title_verified"] = True
            return out
    out["title_verified"] = True
    return out


def _clean_asr_text(text: str) -> str:
    cleaned = re.sub(r"\[[^\]]+\]", " ", str(text or ""))
    for pat, repl in ASR_TYPO_FIXES:
        cleaned = re.sub(pat, repl, cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_clean_distilled_rule(rule: dict[str, Any]) -> tuple[bool, str]:
    """Deterministic quality gate rejecting ASR typos, fragments, or non-actionable filler."""
    cp = str(rule.get("craft_principle") or "").strip()
    fix = str(rule.get("threejs_fix") or rule.get("technical_mechanism") or "").strip()
    dp = str(rule.get("defect_pattern") or "").strip()
    if len(cp) < 28 or len(fix) < 24:
        return False, "too_short"
    if ASR_GARBAGE_RE.search(cp) or ASR_GARBAGE_RE.search(fix) or ASR_GARBAGE_RE.search(dp):
        return False, "asr_garbage"
    if len(TECH_TOKENS_RE.findall(f"{dp} {cp} {fix}")) < 1:
        return False, "low_technical_signal"
    if cp.lower().startswith(("myself ", "so basically ", "and then ", "you know ")):
        return False, "conversational_fragment"
    return True, "ok"


def _select_transcript_passages(segments: list[dict[str, Any]], max_passages: int = 4) -> list[tuple[int, str, float]]:
    """Select top craft-dense ~45s passages spaced >= 45s apart from verbatim captions."""
    if not segments:
        return []
    scored: list[tuple[float, int, str]] = []
    for i in range(0, len(segments), 4):
        win = segments[i : i + 10]
        raw = " ".join(str(s.get("text") or "").replace("\n", " ") for s in win)
        txt = _clean_asr_text(raw)
        if len(txt) < 120:
            continue
        hits = {m.group(0).lower() for m in CRAFT_SIGNAL_RE.finditer(txt)}
        if len(hits) < 2:
            continue
        sec = int(float(win[0].get("start") or 0))
        score = len(hits) * 2.5 + float(_tech_density(txt))
        scored.append((score, sec, txt[:950]))
    scored.sort(key=lambda x: x[0], reverse=True)

    picked: list[tuple[int, str, float]] = []
    used_secs: list[int] = []
    for sc, sec, txt in scored:
        if any(abs(sec - prev) < 45 for prev in used_secs):
            continue
        used_secs.append(sec)
        picked.append((sec, txt, sc))
        if len(picked) >= max_passages:
            break
    return picked


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    s = str(raw_text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _call_gpu0_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    llm_url: str = DEFAULT_LLM_URL,
    model: str = DEFAULT_LLM_MODEL,
    max_tokens: int = 260,
    timeout_s: int = 40,
) -> dict[str, Any]:
    _check_url_safe(llm_url)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        llm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return _extract_json_obj(content)


def distill_passage_with_llm(
    video: dict[str, Any],
    sec: int,
    passage: str,
    *,
    llm_url: str = DEFAULT_LLM_URL,
    model: str = DEFAULT_LLM_MODEL,
    dry_run_llm: bool = False,
) -> dict[str, Any] | None:
    """Distill one verbatim YouTube craft transcript passage into a clean engineering rule."""
    vid = str(video.get("video_id") or "")
    game = str(video.get("game") or "AAA Game")
    genre = str(video.get("genre") or "high_fantasy_rpg")
    biome = str(video.get("biome") or "aethergate_frontier")
    default_pillar = str(video.get("pillar") or "visuals_aethergate")
    channel = str(video.get("channel") or "Craft Analysis")
    views = int(video.get("view_count") or 0)
    mmss = _fmt_mmss(sec)
    ts_url = f"https://www.youtube.com/watch?v={vid}&t={sec}s"

    if dry_run_llm:
        parsed = {
            "defect_pattern": f"Flat lighting or weak combat feedback in {game}-style scenes",
            "craft_principle": f"Apply grounded PBR contrast, clear silhouette separation, and snappy animation keyframes inspired by {game}.",
            "threejs_fix": "Tune Three.js roughness/metalness contrast, directional rim lighting, grounded shadows, and 50ms impact hitstop.",
            "numeric_target": "crushed_black <= 6%, squint_span >= 55, hitstop 45-65ms",
            "pillar": default_pillar,
        }
    else:
        sys_p = (
            "You are a senior AAA graphics, gameplay, and audio director distilling game-dev talks into "
            "actionable 3D engine rules for Three.js/WebGL & WebAudio. Fix any YouTube auto-caption typos "
            "(e.g. 'rrac' -> 'ray-traced'). Never copy rambling speech fragments. Output STRICT JSON only with keys: "
            "defect_pattern, craft_principle, threejs_fix, numeric_target, pillar."
        )
        usr_p = (
            f"Video Title: {video.get('title', '')}\n"
            f"Verified Game: {game} | Genre: {genre} | Channel: {channel} | Timestamp: {mmss}\n"
            f"Valid pillars: {', '.join(sorted(VALID_PILLARS))} (default: {default_pillar})\n"
            f"Raw transcript excerpt:\n\"\"\"{passage}\"\"\"\n\n"
            "Return JSON with:\n"
            "- defect_pattern: concise flaw this technique prevents (10-18 words)\n"
            "- craft_principle: crisp 1-sentence AAA engineering principle (no ASR filler)\n"
            "- threejs_fix: concrete Three.js/PBR/shader/animation/HUD/WebAudio fix\n"
            "- numeric_target: concrete target number/range (e.g. 'roughness 0.25-0.40', 'hitstop 50-75ms', 'contrast >= 4.5:1')\n"
            "- pillar: best matching pillar from valid pillars"
        )
        try:
            parsed = _call_gpu0_llm_json(sys_p, usr_p, llm_url=llm_url, model=model, max_tokens=260)
        except Exception:
            return None

    cp = _clean_asr_text(str(parsed.get("craft_principle") or ""))
    dp = _clean_asr_text(str(parsed.get("defect_pattern") or ""))
    fix = _clean_asr_text(str(parsed.get("threejs_fix") or ""))
    nt = _clean_asr_text(str(parsed.get("numeric_target") or ""))
    pil = str(parsed.get("pillar") or default_pillar).strip().lower()
    if pil not in VALID_PILLARS:
        pil = default_pillar

    rule = {
        "schema": LIB_SCHEMA,
        "study_id": f"yt_distilled_{vid}_{sec}",
        "video_id": vid,
        "video_title": str(video.get("title") or ""),
        "timestamp_mmss": mmss,
        "timestamp_url": ts_url,
        "game": game,
        "genre": genre,
        "biome": biome,
        "pillar": pil,
        "source_channel": channel,
        "view_count": views,
        "defect_pattern": dp[:200],
        "craft_principle": cp[:260],
        "threejs_fix": fix[:280],
        "technical_mechanism": (f"{fix} [Target: {nt}]" if nt and nt not in fix else fix)[:300],
        "numeric_target": nt[:120],
        "tech_density": round(float(_tech_density(f"{dp} {cp} {fix} {nt}")), 2),
        "distilled_llm": True,
        "verbatim_grounded": True,
        "ingested_utc": _utc_now(),
    }
    ok, _reason = is_clean_distilled_rule(rule)
    return rule if ok else None


def distill_and_denoise_nas_library(
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    tkg_path: Path = DEFAULT_TKG_PATH,
    llm_url: str = DEFAULT_LLM_URL,
    model: str = DEFAULT_LLM_MODEL,
    max_rules_per_video: int = 4,
    dry_run_llm: bool = False,
) -> dict[str, Any]:
    """Step 1: Verify titles, LLM-distill 21 verbatim transcripts, prune bulk_* & raw ASR yt_*."""
    r = Path(assert_safe_target(nas_root, "nas_root"))
    tp = Path(assert_safe_target(tkg_path, "tkg_path"))
    _check_url_safe(llm_url)
    t0 = time.perf_counter()
    init_nas_study_library(r)

    # Snapshot pre-cleanup noisy TKG for Arm B in A/B ablation (only if not already snapshotted)
    snap_path = r / "catalog" / "tkg_pre_cleanup_snapshot.json"
    if tp.is_file() and not snap_path.is_file():
        snap_data = _load_tkg(tp)
        _atomic_write_json(snap_path, snap_data)

    # 1. Verify and fix video metadata in curated_youtube_videos.json
    cat_path = r / "catalog" / "curated_youtube_videos.json"
    videos: list[dict[str, Any]] = []
    title_fixes: list[dict[str, str]] = []
    if cat_path.is_file():
        cat_obj = json.loads(cat_path.read_text(encoding="utf-8"))
        for v in cat_obj.get("videos") or []:
            fixed = verify_video_game_from_title(v)
            if fixed.get("title_verified_override"):
                title_fixes.append(
                    {
                        "video_id": str(fixed.get("video_id", "")),
                        "title": str(fixed.get("title", "")),
                        "override": str(fixed["title_verified_override"]),
                    }
                )
            videos.append(fixed)
        cat_obj["videos"] = videos
        cat_obj["updated_utc"] = _utc_now()
        cat_obj["title_verified_overrides"] = title_fixes
        _atomic_write_json(cat_path, cat_obj)

    vid_by_id = {str(v.get("video_id")): v for v in videos if v.get("video_id")}

    # 2. Load existing craft_rules.jsonl and preserve ONLY clean aaa_* and tr_* curated rows
    rules_path = r / "craft_rules" / "craft_rules.jsonl"
    kept_curated: list[dict[str, Any]] = []
    pruned_counts = {"bulk": 0, "raw_yt_asr": 0, "other_pruned": 0}
    seen_curated_ids: set[str] = set()
    if rules_path.is_file():
        for ln in rules_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            sid = str(obj.get("study_id") or "")
            if sid.startswith("bulk_"):
                pruned_counts["bulk"] += 1
                continue
            if sid.startswith("yt_") and not sid.startswith("yt_distilled_"):
                pruned_counts["raw_yt_asr"] += 1
                continue
            if sid.startswith(("aaa_", "tr_")):
                if sid not in seen_curated_ids:
                    kept_curated.append(obj)
                    seen_curated_ids.add(sid)
            else:
                pruned_counts["other_pruned"] += 1

    # 3. LLM-distill every verbatim transcript under transcripts/verbatim/*.json
    verb_dir = r / "transcripts" / "verbatim"
    distilled_rules: list[dict[str, Any]] = []
    transcripts_processed = 0
    passages_attempted = 0
    passages_rejected = 0
    if verb_dir.is_dir():
        for tr_file in sorted(verb_dir.glob("*.json")):
            try:
                tr = json.loads(tr_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            vid = str(tr.get("video_id") or tr_file.stem)
            vmeta = verify_video_game_from_title(vid_by_id.get(vid, tr))
            segs = tr.get("segments") or []
            passages = _select_transcript_passages(segs, max_passages=max_rules_per_video)
            if not passages:
                continue
            transcripts_processed += 1
            for sec, passage, _sc in passages:
                passages_attempted += 1
                rule = distill_passage_with_llm(
                    vmeta,
                    sec,
                    passage,
                    llm_url=llm_url,
                    model=model,
                    dry_run_llm=dry_run_llm,
                )
                if rule is not None:
                    distilled_rules.append(rule)
                else:
                    passages_rejected += 1

    # 4. Atomically rewrite craft_rules/craft_rules.jsonl with clean rules only
    final_rules = kept_curated + distilled_rules
    tmp_rules = rules_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
    with tmp_rules.open("w", encoding="utf-8") as fh:
        for rec in final_rules:
            fh.write(json.dumps(rec) + "\n")
    os.replace(tmp_rules, rules_path)

    # 5. Rebuild 64-d embeddings & study_index.json and sync Taste TKG with prune_stale=True
    idx_obj = _rebuild_embeddings_and_index(r)
    tkg_res = sync_nas_studies_to_taste_tkg(root=r, tkg_path=tp, prune_stale=True)

    return {
        "ok": True,
        "schema": f"{SCHEMA}.distill",
        "title_verified_overrides": title_fixes,
        "pruned_from_jsonl": pruned_counts,
        "kept_curated_rules": len(kept_curated),
        "transcripts_processed": transcripts_processed,
        "passages_attempted": passages_attempted,
        "distilled_llm_rules": len(distilled_rules),
        "passages_rejected_by_gate": passages_rejected,
        "final_clean_rules": len(final_rules),
        "study_index": idx_obj,
        "tkg_sync": tkg_res,
        "sample_distilled": [
            {
                "study_id": x["study_id"],
                "game": x["game"],
                "pillar": x["pillar"],
                "defect_pattern": x["defect_pattern"],
                "craft_principle": x["craft_principle"],
                "threejs_fix": x["threejs_fix"],
                "numeric_target": x["numeric_target"],
                "timestamp_url": x["timestamp_url"],
            }
            for x in distilled_rules[:5]
        ],
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _has_video_stream(path: Path) -> bool:
    fp = shutil.which("ffprobe")
    if not fp or not path.is_file():
        return False
    try:
        proc = subprocess.run(
            [fp, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type,width,height", "-of", "csv=p=0", str(path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode == 0 and "video" in (proc.stdout or "").lower()
    except Exception:
        return False


def _probe_duration_s(path: Path) -> float:
    fp = shutil.which("ffprobe")
    if not fp or not path.is_file():
        return 0.0
    try:
        proc = subprocess.run(
            [fp, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return float((proc.stdout or "0").strip() or 0.0)
    except Exception:
        return 0.0


def _run_vjepa_motion_on_clip(video_path: Path, vid: str, mid_s: int) -> dict[str, Any]:
    """Extract a 6s clip to MEDIA_ROOT, invoke V-JEPA 2 slot on cuda:0 via sensory bus, and clean up."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return {"ok": False, "error": "no_ffmpeg"}
    MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_clip = MEDIA_ROOT / f"_aaa_cal_{vid}_{os.getpid()}.mp4"
    try:
        proc = subprocess.run(
            [ff, "-v", "error", "-y", "-ss", str(max(5, mid_s)), "-i", str(video_path), "-t", "6", "-vf", "scale=320:180", "-an", "-c:v", "libx264", "-preset", "ultrafast", str(tmp_clip)],
            capture_output=True,
            timeout=25,
        )
        if proc.returncode != 0 or not tmp_clip.is_file():
            return {"ok": False, "error": "clip_extract_failed"}
        obj = run_slot_via_venv(
            {
                "slot": "motion",
                "path": f"/v1/media/files/{tmp_clip.name}",
                "device": "cuda:0",
                "num_frames": 16,
            },
            timeout_s=90,
        )
        if not isinstance(obj, dict):
            return {"ok": False, "error": f"unexpected_bus_response:{type(obj).__name__}"}

        def _num(key: str) -> float | None:
            val = obj.get(key)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return None
            fval = float(val)
            return fval if math.isfinite(fval) else None

        # The real V-JEPA 2 motion slot returns calibrated scores first, then raw
        # encoder norms; take the first numeric key actually present in the payload.
        score_source = ""
        m100 = None
        for key in ("motion_score_100", "motion_energy_100", "vjepa_motion_100", "l2_norm", "norm", "slot_norm"):
            num = _num(key)
            if num is None:
                continue
            score_source = key
            # *_100 keys are already 0..100 motion indices; raw norms need scaling.
            m100 = num if key.endswith("_100") else round(min(100.0, max(20.0, num * 2.4)), 2)
            break
        if m100 is None:
            # Real `_encode_motion_slot_torch` payload only carries `mean_token_norm`
            # (plus `taste_score_pred` / `qwen4_top_concepts` from the projector head).
            token_norm = _num("mean_token_norm")
            if token_norm is not None:
                score_source = "mean_token_norm"
                m100 = round(min(100.0, max(20.0, token_norm * 2.4)), 2)

        return {
            "ok": m100 is not None,
            "vjepa_motion_100": round(float(m100), 2) if m100 is not None else None,
            "score_source": score_source,
            "frames_encoded": obj.get("frames_encoded"),
            "taste_score_pred": obj.get("taste_score_pred"),
            "raw_keys": sorted(obj.keys())[:10],
            "device": obj.get("device", "cuda:0"),
            **({"error": "no_numeric_motion_metric"} if m100 is None else {}),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}
    finally:
        if tmp_clip.exists():
            try:
                tmp_clip.unlink()
            except Exception:
                pass


def _run_clap_audio_on_video(video_path: Path, vid: str, mid_s: int, biome: str) -> dict[str, Any]:
    """Extract a 15s wav audio clip and score via CLAP/AST + DSP (`fusen_specialist_lanes.py`)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return {"ok": False, "error": "no_ffmpeg"}
    MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_wav = MEDIA_ROOT / f"_aaa_cal_{vid}_{os.getpid()}.wav"
    try:
        proc = subprocess.run(
            [ff, "-v", "error", "-y", "-ss", str(max(5, mid_s)), "-i", str(video_path), "-t", "15", "-vn", "-ac", "1", "-ar", "48000", str(tmp_wav)],
            capture_output=True,
            timeout=25,
        )
        if proc.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size < 4096:
            return {"ok": False, "error": "wav_extract_failed"}
        from fusen_specialist_lanes import evaluate_audio_taste  # type: ignore[import-not-found]

        ares = evaluate_audio_taste(
            f"/v1/media/files/{tmp_wav.name}",
            kind="bgm",
            mode="fast",
            target_biome=biome,
        )
        if not isinstance(ares, dict) or not ares.get("ok"):
            return {"ok": False, "error": "audio_taste_unavailable"}

        dsp = ares.get("dsp") or {}
        subs = ares.get("musicality_subscores") or {}
        gmat = ares.get("genre_fit_matrix") or {}
        if not isinstance(gmat, dict):
            gmat = {}

        def _dsp_num(*keys: str) -> float:
            for k in keys:
                if k in dsp:
                    try:
                        return float(dsp[k])
                    except Exception:
                        continue
            return 0.0

        top_genre = str(ares.get("top_genre") or "")
        if not top_genre and gmat:
            top_genre = str(max(gmat.items(), key=lambda kv: float(kv[1] or 0.0))[0])

        genre_fit = subs.get("genre_fit")
        if genre_fit is None:
            # Fall back to objective genre-fit when the neural subscore layer is absent
            tgt_genre = str(ares.get("target_genre") or top_genre)
            pct = float(gmat.get(tgt_genre) or 0.0) if tgt_genre else 0.0
            genre_fit = round(max(2.0, min(9.8, 4.0 + min(5.4, pct * 0.14))), 1)

        return {
            "ok": True,
            "dynamic_range_db": round(_dsp_num("dynamic_range_db"), 2),
            "rms_db": round(_dsp_num("rms_db", "rms_dbfs"), 2),
            "peak_db": round(_dsp_num("peak_db", "peak_dbfs"), 2),
            "audio_taste_score": ares.get("taste_score"),
            "clap_genre_fit": round(float(genre_fit or 0.0), 2),
            "clap_top_genre": top_genre,
            "clap_margin": ares.get("clap_margin"),
            "genre_fit_matrix": {k: round(float(v or 0.0), 2) for k, v in list(gmat.items())[:4]},
            "musicality_subscores": {k: round(float(v or 0.0), 2) for k, v in list(subs.items())[:6]},
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}
    finally:
        if tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except Exception:
                pass


def aggregate_empirical_genre_bands(video_probes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute empirical p10 / median / p90 target bands globally and per genre."""
    metric_keys = (
        "crushed_black_pct",
        "clipped_white_pct",
        "dynamic_spread_luma",
        "squint_readability_10",
        "fg_bg_luma_separation",
        "center_value_spread",
        "saliency_focus_ratio",
        "vjepa_motion_100",
        "audio_dynamic_range_db",
        "clap_genre_fit",
    )

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"sample_videos": len(rows)}
        for mk in metric_keys:
            vals = [float(r[mk]) for r in rows if isinstance(r.get(mk), (int, float))]
            if vals:
                arr = np.array(vals, dtype=np.float64)
                out[mk] = {
                    "n": len(vals),
                    "p10": round(float(np.percentile(arr, 10)), 2),
                    "median": round(float(np.median(arr)), 2),
                    "p90": round(float(np.percentile(arr, 90)), 2),
                }
        return out

    by_genre_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in video_probes:
        g = str(row.get("genre") or "high_fantasy_rpg")
        by_genre_rows[g].append(row)

    return {
        "schema": f"{SCHEMA}.multimodal_targets",
        "updated_utc": _utc_now(),
        "total_videos_calibrated": len(video_probes),
        "global_aaa": _summarize(video_probes),
        "by_genre": {g: _summarize(rows) for g, rows in sorted(by_genre_rows.items())},
        "videos": video_probes,
    }


def calibrate_multimodal_aaa_targets(
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    telemetry_out: Path = DEFAULT_TELEMETRY_TARGETS,
    fix_partials: bool = True,
    max_videos: int = 10,
    run_vjepa: bool = True,
    run_clap: bool = True,
) -> dict[str, Any]:
    """Step 2: Clean broken .part/.webm files, probe real AAA videos with 5D + V-JEPA 2 + CLAP."""
    r = Path(assert_safe_target(nas_root, "nas_root"))
    tout = Path(assert_safe_target(telemetry_out, "telemetry_out"))
    t0 = time.perf_counter()

    vid_dir = r / "videos"
    kf_dir = r / "keyframes"
    vid_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    cleaned_partials: list[str] = []
    if fix_partials:
        for p in list(vid_dir.glob("*.part")) + list(vid_dir.glob("*.ytdl")) + list(vid_dir.glob("*.f251.webm")):
            try:
                p.unlink()
                cleaned_partials.append(p.name)
            except Exception:
                pass

    cat_path = r / "catalog" / "curated_youtube_videos.json"
    videos: list[dict[str, Any]] = []
    if cat_path.is_file():
        videos = [verify_video_game_from_title(v) for v in (json.loads(cat_path.read_text(encoding="utf-8")).get("videos") or [])]

    # Prioritize diverse genres + existing complete videos first
    selected: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    # First include videos that already have a valid mp4 on NAS
    for v in videos:
        vid = str(v.get("video_id") or "")
        mp4 = vid_dir / f"{vid}.mp4"
        if vid and _has_video_stream(mp4):
            selected.append(v)
            seen_vids.add(vid)
    # Then fill missing genres up to max_videos
    covered_genres = {str(v.get("genre")) for v in selected}
    for v in videos:
        if len(selected) >= max_videos:
            break
        vid = str(v.get("video_id") or "")
        if not vid or vid in seen_vids:
            continue
        if str(v.get("genre")) not in covered_genres:
            selected.append(v)
            seen_vids.add(vid)
            covered_genres.add(str(v.get("genre")))
    for v in videos:
        if len(selected) >= max_videos:
            break
        vid = str(v.get("video_id") or "")
        if vid and vid not in seen_vids:
            selected.append(v)
            seen_vids.add(vid)

    ff = shutil.which("ffmpeg")
    yt_bin = _yt_dlp_bin()
    video_probes: list[dict[str, Any]] = []
    redownloaded: list[str] = []

    for v in selected:
        vid = str(v.get("video_id") or "")
        out_mp4 = vid_dir / f"{vid}.mp4"
        if not _has_video_stream(out_mp4):
            if out_mp4.exists():
                try:
                    out_mp4.unlink()
                except Exception:
                    pass
            # Use compact <=360p fallback so long talks stay well under 120M and finish fast
            cmd = [
                yt_bin,
                "--no-playlist",
                "--js-runtimes", "node",
                "-f", "bv*[height<=360][ext=mp4]+ba[ext=m4a]/b[height<=360]/bv*[height<=480]+ba/b[height<=480]",
                "--merge-output-format", "mp4",
                "--max-filesize", "120M",
                "-o", str(vid_dir / f"{vid}.%(ext)s"),
                f"https://www.youtube.com/watch?v={vid}",
            ]
            try:
                subprocess.run(cmd, capture_output=True, text=True, timeout=110)
            except Exception:
                pass
            # Clean any newly stranded partial/audio-only files
            for bad in list(vid_dir.glob(f"{vid}.*.part")) + list(vid_dir.glob(f"{vid}.f*.webm")) + list(vid_dir.glob(f"{vid}.f*.m4a")):
                try:
                    bad.unlink()
                except Exception:
                    pass
            if _has_video_stream(out_mp4):
                redownloaded.append(vid)
            else:
                continue

        dur_s = _probe_duration_s(out_mp4) or float(v.get("duration_s") or 300)
        stamps = [max(10, int(dur_s * p)) for p in (0.25, 0.50, 0.75)]
        light_rows: list[dict[str, Any]] = []
        squint_rows: list[dict[str, Any]] = []
        kf_paths: list[str] = []
        if ff:
            for idx, ts in enumerate(stamps, 1):
                kf = kf_dir / f"{vid}_k{idx}.jpg"
                if not kf.is_file():
                    subprocess.run(
                        [ff, "-v", "error", "-y", "-ss", str(ts), "-i", str(out_mp4), "-frames:v", "1", "-q:v", "4", str(kf)],
                        capture_output=True,
                        timeout=15,
                    )
                if kf.is_file():
                    kf_paths.append(str(kf))
                    try:
                        light_rows.append(probe_lighting_materials(kf))
                        squint_rows.append(probe_squint_test_readability(kf))
                    except Exception:
                        pass

        mid_s = max(12, int(dur_s * 0.45))
        vjepa_res = _run_vjepa_motion_on_clip(out_mp4, vid, mid_s) if run_vjepa else {"ok": False, "skipped": True}
        clap_res = _run_clap_audio_on_video(out_mp4, vid, mid_s, str(v.get("biome") or "aethergate_frontier")) if run_clap else {"ok": False, "skipped": True}

        row: dict[str, Any] = {
            "video_id": vid,
            "game": v.get("game"),
            "genre": v.get("genre"),
            "biome": v.get("biome"),
            "title": v.get("title"),
            "keyframes": len(kf_paths),
            "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        }
        if light_rows:
            for k in ("crushed_black_pct", "clipped_white_pct", "dynamic_spread_luma"):
                row[k] = round(sum(float(x[k]) for x in light_rows) / len(light_rows), 2)
        if squint_rows:
            for k in ("squint_readability_10", "fg_bg_luma_separation", "center_value_spread", "saliency_focus_ratio"):
                row[k] = round(sum(float(x[k]) for x in squint_rows) / len(squint_rows), 2)
        if vjepa_res.get("ok") and vjepa_res.get("vjepa_motion_100") is not None:
            row["vjepa_motion_100"] = vjepa_res["vjepa_motion_100"]
        else:
            row["vjepa_status"] = vjepa_res.get("error", "skipped")
        if clap_res.get("ok"):
            row["audio_dynamic_range_db"] = clap_res["dynamic_range_db"]
            row["audio_rms_db"] = clap_res["rms_db"]
            row["clap_genre_fit"] = clap_res["clap_genre_fit"]
            row["clap_top_genre"] = clap_res["clap_top_genre"]
        else:
            row["clap_status"] = clap_res.get("error", "skipped")
        video_probes.append(row)

    agg = aggregate_empirical_genre_bands(video_probes)
    agg["cleaned_partials"] = cleaned_partials
    agg["redownloaded_videos"] = redownloaded
    agg["wall_s"] = round(time.perf_counter() - t0, 2)

    nas_targets = r / "catalog" / "aaa_multimodal_genre_targets.json"
    _atomic_write_json(nas_targets, agg)
    _atomic_write_json(tout, agg)

    return {
        "ok": len(video_probes) > 0,
        "nas_targets_path": str(nas_targets),
        "telemetry_targets_path": str(tout),
        "cleaned_partials": cleaned_partials,
        "redownloaded_videos": redownloaded,
        "total_videos_calibrated": len(video_probes),
        "genres_calibrated": sorted(agg["by_genre"].keys()),
        "global_aaa": agg["global_aaa"],
        "by_genre": agg["by_genre"],
        "wall_s": agg["wall_s"],
    }


def _frontier_consensus_score(council: dict[str, Any]) -> float | None:
    vals = [
        float(council[k])
        for k in ("fable_5_2", "neon_frontier", "astra_6_3")
        if isinstance(council.get(k), (int, float))
    ]
    if not vals:
        return None
    return round(float(np.median(vals)), 3)


def _extract_chosen_fixes(chosen_raw: Any) -> list[str]:
    obj = _extract_json_obj(chosen_raw) if isinstance(chosen_raw, str) else (chosen_raw if isinstance(chosen_raw, dict) else {})
    fixes: list[str] = []
    for k in ("specific_fixes", "fixes", "challenger_defects"):
        v = obj.get(k)
        if isinstance(v, list):
            fixes.extend(str(x) for x in v if str(x).strip())
    return fixes


def _fix_alignment_score(pred_fixes: list[str], frontier_fixes: list[str]) -> float:
    """Measure technical concept recall & specificity alignment against Frontier Council fixes (0..100)."""
    pred_txt = " ".join(pred_fixes)
    front_txt = " ".join(frontier_fixes)
    p_toks = {m.group(0).lower() for m in TECH_TOKENS_RE.finditer(pred_txt)}
    f_toks = {m.group(0).lower() for m in TECH_TOKENS_RE.finditer(front_txt)}
    if not p_toks:
        return 0.0
    if not f_toks:
        return round(min(100.0, len(p_toks) * 14.0), 1)
    recall = len(p_toks & f_toks) / max(1, len(f_toks))
    precision = len(p_toks & f_toks) / max(1, len(p_toks))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    spec_bonus = min(0.20, len(p_toks) * 0.025)
    return round(min(100.0, (f1 * 0.80 + spec_bonus) * 100.0), 1)


def _format_aaa_calibration_hint(genre: str, targets: dict[str, Any]) -> str:
    by_g = (targets.get("by_genre") or {}).get(genre) or targets.get("global_aaa") or {}
    if not by_g:
        return ""
    parts: list[str] = []
    for k, lbl in (
        ("crushed_black_pct", "crushed_black%"),
        ("dynamic_spread_luma", "luma_spread"),
        ("squint_readability_10", "squint/10"),
        ("vjepa_motion_100", "vjepa_motion"),
        ("audio_dynamic_range_db", "audio_DR_dB"),
    ):
        band = by_g.get(k)
        if isinstance(band, dict) and "median" in band:
            parts.append(f"{lbl}={band['p10']}..{band['p90']} (med {band['median']})")
    if not parts:
        return ""
    return f"AAA Empirical Targets ({genre}): " + ", ".join(parts)


def _build_arm_tkg_temp(base_tkg_path: Path, mode: str, snap_path: Path, tmp_dir: Path) -> Path:
    """Create isolated temp TKG JSON for Arm A (no NAS), Arm B (old noisy NAS), or Arm C (distilled NAS)."""
    out = tmp_dir / f"tkg_{mode}.json"
    if mode == "old_noisy_nas" and snap_path.is_file():
        data = _load_tkg(snap_path)
    else:
        data = _load_tkg(base_tkg_path)
    if mode == "no_nas_baseline":
        nodes = data.get("nodes") or {}
        data["nodes"] = {k: v for k, v in nodes.items() if not str(k).startswith("aaa_study_")}
    _save_tkg(out, data)
    return out


def _stratified_ablation_pairs(dpo_jsonl: Path, max_pairs: int = 24) -> list[dict[str, Any]]:
    if not dpo_jsonl.is_file():
        return []
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in dpo_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        c_img = Path(str(rec.get("challenger_img") or ""))
        a_img = Path(str(rec.get("anchor_img") or ""))
        f_sc = _frontier_consensus_score(rec.get("council_scores") or {})
        if f_sc is None or not c_img.is_file() or not a_img.is_file():
            continue
        rec["_frontier_score"] = f_sc
        dom = str(rec.get("domain") or "visuals_aethergate")
        by_dom[dom].append(rec)

    selected: list[dict[str, Any]] = []
    doms = sorted(by_dom.keys())
    idx = 0
    while len(selected) < max_pairs and doms:
        progressed = False
        for d in doms:
            if idx < len(by_dom[d]):
                # Pick from most recent first for relevance
                selected.append(by_dom[d][-1 - idx])
                progressed = True
                if len(selected) >= max_pairs:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _judge_pair_pixel_native(
    challenger_img: str,
    anchor_img: str,
    domain: str,
    criteria: str,
    pixel_judge_url: str,
) -> dict[str, Any]:
    _check_url_safe(pixel_judge_url)
    payload = {
        "challenger_img": challenger_img,
        "anchor_img": anchor_img,
        "domain": domain,
        "criteria": criteria,
    }
    req = urllib.request.Request(
        pixel_judge_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _judge_pair_text_grounded(
    pair: dict[str, Any],
    c_5d: dict[str, Any],
    a_5d: dict[str, Any],
    tkg_prompt: str,
    cal_hint: str,
    llm_url: str,
    model: str,
) -> dict[str, Any]:
    sys_p = (
        "You are CereWorld's AAA visual/gameplay judge comparing Challenger (A) vs Gold Anchor (B). "
        "Be brutally honest; never inflate scores when Challenger trails Gold. Output STRICT JSON only with keys: "
        "challenger_score (0.0, 0.25, 0.5, 0.75, or 1.0), winner ('A', 'B', or 'tie'), "
        "specific_fixes (list of 3 concrete Three.js/shader/lighting/HUD/animation fixes)."
    )
    usr_p = (
        f"Domain: {pair.get('domain')} | Criteria: {pair.get('criteria')}\n"
        f"Challenger 5D Probes: lighting={c_5d['lighting']['lighting_material_10']}/10 "
        f"(crushed={c_5d['lighting']['crushed_black_pct']}%, spread={c_5d['lighting']['dynamic_spread_luma']}), "
        f"squint={c_5d['squint']['squint_readability_10']}/10 (fg_bg={c_5d['squint']['fg_bg_luma_separation']}, "
        f"saliency={c_5d['squint']['saliency_focus_ratio']})\n"
        f"Anchor 5D Probes: lighting={a_5d['lighting']['lighting_material_10']}/10 "
        f"(crushed={a_5d['lighting']['crushed_black_pct']}%, spread={a_5d['lighting']['dynamic_spread_luma']}), "
        f"squint={a_5d['squint']['squint_readability_10']}/10 (fg_bg={a_5d['squint']['fg_bg_luma_separation']}, "
        f"saliency={a_5d['squint']['saliency_focus_ratio']})\n"
        + (f"{cal_hint}\n" if cal_hint else "")
        + (f"Taste TKG Rules:\n{tkg_prompt[:900]}\n" if tkg_prompt else "")
        + "Return JSON now."
    )
    obj = _call_gpu0_llm_json(sys_p, usr_p, llm_url=llm_url, model=model, max_tokens=220)
    sc = obj.get("challenger_score")
    try:
        scf = max(0.0, min(1.0, float(sc)))
    except Exception:
        scf = 0.25
    fixes = obj.get("specific_fixes") if isinstance(obj.get("specific_fixes"), list) else []
    return {
        "challenger_score": scf,
        "winner": str(obj.get("winner") or ("A" if scf > 0.5 else ("tie" if scf == 0.5 else "B"))),
        "specific_fixes": [str(x) for x in fixes if str(x).strip()][:4],
    }


def evaluate_ablation_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Frontier agreement %, MAE, False-AAA %, and Fix Alignment % from scored records."""
    if not records:
        return {
            "n": 0,
            "frontier_agreement_pct": 0.0,
            "mae_vs_frontier": 1.0,
            "false_aaa_pct": 0.0,
            "fix_alignment_pct": 0.0,
            "composite_score": 0.0,
        }
    n = len(records)
    agree = sum(1 for r in records if abs(float(r["pred_score"]) - float(r["frontier_score"])) <= 0.25)
    mae = sum(abs(float(r["pred_score"]) - float(r["frontier_score"])) for r in records) / n
    low_f = [r for r in records if float(r["frontier_score"]) <= 0.25]
    false_aaa = sum(1 for r in low_f if float(r["pred_score"]) >= 0.75)
    false_aaa_pct = (100.0 * false_aaa / len(low_f)) if low_f else 0.0
    fix_align = sum(float(r.get("fix_alignment_pct") or 0.0) for r in records) / n
    agree_pct = 100.0 * agree / n
    # Composite: agreement (0-100) + 0.35 * fix_align - 50 * mae - 1.5 * false_aaa_pct
    comp = agree_pct + 0.35 * fix_align - 50.0 * mae - 1.5 * false_aaa_pct
    return {
        "n": n,
        "frontier_agreement_pct": round(agree_pct, 1),
        "mae_vs_frontier": round(mae, 3),
        "false_aaa_pct": round(false_aaa_pct, 1),
        "fix_alignment_pct": round(fix_align, 1),
        "composite_score": round(comp, 2),
    }


def decide_pillar_gating(
    arm_a_records: list[dict[str, Any]],
    arm_c_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Decide per-pillar keep/prune based on Arm C vs Arm A Frontier alignment."""
    a_by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c_by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in arm_a_records:
        a_by_p[str(r.get("pillar") or "general")].append(r)
    for r in arm_c_records:
        c_by_p[str(r.get("pillar") or "general")].append(r)

    per_pillar: dict[str, Any] = {}
    kept_pillars: list[str] = []
    pruned_pillars: list[str] = []
    for p in sorted(set(a_by_p.keys()) | set(c_by_p.keys())):
        ma = evaluate_ablation_metrics(a_by_p[p])
        mc = evaluate_ablation_metrics(c_by_p[p])
        delta_comp = round(mc["composite_score"] - ma["composite_score"], 2)
        delta_agree = round(mc["frontier_agreement_pct"] - ma["frontier_agreement_pct"], 1)
        delta_fix = round(mc["fix_alignment_pct"] - ma["fix_alignment_pct"], 1)
        false_aaa_regressed = mc["false_aaa_pct"] > ma["false_aaa_pct"] + 0.1
        keep = (not false_aaa_regressed) and (delta_comp >= -0.5)
        per_pillar[p] = {
            "arm_a": ma,
            "arm_c": mc,
            "delta_composite": delta_comp,
            "delta_agreement_pct": delta_agree,
            "delta_fix_alignment_pct": delta_fix,
            "decision": "KEEP" if keep else "PRUNE",
        }
        if keep:
            kept_pillars.append(p)
        else:
            pruned_pillars.append(p)
    return {
        "per_pillar": per_pillar,
        "kept_pillars": kept_pillars,
        "pruned_pillars": pruned_pillars,
    }


def run_hard_ab_taste_ablation(
    nas_root: Path = DEFAULT_NAS_ROOT,
    *,
    dpo_jsonl: Path = DEFAULT_DPO_JSONL,
    tkg_path: Path = DEFAULT_TKG_PATH,
    telemetry_targets_path: Path = DEFAULT_TELEMETRY_TARGETS,
    ablation_bench_out: Path = DEFAULT_ABLATION_BENCH_OUT,
    max_pairs: int = 24,
    pixel_judge_url: str = DEFAULT_PIXEL_JUDGE_URL,
    text_judge_url: str = DEFAULT_LLM_URL,
    text_judge_model: str = DEFAULT_LLM_MODEL,
    prune_regressing_pillars: bool = True,
) -> dict[str, Any]:
    """Step 3: Hard 3-arm A/B ablation against Frontier Council ground truth + automatic pruning gate."""
    r = Path(assert_safe_target(nas_root, "nas_root"))
    tp = Path(assert_safe_target(tkg_path, "tkg_path"))
    bout = Path(assert_safe_target(ablation_bench_out, "ablation_bench_out"))
    _check_url_safe(pixel_judge_url)
    _check_url_safe(text_judge_url)
    t0 = time.perf_counter()

    pairs = _stratified_ablation_pairs(dpo_jsonl, max_pairs=max_pairs)
    if not pairs:
        return {"ok": False, "error": f"No valid Frontier Council pairs found in {dpo_jsonl}"}

    snap_path = r / "catalog" / "tkg_pre_cleanup_snapshot.json"
    cal_targets = json.loads(telemetry_targets_path.read_text(encoding="utf-8")) if telemetry_targets_path.is_file() else {}

    # Precompute 5D probes once per unique image path so all 3 arms share identical pixels/probes
    probe_cache: dict[str, dict[str, Any]] = {}
    for p in pairs:
        for k in ("challenger_img", "anchor_img"):
            ip = str(p[k])
            if ip not in probe_cache:
                probe_cache[ip] = {
                    "lighting": probe_lighting_materials(ip),
                    "squint": probe_squint_test_readability(ip),
                }

    arms = ("no_nas_baseline", "old_noisy_nas", "distilled_calibrated_nas")
    pixel_arm_recs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    text_arm_recs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    with tempfile.TemporaryDirectory(prefix="cw_nas_ablation_") as td:
        tdir = Path(td)
        arm_tkgs = {a: _build_arm_tkg_temp(tp, a, snap_path, tdir) for a in arms}

        for pair in pairs:
            dom = str(pair.get("domain") or "visuals_aethergate")
            clean_pillar = dom.split(":", 1)[1] if ":" in dom else dom
            biome = DOMAIN_TO_BIOME.get(clean_pillar, "aethergate_frontier")
            genre = DOMAIN_TO_GENRE.get(clean_pillar, "high_fantasy_rpg")
            f_score = float(pair["_frontier_score"])
            f_fixes = _extract_chosen_fixes(pair.get("chosen"))
            c_img = str(pair["challenger_img"])
            a_img = str(pair["anchor_img"])

            for arm in arms:
                tkg_q = query_taste_tkg(
                    pillar=clean_pillar,
                    biome=biome,
                    query_text=f'{clean_pillar} {biome} {genre}',
                    top_k=4,
                    tkg_path=arm_tkgs[arm],
                )
                tkg_prompt = str(tkg_q.get("prompt_block") or "")
                cal_hint = _format_aaa_calibration_hint(genre, cal_targets) if arm == "distilled_calibrated_nas" else ""

                # 1. Pixel-Native Multimodal LoRA v4 (:18501)
                crit_aug = str(pair.get("criteria") or "")
                if cal_hint:
                    crit_aug += f" | {cal_hint}"
                if tkg_prompt and arm != "no_nas_baseline":
                    # Inject top concise rubric lines cleanly into criteria
                    top_lines = [ln.strip() for ln in tkg_prompt.splitlines() if ln.strip() and not ln.startswith("#")][:2]
                    if top_lines:
                        crit_aug += " | " + " ; ".join(top_lines)[:260]
                try:
                    pres = _judge_pair_pixel_native(c_img, a_img, dom, crit_aug, pixel_judge_url)
                    p_score = float(pres.get("challenger_score", 0.25))
                    p_fixes = list(pres.get("specific_fixes") or pres.get("challenger_defects") or [])
                except Exception:
                    p_score = 0.25
                    p_fixes = []
                pixel_arm_recs[arm].append(
                    {
                        "domain": dom,
                        "pillar": clean_pillar,
                        "frontier_score": f_score,
                        "pred_score": p_score,
                        "fix_alignment_pct": _fix_alignment_score(p_fixes, f_fixes),
                    }
                )

                # 2. GPU-0 Grounded Taste Judge (:18499)
                try:
                    tres = _judge_pair_text_grounded(
                        pair,
                        probe_cache[c_img],
                        probe_cache[a_img],
                        tkg_prompt,
                        cal_hint,
                        text_judge_url,
                        text_judge_model,
                    )
                    t_score = float(tres["challenger_score"])
                    t_fixes = list(tres["specific_fixes"])
                except Exception:
                    t_score = 0.25
                    t_fixes = []
                text_arm_recs[arm].append(
                    {
                        "domain": dom,
                        "pillar": clean_pillar,
                        "frontier_score": f_score,
                        "pred_score": t_score,
                        "fix_alignment_pct": _fix_alignment_score(t_fixes, f_fixes),
                    }
                )

    pixel_summary = {a: evaluate_ablation_metrics(pixel_arm_recs[a]) for a in arms}
    text_summary = {a: evaluate_ablation_metrics(text_arm_recs[a]) for a in arms}
    # Combined evaluation records across both judges for strict per-pillar gating
    combined_a = pixel_arm_recs["no_nas_baseline"] + text_arm_recs["no_nas_baseline"]
    combined_b = pixel_arm_recs["old_noisy_nas"] + text_arm_recs["old_noisy_nas"]
    combined_c = pixel_arm_recs["distilled_calibrated_nas"] + text_arm_recs["distilled_calibrated_nas"]
    combined_summary = {
        "no_nas_baseline": evaluate_ablation_metrics(combined_a),
        "old_noisy_nas": evaluate_ablation_metrics(combined_b),
        "distilled_calibrated_nas": evaluate_ablation_metrics(combined_c),
    }

    gating = decide_pillar_gating(combined_a, combined_c)
    pruned_rules_count = 0
    tkg_res: dict[str, Any] = {"skipped": True}
    if prune_regressing_pillars and gating["pruned_pillars"]:
        rules_path = r / "craft_rules" / "craft_rules.jsonl"
        if rules_path.is_file():
            kept_rows: list[dict[str, Any]] = []
            bad_set = set(gating["pruned_pillars"])
            for ln in rules_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                sid = str(obj.get("study_id") or "")
                pil = str(obj.get("pillar") or "").strip().lower()
                if sid.startswith("yt_distilled_") and pil in bad_set:
                    pruned_rules_count += 1
                    continue
                kept_rows.append(obj)
            tmp_r = rules_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
            with tmp_r.open("w", encoding="utf-8") as fh:
                for rec in kept_rows:
                    fh.write(json.dumps(rec) + "\n")
            os.replace(tmp_r, rules_path)
            _rebuild_embeddings_and_index(r)
            tkg_res = sync_nas_studies_to_taste_tkg(root=r, tkg_path=tp, prune_stale=True)

    c_vs_a_delta = round(
        combined_summary["distilled_calibrated_nas"]["composite_score"]
        - combined_summary["no_nas_baseline"]["composite_score"],
        2,
    )
    c_vs_b_delta = round(
        combined_summary["distilled_calibrated_nas"]["composite_score"]
        - combined_summary["old_noisy_nas"]["composite_score"],
        2,
    )

    report = {
        "ok": True,
        "schema": f"{SCHEMA}.ablation",
        "ts_utc": _utc_now(),
        "pairs_evaluated": len(pairs),
        "pixel_native_lora_v4": pixel_summary,
        "gpu0_grounded_taste_judge": text_summary,
        "combined": combined_summary,
        "deltas": {
            "distilled_vs_no_nas_composite": c_vs_a_delta,
            "distilled_vs_old_noisy_composite": c_vs_b_delta,
            "pixel_agreement_delta_vs_no_nas": round(
                pixel_summary["distilled_calibrated_nas"]["frontier_agreement_pct"]
                - pixel_summary["no_nas_baseline"]["frontier_agreement_pct"],
                1,
            ),
            "text_agreement_delta_vs_no_nas": round(
                text_summary["distilled_calibrated_nas"]["frontier_agreement_pct"]
                - text_summary["no_nas_baseline"]["frontier_agreement_pct"],
                1,
            ),
            "text_fix_align_delta_vs_no_nas": round(
                text_summary["distilled_calibrated_nas"]["fix_alignment_pct"]
                - text_summary["no_nas_baseline"]["fix_alignment_pct"],
                1,
            ),
        },
        "pillar_gating": gating,
        "pruned_regressing_distilled_rules": pruned_rules_count,
        "post_gate_tkg_sync": tkg_res,
        "gate_verdict": "KEEP_DISTILLED" if c_vs_a_delta >= 0.0 else "SELECTIVE_PRUNE",
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(r / "catalog" / "ablation_gate_report.json", report)
    _atomic_write_json(bout, report)
    return report


def run_self_test() -> dict[str, Any]:
    """Pure-CPU zero-network self-test (WrongAcc == 0)."""
    checks: dict[str, bool] = {}

    # 1. Safety guard refuses GPU-1 & frozen baseline
    refused = False
    try:
        assert_safe_target("http://127.0.0.1:18307/v1/chat", "test")
    except PermissionError:
        refused = True
    checks["safety_guard_ok"] = refused

    # 2. Title-based game verification catches Elden Ring vs Genshin mismatch
    v_fix = verify_video_game_from_title(
        {
            "video_id": "fFINDxwMjVU",
            "game": "Genshin Impact",
            "genre": "high_fantasy_rpg",
            "biome": "aethergate_frontier",
            "title": "Elden Ring Ray Tracing Upgrade Test - Is It Worth It? - PS5 vs Xbox Series X vs PC",
        }
    )
    checks["title_game_verify_ok"] = (
        v_fix.get("game") == "Elden Ring"
        and v_fix.get("genre") == "boss_dark_rpg"
        and v_fix.get("biome") == "obsidian_arena"
    )

    # 3. Rule quality gate rejects noisy ASR garbage and accepts clean technical rule
    bad_ok, _ = is_clean_distilled_rule(
        {
            "defect_pattern": "bad",
            "craft_principle": "myself the key points on patch 1.09 get rrac shadows and yes if you're",
            "threejs_fix": "rrac shadows",
        }
    )
    good_ok, _ = is_clean_distilled_rule(
        {
            "defect_pattern": "Flat dark silhouettes blending into arena fog",
            "craft_principle": "Add warm directional rim lighting and subtle specular edge contrast to separate dark boss silhouettes from background fog.",
            "threejs_fix": "Attach a back-angled SpotLight rim caster (intensity 2.4) and raise armor metalness to 0.55 with roughness 0.35.",
        }
    )
    checks["rule_quality_gate_ok"] = (not bad_ok) and good_ok

    # 4. Dry-run distill + prune bulk_* and raw yt_* + TKG stale prune in temp dir
    with tempfile.TemporaryDirectory(prefix="cw_distill_test_") as td:
        tdir = Path(td)
        nas_sim = tdir / "nas"
        tkg_sim = tdir / "tkg.json"
        init_nas_study_library(nas_sim)
        rules_p = nas_sim / "craft_rules" / "craft_rules.jsonl"
        with rules_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"study_id": "bulk_fake_1", "game": "X", "craft_principle": "bulk template junk", "technical_mechanism": "junk"}) + "\n")
            fh.write(json.dumps({"study_id": "yt_abc_10", "game": "X", "craft_principle": "rrac shadows and yes if you're", "technical_mechanism": "rrac"}) + "\n")
        sync_nas_studies_to_taste_tkg(root=nas_sim, tkg_path=tkg_sim, prune_stale=False)
        verb_dir = nas_sim / "transcripts" / "verbatim"
        verb_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            verb_dir / "testvid1.json",
            {
                "video_id": "testvid1",
                "title": "Elden Ring Combat Timing Analysis",
                "game": "Elden Ring",
                "genre": "boss_dark_rpg",
                "biome": "obsidian_arena",
                "pillar": "attacks_combat_vfx",
                "channel": "Digital Foundry",
                "segments": [
                    {"start": 10.0, "duration": 5.0, "text": "Notice how boss lighting and shadow contrast separate silhouette readability during heavy hitstop combat attacks."},
                    {"start": 15.0, "duration": 5.0, "text": "Clear anticipation keyframes, camera recoil, and specular spark VFX sell every sword strike clearly."},
                ],
            },
        )
        dres = distill_and_denoise_nas_library(nas_sim, tkg_path=tkg_sim, dry_run_llm=True)
        checks["distill_and_prune_ok"] = bool(
            dres.get("ok")
            and dres["pruned_from_jsonl"]["bulk"] == 1
            and dres["pruned_from_jsonl"]["raw_yt_asr"] == 1
            and dres["distilled_llm_rules"] >= 1
            and dres["tkg_sync"]["removed_stale"] >= 2
        )

    # 5. Empirical aggregation + pillar gating logic
    agg = aggregate_empirical_genre_bands(
        [
            {"genre": "high_fantasy_rpg", "crushed_black_pct": 1.2, "squint_readability_10": 9.1, "vjepa_motion_100": 82.0},
            {"genre": "high_fantasy_rpg", "crushed_black_pct": 2.4, "squint_readability_10": 9.5, "vjepa_motion_100": 86.0},
        ]
    )
    gate = decide_pillar_gating(
        [
            {"pillar": "hud", "frontier_score": 0.25, "pred_score": 0.5, "fix_alignment_pct": 40.0},
            {"pillar": "animations", "frontier_score": 0.25, "pred_score": 0.25, "fix_alignment_pct": 60.0},
        ],
        [
            {"pillar": "hud", "frontier_score": 0.25, "pred_score": 0.25, "fix_alignment_pct": 75.0},
            {"pillar": "animations", "frontier_score": 0.25, "pred_score": 0.75, "fix_alignment_pct": 20.0},
        ],
    )
    checks["aggregation_and_gating_ok"] = (
        agg["by_genre"]["high_fantasy_rpg"]["vjepa_motion_100"]["median"] == 84.0
        and "hud" in gate["kept_pillars"]
        and "animations" in gate["pruned_pillars"]
    )

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld AAA Craft Library Distiller, Calibrator & Hard A/B Ablation Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--distill-all", action="store_true")
    ap.add_argument("--calibrate-videos", action="store_true")
    ap.add_argument("--run-ablation", action="store_true")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--nas-root", type=Path, default=DEFAULT_NAS_ROOT)
    ap.add_argument("--max-rules-per-video", type=int, default=4)
    ap.add_argument("--max-videos", type=int, default=10)
    ap.add_argument("--max-pairs", type=int, default=24)
    ap.add_argument("--no-prune", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    out: dict[str, Any] = {}
    if args.distill_all or args.run_all:
        out["distill"] = distill_and_denoise_nas_library(
            args.nas_root,
            max_rules_per_video=args.max_rules_per_video,
        )
    if args.calibrate_videos or args.run_all:
        out["calibrate"] = calibrate_multimodal_aaa_targets(
            args.nas_root,
            max_videos=args.max_videos,
        )
    if args.run_ablation or args.run_all:
        out["ablation"] = run_hard_ab_taste_ablation(
            args.nas_root,
            max_pairs=args.max_pairs,
            prune_regressing_pillars=not args.no_prune,
        )

    if out:
        print(json.dumps(out, indent=2))
        return 0 if all(v.get("ok") for v in out.values()) else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
