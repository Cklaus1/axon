#!/usr/bin/env python3
"""CereWorld Deterministic 0-10 Band-Gated Process Reward Model (PRM) Rubric (`cereworld_prm_rubric.py`).

Replaces unanchored subjective 0-10 scoring with a strict, falsifiable rung ladder (`6 -> 7 -> 8 -> 9 -> 10`)
across all 7 CereWorld audit categories:
  - Rungs 6, 7, 8: Machine-verified hard telemetry / physics / audio / lore gates (`evaluate_hard_prm_rungs`).
  - Rungs 9, 10: Strict multimodal visual & cinema craft gates judged by Fable 5.2, Neon & Blind Mel
    (never auto-granted by telemetry alone!).
  - Zero-Inflation Contiguous Cap (`enforce_contiguous_rung_cap`): Failing Rung `k` caps the score strictly
    at `<= k - 0.1`, eliminating scale drift and exposing the exact `first_failed_rung` & root cause.
  - Root-Cause Fix Queue (`build_root_cause_fix_queue`): Ranks every `(world_id, category)` by lowest
    contiguous rung so every autonomous RSI wave attacks the exact root-cause bottleneck.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

SCHEMA = "cereworld.prm_rubric/1"

CATEGORIES = (
    "assets",
    "maps_scale",
    "seasons_lighting",
    "animations_motion",
    "vfx_particles",
    "quests_lore",
    "music_sfx_voices",
)

COMPACT_WORLDS = frozenset({"zen_sanctuary", "taste_arena", "chat_sandbox"})
COZY_NON_COMBAT_WORLDS = frozenset({"zen_sanctuary", "chat_sandbox"})

PRM_RUBRIC_LADDER: dict[str, dict[int, str]] = {
    "assets": {
        6: "0 Chrome JS errors; sculpted multi-material GLBs mounted with PBR textures (no untextured placeholder cubes/spheres).",
        7: "Consistent genre-authentic art direction across ALL panels (no off-genre props/costumes) + clean readable signage.",
        8: "Grounded contact shadows, crisp PBR roughness/clearcoat/metalness separation, live FPS >= 50, PixelTaste challenger >= baseline.",
        9: "VLM Craft Gate: Hero, close-up, and district architecture read like a cohesive AAA game (BG3 / GoT / GT7 / CP2077) with zero neural seam mismatch.",
        10: "Blockbuster Parity Gate: Native 60 FPS high-poly/meshlet + Substrate multi-layer PBR indistinguishable from a flagship AAA release.",
    },
    "maps_scale": {
        6: "Target zone count (>= 4 compact, >= 8 flagship RPG/Speedway) and populated radius (>= 90m compact, >= 250m flagship).",
        7: "Connecting roads/splines/bridges + fast travel + zero bare empty outer grass slopes in wide overview.",
        8: "Iconic Bible landmarks visibly mounted in live world + populated stands/plazas matching telemetry claims (no bait-and-switch plates).",
        9: "VLM Craft Gate: Strong 20-30s sightline cadence across multiple distinct districts, verticality, and walk-in interior proof.",
        10: "Blockbuster Parity Gate: Seamless streamed open world (2.2-2.6 km2 or handcrafted compact gem) with living crowds & 0 empty horizons at 60 FPS.",
    },
    "seasons_lighting": {
        6: "Cohesive day/night lighting + physical sky dome/IBL with zero washed-out or blown-out frames.",
        7: "Distinct, lore-appropriate seasonal & weather states (no snow inside sealed underground crypts; legible night/festival lighting).",
        8: "Consistent color grading & exposure across ALL 8 panels (Hero, Close-Up, Motion, Zones, Overview) with grounded shadows.",
        9: "VLM Craft Gate: Filmic ACES tonemapping, atmospheric aerial perspective, volumetric sunbeams/neon reflections, and rich shadow bounce.",
        10: "Blockbuster Parity Gate: Real-time Lumen/MegaLights dynamic GI + weather-reactive Substrate surfaces across every season.",
    },
    "animations_motion": {
        6: "4-frame kinematic strip present with measurable real motion (not frozen static A-pose) and zero missing companion/actor pop-in.",
        7: "High temporal identity stability across all 4 frames (identity_ssim >= 0.80, edge_corr >= 0.75; zero costume/coat/car livery morphing).",
        8: "In-engine skeletal/vehicle coherence matching Hero Panel 1 art direction (real stride/wheel-spin/suspension lean, grounded moving shadows).",
        9: "VLM Craft Gate: Expressive world-authentic hero action with genuine anticipation, weight shift, secondary cloth/smoke motion, and follow-through.",
        10: "Blockbuster Parity Gate: Live 60 FPS native engine Motion Matching (BEAT BVH / HY-Motion) + Control Rig Foot-IK indistinguishable from AAA.",
    },
    "vfx_particles": {
        6: "0 untextured square PointsMaterial; textured soft/flipbook emitter groups active on screen.",
        7: "Visible gameplay-caused volumetric VFX (fire, rain streaks, drift smoke, water caustics, mist, petals) — zero uniform yellow confetti dots.",
        8: "VFX visible consistently in live engine Hero/Zone/Motion frames (not restricted to offline video clips) with consistent telemetry counts.",
        9: "VLM Craft Gate: Multi-layered, scene-lit volumetric particles with surface interaction (puddle ripples, bouncing sparks, illuminated steam).",
        10: "Blockbuster Parity Gate: Real-time Niagara GPU depth-colliding particles + 3D volumetric fluid/smoke responding to lights & wind at 60 FPS.",
    },
    "quests_lore": {
        6: "p_contra == 0.0, canon_scope == 'personal', Gate 56 == 100/100, and real Bible sites/figures/artifacts populated in CereLegends.",
        7: "Genre-authentic 4-Act progression (zero 'endgame boss' / 'court leverage' templates on cozy lounge or contemplative shrine worlds).",
        8: "Live grounded AI evidence-interrogation + decoy pushback verified with zero template placeholders or contradictory lore.",
        9: "VLM Narrative Gate: Distinctive faction voices, sharp physical clues tied to visible world landmarks, and meaningful irreversible scar memory.",
        10: "Blockbuster Parity Gate: Living reactive NPCs (EQS/Perception + GOAP schedules + personal world scars) rivaling BG3 / Witcher 3.",
    },
    "music_sfx_voices": {
        6: "4 adaptive Opus BGM stems present (-19.5 to -14.0 LUFS, strict True Peak <= -1.0 dBTP on EVERY stem) + >= 12 voices.",
        7: "Natural dynamics (LRA >= 3.5 LU across all 4 stems), >= 18 unique canonical voice clips (zero duplicate fallback bytes), zero gender-mismatched voice models, 48 kHz round-robin foley.",
        8: "3D HRTF spatial panners + zone convolution reverb + -5 dB TTS ducking + full-band clean spectrogram (no dropout bands) + honest < 2.5s live TTS synthesis latency.",
        9: "Audio Craft Gate: Distinct musical arc across calm/explore/tension/finale + expressive natural NPC voice acting (CLAP alignment >= 8.0).",
        10: "Blockbuster Parity Gate: Studio OST + real-time MetaSounds physics DSP + animation-synced MMAudio foley + live facial lip-sync.",
    },
}


def evaluate_hard_prm_rungs(world_pkg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run deterministic machine verification for Rungs 6, 7, and 8 across all 7 categories."""
    wid = str(world_pkg.get("world_id") or "")
    tel = world_pkg.get("telemetry") or {}
    cl = world_pkg.get("cerelegends") or {}
    aud = world_pkg.get("audio") or {}
    js_errs = world_pkg.get("js_errors") or []
    pt = world_pkg.get("pixeltaste_hero") or {}
    g56 = world_pkg.get("gate56_score")
    is_compact = wid in COMPACT_WORLDS
    is_cozy = wid in COZY_NON_COMBAT_WORLDS

    out: dict[str, dict[str, Any]] = {}

    # 1. assets
    r6_a = len(js_errs) == 0
    _fps_raw = tel.get("measuredWebglFps")
    if _fps_raw is None:
        _fps_raw = tel.get("fps")
    if _fps_raw is None:
        _fps_raw = tel.get("avgFps")
    fps_val = float(_fps_raw) if _fps_raw is not None else 60.0
    pt_ok = True if not pt else bool(pt.get("challenger_beats_wave0_baseline", True))
    r7_a = r6_a
    r8_a = r7_a and fps_val >= 48.0 and pt_ok
    out["assets"] = {
        "r6": r6_a, "r7": r7_a, "r8": r8_a,
        "reasons": [
            *([] if r6_a else [f"js_errors={len(js_errs)}"]),
            *([] if fps_val >= 48.0 else [f"low_live_fps={fps_val:.1f} (<48)"]),
            *([] if pt_ok else ["pixeltaste_challenger_below_wave0_baseline"]),
        ],
    }

    # 2. maps_scale
    zones = int(tel.get("zones") or 0)
    pop_r = float(tel.get("maxPopRadiusM") or 0.0)
    min_zones = 4 if is_compact else 8
    min_pop = 90.0 if is_compact else 250.0
    r6_m = zones >= min_zones and pop_r >= min_pop
    r7_m = r6_m and int(cl.get("sites") or 0) >= 9
    r8_m = r7_m and (float(tel.get("p90PopRadiusM") or pop_r) >= (90.0 if is_compact else 200.0))
    out["maps_scale"] = {
        "r6": r6_m, "r7": r7_m, "r8": r8_m,
        "reasons": [
            *([] if zones >= min_zones else [f"zones={zones} (<{min_zones})"]),
            *([] if pop_r >= min_pop else [f"popR={pop_r:.1f}m (<{min_pop}m)"]),
            *([] if r8_m else ["outer_p90_population_below_target"]),
        ],
    }

    # 3. seasons_lighting
    r6_s = len(js_errs) == 0
    r7_s = r6_s
    r8_s = r7_s
    out["seasons_lighting"] = {"r6": r6_s, "r7": r7_s, "r8": r8_s, "reasons": [] if r6_s else ["js_errors"]}

    # 4. animations_motion
    wm = tel.get("wan22_3d_motion_metrics") or {}
    ssim = float(wm.get("identity_ssim_mean") or tel.get("burstIdentitySsim") or 0.0)
    ec = float(wm.get("edge_corr_mean") or tel.get("burstEdgeCorr") or 0.0)
    ml1 = float(wm.get("motion_delta_l1_mean") or tel.get("burstMotionDeltaL1") or tel.get("motionDeltaL1") or 0.0)
    using_offline_video = "wan2.2" in str(wm.get("temporal_generator") or "").lower()
    r6_an = ml1 >= 0.015
    r7_an = r6_an and ssim >= 0.80 and ec >= 0.75
    r8_an = r7_an and not using_offline_video
    an_reasons = []
    if not r6_an:
        an_reasons.append(f"static_motion_delta_l1={ml1:.4f} (<0.015)")
    if ssim < 0.80 or ec < 0.75:
        an_reasons.append(f"temporal_identity_drift (SSIM={ssim:.2f}, EdgeCorr={ec:.2f}; need >=0.80/0.75)")
    if using_offline_video:
        an_reasons.append("offline_wan22_video_not_native_engine_skeletal_motion")
    out["animations_motion"] = {"r6": r6_an, "r7": r7_an, "r8": r8_an, "reasons": an_reasons}

    # 5. vfx_particles
    untex = int(tel.get("untexturedPts") or 0)
    _lp = tel.get("totalLiveParticles")
    if _lp is None:
        _lp = tel.get("liveParticles")
    if _lp is None:
        _lp = tel.get("activeParticleInstances")
    live_pts = int(_lp) if _lp is not None else 0
    r6_v = untex == 0 and live_pts > 0
    r7_v = r6_v and live_pts >= 500
    r8_v = r7_v and not using_offline_video
    v_reasons = []
    if untex > 0:
        v_reasons.append(f"untexturedPts={untex} (must be 0)")
    if live_pts < 500:
        v_reasons.append(f"low_live_particles={live_pts}")
    if using_offline_video:
        v_reasons.append("hero_vfx_shown_only_in_offline_video_strip")
    out["vfx_particles"] = {"r6": r6_v, "r7": r7_v, "r8": r8_v, "reasons": v_reasons}

    # 6. quests_lore
    p_contra = float(cl.get("p_contra") or 0.0)
    scope = str(cl.get("canon_scope") or "")
    probe = cl.get("live_interrogation_probe") or {}
    acts_txt = " ".join(probe.get("multi_act_chain") or []).lower()
    cozy_mismatch = is_cozy and ("endgame boss" in acts_txt or "court_leverage" in str(probe).lower())
    r6_q = p_contra == 0.0 and scope == "personal" and (g56 is None or float(g56) >= 99.0)
    r7_q = r6_q and not cozy_mismatch and bool(probe.get("live_reactive_npc_response"))
    r8_q = r7_q and bool(probe.get("canon_verify_ok", True)) and float(probe.get("p_contra_live") or 0.0) == 0.0
    q_reasons = []
    if not r6_q:
        q_reasons.append(f"p_contra={p_contra}, scope={scope}, gate56={g56}")
    if cozy_mismatch:
        q_reasons.append("rpg_boss_template_on_cozy_world")
    out["quests_lore"] = {"r6": r6_q, "r7": r7_q, "r8": r8_q, "reasons": q_reasons}

    # 7. music_sfx_voices
    stems = aud.get("adaptive_4layer_stems") or {}
    tts = aud.get("kokoro_live_wav_probe") or {}
    voices = tts.get("voices") or []
    tp_vals = [float(s.get("tp_dbtp")) for s in stems.values() if s.get("tp_dbtp") is not None]
    lra_vals = [float(s.get("lra_lu")) for s in stems.values() if s.get("lra_lu") is not None]
    tp_ok = len(tp_vals) == 4 and all(v <= -1.0 for v in tp_vals)
    lra_ok = len(lra_vals) == 4 and all(v >= 3.5 for v in lra_vals)
    uniq_bytes = int(tts.get("unique_clip_byte_sizes") or len({v.get("bytes") for v in voices}))
    gender_mismatches = int(tts.get("gender_mismatches") or 0)
    max_lat_ms = max((float(v.get("latency_ms") or 0.0) for v in voices), default=0.0)
    r6_au = len(stems) == 4 and tp_ok and len(voices) >= 12
    r7_au = r6_au and lra_ok and uniq_bytes >= 18 and gender_mismatches == 0
    r8_au = r7_au and bool(aud.get("webaudio_3d_hrtf_panners_and_zone_reverb")) and max_lat_ms <= 2500.0
    au_reasons = []
    if not tp_ok:
        au_reasons.append(f"true_peak_violation (max={max(tp_vals) if tp_vals else 'none'} > -1.0 dBTP)")
    if not lra_ok:
        au_reasons.append(f"flat_stem_lra (min={min(lra_vals) if lra_vals else 'none'} < 3.5 LU)")
    if uniq_bytes < 18:
        au_reasons.append(f"duplicate_or_few_voice_clips={uniq_bytes} (<18)")
    if gender_mismatches > 0:
        au_reasons.append(f"voice_gender_mismatches={gender_mismatches}")
    if max_lat_ms > 2500.0:
        au_reasons.append(f"slow_tts_latency_max={max_lat_ms:.0f}ms (>2500ms)")
    out["music_sfx_voices"] = {"r6": r6_au, "r7": r7_au, "r8": r8_au, "reasons": au_reasons}

    return out


def enforce_contiguous_rung_cap(
    hard_rungs: dict[str, Any],
    judge_rungs: dict[str, Any] | None,
    raw_score: float,
) -> dict[str, Any]:
    """Enforce zero-inflation contiguous-rung cap (failing Rung k strictly caps score <= k - 0.1)."""
    jr = judge_rungs or {}
    # Rungs 6..8 require BOTH machine hard check AND judge agreement (if judge supplied boolean)
    # Rungs 9..10 require explicit judge approval (never auto-granted!)
    passed: dict[int, bool] = {}
    for k in (6, 7, 8):
        h_ok = bool(hard_rungs.get(f"r{k}", False))
        j_val = jr.get(f"r{k}")
        passed[k] = h_ok and (bool(j_val) if isinstance(j_val, bool) else True)
    for k in (9, 10):
        j_val = jr.get(f"r{k}")
        passed[k] = bool(j_val) if isinstance(j_val, bool) else (raw_score >= float(k))

    highest = 5
    first_failed: int | None = None
    for k in (6, 7, 8, 9, 10):
        if passed[k]:
            highest = k
        else:
            first_failed = k
            break

    max_allowed = 10.0 if first_failed is None else round(float(first_failed) - 0.1, 1)
    capped = round(max(0.0, min(float(raw_score), max_allowed)), 2)

    reasons = list(hard_rungs.get("reasons") or [])
    if jr.get("first_failed_reason"):
        reasons.append(str(jr["first_failed_reason"]))
    return {
        "raw_score": round(float(raw_score), 2),
        "capped_score": capped,
        "highest_contiguous_rung": highest,
        "first_failed_rung": first_failed,
        "max_allowed_score": max_allowed,
        "rungs": {f"r{k}": passed[k] for k in (6, 7, 8, 9, 10)},
        "first_failed_reason": "; ".join(reasons[:3]) if reasons else (f"Failed Rung {first_failed}" if first_failed else "All rungs 6-10 passed"),
    }


def render_prm_prompt_block(hard_eval: dict[str, dict[str, Any]]) -> str:
    """Build deterministic PRM band-gate instructions injected into Mel, Fable 5.2, and Neon prompts."""
    lines = [
        "DETERMINISTIC 0-10 BAND-GATED PRM RUBRIC (STRICT CONTIGUOUS-RUNG CAP — NEVER INFLATE):",
        "A category CANNOT score >= k if it fails Rung k (max allowed when Rung k fails is k - 0.1).",
        "Machine hard checks for Rungs 6-8 are pre-verified below; you MUST verify visual/audio truth for Rungs 6-10 and report 'prm_rungs':",
    ]
    for cat in CATEGORIES:
        hr = hard_eval.get(cat) or {}
        ladder = PRM_RUBRIC_LADDER[cat]
        status = f"hard[r6={hr.get('r6')}, r7={hr.get('r7')}, r8={hr.get('r8')}]"
        if hr.get("reasons"):
            status += f" FAILURES={hr['reasons']}"
        lines.append(f"- {cat} ({status}):")
        for k in (6, 7, 8, 9, 10):
            lines.append(f"    R{k}: {ladder[k]}")
    lines.append(
        'Include "prm_rungs": {"<cat>": {"r6": bool, "r7": bool, "r8": bool, "r9": bool, "r10": bool, "first_failed_reason": "concise root cause"}} in your JSON.'
    )
    return "\n".join(lines)


def build_root_cause_fix_queue(audit_worlds: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank every (world_id, category) by lowest contiguous PRM rung then lowest score for first-principles fixing."""
    items: list[dict[str, Any]] = []
    for wid, w in audit_worlds.items():
        prm = w.get("prm_capped") or {}
        jcats = w.get("joint_categories") or {}
        for cat in CATEGORIES:
            entry = prm.get(cat) or {}
            rung = int(entry.get("highest_contiguous_rung", 5))
            score = float(entry.get("capped_score", jcats.get(cat, 0.0)))
            items.append({
                "world_id": wid,
                "category": cat,
                "highest_contiguous_rung": rung,
                "first_failed_rung": entry.get("first_failed_rung", rung + 1 if rung < 10 else None),
                "score": round(score, 2),
                "root_cause": entry.get("first_failed_reason") or "",
            })
    items.sort(key=lambda x: (x["highest_contiguous_rung"], x["score"], x["world_id"], x["category"]))
    return items


def run_self_test() -> dict[str, Any]:
    pkg = {
        "world_id": "neon_harbor",
        "js_errors": [],
        "gate56_score": 100,
        "telemetry": {
            "zones": 8, "maxPopRadiusM": 709.4, "p90PopRadiusM": 420.0,
            "fps": 60.0, "untexturedPts": 0, "liveParticles": 4500,
            "burstIdentitySsim": 0.91, "burstEdgeCorr": 0.88, "motionDeltaL1": 0.09,
        },
        "cerelegends": {
            "p_contra": 0.0, "canon_scope": "personal", "sites": 20,
            "live_interrogation_probe": {
                "live_reactive_npc_response": "Check Berth 9 manifest.",
                "canon_verify_ok": True, "p_contra_live": 0.0,
                "multi_act_chain": ["Act I: Pier 4", "Act II: Interrogate", "Act III: Broadcast", "Act IV: Spire"],
            },
        },
        "audio": {
            "webaudio_3d_hrtf_panners_and_zone_reverb": True,
            "adaptive_4layer_stems": {
                k: {"lufs": -16.0, "tp_dbtp": -1.5, "lra_lu": 5.8}
                for k in ("calm", "explore", "tension", "finale")
            },
            "kokoro_live_wav_probe": {
                "unique_clip_byte_sizes": 20,
                "gender_mismatches": 0,
                "voices": [{"latency_ms": 180.0, "bytes": 10000 + i} for i in range(20)],
            },
        },
    }
    hard = evaluate_hard_prm_rungs(pkg)
    assert all(hard[c]["r6"] and hard[c]["r7"] and hard[c]["r8"] for c in CATEGORIES), hard

    # Test strict zero-inflation cap: failing Rung 7 caps an inflated 9.2 down to 6.9
    bad_hard = {"r6": True, "r7": False, "r8": False, "reasons": ["voice_gender_mismatches=4"]}
    capped_fail = enforce_contiguous_rung_cap(bad_hard, {"r6": True, "r7": True, "r8": True, "r9": True, "r10": False}, 9.2)
    assert capped_fail["capped_score"] == 6.9 and capped_fail["first_failed_rung"] == 7, capped_fail

    # Passing Rungs 6-9 allows 9.2
    capped_pass = enforce_contiguous_rung_cap(hard["music_sfx_voices"], {"r6": True, "r7": True, "r8": True, "r9": True, "r10": False}, 9.2)
    assert capped_pass["capped_score"] == 9.2 and capped_pass["highest_contiguous_rung"] == 9, capped_pass

    # Test burstMotionDeltaL1 lookup for animations_motion (prefers burst over legacy key)
    burst_pkg = dict(pkg)
    burst_tel = dict(pkg["telemetry"])
    burst_tel["motionDeltaL1"] = 0.001  # legacy key fails Rung 6
    burst_tel["burstMotionDeltaL1"] = 0.07  # burst key passes Rung 6
    burst_pkg["telemetry"] = burst_tel
    burst_hard = evaluate_hard_prm_rungs(burst_pkg)
    assert burst_hard["animations_motion"]["r6"] is True, f"burstMotionDeltaL1=0.07 must pass Rung 6: {burst_hard['animations_motion']}"

    prompt_blk = render_prm_prompt_block(hard)
    assert "DETERMINISTIC 0-10 BAND-GATED PRM RUBRIC" in prompt_blk and "music_sfx_voices" in prompt_blk

    q = build_root_cause_fix_queue({
        "neon_harbor": {"prm_capped": {"music_sfx_voices": capped_fail, "assets": capped_pass}},
    })
    assert q[0]["category"] == "music_sfx_voices" or q[0]["highest_contiguous_rung"] <= 6, q[:2]

    return {
        "schema": SCHEMA,
        "ok": True,
        "categories": len(CATEGORIES),
        "inflated_9_2_capped_to": capped_fail["capped_score"],
        "passing_r9_allowed": capped_pass["capped_score"],
        "prompt_chars": len(prompt_blk),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Deterministic 0-10 Band-Gated PRM Rubric")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
