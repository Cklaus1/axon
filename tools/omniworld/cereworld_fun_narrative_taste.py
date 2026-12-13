#!/usr/bin/env python3
"""CereWorld Gameplay 'Fun, Pacing & Retention' + Narrative & Vocal-Emotion Taste Probes.

Implements two non-pixel AAA Taste pillars:
  1. Gameplay Fun, Pacing & Retention (`evaluate_gameplay_fun_pacing`):
     Measures behavioral flow curves from live/playtest telemetry (`browser_sessions.jsonl`):
     dead-time % (>12s idle gaps), actions-per-minute cadence, spatial zone heatmap,
     ignored zones (<5% visits), and quit-spike events before short (<45s) exits.
  2. Narrative, Dialogue & Vocal-Emotion Taste (`evaluate_dialogue_vocal_emotion`):
     Scores character writing craft (conciseness, cliché resistance, sensory verb energy,
     persona mood fit) AND optionally verifies spoken TTS delivery against our grafted
     `wav2vec2-emotion-msp-dim` Valence/Arousal/Dominance endpoint
     (`POST /v1/cereworld/sensory-bus/emotion`).

Strictly CPU / GPU-0 safe; hard-refuses GPU-1 tokens and frozen baselines.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

SCHEMA = "cereworld.fun_narrative_taste.v1"

DEFAULT_SESSIONS_JSONL = Path("/var/lib/axon-forge/telemetry/browser_sessions.jsonl")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

EXCITING_EVENT_KEYWORDS: tuple[str, ...] = (
    "attack", "slash", "spell", "cast", "combat", "boss", "drive", "boost",
    "drift", "trade", "buy", "sell", "vote", "quest", "pickup", "loot",
    "build", "spawn", "portal", "edit", "minigame", "voice_feedback", "chat",
)

GENERIC_AI_CLICHES: tuple[str, ...] = (
    "as an ai",
    "how may i assist",
    "delve into",
    "rich tapestry",
    "testament to",
    "certainly! here",
    "i'd be happy to help",
    "embark on a journey",
)

MOOD_LEXICONS: dict[str, tuple[str, ...]] = {
    "warm": ("welcome", "light", "hearth", "friend", "peace", "sanctum", "guide", "starlight", "grace", "home", "blessing"),
    "mystical": ("aether", "astral", "stars", "veil", "echo", "whisper", "crystal", "destiny", "ancient", "moon", "omen"),
    "menacing": ("ash", "kneel", "burn", "shatter", "wrath", "obsidian", "doom", "prey", "blood", "crush", "void", "fury"),
    "playful": ("bet", "laugh", "spark", "trick", "gold", "dance", "spin", "cheer", "tavern", "lucky", "song"),
    "urgent": ("now", "hurry", "brace", "incoming", "breach", "shield", "strike", "run", "watch", "fast", "warning"),
}

MOOD_VAD_TARGETS: dict[str, dict[str, tuple[float, float]]] = {
    "warm": {"valence": (0.48, 1.0), "arousal": (0.20, 0.72)},
    "mystical": {"valence": (0.35, 0.85), "arousal": (0.20, 0.65)},
    "menacing": {"dominance": (0.55, 1.0), "arousal": (0.50, 1.0)},
    "playful": {"valence": (0.52, 1.0), "arousal": (0.45, 0.95)},
    "urgent": {"arousal": (0.58, 1.0), "dominance": (0.45, 1.0)},
}


class FunNarrativePolicyError(PermissionError):
    """Raised on GPU-1 token or frozen-baseline policy violation."""


def assert_safe_target(target: Any, ctx: str = "target") -> str:
    text = str(target or "")
    low = text.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise FunNarrativePolicyError(f"Denied GPU-1 token {tok!r} in {ctx}: {text!r}")
    if Path(text).name in FROZEN_BASELINES:
        raise FunNarrativePolicyError(f"Denied frozen baseline {text!r}")
    return text


def _extract_ts_s(ev: dict[str, Any], idx: int) -> float:
    for k in ("ts", "timestamp", "t"):
        if k in ev:
            try:
                v = float(ev[k])
                return v / 1000.0 if v > 1e11 else v
            except Exception:
                pass
    for k in ("ts_ms", "t_ms"):
        if k in ev:
            try:
                return float(ev[k]) / 1000.0
            except Exception:
                pass
    return float(idx) * 2.0


def _infer_zone(ev: dict[str, Any]) -> str:
    data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
    z = str(ev.get("zone") or data.get("zone") or "").strip().lower()
    if z:
        return z
    url = str(ev.get("url") or data.get("url") or "").lower()
    if "taste_arena" in url:
        return "taste_arena"
    if "sunset_speedway" in url:
        return "sunset_speedway"
    if "zen_sanctuary" in url:
        return "zen_sanctuary"
    x = data.get("x", ev.get("x"))
    zp = data.get("z", ev.get("z"))
    if isinstance(x, (int, float)) and isinstance(zp, (int, float)):
        if x > 14 and zp < -8:
            return "obsidian_arena"
        if x > 10 and zp > 6:
            return "observatory"
        if x < -8 and zp < -6:
            return "bazaar"
    return "sanctum"


def _is_exciting(ev: dict[str, Any]) -> bool:
    blob = f"{ev.get('kind', '')} {ev.get('action', '')} {ev.get('type', '')} {json.dumps(ev.get('data') or {})[:160]}".lower()
    return any(k in blob for k in EXCITING_EVENT_KEYWORDS)


# ---------------------------------------------------------------------------
# 1. Gameplay 'Fun, Pacing & Retention' Behavioral Telemetry Probe
# ---------------------------------------------------------------------------

def evaluate_gameplay_fun_pacing(
    *,
    events: Optional[list[dict[str, Any]]] = None,
    sessions_jsonl: Path = DEFAULT_SESSIONS_JSONL,
    max_lines: int = 4000,
) -> dict[str, Any]:
    """Compute dead-time %, action cadence, spatial zone heatmap, ignored zones & quit-spike moments."""
    assert_safe_target(sessions_jsonl, "sessions_jsonl")
    rows: list[dict[str, Any]] = []
    if events is not None:
        rows = [e for e in events if isinstance(e, dict)]
    elif Path(sessions_jsonl).is_file():
        with Path(sessions_jsonl).open("r", encoding="utf-8", errors="ignore") as fh:
            lines = fh.readlines()[-max(1, int(max_lines)) :]
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue

    if not rows:
        return {
            "ok": True,
            "schema": SCHEMA,
            "events_analyzed": 0,
            "sessions_analyzed": 0,
            "flow_pacing_10": 7.0,
            "dead_time_pct": 0.0,
            "actions_per_minute": 0.0,
            "zone_spatial_heatmap": {},
            "ignored_zones": [],
            "quit_spike_events": [],
            "defects": ["No gameplay telemetry events available yet"],
            "fixes": ["Stream live gameplay/agent events to browser_sessions.jsonl"],
        }

    by_sess: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    zone_counts: Counter[str] = Counter()
    for idx, ev in enumerate(rows):
        sid = str(ev.get("session_id") or ev.get("sid") or (ev.get("data") or {}).get("session_id") or "default")
        ts = _extract_ts_s(ev, idx)
        by_sess[sid].append((ts, ev))
        zone_counts[_infer_zone(ev)] += 1

    total_duration_s = 0.0
    dead_duration_s = 0.0
    exciting_count = 0
    quit_counter: Counter[str] = Counter()
    short_sessions = 0

    for sid, evs in by_sess.items():
        evs.sort(key=lambda t: t[0])
        if len(evs) == 1:
            if _is_exciting(evs[0][1]):
                exciting_count += 1
            short_sessions += 1
            quit_counter[f"{_infer_zone(evs[0][1])}:{evs[0][1].get('kind', 'unknown')}"] += 1
            continue
        s_dur = max(1.0, min(3600.0, evs[-1][0] - evs[0][0]))
        total_duration_s += s_dur
        last_exc_t = evs[0][0]
        for t_s, ev in evs:
            gap = max(0.0, min(180.0, t_s - last_exc_t))
            if _is_exciting(ev):
                exciting_count += 1
                if gap > 12.0:
                    dead_duration_s += (gap - 12.0)
                last_exc_t = t_s
        tail_gap = max(0.0, min(180.0, evs[-1][0] - last_exc_t))
        if tail_gap > 12.0:
            dead_duration_s += (tail_gap - 12.0)
        if s_dur < 45.0:
            short_sessions += 1
            last_ev = evs[-1][1]
            quit_counter[f"{_infer_zone(last_ev)}:{last_ev.get('kind', 'unknown')}"] += 1

    dead_time_pct = round(100.0 * min(1.0, dead_duration_s / max(1.0, total_duration_s)), 1)
    apm = round(exciting_count / max(1.0 / 60.0, total_duration_s / 60.0), 1)
    total_visits = max(1, sum(zone_counts.values()))
    heatmap = {
        z: {"visits": c, "share_pct": round(100.0 * c / total_visits, 1)}
        for z, c in zone_counts.most_common()
    }
    ignored_zones = [z for z, info in heatmap.items() if len(heatmap) >= 3 and info["share_pct"] < 5.0]
    quit_spikes = [{"event": k, "count": v} for k, v in quit_counter.most_common(5)]

    defects: list[str] = []
    fixes: list[str] = []
    score = 9.0
    if dead_time_pct > 35.0:
        score -= min(3.5, (dead_time_pct - 35.0) * 0.08)
        defects.append(f"High gameplay dead-time ({dead_time_pct:.1f}% > 35% between exciting interactions)")
        fixes.append("Tighten spatial spacing of quests, interactive loot chests, and ambient encounters so excitement hits every <=10s.")
    if apm < 4.0 and total_duration_s >= 30.0:
        score -= 1.6
        defects.append(f"Low interaction cadence ({apm:.1f} exciting actions/min < 4.0)")
        fixes.append("Add responsive dodge/parry prompts, combo feedback, and environmental triggers along traversal routes.")
    if ignored_zones:
        score -= min(1.5, 0.5 * len(ignored_zones))
        defects.append(f"Ignored world zones (<5% player share): {', '.join(ignored_zones[:4])}")
        fixes.append(f"Place leading sightlines, quest beacons, or exclusive rewards inside {', '.join(ignored_zones[:3])} to pull player flow.")
    short_ratio = short_sessions / max(1, len(by_sess))
    if len(by_sess) >= 4 and short_ratio > 0.5:
        score -= 1.4
        top_q = quit_spikes[0]["event"] if quit_spikes else "unknown"
        defects.append(f"Early quit-spike ({int(short_ratio * 100)}% sessions <45s, top exit: {top_q})")
        fixes.append(f"Improve first-30-second FTUE hook right around '{top_q}' with clear diegetic direction and an instant reward.")

    return {
        "ok": True,
        "schema": SCHEMA,
        "events_analyzed": len(rows),
        "sessions_analyzed": len(by_sess),
        "total_duration_s": round(total_duration_s, 1),
        "dead_time_pct": dead_time_pct,
        "actions_per_minute": apm,
        "zone_spatial_heatmap": heatmap,
        "ignored_zones": ignored_zones,
        "quit_spike_events": quit_spikes,
        "flow_pacing_10": round(max(1.0, min(10.0, score)), 2),
        "defects": defects,
        "fixes": fixes,
    }


# ---------------------------------------------------------------------------
# 2. Narrative, Dialogue & Vocal-Emotion Taste (Grafted wav2vec2-emotion)
# ---------------------------------------------------------------------------

def evaluate_dialogue_vocal_emotion(
    *,
    character_name: str,
    line_text: str,
    expected_mood: str = "warm",
    audio_path_or_b64: Optional[str] = None,
    router_url: str = "http://127.0.0.1:18496",
    call_remote: bool = False,
    mock_vad: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Audit RPG dialogue craft + grafted wav2vec2-emotion vocal-prosody alignment."""
    assert_safe_target(router_url, "router_url")
    if audio_path_or_b64 and not str(audio_path_or_b64).startswith("data:"):
        assert_safe_target(audio_path_or_b64, "audio_path")

    txt = str(line_text or "").strip()
    low = txt.lower()
    mood = str(expected_mood or "warm").strip().lower()
    words = re.findall(r"[A-Za-z0-9']+", txt)
    n_words = len(words)

    writing = 8.6
    defects: list[str] = []
    fixes: list[str] = []

    if n_words < 3:
        writing -= 3.0
        defects.append(f"Dialogue line too sparse ({n_words} words) for character voice")
        fixes.append("Give the NPC a distinctive 8-24 word beat with clear world grounding.")
    elif n_words > 28:
        writing -= min(2.4, (n_words - 28) * 0.12)
        defects.append(f"Subtitle bloat ({n_words} words > 28-word game-dialogue pacing cap)")
        fixes.append("Trim dialogue to <=24 punchy words per beat so subtitles read cleanly during live gameplay.")

    cliches_hit = [c for c in GENERIC_AI_CLICHES if c in low]
    if cliches_hit:
        writing -= 3.2
        defects.append(f"Generic AI prose cliché detected: {', '.join(cliches_hit)}")
        fixes.append("Rewrite in concrete in-world character voice; ban generic assistant phrasing.")

    lex = MOOD_LEXICONS.get(mood, ())
    lex_hits = sum(1 for kw in lex if kw in low)
    if lex_hits >= 1:
        writing += min(1.0, 0.45 * lex_hits)
    elif lex:
        writing -= 0.8
        defects.append(f"Weak '{mood}' emotional/tonal coloring for {character_name}")
        fixes.append(f"Infuse sharper '{mood}' imagery and character cadence appropriate to {character_name}.")

    writing_10 = round(max(1.0, min(10.0, writing)), 2)

    # Grafted wav2vec2-emotion-msp-dim Valence/Arousal/Dominance prosody check
    vad: Optional[dict[str, float]] = None
    if isinstance(mock_vad, dict):
        vad = {k: float(v) for k, v in mock_vad.items()}
    elif call_remote and audio_path_or_b64:
        s_aud = str(audio_path_or_b64)
        payload = {"slot": "emotion"}
        if s_aud.startswith("/v1/") or s_aud.startswith("http"):
            payload["url"] = s_aud
        elif Path(s_aud).is_file():
            payload["path"] = str(Path(s_aud).resolve())
        else:
            payload = {}
        if payload:
            try:
                req = urllib.request.Request(
                    f"{router_url.rstrip('/')}/v1/cereworld/sensory-bus/emotion",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as r:
                    eres = json.loads(r.read().decode("utf-8"))
                raw_vad = eres.get("emotion") or eres.get("vad") or eres.get("dimensions") or eres
                if isinstance(raw_vad, dict) and any(k in raw_vad for k in ("valence", "arousal", "dominance")):
                    vad = {
                        "valence": round(float(raw_vad.get("valence", 0.5)), 3),
                        "arousal": round(float(raw_vad.get("arousal", 0.5)), 3),
                        "dominance": round(float(raw_vad.get("dominance", 0.5)), 3),
                    }
            except Exception:
                vad = None

    vocal_10: Optional[float] = None
    if vad is not None:
        v_score = 9.2
        targets = MOOD_VAD_TARGETS.get(mood, {})
        for dim, (lo, hi) in targets.items():
            val = float(vad.get(dim, 0.5))
            if val < lo:
                gap = lo - val
                v_score -= min(4.5, gap * 9.0)
                defects.append(f"Vocal-emotion mismatch on {character_name}: {dim}={val:.2f} below '{mood}' floor ({lo:.2f})")
                fixes.append(f"Adjust TTS voice style/speed/pitch for {character_name} to raise spoken {dim} >= {lo:.2f}.")
            elif val > hi:
                gap = val - hi
                v_score -= min(4.0, gap * 8.0)
                defects.append(f"Vocal-emotion mismatch on {character_name}: {dim}={val:.2f} above '{mood}' ceiling ({hi:.2f})")
                fixes.append(f"Soften vocal intensity for {character_name} to keep {dim} <= {hi:.2f}.")
        vocal_10 = round(max(1.0, min(10.0, v_score)), 2)

    combined = round(0.55 * writing_10 + 0.45 * vocal_10, 2) if vocal_10 is not None else writing_10
    return {
        "ok": True,
        "schema": SCHEMA,
        "character_name": character_name,
        "expected_mood": mood,
        "word_count": n_words,
        "writing_craft_10": writing_10,
        "vocal_emotion_match_10": vocal_10,
        "narrative_taste_10": combined,
        "vad_readings": vad,
        "defects": defects,
        "fixes": fixes,
    }


# ---------------------------------------------------------------------------
# 3. 5-Minute "Play Fatigue & Flow" Taste (Longitudinal Beyond 4s Clips)
# ---------------------------------------------------------------------------

def run_play_fatigue_audit(
    *,
    events: Optional[list[dict[str, Any]]] = None,
    sessions_jsonl: Path = DEFAULT_SESSIONS_JSONL,
    window_s: float = 300.0,
) -> dict[str, Any]:
    """Audit multi-minute play fatigue: combat/action Shannon entropy, BGM loop stretch fatigue & cadence decay."""
    assert_safe_target(sessions_jsonl, "sessions_jsonl")
    rows: list[dict[str, Any]] = []
    if events is not None:
        rows = [e for e in events if isinstance(e, dict)]
    elif Path(sessions_jsonl).is_file():
        with Path(sessions_jsonl).open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh.readlines()[-5000:]:
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except Exception:
                    continue

    if not rows:
        return {"ok": True, "schema": SCHEMA, "events_analyzed": 0, "play_fatigue_10": 7.0, "defects": [], "fixes": []}

    timed = sorted([(_extract_ts_s(ev, i), ev) for i, ev in enumerate(rows)], key=lambda t: t[0])
    t_end = timed[-1][0]
    t_start = max(timed[0][0], t_end - max(30.0, float(window_s)))
    win_evs = [(ts, ev) for ts, ev in timed if ts >= t_start] or timed[-min(200, len(timed)):]

    # 1. Shannon entropy across action kinds (detects repetitive single-button spam vs varied combat/exploration)
    kind_counts: Counter[str] = Counter(str(ev.get("kind") or ev.get("action") or "other").lower() for _, ev in win_evs)
    tot = max(1, sum(kind_counts.values()))
    entropy_bits = -sum((c / tot) * math.log2(c / tot) for c in kind_counts.values() if c > 0)
    max_ent = math.log2(max(2, len(kind_counts)))
    variety_ratio = round(entropy_bits / max(0.01, max_ent), 3)

    # 2. Longest uninterrupted single-zone stretch (proxy for static BGM loop fatigue >90s)
    max_zone_stretch_s = 0.0
    cur_z = _infer_zone(win_evs[0][1])
    cur_z_t0 = win_evs[0][0]
    for ts, ev in win_evs:
        z = _infer_zone(ev)
        if z != cur_z:
            max_zone_stretch_s = max(max_zone_stretch_s, ts - cur_z_t0)
            cur_z = z
            cur_z_t0 = ts
    max_zone_stretch_s = round(max(max_zone_stretch_s, win_evs[-1][0] - cur_z_t0), 1)

    # 3. Early-half vs Late-half exciting cadence decay (minute 0-2.5 vs minute 2.5-5)
    t_mid = 0.5 * (win_evs[0][0] + win_evs[-1][0])
    early_exc = sum(1 for ts, ev in win_evs if ts <= t_mid and _is_exciting(ev))
    late_exc = sum(1 for ts, ev in win_evs if ts > t_mid and _is_exciting(ev))
    cadence_retention = round(late_exc / max(1, early_exc), 3) if early_exc > 0 else 1.0

    score = 9.0
    defects: list[str] = []
    fixes: list[str] = []
    if entropy_bits < 1.1:
        score -= 2.2
        defects.append(f"Repetitive gameplay action loop (action_entropy={entropy_bits:.2f} bits < 1.1)")
        fixes.append("Diversify encounter rhythms with dodge/parry prompts, interactive props, and mid-fight phase shifts.")
    if max_zone_stretch_s > 90.0:
        score -= min(2.0, (max_zone_stretch_s - 90.0) / 90.0)
        defects.append(f"Static BGM loop fatigue risk ({max_zone_stretch_s:.0f}s continuous stretch in '{cur_z}')")
        fixes.append("Add horizontal BGM variation blocks (A/B/C sections) and vertical combat/explore stems to prevent 3-min loop fatigue.")
    if early_exc >= 3 and cadence_retention < 0.55:
        score -= 1.8
        defects.append(f"Late-session engagement drop-off (cadence_retention={cadence_retention:.2f} < 0.55)")
        fixes.append("Trigger escalating mini-events, dynamic rivals, or fresh loot chest spawns at minute 2-4.")

    return {
        "ok": True,
        "schema": SCHEMA,
        "events_analyzed": len(win_evs),
        "window_span_s": round(max(1.0, win_evs[-1][0] - win_evs[0][0]), 1),
        "action_entropy_bits": round(entropy_bits, 3),
        "variety_ratio": variety_ratio,
        "max_zone_stretch_s": max_zone_stretch_s,
        "early_exciting": early_exc,
        "late_exciting": late_exc,
        "cadence_retention": cadence_retention,
        "play_fatigue_10": round(max(1.0, min(10.0, score)), 2),
        "defects": defects,
        "fixes": fixes,
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/cere-t4/sess.jsonl", "trainbench_track_b_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except FunNarrativePolicyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Gameplay Fun/Pacing probe distinguishes energetic session from boring dead-time session
    fun_events = [
        {"session_id": "s1", "ts": 0, "kind": "quest", "zone": "sanctum"},
        {"session_id": "s1", "ts": 5, "kind": "attack", "zone": "obsidian_arena"},
        {"session_id": "s1", "ts": 11, "kind": "spell", "zone": "obsidian_arena"},
        {"session_id": "s1", "ts": 18, "kind": "loot", "zone": "bazaar"},
        {"session_id": "s1", "ts": 25, "kind": "trade", "zone": "bazaar"},
        {"session_id": "s1", "ts": 52, "kind": "portal", "zone": "zen_sanctuary"},
    ]
    boring_events = [
        {"session_id": "s2", "ts": 0, "kind": "idle", "zone": "sanctum"},
        {"session_id": "s2", "ts": 45, "kind": "idle", "zone": "sanctum"},
        {"session_id": "s2", "ts": 95, "kind": "idle", "zone": "sanctum"},
    ]
    r_fun = evaluate_gameplay_fun_pacing(events=fun_events)
    r_bore = evaluate_gameplay_fun_pacing(events=boring_events)
    checks["fun_pacing_probe_ok"] = (
        bool(r_fun["ok"]) and r_fun["flow_pacing_10"] > r_bore["flow_pacing_10"] + 2.0
        and r_bore["dead_time_pct"] > 50.0 and bool(r_bore["defects"])
    )
    if not checks["fun_pacing_probe_ok"]:
        wrong_acc += 1

    # 3. Narrative & Vocal-Emotion probe distinguishes authentic voice + matching VAD from cliché + mismatched VAD
    good_d = evaluate_dialogue_vocal_emotion(
        character_name="Boss Korrath",
        line_text="Kneel before the obsidian void, mortal—your blade will shatter into ash!",
        expected_mood="menacing",
        mock_vad={"valence": 0.25, "arousal": 0.78, "dominance": 0.84},
    )
    bad_d = evaluate_dialogue_vocal_emotion(
        character_name="Boss Korrath",
        line_text="As an AI, I'd be happy to help you delve into this rich tapestry of combat mechanics today.",
        expected_mood="menacing",
        mock_vad={"valence": 0.72, "arousal": 0.22, "dominance": 0.25},
    )
    checks["narrative_and_vocal_emotion_ok"] = (
        good_d["narrative_taste_10"] >= 8.5
        and bad_d["narrative_taste_10"] <= 5.5
        and len(bad_d["defects"]) >= 2
    )
    if not checks["narrative_and_vocal_emotion_ok"]:
        wrong_acc += 1

    # 4. 5-Minute Play Fatigue probe distinguishes varied energetic flow from monotonous decaying loop
    varied_evs = [
        {"ts": i * 8, "kind": ("attack", "spell", "dodge", "loot", "portal", "trade")[i % 6], "zone": ("sanctum", "arena", "bazaar")[i % 3]}
        for i in range(24)
    ]
    fatigued_evs = (
        [{"ts": i * 5, "kind": "attack", "zone": "sanctum"} for i in range(6)]
        + [{"ts": 120 + i * 25, "kind": "idle", "zone": "sanctum"} for i in range(6)]
    )
    f_good = run_play_fatigue_audit(events=varied_evs)
    f_bad = run_play_fatigue_audit(events=fatigued_evs)
    checks["play_fatigue_5min_ok"] = (
        f_good["play_fatigue_10"] > f_bad["play_fatigue_10"] + 2.0
        and f_good["action_entropy_bits"] > f_bad["action_entropy_bits"]
        and bool(f_bad["defects"])
    )
    if not checks["play_fatigue_5min_ok"]:
        wrong_acc += 1

    return {
        "schema": f"{SCHEMA}.selftest",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Gameplay Fun/Pacing & Narrative Vocal-Emotion Taste")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit-fun", action="store_true")
    ap.add_argument("--audit-fatigue", action="store_true")
    ap.add_argument("--audit-dialogue", action="store_true")
    ap.add_argument("--character", default="Aurelia")
    ap.add_argument("--line", default="Welcome home, traveler—may the starlight of the Sanctum guide your blade.")
    ap.add_argument("--mood", default="warm")
    ap.add_argument("--audio", default=None)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.audit_fun:
        print(json.dumps(evaluate_gameplay_fun_pacing(), indent=2))
        return 0
    if args.audit_fatigue:
        print(json.dumps(run_play_fatigue_audit(), indent=2))
        return 0
    if args.audit_dialogue:
        print(json.dumps(evaluate_dialogue_vocal_emotion(
            character_name=args.character, line_text=args.line, expected_mood=args.mood,
            audio_path_or_b64=args.audio, call_remote=bool(args.audio),
        ), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
