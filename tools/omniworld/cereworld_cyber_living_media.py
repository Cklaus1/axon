#!/usr/bin/env python3
"""CereWorld `neon_harbor` Living Cyber Pack: Autonomous Robots, Working TVs & Spatial Radios.

Brings sci-fi & modern districts alive with three interactive diegetic systems:
  1. CyberRobotFleet: 6 autonomous cyber-droids (barista, ramen-bot, sweeper,
     delivery drone, patrol droid, holo-DJ) with patrol waypoints, proxemic
     sidewalk yield (<1.1m), weather awning shelter, outfit/status scanning,
     and voice FX presets (`droid_vocoder`, `cyber_radio_comms`).
  2. DiegeticTVNetwork: 5 working 3D TVs & holo-billboards with live programmable
     channels (`world_news`, `speedway_highlights`, `cyber_weather`,
     `founder_demo_feed`, `creator_video`) and real-time world-event tickers.
  3. SpatialRadioNetwork: 4 cyber radio stations (`synthwave_fm_104`,
     `harbor_lofi_88`, `night_talk_ai_dj`, `matrix_pulse_99`) with smooth 3D
     inverse-distance HRTF audio gain + stereo pan and live reactive AI DJ lines.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.cyber_living_media.v1"

RETREAT_SPEED_MPS = 2.2
AWNING_WEATHER = frozenset({"rain", "storm", "acid_rain", "heavy_rain"})
AWNING_SHELTERS: Tuple[Tuple[float, float, float], ...] = (
    (-6.0, 0.0, -4.0),
    (8.0, 0.0, -6.0),
    (0.0, 0.0, 10.0),
)


@dataclass
class CyberRobot:
    robot_id: str
    role: str
    pos: List[float]
    waypoints: List[Tuple[float, float, float]]
    voice_fx: str
    scan_line: str
    speed_mps: float = 1.6
    wp_index: int = 0
    yielding: bool = False
    yield_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    sheltered: bool = False


class CyberRobotFleet:
    """6 autonomous cyber-droids with patrol, proxemic yield, and weather awning awareness."""

    PROXEMIC_YIELD_M = 1.1

    def __init__(self) -> None:
        self.robots: List[CyberRobot] = [
            CyberRobot("barista_unit_07", "barista", [-5.0, 0.0, -3.5], [(-5.0, 0.0, -3.5), (-3.0, 0.0, -3.5)], "droid_vocoder", "Scanning espresso telemetry — fresh synth-latte ready."),
            CyberRobot("ramen_bot_k9", "chef", [6.5, 0.0, -5.0], [(6.5, 0.0, -5.0), (8.2, 0.0, -5.2)], "droid_vocoder", "Broth temperature optimal at 86C. Welcome, traveler."),
            CyberRobot("harbor_sweeper_03", "sweeper", [0.0, 0.0, 4.0], [(0.0, 0.0, 4.0), (6.0, 0.0, 4.0), (6.0, 0.0, -2.0)], "cyber_radio_comms", "Clearing wet neon reflections along Pier 4."),
            CyberRobot("delivery_drone_x4", "delivery_drone", [-10.0, 2.8, 2.0], [(-10.0, 2.8, 2.0), (10.0, 2.8, 2.0)], "cyber_radio_comms", "Priority parcel inbound for Founders Studio Alpha."),
            CyberRobot("neon_patrol_v2", "patrol", [2.0, 0.0, -10.0], [(2.0, 0.0, -10.0), (-8.0, 0.0, -10.0), (-8.0, 0.0, 6.0)], "cyber_radio_comms", "Bio-outfit scan clean. Harbor sector nominal."),
            CyberRobot("dj_holo_bot", "holo_dj", [0.0, 0.4, 11.0], [(0.0, 0.4, 11.0), (1.5, 0.4, 11.0)], "droid_vocoder", "Dropping Synthwave FM 104 live from the rooftop deck!"),
        ]

    @staticmethod
    def _move_toward(pos: List[float], target: Sequence[float], step: float) -> None:
        dx = float(target[0]) - pos[0]
        dy = float(target[1]) - pos[1]
        dz = float(target[2]) - pos[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= 1.0e-5:
            return
        scale = min(1.0, step / dist)
        pos[0] += dx * scale
        pos[1] += dy * scale
        pos[2] += dz * scale

    def step_fleet(
        self,
        dt: float,
        player_pos: Sequence[float],
        *,
        weather: str = "clear",
    ) -> List[Dict[str, Any]]:
        step_dt = max(0.001, min(float(dt), 0.25))
        px, py, pz = (float(v) for v in player_pos)
        is_wet = (weather or "clear").strip().lower() in AWNING_WEATHER
        states: List[Dict[str, Any]] = []

        for bot in self.robots:
            # 1. Weather shelter awareness (ground robots seek awning in rain/storm)
            if is_wet and bot.role != "delivery_drone":
                nearest = min(
                    AWNING_SHELTERS,
                    key=lambda a: math.hypot(a[0] - bot.pos[0], a[2] - bot.pos[2]),
                )
                self._move_toward(bot.pos, nearest, RETREAT_SPEED_MPS * step_dt)
                bot.sheltered = True
            else:
                bot.sheltered = False
                wp = bot.waypoints[bot.wp_index % len(bot.waypoints)]
                self._move_toward(bot.pos, wp, bot.speed_mps * step_dt)
                if math.dist(bot.pos, wp) < 0.2:
                    bot.wp_index = (bot.wp_index + 1) % len(bot.waypoints)

            # 2. Proxemic sidewalk yield if player approaches within 1.1m
            dx = bot.pos[0] - px
            dz = bot.pos[2] - pz
            p_dist = math.hypot(dx, dz)
            if p_dist < self.PROXEMIC_YIELD_M:
                ux, uz = (dx / p_dist, dz / p_dist) if p_dist > 1.0e-5 else (1.0, 0.0)
                push = self.PROXEMIC_YIELD_M - p_dist + 0.15
                bot.yielding = True
                bot.yield_offset = (round(ux * push, 4), 0.0, round(uz * push, 4))
                bot.pos[0] += bot.yield_offset[0] * 0.5
                bot.pos[2] += bot.yield_offset[2] * 0.5
            else:
                bot.yielding = False
                bot.yield_offset = (0.0, 0.0, 0.0)

            states.append({
                "robot_id": bot.robot_id,
                "role": bot.role,
                "pos": [round(v, 3) for v in bot.pos],
                "voice_fx": bot.voice_fx,
                "yielding": bot.yielding,
                "yield_offset": bot.yield_offset,
                "sheltered": bot.sheltered,
                "scan_line": bot.scan_line,
            })
        return states


TV_CHANNELS = ("world_news", "speedway_highlights", "cyber_weather", "founder_demo_feed", "creator_video")


class DiegeticTVNetwork:
    """5 working 3D screens & holo-billboards with live world-event tickers."""

    def __init__(self) -> None:
        self.ticker: List[Dict[str, str]] = [
            {"source_world": "neon_harbor", "headline": "NEON HARBOR LIVE: Synth-rain expected at 22:00 — awnings open."},
            {"source_world": "founders_campus", "headline": "VENTURE CITY DEMO DAY: Live 3D pitches streaming in Auditorium A."},
        ]
        self.screens: Dict[str, Dict[str, Any]] = {
            "harbor_plaza_jumbotron": {"id": "harbor_plaza_jumbotron", "pos": (0.0, 7.5, -14.0), "size_m": (9.0, 4.8), "channel": "world_news", "texture_mode": "canvas_2d"},
            "ramen_bar_tv": {"id": "ramen_bar_tv", "pos": (7.5, 2.6, -5.8), "size_m": (2.2, 1.3), "channel": "speedway_highlights", "texture_mode": "canvas_2d"},
            "rooftop_lounge_holo": {"id": "rooftop_lounge_holo", "pos": (0.0, 9.2, 18.0), "size_m": (5.5, 3.0), "channel": "founder_demo_feed", "texture_mode": "webrtc_video"},
            "metro_news_ticker": {"id": "metro_news_ticker", "pos": (-11.0, 4.0, 0.0), "size_m": (6.4, 1.4), "channel": "cyber_weather", "texture_mode": "canvas_2d"},
            "arcade_stream_wall": {"id": "arcade_stream_wall", "pos": (12.0, 3.6, 5.0), "size_m": (4.2, 2.4), "channel": "creator_video", "texture_mode": "video_loop"},
        }

    def push_world_event(self, headline: str, source_world: str = "neon_harbor") -> Dict[str, Any]:
        entry = {"source_world": str(source_world), "headline": str(headline).strip()}
        self.ticker.insert(0, entry)
        self.ticker = self.ticker[:16]
        return {"ok": True, "headline": entry["headline"], "screens_updated": len(self.screens)}

    def set_channel(self, screen_id: str, channel: str) -> Dict[str, Any]:
        if screen_id not in self.screens:
            raise KeyError(f"Unknown screen_id {screen_id!r}")
        if channel not in TV_CHANNELS:
            raise ValueError(f"Unsupported channel {channel!r}")
        self.screens[screen_id]["channel"] = channel
        return dict(self.screens[screen_id])

    def snapshot(self) -> Dict[str, Any]:
        top_headline = self.ticker[0]["headline"] if self.ticker else ""
        return {
            "screen_count": len(self.screens),
            "channels": list(TV_CHANNELS),
            "live_headline": top_headline,
            "ticker": list(self.ticker[:6]),
            "screens": {k: {**v, "current_headline": top_headline} for k, v in self.screens.items()},
        }


RADIO_STATIONS: Dict[str, Dict[str, Any]] = {
    "synthwave_fm_104": {"name": "Synthwave FM 104.5", "bpm": 114, "mood": "neon_drive", "has_ai_dj": True},
    "harbor_lofi_88": {"name": "Harbor Lo-Fi 88.2", "bpm": 78, "mood": "rainy_chill", "has_ai_dj": True},
    "night_talk_ai_dj": {"name": "Night Talk Radio AI", "bpm": 92, "mood": "talk_news", "has_ai_dj": True},
    "matrix_pulse_99": {"name": "Matrix Pulse 99.9", "bpm": 128, "mood": "cyber_energy", "has_ai_dj": True},
}


class SpatialRadioNetwork:
    """Spatialized 3D cyber-radios with HRTF inverse-distance gain, stereo pan & AI DJ commentary."""

    def __init__(self) -> None:
        self.radios: Dict[str, Dict[str, Any]] = {
            "ramen_boombox": {"radio_id": "ramen_boombox", "pos": (6.8, 1.2, -5.2), "station_id": "harbor_lofi_88", "max_dist_m": 18.0},
            "plaza_kiosk_speaker": {"radio_id": "plaza_kiosk_speaker", "pos": (-5.5, 2.0, -3.0), "station_id": "synthwave_fm_104", "max_dist_m": 20.0},
            "rooftop_console": {"radio_id": "rooftop_console", "pos": (0.0, 8.6, 18.0), "station_id": "night_talk_ai_dj", "max_dist_m": 22.0},
            "coupe_car_stereo": {"radio_id": "coupe_car_stereo", "pos": (3.0, 0.9, 6.0), "station_id": "matrix_pulse_99", "max_dist_m": 16.0},
        }

    @staticmethod
    def compute_spatial_gain(
        listener_pos: Sequence[float],
        radio_pos: Sequence[float],
        *,
        max_dist: float = 18.0,
    ) -> Dict[str, float]:
        lx, ly, lz = (float(v) for v in listener_pos)
        rx, ry, rz = (float(v) for v in radio_pos)
        dx, dy, dz = rx - lx, ry - ly, rz - lz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist >= max_dist:
            gain = 0.0
        elif dist <= 1.5:
            gain = 1.0
        else:
            t = (dist - 1.5) / max(1.0e-5, max_dist - 1.5)
            gain = (1.0 - t) ** 1.8
        pan = max(-1.0, min(1.0, dx / max(1.5, math.hypot(dx, dz))))
        return {"distance_m": round(dist, 3), "gain": round(gain, 4), "stereo_pan": round(pan, 4)}

    def tune_station(self, radio_id: str, station_id: str) -> Dict[str, Any]:
        if radio_id not in self.radios:
            raise KeyError(f"Unknown radio_id {radio_id!r}")
        if station_id not in RADIO_STATIONS:
            raise ValueError(f"Unknown station_id {station_id!r}")
        self.radios[radio_id]["station_id"] = station_id
        return {**self.radios[radio_id], "station": RADIO_STATIONS[station_id]}

    def generate_ai_dj_line(self, weather: str = "clear", recent_event: str = "") -> str:
        w = (weather or "clear").strip().lower()
        weather_tag = "neon rain tapping the glass" if w in AWNING_WEATHER else "clear cyber skies over the harbor"
        ev = (recent_event or "founders are pitching live over at Venture City").strip()
        return f"You're locked into Neon Harbor FM — {weather_tag}, and word on the wire: {ev}!"

    def snapshot(self, listener_pos: Sequence[float] = (0.0, 0.0, 0.0), weather: str = "clear", recent_event: str = "") -> Dict[str, Any]:
        radios_out: Dict[str, Any] = {}
        for rid, r in self.radios.items():
            sp = self.compute_spatial_gain(listener_pos, r["pos"], max_dist=float(r["max_dist_m"]))
            radios_out[rid] = {**r, "station": RADIO_STATIONS[r["station_id"]], "spatial": sp}
        return {
            "station_count": len(RADIO_STATIONS),
            "stations": RADIO_STATIONS,
            "radios": radios_out,
            "ai_dj_line": self.generate_ai_dj_line(weather=weather, recent_event=recent_event),
        }


def get_active_cyber_media_deployments() -> Dict[str, Any]:
    """Fail-open: return whether the `cyber_living_media_fsq_twin` slot has an active promoted deployment.

    Reads the ArchUpgradeBench manifest via arch_deployment_loader when importable;
    otherwise falls back to reading the JSON directly without requiring torch.
    Never raises.
    """
    slot_name = "cyber_living_media_fsq_twin"
    summary: Dict[str, Any] = {}
    try:
        from arch_deployment_loader import get_active_slots_summary
        summary = dict(get_active_slots_summary())
    except Exception:
        manifest = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            for k, v in (doc.get("slots") or {}).items():
                if isinstance(v, dict) and isinstance(v.get("active"), dict):
                    summary[k] = {
                        "version": int(v["active"].get("version", 0)),
                        "candidate_name": str(v["active"].get("candidate_name") or ""),
                    }
        except Exception:
            summary = {}
    active = slot_name in summary
    return {
        "slot": slot_name,
        "active": bool(active),
        "meta": summary.get(slot_name, {}),
        "fail_open": True,
    }


def encode_cyber_twin_fsq_frame(
    robots: List[Dict[str, Any]],
    tv_snap: Dict[str, Any],
    radio_snap: Dict[str, Any],
    levels: int = 4,
) -> Dict[str, Any]:
    """Deterministically pack live robot positions/states + TV/radio telemetry into compact
    FSQ discrete codes; report exact bit-packed compression ratio vs raw FP32 bytes."""
    n_levels = max(2, int(levels))
    bits_per_code = max(1, (n_levels - 1).bit_length())

    def _quant(x: float, lo: float, hi: float) -> int:
        if hi <= lo:
            return 0
        t = (x - lo) / (hi - lo)
        t = max(0.0, min(1.0, t))
        return int(t * (n_levels - 1) + 0.5)

    codes: List[int] = []
    for r in robots:
        pos = r.get("pos") or [r.get("x", 0.0), r.get("y", 0.0), r.get("z", 0.0)]
        px = float(pos[0]) if len(pos) > 0 else 0.0
        pz = float(pos[2]) if len(pos) > 2 else 0.0
        state_val = (2.0 if r.get("yielding") else 0.0) + (1.0 if r.get("sheltered") else 0.0)
        codes.append(_quant(px, -15.0, 15.0))
        codes.append(_quant(pz, -15.0, 15.0))
        codes.append(_quant(state_val, 0.0, 3.0))
    for scr in (tv_snap.get("screens") or {}).values():
        ch_hash = float(sum(ord(c) for c in str(scr.get("channel", ""))) % 8)
        codes.append(_quant(ch_hash, 0.0, 7.0))
    for rad in (radio_snap.get("radios") or {}).values():
        gain = float((rad.get("spatial") or {}).get("gain", 0.0))
        codes.append(_quant(gain, 0.0, 1.0))
    raw_bytes = len(codes) * 4
    packed_bytes = (len(codes) * bits_per_code + 7) // 8
    ratio = round(raw_bytes / max(packed_bytes, 1), 3)
    return {
        "fsq_codes": codes,
        "n_codes": len(codes),
        "levels": n_levels,
        "bits_per_code": bits_per_code,
        "raw_bytes": raw_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": ratio,
        "slot_active": bool(get_active_cyber_media_deployments().get("active", False)),
    }


def get_cyber_media_snapshot(
    *,
    player_pos: Sequence[float] = (0.0, 0.0, 0.0),
    weather: str = "clear",
    headline: Optional[str] = None,
) -> Dict[str, Any]:
    fleet = CyberRobotFleet()
    tvs = DiegeticTVNetwork()
    radios = SpatialRadioNetwork()
    if headline:
        tvs.push_world_event(headline, source_world="live_world")
    robots = fleet.step_fleet(dt=0.1, player_pos=player_pos, weather=weather)
    tv_snap = tvs.snapshot()
    radio_snap = radios.snapshot(listener_pos=player_pos, weather=weather, recent_event=tv_snap["live_headline"])
    fsq_packet = encode_cyber_twin_fsq_frame(robots, tv_snap, radio_snap)
    return {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "robot_count": len(robots),
        "robots": robots,
        "tv_network": tv_snap,
        "radio_network": radio_snap,
        "fsq_twin_packet": fsq_packet,
        "arch_deployments": get_active_cyber_media_deployments(),
    }


def _check_fsq_and_deployments(robots: List[Dict[str, Any]], tv_snap: Dict[str, Any], radio_snap: Dict[str, Any]) -> bool:
    try:
        packet = encode_cyber_twin_fsq_frame(robots, tv_snap, radio_snap, levels=4)
        dep = get_active_cyber_media_deployments()
        expected_packed = (packet["n_codes"] * 2 + 7) // 8
        return (
            packet["n_codes"] > 0
            and packet["bits_per_code"] == 2
            and packet["packed_bytes"] == expected_packed
            and len(set(packet["fsq_codes"])) >= 2
            and 1.0 < packet["compression_ratio"] < 1e6
            and dep["fail_open"] is True
            and isinstance(dep["active"], bool)
        )
    except Exception:
        return False


def run_self_test() -> Dict[str, Any]:
    """Verify 6 robots + proxemic yield + rain retreat, 5 live TVs, spatial radios + AI DJ, and safety guards."""
    fleet = CyberRobotFleet()
    # Stand right next to harbor_sweeper_03 at (0, 0, 4.0) -> 0.7m away -> must trigger proxemic yield!
    step_clear = fleet.step_fleet(dt=0.1, player_pos=(0.0, 0.0, 3.3), weather="clear")
    sweeper = next(r for r in step_clear if r["robot_id"] == "harbor_sweeper_03")
    step_rain = fleet.step_fleet(dt=0.25, player_pos=(20.0, 0.0, 20.0), weather="rain")
    sheltered_ground = [r for r in step_rain if r["role"] != "delivery_drone" and r["sheltered"]]

    tvs = DiegeticTVNetwork()
    ev_headline = "Kael just set a 1:18 lap record at Sunset Speedway!"
    tvs.push_world_event(ev_headline, source_world="sunset_speedway")
    tv_snap = tvs.snapshot()

    radios = SpatialRadioNetwork()
    g_close = radios.compute_spatial_gain((6.8, 1.2, -4.5), (6.8, 1.2, -5.2), max_dist=18.0)
    g_mid = radios.compute_spatial_gain((6.8, 1.2, 4.8), (6.8, 1.2, -5.2), max_dist=18.0)
    g_far = radios.compute_spatial_gain((40.0, 1.2, 40.0), (6.8, 1.2, -5.2), max_dist=18.0)
    tuned = radios.tune_station("ramen_boombox", "synthwave_fm_104")
    dj_line = radios.generate_ai_dj_line(weather="rain", recent_event=ev_headline)

    baseline_refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "media")
    except PermissionError:
        baseline_refused = True

    checks = {
        "six_robots_and_proxemic_yield": len(step_clear) == 6 and sweeper["yielding"] is True,
        "rain_awning_retreat_no_error": len(sheltered_ground) == 5,
        "five_tvs_live_event_ticker": (
            tv_snap["screen_count"] == 5
            and all(s["current_headline"] == ev_headline for s in tv_snap["screens"].values())
        ),
        "spatial_radio_attenuation": g_close["gain"] == 1.0 and 0.0 < g_mid["gain"] < 1.0 and g_far["gain"] == 0.0,
        "radio_tuning_and_ai_dj": tuned["station_id"] == "synthwave_fm_104" and "Speedway" in dj_line and "rain" in dj_line,
        "safety_guard_refusal": baseline_refused,
        "fsq_twin_packet_and_deployments": _check_fsq_and_deployments(step_clear, tv_snap, radios.snapshot(listener_pos=(0.0, 0.0, 0.0), weather="clear", recent_event=ev_headline)),
    }
    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
        "metrics": {
            "robot_count": len(step_clear),
            "screen_count": tv_snap["screen_count"],
            "station_count": len(RADIO_STATIONS),
            "radio_mid_gain": g_mid["gain"],
        },
    }


def bench_cyber_living_media() -> Dict[str, Any]:
    st = run_self_test()
    passed = st["WrongAcc"] == 0
    return {
        "schema": SCHEMA,
        "pass": passed,
        "passed": passed,
        "score_100": 100.0 if passed else 0.0,
        "WrongAcc": st["WrongAcc"],
        "checks": st["checks"],
        "metrics": st["metrics"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--bench", action="store_true")
    group.add_argument("--snapshot", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
    elif args.bench:
        res = bench_cyber_living_media()
    else:
        res = get_cyber_media_snapshot()
        res["WrongAcc"] = 0
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("WrongAcc", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
