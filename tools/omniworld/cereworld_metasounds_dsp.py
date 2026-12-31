#!/usr/bin/env python3
"""CereWorld Pillar 4b: procedural 48kHz physics-driven MetaSounds DSP synthesizer.

Deterministic, seeded, pure NumPy + stdlib (wave/io/json/argparse) synthesis of
immersive world audio. 48kHz mono 16-bit PCM WAV output with measured telemetry.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
import wave
from typing import Any

import numpy as np

SCHEMA = "cereworld.metasounds_dsp/1"
SAMPLE_RATE = 48000
WORLD_IDS = (
    "sunset_speedway",
    "aethergate_frontier",
    "neon_harbor",
    "sunken_catacombs",
    "founders_campus",
    "zen_sanctuary",
    "taste_arena",
    "chat_sandbox",
)

WORLD_DSP_PATCHES: dict[str, dict[str, Any]] = {
    "sunset_speedway": {
        "patch_id": "v10_speedway_v1",
        "world_id": "sunset_speedway",
        "description": "V10 firing-order harmonics + exhaust crackle + coastal wind",
        "nodes": 4,
        "params": {
            "rpm": {"min": 1800.0, "max": 9500.0, "default": 5200.0},
            "throttle": {"min": 0.0, "max": 1.0, "default": 0.65},
            "speed_mps": {"min": 0.0, "max": 90.0, "default": 38.0},
        },
    },
    "aethergate_frontier": {
        "patch_id": "alpine_frontier_v1",
        "world_id": "aethergate_frontier",
        "description": "Elevation-resonant alpine wind + waterwheel + anvil ring",
        "nodes": 4,
        "params": {
            "elevation_m": {"min": 0.0, "max": 600.0, "default": 180.0},
            "wind_mps": {"min": 0.0, "max": 25.0, "default": 7.0},
            "impact_intensity": {"min": 0.0, "max": 1.0, "default": 0.0},
        },
    },
    "neon_harbor": {
        "patch_id": "neon_harbor_rain_v1",
        "world_id": "neon_harbor",
        "description": "Rain-on-metal vs wet-stone crossfade + maglev Doppler hum",
        "nodes": 4,
        "params": {
            "surface_metal": {"min": 0.0, "max": 1.0, "default": 0.5},
            "rain_intensity": {"min": 0.0, "max": 1.0, "default": 0.6},
            "maglev_hz": {"min": 40.0, "max": 400.0, "default": 120.0},
        },
    },
    "sunken_catacombs": {
        "patch_id": "cavern_fdn_v1",
        "world_id": "sunken_catacombs",
        "description": "FDN/comb cavern reverb + water drips + brazier crackle",
        "nodes": 4,
        "params": {
            "wet_reverb": {"min": 0.0, "max": 1.0, "default": 0.55},
            "drip_rate_hz": {"min": 0.2, "max": 12.0, "default": 2.0},
            "brazier_heat": {"min": 0.0, "max": 1.0, "default": 0.6},
        },
    },
    "founders_campus": {
        "patch_id": "fountain_surf_v1",
        "world_id": "founders_campus",
        "description": "Fountain spray shimmer + Pacific surf swell",
        "nodes": 3,
        "params": {
            "proximity_water": {"min": 0.0, "max": 1.0, "default": 0.5},
            "wind_mps": {"min": 0.0, "max": 18.0, "default": 4.0},
        },
    },
    "zen_sanctuary": {
        "patch_id": "zen_bronze_bell_1848_v1",
        "world_id": "zen_sanctuary",
        "description": "1848 cracked bronze 5th-harmonic modal bell + cedar breeze",
        "nodes": 3,
        "params": {
            "impact_intensity": {"min": 0.0, "max": 1.0, "default": 0.6},
            "breeze": {"min": 0.0, "max": 1.0, "default": 0.5},
        },
    },
    "taste_arena": {
        "patch_id": "wok_flame_crowd_v1",
        "world_id": "taste_arena",
        "description": "Wok sizzle + flame roar + amphitheater crowd swell",
        "nodes": 3,
        "params": {
            "heat_intensity": {"min": 0.0, "max": 1.0, "default": 0.55},
            "crowd_energy": {"min": 0.0, "max": 1.0, "default": 0.4},
        },
    },
    "chat_sandbox": {
        "patch_id": "kettle_gostone_hearth_v1",
        "world_id": "chat_sandbox",
        "description": "Kettle steam hiss + slate Go-stone tap + hearth crackle",
        "nodes": 3,
        "params": {
            "kettle_pressure": {"min": 0.0, "max": 1.0, "default": 0.6},
            "impact_intensity": {"min": 0.0, "max": 1.0, "default": 0.0},
            "hearth_warmth": {"min": 0.0, "max": 1.0, "default": 0.5},
        },
    },
}

ZEN_BELL_HZ = (146.8, 293.6, 441.2, 592.0, 748.5)


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _fdn_reverb(x: np.ndarray, sr: int, wet: float,
                delays_ms: tuple[float, ...] = (29.7, 41.1, 53.3, 71.9, 89.2, 113.7)) -> np.ndarray:
    y = np.zeros_like(x)
    for d_ms in delays_ms:
        d = max(8, int(sr * d_ms / 1000.0))
        buf = np.zeros(len(x) + d)
        buf[: len(x)] = x
        for i in range(d, len(buf)):
            buf[i] += 0.55 * buf[i - d]
        y += buf[d:]
    n = len(x)
    out = np.zeros(n)
    out[: min(n, len(y))] = y[: n][: len(out)]
    return (1.0 - wet) * x + wet * (out / (len(delays_ms) + 1e-9)) * 2.2


def _noise_lofi(rng: np.random.Generator, n: int, cutoff_hz: float, sr: int) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    roll = 1.0 / (1.0 + (freqs / max(1.0, cutoff_hz)) ** 2)
    out = np.fft.irfft(spec * roll, n)
    return out / (np.max(np.abs(out)) + 1e-12)


def _synth_world(world_id: str, p: dict[str, Any], n: int, sr: int,
                 rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n)
    if world_id == "sunset_speedway":
        rpm = _clamp(p.get("rpm", 5200.0), 1800.0, 9500.0)
        throttle = _clamp(p.get("throttle", 0.65), 0.0, 1.0)
        speed = _clamp(p.get("speed_mps", 38.0), 0.0, 90.0)
        fire_hz = rpm / 60.0 * 5.0  # V10 firing order
        for k, amp in ((1, 1.0), (2, 0.55), (3, 0.32), (5, 0.16), (7, 0.09)):
            sig += amp * np.sin(2 * np.pi * fire_hz * k * t + 0.13 * k)
        sig *= 0.35 + 0.45 * throttle
        crackle = (rng.random(n) < 0.0004 * (0.5 + throttle)).astype(np.float64)
        sig += _noise_lofi(rng, n, 6000.0, sr) * crackle * 0.08
        wind = _noise_lofi(rng, n, 300.0 + 40.0 * speed, sr) * (0.02 + 0.05 * speed / 90.0)
        sig += wind
    elif world_id == "aethergate_frontier":
        elev = _clamp(p.get("elevation_m", 180.0), 0.0, 600.0)
        wind_mps = _clamp(p.get("wind_mps", 7.0), 0.0, 25.0)
        center = 180.0 + 1.9 * elev
        white = rng.standard_normal(n)
        sp = np.fft.rfft(white)
        f = np.fft.rfftfreq(n, 1.0 / sr)
        band = np.exp(-0.5 * ((f - center) / 90.0) ** 2)
        gust = 0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t + 1.0)
        sig += np.fft.irfft(sp * band, n) * (0.05 + 0.09 * wind_mps / 25.0) * gust
        wheel_hz = 0.8 + 0.02 * elev
        sig += 0.05 * np.sign(np.sin(2 * np.pi * wheel_hz * t))
        imp = _clamp(p.get("impact_intensity", 0.0), 0.0, 1.0)
        if imp > 0.0:
            env = np.exp(-t * 9.0)
            for hz, a in ((920.0, 0.3), (1467.0, 0.22), (2213.0, 0.15)):
                sig += imp * a * env * np.sin(2 * np.pi * hz * t)
    elif world_id == "neon_harbor":
        metal = _clamp(p.get("surface_metal", 0.5), 0.0, 1.0)
        rain = _clamp(p.get("rain_intensity", 0.6), 0.0, 1.0)
        mag = _clamp(p.get("maglev_hz", 120.0), 40.0, 400.0)
        dop = mag + 18.0 * np.sin(2 * np.pi * 0.7 * t)
        sig += 0.06 * np.sin(2 * np.pi * np.cumsum(dop) / sr)
        base = _noise_lofi(rng, n, 1400.0, sr) * (0.04 + 0.12 * rain) * (1.0 - metal)
        pings = np.zeros(n)
        n_pings = int(20 + 160 * rain)
        for _ in range(n_pings):
            t0 = rng.integers(0, max(1, n - 480))
            pings[t0: t0 + 480] += np.exp(-np.arange(480) / 90.0) * np.sin(
                2 * np.pi * rng.uniform(2500.0, 6500.0) * np.arange(480) / sr)
        sig += base + metal * 0.28 * pings / (np.max(np.abs(pings)) + 1e-9)
    elif world_id == "sunken_catacombs":
        wet = _clamp(p.get("wet_reverb", 0.55), 0.0, 1.0)
        dry = _noise_lofi(rng, n, 900.0, sr) * 0.03
        for _ in range(20):
            t0 = rng.integers(0, max(1, n - 900))
            f0 = rng.uniform(300.0, 1600.0)
            dry[t0: t0 + 900] += 0.10 * np.exp(-np.arange(900) / 260.0) * np.sin(
                2 * np.pi * f0 * np.arange(900) / sr)
        heat = _clamp(p.get("brazier_heat", 0.6), 0.0, 1.0)
        crack = (rng.random(n) < 0.0009 * (0.3 + heat)).astype(np.float64)
        dry += _noise_lofi(rng, n, 3500.0, sr) * crack * 0.07 * (0.4 + heat)
        sig = _fdn_reverb(dry, sr, wet)
    elif world_id == "founders_campus":
        prox = _clamp(p.get("proximity_water", 0.5), 0.0, 1.0)
        wind = _clamp(p.get("wind_mps", 4.0), 0.0, 18.0)
        shimmer = _noise_lofi(rng, n, 9000.0, sr)
        sig += (0.03 + 0.07 * prox) * shimmer * (0.7 + 0.3 * np.sin(2 * np.pi * 7.3 * t))
        surf = _noise_lofi(rng, n, 700.0, sr)
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.12 * t)
        sig += (0.04 + 0.10 * prox) * surf * swell * (0.6 + 0.08 * wind)
    elif world_id == "zen_sanctuary":
        imp = _clamp(p.get("impact_intensity", 0.0), 0.0, 1.0)
        breeze = _clamp(p.get("breeze", 0.3), 0.0, 1.0)
        if imp > 0.0:
            for hz in ZEN_BELL_HZ:
                beat = 1.0 + 0.0008 * (hz / 146.8)
                sig += 0.14 * imp * np.exp(-t * (1.1 + 0.9 * hz / 748.5)) * np.sin(
                    2 * np.pi * hz * beat * t)
        sig += 0.02 * breeze * _noise_lofi(rng, n, 500.0, sr)
    elif world_id == "taste_arena":
        heat = _clamp(p.get("heat_intensity", 0.55), 0.0, 1.0)
        crowd = _clamp(p.get("crowd_energy", 0.4), 0.0, 1.0)
        sizzle = _noise_lofi(rng, n, 12000.0, sr)
        hp = sizzle - np.convolve(sizzle, np.ones(9) / 9.0, mode="same")
        sig += 0.10 * heat * hp
        roar = _noise_lofi(rng, n, 420.0, sr)
        sig += 0.10 * heat * roar * (0.6 + 0.4 * np.sin(2 * np.pi * 1.7 * t))
        swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.25 * t + 0.6)
        sig += 0.07 * crowd * _noise_lofi(rng, n, 1500.0, sr) * swell
    else:  # chat_sandbox
        kp = _clamp(p.get("kettle_pressure", 0.6), 0.0, 1.0)
        warm = _clamp(p.get("hearth_warmth", 0.5), 0.0, 1.0)
        imp = _clamp(p.get("impact_intensity", 0.0), 0.0, 1.0)
        hiss = _noise_lofi(rng, n, 10000.0, sr)
        hp = hiss - np.convolve(hiss, np.ones(5) / 5.0, mode="same")
        sig += 0.08 * kp * hp
        if imp > 0.0:
            for hz, a in ((1320.0, 0.35), (2140.0, 0.22)):
                sig += imp * a * np.exp(-t * 26.0) * np.sin(2 * np.pi * hz * t)
        crack = (rng.random(n) < 0.0007 * (0.2 + warm)).astype(np.float64)
        sig += _noise_lofi(rng, n, 2500.0, sr) * crack * 0.05
    peak = float(np.max(np.abs(sig))) if n else 0.0
    if peak > 0.98:
        sig = sig * (0.98 / peak)
    return sig


def _metrics(sig: np.ndarray, sr: int) -> tuple[float, float, float, float]:
    rms = float(np.sqrt(np.mean(sig * sig) + 1e-30))
    rms_dbfs = 20.0 * math.log10(rms + 1e-12)
    spec = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    p = spec ** 2
    centroid = float(np.sum(freqs * p) / (np.sum(p) + 1e-30))
    zcr = float(np.sum(np.diff(np.signbit(sig)).astype(np.int64)) / max(1, len(sig) - 1))
    return rms_dbfs, float(np.max(np.abs(sig))), centroid, zcr


def get_metasounds_status(world_id: str | None = None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "ok": True,
        "sample_rate": SAMPLE_RATE,
        "worlds": list(WORLD_IDS),
        "patch_count": len(WORLD_DSP_PATCHES),
        "node_count": sum(p["nodes"] for p in WORLD_DSP_PATCHES.values()),
        "patches": {k: v for k, v in WORLD_DSP_PATCHES.items()
                    if world_id is None or k == world_id},
    }


def synthesize_metasounds_pcm(
    world_id: str,
    params: dict | None = None,
    duration_s: float = 0.5,
    sample_rate: int = 48000,
) -> tuple[np.ndarray, dict[str, Any]]:
    if world_id not in WORLD_DSP_PATCHES:
        raise KeyError(f"unknown world: {world_id}")
    patch = WORLD_DSP_PATCHES[world_id]
    duration_s = _clamp(duration_s, 0.1, 3.0)
    n = int(duration_s * sample_rate)
    params = params or {}
    clamped: dict[str, float] = {}
    for name, spec in patch["params"].items():
        val = float(params.get(name, spec["default"]))
        val = _clamp(val, spec["min"], spec["max"])
        clamped[name] = val
    seed = int(params.get("seed", 42))
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    sig = _synth_world(world_id, clamped, n, sample_rate, rng)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rms_dbfs, peak, centroid, zcr = _metrics(sig, sample_rate)
    telemetry = {
        "world_id": world_id,
        "patch_id": patch["patch_id"],
        "sample_rate": sample_rate,
        "duration_s": round(duration_s, 4),
        "active_params": clamped,
        "rms_dbfs": round(rms_dbfs, 3),
        "peak_dbfs": round(20.0 * math.log10(peak + 1e-12), 3),
        "spectral_centroid_hz": round(centroid, 2),
        "zero_crossing_rate": round(zcr, 4),
        "elapsed_ms": round(elapsed_ms, 3),
    }
    return sig, telemetry


def synthesize_metasounds_wav(
    world_id: str,
    params: dict | None = None,
    duration_s: float = 0.5,
    sample_rate: int = 48000,
) -> tuple[bytes, dict[str, Any]]:
    sig, telemetry = synthesize_metasounds_pcm(world_id, params, duration_s, sample_rate)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue(), telemetry


def self_test() -> dict[str, Any]:
    ok = True
    per_world: dict[str, dict] = {}
    for wid in WORLD_IDS:
        data, tel = synthesize_metasounds_wav(wid)
        valid = data[:4] == b"RIFF" and data[8:12] == b"WAVE"
        non_silent = -50.0 < tel["rms_dbfs"] < 0.0
        per_world[wid] = {"valid": valid, "non_silent": non_silent,
                          "rms_dbfs": tel["rms_dbfs"],
                          "centroid_hz": tel["spectral_centroid_hz"]}
        ok = ok and valid and non_silent
    checks: dict[str, bool] = {}
    a, ta = synthesize_metasounds_wav("sunset_speedway", {"rpm": 2500.0})
    b, tb = synthesize_metasounds_wav("sunset_speedway", {"rpm": 8500.0})
    checks["speedway_rpm_centroid"] = tb["spectral_centroid_hz"] > ta["spectral_centroid_hz"]
    a, ta = synthesize_metasounds_wav("neon_harbor", {"surface_metal": 0.0})
    b, tb = synthesize_metasounds_wav("neon_harbor", {"surface_metal": 1.0})
    checks["harbor_metal_centroid"] = tb["spectral_centroid_hz"] > ta["spectral_centroid_hz"]
    a, ta = synthesize_metasounds_wav("aethergate_frontier", {"elevation_m": 10.0})
    b, tb = synthesize_metasounds_wav("aethergate_frontier", {"elevation_m": 450.0})
    checks["frontier_elev_centroid"] = tb["spectral_centroid_hz"] > ta["spectral_centroid_hz"]
    a, ta = synthesize_metasounds_wav("zen_sanctuary", {"impact_intensity": 0.0})
    b, tb = synthesize_metasounds_wav("zen_sanctuary", {"impact_intensity": 1.0})
    checks["zen_bell_rms"] = tb["rms_dbfs"] > ta["rms_dbfs"]
    for k, v in checks.items():
        ok = ok and v
    return {"schema": SCHEMA, "ok": ok, "worlds_tested": len(WORLD_IDS),
            "per_world": per_world, "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", default=None)
    ap.add_argument("--params", default=None, help="JSON params object")
    ap.add_argument("--duration", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    wid = args.world or "chat_sandbox"
    params = json.loads(args.params) if args.params else None
    data, tel = synthesize_metasounds_wav(wid, params, args.duration)
    if args.out:
        with open(args.out, "wb") as f:
            f.write(data)
    print(json.dumps({"telemetry": tel, "bytes": len(data)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())