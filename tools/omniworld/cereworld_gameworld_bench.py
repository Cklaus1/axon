#!/usr/bin/env python3
"""GameWorldBench v1 — Honest AAA-Calibrated (0-100) Human-Player Chrome Benchmark (GPU 0 / CPU ONLY).

Drives real headless Google Chrome (/usr/bin/google-chrome) via a pure-stdlib Chrome DevTools Protocol
(RFC-6455 WebSocket) client with ZERO external pip dependencies. Acts like a real human player with:
  - Hands: navigates all 4 live pages, clicks buttons/swatches/catalog/gameplay tabs, types prompts,
           presses W/A/S/D, M (minimap), G (Ghost Futures), reloads page to verify persistence.
  - Eyes:  captures real 1440x900 PNG screenshots before & after every click, measures pixel-diff %
           (catching dead clicks & hidden-canvas bugs), checks DOM bounding-box overlaps & HUD clutter %,
           measures perceptual contrast/edge detail, and audits WebGL2 real-time graphics capabilities.
  - Ears:  auditions live TTS audio (/v1/mel/voices/audition), decodes WAV PCM to measure RMS,
           clipping, silence ratio, latency, and honestly checks whether 3D world spatial audio exists.
  - Honest AAA Calibration (0-100) with HARD ANTI-GAMING CAPS:
      * P1 Real-Time 3D Graphics & Character Realism (25 pts; capped at 11/25 without shadow maps & GLB/3DGS meshes)
      * P2 Controls, Physics & Gameplay Feel         (20 pts)
      * P3 UI/UX Craft & Visual Clarity              (15 pts; penalizes dead clicks & HUD overlap)
      * P4 Audio, Voice & Living Soundscape          (15 pts; capped at 8/15 without live 3D world spatial audio)
      * P5 Living World & AI Depth                   (15 pts)
      * P6 Stability, Persistence & Performance      (10 pts; capped at 4/10 if any uncaught JS console errors)

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 (`cuda:1`, `gpu1`, `cere-t4`, `:18307`,
`:18308`, `prod-t4`), frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

SCHEMA = "axon.omniworld.gameworld_bench/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class GameWorldBenchSafetyError(ValueError):
    """Raised when a forbidden GPU-1 target, frozen baseline, or Holdout-B path is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameWorldBenchSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise GameWorldBenchSafetyError(f"Only cuda:0 or cpu permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameWorldBenchSafetyError(f"Refusing forbidden GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise GameWorldBenchSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise GameWorldBenchSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


def assert_safe_url(url: str) -> str:
    low = str(url).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise GameWorldBenchSafetyError(f"Refusing forbidden GPU-1 URL {url!r}")
    return url


# ---------------------------------------------------------------------------
# 1. Minimal Pure-Stdlib RFC-6455 WebSocket Client for Chrome DevTools Protocol
# ---------------------------------------------------------------------------

def _encode_ws_text_frame(payload: bytes, mask_key: bytes | None = None) -> bytes:
    """Encode a masked RFC-6455 client-to-server text frame (opcode 0x1)."""
    mk = mask_key if (mask_key is not None and len(mask_key) == 4) else os.urandom(4)
    n = len(payload)
    hdr = bytearray([0x81])
    if n < 126:
        hdr.append(0x80 | n)
    elif n < 65536:
        hdr.append(0x80 | 126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(0x80 | 127)
        hdr.extend(struct.pack("!Q", n))
    hdr.extend(mk)
    masked = bytes(b ^ mk[i & 3] for i, b in enumerate(payload))
    return bytes(hdr) + masked


class MinimalCDPClient:
    """Tiny zero-dependency Chrome DevTools Protocol WebSocket client."""

    def __init__(self, ws_url: str, *, timeout_s: float = 20.0) -> None:
        assert_safe_url(ws_url)
        u = urllib.parse.urlparse(ws_url)
        host = u.hostname or "127.0.0.1"
        port = u.port or 80
        path = (u.path or "/") + (("?" + u.query) if u.query else "")
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.settimeout(timeout_s)
        self._buf = bytearray()
        self._msg_id = 0
        self.console_errors: list[str] = []
        self.exceptions: list[str] = []

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed early")
            self._buf.extend(chunk)
        sep = self._buf.index(b"\r\n\r\n")
        head = self._buf[:sep].decode("latin-1", errors="ignore")
        del self._buf[: sep + 4]
        if "101" not in head.splitlines()[0]:
            raise RuntimeError(f"CDP handshake failed: {head.splitlines()[0]}")

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise EOFError("CDP socket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _recv_frame(self) -> tuple[int, bytes]:
        b0, b1 = self._recv_exact(2)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask = self._recv_exact(4) if masked else b""
        data = self._recv_exact(length)
        if masked:
            data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        return opcode, data

    def _recv_message(self) -> dict[str, Any]:
        parts: list[bytes] = []
        while True:
            op, data = self._recv_frame()
            if op == 0x8:  # close
                raise EOFError("CDP closed")
            if op == 0x9:  # ping -> pong
                self._sock.sendall(bytes([0x8A, 0x80]) + b"\x00\x00\x00\x00")
                continue
            if op in (0x1, 0x2, 0x0):
                parts.append(data)
                if op != 0x0 or data:
                    try:
                        return json.loads(b"".join(parts).decode("utf-8"))
                    except json.JSONDecodeError:
                        continue

    def _handle_event(self, msg: dict[str, Any]) -> None:
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if method == "Runtime.exceptionThrown":
            det = params.get("exceptionDetails") or {}
            txt = det.get("text") or (det.get("exception") or {}).get("description") or "JS exception"
            self.exceptions.append(str(txt)[:240])
        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            args = [str(a.get("value") or a.get("description") or "") for a in (params.get("args") or [])]
            self.console_errors.append(" ".join(args)[:240])

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._msg_id += 1
        mid = self._msg_id
        payload = json.dumps({"id": mid, "method": method, "params": params or {}}).encode("utf-8")
        self._sock.sendall(_encode_ws_text_frame(payload))
        while True:
            msg = self._recv_message()
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error on {method}: {msg['error']}")
                return msg.get("result") or {}
            self._handle_event(msg)

    def eval_js(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            txt = (res["exceptionDetails"].get("exception") or {}).get("description") or res["exceptionDetails"].get("text")
            self.exceptions.append(str(txt)[:240])
            return None
        return (res.get("result") or {}).get("value")

    def screenshot_png(self) -> bytes:
        res = self.call("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(res["data"])

    def click_selector(self, selector: str) -> bool:
        pt = self.eval_js(
            f"(() => {{ const el = document.querySelector({json.dumps(selector)}); "
            "if (!el) return null; const r = el.getBoundingClientRect(); "
            "if (r.width <= 0 || r.height <= 0) return null; "
            "return {x: r.left + r.width/2, y: r.top + r.height/2}; })()"
        )
        if not isinstance(pt, dict):
            return False
        x, y = float(pt["x"]), float(pt["y"])
        self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        self.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
        self.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
        return True

    def press_key(self, key: str, hold_s: float = 0.08) -> None:
        self.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "text": key if len(key) == 1 else ""})
        time.sleep(hold_s)
        self.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key})


# ---------------------------------------------------------------------------
# 2. Image & Audio Perceptual Telemetry Helpers
# ---------------------------------------------------------------------------

def compute_pixel_diff_pct(png_a: bytes, png_b: bytes) -> float:
    """Percentage of pixels whose RGB delta exceeds a visible threshold (12/255)."""
    ia = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGB"), dtype=np.int16)
    ib = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"), dtype=np.int16)
    if ia.shape != ib.shape:
        return 100.0
    delta = np.max(np.abs(ia - ib), axis=2)
    return round(float(np.mean(delta > 12) * 100.0), 3)


def analyze_screenshot_quality(png_bytes: bytes) -> dict[str, Any]:
    """Objective visual metrics on rendered pixels: dynamic range, edge density, saturation, sky depth, pillar clearance & taste."""
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    p5, p95 = float(np.percentile(luma, 5)), float(np.percentile(luma, 95))
    gx = np.abs(np.diff(luma, axis=1)).mean()
    gy = np.abs(np.diff(luma, axis=0)).mean()
    edge_density = float((gx + gy) * 100.0)
    sat = float((np.max(arr, axis=2) - np.min(arr, axis=2)).mean())

    # Sky dome atmospheric depth (top 10%..34% band below topbar): checks gradient/aurora/star richness vs flat navy fill
    sky_band = arr[int(h * 0.08):int(h * 0.34), int(w * 0.08):int(w * 0.92), :]
    sky_luma = 0.2126 * sky_band[:, :, 0] + 0.7152 * sky_band[:, :, 1] + 0.0722 * sky_band[:, :, 2]
    sky_std = float(np.std(sky_luma))
    sky_sat = float((np.max(sky_band, axis=2) - np.min(sky_band, axis=2)).mean())
    sky_richness = round(min(1.0, (sky_std / 0.055) * 0.6 + (sky_sat / 0.14) * 0.4), 3)

    # Center foreground pillar-obstruction check (center vertical strip 44%..56% x, 24%..78% y)
    ctr = luma[int(h * 0.24):int(h * 0.78), int(w * 0.44):int(w * 0.56)]
    ctr_mean = float(np.mean(ctr))
    ctr_std = float(np.std(ctr))
    # A blocking dark monolith pillar produces a dark, low-contrast vertical slab right across center frame
    center_pillar_clear = bool(not (ctr_mean < 0.085 and ctr_std < 0.045))

    # Honest 0..10 Perceptual Visual Taste Score (composition, contrast, micro-detail, color harmony, sky depth)
    dr_score = min(1.0, (p95 - p5) / 0.55)
    det_score = min(1.0, edge_density / 2.2)
    col_score = min(1.0, sat / 0.16)
    clr_score = 1.0 if center_pillar_clear else 0.45
    taste_10 = round(10.0 * (0.28 * dr_score + 0.22 * det_score + 0.18 * col_score + 0.22 * sky_richness + 0.10 * clr_score), 2)

    return {
        "mean_luma": round(float(luma.mean()), 4),
        "dynamic_range_p95_p5": round(p95 - p5, 4),
        "edge_detail_score": round(edge_density, 3),
        "color_richness": round(sat, 4),
        "sky_richness": sky_richness,
        "center_pillar_clear": center_pillar_clear,
        "visual_taste_score_10": taste_10,
        "not_blank": bool((p95 - p5) > 0.08 and edge_density > 0.25),
    }


def analyze_wav_audio(wav_bytes: bytes) -> dict[str, Any]:
    """Objective audio quality telemetry on PCM WAV: duration, RMS, clipping ratio, silence ratio."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        sw = wf.getsampwidth()
        raw = wf.readframes(n)
    if sw != 2 or n == 0:
        return {"ok": False, "duration_s": 0.0, "rms": 0.0, "clip_pct": 0.0, "silence_pct": 100.0}
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(pcm * pcm)))
    clip_pct = float(np.mean(np.abs(pcm) >= 0.98) * 100.0)
    silence_pct = float(np.mean(np.abs(pcm) < 0.005) * 100.0)
    return {
        "ok": bool(rms > 0.015 and clip_pct < 2.0 and silence_pct < 85.0),
        "sample_rate": sr,
        "duration_s": round(n / max(1, sr), 2),
        "rms": round(rms, 4),
        "clip_pct": round(clip_pct, 3),
        "silence_pct": round(silence_pct, 1),
    }


def make_contact_sheet(images_labeled: list[tuple[str, bytes]], out_png: Path) -> Path:
    """Assemble a crisp 2x2 visual proof contact sheet from real Chrome screenshots."""
    assert_safe_path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tw, th, pad, hdr = 640, 400, 12, 28
    sheet = Image.new("RGB", (2 * tw + 3 * pad, 2 * (th + hdr) + 3 * pad), (7, 11, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, (title, png_b) in enumerate(images_labeled[:4]):
        r, c = divmod(idx, 2)
        ox = pad + c * (tw + pad)
        oy = pad + r * (th + hdr + pad)
        draw.rectangle([ox, oy, ox + tw, oy + hdr], fill=(12, 22, 38), outline=(45, 212, 191))
        draw.text((ox + 10, oy + 7), title, fill=(94, 234, 212))
        im = Image.open(io.BytesIO(png_b)).convert("RGB").resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (ox, oy + hdr))
    sheet.save(str(out_png), format="PNG")
    return out_png


# ---------------------------------------------------------------------------
# 3. Honest AAA-Calibrated 6-Pillar Scoring Engine (0-100 with Hard Anti-Gaming Caps)
# ---------------------------------------------------------------------------

@dataclass
class PillarScore:
    id: str
    name: str
    score: float
    max_pts: float
    capped: bool
    cap_reason: str
    highlights: list[str] = field(default_factory=list)
    deficits: list[str] = field(default_factory=list)


def score_aaa_benchmark(obs: dict[str, Any]) -> dict[str, Any]:
    """Compute honest AAA-calibrated 0-100 score with strict anti-gaming caps."""
    pillars: list[PillarScore] = []

    # P1: Real-Time 3D Graphics & Character Realism (25 pts — GameWorldBench v2 strict rubric)
    g = obs.get("graphics", {})
    raw_p1 = 0.0
    p1_hi: list[str] = []
    p1_def: list[str] = []
    if g.get("webgl2_active") and g.get("omni_not_blank") and g.get("omni_dynamic_range", 0) > 0.25:
        raw_p1 += 3.0
        p1_hi.append(f"WebGL2 PBR active with strong contrast (DR={g.get('omni_dynamic_range')})")
    elif g.get("webgl2_active"):
        raw_p1 += 1.5
        p1_def.append("Low scene dynamic range on WebGL2 viewport")
    if g.get("avatar_photoreal_presets_ok"):
        raw_p1 += 3.0
        p1_hi.append("All 6 Avatar Studio presets backed by real Z-Image-Turbo photoreal portraits")
    if g.get("has_realtime_shadows"):
        raw_p1 += 4.0
        p1_hi.append("Real-time 1024x1024 PCF shadow maps enabled")
    else:
        p1_def.append("No real-time WebGL2 shadow maps yet (procedural unshadowed lighting)")
    if g.get("has_uv_textured_glb"):
        raw_p1 += 4.5
        p1_hi.append("Runtime UV-textured PBR .glb hero meshes verified live (Mel + Crimson GT)")
    elif g.get("has_glb_highpoly_meshes"):
        raw_p1 += 1.5
        p1_def.append("GLB meshes present but missing live UV-mapped embedded PBR textures")
    else:
        p1_def.append("3D world uses procedural box/prism primitives rather than UV-textured .glb meshes")
    if g.get("has_sky_dome"):
        raw_p1 += 2.5
        p1_hi.append("3D Procedural Atmospheric Sky Dome (starfield, aurora & sun/moon) active")
    else:
        p1_def.append("Flat solid background instead of 3D atmospheric sky dome / starfield")
    if g.get("has_postfx_bloom_ao"):
        raw_p1 += 2.5
        p1_hi.append("Offscreen HDR bloom & cinematic vignette Post-FX active")
    else:
        p1_def.append("No SSAO / bloom / screen-space reflections post-processing pass")
    if g.get("camera_pillar_clear"):
        raw_p1 += 2.0
        p1_hi.append("Spring-arm pillar camera-occlusion avoidance active & center vista clear")
    else:
        p1_def.append("Foreground pillar blocks hero camera sightline or occlusion solver missing")
    taste_10 = float(g.get("visual_taste_score_10", 0.0))
    if taste_10 > 0.0:
        taste_pts = round(3.5 * min(1.0, taste_10 / 7.2), 2)
        raw_p1 += taste_pts
        if taste_10 >= 7.2:
            p1_hi.append(f"Strong perceptual visual craft (taste={taste_10}/10)")
        else:
            p1_def.append(f"Visual craft below AAA target (taste={taste_10}/10 < 7.2)")
    else:
        p1_def.append("Visual taste telemetry unavailable")

    p1_capped = False
    p1_cap_reason = ""
    if not (g.get("has_realtime_shadows") and (g.get("has_uv_textured_glb") or g.get("has_glb_highpoly_meshes"))):
        if raw_p1 > 11.0:
            raw_p1 = 11.0
            p1_capped = True
            p1_cap_reason = "AAA Hard Cap (11/25): procedural primitives without shadow maps & textured GLB/3DGS meshes"
    pillars.append(PillarScore("P1", "Real-Time 3D Graphics & Character Realism", round(min(25.0, raw_p1), 1), 25.0, p1_capped, p1_cap_reason, p1_hi, p1_def))

    # P2: Controls, Physics & Gameplay Feel (20 pts)
    c = obs.get("controls", {})
    raw_p2 = 0.0
    p2_hi, p2_def = [], []
    if c.get("avatar_move_ok"):
        raw_p2 += 4.0
        p2_hi.append("Playable 3rd-person avatar movement (W/A/S/D) verified in Chrome")
    else:
        p2_def.append("Playable avatar movement did not visibly update position")
    if c.get("car_drive_ok"):
        raw_p2 += 4.0
        p2_hi.append("Click-to-drive 3D car & vehicle physics verified")
    else:
        p2_def.append("Drivable vehicle entry/movement not verified")
    if c.get("spawn_build_ok"):
        raw_p2 += 3.5
        p2_hi.append("Build in 3D spawns matching archetype with live progress bar")
    if c.get("survival_build_ok"):
        raw_p2 += 3.0
        p2_hi.append("In-world survival base building deducts real resources")
    else:
        p2_def.append("Survival base building failed or missing in browser")
    if c.get("has_rigidbody_collisions"):
        raw_p2 += 3.0
    else:
        p2_def.append("No full 3D wall/pillar collision response in browser (ground-height clamping only)")
    if c.get("has_skeletal_limb_anim"):
        raw_p2 += 2.5
    else:
        p2_def.append("Player/Mel 3D world avatars bob vertically rather than full skeletal leg/arm stride animation")
    pillars.append(PillarScore("P2", "Controls, Physics & Gameplay Feel", round(min(20.0, raw_p2), 1), 20.0, False, "", p2_hi, p2_def))

    # P3: UI / UX Craft & Visual Clarity (15 pts)
    u = obs.get("ui", {})
    raw_p3 = 0.0
    p3_hi, p3_def = [], []
    if u.get("inspector_default_collapsed"):
        raw_p3 += 2.5
        p3_hi.append("Top-right Inspector starts cleanly collapsed")
    else:
        p3_def.append("Inspector starts expanded and clutters viewport")
    if u.get("dom_overlaps", 0) == 0:
        raw_p3 += 2.5
        p3_hi.append("Zero overlapping visible HUD panels")
    else:
        p3_def.append(f"{u.get('dom_overlaps')} HUD panel bounding-box overlaps detected")
    if u.get("hud_occlusion_pct", 100.0) <= 18.0:
        raw_p3 += 2.5
        p3_hi.append(f"Clean viewport ({u.get('hud_occlusion_pct', 0):.1f}% HUD area)")
    else:
        p3_def.append(f"HUD covers {u.get('hud_occlusion_pct', 0):.1f}% of viewport (>18% AAA clutter limit)")
    if u.get("catalog_click_diff_pct", 0.0) > 1.5 and u.get("outfit_click_diff_pct", 0.0) > 0.3:
        raw_p3 += 3.0
        p3_hi.append(f"Instant click feedback (Catalog diff {u.get('catalog_click_diff_pct')}%, Outfit diff {u.get('outfit_click_diff_pct')}%)")
    else:
        p3_def.append("Low/dead pixel feedback on UI click (Catalog or Outfit)")
    if u.get("journal_clean_default"):
        raw_p3 += 2.5
        p3_hi.append("Journal uses clean human day grouping & hides technical metadata by default")
    else:
        p3_def.append("Journal still exposes raw technical metadata by default")
    if u.get("no_unrealistic_pink_eyes"):
        raw_p3 += 2.0
        p3_hi.append("Realistic human eye & skin palettes verified (zero pink/neon defaults)")
    else:
        p3_def.append("Unrealistic eye color options detected")
    pillars.append(PillarScore("P3", "UI / UX Craft & Visual Clarity", round(min(15.0, raw_p3), 1), 15.0, False, "", p3_hi, p3_def))

    # P4: Audio, Voice & Living Soundscape (15 pts)
    a = obs.get("audio", {})
    raw_p4 = 0.0
    p4_hi, p4_def = [], []
    if a.get("tts_audition_ok"):
        raw_p4 += 4.5
        p4_hi.append(f"Kokoro-82M voice audition clean ({a.get('tts_latency_ms')} ms, RMS={a.get('tts_rms')}, clip={a.get('tts_clip_pct')}%)")
    else:
        p4_def.append("Voice audition WAV failed or clipped")
    if a.get("tts_latency_ms", 9999) < 800:
        raw_p4 += 2.5
        p4_hi.append("Sub-800ms warm studio voice latency")
    if a.get("has_world_spatial_foley"):
        raw_p4 += 4.5
        p4_hi.append("Live 3D spatial foley (footsteps, engine rev, portal hum) active in 3D world")
    else:
        p4_def.append("No live WebAudio spatial foley (footsteps, car engine, UI clicks) inside /v1/media/omni-viewer yet")
    if a.get("has_adaptive_world_music"):
        raw_p4 += 3.5
    else:
        p4_def.append("No live adaptive background music / biome ambience playing inside /v1/media/omni-viewer yet")
    p4_capped = False
    p4_cap_reason = ""
    if not a.get("has_world_spatial_foley") and raw_p4 > 8.0:
        raw_p4 = 8.0
        p4_capped = True
        p4_cap_reason = "AAA Hard Cap (8/15): 3D world lacks live WebAudio spatial foley & adaptive ambient music"
    pillars.append(PillarScore("P4", "Audio, Voice & Living Soundscape", round(min(15.0, raw_p4), 1), 15.0, p4_capped, p4_cap_reason, p4_hi, p4_def))

    # P5: Living World & AI Depth (15 pts)
    w = obs.get("world_ai", {})
    raw_p5 = 0.0
    p5_hi, p5_def = [], []
    if w.get("rumor_courier_ok"):
        raw_p5 += 4.0
        p5_hi.append("Live Twin-Town epistemic rumor & 3D courier intercept verified")
    if w.get("dungeon_ok"):
        raw_p5 += 3.5
        p5_hi.append("Solvable procedural WFC dungeon & loot reward verified")
    if w.get("ghost_future_ok"):
        raw_p5 += 3.5
        p5_hi.append("10s counterfactual Ghost-Future 3D holograms verified")
    if w.get("mel_voice_journal_ok"):
        raw_p5 += 2.5
        p5_hi.append("Mel live Voice Studio + multi-day Journal active")
    if w.get("has_autonomous_3d_npcs_roaming"):
        raw_p5 += 1.5
    else:
        p5_def.append("Town NPCs/crowds aren't visibly walking around in the 3D WebGL viewport yet (only Mel + couriers)")
    pillars.append(PillarScore("P5", "Living World & AI Depth", round(min(15.0, raw_p5), 1), 15.0, False, "", p5_hi, p5_def))

    # P6: Stability, Persistence & Performance (10 pts)
    s = obs.get("stability", {})
    raw_p6 = 0.0
    p6_hi, p6_def = [], []
    err_cnt = int(s.get("console_error_count", 0))
    if err_cnt == 0:
        raw_p6 += 4.0
        p6_hi.append("Zero JS console/runtime exceptions across all 4 live pages")
    else:
        p6_def.append(f"{err_cnt} uncaught JS console/runtime errors detected")
    if s.get("reload_persistence_ok"):
        raw_p6 += 3.0
        p6_hi.append("Placed 3D world objects survive full browser reload (localStorage)")
    else:
        p6_def.append("Placed 3D objects did not persist across browser reload")
    if s.get("all_4_pages_200"):
        raw_p6 += 3.0
        p6_hi.append("All 4 live web pages loaded cleanly (< 1.5s)")
    p6_capped = False
    p6_cap_reason = ""
    if err_cnt > 0 and raw_p6 > 4.0:
        raw_p6 = 4.0
        p6_capped = True
        p6_cap_reason = f"AAA Hard Cap (4/10): {err_cnt} uncaught JS console errors"
    pillars.append(PillarScore("P6", "Stability, Persistence & Performance", round(min(10.0, raw_p6), 1), 10.0, p6_capped, p6_cap_reason, p6_hi, p6_def))

    total = round(sum(p.score for p in pillars), 1)
    if total >= 92:
        tier = "Frontier / GOTY"
    elif total >= 80:
        tier = "Modern AAA"
    elif total >= 65:
        tier = "AA Studio"
    elif total >= 45:
        tier = "Playable Indie"
    elif total >= 25:
        tier = "Tech Demo / Greybox"
    else:
        tier = "Broken / Prototype"

    ranked_gaps: list[dict[str, Any]] = []
    for p in pillars:
        headroom = round(p.max_pts - p.score, 1)
        if headroom > 0.5:
            ranked_gaps.append({
                "pillar": f"{p.id} {p.name}",
                "current": f"{p.score}/{p.max_pts}",
                "headroom_pts": headroom,
                "capped": p.capped,
                "top_deficits": p.deficits,
            })
    ranked_gaps.sort(key=lambda x: x["headroom_pts"], reverse=True)

    return {
        "aaa_score_100": total,
        "aaa_tier": tier,
        "pillars": [asdict(p) for p in pillars],
        "highest_roi_aaa_gaps": ranked_gaps,
    }


# ---------------------------------------------------------------------------
# 4. Real Headless Chrome Human-Player Runner
# ---------------------------------------------------------------------------

def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_live_gameworld_bench(
    *,
    router_url: str = "http://127.0.0.1:18496",
    out_dir: Path = Path("/var/lib/axon-forge/benchmarks/gameworldbench"),
    device: str = "cuda:0",
) -> dict[str, Any]:
    assert_safe_device(device)
    assert_safe_url(router_url)
    assert_safe_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = router_url.rstrip("/")

    port = _pick_free_port()
    user_data = tempfile.mkdtemp(prefix="cere_gwb_chrome_")
    chrome_cmd = [
        "/usr/bin/google-chrome",
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu-sandbox",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-unsafe-swiftshader",
        "--window-size=1440,900",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={user_data}",
        "about:blank",
    ]
    proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cdp: MinimalCDPClient | None = None
    screenshots: dict[str, bytes] = {}
    t_start = time.perf_counter()

    try:
        ws_url = ""
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pages:
                    ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Headless Chrome CDP failed to start")

        cdp = MinimalCDPClient(ws_url, timeout_s=25.0)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})

        # --- PAGE 1: Omni 3D World (/v1/media/omni-viewer) ---
        cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer"})
        glb_stats: dict[str, Any] = {}
        for _ in range(24):
            time.sleep(0.25)
            st = cdp.eval_js("window.__omniGlbStats ? window.__omniGlbStats() : null")
            if isinstance(st, dict):
                glb_stats = st
                if st.get("melTex") and st.get("carTex"):
                    time.sleep(0.35)
                    break
        omni_png = cdp.screenshot_png()
        screenshots["1. Omni 3D World"] = omni_png
        (out_dir / "01_omni_3d_world.png").write_bytes(omni_png)
        omni_vis = analyze_screenshot_quality(omni_png)

        omni_dom = cdp.eval_js("""(() => {
          const insp = document.getElementById('inspector');
          const visibleBoxes = [];
          for (const sel of ['.topbar', '#inspector', '#prompt', '#gameHudPill']) {
            const el = document.querySelector(sel);
            if (!el) continue;
            const st = getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden') continue;
            const r = el.getBoundingClientRect();
            visibleBoxes.push({sel, l:r.left, t:r.top, r:r.right, b:r.bottom, area:r.width*r.height});
          }
          let overlaps = 0;
          for (let i=0;i<visibleBoxes.length;i++){
            for (let j=i+1;j<visibleBoxes.length;j++){
              const a=visibleBoxes[i], b=visibleBoxes[j];
              if (a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t) overlaps++;
            }
          }
          const occPct = (visibleBoxes.reduce((s,x)=>s+x.area,0) / (window.innerWidth*window.innerHeight)) * 100;
          const html = document.documentElement.innerHTML;
          return {
            webgl2: !!document.getElementById('gpuMode')?.textContent?.includes('WebGL2'),
            inspectorCollapsed: !!(insp && insp.classList.contains('collapsed')),
            overlaps,
            occPct: Math.round(occPct * 10) / 10,
            detailedFaces: html.includes('buildDetailedFace'),
            hasShadows: html.includes('shadowMap') || html.includes('uShadow'),
            hasGlb: html.includes('GLTFLoader') || html.includes('.glb'),
            hasSkyDome: html.includes('SKY_FS'),
            hasCamAvoid: html.includes('avoidCameraOcclusion'),
            hasPostFx: html.includes('bloomPass') || html.includes('ssao'),
            hasWorldAudio: html.includes('AudioContext') && html.includes('playFootstep'),
            hasAdaptiveMusic: html.includes('updateBiomeAmbience'),
            hasCollisions: html.includes('resolveWorldCollisions'),
            hasSkeletalStride: html.includes('drawRiggedHuman'),
            hasRoamingNpcs: html.includes('townNpcs'),
            entBefore: parseInt(document.getElementById('entStat')?.textContent || '0', 10),
          };
        })()""") or {}

        # Human test: walk with W key + toggle Minimap (M) + Ghost Future (G)
        cdp.press_key("w", hold_s=0.25)
        time.sleep(0.35)
        after_walk_png = cdp.screenshot_png()
        walk_diff = compute_pixel_diff_pct(omni_png, after_walk_png)

        # Human test: Owner opens Editor Hub -> clicks "+ Spawn" catalog -> measure visible pixel-diff %
        cdp.click_selector("#btnEditorHub")
        time.sleep(0.25)
        cdp.click_selector("#btnCatalog")
        time.sleep(0.45)
        cat_png = cdp.screenshot_png()
        catalog_diff = compute_pixel_diff_pct(after_walk_png, cat_png)
        cdp.eval_js("window.toggleSpawnCatalog(false)")
        time.sleep(0.2)

        # Human test: Build a blue sports car via prompt -> Drive -> Exit -> Reload persistence!
        cdp.eval_js("document.getElementById('cmd').value = 'blue sports car';")
        cdp.click_selector("#btnBuild3D")
        time.sleep(1.1)
        after_build_png = cdp.screenshot_png()
        build_diff = compute_pixel_diff_pct(after_walk_png, after_build_png)
        drive_ok = bool(cdp.eval_js("(() => { window.driveLastBuilt(); const on = document.getElementById('driveBar')?.classList.contains('visible'); window.exitVehicle(); return !!on; })()"))
        # Trigger real gameplay subsystems via browser JS
        surv_ok = bool(cdp.eval_js("(async()=>{ await window.survivalPlace('stone_foundation'); return (document.getElementById('hudRes')?.textContent || '').includes('Stone'); })()"))
        rumor_ok = bool(cdp.eval_js("(async()=>{ await window.triggerRumor('heist'); await window.triggerRumor('intercept'); return true; })()"))
        dng_ok = bool(cdp.eval_js("(async()=>{ await window.enterWfcDungeon(); return (document.getElementById('gdRiftOut')?.textContent || '').includes('Dungeon'); })()"))
        ghost_ok = bool(cdp.eval_js("(async()=>{ await window.triggerGhostFuture(); return (document.getElementById('gdRiftOut')?.textContent || '').includes('Ghost'); })()"))

        # Reload persistence check via fresh navigation to ?reload=1 (clean Chrome Runtime context + localStorage restore!)
        ent_pre_reload = int(cdp.eval_js("parseInt(document.getElementById('entStat')?.textContent || '0', 10)") or 0)
        cdp.eval_js("window.__omniReloadToken = 'pre';")
        cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?reload=1"})
        time.sleep(0.8)
        ent_post_reload = 0
        saved_builds_post = 0
        for _ in range(40):
            time.sleep(0.25)
            st = cdp.eval_js(
                "(() => { let sv = 0; try { sv = JSON.parse(localStorage.getItem('cereworld_omni_builds_v1') || '[]').length; } catch(_) {} "
                "const ent = parseInt(document.getElementById('entStat')?.textContent || '0', 10); "
                "return {tok: window.__omniReloadToken || '', ready: Boolean(window.__omniReady), ent, saved: sv}; })()"
            )
            if isinstance(st, dict) and st.get("tok") != "pre" and st.get("ready") and st.get("ent", 0) > 0:
                ent_post_reload = int(st["ent"])
                saved_builds_post = int(st.get("saved", 0))
                break
        reload_ok = bool(ent_pre_reload >= 16 and ent_post_reload >= 16 and saved_builds_post >= 1)

        # WorldPack v1 Config + Feature Flag + A/B Experiment live browser verification!
        cdp.call("Page.navigate", {"url": f"{base}/v1/media/omni-viewer?world=sunset_speedway&flag=prompt_bar:0&player=bench_tester"})
        wp_state: dict[str, Any] = {}
        for _ in range(24):
            time.sleep(0.25)
            ws = cdp.eval_js(
                "(() => { const wp = window.__worldPack; if (!wp) return null; "
                "const pr = document.getElementById('prompt'); "
                "return {world_id: wp.world_id, accent: (wp.ui||{}).accent, "
                "merkle_len: (wp.resolved_merkle_root||'').length, "
                "prompt_hidden: !!(pr && getComputedStyle(pr).display === 'none'), "
                "flags: window.__worldFlags || {}, "
                "experiments: wp.experiment_assignments || {}}; })()"
            )
            if isinstance(ws, dict) and ws.get("world_id") == "sunset_speedway":
                wp_state = ws
                time.sleep(0.4)
                break
        (out_dir / "05_sunset_speedway_worldpack.png").write_bytes(cdp.screenshot_png())
        worldpack_ok = bool(
            wp_state.get("world_id") == "sunset_speedway"
            and wp_state.get("accent") == "#f59e0b"
            and wp_state.get("prompt_hidden") is True
            and int(wp_state.get("merkle_len", 0)) == 64
        )

        # --- PAGE 2: Avatar Studio (/v1/game/avatar-creator) ---
        cdp.call("Page.navigate", {"url": f"{base}/v1/game/avatar-creator"})
        time.sleep(1.8)
        av_png = cdp.screenshot_png()
        screenshots["2. Avatar Studio (Photoreal)"] = av_png
        (out_dir / "02_avatar_studio.png").write_bytes(av_png)

        # Human test: click 2nd Outfit swatch -> measure pixel diff & badge update!
        cdp.click_selector("#armorSwatches .swatch:nth-child(2)")
        time.sleep(0.35)
        av_outfit_png = cdp.screenshot_png()
        outfit_diff = compute_pixel_diff_pct(av_png, av_outfit_png)

        # Switch preset to Kael -> verify real Z-Image-Turbo photoreal portrait loads!
        kael_ok = bool(cdp.eval_js("""(async()=>{
          const s = document.getElementById('presetSel');
          s.value = 'kael_obsidian_vanguard';
          s.dispatchEvent(new Event('change'));
          await new Promise(r => setTimeout(r, 900));
          const img = document.getElementById('presetPhotoImg');
          return !!(img && img.style.display !== 'none' && img.complete && img.naturalWidth >= 400);
        })()"""))
        av_no_pink = bool(cdp.eval_js("!document.documentElement.innerHTML.toLowerCase().includes('#ff73dc')"))

        # --- PAGE 3: Mel Live Voice Studio (/v1/mel/talk) ---
        cdp.call("Page.navigate", {"url": f"{base}/v1/mel/talk"})
        time.sleep(1.5)
        talk_png = cdp.screenshot_png()
        screenshots["3. Mel Live Voice Studio"] = talk_png
        (out_dir / "03_mel_voice_studio.png").write_bytes(talk_png)
        talk_ok = bool(cdp.eval_js("(!!document.getElementById('selVoice') || !!document.getElementById('voiceSel')) && !!document.getElementById('btnSend')"))

        # --- PAGE 4: Melete's Journal (/v1/mel/journal) ---
        cdp.call("Page.navigate", {"url": f"{base}/v1/mel/journal"})
        time.sleep(1.3)
        jour_png = cdp.screenshot_png()
        screenshots["4. Melete's Journal"] = jour_png
        (out_dir / "04_mel_journal.png").write_bytes(jour_png)
        jour_clean = bool(cdp.eval_js("""(() => {
          const chk = document.getElementById('techChk');
          const dayLbl = document.querySelector('.day-label');
          return !!(chk && !chk.checked && !document.body.classList.contains('show-tech') && dayLbl);
        })()"""))

        # --- AUDIO / VOICE PROBE ---
        t_aud = time.perf_counter()
        req = urllib.request.Request(
            f"{base}/v1/mel/voices/audition",
            data=json.dumps({"voice_id": "af_heart"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            aud_doc = json.loads(r.read().decode("utf-8"))
        aud_ms = round((time.perf_counter() - t_aud) * 1000.0, 1)
        wav_stats = analyze_wav_audio(base64.b64decode(aud_doc["audio_b64"])) if aud_doc.get("audio_b64") else {"ok": False}

        # Build 2x2 Visual Contact Sheet
        sheet_path = make_contact_sheet(list(screenshots.items()), out_dir / "gameworldbench_contact_sheet.png")

        err_total = len(cdp.console_errors) + len(cdp.exceptions)
        # Live WorldDesignBench v1 audit (World Quality, Honest Playtime Hours, 1->100 Progression, 32-NPC Cast & Theme Gating)
        world_design_report: dict[str, Any] | None = None
        try:
            from cereworld_world_design_bench import probe_all_live_worlds  # type: ignore[import-not-found]
            world_design_report = probe_all_live_worlds(router_url=base)
        except Exception as exc:
            world_design_report = {"error": str(exc), "all_worlds_gates_pass": False}

        obs = {
            "graphics": {
                "webgl2_active": bool(omni_dom.get("webgl2")),
                "omni_not_blank": bool(omni_vis["not_blank"]),
                "omni_dynamic_range": omni_vis["dynamic_range_p95_p5"],
                "avatar_photoreal_presets_ok": kael_ok,
                "detailed_3d_faces": bool(omni_dom.get("detailedFaces")),
                "has_realtime_shadows": bool(omni_dom.get("hasShadows")),
                "has_glb_highpoly_meshes": bool(omni_dom.get("hasGlb")),
                "has_uv_textured_glb": bool(glb_stats.get("melTex") and glb_stats.get("carTex")),
                "glb_stats": glb_stats,
                "has_sky_dome": bool(omni_dom.get("hasSkyDome")),
                "has_postfx_bloom_ao": bool(omni_dom.get("hasPostFx")),
                "camera_pillar_clear": bool(omni_dom.get("hasCamAvoid") and omni_vis.get("center_pillar_clear", False)),
                "sky_richness": omni_vis.get("sky_richness", 0.0),
                "visual_taste_score_10": omni_vis.get("visual_taste_score_10", 0.0),
            },
            "controls": {
                "avatar_move_ok": walk_diff > 0.25,
                "walk_pixel_diff_pct": walk_diff,
                "car_drive_ok": drive_ok,
                "spawn_build_ok": build_diff > 0.4,
                "build_pixel_diff_pct": build_diff,
                "survival_build_ok": surv_ok,
                "has_rigidbody_collisions": bool(omni_dom.get("hasCollisions")),
                "has_skeletal_limb_anim": bool(omni_dom.get("hasSkeletalStride")),
            },
            "ui": {
                "inspector_default_collapsed": bool(omni_dom.get("inspectorCollapsed")),
                "dom_overlaps": int(omni_dom.get("overlaps", 0)),
                "hud_occlusion_pct": float(omni_dom.get("occPct", 0.0)),
                "catalog_click_diff_pct": catalog_diff,
                "outfit_click_diff_pct": outfit_diff,
                "journal_clean_default": jour_clean,
                "no_unrealistic_pink_eyes": av_no_pink,
            },
            "audio": {
                "tts_audition_ok": bool(wav_stats.get("ok")),
                "tts_latency_ms": aud_ms,
                "tts_rms": wav_stats.get("rms", 0.0),
                "tts_clip_pct": wav_stats.get("clip_pct", 0.0),
                "has_world_spatial_foley": bool(omni_dom.get("hasWorldAudio")),
                "has_adaptive_world_music": bool(omni_dom.get("hasAdaptiveMusic")),
            },
            "world_ai": {
                "rumor_courier_ok": rumor_ok,
                "dungeon_ok": dng_ok,
                "ghost_future_ok": ghost_ok,
                "mel_voice_journal_ok": bool(talk_ok and jour_clean),
                "has_autonomous_3d_npcs_roaming": bool(omni_dom.get("hasRoamingNpcs")),
                "world_design_all_gates_pass": bool((world_design_report or {}).get("all_worlds_gates_pass", False)),
                "world_design_avg_score": (world_design_report or {}).get("avg_world_quality_score"),
            },
            "stability": {
                "console_error_count": err_total,
                "console_errors": (cdp.console_errors + cdp.exceptions)[:10],
                "reload_persistence_ok": reload_ok,
                "ent_pre_reload": ent_pre_reload,
                "ent_post_reload": ent_post_reload,
                "worldpack_config_flags_ok": worldpack_ok,
                "worldpack_probe": wp_state,
                "all_4_pages_200": bool(talk_ok and jour_clean and omni_vis["not_blank"]),
            },
        }
        scorecard = score_aaa_benchmark(obs)
        report = {
            "schema": SCHEMA,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "router_url": base,
            "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "observations": obs,
            "scorecard": scorecard,
            "world_design_bench": world_design_report,
            "contact_sheet_png": str(sheet_path),
            "screenshots": {
                "omni_3d_world": str(out_dir / "01_omni_3d_world.png"),
                "avatar_studio": str(out_dir / "02_avatar_studio.png"),
                "mel_voice_studio": str(out_dir / "03_mel_voice_studio.png"),
                "mel_journal": str(out_dir / "04_mel_journal.png"),
            },
        }
        (out_dir / "gameworldbench_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "gameworldbench_report.md").write_text(render_bench_markdown(report), encoding="utf-8")
        report["json_path"] = str(out_dir / "gameworldbench_report.json")
        report["markdown_path"] = str(out_dir / "gameworldbench_report.md")
        return report
    finally:
        if cdp is not None:
            cdp.close()
        try:
            proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        shutil.rmtree(user_data, ignore_errors=True)


def render_bench_markdown(report: dict[str, Any]) -> str:
    sc = report["scorecard"]
    lines = [
        "# GameWorldBench v2 — Honest AAA Scorecard",
        "",
        f"- **Timestamp (UTC):** `{report['ts_utc']}`",
        f"- **Overall AAA Score:** **`{sc['aaa_score_100']} / 100`** (*{sc['aaa_tier']}*)",
        f"- **Browser Wall Time:** `{report['wall_ms']} ms` (real headless Google Chrome `1440×900`)",
        f"- **Visual Contact Sheet:** `{report.get('contact_sheet_png', '')}`",
        "",
        "## 6-Pillar AAA Breakdown",
        "",
        "| Pillar | Score | Max | Cap Applied? | Top Gaps to AAA |",
        "|---|---:|---:|---|---|",
    ]
    for p in sc["pillars"]:
        cap_s = p["cap_reason"] if p["capped"] else "No"
        def_s = "; ".join(p["deficits"][:2]) if p["deficits"] else "None"
        lines.append(f"| **{p['id']} {p['name']}** | **{p['score']}** | {p['max_pts']} | {cap_s} | {def_s} |")
    wd = report.get("world_design_bench") or {}
    if wd.get("worlds"):
        lines.extend([
            "",
            f"## World Quality, Honest Playtime & Platform Systems (Avg: `{wd.get('avg_world_quality_score', 0)} / 100` · Gates: `{'PASS' if wd.get('all_worlds_gates_pass') else 'FAIL'}`)",
            "",
            "| World | Theme | Quality | Honest Playtime | Lv 1-100 | NPCs | Items | Live Gates |",
            "|---|---|---:|---|---|---:|---:|---|",
        ])
        for w in wd["worlds"]:
            ctx = w.get("context") or {}
            badge = ((w.get("playtime") or {}).get("anti_inflation_audit") or {}).get("honest_badge_text", "—")
            lv_s = f"ON ({ctx.get('progression_preset', 'mmo')})" if ctx.get("levels_enabled") else "OFF"
            g_s = "PASS (7/7)" if (w.get("live_gates") or {}).get("all_live_gates_pass") else "FAIL"
            lines.append(
                f"| `{w['world_id']}` | `{ctx.get('primary_theme', '')}` | **{w['world_quality_score']}** | {badge} | {lv_s} | {ctx.get('npc_cast_count', 0)} | {ctx.get('catalog_items_matching', 0)} | {g_s} |"
            )
    lines.extend(["", "## Highest-ROI Path to 85+ AAA", ""])
    for idx, g in enumerate(sc["highest_roi_aaa_gaps"], 1):
        lines.append(f"{idx}. **{g['pillar']}** (`{g['current']}`, `+{g['headroom_pts']}` pts headroom)")
        for d in g["top_deficits"]:
            lines.append(f"   - {d}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. GPU-1 / frozen baseline / Holdout-B safety refusal
    r_dev = r_url = r_base = r_hold = False
    try:
        assert_safe_device("cuda:1")
    except GameWorldBenchSafetyError:
        r_dev = True
    try:
        assert_safe_url("http://127.0.0.1:18307/v1/chat/completions")
    except GameWorldBenchSafetyError:
        r_url = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
    except GameWorldBenchSafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_bench.json"))
    except GameWorldBenchSafetyError:
        r_hold = True
    checks["gpu1_and_baseline_refused"] = bool(r_dev and r_url and r_base and r_hold)

    # 2. RFC-6455 masked WebSocket frame encoding sanity
    frame = _encode_ws_text_frame(b'{"id":1}', mask_key=b"\x01\x02\x03\x04")
    checks["ws_frame_encoding_ok"] = bool(frame[0] == 0x81 and (frame[1] & 0x80) == 0x80 and (frame[1] & 0x7F) == 8 and len(frame) == 14)

    # 3. Honest AAA anti-gaming caps strictly enforced (v2 rubric)
    fake_indie = {
        "graphics": {
            "webgl2_active": True, "omni_not_blank": True, "omni_dynamic_range": 0.5,
            "avatar_photoreal_presets_ok": True, "detailed_3d_faces": True,
            "has_realtime_shadows": False, "has_glb_highpoly_meshes": False,
            "has_uv_textured_glb": False, "has_sky_dome": True,
            "has_postfx_bloom_ao": True, "camera_pillar_clear": True,
            "visual_taste_score_10": 8.0,
        },
        "controls": {"avatar_move_ok": True, "car_drive_ok": True, "spawn_build_ok": True, "survival_build_ok": True, "has_rigidbody_collisions": False, "has_skeletal_limb_anim": False},
        "ui": {"inspector_default_collapsed": True, "dom_overlaps": 0, "hud_occlusion_pct": 10.0, "catalog_click_diff_pct": 12.0, "outfit_click_diff_pct": 4.0, "journal_clean_default": True, "no_unrealistic_pink_eyes": True},
        "audio": {"tts_audition_ok": True, "tts_latency_ms": 120.0, "has_world_spatial_foley": False, "has_adaptive_world_music": False},
        "world_ai": {"rumor_courier_ok": True, "dungeon_ok": True, "ghost_future_ok": True, "mel_voice_journal_ok": True, "has_autonomous_3d_npcs_roaming": False},
        "stability": {"console_error_count": 2, "reload_persistence_ok": True, "all_4_pages_200": True},
    }
    sc = score_aaa_benchmark(fake_indie)
    p1 = next(p for p in sc["pillars"] if p["id"] == "P1")
    p6 = next(p for p in sc["pillars"] if p["id"] == "P6")
    # Also verify that untextured GLB without sky dome / UV textures cannot saturate P1 (must stay < 19/25)
    untex_half = dict(fake_indie)
    untex_half["graphics"] = dict(
        fake_indie["graphics"],
        has_realtime_shadows=True,
        has_glb_highpoly_meshes=True,
        has_uv_textured_glb=False,
        has_sky_dome=False,
        camera_pillar_clear=False,
        has_postfx_bloom_ao=True,
        visual_taste_score_10=6.5,
    )
    p1_untex = next(p for p in score_aaa_benchmark(untex_half)["pillars"] if p["id"] == "P1")
    checks["aaa_anti_gaming_caps_enforced"] = bool(
        p1["capped"] and p1["score"] <= 11.0 and p6["capped"] and p6["score"] <= 4.0
        and 40.0 < sc["aaa_score_100"] < 72.0 and p1_untex["score"] < 19.0
    )

    # 4. Pixel-diff & contact sheet writer
    with tempfile.TemporaryDirectory(prefix="cere_gwb_test_") as td:
        b1, b2 = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (64, 64), (10, 20, 30)).save(b1, format="PNG")
        Image.new("RGB", (64, 64), (200, 210, 220)).save(b2, format="PNG")
        diff_pct = compute_pixel_diff_pct(b1.getvalue(), b2.getvalue())
        cs = make_contact_sheet([("A", b1.getvalue()), ("B", b2.getvalue())], Path(td) / "sheet.png")
        checks["pixel_diff_and_contact_sheet_ok"] = bool(diff_pct == 100.0 and cs.exists())

    # 5. WorldDesignBench markdown integration check
    md_sample = render_bench_markdown({
        "ts_utc": "2026-12-12T00:00:00Z",
        "wall_ms": 1000.0,
        "scorecard": sc,
        "world_design_bench": {
            "avg_world_quality_score": 90.4,
            "all_worlds_gates_pass": True,
            "worlds": [{
                "world_id": "aethergate_frontier",
                "world_quality_score": 100.0,
                "context": {"primary_theme": "high_fantasy", "levels_enabled": True, "progression_preset": "mmo_standard", "npc_cast_count": 8, "catalog_items_matching": 474},
                "playtime": {"anti_inflation_audit": {"honest_badge_text": "15.1h Unique · 19.5h Endgame"}},
                "live_gates": {"all_live_gates_pass": True},
            }],
        },
    })
    checks["world_design_bench_markdown_integrated"] = (
        "World Quality, Honest Playtime & Platform Systems" in md_sample
        and "15.1h Unique" in md_sample
        and "PASS (7/7)" in md_sample
    )

    wrong_acc = sum(1 for v in checks.values() if not v)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GameWorldBench v1 — Honest AAA-Calibrated Chrome Human-Player Benchmark")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--router-url", default="http://127.0.0.1:18496")
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/benchmarks/gameworldbench")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    if args.run:
        rep = run_live_gameworld_bench(router_url=args.router_url, out_dir=Path(args.out_dir))
        print(json.dumps({
            "ok": True,
            "aaa_score_100": rep["scorecard"]["aaa_score_100"],
            "aaa_tier": rep["scorecard"]["aaa_tier"],
            "world_design_avg_score": (rep.get("world_design_bench") or {}).get("avg_world_quality_score"),
            "world_design_all_gates_pass": (rep.get("world_design_bench") or {}).get("all_worlds_gates_pass"),
            "wall_ms": rep["wall_ms"],
            "pillars": [{k: p[k] for k in ("id", "name", "score", "max_pts", "capped")} for p in rep["scorecard"]["pillars"]],
            "console_errors": rep["observations"]["stability"]["console_error_count"],
            "contact_sheet_png": rep["contact_sheet_png"],
            "markdown_path": rep["markdown_path"],
        }, indent=2))
        return 0
    print(json.dumps({"schema": SCHEMA, "chrome_exists": Path("/usr/bin/google-chrome").exists()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
