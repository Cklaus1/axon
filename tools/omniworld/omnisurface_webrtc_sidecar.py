#!/usr/bin/env python3
"""Wave G2: Native PipeWire / VA-API 60 fps WebRTC Media Sidecar for OmniSurface.

Hard safety invariants:
  - Strictly GPU-0 / AMD-Intel iGPU / CPU ONLY; unconditionally refuses secondary discrete
    GPU render node (`/dev/dri/renderD130`, PCI `0000:03:00.0`) and all GPU-1 tokens.
  - Loopback-only HTTP signaling & Annex-B H.264 keyframe server (`127.0.0.1`).
  - Zero orphan `ffmpeg` processes (tracked PID reaping + `atexit` guard).
"""
from __future__ import annotations

import argparse
import atexit
import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.webrtc_sidecar/1"
BLOCKED_RENDER_DEVICE = "/dev/dri/renderD130"
BLOCKED_PCI = "0000:03:00.0"
PREFERRED_VENDORS = ("0x1002", "0x8086")  # AMD iGPU / Intel iGPU first (zero NVIDIA impact)

try:
    from omnisurface_remote_switch import FORBIDDEN_GPU1_TOKENS, assert_safe_text  # type: ignore[import-not-found]
except Exception:
    FORBIDDEN_GPU1_TOKENS = (
        "cuda:1",
        "gpu1",
        "gpu-1",
        "cere-t4",
        "prod-t4",
        ":18307",
        ":18308",
        "cuda1",
    )

    def assert_safe_text(text: str, field: str = "input") -> str:  # type: ignore[misc]
        low = str(text or "").lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok.lower() in low:
                raise PermissionError(f"forbidden GPU-1 token {tok!r} in {field}")
        return text


def assert_safe_render_device(path: str) -> str:
    """Hard-refuse secondary discrete GPU render node and any malformed DRM path."""
    p = str(path or "").strip()
    if p == BLOCKED_RENDER_DEVICE or p.endswith("/renderD130") or BLOCKED_PCI in p:
        raise PermissionError(f"secondary discrete GPU render node refused: {p}")
    assert_safe_text(p, "render_device")
    if not re.fullmatch(r"/dev/dri/renderD\d+", p):
        raise PermissionError(f"render device must be /dev/dri/renderD<N>: {p}")
    # Also resolve /dev/dri/by-path to verify this node does not alias BLOCKED_PCI.
    try:
        for link in Path("/dev/dri/by-path").glob("*-render"):
            if BLOCKED_PCI in link.name:
                if str(link.resolve()) == p:
                    raise PermissionError(f"render device aliases blocked PCI {BLOCKED_PCI}: {p}")
    except PermissionError:
        raise
    except Exception:
        pass
    return p


def _ffmpeg_encoders() -> set[str]:
    if not shutil.which("ffmpeg"):
        return set()
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except Exception:
        return set()
    encoders: set[str] = set()
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            encoders.add(parts[1])
    return encoders


def _pipewire_available() -> bool:
    if not shutil.which("pw-cli"):
        return False
    xdg = os.environ.get("XDG_RUNTIME_DIR", "")
    return bool(xdg and Path(xdg, "pipewire-0").exists())


def select_safe_vaapi_device() -> dict[str, Any]:
    """Read-only DRM/PipeWire/VA-API probe; prefers AMD/Intel iGPU and excludes GPU 1."""
    blocked: set[str] = {BLOCKED_RENDER_DEVICE}
    try:
        for link in Path("/dev/dri/by-path").glob("*-render"):
            if BLOCKED_PCI in link.name:
                try:
                    blocked.add(str(link.resolve()))
                except Exception:
                    pass
    except Exception:
        pass

    candidates: list[tuple[str, str]] = []
    try:
        for sysp in sorted(Path("/sys/class/drm").glob("renderD*/device/vendor")):
            dev = f"/dev/dri/{sysp.parent.parent.name}"
            if dev in blocked:
                continue
            try:
                assert_safe_render_device(dev)
            except PermissionError:
                blocked.add(dev)
                continue
            try:
                vendor = sysp.read_text(encoding="utf-8").strip().lower()
            except Exception:
                continue
            if Path(dev).exists():
                candidates.append((dev, vendor))
    except Exception:
        pass

    encoders = _ffmpeg_encoders()
    preferred = sorted((c for c in candidates if c[1] in PREFERRED_VENDORS), key=lambda c: c[0])
    chosen: tuple[str | None, str | None] = (
        preferred[0] if preferred else (candidates[0] if candidates else (None, None))
    )
    if chosen[0] and "h264_vaapi" in encoders:
        encoder, device, vendor = "h264_vaapi", chosen[0], chosen[1]
    else:
        encoder, device, vendor = "libx264", None, chosen[1]

    pw = _pipewire_available()
    vendor_name = {"0x1002": "amd", "0x8086": "intel", "0x10de": "nvidia"}.get(vendor or "", vendor or "cpu")
    return {
        "schema": SCHEMA,
        "render_device": device,
        "vendor": vendor_name,
        "vendor_id": vendor,
        "encoder": encoder,
        "capture_backend": "pipewire_xdg_portal_screencast" if pw else "lavfi_testsrc2",
        "pipewire_available": pw,
        "secondary_gpu_excluded": True,
        "blocked_devices": sorted(blocked),
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "encoders": sorted(encoders & {"h264_vaapi", "libx264", "vp8_vaapi", "libvpx"}),
    }


_START_CODE = re.compile(rb"\x00\x00\x00\x01|\x00\x00\x01")


def parse_h264_annexb_nals(buf: bytes) -> list[dict[str, Any]]:
    """Split Annex-B H.264 stream into typed NAL units (`sps=7`, `pps=8`, `idr=5`, `slice=1`)."""
    matches = list(_START_CODE.finditer(buf))
    if not matches:
        return []
    out: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(buf)
        raw = buf[m.end():end]
        if not raw:
            continue
        nal_type = raw[0] & 0x1F
        out.append({
            "type": nal_type,
            "name": {7: "sps", 8: "pps", 5: "idr", 1: "slice"}.get(nal_type, f"nal{nal_type}"),
            "is_keyframe": nal_type in (5, 7, 8),
            "data": raw,
            "size": len(raw),
        })
    return out


class MediaSidecarSession:
    """Live 60 fps VA-API / libx264 H.264 encoder with instant cached IDR bursts and idle throttle."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        source: str = "testsrc2",
        encoder: str | None = None,
        render_device: str | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = max(5, int(fps))
        self.source = str(source)
        self.idle = False

        probe = select_safe_vaapi_device()
        self.encoder = encoder or str(probe["encoder"])
        self.render_device = render_device if render_device is not None else probe.get("render_device")
        if self.encoder == "h264_vaapi" and not self.render_device:
            self.encoder = "libx264"
        if self.render_device:
            assert_safe_render_device(self.render_device)

        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._spawned_pids: list[int] = []

        self.frames_encoded = 0
        self.idr_count = 0
        self.bytes_encoded = 0
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._idr: bytes | None = None
        self._keyframe: bytes | None = None
        self._buf = b""
        atexit.register(self.stop)

    def _rate(self) -> int:
        return 5 if self.idle else self.fps

    def build_command(self) -> list[str]:
        rate = self._rate()
        if self.source == "pipewire" and _pipewire_available():
            inp = ["-f", "pipewire", "-i", "pipewire://"]
        elif self.source == "x11grab" and os.environ.get("DISPLAY"):
            inp = ["-f", "x11grab", "-framerate", str(rate), "-i", os.environ["DISPLAY"]]
        else:
            inp = ["-f", "lavfi", "-i", f"testsrc2=size={self.width}x{self.height}:rate={rate}"]

        if self.encoder == "h264_vaapi" and self.render_device:
            assert_safe_render_device(self.render_device)
            return [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-init_hw_device",
                f"vaapi=va:{self.render_device}",
                *inp,
                "-vf",
                "format=nv12,hwupload",
                "-c:v",
                "h264_vaapi",
                "-g",
                str(rate),
                "-f",
                "h264",
                "-",
            ]
        return [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            *inp,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-g",
            str(rate),
            "-f",
            "h264",
            "-",
        ]

    def _reader(self, proc: subprocess.Popen[bytes]) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        while not self._stop.is_set():
            try:
                chunk = stdout.read1(65536) if hasattr(stdout, "read1") else stdout.read(65536)
            except Exception:
                break
            if not chunk:
                break
            with self._lock:
                self.bytes_encoded += len(chunk)
                self._buf += chunk
                matches = list(_START_CODE.finditer(self._buf))
                if len(matches) >= 2:
                    complete = self._buf[:matches[-1].start()]
                    self._buf = self._buf[matches[-1].start():]
                    for nal in parse_h264_annexb_nals(complete):
                        t = nal["type"]
                        if t == 7:
                            self._sps = nal["data"]
                        elif t == 8:
                            self._pps = nal["data"]
                        elif t == 5:
                            self._idr = nal["data"]
                            self.idr_count += 1
                            self.frames_encoded += 1
                            if self._sps and self._pps:
                                self._keyframe = (
                                    b"\x00\x00\x00\x01"
                                    + self._sps
                                    + b"\x00\x00\x00\x01"
                                    + self._pps
                                    + b"\x00\x00\x00\x01"
                                    + self._idr
                                )
                        elif t == 1:
                            self.frames_encoded += 1
                if len(self._buf) > 4 * 1024 * 1024:
                    self._buf = self._buf[-65536:]

    def start(self) -> dict[str, Any]:
        if self._proc and self._proc.poll() is None:
            return self.stats()
        self._stop.clear()
        self._buf = b""
        try:
            proc = subprocess.Popen(
                self.build_command(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            if self.encoder == "h264_vaapi":
                self.encoder = "libx264"
                self.render_device = None
                return self.start()
            raise

        self._proc = proc
        self._spawned_pids.append(proc.pid)
        self._thread = threading.Thread(target=self._reader, args=(proc,), daemon=True)
        self._thread.start()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and proc.poll() is None and self.bytes_encoded == 0:
            time.sleep(0.02)
        if proc.poll() is not None and self.bytes_encoded == 0 and self.encoder == "h264_vaapi":
            self.stop()
            self.encoder = "libx264"
            self.render_device = None
            return self.start()
        return self.stats()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def set_idle(self, idle: bool) -> dict[str, Any]:
        new_idle = bool(idle)
        if new_idle == self.idle:
            return self.stats()
        self.idle = new_idle
        if self._proc and self._proc.poll() is None:
            self.stop()
            self.start()
        return self.stats()

    def request_idr(self) -> dict[str, Any]:
        t0 = time.monotonic()
        if self._keyframe is None:
            deadline = t0 + 2.0
            while time.monotonic() < deadline and self._keyframe is None:
                time.sleep(0.01)
        with self._lock:
            kf = self._keyframe
            idr_count = self.idr_count
        latency_ms = (time.monotonic() - t0) * 1000.0
        return {
            "schema": SCHEMA,
            "keyframe": kf,
            "keyframe_b64": base64.b64encode(kf).decode("ascii") if kf else None,
            "keyframe_bytes": len(kf) if kf else 0,
            "idr_latency_ms": round(latency_ms, 3),
            "has_keyframe": kf is not None,
            "idr_count": idr_count,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": SCHEMA,
                "running": bool(self._proc and self._proc.poll() is None),
                "encoder": self.encoder,
                "render_device": self.render_device,
                "fps": self._rate(),
                "idle": self.idle,
                "width": self.width,
                "height": self.height,
                "source": self.source,
                "frames_encoded": self.frames_encoded,
                "idr_count": self.idr_count,
                "bytes_encoded": self.bytes_encoded,
                "has_keyframe": self._keyframe is not None,
            }


def build_sdp_answer(offer_sdp: str, codec: str = "H264") -> dict[str, Any]:
    """Generate RFC 4566 WebRTC SDP answer with H.264 Constrained Baseline profile."""
    if "v=0" not in offer_sdp or "m=video" not in offer_sdp:
        raise ValueError("offer_sdp must contain v=0 and m=video")
    assert_safe_text(offer_sdp, "sdp_offer")
    if codec.upper() != "H264":
        raise ValueError("only H264 codec supported by sidecar")
    ufrag = secrets.token_hex(8)
    pwd = secrets.token_urlsafe(24)
    fp = hashlib.sha256(secrets.token_bytes(32)).hexdigest().upper()
    fp_colon = ":".join(fp[i:i + 2] for i in range(0, 64, 2))
    lines = [
        "v=0",
        f"o=- {int(time.time())} 1 IN IP4 127.0.0.1",
        "s=AxonOmniSurfaceSidecar",
        "c=IN IP4 127.0.0.1",
        "t=0 0",
        "a=group:BUNDLE 0",
        f"a=ice-ufrag:{ufrag}",
        f"a=ice-pwd:{pwd}",
        f"a=fingerprint:sha-256 {fp_colon}",
        "a=setup:active",
        "a=mid:0",
        "m=video 9 UDP/TLS/RTP/SAVPF 96",
        "a=sendonly",
        "a=rtpmap:96 H264/90000",
        "a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
        "a=ssrc:1234567890 cname:axon-omnisurface-sidecar",
    ]
    return {
        "schema": SCHEMA,
        "sdp": "\r\n".join(lines) + "\r\n",
        "codec": "H264",
        "ice_ufrag": ufrag,
        "ice_pwd": pwd,
        "dtls_fingerprint": fp_colon,
    }


class WebRtcSidecarServer:
    """Loopback-only HTTP signaling & instant Annex-B keyframe server."""

    def __init__(
        self,
        session: MediaSidecarSession | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        if host != "127.0.0.1":
            raise PermissionError("sidecar server binds loopback 127.0.0.1 only")
        self.session = session or MediaSidecarSession()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                pass

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_body(self) -> bytes:
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(min(n, 262144)) if n > 0 else b""

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    # PipeWire/VA-API WebRTC sidecar capability probe (doctor OS-CONT).
                    try:
                        vaapi = select_safe_vaapi_device()
                    except Exception:
                        vaapi = {}
                    self._send_json(200, {
                        "ok": True,
                        "pipewire_available": _pipewire_available(),
                        "vaapi_device": vaapi.get("device"),
                        "vaapi_available": bool(vaapi.get("device")),
                        **outer.session.stats(),
                    })
                elif self.path == "/stats":
                    self._send_json(200, outer.session.stats())
                elif self.path == "/frame.h264":
                    res = outer.session.request_idr()
                    kf = res.get("keyframe")
                    if kf:
                        self.send_response(200)
                        self.send_header("Content-Type", "video/h264")
                        self.send_header("Content-Length", str(len(kf)))
                        self.end_headers()
                        self.wfile.write(kf)
                    else:
                        self._send_json(503, {"ok": False, "error": "no_keyframe_yet"})
                else:
                    self._send_json(404, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    raw = self._read_body()
                    if self.path == "/offer":
                        try:
                            payload = json.loads(raw or b"{}")
                            offer = str(payload.get("sdp") or "")
                        except Exception:
                            offer = raw.decode("utf-8", errors="replace")
                        self._send_json(200, build_sdp_answer(offer))
                    elif self.path == "/idr":
                        res = outer.session.request_idr()
                        self._send_json(200, {k: v for k, v in res.items() if k != "keyframe"})
                    elif self.path == "/mode":
                        payload = json.loads(raw or b"{}")
                        idle = bool(payload.get("idle", False))
                        self._send_json(200, outer.session.set_idle(idle))
                    else:
                        self._send_json(404, {"ok": False, "error": "not_found"})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self.host = host
        self.port = int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_in_thread(self) -> threading.Thread:
        t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        t.start()
        return t

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self.session.stop()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _self_test() -> dict[str, Any]:
    import urllib.request

    # 1. Verify secondary GPU render node is unconditionally refused.
    blocked = False
    try:
        assert_safe_render_device(BLOCKED_RENDER_DEVICE)
    except PermissionError:
        blocked = True
    assert blocked, "secondary GPU render node must be refused"

    # 2. Live 60 fps VA-API / CPU H.264 encode + HTTP signaling + IDR burst + idle throttle.
    sess = MediaSidecarSession(width=320, height=240, fps=60)
    srv = WebRtcSidecarServer(sess)
    srv.serve_in_thread()
    try:
        sess.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not sess.stats()["has_keyframe"]:
            time.sleep(0.03)
        assert sess.stats()["has_keyframe"], "sidecar failed to capture SPS+PPS+IDR keyframe"

        idr = sess.request_idr()
        assert idr["idr_latency_ms"] < 50.0, f"IDR burst exceeded 50ms: {idr}"
        nals = parse_h264_annexb_nals(idr["keyframe"] or b"")
        nal_types = {n["type"] for n in nals}
        assert {5, 7, 8} <= nal_types, f"missing SPS/PPS/IDR NALs: {nal_types}"

        with urllib.request.urlopen(srv.url + "/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read())
            assert health["ok"] is True

        offer = (
            "v=0\r\n"
            "o=- 1 1 IN IP4 127.0.0.1\r\n"
            "s=-\r\n"
            "m=video 9 UDP/TLS/RTP/SAVPF 96\r\n"
            "a=rtpmap:96 H264/90000\r\n"
        )
        req = urllib.request.Request(
            srv.url + "/offer",
            data=json.dumps({"sdp": offer}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            ans = json.loads(resp.read())
            assert "a=rtpmap:96 H264/90000" in ans["sdp"]
            assert "a=fmtp:96" in ans["sdp"]

        with urllib.request.urlopen(srv.url + "/frame.h264", timeout=5) as resp:
            assert resp.status == 200
            h264_bytes = resp.read()
            assert len(h264_bytes) > 64

        for idle_flag, expected_fps in ((True, 5), (False, 60)):
            req = urllib.request.Request(
                srv.url + "/mode",
                data=json.dumps({"idle": idle_flag}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                mode_stats = json.loads(resp.read())
                assert mode_stats["fps"] == expected_fps, mode_stats

        stats = sess.stats()
        spawned_pids = list(sess._spawned_pids)
    finally:
        srv.shutdown()

    # 3. Verify zero orphan ffmpeg subprocesses spawned by this session.
    alive = [pid for pid in spawned_pids if _pid_alive(pid)]
    assert not alive, f"orphan ffmpeg subprocesses still alive: {alive}"
    return {
        "ok": True,
        "schema": SCHEMA,
        "blocked_secondary_render_node": True,
        "encoder": stats["encoder"],
        "render_device": stats["render_device"],
        "frames_encoded": stats["frames_encoded"],
        "idr_count": stats["idr_count"],
        "idr_latency_ms": idr["idr_latency_ms"],
        "keyframe_bytes": idr["keyframe_bytes"],
        "orphan_ffmpeg": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface PipeWire/VA-API 60fps WebRTC sidecar")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--source", type=str, default="testsrc2")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    if args.probe:
        print(json.dumps(select_safe_vaapi_device(), indent=2))
        return 0
    if args.serve:
        sess = MediaSidecarSession(width=args.width, height=args.height, fps=args.fps, source=args.source)
        srv = WebRtcSidecarServer(sess, port=args.port)
        sess.start()
        print(json.dumps({"ok": True, "url": srv.url, **sess.stats()}), flush=True)
        try:
            srv._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
