#!/usr/bin/env python3
"""
fusen_video_media_adapter.py -- Fail-closed video media adapter (GPU-0 fusen-local).

Decodes ``video_url`` parts into OpenAI-compatible content parts: a concise
header text part plus up to ``max_frames`` JPEG keyframes extracted via ffmpeg.
Also performs a best-effort audio extraction + local transcription attempt.

Safety invariants (fail-closed):
  * Hard refusal of prod GPU-1 endpoints / names / ports (:18307, :18308,
    'cuda:1', 'cere-t4', 'prod-t4') and frozen baseline refusal.
  * ``data:video/...;base64,`` URIs are decoded and validated with a size cap.
  * Local media URLs must resolve strictly inside /var/lib/axon-forge/media/
    ('..' path traversal is rejected).
  * Anything else raises ``VideoDecodeError`` so callers fail closed and the
    model can NEVER silently hallucinate on unreadable video.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Hard GPU-1 guard (fail-closed). NEVER touch prod GPU 1 endpoints from here.
# ---------------------------------------------------------------------------
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)

FROZEN_BASELINE_REFUSAL: str = (
    "frozen baseline: prod GPU-1 inference backends must never receive media "
    "decode workloads"
)

MEDIA_ROOT = Path("/var/lib/axon-forge/media")

_ALLOWED_MIME_TYPES: tuple[str, ...] = (
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-matroska",
    "video/ogg",
)

_DATA_URI_RE = re.compile(
    r"^data:(video/(?:mp4|webm|quicktime|x-matroska|ogg));base64,(?P<b64>.+)$",
    re.DOTALL,
)

_MAX_DATA_BYTES = 25_000_000

_FFMPEG_EXTRACT_TIMEOUT_S = 90
_FFPROBE_TIMEOUT_S = 15
_FFPROBE_FALLBACK_DURATION_S = 5.0


class VideoDecodeError(ValueError):
    """Raised (fail-closed) whenever a video_url cannot be safely decoded."""


def assert_not_gpu1(text: str) -> None:
    """Hard refusal guard: block any prod GPU-1 reference in media targets."""
    low = str(text).lower()
    for token in FORBIDDEN_GPU1_TOKENS:
        if token in low:
            raise VideoDecodeError(
                f"BLOCKED (fail-closed): GPU-1 backend reference {token!r} is "
                f"forbidden for media decode. {FROZEN_BASELINE_REFUSAL}."
            )


# ---------------------------------------------------------------------------
# URL acceptance / resolution (fail-closed)
# ---------------------------------------------------------------------------
def _decode_data_uri(url: str) -> bytes:
    m = _DATA_URI_RE.match(url)
    if not m:
        raise VideoDecodeError(
            "Rejected video_url: data URI must be data:video/"
            "(mp4|webm|quicktime|x-matroska|ogg);base64,<b64>"
        )
    try:
        raw = base64.b64decode(m.group("b64"), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VideoDecodeError(f"Malformed base64 video payload: {exc}") from exc
    if len(raw) > _MAX_DATA_BYTES:
        raise VideoDecodeError(
            f"Video payload too large: {len(raw)} bytes > {_MAX_DATA_BYTES} cap"
        )
    return raw


def _resolve_local_media_path(url: str) -> Path:
    """Resolve '/v1/media/files/<name>' style URLs strictly inside MEDIA_ROOT."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https", ""):
        raise VideoDecodeError(f"Unsupported video_url scheme: {parsed.scheme!r}")
    host = (parsed.netloc or "").lower()
    if host and host not in (
        "127.0.0.1:18496",
        "gpumaster.tail6765ef.ts.net",
    ):
        raise VideoDecodeError(f"Untrusted media host: {parsed.netloc!r}")
    path = parsed.path or ""
    prefix = "/v1/media/files/"
    if not path.startswith(prefix) or path == prefix:
        raise VideoDecodeError(f"video_url path is not a /v1/media/files entry: {path!r}")
    filename = path[len(prefix):]
    if ".." in filename or "\\" in filename:
        raise VideoDecodeError(f"Path traversal rejected in media filename: {filename!r}")
    candidate = (MEDIA_ROOT / filename).resolve()
    try:
        candidate.relative_to(MEDIA_ROOT.resolve())
    except ValueError as exc:
        raise VideoDecodeError(
            f"Resolved media path escapes {MEDIA_ROOT}: {candidate}"
        ) from exc
    if not candidate.is_file():
        raise VideoDecodeError(f"Media file not found: {candidate}")
    return candidate


# ---------------------------------------------------------------------------
# ffmpeg extraction helpers
# ---------------------------------------------------------------------------
def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise VideoDecodeError("ffmpeg/ffprobe not available on PATH; refusing to guess")


def _probe_duration(video_path: Path) -> float:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(video_path)],
            capture_output=True, timeout=_FFPROBE_TIMEOUT_S,
        )
        return max(0.1, float(proc.stdout.strip() or _FFPROBE_FALLBACK_DURATION_S))
    except Exception:
        return _FFPROBE_FALLBACK_DURATION_S  # fallback 5.0s


def _extract_keyframes(video_path: Path, workdir: Path, max_frames: int,
                       duration: float) -> list[Path]:
    fps = max(0.05, min(max_frames, 30) / duration)
    pattern = str(workdir / "frame_%03d.jpg")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", f"fps={fps:.6f},scale=512:-2",
         "-q:v", "4", pattern],
        capture_output=True, timeout=_FFMPEG_EXTRACT_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise VideoDecodeError(f"ffmpeg failed (rc={proc.returncode}): {proc.stderr[-300:]!r}")
    frames = sorted(workdir.glob("frame_*.jpg"))
    if not frames:
        raise VideoDecodeError("ffmpeg extracted 0 frames")
    if len(frames) > max_frames:  # keep evenly spaced subset
        step = len(frames) / max_frames
        frames = [frames[min(int(i * step), len(frames) - 1)] for i in range(max_frames)]
    return frames


def _extract_audio_info(video_path: Path, workdir: Path) -> tuple[str, str]:
    """Best-effort audio extraction + acoustic health metrics + local Whisper transcript; never fatal."""
    try:
        wav = workdir / "audio.wav"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
             "-f", "wav", str(wav)],
            capture_output=True, timeout=_FFMPEG_EXTRACT_TIMEOUT_S,
        )
        if proc.returncode != 0 or not wav.exists() or wav.stat().st_size <= 44:
            return "", ""
        raw_wav = wav.read_bytes()
        # Compact objective acoustic telemetry (loudness dBFS, peak, silence ratio) via stdlib wave/struct
        acoustic_note = ""
        try:
            import math, struct, wave
            with wave.open(str(wav), "rb") as wf:
                nframes = wf.getnframes()
                sr = wf.getframerate() or 16000
                if wf.getsampwidth() == 2 and nframes > 0:
                    pcm = wf.readframes(min(nframes, sr * 60))
                    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
                    if samples:
                        sq_sum = sum(s * s for s in samples)
                        rms = math.sqrt(sq_sum / len(samples)) / 32768.0
                        peak = max(abs(s) for s in samples) / 32768.0
                        dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 1)
                        clipped = sum(1 for s in samples if abs(s) >= 32760)
                        acoustic_note = f"audio={round(nframes / sr, 1)}s, rms={dbfs}dBFS, peak={peak:.2f}" + (f", clipped={clipped}" if clipped else "")
        except Exception:
            acoustic_note = ""
        transcript = ""
        try:
            parent_dir = str(Path(__file__).resolve().parent)
            if parent_dir not in sys.path:
                sys.path.insert(0, parent_dir)
            from cereworld_mel_voice_and_journal import transcribe_audio_local_fallback  # type: ignore
            transcript = (transcribe_audio_local_fallback(raw_wav, "audio/wav") or "").strip()
        except Exception:
            transcript = ""
        return transcript, acoustic_note
    except Exception:
        return "", ""


def decode_video_url_to_parts(url: str, max_frames: int = 6) -> list[dict[str, Any]]:
    """Decode a ``video_url`` (data URI or safe local /v1/media/files/ URL) into OpenAI content parts."""
    if not isinstance(url, str) or not url.strip():
        raise VideoDecodeError("Empty video_url")
    clean_url = url.strip()
    assert_not_gpu1(clean_url)
    _require_ffmpeg()
    n_frames = max(1, min(12, int(max_frames or 6)))

    with tempfile.TemporaryDirectory(prefix="fusen_vid_") as td:
        workdir = Path(td)
        if clean_url.startswith("data:"):
            raw = _decode_data_uri(clean_url)
            mime_m = _DATA_URI_RE.match(clean_url)
            mime = mime_m.group(1) if mime_m else "video/mp4"
            ext_map = {
                "video/mp4": ".mp4",
                "video/webm": ".webm",
                "video/quicktime": ".mov",
                "video/x-matroska": ".mkv",
                "video/ogg": ".ogv",
            }
            video_path = workdir / ("input" + ext_map.get(mime, ".mp4"))
            video_path.write_bytes(raw)
        else:
            video_path = _resolve_local_media_path(clean_url)

        duration = _probe_duration(video_path)
        frames = _extract_keyframes(video_path, workdir, n_frames, duration)
        transcript, acoustic_note = _extract_audio_info(video_path, workdir)

        hdr_lines = [f"[Video decoded: {len(frames)} sequential keyframes over {duration:.1f}s]"]
        if acoustic_note:
            hdr_lines.append(f"[Audio track: {acoustic_note}]")
        if transcript:
            hdr_lines.append(f"[Audio transcript: {transcript!r}]")
        parts: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(hdr_lines)}]
        for fpath in frames:
            b64_img = base64.b64encode(fpath.read_bytes()).decode("ascii")
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
            })
        return parts


def has_video_url_parts(body: dict[str, Any]) -> bool:
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return False
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "video_url":
                    return True
    return False


def expand_video_urls_in_body(body: dict[str, Any], max_frames: int = 6) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expand all ``video_url`` blocks in an OpenAI chat body into keyframes + audio transcript.

    Fast-path no-op when no ``video_url`` parts exist. Raises ``VideoDecodeError`` (fail-closed)
    if any ``video_url`` part cannot be decoded.
    """
    if not isinstance(body, dict) or not has_video_url_parts(body):
        return body, {"expanded": 0, "frames": 0}

    new_msgs: list[Any] = []
    expanded = 0
    total_frames = 0
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            new_msgs.append(msg)
            continue
        new_parts: list[Any] = []
        changed = False
        for part in msg["content"]:
            if isinstance(part, dict) and part.get("type") == "video_url":
                vobj = part.get("video_url")
                url = vobj.get("url") if isinstance(vobj, dict) else (vobj if isinstance(vobj, str) else "")
                decoded = decode_video_url_to_parts(str(url or ""), max_frames=max_frames)
                new_parts.extend(decoded)
                expanded += 1
                total_frames += max(0, len(decoded) - 1)
                changed = True
            else:
                new_parts.append(part)
        if changed:
            new_msg = dict(msg)
            new_msg["content"] = new_parts
            new_msgs.append(new_msg)
        else:
            new_msgs.append(msg)

    new_body = dict(body)
    new_body["messages"] = new_msgs
    return new_body, {"expanded": expanded, "frames": total_frames}


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. Hard GPU-1 refusal
    g1_refused = False
    try:
        assert_not_gpu1("http://127.0.0.1:18307/cere-t4")
    except VideoDecodeError:
        g1_refused = True
    checks["gpu1_refused"] = g1_refused
    if not g1_refused:
        wrong_acc += 1

    # 2. Fast-path no-op on text-only body
    plain = {"model": "fusen-local", "messages": [{"role": "user", "content": "hello"}]}
    out_plain, meta_plain = expand_video_urls_in_body(plain)
    checks["text_only_noop"] = (out_plain is plain and meta_plain["expanded"] == 0)
    if not checks["text_only_noop"]:
        wrong_acc += 1

    # 3. Fail-closed on malformed video_url and path traversal
    bad_b64_refused = trav_refused = False
    try:
        decode_video_url_to_parts("data:video/mp4;base64,!!!not_valid_base64!!!")
    except VideoDecodeError:
        bad_b64_refused = True
    try:
        decode_video_url_to_parts("/v1/media/files/../../etc/passwd")
    except VideoDecodeError:
        trav_refused = True
    checks["fail_closed_bad_media_and_traversal"] = bad_b64_refused and trav_refused
    if not checks["fail_closed_bad_media_and_traversal"]:
        wrong_acc += 1

    # 4. Real ffmpeg synthetic 2s mp4 round-trip
    ffmpeg_ok = False
    try:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "synth.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=10",
                 "-pix_fmt", "yuv420p", str(mp4)],
                capture_output=True, check=True, timeout=30,
            )
            b64_vid = base64.b64encode(mp4.read_bytes()).decode("ascii")
            body = {
                "model": "fusen-local",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "inspect"},
                        {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64_vid}"}},
                    ],
                }],
            }
            exp_body, meta = expand_video_urls_in_body(body, max_frames=4)
            parts = exp_body["messages"][0]["content"]
            img_parts = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
            ffmpeg_ok = (meta["expanded"] == 1 and len(img_parts) >= 2 and all(
                p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in img_parts
            ))
    except Exception:
        ffmpeg_ok = False
    checks["real_ffmpeg_mp4_roundtrip"] = ffmpeg_ok
    if not ffmpeg_ok:
        wrong_acc += 1

    return {"schema": "axon.omniworld.fusen_video_media_adapter/1", "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["self_test_pass"] else 1)
    print("Usage: fusen_video_media_adapter.py --self-test")
