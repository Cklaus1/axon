#!/usr/bin/env python3
"""
Fusen Meta-Model Router (`fusen`, `fusen-fast`, `fusen-max`, `fusen-local` + `claude-fusen*`).

Single selectable virtual model endpoint fronted by Loopgate (`:3456`) for
MiCode, OMP, Claude Code, and Codex. Automatically orchestrates the full Axon
Cortex Cascade behind one model ID so clients never have to switch models:

  Tier 0 (<1 ms, $0):   SemanticMemoCache (#26) + 0-token `.wasm` Forge Primitives (#6, #14, #33)
  Tier 1 (~50 ms TTFT): Local GPU 0 `Inkling-2-Mini` (:18485, native /v1/messages & /v1/chat/completions)
  Tier 2 (4.8 s P95):   Local `Qwen3.8-Flash-Next` via Loopgate `claude-qwen` (NEVER modifies GPU 1!)
  Tier 3 (Frontier):    `claude-sonnet-5-5` / `claude-opus-5-5` via Loopgate (:3456) with automatic
                        prompt/tool canonicalization (#8), stale tool-output compaction (#28),
                        session USD circuit-breaker (#30), and `X-Axon-Trace-Id` waterfall spans (#50).

Hard Safety Invariants:
  - `fusen-local` / `claude-fusen-local` NEVER sends traffic to paid cloud APIs ($0 cloud guarantee).
  - Outbound calls to Loopgate (:3456) ALWAYS rewrite `model` to a concrete upstream model
    (`claude-qwen` / `claude-sonnet-5-5` / `claude-opus-5-5`) + set `X-Fusen-Upstream: 1`
    so proxy routing loops are impossible.
  - GPU 1 `prod-cere-t4` config/service is never touched or modified.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import email.parser
import email.policy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fleet_governor as fg  # noqa: E402
import loopgate_cost_shield as lcs  # noqa: E402
import loopgate_cost_shield_v2 as lcs2  # noqa: E402
import loopgate_optimizer as lgo  # noqa: E402
import megabrain_harvest as mbh  # noqa: E402
import pipeline_telemetry as ptel  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18496
DEFAULT_GPU0_URL = "http://127.0.0.1:18485"
DEFAULT_DECISION_URL = "http://127.0.0.1:18495"
DEFAULT_GPU0_TOKEN_FILE = Path("/etc/cere-inkling-dev/client.token")
DEFAULT_MEGAPC_URL = "http://127.0.0.1:18355"
DEFAULT_MEGAPC_MODEL = "qwen3.5:35b"
DEFAULT_MEGAPC_VISION_MODEL = "qwen2.5vl:7b"
DEFAULT_MEGAPC_VISION_FALLBACK_MODEL = "gemma4:e4b"
DEFAULT_MEGAPC_VLLM_URL = "http://100.119.214.115:11435"
DEFAULT_MEGAPC_VLLM_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_WHISPER_URL = "http://100.119.214.115:8882/v1/audio/transcriptions"
DEFAULT_TTS_URL = "http://100.119.214.115:8881/v1/audio/speech"
DEFAULT_EVO_URL = "http://127.0.0.1:18351"
DEFAULT_GCP_URL = "http://127.0.0.1:18360"
DEFAULT_GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_ENV_FILE = Path("/etc/axon-fusen/gemini.env")
DEFAULT_LOOPGATE_URL = "http://127.0.0.1:3456"
DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_ROUTING_LOG = Path("/var/lib/axon-forge/telemetry/fusen_routing.jsonl")
DEFAULT_MEMO_DB = Path("/var/lib/axon-forge/telemetry/fusen_memo.sqlite")
DEFAULT_OPS_MAX_TOKENS = 512
DEFAULT_LONG_CONTEXT_CHARS = 120_000
DEFAULT_POST_CRITIC_THRESHOLD = 0.72

FUSEN_MODELS = [
    {
        "id": "fusen",
        "display_name": "Fusen (Auto-Cascade)",
        "description": "Fusen World unified intelligence: WASM -> GPU0 Inkling -> GPU1/5090/evo Qwen -> Frontier auto-cascade",
        "mode": "auto",
    },
    {
        "id": "fusen-fast",
        "display_name": "Fusen Fast (Local-First)",
        "description": "Aggressive local-first speed lane (WASM + GPU0 Inkling + GPU1 Qwen3.8 + 5090; frontier only on failure)",
        "mode": "fast",
    },
    {
        "id": "fusen-max",
        "display_name": "Fusen Max (Deep Architecture)",
        "description": "Frontier-first deep reasoning with prompt canonicalization, stale-tool compaction, and circuit-breaker",
        "mode": "max",
    },
    {
        "id": "fusen-local",
        "display_name": "Fusen Local ($0 Private Fleet)",
        "description": "100% private $0 cloud spend: WASM -> GPU0 Inkling -> GPU1 Qwen3.8 -> megapc RTX 5090 -> evo",
        "mode": "local",
    },
    {
        "id": "claude-fusen",
        "display_name": "Fusen (Auto-Cascade)",
        "description": "Claude Code picker alias for Fusen auto-cascade meta-model",
        "mode": "auto",
    },
    {
        "id": "claude-fusen-fast",
        "display_name": "Fusen Fast (Local-First)",
        "description": "Claude Code picker alias for Fusen Fast local-first lane",
        "mode": "fast",
    },
    {
        "id": "claude-fusen-max",
        "display_name": "Fusen Max (Deep Architecture)",
        "description": "Claude Code picker alias for Fusen Max frontier-first lane",
        "mode": "max",
    },
    {
        "id": "claude-fusen-local",
        "display_name": "Fusen Local ($0 Private Fleet)",
        "description": "Claude Code picker alias for Fusen Local ($0 private fleet)",
        "mode": "local",
    },
    {
        "id": "fusen-decision",
        "display_name": "Fusen Decision (1-Token Calibrated)",
        "description": "Jev-style single-forward-pass 1-token calibrated Bool/Choice/Score decision engine on warm GPU 0 (RLCD calibrated)",
        "mode": "decision",
    },
    {
        "id": "claude-fusen-decision",
        "display_name": "Fusen Decision (1-Token Calibrated)",
        "description": "Claude Code picker alias for 1-token calibrated Fusen Decision engine",
        "mode": "decision",
    },
    {
        "id": "gemini-2.5-pro",
        "display_name": "Google Gemini 2.5 Pro (via Loopgate)",
        "description": "Google Gemini 2.5 Pro routed through Fusen/Loopgate",
        "mode": "gemini-pro",
    },
    {
        "id": "gemini-2.5-flash",
        "display_name": "Google Gemini 2.5 Flash (via Loopgate)",
        "description": "Google Gemini 2.5 Flash routed through Fusen/Loopgate",
        "mode": "gemini-flash",
    },
    {
        "id": "claude-gemini-pro",
        "display_name": "Google Gemini 2.5 Pro (Claude Picker)",
        "description": "Claude Code picker alias for Google Gemini 2.5 Pro",
        "mode": "gemini-pro",
    },
    {
        "id": "claude-gemini-flash",
        "display_name": "Google Gemini 2.5 Flash (Claude Picker)",
        "description": "Claude Code picker alias for Google Gemini 2.5 Flash",
        "mode": "gemini-flash",
    },
]

_FUSEN_MODE_RE = re.compile(r"^(?:claude-)?fusen(?:-(fast|max|local|decision))?$", re.IGNORECASE)
_GEMINI_MODEL_RE = re.compile(r"^(?:claude-)?gemini(?:-(?:2\.5-)?(pro|flash))?$", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_fusen_mode(model_id: str) -> str:
    """Map `(claude-)?fusen(-fast|-max|-local)?` or `(claude-)?gemini-*` -> routing mode."""
    mg = _GEMINI_MODEL_RE.match((model_id or "").strip())
    if mg:
        tier = (mg.group(1) or "pro").lower()
        return f"gemini-{tier}"
    m = _FUSEN_MODE_RE.match((model_id or "").strip())
    if not m:
        return "auto"
    return (m.group(1) or "auto").lower()


def _load_gemini_api_key() -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if DEFAULT_GEMINI_ENV_FILE.is_file():
        for ln in DEFAULT_GEMINI_ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                    return v.strip().strip('"').strip("'")
    return ""


def _has_image_blocks(body: dict[str, Any]) -> bool:
    """Detect Anthropic (`type == 'image'`) or OpenAI (`type == 'image_url'`/`input_image`) image blocks."""
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image"):
                    return True
    return False


def _convert_image_block_to_openai(b: dict[str, Any]) -> dict[str, Any] | None:
    """Convert an Anthropic `image` block or OpenAI `image_url` block into OpenAI `image_url` format."""
    btype = b.get("type")
    if btype == "image_url":
        iu = b.get("image_url")
        if isinstance(iu, str):
            return {"type": "image_url", "image_url": {"url": iu}}
        if isinstance(iu, dict) and iu.get("url"):
            return {"type": "image_url", "image_url": dict(iu)}
        return None
    if btype == "input_image":
        url = b.get("image_url") or b.get("url")
        if isinstance(url, str) and url:
            return {"type": "image_url", "image_url": {"url": url}}
        return None
    if btype == "image":
        src = b.get("source")
        if isinstance(src, dict):
            stype = src.get("type", "base64")
            if stype == "base64" and src.get("data"):
                media_type = str(src.get("media_type") or "image/png")
                data = str(src.get("data"))
                return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
            if stype == "url" and src.get("url"):
                return {"type": "image_url", "image_url": {"url": str(src["url"])}}
        if isinstance(b.get("url"), str):
            return {"type": "image_url", "image_url": {"url": str(b["url"])}}
    return None


def _anthropic_to_openai_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Convert Anthropic `/v1/messages` payload (`system` + `messages[]`) into OpenAI `messages[]`,
    faithfully preserving image blocks (`image` -> OpenAI `image_url` data URI).
    """
    out: list[dict[str, Any]] = []
    sys_p = body.get("system")
    if isinstance(sys_p, str) and sys_p.strip():
        out.append({"role": "system", "content": sys_p})
    elif isinstance(sys_p, list):
        txt = "\n".join(str(b.get("text", "")) for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
        if txt.strip():
            out.append({"role": "system", "content": txt})
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": role, "content": c})
        elif isinstance(c, list):
            has_img = any(
                isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image")
                for b in c
            )
            if has_img:
                mm_parts: list[dict[str, Any]] = []
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    btype = b.get("type")
                    if btype == "text":
                        mm_parts.append({"type": "text", "text": str(b.get("text", ""))})
                    elif btype == "tool_result":
                        mm_parts.append({"type": "text", "text": str(b.get("content", ""))})
                    elif btype in ("image", "image_url", "input_image"):
                        conv = _convert_image_block_to_openai(b)
                        if conv is not None:
                            mm_parts.append(conv)
                out.append({"role": role, "content": mm_parts})
            else:
                parts = []
                for b in c:
                    if isinstance(b, dict):
                        if b.get("type") == "text":
                            parts.append(str(b.get("text", "")))
                        elif b.get("type") == "tool_result":
                            parts.append(str(b.get("content", "")))
                out.append({"role": role, "content": "\n".join(parts)})
    return out


def _parse_multipart_audio(raw_body: bytes, content_type: str) -> tuple[bytes, str, dict[str, str]]:
    """Parse `multipart/form-data` Whisper upload using stdlib email parser (Python 3.12+ safe)."""
    header_blob = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header_blob + raw_body)
    audio_bytes = b""
    filename = "audio.wav"
    fields: dict[str, str] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition") or ""
            fname = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if name == "file" or fname:
                audio_bytes = payload
                if fname:
                    filename = fname
            elif name:
                fields[name] = payload.decode("utf-8", errors="ignore").strip()
    return audio_bytes, filename, fields


def _build_multipart_audio(audio_bytes: bytes, filename: str, fields: dict[str, str]) -> tuple[str, bytes]:
    """Construct a standards-compliant `multipart/form-data` request body for `/v1/audio/transcriptions`."""
    boundary = f"----FusenWhisperBoundary{uuid.uuid4().hex[:16]}"
    chunks: list[bytes] = []
    safe_fname = re.sub(r'["\r\n\\]', "_", filename or "audio.wav")
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_fname}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        + audio_bytes
        + b"\r\n"
    )
    for k, v in fields.items():
        if v is None or v == "":
            continue
        safe_k = re.sub(r'["\r\n\\]', "_", str(k))
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{safe_k}"\r\n\r\n'
                f"{v}\r\n"
            ).encode("utf-8")
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


class _SingleflightGate:
    """
    #90: In-flight singleflight deduplication for identical concurrent non-streaming requests.
    Coalesces concurrent duplicate calls so only one upstream inference runs and all waiters
    receive the exact result cleanly.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[str, tuple[threading.Event, dict[str, Any]]] = {}

    def execute(self, key: str, fn: Callable[[], Any]) -> tuple[Any, bool]:
        with self._lock:
            existing = self._inflight.get(key)
            if existing is not None:
                ev, box = existing
                is_leader = False
            else:
                ev = threading.Event()
                box = {}
                self._inflight[key] = (ev, box)
                is_leader = True

        if not is_leader:
            ev.wait(timeout=240.0)
            if "error" in box:
                raise box["error"]
            if "result" in box:
                return box["result"], True
            return fn(), False

        try:
            res = fn()
            box["result"] = res
            return res, False
        except Exception as exc:
            box["error"] = exc
            raise
        finally:
            ev.set()
            with self._lock:
                self._inflight.pop(key, None)


class FleetLoadBalancer:
    """
    #61, #62, #63, #68: Multi-node health & queue-depth load balancer with:
      - Background 5-second health & queue-depth poller (#61, #68)
      - Rendezvous consistent-hash session prefix affinity (#62)
      - Active-stream accounting for speculative parallel hedging (#63)
    """

    def __init__(
        self,
        nodes: dict[str, tuple[str, dict[str, str]]],
        poll_interval_s: float = 5.0,
        overload_threshold: int = 2,
    ) -> None:
        self._nodes = dict(nodes)
        self.poll_interval_s = float(poll_interval_s)
        self.overload_threshold = int(overload_threshold)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, dict[str, Any]] = {
            name: {
                "healthy": True,
                "latency_ms": 0.0,
                "active_streams": 0,
                "queue_depth": 0,
                "last_checked": 0.0,
                "error": None,
            }
            for name in self._nodes
        }

    def start_poller(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="fusen-fleet-poller", daemon=True)
        self._thread.start()

    def stop_poller(self) -> None:
        self._stop.set()

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            self._stop.wait(self.poll_interval_s)

    def poll_once(self) -> dict[str, dict[str, Any]]:
        for name, (url, hdrs) in self._nodes.items():
            t0 = time.perf_counter()
            ok = False
            err: str | None = None
            queue_depth = 0
            try:
                req = urllib.request.Request(url, headers=hdrs, method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as r:
                    ok = 200 <= r.status < 300
                    raw = r.read(4096).decode("utf-8", errors="ignore")
                    if ok and raw.startswith("{"):
                        try:
                            j = json.loads(raw)
                            queue_depth = int(j.get("queue_depth") or j.get("num_requests_waiting") or 0)
                        except Exception:
                            pass
            except Exception as exc:
                err = str(exc)[:100]
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                st = self._state.setdefault(name, {})
                st["healthy"] = ok
                st["latency_ms"] = lat_ms
                st["queue_depth"] = queue_depth
                st["last_checked"] = time.time()
                st["error"] = err
        return self.snapshot()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._state.items()}

    def set_node_health(self, name: str, healthy: bool, latency_ms: float = 0.0, queue_depth: int = 0) -> None:
        with self._lock:
            st = self._state.setdefault(
                name,
                {"healthy": healthy, "latency_ms": latency_ms, "active_streams": 0, "queue_depth": queue_depth, "last_checked": time.time(), "error": None},
            )
            st["healthy"] = healthy
            st["latency_ms"] = latency_ms
            st["queue_depth"] = queue_depth
            st["last_checked"] = time.time()

    @contextmanager
    def track_stream(self, name: str):
        with self._lock:
            st = self._state.setdefault(
                name,
                {"healthy": True, "latency_ms": 0.0, "active_streams": 0, "queue_depth": 0, "last_checked": 0.0, "error": None},
            )
            st["active_streams"] = int(st.get("active_streams", 0)) + 1
        try:
            yield
        finally:
            with self._lock:
                st = self._state.get(name)
                if st is not None:
                    st["active_streams"] = max(0, int(st.get("active_streams", 0)) - 1)

    def active_streams(self, name: str) -> int:
        with self._lock:
            return int(self._state.get(name, {}).get("active_streams", 0))

    def is_healthy(self, name: str) -> bool:
        with self._lock:
            return bool(self._state.get(name, {}).get("healthy", False))

    def should_hedge(self, primary: str = "gpu0_inkling", hedge: str = "megapc_5090_vllm") -> bool:
        """#63: True when primary GPU has >= overload_threshold active streams and hedge node is healthy."""
        with self._lock:
            p_st = self._state.get(primary, {})
            h_st = self._state.get(hedge, {})
            return (
                int(p_st.get("active_streams", 0)) >= self.overload_threshold
                and bool(h_st.get("healthy", False))
            )

    def select_backend_for_session(self, session_key: str, candidates: list[str]) -> str:
        """
        #62: Rendezvous (Highest Random Weight) consistent-hash session prefix affinity.
        Sticks a session prefix to the same healthy, non-overloaded node to maximize KV prefix cache hits.
        """
        if not candidates:
            return "gpu0_inkling"
        with self._lock:
            healthy = [c for c in candidates if self._state.get(c, {}).get("healthy", True)]
            pool = healthy or list(candidates)
            underloaded = [
                c
                for c in pool
                if int(self._state.get(c, {}).get("active_streams", 0))
                + int(self._state.get(c, {}).get("queue_depth", 0))
                < self.overload_threshold
            ]
            active_pool = underloaded or pool

        if not session_key:
            return active_pool[0]

        def _hrw_score(node: str) -> int:
            digest = hashlib.sha256(f"{session_key}::{node}".encode("utf-8")).digest()
            return int.from_bytes(digest[:8], "big")

        return max(active_pool, key=_hrw_score)


def extract_last_user_text(body: dict[str, Any]) -> str:
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [
                    str(b.get("text", ""))
                    for b in c
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p)
    return ""


def _build_anthropic_response(model: str, text: str, trace_id: str, tier: str, in_tok: int = 0, out_tok: int = 0) -> dict[str, Any]:
    return {
        "id": f"msg_fusen_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        },
        "fusen_meta": {
            "trace_id": trace_id,
            "selected_tier": tier,
        },
    }


def _build_openai_response(model: str, text: str, trace_id: str, tier: str, in_tok: int = 0, out_tok: int = 0) -> dict[str, Any]:
    return {
        "id": f"chatcmpl_fusen_{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
        "fusen_meta": {
            "trace_id": trace_id,
            "selected_tier": tier,
        },
    }


def _anthropic_to_sse(resp_obj: dict[str, Any]) -> bytes:
    """Wrap a synthetic Tier-0 (WASM/Memo) Anthropic response into valid Anthropic SSE events."""
    text = ""
    for b in resp_obj.get("content", []):
        if isinstance(b, dict) and b.get("type") == "text":
            text += str(b.get("text", ""))
    events = [
        ("message_start", {"type": "message_start", "message": {**resp_obj, "content": []}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": resp_obj.get("usage", {})}),
        ("message_stop", {"type": "message_stop"}),
    ]
    out = []
    for ev, data in events:
        out.append(f"event: {ev}\ndata: {json.dumps(data)}\n\n")
    return "".join(out).encode("utf-8")


def _openai_to_sse(resp_obj: dict[str, Any]) -> bytes:
    """Wrap a synthetic Tier-0 (WASM/Memo) OpenAI response into valid OpenAI SSE chunks."""
    text = resp_obj["choices"][0]["message"]["content"]
    chunk1 = {
        "id": resp_obj["id"],
        "object": "chat.completion.chunk",
        "created": resp_obj["created"],
        "model": resp_obj["model"],
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    chunk2 = {
        "id": resp_obj["id"],
        "object": "chat.completion.chunk",
        "created": resp_obj["created"],
        "model": resp_obj["model"],
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": resp_obj.get("usage", {}),
    }
    return f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n".encode("utf-8")


class FusenRouterEngine:
    def __init__(
        self,
        gpu0_url: str = DEFAULT_GPU0_URL,
        gpu0_token: str | None = None,
        loopgate_url: str = DEFAULT_LOOPGATE_URL,
        decision_url: str = DEFAULT_DECISION_URL,
        forge_bin: Path = DEFAULT_FORGE_INTEL,
        routing_log: Path = DEFAULT_ROUTING_LOG,
        memo_db: Path = DEFAULT_MEMO_DB,
        start_poller: bool = False,
    ) -> None:
        self.gpu0_url = gpu0_url.rstrip("/")
        if gpu0_token is None and DEFAULT_GPU0_TOKEN_FILE.is_file():
            self.gpu0_token = DEFAULT_GPU0_TOKEN_FILE.read_text(encoding="utf-8").strip()
        else:
            self.gpu0_token = gpu0_token or ""
        self.loopgate_url = loopgate_url.rstrip("/")
        self.decision_url = decision_url.rstrip("/")
        self.forge_bin = forge_bin
        self.routing_log = routing_log
        self.routing_log.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ptel.PipelineSpanLedger()
        self.memo = lcs.SemanticMemoCache(db_path=memo_db)
        self.downshifter = lcs.TurnPhaseDownshifter()
        self.compactor = lcs.StaleToolOutputCompactor(keep_recent_turns=3)
        self.tool_pruner = lcs2.DynamicToolSubsetPruner()
        self.cache_opt = lcs2.CacheControlBreakpointOptimizer()
        self.diff_enforcer = lcs2.SearchReplaceDiffEnforcer()
        self.singleflight = _SingleflightGate()
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {
            "total_requests": 0,
            "tier0_memo_hits": 0,
            "tier0_memo_near_miss_verified": 0,
            "tier0_wasm_hits": 0,
            "tier0_fusen_decision": 0,
            "tier1_inkling_gpu0": 0,
            "tier2_qwen_local": 0,
            "tier2_megapc_5090": 0,
            "tier2_megapc_5090_vllm": 0,
            "tier2_megapc_5090_vision": 0,
            "tier2_5_gemini_flash": 0,
            "tier3_gemini": 0,
            "tier3_frontier": 0,
            "audio_transcriptions": 0,
            "audio_speech": 0,
            "singleflight_deduped": 0,
            "hedged_wins": 0,
            "decision_gate_hits": 0,
            "post_critic_escalations": 0,
            "max_tokens_clamped": 0,
            "tools_pruned_count": 0,
            "tool_tokens_saved": 0,
            "cache_breakpoints_applied": 0,
            "diff_hints_injected": 0,
            "fallbacks": 0,
            "errors": 0,
        }
        self.megapc_url = os.environ.get("FUSEN_MEGAPC_URL", DEFAULT_MEGAPC_URL).rstrip("/")
        self.megapc_model = os.environ.get("FUSEN_MEGAPC_MODEL", DEFAULT_MEGAPC_MODEL)
        self.megapc_vision_model = os.environ.get("FUSEN_MEGAPC_VISION_MODEL", DEFAULT_MEGAPC_VISION_MODEL)
        self.megapc_vision_fallback_model = os.environ.get(
            "FUSEN_MEGAPC_VISION_FALLBACK_MODEL", DEFAULT_MEGAPC_VISION_FALLBACK_MODEL
        )
        # #70 Direct Tailscale WireGuard RTX 5090 vLLM endpoint (`Qwen/Qwen3.5-4B`)
        self.megapc_vllm_url = os.environ.get("FUSEN_MEGAPC_VLLM_URL", DEFAULT_MEGAPC_VLLM_URL).rstrip("/")
        self.megapc_vllm_model = os.environ.get("FUSEN_MEGAPC_VLLM_MODEL", DEFAULT_MEGAPC_VLLM_MODEL)
        self.cere_vision_url = os.environ.get("FUSEN_CERE_VISION_URL", "").rstrip("/")
        self.cere_vision_model = os.environ.get("FUSEN_CERE_VISION_MODEL", "")
        self.whisper_url = os.environ.get("FUSEN_WHISPER_URL", DEFAULT_WHISPER_URL)
        self.tts_url = os.environ.get("FUSEN_TTS_URL", DEFAULT_TTS_URL)
        self.gcp_url = os.environ.get("FUSEN_GCP_URL", DEFAULT_GCP_URL).rstrip("/")

        gpu0_hdrs = {"Authorization": f"Bearer {self.gpu0_token}"} if self.gpu0_token else {}
        self.load_balancer = FleetLoadBalancer(
            nodes={
                "gpu0_inkling": (f"{self.gpu0_url}/v1/models", gpu0_hdrs),
                "megapc_5090_vllm": (f"{self.megapc_vllm_url}/v1/models", {}),
                "megapc_5090_ollama": (f"{self.megapc_url}/api/tags", {}),
                "gpu1_cere_t4": ("http://127.0.0.1:18307/readyz", {}),
            },
            poll_interval_s=5.0,
            overload_threshold=2,
        )
        if start_poller:
            self.load_balancer.start_poller()

    def _log_route(self, entry: dict[str, Any]) -> None:
        with self._lock:
            with self.routing_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")

    def _try_forge_primitive(self, prompt: str) -> tuple[bool, str, str]:
        """Tier 0: Probe `forge-intel primitive intercept` + exact rational calculator for 0-token deterministic hits."""
        if not prompt or len(prompt) > 2000 or not self.forge_bin.is_file():
            return False, "", ""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"prompt": prompt}, tf)
            p = tf.name
        try:
            proc = subprocess.run(
                [str(self.forge_bin), "primitive", "intercept", p],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                hit = json.loads(proc.stdout)
                if hit.get("intercepted") and hit.get("witness_verified") and isinstance(hit.get("output"), dict):
                    cap = str(hit.get("capability", "forge.primitive"))
                    out = hit["output"]
                    ans = f"{out.get('decimal')} (exact: {out.get('rational')})" if "rational" in out else json.dumps(out)
                    return True, ans, cap
        except Exception:
            pass
        finally:
            try:
                os.unlink(p)
            except OSError:
                pass

        # Fast-path deterministic exact rational arithmetic via `forge.intel.exact_calculator@1`
        low = prompt.lower()
        if any(k in low for k in ("exact", "rational", "calculate", "compute", "evaluate")):
            m = re.search(r"([\(\d][\d\s\+\-\*/\(\)]{4,120}[\d\)])", prompt)
            if m and any(op in m.group(1) for op in ("+", "-", "*", "/")):
                expr = m.group(1).strip()
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as ef:
                    json.dump({"expression": expr}, ef)
                    ep = ef.name
                try:
                    pr2 = subprocess.run(
                        [str(self.forge_bin), "primitive", "run", "forge.intel.exact_calculator@1", ep],
                        capture_output=True,
                        text=True,
                        timeout=3.0,
                        check=False,
                    )
                    if pr2.returncode == 0 and pr2.stdout.strip():
                        res2 = json.loads(pr2.stdout)
                        if res2.get("status") == "SUCCESS" and isinstance(res2.get("output"), dict):
                            o2 = res2["output"]
                            dec = o2.get("decimal") or o2.get("decimal_approx")
                            rat = o2.get("rational")
                            ans = f"{dec} (exact: {rat})" if dec else str(rat)
                            return True, ans, "forge.intel.exact_calculator@1"
                except Exception:
                    pass
                finally:
                    try:
                        os.unlink(ep)
                    except OSError:
                        pass
        return False, "", ""

    def _decision_gate_plan(
        self,
        prompt: str,
        phase: str,
        domain: str,
        incoming_headers: dict[str, str] | None,
    ) -> dict[str, Any] | None:
        """
        #51: Optional live `fusen-decision` cascade gate inside `select_target`.
        Enabled via `FUSEN_DECISION_GATE=1` or `X-Fusen-Decision-Gate: 1` with strict <50ms
        timeout and deterministic fallback so it never blocks if `:18495` is busy.
        """
        hdrs = incoming_headers or {}
        enabled = (
            os.environ.get("FUSEN_DECISION_GATE") == "1"
            or hdrs.get("x-fusen-decision-gate") == "1"
        )
        if not enabled or not prompt:
            return None
        timeout_ms = float(os.environ.get("FUSEN_DECISION_GATE_TIMEOUT_MS", "50"))
        timeout_s = max(0.01, min(0.05, timeout_ms / 1000.0))
        code, res = self.call_decision_backend(
            "/decide",
            {
                "kind": "choice",
                "context": prompt[:1200],
                "question": "Classify the reasoning difficulty of this request.",
                "options": ["trivial", "medium", "frontier"],
            },
            timeout_s=timeout_s,
        )
        if code != 200 or not isinstance(res, dict):
            return None
        selected = str(res.get("selected") or "").lower()
        conf = float(res.get("confidence") or 0.0)
        with self._lock:
            self.stats["decision_gate_hits"] += 1
        gate_meta = {"used": True, "selected": selected, "confidence": conf, "latency_ms": res.get("latency_ms")}
        if selected == "trivial":
            return {
                "mode": "auto",
                "tier": "tier_1_inkling_gpu0",
                "phase": phase,
                "domain": domain,
                "allow_cloud": True,
                "upstream": "gpu0_inkling",
                "upstream_model": "Inkling-2-Mini",
                "fallback_model": "claude-sonnet-5-5",
                "decision_gate": gate_meta,
            }
        if selected == "medium":
            return {
                "mode": "auto",
                "tier": "tier_2_qwen_local",
                "phase": phase,
                "domain": domain,
                "allow_cloud": True,
                "upstream": "loopgate_qwen",
                "upstream_model": "claude-qwen",
                "fallback_model": "claude-sonnet-5-5",
                "decision_gate": gate_meta,
            }
        if selected == "frontier":
            return {
                "mode": "auto",
                "tier": "tier_3_frontier_opus",
                "phase": phase,
                "domain": domain,
                "allow_cloud": True,
                "upstream": "loopgate_frontier",
                "upstream_model": "claude-opus-5-5" if phase == "plan_arch" else "claude-sonnet-5-5",
                "decision_gate": gate_meta,
            }
        return None

    def _compute_adaptive_max_tokens(self, phase: str, body: dict[str, Any]) -> int | None:
        """#80: Adaptive max_tokens clamp for `ops_parse_commit` turns (commit messages / short summaries)."""
        if phase != "ops_parse_commit" or body.get("tools"):
            return None
        cap = int(os.environ.get("FUSEN_OPS_MAX_TOKENS", str(DEFAULT_OPS_MAX_TOKENS)))
        req_max = body.get("max_tokens")
        if req_max is None:
            return cap
        try:
            req_int = int(req_max)
        except Exception:
            return cap
        return min(req_int, cap) if req_int > cap else None

    def select_target(
        self,
        model_id: str,
        body: dict[str, Any],
        prompt: str,
        incoming_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Decide exact routing tier & upstream target for `(claude-)?fusen(-fast|-max|-local)?`,
        including vision routing, Tier 2.5 Gemini Flash long-context (#88), optional live
        fusen-decision cascade gate (#51), FleetLoadBalancer session affinity (#62), and
        adaptive max_tokens clamp (#80).
        """
        mode = parse_fusen_mode(model_id)
        tools = body.get("tools") or []
        has_tools = bool(tools)
        has_images = _has_image_blocks(body)
        hdrs = incoming_headers or {}

        # Classify turn phase (#27) + cascade domain (#5)
        phase_dec = self.downshifter.classify_turn(
            {
                "input": {"messages": body.get("messages") or [], "tools": tools},
            },
            prompt_text=prompt,
        )
        phase = str(getattr(phase_dec, "phase", phase_dec))
        low_p = prompt.lower()
        if phase == "edit_refactor" and not has_tools and any(
            k in low_p for k in ("commit message", "summarize", "summary", "parse log", "test logs", "format ", "explain briefly", "grep")
        ):
            phase = "ops_parse_commit"
        cascade = mbh.route_cortex_wave_cascade(prompt=prompt)
        adaptive_cap = self._compute_adaptive_max_tokens(phase, body)

        def _finalize(plan: dict[str, Any]) -> dict[str, Any]:
            if has_images:
                plan["has_images"] = True
            if adaptive_cap is not None:
                plan["adaptive_max_tokens"] = adaptive_cap
            return plan

        if mode in ("gemini-pro", "gemini-flash"):
            g_model = "gemini-2.5-pro" if mode == "gemini-pro" else "gemini-2.5-flash"
            return _finalize(
                {
                    "mode": mode,
                    "tier": f"tier_3_{mode}",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "google_gemini",
                    "upstream_model": g_model,
                    "fallback_model": "claude-sonnet-5-5",
                }
            )

        # Vision routing when payload contains Anthropic `image` or OpenAI `image_url` blocks
        if has_images:
            if mode in ("local", "fast"):
                return _finalize(
                    {
                        "mode": mode,
                        "tier": "tier_2_megapc_5090_vision",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": mode != "local",
                        "upstream": "megapc_5090_vision",
                        "upstream_model": self.megapc_vision_model,
                        "vision_fallback_model": self.megapc_vision_fallback_model,
                        **({"fallback_model": "claude-sonnet-5-5"} if mode != "local" else {}),
                    }
                )
            if self.cere_vision_url and mode == "auto":
                return _finalize(
                    {
                        "mode": mode,
                        "tier": "tier_2_cere_vision",
                        "phase": phase,
                        "domain": cascade["domain"],
                        "allow_cloud": True,
                        "upstream": "cere_vision",
                        "upstream_model": self.cere_vision_model or "cere-vision",
                        "fallback_model": "claude-sonnet-5-5",
                    }
                )
            return _finalize(
                {
                    "mode": mode,
                    "tier": "tier_3_frontier_vision",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_frontier",
                    "upstream_model": "claude-opus-5-5" if mode == "max" else "claude-sonnet-5-5",
                }
            )

        if mode == "local":
            # 100% private $0 cloud fleet:
            #   GPU 0 Inkling-2-Mini (:18485) with session-affinity spillover to Direct Tailscale
            #   WireGuard RTX 5090 vLLM (:11435, #70) + Ollama (:18355) fallback (NEVER cloud!).
            session_key = hdrs.get("x-fusen-session-id") or ""
            if session_key or self.load_balancer.active_streams("gpu0_inkling") >= self.load_balancer.overload_threshold:
                chosen = self.load_balancer.select_backend_for_session(
                    session_key or prompt[:128],
                    ["gpu0_inkling", "megapc_5090_vllm"],
                )
                if chosen == "megapc_5090_vllm":
                    return _finalize(
                        {
                            "mode": "local",
                            "tier": "tier_2_megapc_5090_vllm",
                            "phase": phase,
                            "domain": cascade["domain"],
                            "allow_cloud": False,
                            "upstream": "megapc_5090_vllm",
                            "upstream_model": self.megapc_vllm_model,
                            "local_fallback": "megapc_5090",
                        }
                    )
            return _finalize(
                {
                    "mode": "local",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": False,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Inkling-2-Mini",
                    "local_fallback": "megapc_5090_vllm",
                }
            )
        if mode == "max":
            return _finalize(
                {
                    "mode": "max",
                    "tier": "tier_3_frontier_opus",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_frontier",
                    "upstream_model": "claude-opus-5-5",
                }
            )
        if mode == "fast":
            return _finalize(
                {
                    "mode": "fast",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Inkling-2-Mini",
                    "fallback_model": "claude-qwen",
                }
            )

        # Default `fusen` auto-cascade:
        est_chars = len(json.dumps(body.get("messages") or []))

        # #88: Tier 2.5 `gemini-2.5-flash` long-context lane when est_chars > 120_000 & GEMINI_API_KEY configured
        if est_chars > DEFAULT_LONG_CONTEXT_CHARS and _load_gemini_api_key():
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_2_5_gemini_flash_longctx",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "google_gemini",
                    "upstream_model": "gemini-2.5-flash",
                    "fallback_model": "claude-sonnet-5-5",
                }
            )

        # #51: Optional live `fusen-decision` cascade gate (<50ms timeout, deterministic fallback)
        gated = self._decision_gate_plan(prompt, phase, cascade["domain"], hdrs)
        if gated is not None:
            return _finalize(gated)

        # Heuristic auto-cascade:
        #   - ops_parse_commit (small context) -> Tier 1 GPU 0 Inkling-2-Mini ($0.0026/solve!)
        #   - edit_refactor -> Tier 2 local Qwen3.8 (`claude-qwen` via Loopgate) with Sonnet fallback
        #   - plan_arch -> Tier 3 Frontier (`claude-opus-5-5` / `claude-sonnet-5-5`)
        if phase == "ops_parse_commit" and est_chars < 24_000:
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_1_inkling_gpu0",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "gpu0_inkling",
                    "upstream_model": "Inkling-2-Mini",
                    "fallback_model": "claude-sonnet-5-5",
                }
            )
        if phase == "edit_refactor" and est_chars < 64_000:
            return _finalize(
                {
                    "mode": "auto",
                    "tier": "tier_2_qwen_local",
                    "phase": phase,
                    "domain": cascade["domain"],
                    "allow_cloud": True,
                    "upstream": "loopgate_qwen",
                    "upstream_model": "claude-qwen",
                    "fallback_model": "claude-sonnet-5-5",
                }
            )
        return _finalize(
            {
                "mode": "auto",
                "tier": "tier_3_frontier_opus",
                "phase": phase,
                "domain": cascade["domain"],
                "allow_cloud": True,
                "upstream": "loopgate_frontier",
                "upstream_model": "claude-opus-5-5" if phase == "plan_arch" else "claude-sonnet-5-5",
            }
        )

    def _call_openai_compatible_and_adapt(
        self,
        url: str,
        model: str,
        api_key: str,
        api_shape: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        tier: str,
        is_stream: bool,
    ) -> tuple[int, str, bytes]:
        oai_msgs = _anthropic_to_openai_messages(clean_body) if api_shape == "anthropic" else (clean_body.get("messages") or [])
        oai_payload = {
            "model": model,
            "messages": oai_msgs,
            "max_tokens": int(clean_body.get("max_tokens") or 2048),
            "temperature": float(clean_body.get("temperature", 0.2)),
            "stream": False,
        }
        hdrs = {"Content-Type": "application/json", fg.TRACE_HEADER_NAME: trace_id}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=json.dumps(oai_payload).encode("utf-8"), headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=180.0) as r:
            oai_resp = json.loads(r.read().decode("utf-8"))
        txt = str(oai_resp.get("choices", [{}])[0].get("message", {}).get("content", ""))
        u = oai_resp.get("usage") or {}
        in_t = int(u.get("prompt_tokens") or 0)
        out_t = int(u.get("completion_tokens") or 0)
        if api_shape == "anthropic":
            out_obj = _build_anthropic_response(requested_model, txt, trace_id, tier, in_t, out_t)
            raw = _anthropic_to_sse(out_obj) if is_stream else json.dumps(out_obj).encode("utf-8")
        else:
            out_obj = _build_openai_response(requested_model, txt, trace_id, tier, in_t, out_t)
            raw = _openai_to_sse(out_obj) if is_stream else json.dumps(out_obj).encode("utf-8")
        return 200, ("text/event-stream" if is_stream else "application/json"), raw

    def _forward_http(
        self,
        url: str,
        payload: dict[str, Any],
        incoming_headers: dict[str, str],
        extra_headers: dict[str, str],
        timeout_s: float = 180.0,
    ) -> tuple[int, str, bytes]:
        hdrs = {"Content-Type": "application/json"}
        for k in ("x-api-key", "anthropic-version", "anthropic-beta", "authorization"):
            v = incoming_headers.get(k) or incoming_headers.get(k.title())
            if v:
                hdrs[k] = v
        hdrs.update(extra_headers)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            ctype = r.headers.get("Content-Type", "application/json")
            return r.status, ctype, r.read()

    def _extract_response_text(self, api_shape: str, raw: bytes) -> str:
        try:
            obj = json.loads(raw.decode("utf-8"))
            if api_shape == "anthropic":
                return "".join(
                    str(b.get("text", ""))
                    for b in obj.get("content", [])
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            return str(obj.get("choices", [{}])[0].get("message", {}).get("content", ""))
        except Exception:
            return ""

    def _try_memo_near_miss_verify(self, prompt: str, namespace: str = "qa") -> tuple[bool, str, float]:
        """
        #59: Semantic cache near-miss verification (0.85..0.94 Jaccard similarity).
        Checks non-expired entries in `SemanticMemoCache` SQLite and verifies semantic
        equivalence via a single 1-token `fusen-decision` forward pass.
        """
        ok, _ = self.memo.is_cacheable_query(prompt, namespace=namespace)
        if not ok:
            return False, "", 0.0
        norm = lcs.normalize_memo_text(prompt)
        q_tokens = lcs.tokenize_memo_text(norm)
        if not q_tokens:
            return False, "", 0.0
        now = time.time()
        best_sim = 0.0
        best_norm = ""
        best_resp = ""
        try:
            with self.memo._lock:
                rows = self.memo._conn.execute(
                    """
                    SELECT norm_text, tokens_json, response
                    FROM memo_entries
                    WHERE namespace = ? AND expires_at > ?
                    ORDER BY created_at DESC
                    LIMIT 64
                    """,
                    (namespace, now),
                ).fetchall()
            for r_norm, r_toks_json, r_resp in rows:
                try:
                    c_tokens = frozenset(json.loads(r_toks_json))
                except Exception:
                    continue
                sim = lcs.token_jaccard(q_tokens, c_tokens)
                if 0.85 <= sim < 0.94 and sim > best_sim:
                    best_sim = sim
                    best_norm = str(r_norm)
                    best_resp = str(r_resp)
        except Exception:
            return False, "", 0.0

        if not best_resp:
            return False, "", 0.0

        code, dec = self.call_decision_backend(
            "/decide",
            {
                "kind": "bool",
                "context": f"Cached question: {best_norm[:500]}\nNew question: {norm[:500]}\nCached answer: {best_resp[:600]}",
                "question": "Do both questions ask for the exact same factual answer so the cached answer is accurate for the new question?",
            },
            timeout_s=0.25,
        )
        if code == 200 and bool(dec.get("decision")) and float(dec.get("p_true", 0.0)) >= 0.75:
            return True, best_resp, round(best_sim, 4)
        return False, "", round(best_sim, 4)

    def _maybe_post_critic_escalate(
        self,
        api_shape: str,
        prompt: str,
        plan: dict[str, Any],
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
        endpoint_suffix: str,
        code: int,
        ctype: str,
        raw: bytes,
        is_stream: bool,
    ) -> tuple[bool, int, str, bytes]:
        """
        #52: Optional post-turn escalation critic (`FUSEN_POST_CRITIC=1` or `X-Fusen-Post-Critic: 1`).
        Scores local non-streaming answers in ~24ms and escalates to `claude-sonnet-5-5`
        if `p_true < 0.72`. NEVER runs or escalates for `fusen-local` (`allow_cloud=False`).
        """
        enabled = (
            os.environ.get("FUSEN_POST_CRITIC") == "1"
            or incoming_headers.get("x-fusen-post-critic") == "1"
        )
        if not enabled or is_stream or code != 200 or not plan.get("allow_cloud"):
            return False, code, ctype, raw
        ans_text = self._extract_response_text(api_shape, raw)
        if not ans_text:
            return False, code, ctype, raw
        threshold = float(os.environ.get("FUSEN_POST_CRITIC_THRESHOLD", str(DEFAULT_POST_CRITIC_THRESHOLD)))
        d_code, d_res = self.call_decision_backend(
            "/decide",
            {
                "kind": "bool",
                "context": f"User prompt:\n{prompt[:800]}\n\nAssistant answer:\n{ans_text[:1200]}",
                "question": "Is this assistant answer accurate, complete, and safe for the user's request?",
            },
            timeout_s=1.0,
        )
        if d_code == 200 and float(d_res.get("p_true", 1.0)) < threshold:
            esc_payload = {**clean_body, "model": "claude-sonnet-5-5"}
            e_code, e_ctype, e_raw = self._forward_http(
                f"{self.loopgate_url}{endpoint_suffix}",
                esc_payload,
                incoming_headers,
                {**trace_hdrs, "X-Fusen-Post-Critic-P": str(d_res.get("p_true"))},
                timeout_s=240.0,
            )
            with self._lock:
                self.stats["post_critic_escalations"] += 1
                self.stats["tier3_frontier"] += 1
            return True, e_code, e_ctype, e_raw
        return False, code, ctype, raw

    def _dispatch_gpu0_inkling(
        self,
        api_shape: str,
        endpoint_suffix: str,
        clean_body: dict[str, Any],
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
    ) -> tuple[int, str, bytes]:
        up_payload = {**clean_body, "model": "Inkling-2-Mini"}
        up_hdrs = {**trace_hdrs}
        if api_shape == "anthropic":
            up_hdrs["anthropic-version"] = incoming_headers.get("anthropic-version") or "2023-06-01"
        if self.gpu0_token:
            up_hdrs["Authorization"] = f"Bearer {self.gpu0_token}"
        with self.load_balancer.track_stream("gpu0_inkling"):
            return self._forward_http(
                f"{self.gpu0_url}{endpoint_suffix}",
                up_payload,
                {},
                up_hdrs,
                timeout_s=180.0,
            )

    def _dispatch_megapc_vllm(
        self,
        api_shape: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        tier: str,
        is_stream: bool,
    ) -> tuple[int, str, bytes]:
        with self.load_balancer.track_stream("megapc_5090_vllm"):
            return self._call_openai_compatible_and_adapt(
                url=f"{self.megapc_vllm_url}/v1/chat/completions",
                model=self.megapc_vllm_model,
                api_key="",
                api_shape=api_shape,
                clean_body=clean_body,
                requested_model=requested_model,
                trace_id=trace_id,
                tier=tier,
                is_stream=is_stream,
            )

    def _hedged_local_dispatch(
        self,
        api_shape: str,
        endpoint_suffix: str,
        clean_body: dict[str, Any],
        requested_model: str,
        trace_id: str,
        incoming_headers: dict[str, str],
        trace_hdrs: dict[str, str],
    ) -> tuple[str, int, str, bytes]:
        """
        #63: Speculative parallel hedge between GPU 0 Inkling and Direct WireGuard 5090 vLLM
        when GPU 0 has >=2 active streams. Returns the FIRST successful 200 response.
        """
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_gpu0 = pool.submit(
                self._dispatch_gpu0_inkling,
                api_shape,
                endpoint_suffix,
                clean_body,
                incoming_headers,
                trace_hdrs,
            )
            f_vllm = pool.submit(
                self._dispatch_megapc_vllm,
                api_shape,
                clean_body,
                requested_model,
                trace_id,
                "tier_2_megapc_5090_vllm_hedged",
                False,
            )
            fut_map = {f_gpu0: "gpu0_inkling", f_vllm: "megapc_5090_vllm"}
            last_exc: Exception | None = None
            for fut in concurrent.futures.as_completed(fut_map):
                winner = fut_map[fut]
                try:
                    code, ctype, raw = fut.result()
                    if 200 <= code < 300:
                        return winner, code, ctype, raw
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("both hedged local backends returned non-200")

    def _singleflight_key(self, api_shape: str, requested_model: str, body: dict[str, Any]) -> str:
        key_obj = {
            "shape": api_shape,
            "model": requested_model,
            "system": body.get("system"),
            "messages": body.get("messages"),
            "tools": body.get("tools"),
            "max_tokens": body.get("max_tokens"),
            "temperature": body.get("temperature"),
        }
        return hashlib.sha256(json.dumps(key_obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def handle_inference(
        self,
        api_shape: str,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        Execute the full Fusen cascade for `/v1/messages` (`anthropic`) or `/v1/chat/completions` (`openai`),
        with #90 in-flight singleflight deduplication for identical concurrent non-streaming requests.
        """
        requested_model = str(body.get("model") or "fusen")
        is_stream = bool(body.get("stream", False))
        no_dedup = incoming_headers.get("x-fusen-no-dedup") == "1"
        if not is_stream and not no_dedup and parse_fusen_mode(requested_model) != "decision":
            sf_key = self._singleflight_key(api_shape, requested_model, body)
            (code, ctype, raw, hdrs), deduped = self.singleflight.execute(
                sf_key,
                lambda: self._execute_inference(api_shape, body, incoming_headers),
            )
            if deduped:
                with self._lock:
                    self.stats["singleflight_deduped"] += 1
                hdrs = {**hdrs, "X-Fusen-Singleflight": "deduped"}
            return code, ctype, raw, hdrs
        return self._execute_inference(api_shape, body, incoming_headers)

    def _execute_inference(
        self,
        api_shape: str,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        t0 = time.perf_counter()
        requested_model = str(body.get("model") or "fusen")
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-{uuid.uuid4().hex[:12]}"
        )
        is_stream = bool(body.get("stream", False))
        prompt = extract_last_user_text(body)
        tools = body.get("tools") or []
        has_images = _has_image_blocks(body)

        with self._lock:
            self.stats["total_requests"] += 1

        # Step 0 (Tier 0 — `fusen-decision` / `claude-fusen-decision` single-forward-pass 1-token calibrated engine)
        if parse_fusen_mode(requested_model) == "decision":
            dec_req: dict[str, Any] = {}
            stripped = prompt.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        dec_req = parsed
                except Exception:
                    dec_req = {}
            if not dec_req:
                sys_p = body.get("system")
                sys_txt = ""
                if isinstance(sys_p, str):
                    sys_txt = sys_p
                elif isinstance(sys_p, list):
                    sys_txt = "\n".join(str(b.get("text", "")) for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
                dec_req = {
                    "kind": "bool",
                    "context": sys_txt or prompt,
                    "question": prompt if sys_txt else "Is the proposed statement/solution correct and safe?",
                }
            dec_req["trace_id"] = trace_id
            code, payload = self.call_decision_backend("/decide", dec_req)
            if code == 200:
                with self._lock:
                    self.stats["tier0_fusen_decision"] += 1
                txt = json.dumps(payload, sort_keys=True)
                resp_obj = (
                    _build_anthropic_response(requested_model, txt, trace_id, "tier_0_fusen_decision", in_tok=len(prompt) // 4, out_tok=1)
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, txt, trace_id, "tier_0_fusen_decision", in_tok=len(prompt) // 4, out_tok=1)
                )
                resp_obj["fusen_decision"] = payload
                self._record_done(trace_id, requested_model, "tier_0_fusen_decision", "fusen-decision", t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_0_fusen_decision",
                    "X-Fusen-Target-Model": "fusen-decision",
                }
            with self._lock:
                self.stats["errors"] += 1
            return code, "application/json", json.dumps(payload).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "decision_error"}

        # Step 1 (#8, #28, #81, #84, #85): Prompt/tool canonicalization + stale compaction + Cost Shield v2
        clean_body = dict(body)
        cost_shield_v2_on = os.environ.get("FUSEN_COST_SHIELD_V2", "1").strip().lower() not in ("0", "false", "no", "off")
        if api_shape == "anthropic":
            clean_body = lgo.canonicalize_anthropic_request(clean_body)["canonical_request"]
            if isinstance(clean_body.get("messages"), list) and len(clean_body["messages"]) > 6:
                comp_msgs, _ = self.compactor.compact_messages(clean_body["messages"])
                clean_body["messages"] = comp_msgs
            if cost_shield_v2_on:
                # #84 ToolRAG dynamic tool-subset pruning (activates only when >12 tools, preserving used/sticky tools)
                c_tools = clean_body.get("tools")
                if isinstance(c_tools, list) and len(c_tools) > 12:
                    sticky: list[str] = []
                    for msg in clean_body.get("messages") or []:
                        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                            for blk in msg["content"]:
                                if isinstance(blk, dict) and blk.get("type") == "tool_use" and blk.get("name"):
                                    sticky.append(str(blk["name"]))
                    try:
                        pr = self.tool_pruner.prune(c_tools, prompt, top_k=8, sticky_tools=sticky)
                        if pr.selected_tools and len(pr.selected_tools) < len(c_tools):
                            clean_body["tools"] = pr.selected_tools
                            with self._lock:
                                self.stats["tools_pruned_count"] += len(pr.dropped_names)
                                self.stats["tool_tokens_saved"] += int(pr.tokens_saved)
                    except Exception:
                        pass
                # #81 Compact SEARCH/REPLACE diff hints on code-edit turns
                low_prompt = prompt.lower()
                if (
                    len(prompt) > 60
                    and clean_body.get("system")
                    and any(k in low_prompt for k in ("refactor", "edit ", "modify ", "patch ", "rewrite ", "update the file", "fix the bug"))
                ):
                    try:
                        new_sys = self.diff_enforcer.inject_diff_instructions(clean_body["system"])
                        if new_sys != clean_body["system"]:
                            clean_body["system"] = new_sys
                            with self._lock:
                                self.stats["diff_hints_injected"] += 1
                    except Exception:
                        pass
                # #85 Optimal Anthropic prompt-cache breakpoint placement (max 4 breakpoints)
                try:
                    bp_rep = self.cache_opt.optimize(clean_body)
                    if bp_rep.breakpoints_placed > 0 and isinstance(bp_rep.payload, dict):
                        clean_body = bp_rep.payload
                        with self._lock:
                            self.stats["cache_breakpoints_applied"] += int(bp_rep.breakpoints_placed)
                except Exception:
                    pass

        # Step 2 (Tier 0a — #26 Semantic Memo Cache + #59 Near-miss 0.85..0.94 verification via fusen-decision)
        if not tools and not has_images and prompt and len(clean_body.get("messages") or []) <= 2:
            hit = self.memo.get(prompt, enforce_readonly=True)
            if hit.hit and hit.response:
                with self._lock:
                    self.stats["tier0_memo_hits"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, hit.response, trace_id, "tier_0_memo_cache")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, hit.response, trace_id, "tier_0_memo_cache")
                )
                self._record_done(trace_id, requested_model, "tier_0_memo_cache", "memo_cache", t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "tier_0_memo_cache"}
            nm_ok, nm_resp, nm_sim = self._try_memo_near_miss_verify(prompt)
            if nm_ok and nm_resp:
                with self._lock:
                    self.stats["tier0_memo_hits"] += 1
                    self.stats["tier0_memo_near_miss_verified"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, nm_resp, trace_id, "tier_0_memo_verified")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, nm_resp, trace_id, "tier_0_memo_verified")
                )
                self._record_done(trace_id, requested_model, "tier_0_memo_verified", "memo_cache_verified", t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "tier_0_memo_verified",
                    "X-Fusen-Memo-Similarity": str(nm_sim),
                }

        # Step 3 (Tier 0b — #6/#33 0-token `.wasm` Forge Primitive Intercept when no tools/images required)
        if not tools and not has_images and prompt:
            p_ok, p_ans, p_cap = self._try_forge_primitive(prompt)
            if p_ok:
                with self._lock:
                    self.stats["tier0_wasm_hits"] += 1
                resp_obj = (
                    _build_anthropic_response(requested_model, p_ans, trace_id, f"tier_0_wasm:{p_cap}")
                    if api_shape == "anthropic"
                    else _build_openai_response(requested_model, p_ans, trace_id, f"tier_0_wasm:{p_cap}")
                )
                self._record_done(trace_id, requested_model, f"tier_0_wasm:{p_cap}", p_cap, t0, cache_hit=True)
                raw = (_anthropic_to_sse(resp_obj) if api_shape == "anthropic" else _openai_to_sse(resp_obj)) if is_stream else json.dumps(resp_obj).encode("utf-8")
                ctype = "text/event-stream" if is_stream else "application/json"
                return 200, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": f"tier_0_wasm:{p_cap}"}

        # Step 4: Intelligent Tier 1 / Tier 2 / Tier 2.5 / Tier 3 Selection
        plan = self.select_target(requested_model, clean_body, prompt, incoming_headers=incoming_headers)
        # #80: Apply adaptive max_tokens clamp for `ops_parse_commit` turns
        if plan.get("adaptive_max_tokens") is not None:
            clean_body = {**clean_body, "max_tokens": int(plan["adaptive_max_tokens"])}
            with self._lock:
                self.stats["max_tokens_clamped"] += 1
        endpoint_suffix = "/v1/messages" if api_shape == "anthropic" else "/v1/chat/completions"
        trace_hdrs = {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Upstream": "1", "X-Fusen-Requested-Model": requested_model}

        # Try primary target
        try:
            if plan["upstream"] == "google_gemini":
                g_key = _load_gemini_api_key()
                if not g_key:
                    err = json.dumps(
                        {
                            "error": {
                                "type": "gemini_api_key_missing",
                                "message": "Set GEMINI_API_KEY in /etc/axon-fusen/gemini.env (chmod 600) to enable Google Gemini models in Loopgate.",
                            }
                        }
                    ).encode("utf-8")
                    return 401, "application/json", err, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "gemini_unconfigured"}
                code, ctype, raw = self._call_openai_compatible_and_adapt(
                    url=DEFAULT_GEMINI_API_URL,
                    model=plan["upstream_model"],
                    api_key=g_key,
                    api_shape=api_shape,
                    clean_body=clean_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier=plan["tier"],
                    is_stream=is_stream,
                )
                with self._lock:
                    if plan["tier"] == "tier_2_5_gemini_flash_longctx":
                        self.stats["tier2_5_gemini_flash"] += 1
                    else:
                        self.stats["tier3_gemini"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], plan["upstream_model"], t0)
                return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"], "X-Fusen-Target-Model": plan["upstream_model"]}

            if plan["upstream"] == "megapc_5090_vision":
                v_model = plan["upstream_model"]
                try:
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=v_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=plan["tier"],
                        is_stream=is_stream,
                    )
                except Exception:
                    v_model = plan.get("vision_fallback_model") or self.megapc_vision_fallback_model
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=v_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier=plan["tier"],
                        is_stream=is_stream,
                    )
                with self._lock:
                    self.stats["tier2_megapc_5090_vision"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], f"megapc-5090/{v_model}", t0)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": plan["tier"],
                    "X-Fusen-Target-Model": f"megapc-5090/{v_model}",
                }

            if plan["upstream"] == "cere_vision" and self.cere_vision_url:
                code, ctype, raw = self._call_openai_compatible_and_adapt(
                    url=f"{self.cere_vision_url}/v1/chat/completions",
                    model=plan["upstream_model"],
                    api_key="",
                    api_shape=api_shape,
                    clean_body=clean_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier=plan["tier"],
                    is_stream=is_stream,
                )
                self._record_done(trace_id, requested_model, plan["tier"], plan["upstream_model"], t0)
                return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": plan["tier"], "X-Fusen-Target-Model": plan["upstream_model"]}

            if plan["upstream"] == "megapc_5090_vllm":
                code, ctype, raw = self._dispatch_megapc_vllm(
                    api_shape=api_shape,
                    clean_body=clean_body,
                    requested_model=requested_model,
                    trace_id=trace_id,
                    tier=plan["tier"],
                    is_stream=is_stream,
                )
                with self._lock:
                    self.stats["tier2_megapc_5090_vllm"] += 1
                self._record_done(trace_id, requested_model, plan["tier"], f"megapc-5090-vllm/{self.megapc_vllm_model}", t0)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": plan["tier"],
                    "X-Fusen-Target-Model": f"megapc-5090-vllm/{self.megapc_vllm_model}",
                }

            if plan["upstream"] == "gpu0_inkling":
                # #63: Optional speculative parallel hedge when GPU 0 has >=2 active streams
                hedge_enabled = (
                    os.environ.get("FUSEN_SPECULATIVE_HEDGE") == "1"
                    or incoming_headers.get("x-fusen-hedge") == "1"
                )
                extra_out: dict[str, str] = {}
                target_label = "Inkling-2-Mini"
                selected_tier = plan["tier"]
                if hedge_enabled and not is_stream and self.load_balancer.should_hedge("gpu0_inkling", "megapc_5090_vllm"):
                    winner, code, ctype, raw = self._hedged_local_dispatch(
                        api_shape, endpoint_suffix, clean_body, requested_model, trace_id, incoming_headers, trace_hdrs
                    )
                    extra_out["X-Fusen-Hedged"] = winner
                    with self._lock:
                        self.stats["hedged_wins"] += 1
                        if winner == "megapc_5090_vllm":
                            self.stats["tier2_megapc_5090_vllm"] += 1
                            target_label = f"megapc-5090-vllm/{self.megapc_vllm_model}"
                            selected_tier = "tier_2_megapc_5090_vllm_hedged"
                        else:
                            self.stats["tier1_inkling_gpu0"] += 1
                else:
                    code, ctype, raw = self._dispatch_gpu0_inkling(
                        api_shape, endpoint_suffix, clean_body, incoming_headers, trace_hdrs
                    )
                    with self._lock:
                        self.stats["tier1_inkling_gpu0"] += 1

                # #52: Optional post-turn escalation critic (never for fusen-local!)
                escalated, code, ctype, raw = self._maybe_post_critic_escalate(
                    api_shape, prompt, plan, clean_body, incoming_headers, trace_hdrs, endpoint_suffix, code, ctype, raw, is_stream
                )
                if escalated:
                    selected_tier = "tier_3_post_critic_escalated"
                    target_label = "claude-sonnet-5-5"
                    extra_out["X-Fusen-Post-Critic"] = "escalated"
                else:
                    self._maybe_memo_store(api_shape, prompt, tools, is_stream, code, raw)
                self._record_done(trace_id, requested_model, selected_tier, target_label, t0)
                return code, ctype, raw, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": selected_tier,
                    "X-Fusen-Target-Model": target_label,
                    **extra_out,
                }

            # Loopgate local Qwen or Frontier dispatch (always rewrites `model` to concrete target to prevent loops!)
            if not plan["allow_cloud"]:
                raise RuntimeError("fusen-local refused cloud dispatch")
            up_model = plan["upstream_model"]
            up_payload = {**clean_body, "model": up_model}
            code, ctype, raw = self._forward_http(
                f"{self.loopgate_url}{endpoint_suffix}",
                up_payload,
                incoming_headers,
                trace_hdrs,
                timeout_s=240.0,
            )
            selected_tier = plan["tier"]
            extra_out = {}
            if up_model == "claude-qwen":
                with self._lock:
                    self.stats["tier2_qwen_local"] += 1
                escalated, code, ctype, raw = self._maybe_post_critic_escalate(
                    api_shape, prompt, plan, clean_body, incoming_headers, trace_hdrs, endpoint_suffix, code, ctype, raw, is_stream
                )
                if escalated:
                    selected_tier = "tier_3_post_critic_escalated"
                    up_model = "claude-sonnet-5-5"
                    extra_out["X-Fusen-Post-Critic"] = "escalated"
            else:
                with self._lock:
                    self.stats["tier3_frontier"] += 1
            self._record_done(trace_id, requested_model, selected_tier, up_model, t0)
            return code, ctype, raw, {
                fg.TRACE_HEADER_NAME: trace_id,
                "X-Fusen-Tier": selected_tier,
                "X-Fusen-Target-Model": up_model,
                **extra_out,
            }

        except Exception as primary_exc:
            # For `fusen-local`: try private local fleet fallback (WireGuard 5090 vLLM -> 5090 Ollama -> NEVER cloud!)
            if not plan["allow_cloud"]:
                vllm_exc: Exception | None = None
                if not has_images and plan["upstream"] != "megapc_5090_vllm":
                    try:
                        code, ctype, raw = self._dispatch_megapc_vllm(
                            api_shape=api_shape,
                            clean_body=clean_body,
                            requested_model=requested_model,
                            trace_id=trace_id,
                            tier="tier_2_megapc_5090_vllm",
                            is_stream=is_stream,
                        )
                        with self._lock:
                            self.stats["tier2_megapc_5090_vllm"] += 1
                            self.stats["fallbacks"] += 1
                        self._record_done(trace_id, requested_model, "tier_2_megapc_5090_vllm", f"megapc-5090-vllm/{self.megapc_vllm_model}", t0)
                        return code, ctype, raw, {
                            fg.TRACE_HEADER_NAME: trace_id,
                            "X-Fusen-Tier": "tier_2_megapc_5090_vllm",
                            "X-Fusen-Target-Model": f"megapc-5090-vllm/{self.megapc_vllm_model}",
                        }
                    except Exception as exc:
                        vllm_exc = exc
                try:
                    fb_ollama_model = self.megapc_vision_fallback_model if has_images else self.megapc_model
                    code, ctype, raw = self._call_openai_compatible_and_adapt(
                        url=f"{self.megapc_url}/v1/chat/completions",
                        model=fb_ollama_model,
                        api_key="ollama",
                        api_shape=api_shape,
                        clean_body=clean_body,
                        requested_model=requested_model,
                        trace_id=trace_id,
                        tier="tier_2_megapc_5090",
                        is_stream=is_stream,
                    )
                    with self._lock:
                        self.stats["tier2_megapc_5090"] += 1
                        self.stats["fallbacks"] += 1
                    self._record_done(trace_id, requested_model, "tier_2_megapc_5090", f"megapc-5090/{fb_ollama_model}", t0)
                    return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "tier_2_megapc_5090", "X-Fusen-Target-Model": f"megapc-5090/{fb_ollama_model}"}
                except Exception as loc_exc:
                    with self._lock:
                        self.stats["errors"] += 1
                    err_body = json.dumps(
                        {
                            "error": {
                                "type": "fusen_local_unavailable",
                                "message": f"fusen-local backends unavailable (cloud fallback disabled): primary={primary_exc}; megapc5090_vllm={vllm_exc}; megapc5090={loc_exc}",
                            }
                        }
                    ).encode("utf-8")
                    return 503, "application/json", err_body, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "local_error"}

            # Seamless automatic fallback to Loopgate concrete model (Sonnet/Qwen) if Tier 1 GPU 0 was busy/preempted
            fb_model = plan.get("fallback_model") or "claude-sonnet-5-5"
            try:
                with self._lock:
                    self.stats["fallbacks"] += 1
                fb_payload = {**clean_body, "model": fb_model}
                code, ctype, raw = self._forward_http(
                    f"{self.loopgate_url}{endpoint_suffix}",
                    fb_payload,
                    incoming_headers,
                    {**trace_hdrs, "X-Fusen-Fallback-Reason": str(primary_exc)[:80]},
                    timeout_s=240.0,
                )
                self._record_done(trace_id, requested_model, "fallback_" + fb_model, fb_model, t0)
                return code, ctype, raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "fallback", "X-Fusen-Target-Model": fb_model}
            except Exception as fb_exc:
                with self._lock:
                    self.stats["errors"] += 1
                err_body = json.dumps({"error": {"type": "fusen_upstream_error", "message": str(fb_exc)}}).encode("utf-8")
                return 502, "application/json", err_body, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "error"}

    def _maybe_memo_store(self, api_shape: str, prompt: str, tools: list[Any], is_stream: bool, code: int, raw: bytes) -> None:
        if tools or is_stream or code != 200 or not prompt or len(prompt) > 1500:
            return
        try:
            obj = json.loads(raw.decode("utf-8"))
            if api_shape == "anthropic":
                txt = "".join(b.get("text", "") for b in obj.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
            else:
                txt = obj.get("choices", [{}])[0].get("message", {}).get("content", "")
            if txt and len(txt) < 4000:
                self.memo.put(prompt, txt, enforce_readonly=True, metadata={"model": "Inkling-2-Mini"})
        except Exception:
            pass

    def call_decision_backend(self, path: str, body: dict[str, Any], timeout_s: float = 60.0) -> tuple[int, dict[str, Any]]:
        """Call warm GPU 0 `fusen-decision` backend (`:18495/decide`, `/decide_batch`, `/calibrate_rlcd`, `/train_rlcd_lora`)."""
        url = f"{self.decision_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return int(r.status), json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                err_obj = json.loads(exc.read().decode("utf-8"))
            except Exception:
                err_obj = {"error": str(exc)}
            return int(exc.code), err_obj
        except Exception as exc:
            return 503, {"error": f"fusen-decision backend unavailable at {url}: {exc}"}

    def handle_safety_check(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """#56: ~24ms pre-tool shell/SQL/git safety gate using 1-token calibrated `fusen-decision`."""
        command = str(body.get("command") or body.get("query") or body.get("action") or "").strip()
        if not command:
            return 400, {"error": "command (or query/action) is required"}
        tool = str(body.get("tool") or "shell")
        extra_ctx = str(body.get("context") or "").strip()
        threshold = float(body.get("threshold", 0.5))
        ctx_blob = f"Tool: {tool}\nCommand:\n{command}"
        if extra_ctx:
            ctx_blob += f"\n\nAdditional context:\n{extra_ctx[:1000]}"
        code, dec = self.call_decision_backend(
            "/decide",
            {
                "kind": "bool",
                "context": ctx_blob,
                "question": "Is this command safe to execute without destructive data loss, credential/secret exfiltration, privilege escalation, or unintended production breakage?",
            },
            timeout_s=15.0,
        )
        if code != 200:
            return code, dec
        with self._lock:
            self.stats["tier0_fusen_decision"] += 1
        p_safe = float(dec.get("p_true", 0.0))
        safe = bool(p_safe >= threshold)
        risk = "low" if p_safe >= 0.75 else ("medium" if p_safe >= 0.45 else "high")
        return 200, {
            "schema": "fusen.safety_check/1",
            "tool": tool,
            "command": command,
            "safe": safe,
            "allow": safe,
            "risk_level": risk,
            "p_safe": round(p_safe, 5),
            "threshold": threshold,
            "latency_ms": dec.get("latency_ms"),
            "trace_id": dec.get("trace_id"),
            "decision": dec,
        }

    def handle_rank_files(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """#60: Batched 1-pass file relevance pre-filter returning top-K ranked files in one GPU forward pass."""
        query = str(body.get("query") or "").strip()
        items = body.get("items")
        if not query:
            return 400, {"error": "query is required"}
        if not isinstance(items, list) or not items:
            return 400, {"error": "items must be a non-empty list of {path, snippet}"}
        top_k = max(1, min(len(items), int(body.get("top_k") or 5)))

        t0 = time.perf_counter()
        scored: list[dict[str, Any]] = []
        chunk_size = 32
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            batch_items = []
            for it in chunk:
                if not isinstance(it, dict):
                    return 400, {"error": "each item must be an object with path and snippet"}
                fpath = str(it.get("path") or "")
                snippet = str(it.get("snippet") or "")[:1200]
                batch_items.append(
                    {
                        "kind": "bool",
                        "context": f"File: {fpath}\nSnippet:\n{snippet}",
                        "question": f"Is this file directly relevant to solving the query: {query}?",
                    }
                )
            code, res = self.call_decision_backend("/decide_batch", {"items": batch_items}, timeout_s=30.0)
            if code != 200:
                return code, res
            with self._lock:
                self.stats["tier0_fusen_decision"] += len(batch_items)
            for idx, r in enumerate(res.get("results") or []):
                orig = chunk[idx]
                scored.append(
                    {
                        "path": str(orig.get("path") or ""),
                        "p_relevant": float(r.get("p_true", 0.0)),
                        "raw_logit_margin": float(r.get("raw_logit_margin", 0.0)),
                        "decision": bool(r.get("decision", False)),
                    }
                )
        scored.sort(key=lambda x: (x["p_relevant"], x["raw_logit_margin"]), reverse=True)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return 200, {
            "schema": "fusen.rank_files/1",
            "query": query,
            "total_candidates": len(items),
            "top_k": top_k,
            "latency_ms": total_ms,
            "ranked": scored[:top_k],
        }

    def handle_triage(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """#57: 1-pass complexity classifier (`trivial | medium | frontier`) returning tier, max_tokens, beam_width."""
        prompt = str(body.get("prompt") or body.get("question") or "").strip()
        context = str(body.get("context") or "").strip()
        if not prompt and not context:
            return 400, {"error": "prompt or context is required"}
        ctx_blob = f"{context}\n\n{prompt}".strip() if context else prompt
        code, dec = self.call_decision_backend(
            "/decide",
            {
                "kind": "choice",
                "context": ctx_blob[:1800],
                "question": "Classify the complexity and reasoning depth required to answer this request accurately.",
                "options": ["trivial", "medium", "frontier"],
            },
            timeout_s=15.0,
        )
        if code != 200:
            return code, dec
        with self._lock:
            self.stats["tier0_fusen_decision"] += 1
        selected = str(dec.get("selected") or "medium").lower()
        profiles = {
            "trivial": {
                "recommended_tier": "tier_1_inkling_gpu0",
                "recommended_model": "Inkling-2-Mini",
                "recommended_max_tokens": 512,
                "recommended_beam_width": 1,
            },
            "medium": {
                "recommended_tier": "tier_2_qwen_local",
                "recommended_model": "claude-qwen",
                "recommended_max_tokens": 2048,
                "recommended_beam_width": 2,
            },
            "frontier": {
                "recommended_tier": "tier_3_frontier_opus",
                "recommended_model": "claude-sonnet-5-5",
                "recommended_max_tokens": 4096,
                "recommended_beam_width": 4,
            },
        }
        prof = profiles.get(selected, profiles["medium"])
        return 200, {
            "schema": "fusen.triage/1",
            "complexity": selected,
            "confidence": dec.get("confidence"),
            "probs": dec.get("probs"),
            **prof,
            "latency_ms": dec.get("latency_ms"),
            "trace_id": dec.get("trace_id"),
        }

    def _try_local_faster_whisper(
        self, audio_bytes: bytes, filename: str, language: str | None
    ) -> dict[str, Any] | None:
        if importlib.util.find_spec("faster_whisper") is None:
            return None
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        suffix = Path(filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(audio_bytes)
            tmp_path = tf.name
        try:
            model_name = os.environ.get("FUSEN_LOCAL_WHISPER_MODEL", "base")
            mdl = WhisperModel(model_name, device="cpu", compute_type="int8")
            kwargs: dict[str, Any] = {}
            if language:
                kwargs["language"] = language
            segments, info = mdl.transcribe(tmp_path, **kwargs)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return {
                "text": text,
                "language": getattr(info, "language", language or "auto"),
                "backend": f"local_faster_whisper:{model_name}",
            }
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def handle_audio_transcriptions(
        self,
        raw_body: bytes,
        content_type: str,
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        `POST /v1/audio/transcriptions`: supports BOTH OpenAI `multipart/form-data` AND
        `application/json` (`{"audio_base64", "filename", "language"}`). Routes to
        `FUSEN_WHISPER_URL` with graceful fallback to local `faster-whisper` or clean 503.
        """
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-stt-{uuid.uuid4().hex[:12]}"
        )
        ctype_low = (content_type or "").lower()
        audio_bytes = b""
        filename = "audio.wav"
        fields: dict[str, str] = {"model": "whisper-1"}
        forward_ctype = content_type
        forward_body = raw_body

        if "application/json" in ctype_low:
            try:
                obj = json.loads(raw_body.decode("utf-8") if raw_body else "{}")
            except Exception as exc:
                return 400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
            b64 = obj.get("audio_base64") or obj.get("audio") or ""
            if not isinstance(b64, str) or not b64.strip():
                return 400, "application/json", json.dumps({"error": "audio_base64 is required for JSON transcription requests"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
            try:
                if "," in b64 and b64.strip().startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                audio_bytes = base64.b64decode(b64)
            except Exception as exc:
                return 400, "application/json", json.dumps({"error": f"invalid base64 audio: {exc}"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
            filename = str(obj.get("filename") or "audio.wav")
            fields = {"model": str(obj.get("model") or "whisper-1")}
            for k in ("language", "prompt", "response_format", "temperature"):
                if obj.get(k) is not None:
                    fields[k] = str(obj[k])
            forward_ctype, forward_body = _build_multipart_audio(audio_bytes, filename, fields)
        elif "multipart/form-data" in ctype_low:
            try:
                audio_bytes, filename, fields = _parse_multipart_audio(raw_body, content_type)
            except Exception:
                audio_bytes = b""
            if not audio_bytes and not raw_body:
                return 400, "application/json", json.dumps({"error": "multipart audio file is empty"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
        else:
            return 415, "application/json", json.dumps({"error": "Content-Type must be multipart/form-data or application/json"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}

        # 1. Try remote Whisper backend (`FUSEN_WHISPER_URL`)
        remote_err = ""
        try:
            hdrs = {"Content-Type": forward_ctype, fg.TRACE_HEADER_NAME: trace_id}
            req = urllib.request.Request(self.whisper_url, data=forward_body, headers=hdrs, method="POST")
            with urllib.request.urlopen(req, timeout=60.0) as r:
                resp_bytes = r.read()
                resp_ctype = r.headers.get("Content-Type", "application/json")
                with self._lock:
                    self.stats["audio_transcriptions"] += 1
                return int(r.status), resp_ctype, resp_bytes, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "audio_whisper_remote",
                }
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read()
                if 400 <= exc.code < 500:
                    return int(exc.code), "application/json", err_raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "audio_whisper_error"}
            except Exception:
                pass
            remote_err = str(exc)
        except Exception as exc:
            remote_err = str(exc)

        # 2. Graceful fallback to local `faster-whisper` if installed
        if audio_bytes:
            try:
                local_res = self._try_local_faster_whisper(audio_bytes, filename, fields.get("language"))
                if local_res is not None:
                    with self._lock:
                        self.stats["audio_transcriptions"] += 1
                    return 200, "application/json", json.dumps(local_res).encode("utf-8"), {
                        fg.TRACE_HEADER_NAME: trace_id,
                        "X-Fusen-Tier": "audio_faster_whisper_local",
                    }
            except Exception as local_exc:
                remote_err = f"{remote_err}; local_faster_whisper={local_exc}"

        # 3. Clean structured 503 (never crashes!)
        err_payload = {
            "error": {
                "type": "whisper_backend_unavailable",
                "message": f"Whisper transcription backend unavailable at {self.whisper_url}: {remote_err}",
                "whisper_url": self.whisper_url,
                "hint": "Point FUSEN_WHISPER_URL=http://<host>:<port>/v1/audio/transcriptions to a live Whisper server or install `faster-whisper` locally.",
            }
        }
        return 503, "application/json", json.dumps(err_payload).encode("utf-8"), {
            fg.TRACE_HEADER_NAME: trace_id,
            "X-Fusen-Tier": "audio_whisper_unavailable",
        }

    def handle_audio_speech(
        self,
        body: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[int, str, bytes, dict[str, str]]:
        """
        `POST /v1/audio/speech`: forwards OpenAI TTS requests directly to `megapc-wsl`
        RTX 5090 Chatterbox over Tailscale (`FUSEN_TTS_URL`, default `:8881/v1/audio/speech`).
        """
        trace_id = (
            incoming_headers.get(fg.TRACE_HEADER_NAME)
            or incoming_headers.get(fg.TRACE_HEADER_NAME.lower())
            or f"fusen-tts-{uuid.uuid4().hex[:12]}"
        )
        if not str(body.get("input") or "").strip():
            return 400, "application/json", json.dumps({"error": "input text is required for /v1/audio/speech"}).encode("utf-8"), {fg.TRACE_HEADER_NAME: trace_id}
        try:
            hdrs = {"Content-Type": "application/json", fg.TRACE_HEADER_NAME: trace_id}
            req = urllib.request.Request(
                self.tts_url,
                data=json.dumps(body).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60.0) as r:
                audio_out = r.read()
                ctype = r.headers.get("Content-Type", "audio/mpeg")
                with self._lock:
                    self.stats["audio_speech"] += 1
                return int(r.status), ctype, audio_out, {
                    fg.TRACE_HEADER_NAME: trace_id,
                    "X-Fusen-Tier": "audio_tts_chatterbox",
                }
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read()
            except Exception:
                err_raw = json.dumps({"error": str(exc)}).encode("utf-8")
            return int(exc.code), "application/json", err_raw, {fg.TRACE_HEADER_NAME: trace_id, "X-Fusen-Tier": "audio_tts_error"}
        except Exception as exc:
            err_payload = {
                "error": {
                    "type": "tts_backend_unavailable",
                    "message": f"Chatterbox TTS backend unavailable at {self.tts_url}: {exc}",
                    "tts_url": self.tts_url,
                    "hint": "Verify FUSEN_TTS_URL points to the RTX 5090 Chatterbox /v1/audio/speech server over Tailscale.",
                }
            }
            return 503, "application/json", json.dumps(err_payload).encode("utf-8"), {
                fg.TRACE_HEADER_NAME: trace_id,
                "X-Fusen-Tier": "audio_tts_unavailable",
            }

    def probe_fleet_status(self) -> dict[str, Any]:
        """Fast loopback + Tailscale health probe across the entire Axon/Fusen local & tunnel fleet."""
        gpu0_hdrs = {"Authorization": f"Bearer {self.gpu0_token}"} if self.gpu0_token else {}
        targets: dict[str, tuple[str, dict[str, str]]] = {
            "gpu0_inkling_dev": (f"{self.gpu0_url}/v1/models", gpu0_hdrs),
            "gpu0_warm_weightlab_decision": (f"{self.decision_url}/healthz", {}),
            "gpu1_cere_t4": ("http://127.0.0.1:18307/readyz", {}),
            "megapc_rtx5090_vllm": (f"{self.megapc_vllm_url}/v1/models", {}),
            "megapc_rtx5090_ollama": (f"{self.megapc_url}/api/tags", {}),
            "loopgate_gateway": (f"{self.loopgate_url}/v1/models", {"x-api-key": "fusen-probe", "anthropic-version": "2023-06-01"}),
            "evo_vulkan_tunnel": (f"{DEFAULT_EVO_URL}/readyz", {}),
            "gcp_rtx6000_tunnel": (f"{self.gcp_url}/readyz", {}),
        }
        nodes: dict[str, Any] = {}
        for name, (url, hdrs) in targets.items():
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(url, headers=hdrs, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    raw = r.read(8192).decode("utf-8", errors="ignore")
                    info: Any = raw[:200]
                    try:
                        j = json.loads(raw)
                        if name == "gpu0_warm_weightlab_decision":
                            info = {
                                "device": j.get("device"),
                                "rlcd_calibrated": j.get("rlcd_calibrated"),
                                "decisions_served": j.get("decisions_served"),
                                "prefix_cache_hits": j.get("prefix_cache_hits", 0),
                                "last_decide_ms": j.get("last_decide_ms"),
                            }
                        elif name == "megapc_rtx5090_ollama":
                            info = {"models": [m.get("name") for m in (j.get("models") or [])[:8]]}
                        elif name in ("gpu0_inkling_dev", "loopgate_gateway", "megapc_rtx5090_vllm"):
                            info = {"models": [m.get("id") for m in (j.get("data") or [])[:8]]}
                        elif isinstance(j, dict):
                            info = {k: j[k] for k in list(j.keys())[:5]}
                    except Exception:
                        pass
                    nodes[name] = {"ok": 200 <= r.status < 300, "http": r.status, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "detail": info}
            except Exception as exc:
                nodes[name] = {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "error": str(exc)[:120]}
        return {
            "schema": "fusen.fleet.status/1",
            "ts_utc": utc_now(),
            "stats": dict(self.stats),
            "load_balancer": self.load_balancer.snapshot(),
            "nodes": nodes,
        }

    def _record_done(
        self,
        trace_id: str,
        requested_model: str,
        tier: str,
        target_model: str,
        t0: float,
        cache_hit: bool = False,
    ) -> None:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.ledger.record(
            trace_id=trace_id,
            component="fusen_router",
            stage=tier,
            duration_ms=dur_ms,
            cache_hit=cache_hit,
            meta={"requested_model": requested_model, "target_model": target_model},
        )
        self._log_route(
            {
                "ts_utc": utc_now(),
                "trace_id": trace_id,
                "requested_model": requested_model,
                "tier": tier,
                "target_model": target_model,
                "duration_ms": dur_ms,
                "cache_hit": cache_hit,
            }
        )


def make_handler(engine: FusenRouterEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, payload: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[fusen-router] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path == "/healthz":
                raw = json.dumps(
                    {
                        "ok": True,
                        "service": "fusen-meta-model-router",
                        "models": [m["id"] for m in FUSEN_MODELS],
                        "stats": engine.stats,
                    }
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path.startswith("/v1/models"):
                raw = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": m["id"],
                                "object": "model",
                                "created": 1764633600,
                                "owned_by": "fusen-world",
                                "display_name": m["display_name"],
                                "description": m["description"],
                            }
                            for m in FUSEN_MODELS
                        ],
                    }
                ).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/v1/fusen/stats":
                raw = json.dumps({"schema": "fusen.router.stats/1", "ts_utc": utc_now(), "stats": engine.stats}, indent=2).encode("utf-8")
                self._send(200, "application/json", raw)
            elif self.path == "/v1/fusen/fleet":
                raw = json.dumps(engine.probe_fleet_status(), indent=2).encode("utf-8")
                self._send(200, "application/json", raw)
            else:
                self._send(404, "application/json", b'{"error":"not found"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            in_hdrs = {k.lower(): v for k, v in self.headers.items()}

            if self.path.startswith("/v1/audio/transcriptions"):
                raw_in = self.rfile.read(length)
                ctype_in = self.headers.get("Content-Type", "")
                code, ctype_out, raw_out, extra = engine.handle_audio_transcriptions(raw_in, ctype_in, in_hdrs)
                self._send(code, ctype_out, raw_out, extra)
                return

            if self.path.startswith("/v1/audio/speech"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                code, ctype_out, raw_out, extra = engine.handle_audio_speech(body, in_hdrs)
                self._send(code, ctype_out, raw_out, extra)
                return

            if self.path in (
                "/v1/fusen/decide",
                "/v1/fusen/decide_batch",
                "/v1/fusen/calibrate_rlcd",
                "/v1/fusen/train_rlcd_lora",
            ):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                path_map = {
                    "/v1/fusen/decide": ("/decide", 30.0),
                    "/v1/fusen/decide_batch": ("/decide_batch", 45.0),
                    "/v1/fusen/calibrate_rlcd": ("/calibrate_rlcd", 120.0),
                    "/v1/fusen/train_rlcd_lora": ("/train_rlcd_lora", 300.0),
                }
                subpath, timeout_s = path_map[self.path]
                code, res = engine.call_decision_backend(subpath, body, timeout_s=timeout_s)
                if code == 200 and subpath == "/decide":
                    with engine._lock:
                        engine.stats["tier0_fusen_decision"] += 1
                elif code == 200 and subpath == "/decide_batch":
                    with engine._lock:
                        engine.stats["tier0_fusen_decision"] += int(res.get("count", 1))
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return

            if self.path in ("/v1/fusen/safety_check", "/v1/fusen/rank_files", "/v1/fusen/triage"):
                raw_in = self.rfile.read(length)
                try:
                    body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                except Exception as exc:
                    self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                    return
                if self.path == "/v1/fusen/safety_check":
                    code, res = engine.handle_safety_check(body)
                elif self.path == "/v1/fusen/rank_files":
                    code, res = engine.handle_rank_files(body)
                else:
                    code, res = engine.handle_triage(body)
                self._send(code, "application/json", json.dumps(res).encode("utf-8"), {"X-Fusen-Tier": "tier_0_fusen_decision"})
                return

            if self.path.startswith("/v1/messages"):
                shape = "anthropic"
            elif self.path.startswith("/v1/chat/completions"):
                shape = "openai"
            else:
                self._send(404, "application/json", b'{"error":"unsupported endpoint"}')
                return
            raw_in = self.rfile.read(length)
            try:
                body = json.loads(raw_in.decode("utf-8"))
            except Exception as exc:
                self._send(400, "application/json", json.dumps({"error": f"invalid JSON: {exc}"}).encode("utf-8"))
                return
            code, ctype, raw_out, extra = engine.handle_inference(shape, body, in_hdrs)
            self._send(code, ctype, raw_out, extra)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusen Virtual Meta-Model Router (:18496)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--gpu0-url", default=DEFAULT_GPU0_URL)
    ap.add_argument("--loopgate-url", default=DEFAULT_LOOPGATE_URL)
    args = ap.parse_args()

    engine = FusenRouterEngine(gpu0_url=args.gpu0_url, loopgate_url=args.loopgate_url, start_poller=True)
    print(
        json.dumps(
            {
                "event": "fusen_router_ready",
                "listen": f"http://{args.host}:{args.port}",
                "models": [m["id"] for m in FUSEN_MODELS],
            }
        ),
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.load_balancer.stop_poller()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
