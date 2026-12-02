#!/usr/bin/env python3
"""
Realtime-Venus Duplex & <delegate> Asynchronous Bridge (:18497).

Bridges continuous full-duplex voice/multimodal output from Realtime-Venus
(inclusionAI/Realtime-Venus-Omni / Audio 9B) to the local Fusen meta-model
router (:18496) without blocking the <300 ms real-time voice loop:

  1. Parses <delegate ...>task</delegate> tags out of Realtime-Venus's spoken
     output stream while returning clean spoken_text immediately.
  2. Performs fast (~24 ms) fusen-decision RLCD auto-triage against
     POST /v1/fusen/decide over ["fusen-fast", "fusen", "fusen-max"] with
     instant fallback to "fusen".
  3. Executes delegated coding/research/ops tasks asynchronously on a
     background thread pool via POST /v1/messages with X-Axon-Trace-Id.
  4. Summarizes raw output (stripping code fences, markdown tables, and stack
     traces) into crisp spoken updates + <delegate_result> XML for duplex KV
     timeline injection, while preserving full_text.
  5. Supports instant semantic interruption cancellation via
     POST /v1/venus/delegate/{id}/cancel so stale results are never spoken.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_HOST = os.environ.get("VENUS_BRIDGE_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("VENUS_BRIDGE_PORT", "18497"))
DEFAULT_FUSEN_URL = os.environ.get("FUSEN_BASE_URL", "http://127.0.0.1:18496")
DEFAULT_WORKERS = int(os.environ.get("VENUS_BRIDGE_WORKERS", "8"))
DEFAULT_MAX_HISTORY = int(os.environ.get("VENUS_BRIDGE_MAX_HISTORY", "500"))

TRIAGE_OPTIONS = ("fusen-fast", "fusen", "fusen-max")
ALLOWED_MODES = ("auto", "fusen", "fusen-fast", "fusen-max", "fusen-local")
TERMINAL_STATES = ("completed", "cancelled", "failed")

_DELEGATE_TAG_RE = re.compile(
    r"<delegate(?P<attrs>(?:\s+[^>]*)?)>(?P<body>.*?)</delegate>",
    re.IGNORECASE | re.DOTALL,
)
_ATTR_RE = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))"""
)
_UNCLOSED_DELEGATE_RE = re.compile(r"<delegate(?:\s+[^>]*)?>?$", re.IGNORECASE)

_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?.*?```", re.DOTALL)
_TRACEBACK_RE = re.compile(
    r"Traceback \(most recent call last\):.*?(?=\n\S|\Z)",
    re.DOTALL,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_URL_RE = re.compile(r"https?://\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _now_ts() -> float:
    return time.time()


def _new_delegate_id() -> str:
    return f"vdel_{uuid.uuid4().hex[:10]}"


def _new_trace_id(delegate_id: str) -> str:
    return f"venus-{delegate_id}-{uuid.uuid4().hex[:6]}"


def _parse_attrs(attr_str: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    if not attr_str:
        return attrs
    for match in _ATTR_RE.finditer(attr_str):
        key = match.group(1).strip().lower()
        val = match.group(2)
        if val is None:
            val = match.group(3)
        if val is None:
            val = match.group(4) or ""
        attrs[key] = html.unescape(val.strip())
    return attrs


def parse_venus_delegates(text: str) -> Dict[str, Any]:
    """
    Extract <delegate ...>task</delegate> tags from Realtime-Venus output and
    return clean spoken_text alongside structured delegate specs.

    Returns:
        {
            "spoken_text": str,
            "delegates": [
                {
                    "id": str,
                    "mode": str,
                    "priority": str,
                    "task": str,
                    "attributes": dict[str, str],
                },
                ...
            ],
            "has_delegates": bool,
        }
    """
    if not text:
        return {"spoken_text": "", "delegates": [], "has_delegates": False}

    delegates: List[Dict[str, Any]] = []

    def _replace(match: re.Match[str]) -> str:
        attrs = _parse_attrs(match.group("attrs") or "")
        body = (match.group("body") or "").strip()
        if not body:
            return " "

        raw_mode = attrs.get("mode", "auto").strip().lower()
        mode = raw_mode if raw_mode in ALLOWED_MODES else "auto"
        priority = attrs.get("priority", "normal").strip().lower() or "normal"
        delegate_id = attrs.get("id", "").strip() or _new_delegate_id()

        delegates.append(
            {
                "id": delegate_id,
                "mode": mode,
                "priority": priority,
                "task": body,
                "attributes": attrs,
            }
        )
        return " "

    cleaned = _DELEGATE_TAG_RE.sub(_replace, text)
    # Strip any trailing incomplete opening tag fragment from a streaming chunk.
    cleaned = _UNCLOSED_DELEGATE_RE.sub("", cleaned)
    # Normalize spaces while preserving natural punctuation.
    cleaned = re.sub(r"[ \t\r\n]+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)

    return {
        "spoken_text": cleaned,
        "delegates": delegates,
        "has_delegates": len(delegates) > 0,
    }


def format_for_voice(raw_text: str, max_words: int = 40) -> str:
    """
    Convert arbitrary LLM/tool output into a crisp, natural spoken update
    suitable for Realtime-Venus TTS / duplex injection.

    Strips markdown code fences, markdown tables, Python stack traces, raw
    URLs, and formatting noise while keeping the core answer intact.
    """
    if not raw_text or not raw_text.strip():
        return "Task completed with no text output."

    text = raw_text.strip()
    had_code_block = bool(_CODE_FENCE_RE.search(text))
    text = _CODE_FENCE_RE.sub(" ", text)

    # Remove Python tracebacks while keeping a trailing exception message if present.
    def _collapse_traceback(match: re.Match[str]) -> str:
        lines = [ln.strip() for ln in match.group(0).splitlines() if ln.strip()]
        if len(lines) >= 2 and not lines[-1].startswith(("File ", "Traceback ")):
            return f"Error: {lines[-1]}"
        return " "

    text = _TRACEBACK_RE.sub(_collapse_traceback, text)

    # Filter out markdown table lines, stack frame lines, and horizontal rules.
    kept_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Markdown table separator or pipe table row
        if line.startswith("|") and line.endswith("|"):
            continue
        if re.match(r"^\|?[\s:-]+\|[\s|:-]*$", line):
            continue
        if line.count("|") >= 2:
            continue
        # Horizontal rules
        if re.match(r"^[-*_]{3,}$", line):
            continue
        # Stray stack frame lines
        if re.match(r'^File\s+"[^"]+",\s+line\s+\d+', line):
            continue
        # Strip headings and list markers
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^>\s*", "", line)
        line = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", line)
        if line:
            kept_lines.append(line)

    cleaned = " ".join(kept_lines)
    # Replace markdown links [label](url) with label.
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    # Strip raw URLs and HTML/XML tags.
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    # Strip markdown emphasis and inline backticks.
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"(\*\*|__|\*|~~)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)

    if not cleaned:
        if had_code_block:
            return "Code output is ready in the full result."
        return "Task completed; full details are available."

    if max_words <= 0:
        return ""

    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned

    # Prefer ending at a sentence boundary within the last 40% of the budget.
    clipped = words[:max_words]
    min_boundary = max(1, int(max_words * 0.6))
    for idx in range(len(clipped) - 1, min_boundary - 1, -1):
        if clipped[idx].endswith((".", "!", "?")):
            return " ".join(clipped[: idx + 1])

    tail = " ".join(clipped).rstrip(",;:-")
    return f"{tail}..."


def build_timeline_injection(
    delegate_id: str,
    status: str,
    voice_summary: str,
    selected_tier: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> Optional[str]:
    """
    Build the ready-to-inject <delegate_result ...>...</delegate_result> XML
    block for Realtime-Venus's duplex KV timeline.

    Returns None for non-injectable states (running, queued, cancelled) so
    stale or in-flight results are never injected into the voice stream.
    """
    if status not in ("completed", "failed"):
        return None

    attrs = [
        f'id="{html.escape(delegate_id, quote=True)}"',
        f'status="{html.escape(status, quote=True)}"',
    ]
    if selected_tier:
        attrs.append(f'tier="{html.escape(selected_tier, quote=True)}"')
    if trace_id:
        attrs.append(f'trace_id="{html.escape(trace_id, quote=True)}"')

    body = html.escape(voice_summary or "", quote=False)
    return f"<delegate_result {' '.join(attrs)}>{body}</delegate_result>"


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout_s: float = 30.0,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = resp.getcode() or 200
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw.strip() else {}
            return status, resp_headers, body
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            try:
                body = json.loads(raw) if raw.strip() else {"error": raw or str(exc)}
            except json.JSONDecodeError:
                body = {"error": raw or str(exc)}
            resp_headers = {
                k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])
            }
            return exc.code, resp_headers, body
        finally:
            exc.close()


def triage_delegate_mode(
    task: str,
    fusen_base_url: str = DEFAULT_FUSEN_URL,
    trace_id: Optional[str] = None,
    context: Optional[str] = None,
    timeout_s: float = 1.5,
) -> Dict[str, Any]:
    """
    Call fusen-decision (POST /v1/fusen/decide, ~24 ms single-token RLCD) to
    select the optimal Fusen routing policy among ["fusen-fast", "fusen", "fusen-max"].
    Falls back safely and immediately to "fusen" if unavailable.
    """
    t0 = time.perf_counter()
    prompt_parts = [
        "Select the optimal Fusen execution tier for this voice-delegated background task.",
        "fusen-fast: quick lookup, short answer, simple math/conversion.",
        "fusen: standard coding, research, ops query, or tool call.",
        "fusen-max: deep multi-step architecture, complex debugging, or frontier reasoning.",
        f"Task: {task}",
    ]
    if context:
        prompt_parts.append(f"Context: {context[:400]}")

    payload = {
        "kind": "choice",
        "prompt": "\n".join(prompt_parts),
        "options": list(TRIAGE_OPTIONS),
    }
    headers: Dict[str, str] = {}
    if trace_id:
        headers["X-Axon-Trace-Id"] = trace_id

    url = f"{fusen_base_url.rstrip('/')}/v1/fusen/decide"
    try:
        status, _, body = _http_post_json(url, payload, headers=headers, timeout_s=timeout_s)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        selected = body.get("selected") if isinstance(body, dict) else None
        if status == 200 and selected in TRIAGE_OPTIONS:
            return {
                "selected_model": selected,
                "confidence": body.get("confidence"),
                "probs": body.get("probs"),
                "decision_trace_id": body.get("trace_id"),
                "latency_ms": float(body.get("latency_ms", elapsed_ms)),
                "wall_ms": elapsed_ms,
                "fallback": False,
                "fallback_reason": None,
            }
        reason = f"http_{status}_invalid_selected:{selected}"
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reason = f"{type(exc).__name__}: {exc}"

    return {
        "selected_model": "fusen",
        "confidence": None,
        "probs": None,
        "decision_trace_id": None,
        "latency_ms": elapsed_ms,
        "wall_ms": elapsed_ms,
        "fallback": True,
        "fallback_reason": reason,
    }


def execute_fusen_message(
    task: str,
    model: str,
    fusen_base_url: str = DEFAULT_FUSEN_URL,
    trace_id: Optional[str] = None,
    context: Optional[str] = None,
    max_tokens: int = 1024,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """
    Execute a delegated task against Fusen's Anthropic-compatible
    POST /v1/messages endpoint with X-Axon-Trace-Id propagation.
    """
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": task}],
    }
    if context:
        payload["system"] = context

    headers: Dict[str, str] = {}
    if trace_id:
        headers["X-Axon-Trace-Id"] = trace_id

    url = f"{fusen_base_url.rstrip('/')}/v1/messages"
    status, resp_headers, body = _http_post_json(
        url, payload, headers=headers, timeout_s=timeout_s
    )
    if status != 200:
        raise RuntimeError(f"Fusen /v1/messages HTTP {status}: {body}")

    # Extract text from Anthropic content blocks.
    content = body.get("content", [])
    text_parts: List[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                text_parts.append(block)
    elif isinstance(content, str):
        text_parts.append(content)

    full_text = "\n".join(p for p in text_parts if p).strip()
    fusen_meta = body.get("fusen_meta") if isinstance(body.get("fusen_meta"), dict) else {}
    selected_tier = (
        fusen_meta.get("selected_tier")
        or resp_headers.get("x-fusen-tier")
        or f"fusen:{model}"
    )
    resolved_trace = (
        fusen_meta.get("trace_id")
        or resp_headers.get("x-axon-trace-id")
        or trace_id
    )
    return {
        "full_text": full_text,
        "selected_tier": selected_tier,
        "trace_id": resolved_trace,
        "usage": body.get("usage"),
        "message_id": body.get("id"),
        "model": body.get("model", model),
    }


@dataclass
class DelegateRecord:
    delegate_id: str
    task: str
    requested_mode: str
    selected_model: str
    priority: str
    trace_id: str
    context: Optional[str] = None
    max_words: int = 40
    max_tokens: int = 1024
    status: str = "running"
    selected_tier: Optional[str] = None
    voice_summary: Optional[str] = None
    full_text: Optional[str] = None
    triage_latency_ms: Optional[float] = None
    triage_confidence: Optional[float] = None
    triage_fallback: bool = False
    triage_decision_trace_id: Optional[str] = None
    duration_ms: Optional[float] = None
    usage: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    cancel_reason: Optional[str] = None
    created_at: float = field(default_factory=_now_ts)
    updated_at: float = field(default_factory=_now_ts)
    completed_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    future: Optional[concurrent.futures.Future[Any]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        injectable = self.status in ("completed", "failed") and not self.cancel_event.is_set()
        timeline_injection = (
            build_timeline_injection(
                delegate_id=self.delegate_id,
                status=self.status,
                voice_summary=self.voice_summary or "",
                selected_tier=self.selected_tier,
                trace_id=self.trace_id,
            )
            if injectable
            else None
        )
        return {
            "delegate_id": self.delegate_id,
            "status": self.status,
            "task": self.task,
            "requested_mode": self.requested_mode,
            "selected_model": self.selected_model,
            "priority": self.priority,
            "trace_id": self.trace_id,
            "selected_tier": self.selected_tier,
            "voice_summary": self.voice_summary if injectable else None,
            "full_text": self.full_text if injectable else None,
            "triage_latency_ms": self.triage_latency_ms,
            "triage_confidence": self.triage_confidence,
            "triage_fallback": self.triage_fallback,
            "triage_decision_trace_id": self.triage_decision_trace_id,
            "duration_ms": self.duration_ms,
            "usage": self.usage,
            "error": self.error,
            "cancel_reason": self.cancel_reason,
            "injectable": injectable,
            "timeline_injection": timeline_injection,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
        }


class VenusDelegateBridge:
    """
    Thread-safe asynchronous <delegate> manager for Realtime-Venus -> Fusen.
    """

    def __init__(
        self,
        fusen_base_url: str = DEFAULT_FUSEN_URL,
        max_workers: int = DEFAULT_WORKERS,
        max_history: int = DEFAULT_MAX_HISTORY,
        triage_timeout_s: float = 1.5,
        exec_timeout_s: float = 120.0,
        triage_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        execute_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.fusen_base_url = fusen_base_url.rstrip("/")
        self.max_history = max(10, max_history)
        self.triage_timeout_s = triage_timeout_s
        self.exec_timeout_s = exec_timeout_s
        self._triage_fn = triage_fn or triage_delegate_mode
        self._execute_fn = execute_fn or execute_fusen_message

        self._lock = threading.RLock()
        self._records: "OrderedDict[str, DelegateRecord]" = OrderedDict()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="venus-delegate",
        )
        self._stats: Dict[str, Any] = {
            "spawned": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "triage_calls": 0,
            "triage_fallbacks": 0,
            "triage_total_ms": 0.0,
            "stream_parses": 0,
        }

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _prune_history_locked(self) -> None:
        if len(self._records) <= self.max_history:
            return
        to_remove: List[str] = []
        excess = len(self._records) - self.max_history
        for did, rec in self._records.items():
            if len(to_remove) >= excess:
                break
            if rec.status in TERMINAL_STATES:
                to_remove.append(did)
        for did in to_remove:
            self._records.pop(did, None)

    def submit_delegate(
        self,
        task: str,
        mode: str = "auto",
        context: Optional[str] = None,
        delegate_id: Optional[str] = None,
        priority: str = "normal",
        max_words: int = 40,
        max_tokens: int = 1024,
        triage_timeout_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        task_clean = (task or "").strip()
        if not task_clean:
            raise ValueError("Delegate task must be non-empty.")

        req_mode = (mode or "auto").strip().lower()
        if req_mode not in ALLOWED_MODES:
            req_mode = "auto"

        did = (delegate_id or "").strip() or _new_delegate_id()
        trace_id = _new_trace_id(did)

        triage_latency_ms: Optional[float] = None
        triage_confidence: Optional[float] = None
        triage_fallback = False
        triage_decision_trace_id: Optional[str] = None

        if req_mode == "auto":
            triage = self._triage_fn(
                task=task_clean,
                fusen_base_url=self.fusen_base_url,
                trace_id=trace_id,
                context=context,
                timeout_s=(
                    triage_timeout_override
                    if triage_timeout_override is not None
                    else self.triage_timeout_s
                ),
            )
            selected_model = triage.get("selected_model") or "fusen"
            triage_latency_ms = triage.get("latency_ms")
            triage_confidence = triage.get("confidence")
            triage_fallback = bool(triage.get("fallback", False))
            triage_decision_trace_id = triage.get("decision_trace_id")
            with self._lock:
                self._stats["triage_calls"] += 1
                if triage_fallback:
                    self._stats["triage_fallbacks"] += 1
                if triage_latency_ms is not None:
                    self._stats["triage_total_ms"] += float(triage_latency_ms)
        else:
            selected_model = req_mode

        record = DelegateRecord(
            delegate_id=did,
            task=task_clean,
            requested_mode=req_mode,
            selected_model=selected_model,
            priority=(priority or "normal").strip().lower(),
            trace_id=trace_id,
            context=context,
            max_words=max(5, int(max_words)),
            max_tokens=max(16, int(max_tokens)),
            status="running",
            triage_latency_ms=triage_latency_ms,
            triage_confidence=triage_confidence,
            triage_fallback=triage_fallback,
            triage_decision_trace_id=triage_decision_trace_id,
        )

        with self._lock:
            # Ensure unique ID if caller reused an existing one.
            if did in self._records:
                did = f"{did}_{uuid.uuid4().hex[:4]}"
                record.delegate_id = did
                record.trace_id = _new_trace_id(did)
            self._records[did] = record
            self._stats["spawned"] += 1
            self._prune_history_locked()
            record.future = self._executor.submit(self._run_delegate, record)
            return record.to_dict()

    def _run_delegate(self, record: DelegateRecord) -> None:
        t0 = time.perf_counter()
        if record.cancel_event.is_set():
            return

        try:
            res = self._execute_fn(
                task=record.task,
                model=record.selected_model,
                fusen_base_url=self.fusen_base_url,
                trace_id=record.trace_id,
                context=record.context,
                max_tokens=record.max_tokens,
                timeout_s=self.exec_timeout_s,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            full_text = str(res.get("full_text", ""))
            voice_summary = format_for_voice(full_text, max_words=record.max_words)

            with self._lock:
                if record.cancel_event.is_set() or record.status == "cancelled":
                    # Semantic interruption occurred mid-flight: drop stale output.
                    return
                record.status = "completed"
                record.full_text = full_text
                record.voice_summary = voice_summary
                record.selected_tier = res.get("selected_tier")
                if res.get("trace_id"):
                    record.trace_id = str(res["trace_id"])
                record.usage = res.get("usage")
                record.duration_ms = elapsed_ms
                record.updated_at = _now_ts()
                record.completed_at = record.updated_at
                self._stats["completed"] += 1
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = f"{type(exc).__name__}: {exc}"
            with self._lock:
                if record.cancel_event.is_set() or record.status == "cancelled":
                    return
                record.status = "failed"
                record.error = err_msg
                record.voice_summary = format_for_voice(
                    f"Background task failed: {err_msg}", max_words=record.max_words
                )
                record.duration_ms = elapsed_ms
                record.updated_at = _now_ts()
                record.completed_at = record.updated_at
                self._stats["failed"] += 1

    def parse_and_dispatch(
        self,
        text: str,
        context: Optional[str] = None,
        auto_dispatch: bool = True,
        max_words: int = 40,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        parsed = parse_venus_delegates(text)
        with self._lock:
            self._stats["stream_parses"] += 1

        if not auto_dispatch or not parsed["delegates"]:
            return {
                "spoken_text": parsed["spoken_text"],
                "delegates": parsed["delegates"],
                "has_delegates": parsed["has_delegates"],
                "dispatched": False,
            }

        spawned: List[Dict[str, Any]] = []
        for item in parsed["delegates"]:
            rec_dict = self.submit_delegate(
                task=item["task"],
                mode=item["mode"],
                context=context,
                delegate_id=item["id"],
                priority=item["priority"],
                max_words=max_words,
                max_tokens=max_tokens,
                triage_timeout_override=0.25,
            )
            spawned.append(rec_dict)

        return {
            "spoken_text": parsed["spoken_text"],
            "delegates": spawned,
            "has_delegates": len(spawned) > 0,
            "dispatched": True,
        }

    def get_delegate(self, delegate_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._records.get(delegate_id)
            return rec.to_dict() if rec is not None else None

    def cancel_delegate(
        self, delegate_id: str, reason: str = "user_interrupted"
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._records.get(delegate_id)
            if rec is None:
                return None

            was_cancelled = rec.status == "cancelled"
            rec.cancel_event.set()
            if rec.future is not None:
                rec.future.cancel()

            if rec.status != "cancelled":
                rec.status = "cancelled"
                rec.cancel_reason = reason
                # Clear any output so stale data is never injected.
                rec.voice_summary = None
                rec.full_text = None
                now = _now_ts()
                rec.updated_at = now
                rec.completed_at = now
                if not was_cancelled:
                    self._stats["cancelled"] += 1

            return rec.to_dict()

    def list_delegates(
        self, status: Optional[str] = None, limit: int = 50
    ) -> Dict[str, Any]:
        with self._lock:
            items = list(self._records.values())
        items.reverse()  # newest first
        if status:
            status_norm = status.strip().lower()
            items = [r for r in items if r.status == status_norm]
        sliced = [r.to_dict() for r in items[: max(1, min(limit, 500))]]
        active_count = sum(1 for r in self._records.values() if r.status == "running")
        return {
            "active_count": active_count,
            "total_count": len(self._records),
            "delegates": sliced,
        }

    def health(self) -> Dict[str, Any]:
        with self._lock:
            active_count = sum(1 for r in self._records.values() if r.status == "running")
            triage_calls = self._stats["triage_calls"]
            avg_triage_ms = (
                round(self._stats["triage_total_ms"] / triage_calls, 2)
                if triage_calls > 0
                else 0.0
            )
            stats = {
                "spawned": self._stats["spawned"],
                "completed": self._stats["completed"],
                "cancelled": self._stats["cancelled"],
                "failed": self._stats["failed"],
                "stream_parses": self._stats["stream_parses"],
                "triage_calls": triage_calls,
                "triage_fallbacks": self._stats["triage_fallbacks"],
                "avg_triage_ms": avg_triage_ms,
            }
            total = len(self._records)

        return {
            "ok": True,
            "service": "venus-delegate-bridge",
            "fusen_base_url": self.fusen_base_url,
            "active_delegates": active_count,
            "total_delegates": total,
            "stats": stats,
        }


def make_handler(bridge: VenusDelegateBridge) -> type[BaseHTTPRequestHandler]:
    class VenusDelegateHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("VENUS_BRIDGE_QUIET") == "1":
                return
            sys.stderr.write(f"[venus-bridge] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError:
                return None, "Invalid Content-Length header"
            if length > 2 * 1024 * 1024:
                return None, "Payload too large (max 2 MiB)"
            if length <= 0:
                return {}, None
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                return None, f"Invalid JSON: {exc}"
            if not isinstance(parsed, dict):
                return None, "JSON body must be an object"
            return parsed, None

        def do_GET(self) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path.rstrip("/") or "/"
            query = urllib.parse.parse_qs(parsed_url.query)

            if path == "/healthz":
                self._send_json(200, bridge.health())
                return

            if path == "/v1/venus/delegates":
                status_filter = query.get("status", [None])[0]
                try:
                    limit = int(query.get("limit", ["50"])[0])
                except ValueError:
                    limit = 50
                self._send_json(200, bridge.list_delegates(status=status_filter, limit=limit))
                return

            m = re.match(r"^/v1/venus/delegate/([^/]+)$", path)
            if m:
                did = urllib.parse.unquote(m.group(1))
                rec = bridge.get_delegate(did)
                if rec is None:
                    self._send_json(404, {"error": f"Delegate not found: {did}"})
                    return
                self._send_json(200, rec)
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path.rstrip("/") or "/"

            if path == "/v1/venus/stream_parse":
                body, err = self._read_json()
                if err is not None or body is None:
                    self._send_json(400, {"error": err or "Bad request"})
                    return
                text = body.get("text")
                if not isinstance(text, str):
                    self._send_json(400, {"error": "Field 'text' (string) is required"})
                    return
                result = bridge.parse_and_dispatch(
                    text=text,
                    context=body.get("context"),
                    auto_dispatch=bool(body.get("auto_dispatch", True)),
                    max_words=int(body.get("max_words", 40)),
                    max_tokens=int(body.get("max_tokens", 1024)),
                )
                self._send_json(200, result)
                return

            if path == "/v1/venus/delegate":
                body, err = self._read_json()
                if err is not None or body is None:
                    self._send_json(400, {"error": err or "Bad request"})
                    return
                task = body.get("task")
                if not isinstance(task, str) or not task.strip():
                    self._send_json(400, {"error": "Field 'task' (non-empty string) is required"})
                    return
                try:
                    rec = bridge.submit_delegate(
                        task=task,
                        mode=str(body.get("mode", "auto")),
                        context=body.get("context"),
                        delegate_id=body.get("id"),
                        priority=str(body.get("priority", "normal")),
                        max_words=int(body.get("max_words", 40)),
                        max_tokens=int(body.get("max_tokens", 1024)),
                    )
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(202, rec)
                return

            m = re.match(r"^/v1/venus/delegate/([^/]+)/cancel$", path)
            if m:
                did = urllib.parse.unquote(m.group(1))
                body, err = self._read_json()
                if err is not None or body is None:
                    self._send_json(400, {"error": err or "Bad request"})
                    return
                reason = str(body.get("reason", "user_interrupted"))
                rec = bridge.cancel_delegate(did, reason=reason)
                if rec is None:
                    self._send_json(404, {"error": f"Delegate not found: {did}"})
                    return
                self._send_json(200, rec)
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    return VenusDelegateHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    bridge: Optional[VenusDelegateBridge] = None,
) -> Tuple[ReusableThreadingHTTPServer, VenusDelegateBridge]:
    active_bridge = bridge or VenusDelegateBridge()
    handler_cls = make_handler(active_bridge)
    server = ReusableThreadingHTTPServer((host, port), handler_cls)
    return server, active_bridge


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Realtime-Venus Duplex & <delegate> Asynchronous Bridge (:18497)"
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Bind address (default: 127.0.0.1; use 0.0.0.0 for Tailscale 100.83.207.2)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Listen port (default: 18497)",
    )
    parser.add_argument(
        "--fusen-url",
        default=DEFAULT_FUSEN_URL,
        help="Fusen meta-model router base URL (default: http://127.0.0.1:18496)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Background execution thread pool size (default: 8)",
    )
    args = parser.parse_args(argv)

    bridge = VenusDelegateBridge(
        fusen_base_url=args.fusen_url,
        max_workers=args.workers,
    )
    server, _ = create_server(host=args.host, port=args.port, bridge=bridge)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    sys.stderr.write(
        f"[venus-bridge] Listening on http://{args.host}:{args.port} -> Fusen {args.fusen_url}\n"
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        bridge.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
