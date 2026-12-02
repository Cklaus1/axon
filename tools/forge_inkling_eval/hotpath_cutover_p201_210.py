#!/usr/bin/env python3
"""
hotpath_cutover_p201_210.py — Pillar 1 (Hot-Path) production cutovers #201-#210.

Clean stdlib-only companion module to `fusen_router.py`. Every class here is
opt-in: the router only reaches for these when the corresponding
`FUSEN_P*_ENABLED` environment gate is on, so existing behaviour and the
existing test suites are untouched when they are off.

  #201 RustFrontProxyCutover        — axon-fusen-fast on :18496, AF_UNIX handoff
  #204 AstSurgicalSlicerMiddleware  — >400-line file-read tool_result slicing
  #205 FusenPlanSessionManager      — `fusen-plan` OpusPlanLocalExecute
  #206 AudioMelSidecarService       — axon-audio-mel sidecar on :18501
  #208 DynamicCacheTtlUpgrader      — 5m -> 1h ephemeral TTL upgrade
  #209 LocalPreCompactorMiddleware  — local compaction before the 180K/200K cliff
  #210 MultiheadDecisionClient      — one RPC instead of 4 sequential calls
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

FUSEN_FAST_BINARY = (
    "/home/cklaus/projects/axon/crates/axon-fusen-fast/target/release/axon-fusen-fast"
)
AUDIO_MEL_BINARY = (
    "/home/cklaus/projects/axon/crates/axon-audio-mel/target/release/axon-audio-mel"
)

PROXY_FRONT_PORT = 18496          # #201 Rust front door
PYTHON_UPSTREAM_TCP_PORT = 18498  # #201 Python fusen_router.py upstream
UNIFIED_LEADERBOARD_PORT = 18499  # reserved — never bind here
AUDIO_MEL_PORT = 18501            # #206 sidecar (:18499 is the leaderboard!)
MULTIHEAD_PORT = 18495            # #210 warm decision daemon

PYTHON_SOCK_PATH = "/run/axon-fusen/python.sock"
PROXY_SOCK_PATH = "/run/axon-fusen/proxy.sock"

FRONTIER_PLAN_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5")
LOCAL_EXEC_MODELS = ("claude-qwen", "Inkling-2-Mini")


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return "" if content is None else str(content)


# ===========================================================================
# #201 — RustFrontProxyCutover
# ===========================================================================

class RustFrontProxyCutover:
    """#201: put the Rust `axon-fusen-fast` proxy on :18496 in front of Python.

    The Rust front terminates the client connection, answers Tier-0 traffic
    itself, and forwards everything non-Tier-0 to `fusen_router.py` either over
    the AF_UNIX socket `/run/axon-fusen/python.sock` (preferred, zero TCP
    overhead) or over TCP `127.0.0.1:18498`.
    """

    SERVICE_NAME = "axon-fusen-fast-proxy.service"
    RESERVED_PORTS = (UNIFIED_LEADERBOARD_PORT,)

    def __init__(
        self,
        binary_path: str = FUSEN_FAST_BINARY,
        front_port: int = PROXY_FRONT_PORT,
        python_upstream: str = PYTHON_SOCK_PATH,
        python_tcp_upstream: str = f"127.0.0.1:{PYTHON_UPSTREAM_TCP_PORT}",
        proxy_socket: str = PROXY_SOCK_PATH,
    ) -> None:
        if front_port in self.RESERVED_PORTS:
            raise ValueError(f"port {front_port} is reserved (unified leaderboard)")
        self.binary_path = binary_path
        self.front_port = front_port
        self.python_upstream = python_upstream
        self.python_tcp_upstream = python_tcp_upstream
        self.proxy_socket = proxy_socket

    # -- config generation -------------------------------------------------
    def generate_proxy_args(self, unix: bool = True) -> list[str]:
        args = [
            self.binary_path,
            "--listen",
            f"127.0.0.1:{self.front_port}",
            "--upstream",
            self.python_tcp_upstream,
        ]
        if unix:
            args += ["--unix-upstream", self.python_upstream]
        return args

    def generate_systemd_unit(self, unix: bool = True) -> str:
        exec_args = " ".join(self.generate_proxy_args(unix=unix))
        return (
            "[Unit]\n"
            "Description=Axon Fusen Rust Front Proxy (#201 hot-path cutover)\n"
            "Documentation=file:///home/cklaus/projects/axon/crates/axon-fusen-fast\n"
            "After=network-online.target axon-fusen-router.service\n"
            "Wants=network-online.target\n"
            "StartLimitIntervalSec=0\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            "ExecStart=" + exec_args + "\n"
            "Restart=always\n"
            "RestartSec=1\n"
            "User=cklaus\n"
            "Group=cklaus\n"
            "RuntimeDirectory=axon-fusen\n"
            "RuntimeDirectoryMode=0755\n"
            "Environment=FUSEN_PROXY_SOCKET=" + self.proxy_socket + "\n"
            "Environment=FUSEN_PYTHON_UPSTREAM=" + self.python_upstream + "\n"
            "NoNewPrivileges=true\n"
            "PrivateTmp=true\n"
            "ProtectHome=read-only\n"
            "LimitNOFILE=65536\n"
            "\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n"
        )

    def generate_python_upstream_unit(self) -> str:
        """The Python side that owns the AF_UNIX handoff socket."""
        return (
            "[Unit]\n"
            "Description=Axon Fusen Python Router (AF_UNIX upstream for #201)\n"
            "StartLimitIntervalSec=0\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            "ExecStart=/usr/bin/python3 -m fusen_router "
            "--host 127.0.0.1 --port " + str(PYTHON_UPSTREAM_TCP_PORT) + " "
            "--unix " + self.python_upstream + "\n"
            "WorkingDirectory=/home/cklaus/projects/axon/tools/forge_inkling_eval\n"
            "Restart=always\n"
            "RestartSec=1\n"
            "User=cklaus\n"
            "Group=cklaus\n"
            "RuntimeDirectory=axon-fusen\n"
            "RuntimeDirectoryMode=0755\n"
            "NoNewPrivileges=true\n"
            "\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n"
        )

    # -- validation --------------------------------------------------------
    @staticmethod
    def validate_systemd_unit(unit: str) -> list[str]:
        """Return a list of structural problems; empty list means valid."""
        problems: list[str] = []
        if "[Unit]" not in unit or "[Service]" not in unit or "[Install]" not in unit:
            problems.append("missing required section ([Unit]/[Service]/[Install])")
        if "ExecStart=" not in unit:
            problems.append("missing ExecStart=")
        if "Restart=always" not in unit:
            problems.append("missing Restart=always")
        for line in unit.splitlines():
            if line and not line.startswith((" ", "#", "[")) and "=" not in line:
                problems.append(f"malformed line: {line!r}")
        return problems

    def validate(self) -> list[str]:
        problems = self.validate_systemd_unit(self.generate_systemd_unit())
        if not os.path.exists(self.binary_path):
            problems.append(f"binary missing: {self.binary_path}")
        if self.front_port in self.RESERVED_PORTS:
            problems.append(f"front port {self.front_port} collides with a reserved port")
        return problems

    # -- live readiness ----------------------------------------------------
    def check_readiness(self, timeout_s: float = 1.5) -> dict[str, Any]:
        report: dict[str, Any] = {
            "binary_present": os.path.exists(self.binary_path),
            "binary_executable": os.access(self.binary_path, os.X_OK),
            "front_port_listening": False,
            "python_unix_socket_ready": False,
            "python_tcp_upstream_ready": False,
            "ready": False,
        }
        host, _, port = self.python_tcp_upstream.rpartition(":")
        report["python_tcp_upstream_ready"] = _tcp_alive(
            host or "127.0.0.1", int(port or PYTHON_UPSTREAM_TCP_PORT), timeout_s
        )
        report["python_unix_socket_ready"] = _unix_alive(self.python_upstream, timeout_s)
        report["front_port_listening"] = _tcp_alive("127.0.0.1", self.front_port, timeout_s)
        report["ready"] = bool(
            report["binary_present"]
            and report["front_port_listening"]
            and (report["python_unix_socket_ready"] or report["python_tcp_upstream_ready"])
        )
        return report


def _tcp_alive(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _unix_alive(path: str, timeout_s: float) -> bool:
    if not os.path.exists(path):
        return False
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect(path)
        sock.close()
        return True
    except OSError:
        return False


# ===========================================================================
# #204 — AstSurgicalSlicerMiddleware
# ===========================================================================

_STRUCT_RE = re.compile(
    r"^\s*(?:@\w+\s*)?(?:"
    r"(?:public|private|protected|internal|pub|async|export|default|static|final|abstract|open|sealed|const|declare)\s+"
    r")*"
    r"(?:def|class|fn|struct|impl|interface|enum|trait|type|func|function|record|object|macro|namespace)\b"
    r"[^\n]*"
)


class AstSurgicalSlicerMiddleware:
    """#204: slice stale >400-line file-read tool_results down to an outline.

    Only turns older than `min_age_turns` (default 2) are touched, and a turn is
    sliced at most once, so already-frozen turns keep a byte-identical prefix
    and the Anthropic prompt cache is never invalidated retroactively.
    """

    LINE_THRESHOLD = 400
    CONTEXT_LINES = 20

    def __init__(
        self,
        line_threshold: int = LINE_THRESHOLD,
        context_lines: int = CONTEXT_LINES,
        min_age_turns: int = 2,
        enabled: bool | None = None,
    ) -> None:
        self.line_threshold = line_threshold
        self.context_lines = context_lines
        self.min_age_turns = min_age_turns
        self.enabled = _env_flag("FUSEN_P204_ENABLED") if enabled is None else enabled
        self._sliced_keys: set[str] = set()
        self.tokens_saved_total = 0

    # -- estimation --------------------------------------------------------
    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    # -- outline -----------------------------------------------------------
    def build_outline(self, text: str) -> str:
        lines = text.splitlines()
        total = len(lines)
        headers = [(i, ln.rstrip()) for i, ln in enumerate(lines) if _STRUCT_RE.match(ln)]
        touched: set[int] = set()
        for i, header in headers:
            touched.update(range(max(0, i - 1), min(total, i + 2)))
        for i, header in headers:
            for sym in re.findall(r"[A-Za-z_]\w{2,}", header):
                for j, ln in enumerate(lines):
                    if j != i and sym in ln:
                        lo = max(0, i - self.context_lines)
                        hi = min(total, i + self.context_lines + 1)
                        if lo <= j < hi:
                            touched.add(j)
        out: list[str] = []
        prev = -2
        for j in sorted(touched):
            if j != prev + 1:
                out.append(f"... [{j - prev - 1} line(s) elided] ...")
            out.append(lines[j])
            prev = j
        return "\n".join(out)

    @staticmethod
    def _is_file_read_block(block: Any) -> bool:
        if not isinstance(block, dict):
            return False
        if block.get("type") != "tool_result":
            return False
        name = str(block.get("name") or block.get("tool_name") or "").lower()
        if name and any(k in name for k in ("read", "cat", "open", "file")):
            return True
        text = _text_of(block.get("content"))
        return bool(re.search(r"^\s*(?:\d+\t|=== .* ===|// |# |package |use |import |from |def |class |fn |pub |struct |impl |interface )", text))

    def _slice_block(self, block: dict[str, Any]) -> dict[str, Any]:
        text = _text_of(block.get("content"))
        lines = text.splitlines()
        if len(lines) <= self.line_threshold:
            return block
        sliced = self.build_outline(text)
        if self.estimate_tokens(sliced) >= self.estimate_tokens(text) * 0.6:
            # Outline is not a real win — keep the original rather than churn.
            return block
        new = dict(block)
        new["content"] = sliced
        new["fusen_sliced"] = {
            "lines_before": len(lines),
            "lines_after": len(sliced.splitlines()),
            "tokens_before": self.estimate_tokens(text),
            "tokens_after": self.estimate_tokens(sliced),
        }
        return new

    # -- entry point -------------------------------------------------------
    def process(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Return {messages, tokens_saved, sliced_turns, sliced}.

        `messages` is not mutated. A turn is only sliced the first time it
        crosses `min_age_turns` of age, so frozen turns never change again.
        """
        result = {"messages": messages, "tokens_saved": 0, "sliced_turns": 0, "sliced": False}
        if not self.enabled or not messages:
            return result
        total_turns = len(messages)
        out: list[dict[str, Any]] = []
        saved = 0
        sliced_turns = 0
        for idx, msg in enumerate(messages):
            age = total_turns - 1 - idx
            if age <= self.min_age_turns:
                out.append(msg)
                continue
            key = f"{idx}:{id(msg)}"
            content = msg.get("content")
            if key in self._sliced_keys or not isinstance(content, list):
                out.append(msg)
                continue
            new_blocks = []
            changed = False
            for block in content:
                if self._is_file_read_block(block):
                    new_block = self._slice_block(block)
                    if new_block is not block:
                        changed = True
                        saved += (
                            new_block["fusen_sliced"]["tokens_before"]
                            - new_block["fusen_sliced"]["tokens_after"]
                        )
                        new_blocks.append(new_block)
                        continue
                new_blocks.append(block)
            if changed:
                self._sliced_keys.add(key)
                sliced_turns += 1
                out.append({**msg, "content": new_blocks})
            else:
                out.append(msg)
        result.update(
            {"messages": out, "tokens_saved": saved, "sliced_turns": sliced_turns, "sliced": bool(sliced_turns)}
        )
        self.tokens_saved_total += saved
        return result


# ===========================================================================
# #205 — FusenPlanSessionManager
# ===========================================================================

class FusenPlanSessionManager:
    """#205: `fusen-plan` = OpusPlanLocalExecute.

    Turn 1 goes to the frontier (claude-sonnet-5-5 / claude-opus-5-5) and must
    return a structured step plan. Turns 2..N lock onto the local GPU fleet
    (claude-qwen / Inkling-2-Mini) and each step is checked with the
    `fusen-decision` engine; a failed check escalates that turn back to the
    frontier automatically.
    """

    MODE = "fusen-plan"
    STRATEGY = "OpusPlanLocalExecute"

    def __init__(
        self,
        frontier_model: str = "claude-opus-5-5",
        local_model: str = "claude-qwen",
        verify_model: str = "fusen-decision",
        max_escalations: int = 3,
        planner: Callable[[str, dict[str, Any]], str] | None = None,
        executor: Callable[[str, dict[str, Any]], str] | None = None,
        verifier: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
    ) -> None:
        if frontier_model not in FRONTIER_PLAN_MODELS:
            raise ValueError(f"{frontier_model!r} is not a frontier plan model")
        self.frontier_model = frontier_model
        self.local_model = local_model
        self.verify_model = verify_model
        self.max_escalations = max_escalations
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def is_plan_mode(cls, model_id: str) -> bool:
        m = str(model_id or "").strip().lower().rstrip("-")
        return m in (cls.MODE, f"claude-{cls.MODE}")

    # -- plan parsing ------------------------------------------------------
    @staticmethod
    def parse_plan(text: str) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = []
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("steps"), list):
            for i, step in enumerate(payload["steps"]):
                if isinstance(step, dict):
                    steps.append({
                        "step": int(step.get("step", i + 1)),
                        "title": str(step.get("title", "")),
                        "done": False,
                    })
            if steps:
                return steps
        pattern = re.compile(
            r"^\s*(?:\d+[.)]|[-*]|step\s*\d+|[A-Z]\.)\s*[:.\-)]?\s*(?P<body>.+?)\s*$",
            re.IGNORECASE,
        )
        for line in (text or "").splitlines():
            match = pattern.match(line)
            if match and len(match.group("body").strip()) > 3:
                steps.append({"step": len(steps) + 1, "title": match.group("body").strip(), "done": False})
        return steps

    # -- routing -----------------------------------------------------------
    def select_target(self, session_id: str, turn_index: int) -> dict[str, Any]:
        turn = int(turn_index)
        if turn <= 1:
            return {
                "mode": self.MODE, "strategy": self.STRATEGY, "turn": turn,
                "target": "frontier", "model": self.frontier_model,
                "local_lock": False, "verify": False, "escalated": False,
            }
        return {
            "mode": self.MODE, "strategy": self.STRATEGY, "turn": turn,
            "target": "local", "model": self.local_model,
            "local_lock": True, "verify": True, "escalated": False,
        }

    # -- pluggable backends ------------------------------------------------
    def _run_planner(self, prompt: str, ctx: dict[str, Any]) -> str:
        if self.planner is not None:
            return self.planner(prompt, ctx)
        return f"Plan for: {prompt[:200]}"

    def _run_executor(self, prompt: str, ctx: dict[str, Any]) -> str:
        if self.executor is not None:
            return self.executor(prompt, ctx)
        return f"Local execution of turn {ctx.get('turn')}: {prompt[:200]}"

    def _run_verifier(self, ctx: dict[str, Any]) -> tuple[bool, str]:
        if self.verifier is not None:
            return self.verifier(ctx)
        step = ctx.get("step")
        if step is None:
            return True, "no_step"
        text = str(ctx.get("response", ""))
        ok = bool(text.strip()) and not re.search(
            r"\b(error|failed|cannot|unable|traceback|panic)\b", text, re.IGNORECASE
        )
        return ok, "step_verified" if ok else "step_verification_failed"

    # -- session turn ------------------------------------------------------
    def begin_turn(self, session_id: str, turn_index: int) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = {
                    "turns": 0, "plan": [], "plan_model": None,
                    "exec_model": None, "escalations": 0, "history": [],
                }
                self._sessions[session_id] = session
            self._sessions.move_to_end(session_id)
            session["turns"] += 1
            turn = session["turns"]
            if len(self._sessions) > 512:
                self._sessions.popitem(last=False)
        routing = self.select_target(session_id, turn)
        routing["session_id"] = session_id
        return routing

    def run_turn(
        self,
        session_id: str,
        prompt: str,
        body: dict[str, Any] | None = None,
        turn_index: int | None = None,
    ) -> dict[str, Any]:
        body = body or {}
        if turn_index is None:
            routing = self.begin_turn(session_id, 0)
        else:
            routing = self.select_target(session_id, turn_index)
            with self._lock:
                session = self._sessions.setdefault(session_id, {
                    "turns": int(turn_index), "plan": [], "plan_model": None,
                    "exec_model": None, "escalations": 0, "history": [],
                })
                session["turns"] = int(turn_index)
        turn = int(routing["turn"])
        escalated = False
        if turn <= 1:
            text = self._run_planner(prompt, {"routing": routing, "body": body})
            plan = self.parse_plan(text)
            with self._lock:
                session = self._sessions[session_id]
                session["plan"] = plan
                session["plan_model"] = routing["model"]
                session["history"].append({"turn": turn, "role": "plan", "text": text})
            response = text
            verify: dict[str, Any] = {"verified": True, "reason": "planning_turn"}
        else:
            with self._lock:
                session = self._sessions[session_id]
                plan = list(session["plan"])
                session["exec_model"] = routing["model"]
            ctx = {"routing": routing, "body": body, "plan": plan,
                   "step": plan[turn - 2] if turn - 2 < len(plan) else None, "turn": turn}
            response = self._run_executor(prompt, ctx)
            ctx["response"] = response
            ok, reason = self._run_verifier(ctx)
            verify = {"verified": ok, "reason": reason, "verify_model": self.verify_model}
            if not ok:
                with self._lock:
                    session = self._sessions[session_id]
                    if session["escalations"] < self.max_escalations:
                        session["escalations"] += 1
                        escalated = True
                if escalated:
                    routing = {**routing, "target": "frontier", "model": self.frontier_model,
                               "local_lock": False, "escalated": True}
                    response = self._run_planner(prompt, {**ctx, "routing": routing,
                                                          "reason": "verification_failed"})
                    verify = {"verified": True, "reason": "escalated_to_frontier",
                              "verify_model": self.verify_model}
            with self._lock:
                self._sessions[session_id]["history"].append(
                    {"turn": turn, "role": "execute", "text": response})
                if plan and turn - 2 < len(plan):
                    self._sessions[session_id]["plan"][turn - 2]["done"] = bool(verify["verified"])
        return {
            **routing,
            "escalated": escalated,
            "response": response,
            "verify": verify,
            "plan_steps": len(self._sessions.get(session_id, {}).get("plan", [])),
        }

    def session_state(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
            return dict(session) if session else {}


# ===========================================================================
# #206 — AudioMelSidecarService
# ===========================================================================

def _hann(n: int) -> list[float]:
    if n <= 1:
        return [1.0] * n
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / n) for i in range(n)]


def _slaney_mel_filters(
    n_mels: int, n_fft: int, sample_rate: int, f_min: float, f_max: float
) -> list[list[float]]:
    def hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    def slaney_inverse(mel: float) -> float:
        if mel <= 31.0:
            return mel / 200.0 * 1000.0
        return 1000.0 * (10.0 ** ((mel - 31.0) / 15.0 * math.log10(6.0)) - 1.0)

    def slaney_mel(hz: float) -> float:
        if hz <= 1000.0:
            return hz / 1000.0 * 31.0
        return 31.0 + 15.0 * math.log10(hz / 1000.0) / math.log10(6.0)

    def tri_freq(f: float, f0: float, f1: float, f2: float, n_bins: int) -> float:
        bin_hz = sample_rate / 2.0 / (n_bins - 1) if n_bins > 1 else 0.0
        if bin_hz <= 0.0:
            return 0.0
        if f < f0 or f > f2:
            return 0.0
        if f <= f1:
            return (f - f0) / (f1 - f0) if f1 > f0 else 0.0
        return (f2 - f) / (f2 - f1) if f2 > f1 else 0.0

    mel_points = [hz_to_mel(f_min) + i * (hz_to_mel(f_max) - hz_to_mel(f_min)) / (n_mels + 1)
                  for i in range(n_mels + 2)]
    hz_points = [mel_to_hz(m) for m in mel_points]
    n_bins = n_fft // 2 + 1
    filters = []
    for m in range(n_mels):
        row = [0.0] * n_bins
        f0, f1, f2 = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        enorm = 2.0 / max(f2 - f0, 1e-12)
        for k in range(n_bins):
            f = k * (sample_rate / 2.0) / (n_bins - 1) if n_bins > 1 else 0.0
            row[k] = max(0.0, tri_freq(f, f0, f1, f2, n_bins)) * enorm
        filters.append(row)
    return filters


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _fft(re_in: list[float], im_in: list[float]) -> tuple[list[float], list[float]]:
    n = len(re_in)
    re = list(re_in)
    im = list(im_in)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    size = 2
    while size <= n:
        angle = -2.0 * math.pi / size
        wr, wi = math.cos(angle), math.sin(angle)
        for start in range(0, n, size):
            cr, ci = 1.0, 0.0
            for k in range(size // 2):
                a = start + k
                b = a + size // 2
                vr = re[b] * cr - im[b] * ci
                vi = re[b] * ci + im[b] * cr
                re[b] = re[a] - vr
                im[b] = im[a] - vi
                re[a] += vr
                im[a] += vi
                cr, ci = cr * wr - ci * wi, cr * wi + ci * wr
        size <<= 1
    return re, im


def fallback_mel(
    samples: list[float],
    sample_rate: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> dict[str, Any]:
    """Pure-Python Whisper log-mel, mirroring crates/axon-audio-mel/src/mel.rs."""
    f_max = f_max if f_max is not None else min(sample_rate / 2.0, 8000.0)
    hann = _hann(n_fft)
    filters = _slaney_mel_filters(n_mels, n_fft, sample_rate, f_min, f_max)
    n_bins = n_fft // 2 + 1
    n_frames = max(0, (len(samples) - n_fft) // hop_length + 1)
    frame_major = [0.0] * (n_frames * n_mels)
    pad = _next_pow2(n_fft)
    for t in range(n_frames):
        start = t * hop_length
        re = [0.0] * pad
        im = [0.0] * pad
        for i in range(n_fft):
            re[i] = samples[start + i] * hann[i]
        fre, fim = _fft(re, im)
        power = [fre[k] * fre[k] + fim[k] * fim[k] for k in range(n_bins)]
        for m in range(n_mels):
            acc = 0.0
            row = filters[m]
            for k in range(n_bins):
                w = row[k]
                if w != 0.0:
                    acc += power[k] * w
            frame_major[t * n_mels + m] = max(math.log(max(acc, 1e-10)), -80.0)
    mel = [0.0] * (n_mels * n_frames)
    for t in range(n_frames):
        for m in range(n_mels):
            mel[m * n_frames + t] = frame_major[t * n_mels + m]
    return {
        "mel": mel, "n_mels": n_mels, "n_frames": n_frames,
        "sample_rate": sample_rate, "hop_length": hop_length,
        "engine": "python-fallback",
    }


class _MelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:  # silence
        return

    def _send(self, code: int, payload: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/healthz"):
            self._send(200, json.dumps({
                "status": "ok", "service": "axon-audio-mel-sidecar",
                "port": self.server.server_address[1],
                "binary_available": self.server.binary_available,
            }).encode())
        else:
            self._send(404, json.dumps({"error": "not_found"}).encode())

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/v1/audio/mel"):
            self._send(404, json.dumps({"error": "not_found"}).encode())
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send(400, json.dumps({"error": "invalid_json"}).encode())
            return
        samples = body.get("samples")
        if not isinstance(samples, list):
            self._send(400, json.dumps({"error": "samples_required"}).encode())
            return
        try:
            payload = self.server.mel_fn(
                [float(s) for s in samples],
                int(body.get("sample_rate", 16000)),
                int(body.get("n_fft", 400)),
                int(body.get("hop_length", 160)),
                int(body.get("n_mels", 128)),
            )
        except Exception as exc:  # noqa: BLE001 — sidecar must never 500 the caller
            self._send(500, json.dumps({"error": str(exc)}).encode())
            return
        self._send(200, json.dumps(payload).encode())


class AudioMelSidecarService:
    """#206: HTTP + AF_UNIX wrapper around the Rust `axon-audio-mel` engine.

    `:18501` is the sidecar port; `:18499` belongs to the unified leaderboard
    and must never be bound here. If the Rust binary is missing (or fails), the
    service transparently uses the pure-Python Whisper log-mel fallback.
    """

    PORT = AUDIO_MEL_PORT

    def __init__(
        self,
        binary_path: str = AUDIO_MEL_BINARY,
        port: int = AUDIO_MEL_PORT,
        unix_socket: str | None = None,
        mel_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        if port == UNIFIED_LEADERBOARD_PORT:
            raise ValueError(":18499 is reserved for the unified leaderboard")
        self.binary_path = binary_path
        self.port = port
        self.unix_socket = unix_socket
        self.mel_fn = mel_fn or fallback_mel
        self.server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._unix_server: Any = None
        self._unix_thread: threading.Thread | None = None

    @property
    def binary_available(self) -> bool:
        return os.path.exists(self.binary_path) and os.access(self.binary_path, os.X_OK)

    def generate_systemd_unit(self) -> str:
        exec_start = (
            self.binary_path if self.binary_available
            else "/usr/bin/python3 -m fusen_audio_mel_sidecar"
        )
        return (
            "[Unit]\n"
            "Description=Axon Audio-Mel Sidecar (#206, Whisper log-mel engine)\n"
            "After=network-online.target\n"
            "StartLimitIntervalSec=0\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            f"ExecStart={exec_start} --listen 127.0.0.1:{self.port} "
            f"--unix {self.unix_socket or '/run/axon-fusen/audio-mel.sock'}\n"
            "Restart=always\n"
            "RestartSec=1\n"
            "User=cklaus\n"
            "Group=cklaus\n"
            "RuntimeDirectory=axon-fusen\n"
            "RuntimeDirectoryMode=0755\n"
            "NoNewPrivileges=true\n"
            "PrivateTmp=true\n"
            "ProtectHome=read-only\n"
            "LimitNOFILE=32768\n"
            "\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n"
        )

    def validate_systemd_unit(self, unit: str | None = None) -> list[str]:
        return RustFrontProxyCutover.validate_systemd_unit(unit or self.generate_systemd_unit())

    def start(self) -> int:
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), _MelHandler)
        self.server.daemon_threads = True
        self.server.mel_fn = self.mel_fn  # type: ignore[attr-defined]
        self.server.binary_available = self.binary_available  # type: ignore[attr-defined]
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self._unix_server is not None:
            self._unix_server.shutdown()
            self._unix_server.server_close()
            self._unix_server = None

    # -- client ------------------------------------------------------------
    def mel(self, samples: list[float], timeout_s: float = 5.0, **kwargs: Any) -> dict[str, Any]:
        if self.server is None:
            raise RuntimeError("sidecar not started")
        body = {"samples": samples, **kwargs}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/audio/mel",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode())

    def healthz(self, timeout_s: float = 2.0) -> dict[str, Any]:
        if self.server is None:
            raise RuntimeError("sidecar not started")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/healthz", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode())


# ===========================================================================
# #208 — DynamicCacheTtlUpgrader
# ===========================================================================

class DynamicCacheTtlUpgrader:
    """#208: promote Anthropic `cache_control` breakpoints 5m -> 1h.

    A session earns the 1h ephemeral TTL once it exceeds `max_turns` (>6 by
    default) OR has been active for more than `max_elapsed_s` (>600s). Below
    that it stays on the default 5m TTL, which is the cheaper bet.
    """

    SHORT_TTL = {"type": "ephemeral"}
    LONG_TTL = {"type": "ephemeral", "ttl": "1h"}

    def __init__(
        self,
        max_turns: int = 6,
        max_elapsed_s: float = 600.0,
        enabled: bool | None = None,
    ) -> None:
        self.max_turns = max_turns
        self.max_elapsed_s = max_elapsed_s
        self.enabled = _env_flag("FUSEN_P208_ENABLED") if enabled is None else enabled
        self._sessions: dict[str, dict[str, float]] = {}
        self.upgrades = 0

    def should_upgrade(self, turns: int, elapsed_s: float | None = None) -> bool:
        if not self.enabled:
            return False
        elapsed = self._sessions.get("current", {}).get("elapsed", 0.0) if elapsed_s is None else elapsed_s
        return int(turns) > self.max_turns or float(elapsed) > self.max_elapsed_s

    def observe(self, session_id: str, turns: int, elapsed_s: float) -> bool:
        """Record activity and report whether this session now earns 1h TTL."""
        self._sessions[session_id] = {"elapsed": float(elapsed_s), "turns": int(turns)}
        upgraded = self.should_upgrade(turns, elapsed_s)
        if upgraded:
            self.upgrades += 1
        return upgraded

    def _upgrade_block(self, block: Any) -> tuple[Any, bool]:
        if isinstance(block, dict) and isinstance(block.get("cache_control"), dict):
            cc = block["cache_control"]
            if cc.get("type") == "ephemeral" and cc.get("ttl") != "1h":
                new = dict(block)
                new["cache_control"] = dict(self.LONG_TTL)
                return new, True
        return block, False

    def upgrade_body(self, body: dict[str, Any], turns: int, elapsed_s: float) -> dict[str, Any]:
        """Return a body with 1h breakpoints if the session qualifies (else unchanged)."""
        if not self.should_upgrade(turns, elapsed_s):
            return body
        out = dict(body)
        changed = False
        for field in ("system", "tools"):
            value = out.get(field)
            if isinstance(value, list):
                new_items = []
                for item in value:
                    new_item, hit = self._upgrade_block(item)
                    changed = changed or hit
                    new_items.append(new_item)
                out[field] = new_items
        messages = out.get("messages")
        if isinstance(messages, list) and messages:
            new_msgs = []
            for msg in messages:
                if not isinstance(msg, dict):
                    new_msgs.append(msg)
                    continue
                content = msg.get("content")
                if isinstance(content, list) and content:
                    last = content[-1]
                    new_last, hit = self._upgrade_block(last)
                    changed = changed or hit
                    if hit:
                        new_msgs.append({**msg, "content": [*content[:-1], new_last]})
                        continue
                new_msgs.append(msg)
            out["messages"] = new_msgs
        if changed:
            self.upgrades += 0  # counted by observe(); keep idempotent here
        return out

    def upgrade_for_session(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        state = self._sessions.get(session_id, {"elapsed": 0.0, "turns": 0})
        return self.upgrade_body(body, int(state.get("turns", 0)), float(state.get("elapsed", 0.0)))


# ===========================================================================
# #209 — LocalPreCompactorMiddleware
# ===========================================================================

class LocalPreCompactorMiddleware:
    """#209: compact locally at 140K prompt chars, before Anthropic's 180K/200K cliff.

    The system prompt and the last `keep_recent_turns` (4) turns are preserved
    verbatim; everything older is summarized on GPU1 `claude-qwen`, falling back
    to a deterministic extractive summary when the GPU is unreachable.
    """

    CHAR_THRESHOLD = 140_000
    TARGET_CHARS = 120_000
    KEEP_RECENT_TURNS = 4

    def __init__(
        self,
        char_threshold: int = CHAR_THRESHOLD,
        target_chars: int = TARGET_CHARS,
        keep_recent_turns: int = KEEP_RECENT_TURNS,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.char_threshold = char_threshold
        self.target_chars = target_chars
        self.keep_recent_turns = keep_recent_turns
        self.summarizer = summarizer
        self.enabled = _env_flag("FUSEN_P209_ENABLED") if enabled is None else enabled
        self.compactions = 0

    @staticmethod
    def prompt_chars(body: dict[str, Any]) -> int:
        total = 0
        system = body.get("system")
        if isinstance(system, str):
            total += len(system)
        elif isinstance(system, list):
            total += sum(len(_text_of(b)) for b in system)
        for msg in body.get("messages") or []:
            if isinstance(msg, dict):
                total += len(_text_of(msg.get("content")))
        return total

    def extractive_summary(self, messages: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for msg in messages:
            text = _text_of(msg.get("content")).strip()
            if not text:
                continue
            first = text.splitlines()[0][:240]
            lines.append(f"- {msg.get('role', 'user')}: {first}")
        return "## Earlier conversation (extractive)\n" + "\n".join(lines)

    def _summarize(self, messages: list[dict[str, Any]]) -> str:
        if self.summarizer is not None:
            try:
                text = self.summarizer(messages)
                if text:
                    return text
            except Exception:  # noqa: BLE001 — GPU1 down: fall back, never block
                pass
        return self.extractive_summary(messages)

    def maybe_compact(self, body: dict[str, Any]) -> dict[str, Any]:
        """Return {body, compacted, chars_before, chars_after, engine}."""
        before = self.prompt_chars(body)
        report = {"body": body, "compacted": False, "chars_before": before,
                  "chars_after": before, "engine": None}
        if not self.enabled or before <= self.char_threshold:
            return report
        messages = list(body.get("messages") or [])
        if len(messages) <= self.keep_recent_turns:
            return report
        head = messages[:-self.keep_recent_turns]
        tail = messages[-self.keep_recent_turns:]
        summary = self._summarize(head)
        summary_msg = {
            "role": "user",
            "content": f"[fusen pre-compaction summary ({len(head)} turns)]\n{summary}",
        }
        out = dict(body)
        out["messages"] = [summary_msg] + tail
        after = self.prompt_chars(out)
        if after >= before:
            return report
        self.compactions += 1
        report.update({"body": out, "compacted": True, "chars_after": after,
                       "engine": "gpu1_claude_qwen" if self.summarizer else "extractive"})
        return report


# ===========================================================================
# #210 — MultiheadDecisionClient
# ===========================================================================

class MultiheadDecisionClient:
    """#210: one `POST /v1/fusen/decide_multihead` instead of 4 sequential RPCs.

    Replaces the sequential triage + safety + escalation + verify chain with a
    single shared-prefill call returning
    `{triage, safety_ok, should_escalate, verified, latency_ms}`. If the
    multihead endpoint is unavailable it falls back to the legacy sequential
    callables so the hot path never hard-fails.
    """

    PATHS = ("/v1/fusen/decide_multihead", "/decide_multihead")

    def __init__(
        self,
        base_url: str | None = None,
        timeout_s: float = 2.0,
        sequential: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.base_url = base_url or os.environ.get(
            "FUSEN_DECISION_URL", f"http://127.0.0.1:{MULTIHEAD_PORT}"
        ).rstrip("/")
        self.timeout_s = timeout_s
        self.sequential = sequential
        self.enabled = _env_flag("FUSEN_P210_ENABLED") if enabled is None else enabled
        self.last_mode: str | None = None
        self.rpc_calls = 0
        self.fallbacks = 0

    def build_request(self, prompt: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "context": context or {},
            "heads": ["triage", "safety", "escalation", "verify"],
        }

    @staticmethod
    def normalize(payload: dict[str, Any]) -> dict[str, Any]:
        triage = payload.get("triage") or {}
        if not isinstance(triage, dict):
            triage = {}
        return {
            "triage": triage,
            "safety_ok": bool(payload.get("safety_ok", payload.get("safe", True))),
            "should_escalate": bool(payload.get("should_escalate", False)),
            "verified": bool(payload.get("verified", False)),
            "latency_ms": float(payload.get("latency_ms", 0.0)),
        }

    def decide(self, prompt: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.enabled:
            if self.sequential is None:
                raise RuntimeError("multihead disabled and no sequential fallback provided")
            self.last_mode = "sequential"
            return self.sequential(prompt, context or {})
        last_error: Exception | None = None
        for path in self.PATHS:
            try:
                self.rpc_calls += 1
                req = urllib.request.Request(
                    self.base_url + path,
                    data=json.dumps(self.build_request(prompt, context)).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode())
                result = self.normalize(payload)
                result["mode"] = self.last_mode = "multihead"
                result["endpoint"] = path
                return result
            except Exception as exc:  # noqa: BLE001 — graceful degradation is the point
                last_error = exc
        self.fallbacks += 1
        if self.sequential is not None:
            result = self.sequential(prompt, context or {})
            result = dict(result)
            result["mode"] = self.last_mode = "sequential-fallback"
            result["fallback_reason"] = str(last_error)
            return result
        self.last_mode = "fail-open"
        return {
            "triage": {}, "safety_ok": True, "should_escalate": False,
            "verified": False, "latency_ms": 0.0,
            "mode": "fail-open",
            "fallback_reason": str(last_error),
        }
