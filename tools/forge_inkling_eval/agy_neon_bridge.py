#!/usr/bin/env python3
"""
Axon <-> Antigravity (`agy` / `Gemini 4 Neon`) Escalation Bridge (`agy-neon-bridge`).

Dual-mode bridge exposing sanctioned Antigravity escalation to:
  1. `axon-fusen-router.service` (`POST :18496/v1/fusen/escalate_agy` -> `:18498/v1/agy/escalate`)
     as a `fusen-max` architectural fallback whenever local models fail >=2x or need a
     Neon-level design plan.
  2. Native stdio JSON-RPC 2.0 MCP Server (`--mcp`) exposing `agy_escalate` & `agy_bridge_status`
     to MiCode, Claude Code, and OMP.

Backends (strictly documented, sanctioned Antigravity interfaces only):
  - `google-antigravity-sdk`: Official `google.antigravity.Agent(LocalAgentConfig(...))` Python SDK
    when `GEMINI_API_KEY` (or `GOOGLE_API_KEY` / Vertex AI) is configured and SDK is importable.
  - `agy-cli`: Official `/root/.local/bin/agy --output-format json --print=<prompt>` using the
    host's existing authenticated Antigravity (`Gemini 4 Neon`) session.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    import pipeline_telemetry as ptel  # noqa: E402
except Exception:
    ptel = None  # type: ignore[assignment]

DEFAULT_HOST = "127.0.0.1"
MAX_INLINE_PROMPT_BYTES = 24_000  # Avoid Linux MAX_ARG_STRLEN (128 KiB) cliff by piping large diffs via temp file
DEFAULT_PORT = 18498
DEFAULT_AGY_BIN = os.environ.get("AGY_BIN", "/root/.local/bin/agy")
DEFAULT_GEMINI_ENV = Path("/etc/axon-fusen/gemini.env")
DEFAULT_LOG_PATH = Path("/var/lib/axon-forge/telemetry/agy_escalations.jsonl")

SERVER_INFO = {"name": "agy-neon-bridge", "version": "1.0.0"}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "agy_escalate",
        "description": (
            "Escalate a hard architectural design, debugging blocker, or repeated local failure "
            "to Antigravity (Gemini 4 Neon) via the official google-antigravity SDK or agy CLI. "
            "Use when local models fail twice or a high-level Neon design plan is needed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Problem, question, or design task for Neon."},
                "context": {"type": "string", "description": "Relevant code snippets, error logs, or failed attempts."},
                "reason": {
                    "type": "string",
                    "description": "Why escalation was triggered (e.g. 'local_failed_2x', 'architecture_plan').",
                    "default": "architecture_plan",
                },
                "effort": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "xhigh", "max"],
                    "description": "Reasoning effort for AGY/Neon.",
                    "default": "high",
                },
                "model": {
                    "type": "string",
                    "description": "Optional AGY model override (defaults to active AGY Neon session model).",
                },
                "workspace": {
                    "type": "string",
                    "description": "Optional workspace path for read-only context.",
                },
                "timeout_s": {
                    "type": "integer",
                    "description": "Max seconds to wait (default 120).",
                    "default": 120,
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "agy_bridge_status",
        "description": "Check live availability and stats of the agy-neon-bridge (SDK + agy CLI).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_gemini_key() -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if DEFAULT_GEMINI_ENV.is_file():
        for ln in DEFAULT_GEMINI_ENV.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                    return v.strip().strip('"').strip("'")
    return ""


def _sdk_available() -> bool:
    try:
        import google.antigravity  # noqa: F401
        return True
    except Exception:
        return False


def _find_agy_bin(preferred: str = DEFAULT_AGY_BIN) -> str | None:
    if preferred and Path(preferred).is_file():
        return preferred
    found = shutil.which("agy")
    return found


def build_escalation_prompt(prompt: str, context: str = "", reason: str = "architecture_plan") -> str:
    parts = [
        f"[Axon/Fusen Escalation -> Antigravity Neon | reason={reason}]",
        "Provide a concise, concrete, immediately actionable engineering solution or plan.",
    ]
    if context.strip():
        parts.append(f"\nContext / Prior Attempts:\n{context.strip()[:16000]}")
    parts.append(f"\nTask:\n{prompt.strip()}")
    return "\n".join(parts)


class AgyNeonBridge:
    def __init__(
        self,
        agy_bin: str = DEFAULT_AGY_BIN,
        log_path: Path = DEFAULT_LOG_PATH,
    ) -> None:
        self.agy_bin = _find_agy_bin(agy_bin)
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ptel.PipelineSpanLedger() if ptel is not None else None
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "total_escalations": 0,
            "sdk_calls": 0,
            "cli_calls": 0,
            "errors": 0,
            "last_latency_ms": 0.0,
        }

    def health(self) -> dict[str, Any]:
        sdk_ok = _sdk_available()
        has_key = bool(_load_gemini_key())
        cli_ok = bool(self.agy_bin and Path(self.agy_bin).is_file())
        active_backend = "google-antigravity-sdk" if (sdk_ok and has_key) else ("agy-cli" if cli_ok else "unavailable")
        return {
            "ok": active_backend != "unavailable",
            "service": "agy-neon-bridge",
            "active_backend": active_backend,
            "sdk_installed": sdk_ok,
            "sdk_api_key_configured": has_key,
            "agy_cli_path": self.agy_bin,
            "stats": dict(self.stats),
        }

    async def _run_sdk_async(
        self,
        full_prompt: str,
        api_key: str,
        model: str | None,
        workspace: str | None,
        timeout_s: float,
    ) -> dict[str, Any]:
        from google.antigravity import Agent, LocalAgentConfig

        kwargs: dict[str, Any] = {
            "system_instructions": (
                "You are Gemini 4 Neon acting as a senior architectural escalation advisor for "
                "Axon/Fusen/MiCode. Return concise, verified engineering plans and root-cause fixes."
            ),
            "api_key": api_key,
        }
        if model:
            kwargs["model"] = model
        if workspace and Path(workspace).is_dir():
            kwargs["workspaces"] = [workspace]

        cfg = LocalAgentConfig(**kwargs)
        async with Agent(cfg) as agent:
            resp = await asyncio.wait_for(agent.chat(full_prompt), timeout=timeout_s)
            chunks: list[str] = []
            async for tok in resp:
                chunks.append(str(tok))
            return {
                "response": "".join(chunks).strip(),
                "backend": "google-antigravity-sdk",
                "model": model or "gemini-4-neon",
                "conversation_id": getattr(agent, "conversation_id", None),
                "usage": {},
            }

    def _run_cli(
        self,
        full_prompt: str,
        effort: str,
        model: str | None,
        workspace: str | None,
        timeout_s: float,
    ) -> dict[str, Any]:
        if not self.agy_bin:
            raise RuntimeError("agy CLI binary not found and GEMINI_API_KEY not set for google-antigravity SDK")
        prompt_bytes = len(full_prompt.encode("utf-8"))
        use_tempfile = prompt_bytes > MAX_INLINE_PROMPT_BYTES
        tmp_ctx = tempfile.TemporaryDirectory(prefix="agy-bridge-prompt-") if use_tempfile else None
        try:
            cmd = [
                self.agy_bin,
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--effort",
                effort or "medium",
                f"--print-timeout={int(max(10, timeout_s))}s",
            ]
            if model:
                cmd.extend(["--model", model])
            if workspace and Path(workspace).is_dir():
                cmd.extend(["--add-dir", workspace])
            if tmp_ctx is not None:
                prompt_path = Path(tmp_ctx.name) / "review_prompt.txt"
                prompt_path.write_text(full_prompt, encoding="utf-8")
                cmd.extend(["--add-dir", tmp_ctx.name])
                cmd.append(
                    f"--print=Read the complete escalation/review prompt in {prompt_path} using view_file "
                    "and respond concisely following all instructions inside it."
                )
            else:
                cmd.append(f"--print={full_prompt}")

            run_env = dict(os.environ)
            if not run_env.get("HOME"):
                run_env["HOME"] = str(Path.home()) if str(Path.home()) != "/" else "/root"
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=run_env,
                timeout=timeout_s + 15.0,
                check=False,
            )
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
        stdout = (proc.stdout or "").strip()
        parsed: dict[str, Any] | None = None
        for ln in reversed(stdout.splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict) and ("response" in obj or "status" in obj):
                        parsed = obj
                        break
                except Exception:
                    continue
        if proc.returncode != 0 and parsed is None:
            raise RuntimeError(f"agy CLI failed (rc={proc.returncode}): {(proc.stderr or stdout)[:300]}")
        transport = "tempfile" if use_tempfile else "inline"
        if parsed is None:
            return {
                "response": stdout,
                "backend": "agy-cli",
                "prompt_transport": transport,
                "model": model or "gemini-4-neon",
                "conversation_id": None,
                "usage": {},
            }
        return {
            "response": str(parsed.get("response", "")).strip(),
            "backend": "agy-cli",
            "prompt_transport": transport,
            "model": model or "gemini-4-neon",
            "conversation_id": parsed.get("conversation_id"),
            "status": parsed.get("status", "SUCCESS"),
            "usage": parsed.get("usage") or {},
        }

    def escalate(self, body: dict[str, Any]) -> dict[str, Any]:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        context = str(body.get("context") or "")
        reason = str(body.get("reason") or "architecture_plan")
        is_review = any(k in reason.lower() for k in ("verification", "review", "diff"))
        default_effort = "medium" if is_review else "high"
        effort = str(body.get("effort") or default_effort).lower()
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            effort = default_effort
        model = str(body.get("model") or "").strip() or None
        workspace = str(body.get("workspace") or "").strip() or None
        timeout_s = float(body.get("timeout_s") or 120.0)
        prefer_backend = str(body.get("backend") or os.environ.get("AGY_BRIDGE_BACKEND", "auto")).lower()
        trace_id = str(body.get("trace_id") or f"agy-esc-{uuid.uuid4().hex[:12]}")

        full_prompt = build_escalation_prompt(prompt, context=context, reason=reason)
        t0 = time.perf_counter()
        api_key = _load_gemini_key()
        use_sdk = (prefer_backend == "sdk") or (prefer_backend == "auto" and _sdk_available() and bool(api_key))

        try:
            if use_sdk:
                if not api_key:
                    raise RuntimeError("backend=sdk requested but GEMINI_API_KEY is not configured")
                res = asyncio.run(self._run_sdk_async(full_prompt, api_key, model, workspace, timeout_s))
                with self._lock:
                    self.stats["sdk_calls"] += 1
            else:
                res = self._run_cli(full_prompt, effort, model, workspace, timeout_s)
                with self._lock:
                    self.stats["cli_calls"] += 1
        except Exception as exc:
            with self._lock:
                self.stats["errors"] += 1
            raise RuntimeError(str(exc)) from exc

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            self.stats["total_escalations"] += 1
            self.stats["last_latency_ms"] = dur_ms

        out = {
            "schema": "axon.agy.escalation/1",
            "ok": True,
            "trace_id": trace_id,
            "reason": reason,
            "effort": effort,
            "latency_ms": dur_ms,
            **res,
        }
        try:
            with self._lock:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "ts_utc": utc_now(),
                                "trace_id": trace_id,
                                "reason": reason,
                                "backend": res.get("backend"),
                                "model": res.get("model"),
                                "latency_ms": dur_ms,
                                "conversation_id": res.get("conversation_id"),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
            if self.ledger is not None:
                self.ledger.record(
                    trace_id=trace_id,
                    component="agy_neon_bridge",
                    stage=f"escalate_{res.get('backend', 'agy')}",
                    duration_ms=dur_ms,
                    meta={"reason": reason, "effort": effort},
                )
        except Exception:
            pass
        return out


def make_handler(bridge: AgyNeonBridge):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[agy-neon-bridge] {self.address_string()} - {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path in ("/healthz", "/v1/agy/stats"):
                self._send(200, bridge.health())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/agy/escalate":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                res = bridge.escalate(body)
                self._send(200, res)
            except ValueError as exc:
                self._send(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send(502, {"ok": False, "error": str(exc)})

    return Handler


def handle_mcp_rpc(bridge: AgyNeonBridge, msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None
    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        try:
            if name == "agy_escalate":
                res = bridge.escalate(args)
                is_err = False
            elif name == "agy_bridge_status":
                res = bridge.health()
                is_err = False
            else:
                res = {"ok": False, "error": f"Unknown tool: {name}"}
                is_err = True
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
            is_err = True
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(res, indent=2, sort_keys=True)}],
                "isError": is_err,
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_mcp_stdio(bridge: AgyNeonBridge) -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()
            continue
        if not isinstance(msg, dict):
            continue
        resp = handle_mcp_rpc(bridge, msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon <-> Antigravity (Gemini 4 Neon) Escalation Bridge")
    ap.add_argument("--mcp", action="store_true", help="Run as stdio JSON-RPC 2.0 MCP server")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--agy-bin", default=DEFAULT_AGY_BIN)
    args = ap.parse_args()

    bridge = AgyNeonBridge(agy_bin=args.agy_bin)
    if args.mcp:
        return run_mcp_stdio(bridge)

    print(json.dumps({"event": "agy_neon_bridge_ready", "listen": f"http://{args.host}:{args.port}", **bridge.health()}), flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bridge))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
