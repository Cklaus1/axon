#!/usr/bin/env python3
"""Neon Diff Verifier — submit a git diff + test summary to an escalation endpoint.

Reusable CLI + library. Posts to
POST http://127.0.0.1:18498/v1/agy/escalate
with payload:
    {
        "prompt":  "<git diff + test summary>",
        "context": "<optional context>",
        "reason":  "wave4_neon_verification",
        "effort":  "high",
        "timeout_s": 240,
    }
parses the JSON response, extracts the verdict
("APPROVE" vs "CHANGES_REQUESTED" / "WARN"), and supports:
    --diff-file   path to a git diff text file (or "-" for stdin)
    --summary     one-line test-summary text
    --endpoint    override the default endpoint
    --timeout     override the default timeout_s
    --json        emit machine-readable JSON to stdout
    --self-test   hermetic mock (local http.server, zero network)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
VERDICT_LINE_RE = re.compile(
    r"(?im)^\s*[*#`>-]*\s*VERDICT\s*:\s*(APPROVE|CHANGES_REQUESTED|WARN)\b"
)

DEFAULT_ENDPOINT = "http://127.0.0.1:18498/v1/agy/escalate"
DEFAULT_TIMEOUT_S = 240
VERDICT_APPROVE = "APPROVE"
VERDICT_CHANGES_REQUESTED = "CHANGES_REQUESTED"
VERDICT_WARN = "WARN"


def _read_diff_text(diff_file: str | None) -> str:
    if not diff_file:
        return "(no diff provided)"
    if diff_file == "-":
        return sys.stdin.read()
    p = Path(diff_file)
    if not p.exists():
        return f"(diff file missing: {diff_file})"
    return p.read_text(encoding="utf-8")


def build_payload(
    diff_text: str,
    summary: str,
    context: str = "",
    timeout_s: int = DEFAULT_TIMEOUT_S,
    effort: str = "medium",
) -> dict[str, Any]:
    prompt = (
        f"git diff:\n{diff_text}\n\ntest summary: {summary}\n\n"
        "Review concisely for correctness, safety, and regressions. "
        "End your reply with a standalone line: VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED."
    )
    return {
        "prompt": prompt,
        "context": context,
        "reason": "wave4_neon_verification",
        "effort": effort,
        "timeout_s": timeout_s,
    }


def extract_verdict(response: dict[str, Any]) -> str:
    """Extract code-review verdict from a Neon bridge JSON response.

    Always inspects explicit verdict fields and the model's `response` text BEFORE
    considering transport-level fields, so a bridge `status: "SUCCESS"` envelope
    wrapping a model `CHANGES_REQUESTED` review is never misclassified as APPROVE.
    """
    if not isinstance(response, dict):
        return VERDICT_WARN
    # 1. Explicit review-verdict keys (exclude transport-only "status")
    for key in ("verdict", "decision", "outcome"):
        v = response.get(key)
        if isinstance(v, str):
            u = v.strip().upper()
            if u in (VERDICT_APPROVE, VERDICT_CHANGES_REQUESTED, VERDICT_WARN):
                return u
            if u.startswith("CHANG") or u.startswith("REJECT"):
                return VERDICT_CHANGES_REQUESTED
            if u.startswith("APPRO"):
                return VERDICT_APPROVE
            if u.startswith("WARN") or u.startswith("CAUTION"):
                return VERDICT_WARN
    # 2. Nested payload dict
    data = response.get("data")
    if isinstance(data, dict):
        return extract_verdict(data)
    # 3. Model response body text (agy-neon-bridge returns {"ok": true, "status": "SUCCESS", "response": "..."})
    body_text = response.get("response")
    if isinstance(body_text, str) and body_text.strip():
        matches = VERDICT_LINE_RE.findall(body_text)
        if matches:
            return matches[-1].upper()
        # Strict whole-token fallback (only when no explicit VERDICT: line exists)
        if re.search(r"\bCHANGES_REQUESTED\b", body_text, re.IGNORECASE):
            return VERDICT_CHANGES_REQUESTED
        if re.search(r"(?i)(?<!not\s)(?<!cannot\s)\bAPPROVE\b", body_text):
            return VERDICT_APPROVE
        if re.search(r"\bWARN\b", body_text, re.IGNORECASE):
            return VERDICT_WARN
        return VERDICT_WARN
    # 4. Fallback for explicit non-transport status values
    st = response.get("status")
    if isinstance(st, str):
        u = st.strip().upper()
        if u in (VERDICT_APPROVE, VERDICT_CHANGES_REQUESTED, VERDICT_WARN):
            return u
    return VERDICT_WARN


def submit_escalate(
    payload: dict[str, Any],
    endpoint: str = DEFAULT_ENDPOINT,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """POST payload to endpoint; returns parsed JSON + verdict."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "neon_diff_verifier/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = exc.code
    except urllib.error.URLError as exc:
        return {
            "ok": False,
            "status": None,
            "raw": str(exc),
            "verdict": VERDICT_WARN,
            "error": str(exc),
        }
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return {"ok": False, "status": status, "raw": raw, "verdict": VERDICT_WARN, "error": "invalid JSON response"}
    return {
        "ok": status < 400,
        "status": status,
        "verdict": extract_verdict(parsed) if status < 400 else VERDICT_WARN,
        "response": parsed,
        "raw": raw,
    }


def _mock_escalate_server(response_obj: dict[str, Any], ready_event: threading.Event) -> tuple[int, threading.Thread, ThreadingHTTPServer]:
    """Start a local HTTP server that returns response_obj as JSON."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (stdlib naming)
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(response_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):  # noqa: D102
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    ready_event.set()
    return port, thread, server


def self_test() -> dict[str, Any]:
    """Hermetic mock — no real network. Returns a summary dict."""
    # Case 1: APPROVE verdict
    approve_obj = {"verdict": "APPROVE", "reason": "ok", "score": 0.95}
    ready = threading.Event()
    port, _, srv = _mock_escalate_server(approve_obj, ready)
    try:
        ready.wait(timeout=5)
        r = submit_escalate(build_payload("diff-please-review", "tests green"), f"http://127.0.0.1:{port}/v1/agy/escalate")
        assert r["ok"] and r["verdict"] == VERDICT_APPROVE, r
    finally:
        srv.shutdown()
        srv.server_close()

    # Case 2: CHANGES_REQUESTED
    changes_obj = {"verdict": "CHANGES_REQUESTED", "reason": "missing guards"}
    ready = threading.Event()
    port, _, srv = _mock_escalate_server(changes_obj, ready)
    try:
        ready.wait(timeout=5)
        r = submit_escalate(build_payload("diff-review", "tests green"), f"http://127.0.0.1:{port}/v1/agy/escalate")
        assert r["ok"] and r["verdict"] == VERDICT_CHANGES_REQUESTED, r
    finally:
        srv.shutdown()
        srv.server_close()

    # Case 3: WARN (fallback)
    bad_obj = {"unexpected": "shape"}
    ready = threading.Event()
    port, _, srv = _mock_escalate_server(bad_obj, ready)
    try:
        ready.wait(timeout=5)
        r = submit_escalate(build_payload("diff-review", "tests green"), f"http://127.0.0.1:{port}/v1/agy/escalate")
        assert r["ok"] and r["verdict"] == VERDICT_WARN, r
    finally:
        srv.shutdown()
        srv.server_close()

    # Case 4: unparseable JSON response
    class RawHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = b"not-json-at-all"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    raw_server = ThreadingHTTPServer(("127.0.0.1", 0), RawHandler)
    raw_port = raw_server.server_address[1]
    threading.Thread(target=raw_server.serve_forever, daemon=True).start()
    try:
        r = submit_escalate(build_payload("diff-review", "tests green"), f"http://127.0.0.1:{raw_port}/v1/agy/escalate")
        assert r["ok"] is False and r["verdict"] == VERDICT_WARN, r
    finally:
        raw_server.shutdown()
        raw_server.server_close()

    # Case 5: Real agy-neon-bridge envelope quoting prompt prose + final VERDICT: APPROVE
    bridge_approve = {
        "ok": True,
        "status": "SUCCESS",
        "response": "You asked for VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED.\nEverything looks clean.\nVERDICT: APPROVE",
    }
    assert extract_verdict(bridge_approve) == VERDICT_APPROVE, bridge_approve
    bridge_changes = {
        "ok": True,
        "status": "SUCCESS",
        "response": "Cannot approve due to bug.\nVERDICT: CHANGES_REQUESTED",
    }
    assert extract_verdict(bridge_changes) == VERDICT_CHANGES_REQUESTED, bridge_changes

    return {
        "self_test": "PASS",
        "cases": 6,
        "verdict_extract": [VERDICT_APPROVE, VERDICT_CHANGES_REQUESTED, VERDICT_WARN, VERDICT_WARN, VERDICT_APPROVE, VERDICT_CHANGES_REQUESTED],
        "timestamp_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Submit a git diff + test summary for verification via the escalation endpoint.")
    p.add_argument("--diff-file", default=None, help="path to a git diff text file (or - for stdin)")
    p.add_argument("--summary", default="", help="one-line test summary")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="override POST endpoint")
    p.add_argument("--effort", default="medium", choices=("low", "medium", "high", "xhigh", "max"), help="Neon reasoning effort (default: medium)")
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="timeout in seconds")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON to stdout")
    p.add_argument("--self-test", action="store_true", help="run hermetic mock self-test (zero network)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        result = self_test()
        print(json.dumps({"component": "neon_diff_verifier", **result}, indent=2))
        return 0
    diff_text = _read_diff_text(args.diff_file)
    summary = args.summary or "(no summary provided)"
    payload = build_payload(diff_text, summary, timeout_s=args.timeout, effort=args.effort)
    result = submit_escalate(payload, endpoint=args.endpoint, timeout_s=args.timeout)
    if args.json:
        print(json.dumps({"component": "neon_diff_verifier", **result}, indent=2))
    else:
        print(f"verdict: {result.get('verdict')}")
        print(f"status:  {result.get('status')}")
        print(f"ok:      {result.get('ok')}")
        if result.get("error"):
            print(f"error:   {result.get('error')}")
    # Non-zero exit on a CHANGES_REQUESTED verdict is the caller's choice;
    # keep exit 0 so the caller can inspect the verdict instead.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
