#!/usr/bin/env python3
"""OmniSurface MiRooms Pluggable Frontend Adapter (Headless MiRelay/MiRooms Bridge).

Connects OmniSurface as a pluggable frontend over the headless MiRelay / MiRooms JSON API
(`MIROOMS_URL` / `MIRELAY_URL`, default `http://100.119.214.115:3000`) without touching any
running `mirelay` systemd services or SQLite files.

Strictly CPU/GPU-0 only. Never logs, prints, or returns auth tokens. Refuses GPU-1 tokens
and frozen baselines fail-closed.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_mirooms_bridge/1"
DEFAULT_ENV_PATH = Path("/var/lib/axon-forge/root-of-trust/cereagy_mirelay.env")
DEFAULT_HUB_URL = "http://100.119.214.115:3000"

SLUG_RE: re.Pattern[str] = re.compile(r"^[a-z0-9._-]{1,64}$")
ESC_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


class MiRoomsPolicyError(PermissionError):
    """Raised when a MiRooms request violates GPU-1 or frozen-baseline policy."""


def assert_safe_text(text: str, ctx: str = "input") -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MiRoomsPolicyError(f"Refusing forbidden GPU-1 token {tok!r} in {ctx}")
    for fb in FROZEN_BASELINES:
        if fb in str(text or ""):
            raise MiRoomsPolicyError(f"Refusing frozen baseline {fb!r} in {ctx}")
    return str(text or "")


def _validate_slug(slug: str) -> str:
    clean = assert_safe_text(str(slug or "").strip().lower(), "room_slug")
    if not SLUG_RE.match(clean) or ".." in clean:
        raise ValueError(f"Invalid room slug {slug!r}")
    return clean


def _validate_esc_id(esc_id: str) -> str:
    clean = assert_safe_text(str(esc_id or "").strip(), "escalation_id")
    if not ESC_ID_RE.match(clean) or ".." in clean:
        raise ValueError(f"Invalid escalation id {esc_id!r}")
    return clean


def _load_env_file(env_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not env_path.exists():
        return out
    try:
        for ln in env_path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        return {}
    return out


class MiRoomsBridge:
    """Headless MiRelay/MiRooms pluggable frontend bridge (strictly in-memory auth)."""

    def __init__(
        self,
        env_path: Path = DEFAULT_ENV_PATH,
        base_url: str = "",
        token: str = "",
        timeout_s: float = 3.5,
    ) -> None:
        self._env_path = Path(env_path)
        self._explicit_url = str(base_url or "").strip()
        self._explicit_token = str(token or "").strip()
        self._timeout_s = max(0.5, min(15.0, float(timeout_s)))
        # SSE observer state (thread-safe)
        self._sse_lock = threading.RLock()
        self._sse_rev = 0
        self._sse_connected = False
        self._sse_last_event_ts = 0.0
        self._sse_events: list[dict[str, Any]] = []
        self._sse_started = False
        self._sse_stop = threading.Event()

    def _record_sse_event(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._sse_lock:
            self._sse_rev += 1
            self._sse_last_event_ts = round(time.time(), 3)
            self._sse_events.append({
                'rev': self._sse_rev,
                'event': str(event_type)[:32],
                'room': str(payload.get('room') or payload.get('slug') or '')[:64],
                'from_nick': str(payload.get('from_nick') or payload.get('from') or '')[:64],
                'body_preview': str(payload.get('body') or payload.get('summary') or '')[:160],
                'id': payload.get('id'),
                'ts': self._sse_last_event_ts,
            })
            if len(self._sse_events) > 40:
                del self._sse_events[:-40]

    def start_sse_observer(self) -> bool:
        with self._sse_lock:
            if self._sse_started:
                return False
            self._sse_started = True
        base, tok = self._resolve_conn()
        th = threading.Thread(target=self._sse_loop, args=(base, tok), daemon=True)
        th.start()
        return True

    def _sse_loop(self, base: str, tok: str) -> None:
        headers = {'Accept': 'text/event-stream'}
        if tok:
            headers['Authorization'] = f'Bearer {tok}'
        backoff = 2.0
        while not self._sse_stop.wait(0):
            try:
                req = urllib.request.Request(base + '/api/stream?observe=1', headers=headers)
                # Read timeout > MiRelay's 15s SSE ping interval so idle streams stay connected
                with urllib.request.urlopen(req, timeout=max(35.0, self._timeout_s)) as resp:
                    ev_type = ''
                    with self._sse_lock:
                        self._sse_connected = True
                    backoff = 2.0
                    data_lines: list[str] = []
                    while not self._sse_stop.is_set():
                        raw = resp.readline()
                        if not raw:
                            break
                        line = raw.decode('utf-8', 'replace').rstrip('\r\n')
                        if line.startswith('event:'):
                            ev_type = line[6:].strip()
                        elif line.startswith('data:'):
                            data_lines.append(line[5:].strip())
                        elif line == '':
                            if data_lines:
                                joined = '\n'.join(data_lines)
                                data_lines = []
                                try:
                                    obj = json.loads(joined)
                                except ValueError:
                                    obj = None
                                if isinstance(obj, dict):
                                    self._record_sse_event(ev_type or 'message', obj)
                            ev_type = ''
                    with self._sse_lock:
                        self._sse_connected = False
            except Exception:
                with self._sse_lock:
                    self._sse_connected = False
            if self._sse_stop.is_set():
                break
            if self._sse_stop.wait(backoff):
                break
            backoff = min(backoff * 2, 15.0)
        with self._sse_lock:
            self._sse_started = False

    def stop_sse_observer(self) -> None:
        self._sse_stop.set()

    def get_live_snapshot(self, *, auto_start: bool = False) -> dict[str, Any]:
        if auto_start and not self._sse_started:
            self.start_sse_observer()
        with self._sse_lock:
            return {
                'ok': True,
                'brand': 'MiRooms',
                'rev': self._sse_rev,
                'sse_connected': self._sse_connected,
                'last_event_ts': self._sse_last_event_ts,
                'event_count': len(self._sse_events),
                'latest_event': self._sse_events[-1] if self._sse_events else None,
                'recent_events': list(self._sse_events[-8:]),
            }

    def _resolve_conn(self) -> tuple[str, str]:
        env = _load_env_file(self._env_path) if not (self._explicit_url and self._explicit_token) else {}
        url = (
            self._explicit_url
            or env.get("MIROOMS_URL")
            or env.get("MIRELAY_URL")
            or DEFAULT_HUB_URL
        ).rstrip("/")
        assert_safe_text(url, "hub_url")
        tok = self._explicit_token or env.get("MIROOMS_TOKEN") or env.get("MIRELAY_TOKEN") or ""
        return url, tok

    def _req_json(self, method: str, path: str, body: dict[str, Any] | None = None, *, auth: bool = True) -> Any:
        base, tok = self._resolve_conn()
        url = base + path
        headers = {"Accept": "application/json"}
        if auth and tok:
            headers["Authorization"] = f"Bearer {tok}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            try:
                err_raw = exc.read().decode("utf-8")
            finally:
                exc.close()
            raise RuntimeError(f"MiRooms upstream HTTP {exc.code}: {err_raw[:160]}") from exc

    def get_overview(self) -> dict[str, Any]:
        base, _ = self._resolve_conn()
        host = urllib.parse.urlsplit(base).netloc or base
        try:
            health = self._req_json("GET", "/health", auth=False)
        except Exception as exc:
            return {
                "ok": True,
                "schema": SCHEMA,
                "brand": "MiRooms",
                "upstream_protocol": "mirelay-api/v2",
                "hub_online": False,
                "hub_url_host": host,
                "error": str(exc)[:140],
                "rooms": [],
                "escalations": [],
                "presence": [],
                "connectors": {},
            }

        rooms_raw: Any = []
        escs_raw: Any = []
        pres_raw: Any = []
        try:
            rooms_raw = self._req_json("GET", "/api/rooms")
        except Exception:
            rooms_raw = []
        try:
            escs_raw = self._req_json("GET", "/api/escalations")
        except Exception:
            escs_raw = []
        try:
            pres_raw = self._req_json("GET", "/api/presence")
        except Exception:
            pres_raw = []

        rooms = [
            {
                "slug": str(r.get("slug") or ""),
                "name": str(r.get("name") or r.get("slug") or ""),
                "topic": str(r.get("topic") or "")[:160],
                "lead": str(r.get("lead") or ""),
                "paused": bool(r.get("paused", False)),
                "trust": str(r.get("trust") or ""),
            }
            for r in (rooms_raw if isinstance(rooms_raw, list) else [])
            if isinstance(r, dict) and r.get("slug")
        ]
        escalations = [
            {
                "id": str(e.get("id") or ""),
                "room": str(e.get("room") or e.get("slug") or ""),
                "summary": str(e.get("summary") or e.get("reason") or e.get("body") or "Needs attention")[:200],
                "status": str(e.get("status") or "open"),
            }
            for e in (escs_raw if isinstance(escs_raw, list) else [])[:20]
            if isinstance(e, dict)
        ]
        return {
            "ok": True,
            "schema": SCHEMA,
            "brand": "MiRooms",
            "upstream_protocol": "mirelay-api/v2",
            "hub_online": bool(isinstance(health, dict) and health.get("ok", True)),
            "hub_url_host": host,
            "last_tick_age_ms": health.get("last_tick_age_ms") if isinstance(health, dict) else None,
            "connectors": health.get("connectors") if isinstance(health, dict) and isinstance(health.get("connectors"), dict) else {},
            "rooms": rooms,
            "escalations": escalations,
            "presence_count": len(pres_raw) if isinstance(pres_raw, (list, dict)) else 0,
        }

    def get_room_messages(self, slug: str, limit: int = 30) -> dict[str, Any]:
        clean_slug = _validate_slug(slug)
        lim = max(1, min(100, int(limit)))
        raw = self._req_json("GET", f"/api/rooms/{clean_slug}/messages?limit={lim}")
        items = raw.get("messages") if isinstance(raw, dict) else raw
        msgs = []
        for m in (items if isinstance(items, list) else []):
            if not isinstance(m, dict):
                continue
            msgs.append({
                "id": m.get("id"),
                "room": str(m.get("room") or clean_slug),
                "from": str(m.get("from") or ""),
                "from_nick": str(m.get("from_nick") or m.get("from") or "member"),
                "from_kind": str(m.get("from_kind") or "human"),
                "kind": str(m.get("kind") or "message"),
                "body": str(m.get("body") or "")[:4000],
                "created_at": m.get("created_at"),
                "via": str(m.get("via") or ""),
            })
        return {"ok": True, "room": clean_slug, "count": len(msgs), "messages": msgs}

    def post_room_message(self, slug: str, body: str, *, dry_run: bool = False) -> dict[str, Any]:
        clean_slug = _validate_slug(slug)
        clean_body = assert_safe_text(str(body or "").strip()[:4000], "message_body")
        if not clean_body:
            raise ValueError("Message body is required")
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "room": clean_slug,
                "preview_body": clean_body,
                "target_protocol": "mirelay-api/v2",
            }
        resp = self._req_json("POST", f"/api/rooms/{clean_slug}/messages", {"body": clean_body})
        return {"ok": True, "sent": True, "room": clean_slug, "response": resp}

    def ack_escalation(self, esc_id: str) -> dict[str, Any]:
        clean_id = _validate_esc_id(esc_id)
        resp = self._req_json("POST", f"/api/escalations/{clean_id}/ack", {})
        return {"ok": True, "acked": True, "id": clean_id, "response": resp}

    def search_rooms(self, query: str) -> dict[str, Any]:
        q = assert_safe_text(str(query or "").strip()[:160], "search_query")
        if not q:
            return {"ok": True, "query": "", "results": []}
        enc = urllib.parse.urlencode({"q": q})
        raw = self._req_json("GET", f"/api/search?{enc}")
        return {"ok": True, "query": q, "results": raw}


_BRIDGE_SINGLETON: MiRoomsBridge | None = None
_BRIDGE_LOCK = threading.Lock()


def get_mirooms_bridge() -> MiRoomsBridge:
    global _BRIDGE_SINGLETON
    with _BRIDGE_LOCK:
        if _BRIDGE_SINGLETON is None:
            _BRIDGE_SINGLETON = MiRoomsBridge()
        return _BRIDGE_SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}
    secret_tok = "tok_mirooms_never_leak_9981"
    posted_msgs: list[dict[str, Any]] = []
    acked_ids: list[str] = []
    sse_observe_requests: list[str] = []

    class _MockHub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            p0 = self.path.split("?", 1)[0]
            if p0 == "/health":
                self._send(200, {"ok": True, "last_tick_age_ms": 120, "connectors": {"teams": True}})
                return
            if self.headers.get("Authorization") != f"Bearer {secret_tok}":
                self._send(401, {"error": "unauthorized"})
                return
            if p0 == "/api/stream":
                sse_observe_requests.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                payload = json.dumps({"room": "axon", "from_nick": "Mel", "body": "hello observer", "id": "m1"}).encode("utf-8")
                try:
                    self.wfile.write(b"event: message\r\n")
                    self.wfile.write(b"data: " + payload + b"\r\n\r\n")
                except Exception:
                    pass
                return
            if p0 == "/api/rooms":
                self._send(200, [{"slug": "axon", "name": None, "topic": "Axon engineering", "lead": "mel"}])
            elif p0 == "/api/escalations":
                self._send(200, [{"id": "esc_42", "room": "axon", "summary": "Approve deploy"}])
            elif p0 == "/api/presence":
                self._send(200, [{"id": "mel", "online": True}])
            elif p0 == "/api/rooms/axon/messages":
                self._send(200, [{"id": 1, "room": "axon", "from": "mel", "from_nick": "Mel", "from_kind": "agent", "body": "Ready", "created_at": "2026-12-12T19:00:00Z"}])
            elif p0 == "/api/search":
                self._send(200, [{"room": "axon", "body": "Ready"}])
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {secret_tok}":
                self._send(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/rooms/axon/messages":
                posted_msgs.append(body)
                self._send(200, {"id": 2, "ok": True})
            elif self.path == "/api/escalations/esc_42/ack":
                acked_ids.append("esc_42")
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHub)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        br = MiRoomsBridge(base_url=f"http://127.0.0.1:{port}", token=secret_tok)

        # 1. Overview, messages, search, and zero token leakage
        ov = br.get_overview()
        ms = br.get_room_messages("axon", limit=10)
        sr = br.search_rooms("Ready")
        no_leak = secret_tok not in json.dumps({"ov": ov, "ms": ms, "sr": sr})
        checks["overview_messages_search_and_no_token_leak"] = (
            ov["ok"] and ov["hub_online"] and len(ov["rooms"]) == 1
            and ms["ok"] and ms["count"] == 1
            and sr["ok"] and no_leak
        )
        if not checks["overview_messages_search_and_no_token_leak"]:
            wrong_acc += 1

        # 2. Dry-run Ghost Preview + live post + escalation ack
        dr = br.post_room_message("axon", "hello mirooms", dry_run=True)
        still_zero = len(posted_msgs) == 0
        ps = br.post_room_message("axon", "hello mirooms", dry_run=False)
        ak = br.ack_escalation("esc_42")
        checks["dry_run_post_and_ack_ok"] = (
            dr["dry_run"] is True and still_zero
            and ps["sent"] is True and len(posted_msgs) == 1
            and ak["acked"] is True and acked_ids == ["esc_42"]
        )
        if not checks["dry_run_post_and_ack_ok"]:
            wrong_acc += 1

        # 3. GPU-1 refusal and invalid slug rejection
        g1 = bad_slug = False
        try:
            br.post_room_message("axon", "restart cere-t4 on cuda:1")
        except MiRoomsPolicyError:
            g1 = True
        try:
            br.get_room_messages("../etc/passwd")
        except ValueError:
            bad_slug = True
        checks["gpu1_and_bad_slug_refused"] = g1 and bad_slug
        if not checks["gpu1_and_bad_slug_refused"]:
            wrong_acc += 1

        # 4. SSE observer: observe=1 requested, rev bump, clean stop
        br2 = MiRoomsBridge(base_url=f"http://127.0.0.1:{port}", token=secret_tok)
        started = br2.start_sse_observer()
        deadline = time.time() + 5.0
        while br2.get_live_snapshot()["event_count"] < 1 and time.time() < deadline:
            time.sleep(0.05)
        snap = br2.get_live_snapshot()
        br2.stop_sse_observer()
        checks["sse_observer_requests_observe_and_bumps_rev"] = (
            started is True
            and any("observe=1" in q for q in sse_observe_requests)
            and snap["rev"] >= 1 and snap["ok"] and snap["brand"] == "MiRooms"
            and snap["event_count"] >= 1 and snap["latest_event"] is not None
        )
        if not checks["sse_observer_requests_observe_and_bumps_rev"]:
            wrong_acc += 1
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniSurface MiRooms Pluggable Frontend Bridge")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--overview", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.overview:
        print(json.dumps(get_mirooms_bridge().get_overview(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
