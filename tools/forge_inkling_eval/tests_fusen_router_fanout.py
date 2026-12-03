#!/usr/bin/env python3
"""Live HTTP tests for O551 POST /v1/fusen/fanout (warm-prefix + parallel lanes)."""
from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import shared_prefix_fanout as spf  # noqa: E402
from fusen_router import FusenRouterEngine, _safe_header_value, make_handler  # noqa: E402


class MockUpstream(BaseHTTPRequestHandler):
    """OpenAI/Anthropic-compatible mock; records every payload it receives."""

    seen: list = []
    lock = threading.Lock()
    responses: dict = {}

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = {}
        with self.lock:
            self.seen.append(payload)
            idx = len(self.seen)
        content = self.responses.get(idx, "plain answer")
        body = json.dumps({
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7,
                      "prompt_tokens_details": {"cached_tokens": 5}},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _post(url, obj):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8")), dict(r.headers)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw), dict(e.headers)
        except Exception:
            return e.code, {"raw": raw}, dict(e.headers)


def _get(url):
    with urllib.request.urlopen(url, timeout=15) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


class FanoutTests(__import__("unittest").TestCase):
    def setUp(self):
        MockUpstream.seen = []
        MockUpstream.responses = {}
        self.up = HTTPServer(("127.0.0.1", 0), MockUpstream)
        threading.Thread(target=self.up.serve_forever, daemon=True).start()
        self.up_url = f"http://127.0.0.1:{self.up.server_address[1]}"

        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.eng = FusenRouterEngine(
            gpu0_url=self.up_url, loopgate_url=self.up_url,
            routing_log=Path(self._td.name) / "route.jsonl",
            memo_db=Path(self._td.name) / "memo.sqlite")
        self.srv = HTTPServer(("127.0.0.1", 0), make_handler(self.eng))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown(); self.srv.server_close()
        self.up.shutdown(); self.up.server_close()
        self._td.cleanup()

    # 1. _safe_header_value strips CRLF from an upstream 503 JSON error string.
    def test_safe_header_value_strips_crlf(self):
        dirty = '{"error": "upstream 503\r\nInjected: yes"}\n'
        clean = _safe_header_value(dirty)
        self.assertNotIn("\r", clean)
        self.assertNotIn("\n", clean)
        self.assertIn("upstream 503", clean)
        self.assertIn("Injected: yes", clean)
        code, body, hdrs = _post(self.base + "/v1/fusen/fanout", {"shared_prefix": 5})
        self.assertEqual(code, 400)

    # 2. Live warm-prefix (lane 0) -> parallel lanes, canonical sha256, winner selection.
    def test_live_fanout_warm_prefix_and_winner(self):
        canon_text, canon_info = spf.canonicalize_system_prefix("  hello   world  \n")
        sha = canon_info["prefix_sha256"]
        # Lane 0 runs first to warm prefix, then lanes 1..2 run in parallel (3 total calls).
        MockUpstream.responses = {1: "not json", 2: '{"ok": 1}', 3: "also not"}
        code, out, _ = _post(self.base + "/v1/fusen/fanout", {
            "shared_prefix": "  hello   world  \n",
            "tasks": ["a", "b", "c"],
            "endpoint_url": self.up_url,
            "verify_json": True,
        })
        self.assertEqual(code, 200)
        self.assertEqual(out["canonical_prefix_sha256"], sha)
        self.assertEqual(out["total_candidates"], 3)
        self.assertEqual(out["passed_count"], 1)
        self.assertIsNotNone(out["winner"])
        self.assertEqual(out["winner"]["text"], '{"ok": 1}')
        self.assertIn("aggregate_tok_s", out)
        self.assertIn("wall_ms", out)
        self.assertIn("prefix_cache_hit_ratio", out)
        self.assertEqual(len(MockUpstream.seen), 3)

    # 3. verify_regex selects the matching candidate.
    def test_live_fanout_verify_regex(self):
        MockUpstream.responses = {1: "alpha", 2: "beta-42-gamma"}
        code, out, _ = _post(self.base + "/v1/fusen/fanout", {
            "shared_prefix": "sys",
            "prompt": "go", "n": 2,
            "endpoint_url": self.up_url,
            "verify_regex": r"beta-\d+-gamma",
        })
        self.assertEqual(code, 200)
        self.assertEqual(out["total_candidates"], 2)
        self.assertEqual(out["passed_count"], 1)
        self.assertEqual(out["winner"]["text"], "beta-42-gamma")

    # 4. Invalid body -> 400.
    def test_live_fanout_invalid_body(self):
        code, out, _ = _post(self.base + "/v1/fusen/fanout", {"shared_prefix": "x"})
        self.assertEqual(code, 400)
        self.assertIn("error", out)

    # 5. GET /v1/fusen/stats['wave6'] counters increment.
    def test_stats_wave6_counters(self):
        MockUpstream.responses = {1: "warm", 2: "hit"}
        code, out, _ = _post(self.base + "/v1/fusen/fanout", {
            "shared_prefix": "sys", "tasks": ["t1"], "endpoint_url": self.up_url})
        self.assertEqual(code, 200)
        _, stats = _get(self.base + "/v1/fusen/stats")
        w6 = stats["wave6"]
        self.assertEqual(w6["fanout_runs"], 1)
        self.assertEqual(w6["fanout_total_candidates"], 1)

    # 6. warm=False skips serial lane-0 warmup and fires all lanes in parallel.
    def test_live_fanout_warm_false_skips_serial_warmup(self):
        MockUpstream.responses = {1: "a", 2: "b", 3: "c", 4: "d"}
        code, out, _ = _post(self.base + "/v1/fusen/fanout", {
            "shared_prefix": "already warm prefix",
            "tasks": ["t1", "t2", "t3", "t4"],
            "endpoint_url": self.up_url,
            "warm": False,
        })
        self.assertEqual(code, 200)
        self.assertFalse(out["warm"])
        self.assertEqual(out["total_candidates"], 4)
        self.assertEqual(len(MockUpstream.seen), 4)


if __name__ == "__main__":
    import unittest
    unittest.main()
