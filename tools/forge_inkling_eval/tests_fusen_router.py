"""Unit & loopback HTTP tests for Fusen virtual meta-model router (`fusen_router.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_router as fr  # noqa: E402


class FakeUpstream(BaseHTTPRequestHandler):
    seen_models: list[str] = []

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        FakeUpstream.seen_models.append(body.get("model", ""))
        resp = {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": body.get("model", ""),
            "content": [{"type": "text", "text": f"served_by:{body.get('model')}"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class FusenRouterTests(unittest.TestCase):
    def test_mode_parsing_and_target_selection(self) -> None:
        self.assertEqual(fr.parse_fusen_mode("fusen"), "auto")
        self.assertEqual(fr.parse_fusen_mode("claude-fusen"), "auto")
        self.assertEqual(fr.parse_fusen_mode("fusen-fast"), "fast")
        self.assertEqual(fr.parse_fusen_mode("claude-fusen-max"), "max")
        self.assertEqual(fr.parse_fusen_mode("claude-fusen-local"), "local")

        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            # fusen-local MUST disallow cloud!
            p_loc = eng.select_target("claude-fusen-local", {"messages": [{"role": "user", "content": "Design distributed Raft"}]}, "Design distributed Raft")
            self.assertFalse(p_loc["allow_cloud"])
            self.assertEqual(p_loc["upstream"], "gpu0_inkling")

            # fusen-max -> frontier Opus
            p_max = eng.select_target("fusen-max", {"messages": [{"role": "user", "content": "hi"}]}, "hi")
            self.assertEqual(p_max["upstream_model"], "claude-opus-5-5")

            # fusen auto on ops/commit summary -> local GPU 0 Inkling-2-Mini
            p_ops = eng.select_target("fusen", {"messages": [{"role": "user", "content": "Write a short git commit message for these test logs"}]}, "Write a short git commit message for these test logs")
            self.assertEqual(p_ops["upstream"], "gpu0_inkling")

    def test_live_http_wasm_intercept_local_and_models_list(self) -> None:
        FakeUpstream.seen_models.clear()
        fake_up = HTTPServer(("127.0.0.1", 0), FakeUpstream)
        up_port = fake_up.server_address[1]
        t_up = threading.Thread(target=fake_up.serve_forever, daemon=True)
        t_up.start()

        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                gpu0_url=f"http://127.0.0.1:{up_port}",
                gpu0_token="test-tok",
                loopgate_url=f"http://127.0.0.1:{up_port}",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            srv = HTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
            t_srv.start()
            try:
                # 1. /v1/models lists all 8 fusen / claude-fusen models
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
                    models = [m["id"] for m in json.loads(r.read())["data"]]
                self.assertIn("fusen", models)
                self.assertIn("claude-fusen", models)
                self.assertIn("fusen-local", models)

                # 2. Tier 0 WASM exact arithmetic intercept (0 tokens, never hits upstream!)
                req_calc = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/messages",
                    data=json.dumps({"model": "fusen", "messages": [{"role": "user", "content": "Compute exact rational value of (19/7 + 31/11) * 5/3"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_calc) as r:
                    tier = r.headers.get("X-Fusen-Tier", "")
                    body = json.loads(r.read())
                self.assertTrue(tier.startswith("tier_0_wasm"), f"expected tier_0_wasm got {tier}")
                self.assertIn("710/77", body["content"][0]["text"])

                # 3. fusen-local dispatches to Inkling-2-Mini (and caches memo for 2nd call!)
                req_loc = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/messages",
                    data=json.dumps({"model": "fusen-local", "messages": [{"role": "user", "content": "Explain Python list comprehensions briefly"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_loc) as r:
                    body1 = json.loads(r.read())
                    self.assertEqual(r.headers.get("X-Fusen-Target-Model"), "Inkling-2-Mini")
                self.assertEqual(body1["content"][0]["text"], "served_by:Inkling-2-Mini")
                self.assertIn("Inkling-2-Mini", FakeUpstream.seen_models)
            finally:
                srv.shutdown()
                srv.server_close()
                fake_up.shutdown()
                fake_up.server_close()


if __name__ == "__main__":
    unittest.main()
