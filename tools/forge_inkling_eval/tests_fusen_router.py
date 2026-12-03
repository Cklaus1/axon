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
from unittest import mock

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

    def _engine(self, td: str) -> "fr.FusenRouterEngine":
        return fr.FusenRouterEngine(
            loopgate_url="http://127.0.0.1:1",
            routing_log=Path(td) / "route.jsonl",
            memo_db=Path(td) / "memo.sqlite",
        )

    @staticmethod
    def _body(prompt: str, pad_chars: int = 0, tools: bool = False) -> dict:
        content = prompt + ("x" * pad_chars)
        body: dict = {"messages": [{"role": "user", "content": content}]}
        if tools:
            body["tools"] = [{"name": "bash", "description": "run", "input_schema": {"type": "object", "properties": {}}}]
        return body

    def test_local_first_thresholds(self) -> None:
        refactor = "Refactor this function to use iterators"
        ops = "Write a short git commit message for these test logs"
        plan = "Design distributed Raft consensus architecture for a multi-region database"
        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            eng = self._engine(td)
            self.assertEqual(eng.gpu0_max_chars, 160_000)
            self.assertEqual(eng.qwen_max_chars, 520_000)

            # 100K-char edit_refactor stays on local Qwen (NOT Sonnet)
            p = eng.select_target("claude-fusen", self._body(refactor, 100_000), refactor)
            self.assertEqual(p["upstream"], "loopgate_qwen")
            self.assertEqual(p["upstream_model"], "claude-qwen")
            self.assertEqual(p["tier"], "tier_2_qwen_local")

            # 80K-char ops_parse_commit stays on GPU 0 Inkling with LOCAL Qwen fallback first
            p = eng.select_target("claude-fusen", self._body(ops, 80_000), ops)
            self.assertEqual(p["upstream"], "gpu0_inkling")
            self.assertEqual(p["upstream_model"], "Inkling-2-Mini")
            self.assertEqual(p["fallback_model"], "claude-qwen")

            # ops between gpu0 and qwen thresholds -> Qwen
            p = eng.select_target("claude-fusen", self._body(ops, 300_000), ops)
            self.assertEqual(p["upstream"], "loopgate_qwen")

            # >= qwen_max_chars or plan_arch -> Tier 3
            p = eng.select_target("claude-fusen", self._body(refactor, 600_000), refactor)
            self.assertEqual(p["tier"], "tier_3_frontier_opus")
            p = eng.select_target("claude-fusen", self._body(plan), plan)
            self.assertEqual(p["tier"], "tier_3_frontier_opus")
            self.assertEqual(p["upstream_model"], "claude-opus-5-5")

    def test_env_threshold_overrides(self) -> None:
        refactor = "Refactor this function to use iterators"
        ops = "Write a short git commit message for these test logs"
        env = {"FUSEN_GPU0_MAX_CHARS": "1000", "FUSEN_QWEN_MAX_CHARS": "5000"}
        with tempfile.TemporaryDirectory() as td, mock.patch.dict("os.environ", env), mock.patch.object(
            fr, "_load_gemini_api_key", return_value=""
        ):
            eng = self._engine(td)
            self.assertEqual((eng.gpu0_max_chars, eng.qwen_max_chars), (1000, 5000))
            self.assertEqual(eng.select_target("fusen", self._body(ops, 100), ops)["upstream"], "gpu0_inkling")
            self.assertEqual(eng.select_target("fusen", self._body(ops, 2000), ops)["upstream"], "loopgate_qwen")
            self.assertEqual(eng.select_target("fusen", self._body(refactor, 2000), refactor)["upstream"], "loopgate_qwen")
            self.assertEqual(eng.select_target("fusen", self._body(refactor, 6000), refactor)["tier"], "tier_3_frontier_opus")
        with mock.patch.dict("os.environ", {"FUSEN_GPU0_MAX_CHARS": "bogus"}), tempfile.TemporaryDirectory() as td:
            self.assertEqual(self._engine(td).gpu0_max_chars, fr.DEFAULT_GPU0_MAX_CHARS)

    def test_neon_escalation_for_toolless_plan_arch(self) -> None:
        plan = "Design distributed Raft consensus architecture for a multi-region database"
        neon_ok = (200, {"ok": True, "response": "neon plan", "backend": "agy", "conversation_id": "c1", "latency_ms": 5})
        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            eng = self._engine(td)
            with mock.patch.object(eng, "handle_escalate_agy", return_value=neon_ok) as m:
                code, _ct, raw, hdrs = eng._execute_inference("anthropic", {"model": "claude-fusen", **self._body(plan)}, {})
                self.assertEqual(code, 200)
                self.assertEqual(hdrs["X-Fusen-Tier"], "tier_3_agy_neon")
                self.assertIn("neon plan", raw.decode())
                m.assert_called_once()
                self.assertEqual(eng.stats["sonnet_escalations_avoided"], 1)

            # Opt-out header -> no Neon call
            with mock.patch.object(eng, "handle_escalate_agy", return_value=neon_ok) as m:
                try:
                    eng._execute_inference(
                        "anthropic", {"model": "claude-fusen", **self._body(plan + " v2")}, {"x-fusen-no-neon": "1"}
                    )
                except Exception:
                    pass
                m.assert_not_called()

            # Env kill-switch -> no Neon call
            with mock.patch.dict("os.environ", {"FUSEN_PREFER_NEON_ESCALATION": "0"}), mock.patch.object(
                eng, "handle_escalate_agy", return_value=neon_ok
            ) as m:
                try:
                    eng._execute_inference("anthropic", {"model": "claude-fusen", **self._body(plan + " v3")}, {})
                except Exception:
                    pass
                m.assert_not_called()

            # Tool-bearing plan_arch turn stays on Anthropic-wire upstream (never Neon)
            with mock.patch.object(eng, "handle_escalate_agy", return_value=neon_ok) as m:
                try:
                    eng._execute_inference(
                        "anthropic", {"model": "claude-fusen", **self._body(plan + " v4", tools=True)}, {}
                    )
                except Exception:
                    pass
                m.assert_not_called()
            self.assertEqual(eng.stats["sonnet_escalations_avoided"], 1)

    def test_stats_endpoint_exposes_local_share_and_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.stats["total_requests"] = 10
            eng.stats["tier1_total"] = 3
            eng.stats["tier2_total"] = 4
            srv = HTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/fusen/stats") as r:
                    d = json.loads(r.read())
                self.assertEqual(d["local_share_pct"], 70.0)
                self.assertEqual(d["gpu0_max_chars"], eng.gpu0_max_chars)
                self.assertEqual(d["qwen_max_chars"], eng.qwen_max_chars)
                self.assertIn("sonnet_escalations_avoided", d["stats"])
            finally:
                srv.shutdown()
                srv.server_close()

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
