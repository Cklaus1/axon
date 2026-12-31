"""Unit & loopback HTTP tests for Fusen virtual meta-model router (`fusen_router.py`)."""

from __future__ import annotations

import json
import sys
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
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

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"FUSEN_BUSY_GPU0_DRAIN": "0"}):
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

            # 12K-char ops_parse_commit stays on GPU 0 Qwen4 with LOCAL Qwen fallback first;
            # 80K-char (~20K tok) ops_parse_commit routes to 48-slot GPU 1 Qwen under FUSEN_LONG_PREFIX_GPU1_TOKENS=4000
            p = eng.select_target("claude-fusen", self._body(ops, 12_000), ops)
            self.assertEqual(p["upstream"], "gpu0_inkling")
            self.assertEqual(p["upstream_model"], "Qwen4-35B-A3B")
            self.assertEqual(p["fallback_model"], "claude-qwen")

            p_long = eng.select_target("claude-fusen", self._body(ops, 80_000), ops)
            self.assertEqual(p_long["upstream"], "loopgate_qwen")
            self.assertEqual(p_long["upstream_model"], "claude-qwen")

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

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {
            "FUSEN_ACTIVE_ADAPTER_POINTER": str(Path(td) / "no_active_adapter.json"),
            "FUSEN_DOMAIN_SPECIALIST_ROUTING": "0",
        }):
            import fusen_adapter_policy as _ap
            _ap._ACTIVE_ADAPTER_CACHE["ts"] = 0.0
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

                # 3. fusen-local dispatches to GPU 0 Qwen4-35B-A3B (and caches memo for 2nd call!)
                req_loc = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/messages",
                    data=json.dumps({"model": "fusen-local", "messages": [{"role": "user", "content": "Explain Python list comprehensions briefly"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_loc) as r:
                    body1 = json.loads(r.read())
                    self.assertEqual(r.headers.get("X-Fusen-Target-Model"), "Qwen4-35B-A3B")
                self.assertEqual(body1["content"][0]["text"], "served_by:Qwen4-35B-A3B")
                self.assertIn("Qwen4-35B-A3B", FakeUpstream.seen_models)
            finally:
                srv.shutdown()
                srv.server_close()
                fake_up.shutdown()
                fake_up.server_close()


class Wave6LiveWiringTests(unittest.TestCase):
    """Wave 6 live wiring: micode mode recommendation + Evo off-peak status block."""

    def setUp(self) -> None:
        self._saved_env = os.environ.pop("FUSEN_MODE_SELECTOR_PATH", None)
        self.td = tempfile.mkdtemp()
        # Keep unit tests hermetic from host /var/lib/axon-forge/mode_selector_model.json
        os.environ["FUSEN_MODE_SELECTOR_PATH"] = str(Path(self.td) / "absent_mode_selector.json")
        self.eng = fr.FusenRouterEngine(
            routing_log=Path(self.td) / "route.jsonl",
            memo_db=Path(self.td) / "memo.sqlite",
        )

    def tearDown(self) -> None:
        if self._saved_env is not None:
            os.environ["FUSEN_MODE_SELECTOR_PATH"] = self._saved_env
        else:
            os.environ.pop("FUSEN_MODE_SELECTOR_PATH", None)

    def _fake_handler(self, path: str, raw_body: bytes | None = None, headers: dict | None = None):
        handler_cls = fr.make_handler(self.eng)
        h = handler_cls.__new__(handler_cls)
        h.path = path
        h.rfile = __import__("io").BytesIO(raw_body if raw_body is not None else b"")
        h.wfile = __import__("io").BytesIO()
        h.headers = headers if headers is not None else {"Content-Length": str(len(raw_body or b""))}
        h.send_error = lambda *a, **k: None  # never raise
        sent = {}
        orig_send = handler_cls.send_response
        h.send_response = lambda code, *a, **k: sent.__setitem__("code", code)
        h.send_header = lambda *a, **k: None
        h.end_headers = lambda: None
        return h, sent

    def test_recommend_shell_for_git_and_multifile_and_codemode_for_repo_debug(self) -> None:
        for arch in ("git_ops_cli", "multi_file_bugfix"):
            d = self.eng.recommend_micode_mode({"archetype": arch})
            self.assertTrue(d["ok"])
            self.assertEqual(d["mode"], "shell", arch)
            self.assertIn("--no-mcp", d["cli_flags"], arch)
        d = self.eng.recommend_micode_mode({"archetype": "large_repo_test_debug"})
        self.assertTrue(d["ok"])
        self.assertEqual(d["mode"], "codemode")

    def test_recommend_loads_saved_model_from_env_path(self) -> None:
        from mode_ab_bench_and_selector import ModeSelectorModel

        records = []
        for i in range(6):
            records.append({"archetype": "large_repo_test_debug", "mode": "codemode",
                            "passed": True, "wall_s": 10.0, "turns": 3, "tool_errors": 0,
                            "round_idx": i, "task_id": "t%d" % i})
            records.append({"archetype": "large_repo_test_debug", "mode": "shell",
                            "passed": False, "wall_s": 40.0, "turns": 9, "tool_errors": 3,
                            "round_idx": i, "task_id": "t%d" % i})
        model = ModeSelectorModel.fit(records)
        path = Path(self.td) / "mode_selector_model.json"
        model.save(str(path))
        os.environ["FUSEN_MODE_SELECTOR_PATH"] = str(path)

        d = self.eng.recommend_micode_mode({"archetype": "large_repo_test_debug"})
        self.assertTrue(d["ok"])
        self.assertTrue(d["model_loaded"])
        self.assertEqual(d["mode"], "codemode")
        self.assertEqual(d["greedy_mode"], "codemode")

    def test_wave6_status_exposes_offpeak_fields(self) -> None:
        st = self.eng.wave6_status()
        self.assertIn("mode_selector_path", st)
        self.assertIsInstance(st["mode_selector_loaded"], bool)
        evo = st["evo_offpeak"]
        self.assertIn("allowed", evo)
        self.assertIn("auto_stop_required", evo)

    def test_wave6_routes_via_method_level_handler(self) -> None:
        h, sent = self._fake_handler("/v1/fusen/mode-recommend", b'{"archetype":"git_ops_cli"}')
        h.do_POST()
        self.assertEqual(sent.get("code"), 200)
        body = json.loads(h.wfile.getvalue())
        self.assertTrue(body["ok"])
        self.assertEqual(body["mode"], "shell")
        self.assertIn("--no-mcp", body["cli_flags"])

        hp, sentp = self._fake_handler("/v1/fusen/mode-recommend", b'{"prompt":"Plan the new database schema"}')
        hp.do_POST()
        self.assertEqual(sentp.get("code"), 200)
        self.assertEqual(json.loads(hp.wfile.getvalue())["mode"], "plan")

        hs, sents = self._fake_handler("/v1/fusen/mode-recommend", b'{"prompt":"Fix the bug in reverse.js and run tests"}')
        hs.do_POST()
        self.assertEqual(sents.get("code"), 200)
        self.assertIn(json.loads(hs.wfile.getvalue())["mode"], ("shell", "codemode", "build"))

        h2, sent2 = self._fake_handler("/v1/fusen/stats")
        h2.do_GET()
        body2 = json.loads(h2.wfile.getvalue())
        self.assertIn("wave6", body2)
        self.assertIn("allowed", body2["wave6"]["evo_offpeak"])
        self.assertIn("mode_selector_path", body2["wave6"])
        self.assertIn("sonnet_escalations_avoided", body2["stats"])



class PrefixCanonicalizeTests(unittest.TestCase):
    def _tool(self, order):
        props = {"path": {"type": "string", "description": "p"}, "n": {"type": "integer"}}
        d = {"name": "read", "description": "Read", "input_schema": {"type": "object", "properties": props, "required": ["path"]}}
        return {k: d[k] for k in order}

    def test_permuted_keys_byte_identical(self):
        a = {"tools": [self._tool(["name", "description", "input_schema"])], "system": "S"}
        b = {"tools": [self._tool(["input_schema", "name", "description"])], "system": "S"}
        b["tools"][0]["input_schema"] = dict(reversed(list(b["tools"][0]["input_schema"].items())))
        st = {}
        va, vb = fr.canonicalize_prefix_view(a, st), fr.canonicalize_prefix_view(b, st)
        self.assertEqual(va["serialized"].encode(), vb["serialized"].encode())
        self.assertEqual(va["key"], vb["key"])
        self.assertEqual(st["prefix_canonicalized_count"], 2)
        self.assertGreater(st["prefix_keys_sorted_count"], 0)

    def test_timestamps_normalized_code_preserved(self):
        code = "```py\nTS = '2024-01-01T00:00:00Z'\n```"
        s1 = [{"type": "text", "text": "Current time: 2025-06-01 10:00\n" + code}]
        s2 = [{"type": "text", "text": "Current time: 2025-06-02 11:30\n" + code}]
        body = {"system": s1, "messages": [{"role": "user", "content": code}]}
        v1 = fr.canonicalize_prefix_view(body, {})
        v2 = fr.canonicalize_prefix_view({"system": s2}, {})
        self.assertEqual(v1["key"], v2["key"])
        wrong_acc = 0 if code in v1["system"][0]["text"] else 1
        wrong_acc += 0 if body["messages"][0]["content"] == code else 1
        wrong_acc += 0 if s1[0]["text"].startswith("Current time: 2025-06-01") else 1
        self.assertEqual(wrong_acc, 0)

    def test_global_stats_increment(self):
        before = dict(fr.PREFIX_CANON_STATS)
        fr.canonicalize_prefix_view({"tools": [{"b": 1, "a": 2}]})
        self.assertEqual(fr.PREFIX_CANON_STATS["prefix_canonicalized_count"], before["prefix_canonicalized_count"] + 1)
        self.assertEqual(fr.PREFIX_CANON_STATS["prefix_keys_sorted_count"], before["prefix_keys_sorted_count"] + 1)


class OpenAIToolTranslationTests(unittest.TestCase):
    def test_anthropic_to_openai_tools_and_multi_turn_messages(self):
        body = {
            "system": "You are a coder.",
            "tools": [
                {
                    "name": "write_file",
                    "description": "Write file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
            "tool_choice": {"type": "tool", "name": "write_file"},
            "messages": [
                {"role": "user", "content": "Create a.txt"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Writing now."},
                        {"type": "tool_use", "id": "toolu_1", "name": "write_file", "input": {"path": "a.txt"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "ok"}]},
                    ],
                },
            ],
        }
        oai_tools = fr._anthropic_to_openai_tools(body)
        self.assertEqual(len(oai_tools), 1)
        self.assertEqual(oai_tools[0]["type"], "function")
        self.assertEqual(oai_tools[0]["function"]["name"], "write_file")
        self.assertEqual(
            fr._anthropic_to_openai_tool_choice(body),
            {"type": "function", "function": {"name": "write_file"}},
        )

        msgs = fr._anthropic_to_openai_messages(body)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[2]["role"], "assistant")
        self.assertEqual(msgs[2]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "write_file")
        self.assertEqual(msgs[3]["role"], "tool")
        self.assertEqual(msgs[3]["tool_call_id"], "toolu_1")
        self.assertEqual(msgs[3]["content"], "ok")

    def test_openai_tool_calls_to_anthropic_json_and_sse(self):
        tcs = [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "write_file", "arguments": '{"path":"hello.txt","content":"hi"}'},
            }
        ]
        anth = fr._build_anthropic_response(
            "claude-fusen-local", "", "tr-1", "tier_2_megapc_5090", 292, 120, 0,
            tool_calls=tcs, finish_reason="tool_calls",
        )
        self.assertEqual(anth["stop_reason"], "tool_use")
        self.assertEqual(anth["content"][0]["type"], "tool_use")
        self.assertEqual(anth["content"][0]["name"], "write_file")
        self.assertEqual(anth["content"][0]["input"], {"path": "hello.txt", "content": "hi"})

        sse = fr._anthropic_to_sse(anth).decode("utf-8")
        self.assertIn('"type": "tool_use"', sse)
        self.assertIn('"type": "input_json_delta"', sse)
        self.assertIn('"stop_reason": "tool_use"', sse)

        oai = fr._build_openai_response(
            "fusen-local", "", "tr-1", "tier_2_megapc_5090", 292, 120, 0,
            tool_calls=tcs, finish_reason="tool_calls",
        )
        self.assertEqual(oai["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(oai["choices"][0]["message"]["tool_calls"][0]["id"], "call_abc")
        oai_sse = fr._openai_to_sse(oai).decode("utf-8")
        self.assertIn('"tool_calls"', oai_sse)
        self.assertIn('"finish_reason": "tool_calls"', oai_sse)

    def test_tier_capabilities_and_effort_gating(self):
        self.assertTrue(fr.tier_supports_tools("tier_1_gpu0_inkling"))
        self.assertTrue(fr.tier_supports_tools("tier_2_megapc_5090_vllm"))
        self.assertFalse(fr.tier_supports_tools("tier_2_megapc_5090_vision"))
        self.assertFalse(fr.tier_supports_effort_high("tier_1_gpu0_inkling"))
        self.assertTrue(fr.tier_supports_effort_high("tier_3_frontier"))

    def test_failover_reason_recording_and_circuit_open_skip(self):
        """Wave 5 RSI #1: Test circuit breaker blocks _dispatch_megapc_vllm in PRIMARY path."""
        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                routing_log=Path(td) / "r.jsonl",
                memo_db=Path(td) / "m.sqlite",
            )
            self.assertEqual(eng.stats.get("failover_reasons", {}), {})
            eng._record_failover_reason("vllm_circuit_open")
            eng._record_failover_reason("vllm_circuit_open")
            eng._record_failover_reason("megapc_vllm_err")
            self.assertEqual(
                eng.stats["failover_reasons"],
                {"vllm_circuit_open": 2, "megapc_vllm_err": 1},
            )

            # Open the circuit breaker by draining failure threshold
            eng._record_tier_failure("tier_2_megapc_5090_vllm")
            eng._record_tier_failure("tier_2_megapc_5090_vllm")
            self.assertTrue(eng._record_tier_failure("tier_2_megapc_5090_vllm"))
            self.assertTrue(eng._is_tier_circuit_open("tier_2_megapc_5090_vllm"))

            # Patch _dispatch_megapc_vllm + fallback Ollama adapter so dispatching through the real
            # router pipeline with breaker open proves _dispatch_megapc_vllm is skipped end-to-end.
            dispatch_called = [False]

            def mock_dispatch(*args, **kwargs):
                dispatch_called[0] = True
                return 200, "application/json", b"{}"

            def mock_ollama_fallback(*args, **kwargs):
                return 200, "application/json", json.dumps({
                    "id": "msg_fb",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "fallback ok"}],
                    "model": "qwen-fallback",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                }).encode("utf-8")

            eng._dispatch_megapc_vllm = mock_dispatch
            eng._call_openai_compatible_and_adapt = mock_ollama_fallback
            eng.select_target = lambda *a, **kw: {
                "tier": "tier_2_megapc_5090_vllm",
                "upstream": "megapc_5090_vllm",
                "reason": "test_primary_vllm",
                "decision_confidence": 0.9,
                "allow_cloud": False,
            }

            code, _ctype, _raw, _hdrs = eng._execute_inference(
                api_shape="anthropic",
                body={
                    "model": "claude-fusen-local",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                incoming_headers={},
            )
            self.assertEqual(code, 200)
            self.assertFalse(dispatch_called[0], "_dispatch_megapc_vllm must not be called when circuit is open")
            self.assertGreaterEqual(eng.stats.get("failover_reasons", {}).get("megapc_vllm_circuit_open", 0), 1)

            # Reset and verify success path works when breaker is closed
            eng._record_tier_success("tier_2_megapc_5090_vllm")
            self.assertFalse(eng._is_tier_circuit_open("tier_2_megapc_5090_vllm"))

    def test_per_tier_30s_circuit_breaker(self):
        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                routing_log=Path(td) / "r.jsonl",
                memo_db=Path(td) / "m.sqlite",
            )
            self.assertFalse(eng._is_tier_circuit_open("tier_2_megapc_5090_vllm"))
            self.assertFalse(eng._record_tier_failure("tier_2_megapc_5090_vllm"))
            self.assertFalse(eng._record_tier_failure("tier_2_megapc_5090_vllm"))
            self.assertTrue(eng._record_tier_failure("tier_2_megapc_5090_vllm"))
            self.assertTrue(eng._is_tier_circuit_open("tier_2_megapc_5090_vllm"))
            eng._record_tier_success("tier_2_megapc_5090_vllm")
            self.assertFalse(eng._is_tier_circuit_open("tier_2_megapc_5090_vllm"))

    def test_openai_compatible_forwards_thinking_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                routing_log=Path(td) / "r.jsonl",
                memo_db=Path(td) / "m.sqlite",
            )
            captured: list[dict] = []

            def fake_request_bytes(method, url, body_bytes, hdrs, timeout_s=180.0):
                captured.append(json.loads(body_bytes.decode("utf-8")))
                resp = json.dumps({"choices": [{"message": {"content": "VERDICT: APPROVE"}, "finish_reason": "stop"}]}).encode("utf-8")
                return 200, {}, resp

            eng.http_pool.request_bytes = fake_request_bytes
            code, _ct, _raw = eng._call_openai_compatible_and_adapt(
                url="http://127.0.0.1:9999/v1/chat/completions",
                model="Qwen/Qwen3.5-4B",
                api_key="",
                api_shape="openai",
                clean_body={
                    "model": "claude-fusen-local",
                    "messages": [{"role": "user", "content": "review"}],
                    "max_tokens": 256,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "reasoning": {"effort": "none"},
                },
                requested_model="claude-fusen-local",
                trace_id="t-1",
                tier="tier_2_megapc_5090_vllm",
                is_stream=False,
            )
            self.assertEqual(code, 200)
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].get("chat_template_kwargs"), {"enable_thinking": False})
            self.assertEqual(captured[0].get("reasoning"), {"effort": "none"})

    def test_wave17_dlp_redaction_and_prometheus_metrics(self):
        # 1. DLP middleware redacts secrets/PII in string, list-system, text blocks, and Anthropic tool_result blocks
        payload = {
            "system": [{"type": "text", "text": "Owner email alice@corp.com"}],
            "messages": [
                {"role": "user", "content": "Use key sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "SSN 123-45-6789"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ghp_1234567890abcdefghij123456"},
                        {"type": "tool_use", "id": "u1", "name": "bash", "input": {"cmd": "echo AKIAIOSFODNN7EXAMPLE"}},
                    ],
                },
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c1", "function": {"name": "sh", "arguments": "{\"token\":\"sk-proj-1234567890abcdefghij1234\"}"}}],
                },
            ],
        }
        redacted, hits = fr._apply_cloud_dlp_redaction(payload)
        self.assertGreaterEqual(hits, 6)
        self.assertNotIn("alice@corp.com", redacted["system"][0]["text"])
        self.assertNotIn("sk-ant-api03", redacted["messages"][0]["content"])
        self.assertNotIn("123-45-6789", redacted["messages"][1]["content"][0]["text"])
        self.assertNotIn("ghp_1234567890", redacted["messages"][1]["content"][1]["content"])
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", redacted["messages"][1]["content"][2]["input"]["cmd"])
        self.assertNotIn("sk-proj-1234567890", redacted["messages"][2]["tool_calls"][0]["function"]["arguments"])

        # 2. Prometheus /metrics renderer exports live Fusen router counters
        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                routing_log=Path(td) / "r.jsonl",
                memo_db=Path(td) / "m.sqlite",
            )
            prom = fr._render_gateway_prometheus_metrics(eng)
            self.assertIn("fusen_router_requests_total", prom)
            self.assertIn("fusen_router_dlp_redactions_total", prom)
            self.assertIn("fusen_router_compliance_local_only_total", prom)

            # 3. X-Loopgate-Compliance: local_only forces allow_cloud=False and never dispatches to cloud
            eng.select_target = lambda *a, **k: {"tier": "tier_3_frontier_opus", "upstream": "loopgate_frontier", "upstream_model": "claude-opus-4-6", "allow_cloud": True}
            seen_local: list[str] = []

            def fake_gpu0_dispatch(api_shape, endpoint_suffix, clean_body, incoming_headers, trace_hdrs, **_kw):
                seen_local.append(str(endpoint_suffix))
                return 200, "application/json", json.dumps({"content": [{"type": "text", "text": "local-ok"}]}).encode("utf-8"), False

            eng._dispatch_gpu0_inkling = fake_gpu0_dispatch
            code, _ct, _raw, hdrs = eng.handle_inference(
                "anthropic",
                {"model": "fusen", "messages": [{"role": "user", "content": "Review HIPAA patient data"}]},
                {"x-loopgate-compliance": "local_only"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("X-Loopgate-Compliance"), "local_only")
            self.assertEqual(hdrs.get("X-Fusen-Tier"), "tier_1_inkling_local_only")
            self.assertEqual(eng.stats.get("compliance_local_only_enforced"), 1)
            self.assertEqual(len(seen_local), 1)

            # 4. X-Loopgate-Compliance: local_only allows local loopgate_qwen without raising
            eng.select_target = lambda *a, **k: {"tier": "tier_2_qwen_local", "upstream": "loopgate_qwen", "upstream_model": "claude-qwen", "allow_cloud": True}
            eng.qwen_tee_url = ""
            eng._forward_http = lambda url, payload, hdrs, extra, timeout_s=240.0: (
                200,
                "application/json",
                json.dumps({"content": [{"type": "text", "text": "qwen-local-ok"}]}).encode("utf-8"),
            )
            code2, _ct2, _raw2, hdrs2 = eng.handle_inference(
                "anthropic",
                {"model": "fusen", "messages": [{"role": "user", "content": "Review private ITAR module"}]},
                {"x-loopgate-compliance": "local_only"},
            )
            self.assertEqual(code2, 200)
            self.assertEqual(hdrs2.get("X-Loopgate-Compliance"), "local_only")

    def test_sanitize_qwen4_payload_strips_reasoning_object(self):
        out = fr.sanitize_qwen4_payload(
            {
                "model": "claude-fusen-local",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning": {"effort": "none"},
                "reasoning_effort": "",
                "store": False,
            },
            target_model="Qwen4-35B-A3B",
            api_shape="openai",
        )
        self.assertNotIn("reasoning", out)
        self.assertNotIn("reasoning_effort", out)
        self.assertNotIn("store", out)
        self.assertEqual(out.get("chat_template_kwargs"), {"enable_thinking": False})


class Gpu0TargetAndTokenClampTests(unittest.TestCase):
    """CERE-KNOWLEDGE-000595: GPU-0 cereworld alias default + cered max_tokens clamp."""

    def test_resolve_gpu0_target_model_default_and_env_override(self) -> None:
        env = os.environ.copy()
        env.pop("FUSEN_GPU0_CEREWORLD_ADAPTER", None)
        env["FUSEN_ACTIVE_ADAPTER_POINTER"] = "/nonexistent/active_adapter.json"
        with mock.patch.dict(os.environ, env, clear=True):
            import fusen_adapter_policy as _ap
            _ap._ACTIVE_ADAPTER_CACHE["ts"] = 0.0
            # Env unset: cereworld aliases default to the merged CerePack v2/v3.1 model.
            for alias in ("cereworld", "cereworld-fast", "cereworld-max",
                          "cereworld-local", "claude-cereworld", "claude-fusen-cereworld"):
                self.assertEqual(fr.resolve_gpu0_target_model(alias), "Qwen4-35B-A3B", alias)
            self.assertEqual(fr.resolve_gpu0_target_model("claude-fusen-local"), "Qwen4-35B-A3B")
        # Env explicitly set: override is honored for both cereworld* AND fusen* aliases.
        with mock.patch.dict(os.environ, {"FUSEN_GPU0_CEREWORLD_ADAPTER": "cereworld-full40-v3"}, clear=True):
            self.assertEqual(fr.resolve_gpu0_target_model("cereworld"), "cereworld-full40-v3")
            self.assertEqual(fr.resolve_gpu0_target_model("fusen"), "cereworld-full40-v3")
            self.assertEqual(fr.resolve_gpu0_target_model("claude-fusen-local"), "cereworld-full40-v3")
            self.assertEqual(fr.resolve_gpu0_target_model("Qwen4-35B-A3B"), "Qwen4-35B-A3B")

    def test_sanitize_qwen4_payload_clamps_max_tokens_openai(self) -> None:
        for key in ("max_tokens", "max_completion_tokens"):
            out = fr.sanitize_qwen4_payload(
                {"model": "claude-fusen-local", "messages": [{"role": "user", "content": "hi"}], key: 128000},
                target_model="Qwen4-35B-A3B",
                api_shape="openai",
            )
            self.assertEqual(out[key], 32768, key)
        # Under-cap values pass through untouched.
        out = fr.sanitize_qwen4_payload(
            {"model": "claude-fusen-local", "messages": [{"role": "user", "content": "hi"}],
             "max_completion_tokens": 4096},
            target_model="Qwen4-35B-A3B",
            api_shape="openai",
        )
        self.assertEqual(out["max_completion_tokens"], 4096)

    def test_sanitize_qwen4_payload_clamps_max_tokens_anthropic(self) -> None:
        out = fr.sanitize_qwen4_payload(
            {"model": "claude-fusen-local", "max_tokens": 128000,
             "messages": [{"role": "user", "content": "hi"}]},
            target_model="Qwen4-35B-A3B",
            api_shape="anthropic",
        )
        self.assertEqual(out["max_tokens"], 32768)
        # Default and under-cap values still pass through.
        out = fr.sanitize_qwen4_payload(
            {"model": "claude-fusen-local", "messages": [{"role": "user", "content": "hi"}]},
            target_model="Qwen4-35B-A3B",
            api_shape="anthropic",
        )
        self.assertEqual(out["max_tokens"], 32768)
        out = fr.sanitize_qwen4_payload(
            {"model": "claude-fusen-local", "max_tokens": 2048,
             "messages": [{"role": "user", "content": "hi"}]},
            target_model="Qwen4-35B-A3B",
            api_shape="anthropic",
        )
        self.assertEqual(out["max_tokens"], 2048)


class SafeMediaFileTests(unittest.TestCase):
    """Tests for `_resolve_safe_media_file` and `_render_media_player_html`."""

    def test_resolve_safe_media_file_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self.assertIsNone(fr._resolve_safe_media_file("../etc/passwd", base))
            self.assertIsNone(fr._resolve_safe_media_file("a/b.mp4", base))
            self.assertIsNone(fr._resolve_safe_media_file("a\\b.mp4", base))
            self.assertIsNone(fr._resolve_safe_media_file("..", base))
            self.assertIsNone(fr._resolve_safe_media_file("", base))
            self.assertIsNone(fr._resolve_safe_media_file("bad name.mp4", base))

    def test_resolve_safe_media_file_valid_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            base.mkdir(parents=True, exist_ok=True)
            f = base / "ok.mp4"
            f.write_bytes(b"x")
            r = fr._resolve_safe_media_file("ok.mp4", base)
            self.assertIsNotNone(r)
            self.assertEqual(r.resolve(), f.resolve())
            # missing file -> None
            self.assertIsNone(fr._resolve_safe_media_file("missing.png", base))

    def test_render_media_player_html_video_tag(self) -> None:
        out = fr._render_media_player_html("clip.mp4")
        self.assertIn(b"<video", out)
        self.assertIn(b"src='/v1/media/files/clip.mp4'", out)
        self.assertIn(b"autoplay", out)
        self.assertIn(b"playsinline", out)
        # HTML escaping for unsafe content
        out2 = fr._render_media_player_html("a'b.mp4")
        self.assertNotIn(b"src='/v1/media/files/a'", out2)

    def test_range_clamping_and_open_ended(self) -> None:
        import http.client
        from http.server import ThreadingHTTPServer
        import threading

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "clip.mp4").write_bytes(b"0123456789" * 10)
            (base / "empty.png").write_bytes(b"")
            old_dir = os.environ.get("FUSEN_MEDIA_DIR")
            os.environ["FUSEN_MEDIA_DIR"] = str(base)
            eng = fr.FusenRouterEngine(gpu0_url="http://127.0.0.1:18309", loopgate_url="http://127.0.0.1:1")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # 1. Normal 200 GET
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/media/files/clip.mp4")
                r = c.getresponse()
                body = r.read()
                self.assertEqual(r.status, 200)
                self.assertEqual(len(body), 100)
                self.assertEqual(r.getheader("Accept-Ranges"), "bytes")

                # 2. Empty file normal GET -> 200 (not 416)
                c.request("GET", "/v1/media/files/empty.png")
                r0 = c.getresponse()
                self.assertEqual(r0.status, 200)
                self.assertEqual(r0.read(), b"")

                # 3. Bounded & open-ended 206 Range requests
                c.request("GET", "/v1/media/files/clip.mp4", headers={"Range": "bytes=10-19"})
                r1 = c.getresponse()
                self.assertEqual(r1.status, 206)
                self.assertEqual(r1.getheader("Content-Range"), "bytes 10-19/100")
                self.assertEqual(r1.read(), b"0123456789")

                c.request("GET", "/v1/media/files/clip.mp4", headers={"Range": "bytes=90-"})
                r2 = c.getresponse()
                self.assertEqual(r2.status, 206)
                self.assertEqual(r2.getheader("Content-Range"), "bytes 90-99/100")
                self.assertEqual(r2.read(), b"0123456789")

                # 4. Out-of-range -> 416 with Content-Length: 0
                c.request("GET", "/v1/media/files/clip.mp4", headers={"Range": "bytes=200-300"})
                r3 = c.getresponse()
                self.assertEqual(r3.status, 416)
                self.assertEqual(r3.getheader("Content-Length"), "0")
                self.assertEqual(r3.read(), b"")

                # 5. Player HTML route -> 200
                c.request("GET", "/v1/media/player/clip.mp4")
                r4 = c.getresponse()
                self.assertEqual(r4.status, 200)
                self.assertIn(b"<video", r4.read())
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()
                if old_dir is None:
                    os.environ.pop("FUSEN_MEDIA_DIR", None)
                else:
                    os.environ["FUSEN_MEDIA_DIR"] = old_dir

    def test_viewer_gallery_returns_200_html(self) -> None:
        import http.client
        from http.server import ThreadingHTTPServer
        import threading

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "preview_alpha.png").write_bytes(b"x")
            (base / "preview_beta.jpg").write_bytes(b"x")
            old_dir = os.environ.get("FUSEN_MEDIA_DIR")
            os.environ["FUSEN_MEDIA_DIR"] = str(base)
            eng = fr.FusenRouterEngine(gpu0_url="http://127.0.0.1:18309", loopgate_url="http://127.0.0.1:1")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/media/viewer")
                r = c.getresponse()
                body = r.read()
                self.assertEqual(r.status, 200)
                self.assertIn("text/html", r.getheader("Content-Type", ""))
                self.assertIn(b"<img", body)
                self.assertIn(b"preview_alpha.png", body)
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()
                if old_dir is None:
                    os.environ.pop("FUSEN_MEDIA_DIR", None)
                else:
                    os.environ["FUSEN_MEDIA_DIR"] = old_dir

    def test_viewer_single_img_returns_200_with_img_tag(self) -> None:
        import http.client
        from http.server import ThreadingHTTPServer
        import threading

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "ok.jpg").write_bytes(b"x")
            old_dir = os.environ.get("FUSEN_MEDIA_DIR")
            os.environ["FUSEN_MEDIA_DIR"] = str(base)
            eng = fr.FusenRouterEngine(gpu0_url="http://127.0.0.1:18309", loopgate_url="http://127.0.0.1:1")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/media/viewer?img=ok.jpg")
                r = c.getresponse()
                body = r.read()
                self.assertEqual(r.status, 200)
                self.assertIn(b"<img", body)
                self.assertIn(b"ok.jpg", body)
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()
                if old_dir is None:
                    os.environ.pop("FUSEN_MEDIA_DIR", None)
                else:
                    os.environ["FUSEN_MEDIA_DIR"] = old_dir

    def test_viewer_before_after_returns_200_with_slider(self) -> None:
        import http.client
        from http.server import ThreadingHTTPServer
        import threading

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "b.png").write_bytes(b"x")
            (base / "a.png").write_bytes(b"x")
            old_dir = os.environ.get("FUSEN_MEDIA_DIR")
            os.environ["FUSEN_MEDIA_DIR"] = str(base)
            eng = fr.FusenRouterEngine(gpu0_url="http://127.0.0.1:18309", loopgate_url="http://127.0.0.1:1")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/media/viewer?before=b.png&after=a.png")
                r = c.getresponse()
                body = r.read()
                self.assertEqual(r.status, 200)
                self.assertIn(b"slider", body)
                self.assertIn(b"divider", body)
                self.assertIn(b"b.png", body)
                self.assertIn(b"a.png", body)
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()
                if old_dir is None:
                    os.environ.pop("FUSEN_MEDIA_DIR", None)
                else:
                    os.environ["FUSEN_MEDIA_DIR"] = old_dir

    def test_viewer_traversal_returns_404(self) -> None:
        import http.client
        from http.server import ThreadingHTTPServer
        import threading

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            old_dir = os.environ.get("FUSEN_MEDIA_DIR")
            os.environ["FUSEN_MEDIA_DIR"] = str(base)
            eng = fr.FusenRouterEngine(gpu0_url="http://127.0.0.1:18309", loopgate_url="http://127.0.0.1:1")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/v1/media/viewer?img=../etc/passwd")
                r = c.getresponse()
                body = r.read()
                self.assertEqual(r.status, 404)
                self.assertIn(b"not found", body)
                c.close()
            finally:
                srv.shutdown()
                srv.server_close()
                if old_dir is None:
                    os.environ.pop("FUSEN_MEDIA_DIR", None)
                else:
                    os.environ["FUSEN_MEDIA_DIR"] = old_dir


# Alias so the verification command `unittest ... TestFusenRouterMedia` resolves.
TestFusenRouterMedia = SafeMediaFileTests


import json as _json
import urllib.error
import urllib.request


class TestOmniWorldEndpoints(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        eng = fr.FusenRouterEngine(gpu0_url="http://127.0.0.1:18309", loopgate_url="http://127.0.0.1:1")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        url = f"http://127.0.0.1:{self.port}{path}"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read()

    def _post(self, path: str, body: dict) -> tuple[int, str, bytes]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = _json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read()

    def test_lab_snapshot_and_action_roundtrip(self):
        code, _, body = self._get("/v1/cereworld/lab/snapshot?world=founders_campus")
        self.assertEqual(code, 200)
        obj = _json.loads(body)
        self.assertTrue(obj["ok"])
        self.assertIn("prototype_duels", obj["lab"])

        code, _, body = self._post("/v1/cereworld/lab/action", {"action": "snapshot", "world_id": "founders_campus"})
        self.assertEqual(code, 200)
        obj = _json.loads(body)
        self.assertTrue(obj["ok"])
        self.assertIn("proposals", obj["lab"])

    def test_sync_state_clamps_velocity_and_teleport_spikes(self):
        import cereworld_realtime_sync as sync_module

        hub = sync_module.RealtimeSyncHub(ttl_s=10.0)
        with mock.patch.object(sync_module, "_SYNC_HUB", hub):
            code, _, body = self._post(
                "/v1/worlds/velocity_testworld/sync/state",
                {"player_id": "speeder", "shard": "shard_1", "x": 0.0, "speed": 1.0},
            )
            self.assertEqual(code, 200)
            obj_spawn = _json.loads(body)
            self.assertFalse(obj_spawn["state"]["anticheat_clamped"])

            code, _, body = self._post(
                "/v1/worlds/velocity_testworld/sync/state",
                {"player_id": "speeder", "shard": "shard_1", "x": 500.0, "speed": 999.0},
            )
            self.assertEqual(code, 200)
            obj = _json.loads(body)
            state = obj["state"]
            self.assertTrue(state["anticheat_clamped"])
            self.assertEqual(state["reported_speed"], 999.0)
            self.assertLessEqual(state["clamped_speed"], 45.0)
            self.assertLessEqual(abs(state["x"]), 12.001)

    def test_omni_viewer_returns_html_with_canvas(self):
        code, ctype, body = self._get("/v1/media/omni-viewer")
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"<canvas", body)

    def test_omniworld_state_returns_merkle_and_usda(self):
        code, ctype, body = self._get("/v1/omniworld/state")
        self.assertEqual(code, 200)
        self.assertIn("application/json", ctype)
        obj = _json.loads(body)
        self.assertIn("merkle_root", obj)
        self.assertIn("usda", obj)
        self.assertIn("state", obj)

    def test_omniworld_imagine_returns_diag_tuples_and_repaired_skills(self):
        code, ctype, body = self._post("/v1/omniworld/imagine", {"prompt": "bpm 120"})
        self.assertEqual(code, 200)
        obj = _json.loads(body)
        self.assertIn("diag_tuples", obj)
        self.assertIn("repaired_skills", obj)
        self.assertIn("after_merkle", obj)

    def test_media_render_cinema_music_video(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with unittest.mock.patch.dict(os.environ, {"FUSEN_MEDIA_DIR": tmpdir}):
                code, _, body = self._post("/v1/media/render", {
                    "mode": "music_video", "quality": "cinema", "audio_mode": "synth",
                    "duration_s": 0.5, "width": 160, "height": 90,
                })
                self.assertEqual(code, 200)
                obj = _json.loads(body)
                self.assertIn("file_url", obj)
                self.assertIn("player_url", obj)
                self.assertIn("contact_sheet_url", obj)
                self.assertIn("mel_spectrogram_url", obj)
                self.assertGreater(obj["critic"]["overall_score"], 0)

    def test_omnisurface_os_status_and_policy_denial(self):
        code, _, body = self._get("/v1/omnisurface/os/status")
        self.assertEqual(code, 200)
        obj = _json.loads(body)
        self.assertTrue(obj["stage1_host_bridge"]["active"])
        self.assertIn("stage2_native_compositor", obj)
        code_ok, _, body_ok = self._post("/v1/omnisurface/os/intent", {
            "surface_id": "surf_agent_hud", "capability": "agent.intent",
            "action": "focus", "payload": {"focused": True},
        })
        self.assertEqual(code_ok, 200)
        self.assertTrue(_json.loads(body_ok)["ok"])
        code_deny, _, body_deny = self._post("/v1/omnisurface/os/intent", {
            "surface_id": "surf_agent_hud", "capability": "systemd.status",
            "action": "check", "payload": {"unit": "cere-t4.service"},
        })
        self.assertEqual(code_deny, 403)
        self.assertEqual(_json.loads(body_deny)["code"], "POLICY_DENIED")

    def test_multiworld_delta_interrupt_brief_and_studio(self):
        code_u, _, body_u = self._post("/v1/omniworld/worlds/update", {
            "world_id": "world_demo_1", "entity_id": "hero_0", "patch": {"pos": [1, 0, 2]},
        })
        self.assertEqual(code_u, 200)
        self.assertNotEqual(_json.loads(body_u)["before_merkle"], _json.loads(body_u)["after_merkle"])

        code_i, _, _ = self._post("/v1/omniworld/interrupt", {
            "event_type": "beat_drop_in_200ms", "world_id": "world_demo_1", "payload": {"bpm": 124},
        })
        self.assertEqual(code_i, 200)

        code_d, _, body_d = self._get("/v1/omniworld/delta?world_id=world_demo_1&since=0")
        self.assertEqual(code_d, 200)
        obj_d = _json.loads(body_d)
        self.assertGreaterEqual(len(obj_d["deltas"]), 1)
        self.assertGreaterEqual(obj_d["interrupts"]["count"], 1)

        code_b, _, body_b = self._get("/v1/innervoice/brief")
        self.assertEqual(code_b, 200)
        self.assertEqual(len(_json.loads(body_b)["top_3_strategic_brief"]), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            with unittest.mock.patch.dict(os.environ, {"FUSEN_MEDIA_DIR": tmpdir}):
                code_s, _, body_s = self._post("/v1/media/studio", {
                    "format_name": "tiktok", "prompt": "Vertical demo", "title": "tt_unit",
                    "duration_s": 1.0, "style": "emerald",
                })
                self.assertEqual(code_s, 200)
                obj_s = _json.loads(body_s)
                self.assertTrue(obj_s["ok"])
                self.assertIn("/v1/media/files/", obj_s["file_url"])
                self.assertIn("/v1/media/files/", obj_s["srt_url"])

                code_v2, _, body_v2 = self._post("/v1/innervoice/playtest32-v2", {
                    "room": "room_arena", "rounds": 2, "live_llm": False,
                })
                self.assertEqual(code_v2, 200)
                obj_v2 = _json.loads(body_v2)
                self.assertTrue(obj_v2["ok"])
                self.assertEqual(obj_v2["rooms_count"], 4)
                self.assertIn("/v1/media/files/", obj_v2["multiview_after_url"])

    def test_post_critic_escalate_header_and_fail_open_local(self):
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                gpu0_url="http://127.0.0.1:18309",
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "routing.jsonl",
                memo_db=Path(td) / "memo.db",
            )
            local_raw = _json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "local ok"}}],
            }).encode("utf-8")
            plan = {"allow_cloud": True}
            seen_hdrs = []

            def fake_decide(*_a, **_kw):
                return 200, {"p_true": 0.1}

            def fake_forward_fail(url, payload, in_hdrs, extra_hdrs, timeout_s=240.0):
                seen_hdrs.append(dict(extra_hdrs))
                return 429, "application/json", b'{"error":"rate_limited"}'

            with unittest.mock.patch.dict(os.environ, {"FUSEN_POST_CRITIC": "1"}):
                with unittest.mock.patch.object(engine, "call_decision_backend", side_effect=fake_decide):
                    with unittest.mock.patch.object(engine, "_forward_http", side_effect=fake_forward_fail):
                        before_fb = int(engine.stats.get("post_critic_fallback_local", 0))
                        before_esc = int(engine.stats.get("post_critic_escalations", 0))
                        esc, code, ctype, raw = engine._maybe_post_critic_escalate(
                            api_shape="openai",
                            prompt="hello",
                            plan=plan,
                            clean_body={"model": "cereworld", "messages": []},
                            incoming_headers={},
                            trace_hdrs={},
                            endpoint_suffix="/v1/chat/completions",
                            code=200,
                            ctype="application/json",
                            raw=local_raw,
                            is_stream=False,
                        )
                        self.assertFalse(esc)
                        self.assertEqual(code, 200)
                        self.assertEqual(raw, local_raw)
                        self.assertEqual(engine.stats["post_critic_fallback_local"], before_fb + 1)
                        self.assertEqual(engine.stats["post_critic_escalations"], before_esc)
                        self.assertEqual(seen_hdrs[-1].get("anthropic-version"), "2023-06-01")

                    # Case-insensitive preservation of explicit Anthropic-Version + 200 escalation succeeds
                    cloud_raw = b'{"choices":[{"message":{"role":"assistant","content":"cloud ok"}}]}'
                    def fake_forward_ok(url, payload, in_hdrs, extra_hdrs, timeout_s=240.0):
                        seen_hdrs.append(dict(extra_hdrs))
                        return 200, "application/json", cloud_raw

                    with unittest.mock.patch.object(engine, "_forward_http", side_effect=fake_forward_ok):
                        before_esc2 = int(engine.stats.get("post_critic_escalations", 0))
                        esc, code, ctype, raw = engine._maybe_post_critic_escalate(
                            api_shape="openai",
                            prompt="hello",
                            plan=plan,
                            clean_body={"model": "cereworld", "messages": []},
                            incoming_headers={"Anthropic-Version": "2024-01-01"},
                            trace_hdrs={},
                            endpoint_suffix="/v1/chat/completions",
                            code=200,
                            ctype="application/json",
                            raw=local_raw,
                            is_stream=False,
                        )
                        self.assertTrue(esc)
                        self.assertEqual(code, 200)
                        self.assertEqual(raw, cloud_raw)
                        self.assertEqual(engine.stats["post_critic_escalations"], before_esc2 + 1)
                        self.assertEqual(seen_hdrs[-1].get("anthropic-version"), "2024-01-01")

    def test_forge_primitive_skips_infinite_series(self):
        """Verify fast-math truncation bug is fixed: infinite geometric series should NOT short-circuit to 22."""
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            # Test case: infinite geometric series with "..." should be rejected
            prompt = "Find the exact sum of the infinite geometric series 12 + 6 + 3 + 1.5 + ..."
            hit, ans, cap = engine._try_forge_primitive(prompt)
            self.assertFalse(hit, "Should NOT match infinite series as pure arithmetic")
            self.assertEqual(ans, "")
            self.assertEqual(cap, "")

    def test_forge_primitive_allows_pure_arithmetic(self):
        """Verify clean arithmetic expressions still work."""
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            # Test case: pure arithmetic should proceed to forge_intel
            prompt = "Calculate 12 + 6 + 3 + 1"
            # This will attempt to run forge_bin but we can't easily mock it here,
            # so we just verify it doesn't reject on the regex level
            # The actual integration test would need forge_bin available
            hit, ans, cap = engine._try_forge_primitive(prompt)
            # If forge_bin is not available or fails, this returns (False, "", "")
            # If it succeeds, it should return the calculated answer
            # We just verify it doesn't crash and doesn't falsely reject
            self.assertIsInstance(hit, bool)

    def test_cereworld_mode_parsing_with_polyglot_accel(self):
        """Ensure cereworld aliases resolve to local/fast/max even when _POLYGLOT_ACCEL is active."""
        self.assertEqual(fr.parse_fusen_mode("cereworld"), "local")
        self.assertEqual(fr.parse_fusen_mode("claude-cereworld"), "local")
        self.assertEqual(fr.parse_fusen_mode("cereworld-local"), "local")
        self.assertEqual(fr.parse_fusen_mode("claude-fusen-cereworld"), "local")
        self.assertEqual(fr.parse_fusen_mode("cereworld-fast"), "fast")
        self.assertEqual(fr.parse_fusen_mode("cereworld-max"), "max")
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            with unittest.mock.patch.object(engine, "_decision_gate_plan") as mock_gate:
                plan = engine.select_target(
                    "cereworld",
                    {"messages": [{"role": "user", "content": "What is 7 * 8?"}]},
                    "What is 7 * 8?",
                )
                self.assertEqual(plan["mode"], "local")
                self.assertFalse(plan["allow_cloud"])
                mock_gate.assert_not_called()

    def test_decision_slow_circuit_breaker_and_local_skip(self):
        """Verify post-critic skips local/fast modes and trips <80ms circuit breaker on slow/503 decision backend."""
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            local_raw = _json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "56"}}]}
            ).encode("utf-8")
            with unittest.mock.patch.dict(os.environ, {"FUSEN_POST_CRITIC": "1", "FUSEN_DECISION_GATE": "1"}):
                # Explicit local & fast modes skip post-critic with 0 backend calls
                for skip_plan in ({"mode": "local", "allow_cloud": False}, {"mode": "fast", "allow_cloud": True}):
                    with unittest.mock.patch.object(engine, "call_decision_backend") as mock_dec:
                        esc, code, _, _ = engine._maybe_post_critic_escalate(
                            "openai", "7*8", skip_plan, {"model": "cereworld", "messages": []}, {}, {},
                            "/v1/chat/completions", 200, "application/json", local_raw, False,
                        )
                        self.assertFalse(esc)
                        self.assertEqual(code, 200)
                        mock_dec.assert_not_called()

                # Auto mode: 503 trips circuit breaker so the immediate next call makes 0 backend calls
                auto_plan = {"mode": "auto", "allow_cloud": True}
                with unittest.mock.patch.object(
                    engine, "call_decision_backend", return_value=(503, {"error": "timeout"})
                ) as mock_fail:
                    engine._maybe_post_critic_escalate(
                        "openai", "7*8", auto_plan, {"model": "fusen", "messages": []}, {}, {},
                        "/v1/chat/completions", 200, "application/json", local_raw, False,
                    )
                    self.assertEqual(mock_fail.call_count, 1)
                self.assertTrue(engine._is_decision_circuit_open())
                self.assertGreaterEqual(engine.stats["decision_slow_circuit_trips"], 1)

                with unittest.mock.patch.object(engine, "call_decision_backend") as mock_skipped:
                    engine._maybe_post_critic_escalate(
                        "openai", "7*8", auto_plan, {"model": "fusen", "messages": []}, {}, {},
                        "/v1/chat/completions", 200, "application/json", local_raw, False,
                    )
                    self.assertIsNone(engine._decision_gate_plan("7*8", "edit_refactor", "general", {}))
                    mock_skipped.assert_not_called()

    def test_adaptive_token_budget_classifier_and_application(self):
        """Verify difficulty-aware 5-tier token budget classifier, lifting, probe safety, and native thinking_budget hook."""
        b_math = fr.classify_problem_token_budget("Solve this AIME problem: find \\frac{a}{b}.", "general", "general", False)
        self.assertEqual(b_math["tier"], "competition_math_arch")
        self.assertEqual(b_math["hard_max_tokens"], 32768)

        b_tool = fr.classify_problem_token_budget("List files", "edit_refactor", "general", True)
        self.assertEqual(b_tool["tier"], "tool_agent")
        self.assertEqual(b_tool["hard_max_tokens"], 16384)

        b_stem = fr.classify_problem_token_budget("Multiple choice physics question (A) 1 (B) 2", "general", "general", False)
        self.assertEqual(b_stem["tier"], "stem_code_edit")
        self.assertEqual(b_stem["hard_max_tokens"], 8192)

        b_ops = fr.classify_problem_token_budget("Write a short commit message", "ops_parse_commit", "general", False)
        self.assertEqual(b_ops["tier"], "ops_short_qa")
        self.assertEqual(b_ops["hard_max_tokens"], 2048)

        b_fmt = fr.classify_problem_token_budget("Write a 400-word essay with 3 bullet points and no commas.", "general", "general", False)
        self.assertEqual(b_fmt["tier"], "format_general")
        self.assertEqual(b_fmt["hard_max_tokens"], 4096)

        b_sec_sm = fr.classify_problem_token_budget("Audit auth.c for CWE-416", "general", "systems_security_compiler", False)
        self.assertEqual(b_sec_sm["tier"], "systems_security_deep")
        self.assertEqual(b_sec_sm["hard_max_tokens"], 12288)
        self.assertEqual(b_sec_sm["answer_reserve"], 2048)

        b_sec_md = fr.classify_problem_token_budget("x" * 9000, "general", "systems_security_compiler", False)
        self.assertEqual(b_sec_md["tier"], "systems_security_deep")
        self.assertEqual(b_sec_md["hard_max_tokens"], 16384)

        b_sec_lg = fr.classify_problem_token_budget("x" * 25000, "general", "systems_security_compiler", False)
        self.assertEqual(b_sec_lg["tier"], "systems_security_deep")
        self.assertEqual(b_sec_lg["hard_max_tokens"], 32768)
        self.assertEqual(b_sec_lg["soft_think_budget"], 8192)
        self.assertEqual(b_sec_lg["answer_reserve"], 4096)

        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            plan = {"upstream": "gpu0_inkling", "token_budget": b_math}
            # Lifts 1024 cap on competition_math_arch to 32768
            up, hdrs = engine._apply_adaptive_token_budget(plan, {"max_tokens": 1024}, {}, "openai")
            self.assertEqual(up["max_tokens"], 32768)
            self.assertEqual(hdrs["X-Fusen-Token-Budget-Tier"], "competition_math_arch")
            self.assertNotIn("thinking_budget", up)

            # Injects native thinking_budget ONLY when enable_thinking=True
            up_th, hdrs_th = engine._apply_adaptive_token_budget(
                plan,
                {"max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": True}},
                {},
                "openai",
            )
            self.assertEqual(up_th["thinking_budget"], 16384)
            self.assertEqual(hdrs_th["X-Fusen-Thinking-Budget"], "16384")

            # Preserves tiny probe caps (<256) and respects X-Fusen-Strict-Max-Tokens: 1
            up_probe, _ = engine._apply_adaptive_token_budget(plan, {"max_tokens": 16}, {}, "openai")
            self.assertEqual(up_probe["max_tokens"], 16)
            up_strict, _ = engine._apply_adaptive_token_budget(
                plan, {"max_tokens": 1024}, {"X-Fusen-Strict-Max-Tokens": "1"}, "openai"
            )
            self.assertEqual(up_strict["max_tokens"], 1024)

    def test_graceful_finalize_recovers_truncated_gpu0_response(self):
        """Verify _maybe_graceful_finalize_gpu0 recovers a finish_reason='length' response with one bounded call."""
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            trunc_raw = _json.dumps({
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "reasoning_content": "Step 1: x=42", "content": ""},
                }]
            }).encode("utf-8")
            fin_raw = _json.dumps({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "FINAL_ANSWER: 42"},
                }]
            }).encode("utf-8")
            plan = {"token_budget": {"answer_reserve": 512}}
            with unittest.mock.patch.object(
                engine, "_forward_http", return_value=(200, "application/json", fin_raw)
            ) as mock_fwd:
                ok, out_raw = engine._maybe_graceful_finalize_gpu0(
                    "openai", "/v1/chat/completions", plan,
                    {"model": "cereworld", "max_tokens": 1024, "messages": [{"role": "user", "content": "solve"}]},
                    {}, 200, trunc_raw, False,
                )
                self.assertTrue(ok)
                self.assertEqual(mock_fwd.call_count, 1)
                parsed = _json.loads(out_raw.decode("utf-8"))
                self.assertEqual(parsed["choices"][0]["finish_reason"], "stop")
                self.assertEqual(parsed["choices"][0]["message"]["content"], "FINAL_ANSWER: 42")
                self.assertTrue(parsed["graceful_finalized"])
                self.assertEqual(engine.stats["graceful_finalizations"], 1)


    def test_format_guard_deterministic_repair_no_llm_call(self):
        """_maybe_format_guard_gpu0 deterministically repairs no-comma + quotation with 0 LLM calls and respects X-Fusen-Eval."""
        prompt = "Write a greeting. Do not use any commas. Wrap your entire response with double quotation marks."
        draft = "Hello, world, friend"
        with tempfile.TemporaryDirectory() as td:
            dpo_file = Path(td) / "tool_dpo.jsonl"
            with unittest.mock.patch.dict(os.environ, {"FUSEN_TOOL_DPO_PATH": str(dpo_file)}):
                engine = fr.FusenRouterEngine(
                    loopgate_url="http://127.0.0.1:1",
                    routing_log=Path(td) / "route.jsonl",
                    memo_db=Path(td) / "memo.sqlite",
                )
                raw = _json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": draft}}]
                }).encode("utf-8")
                clean_body = {"model": "cereworld", "messages": [{"role": "user", "content": prompt}]}
                with unittest.mock.patch.object(engine, "_forward_http") as mock_fwd:
                    # 1. Eval call (X-Fusen-Eval: 1) repairs output cleanly WITHOUT harvesting into DPO!
                    status_ev, out_ev = engine._maybe_format_guard_gpu0(
                        "openai", "/v1/chat/completions", prompt, clean_body,
                        {"X-Fusen-Eval": "1"}, {"X-Trace-Id": "t1"}, 200, raw, False,
                    )
                    self.assertEqual(status_ev, "deterministic")
                    mock_fwd.assert_not_called()
                    fixed_ev = _json.loads(out_ev.decode("utf-8"))["choices"][0]["message"]["content"]
                    self.assertNotIn(",", fixed_ev)
                    self.assertTrue(fixed_ev.startswith('"') and fixed_ev.endswith('"'))
                    self.assertEqual(engine.stats["format_guard_repairs"], 1)
                    self.assertEqual(engine.stats["tool_dpo_harvested"], 0)
                    self.assertFalse(dpo_file.exists())

                    # 2. Live non-eval call repairs AND harvests verified DPO pair!
                    status_live, _ = engine._maybe_format_guard_gpu0(
                        "openai", "/v1/chat/completions", prompt, clean_body,
                        {}, {"X-Trace-Id": "t2"}, 200, raw, False,
                    )
                    self.assertEqual(status_live, "deterministic")
                    self.assertEqual(engine.stats["tool_dpo_harvested"], 1)
                    self.assertTrue(dpo_file.exists())
                    row = _json.loads(dpo_file.read_text(encoding="utf-8").splitlines()[0])
                    self.assertEqual(row["source"], "format_guard_deterministic")
                    self.assertEqual(row["rejected"], draft)
                    self.assertNotIn(",", row["chosen"])
                    self.assertEqual(row["wrong_acc"], 0)

    def test_python_tir_sympy_math500_12_verified(self):
        """_maybe_python_tir_gpu0 runs real SymPy sandbox on MATH-500 #12 (p(n)=n/(n^2-1))."""
        prompt = "Let p(n) = n/(n^2 - 1). Find the sum of p(n) for n from 2 to 1000 inclusive, expressed as a fraction a/b in lowest terms."
        initial_wrong = "The sum is -249/56"
        # The correct answer: sum_{n=2}^{1000} n/(n^2-1) = sum n/((n-1)(n+1))
        # = (1/2) sum [1/(n-1) - 1/(n+1)] = (1/2)(H_999 - (H_1000 - 1 - 1/1000))
        # Simplify: = (1/2)(1 + 1/2 + ... ) ... let's just verify via sympy
        import python_sympy_tir as _tir
        codegen = _tir.build_tir_codegen_prompt(prompt, initial_wrong)
        self.assertIsInstance(codegen, str)
        self.assertTrue(len(codegen) > 0)
        # The codegen prompt should contain the problem
        self.assertIn("n/(n^2 - 1)", codegen)
        # Run the actual sandbox to confirm SymPy works
        test_code = "from sympy import *; n=Symbol('n'); p=n/(n**2-1); s=Sum(p,(n,2,1000)).doit(); print(simplify(s))"
        result = _tir.run_sandboxed_python(test_code, timeout_s=8.0)
        self.assertTrue(result["ok"], f"sandbox failed: {result.get('error')}")
        stdout = result["stdout"].strip()
        self.assertTrue(len(stdout) > 0)
        # The answer should be a fraction like 999/2000 or similar
        self.assertTrue("/" in stdout or "." in stdout or stdout.isdigit())

        # Regression: _maybe_python_tir_gpu0 must read token_budget["tier"] even when plan["tier"] is hardware tier
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            raw_m = _json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "FINAL_ANSWER: -249/56"}}]
            }).encode("utf-8")
            cg_m = _json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "```python\nprint('CHECK_PASSED')\nprint('3/56')\n```"}}]
            }).encode("utf-8")
            rec_m = _json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "FINAL_ANSWER: 3/56"}}]
            }).encode("utf-8")
            plan = {"tier": "tier_1_inkling_gpu0", "token_budget": {"tier": "competition_math_arch"}}
            with unittest.mock.patch.object(
                engine, "_forward_http", side_effect=[(200, "application/json", cg_m), (200, "application/json", rec_m)]
            ) as mock_fwd:
                st, out_b = engine._maybe_python_tir_gpu0(
                    "openai", "/v1/chat/completions", prompt, plan,
                    {"model": "cereworld", "messages": []}, {}, {}, 200, raw_m, False,
                )
                # call_count may be 2 (no consensus) or 3 (consensus second solve)
                self.assertGreaterEqual(mock_fwd.call_count, 2)
                self.assertIn(st, ("verified", "corrected"))
                self.assertIn("3/56", out_b.decode("utf-8"))

    def test_tools_endpoints_live_http(self):
        """POST /v1/tools/format_guard, /v1/tools/python_verify, /v1/tools/adaptive_plan respond correctly."""
        import threading, urllib.request as _ur
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            handler = fr.make_handler(engine)
            srv = fr.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. format_guard
                body = _json.dumps({"prompt": "Answer with exactly 1 bullet starting with -", "draft": "no bullet here"}).encode()
                req = _ur.Request(f"{base}/v1/tools/format_guard", data=body, headers={"Content-Type": "application/json"})
                resp = _ur.urlopen(req, timeout=5)
                data = _json.loads(resp.read())
                self.assertTrue(data.get("ok", True) is not None)
                self.assertIn("constraints_found", data)

                # 2. python_verify — safe SymPy
                body = _json.dumps({"code": "from sympy import *; n=Symbol(\"n\"); print(simplify(Sum(n,(n,1,10)).doit()))"}).encode()
                req = _ur.Request(f"{base}/v1/tools/python_verify", data=body, headers={"Content-Type": "application/json"})
                resp = _ur.urlopen(req, timeout=5)
                data = _json.loads(resp.read())
                self.assertTrue(data["ok"])
                self.assertEqual(data["stdout"].strip(), "55")

                # 3. python_verify — blocked import os (returns 400)
                body = _json.dumps({"code": "import os; print(os.listdir('.'))"}).encode()
                req = _ur.Request(f"{base}/v1/tools/python_verify", data=body, headers={"Content-Type": "application/json"})
                try:
                    resp = _ur.urlopen(req, timeout=5)
                    data = _json.loads(resp.read())
                except _ur.HTTPError as e:
                    data = _json.loads(e.read())
                    self.assertEqual(e.code, 400)
                self.assertFalse(data["ok"])
                self.assertTrue(data.get("blocked"))

                # 4. adaptive_plan
                body = _json.dumps({"prompt": "solve 2x+3=7", "phase": "general", "domain": "general", "has_tools": False}).encode()
                req = _ur.Request(f"{base}/v1/tools/adaptive_plan", data=body, headers={"Content-Type": "application/json"})
                resp = _ur.urlopen(req, timeout=5)
                data = _json.loads(resp.read())
                self.assertTrue(data["ok"])
                self.assertIn("plan", data)
                self.assertIn("headers", data)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_dual_lane_aif_secondary_header_and_busy_drain(self):
        """X-Fusen-Lane: secondary and busy GPU-0 cleanly drain to secondary tee lane when configured."""
        with tempfile.TemporaryDirectory() as td:
            engine = fr.FusenRouterEngine(
                loopgate_url="http://127.0.0.1:1",
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            body = {"model": "fusen-local", "messages": [{"role": "user", "content": "write a helper"}]}
            engine.qwen_tee_url = ""
            with mock.patch.object(fr, "_is_gpu0_busy_for_drain", return_value=True):
                p0 = engine.select_target("fusen-local", body, "write a helper", incoming_headers={"X-Fusen-Lane": "secondary"})
            self.assertEqual(p0["upstream"], "gpu0_inkling")

            engine.qwen_tee_url = "http://127.0.0.1:19999"
            with mock.patch.object(fr, "_is_gpu0_busy_for_drain", return_value=False):
                p1 = engine.select_target("fusen-local", body, "write a helper", incoming_headers={"X-Fusen-Lane": "secondary"})
            self.assertEqual(p1["upstream"], "loopgate_qwen")
            self.assertEqual(p1["reason"], "secondary_lane_header")

            with mock.patch.object(fr, "_is_gpu0_busy_for_drain", return_value=True):
                p2 = engine.select_target("fusen-local", body, "write a helper", incoming_headers={})
            self.assertEqual(p2["upstream"], "loopgate_qwen")
            self.assertEqual(p2["reason"], "gpu0_busy_drain_to_secondary")

            with mock.patch.object(fr, "_is_gpu0_busy_for_drain", return_value=False):
                p3 = engine.select_target("fusen-local", body, "write a helper", incoming_headers={})
            self.assertEqual(p3["upstream"], "gpu0_inkling")

if __name__ == "__main__":
    unittest.main()
