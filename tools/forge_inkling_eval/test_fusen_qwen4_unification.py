"""Comprehensive unit & loopback HTTP tests for Wave 8C Qwen4 fleet unification in `fusen_router.py`."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest import mock
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_router as fr  # noqa: E402

ET = ZoneInfo("America/New_York")


class _RecordingStreamWriter:
    """Minimal stream_writer compatible with `FusenRouterEngine._forward_http_stream`."""

    def __init__(self) -> None:
        self.headers_sent = False
        self.status: int | None = None
        self.content_type: str | None = None
        self.headers: dict[str, str] = {}
        self.chunks: list[bytes] = []
        self.finished = False

    def send_headers(
        self,
        status: int,
        content_type: str,
        extra_headers: dict[str, str],
        *,
        chunked: bool = True,
    ) -> None:
        assert not self.headers_sent, "headers must only be committed once"
        self.headers_sent = True
        self.status = status
        self.content_type = content_type
        self.headers = dict(extra_headers)
        self.chunked = chunked

    def write_chunk(self, chunk: bytes) -> None:
        self.chunks.append(chunk)

    def finish(self) -> None:
        self.finished = True


class _CaptureHandler(BaseHTTPRequestHandler):
    records: list[dict[str, Any]] = []
    mode: str = "json_200"

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/stopped":
            raw = json.dumps({"state": "stopped", "model": "Inkling-2-Mini"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        raw = json.dumps({"object": "list", "data": [{"id": "Qwen4-35B-A3B"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        self.__class__.records.append({"path": self.path, "headers": hdrs, "body": body})

        mode = self.__class__.mode
        if mode == "401":
            raw = json.dumps({"error": {"type": "authentication_error", "message": "401 unauthorized"}}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if mode == "sse_200":
            sse = (
                'data: {"id":"chatcmpl_q4","object":"chat.completion.chunk","model":"Qwen3.8-Flash-Next",'
                '"choices":[{"index":0,"delta":{"role":"assistant","content":"OK_FROM_GPU1_TEE"},"finish_reason":null}]}\n\n'
                'data: {"id":"chatcmpl_q4","object":"chat.completion.chunk","model":"Qwen3.8-Flash-Next",'
                '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            return

        raw = json.dumps(
            {
                "id": "chatcmpl_fake",
                "object": "chat.completion",
                "model": body.get("model", ""),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ok:{body.get('model')}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _make_server(mode: str = "json_200") -> tuple[HTTPServer, type[_CaptureHandler], int]:
    cls = type(f"CaptureHandler_{mode}_{id(object())}", (_CaptureHandler,), {"records": [], "mode": mode})
    srv = HTTPServer(("127.0.0.1", 0), cls)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, cls, port


class FusenQwen4UnificationTests(unittest.TestCase):
    def _engine(self, td: str, **kwargs: Any) -> fr.FusenRouterEngine:
        return fr.FusenRouterEngine(
            routing_log=Path(td) / "route.jsonl",
            memo_db=Path(td) / "memo.sqlite",
            start_poller=False,
            **kwargs,
        )

    def test_resolve_qwen_tee_model_defaults_to_cereworld_35b_and_probes_models(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            # (a) no /v1/models endpoint -> default
            eng.qwen_tee_url = "http://127.0.0.1:1"
            eng._qwen_tee_model_cache = None
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CERE_GPU1_MODEL", None)
                self.assertEqual(eng._resolve_qwen_tee_model(), "cereworld-35b")
            # (b) /v1/models returns a distinct served id -> probed value wins over fallback
            class _ModelsHandler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args): pass
                def do_GET(self):
                    raw = json.dumps({"object": "list", "data": [{"id": "cereworld-35b-probed"}]}).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
            srv = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                eng.qwen_tee_url = f"http://127.0.0.1:{port}"
                eng._qwen_tee_model_cache = None
                self.assertEqual(eng._resolve_qwen_tee_model(), "cereworld-35b-probed")
            finally:
                srv.shutdown(); srv.server_close()
            # (c) env override
            eng._qwen_tee_model_cache = None
            with mock.patch.dict(os.environ, {"CERE_GPU1_MODEL": "env-model-1"}):
                self.assertEqual(eng._resolve_qwen_tee_model(), "env-model-1")

    def test_defaults_unified_to_qwen4(self) -> None:
        self.assertEqual(fr.DEFAULT_GPU0_URL, "http://127.0.0.1:18309")
        self.assertEqual(fr.DEFAULT_MEGAPC_VLLM_MODEL, "Qwen4-35B-A3B")
        self.assertEqual(fr.DEFAULT_GEMINI_FLASH_MODEL, "gemini-3.8-flash")
        self.assertEqual(fr.DEFAULT_GEMINI_PRO_MODEL, "gemini-3.1-pro-preview")

    def test_loop_gear_stripped_by_default_and_enabled_on_opt_in(self) -> None:
        # 1. Helper-level default (FUSEN_CERE_LOOP_GEAR_ENABLED unset / 0)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FUSEN_CERE_LOOP_GEAR_ENABLED", None)
            self.assertFalse(fr.cere_loop_gear_enabled())
            filtered = fr.filter_qwen_tee_headers(
                {
                    "Authorization": "Bearer secret",
                    "X-Api-Key": "k",
                    "X-Cere-Loop-Gear": "3",
                    "X-Cere-Diag-Code": "7",
                    "X-Custom": "keep",
                }
            )
            self.assertNotIn("Authorization", filtered)
            self.assertNotIn("X-Api-Key", filtered)
            self.assertNotIn("X-Cere-Loop-Gear", filtered)
            self.assertNotIn("X-Cere-Diag-Code", filtered)
            self.assertEqual(filtered.get("X-Custom"), "keep")

        # 2. Helper-level opt-in (=1)
        with mock.patch.dict(os.environ, {"FUSEN_CERE_LOOP_GEAR_ENABLED": "1"}):
            self.assertTrue(fr.cere_loop_gear_enabled())
            filtered_on = fr.filter_qwen_tee_headers(
                {"Authorization": "Bearer secret", "X-Cere-Loop-Gear": "2", "X-Cere-Diag-Code": "5"}
            )
            self.assertEqual(filtered_on.get("X-Cere-Loop-Gear"), "2")
            self.assertEqual(filtered_on.get("X-Cere-Diag-Code"), "5")

        # 3. End-to-end HTTP dispatch to fake GPU-1 tee server
        tee_srv, tee_cls, tee_port = _make_server("json_200")
        try:
            with tempfile.TemporaryDirectory() as td:
                eng = self._engine(td, loopgate_url="http://127.0.0.1:1")
                eng.qwen_tee_url = f"http://127.0.0.1:{tee_port}"
                eng.select_target = lambda *a, **k: {
                    "mode": "auto",
                    "tier": "tier_2_qwen_local",
                    "phase": "edit_refactor",
                    "domain": "general",
                    "allow_cloud": True,
                    "upstream": "loopgate_qwen",
                    "upstream_model": "claude-qwen",
                    "fallback_model": "claude-sonnet-5-5",
                }

                # Default = 0 -> X-Cere-Loop-Gear MUST NOT be sent to tee
                with mock.patch.dict(os.environ, {"FUSEN_CERE_LOOP_GEAR_ENABLED": "0"}):
                    code, _ct, _raw, hdrs = eng._execute_inference(
                        "openai",
                        {
                            "model": "fusen",
                            "messages": [{"role": "user", "content": "Refactor loop in main.py"}],
                        },
                        {"x-cere-loop-gear": "3", "x-cere-diag-code": "9"},
                    )
                    self.assertEqual(code, 200)
                    self.assertNotIn("X-Fusen-Loop-Gear", hdrs)
                    self.assertEqual(len(tee_cls.records), 1)
                    self.assertNotIn("x-cere-loop-gear", tee_cls.records[-1]["headers"])
                    self.assertNotIn("x-cere-diag-code", tee_cls.records[-1]["headers"])

                # Opt-in = 1 -> X-Cere-Loop-Gear IS injected and echoed in X-Fusen-Loop-Gear
                with mock.patch.dict(os.environ, {"FUSEN_CERE_LOOP_GEAR_ENABLED": "1"}):
                    code2, _ct2, _raw2, hdrs2 = eng._execute_inference(
                        "openai",
                        {
                            "model": "fusen",
                            "messages": [{"role": "user", "content": "Fix race condition in scheduler.py"}],
                        },
                        {"x-cere-loop-gear": "2"},
                    )
                    self.assertEqual(code2, 200)
                    self.assertIn("X-Fusen-Loop-Gear", hdrs2)
                    self.assertEqual(tee_cls.records[-1]["headers"].get("x-cere-loop-gear"), "2")
        finally:
            tee_srv.shutdown()
            tee_srv.server_close()

    def test_reasoning_effort_and_store_stripping(self) -> None:
        # 1. Medium reasoning_effort + store=False stripped cleanly without forcing enable_thinking=False
        orig_med = {
            "model": "fusen",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "medium",
            "store": False,
        }
        san_med = fr.sanitize_qwen4_payload(orig_med, target_model="Qwen4-35B-A3B")
        self.assertEqual(san_med["model"], "Qwen4-35B-A3B")
        self.assertNotIn("reasoning_effort", san_med)
        self.assertNotIn("store", san_med)
        self.assertNotIn("chat_template_kwargs", san_med)
        # Caller dict is not mutated
        self.assertEqual(orig_med["reasoning_effort"], "medium")
        self.assertIs(orig_med["store"], False)

        # 2. reasoning_effort="none" / "off" / "minimal" -> chat_template_kwargs.enable_thinking=False
        for effort in ("none", "off", "minimal", "NONE"):
            san = fr.sanitize_qwen4_payload(
                {"model": "fusen", "messages": [], "reasoning_effort": effort, "store": True},
                target_model="Qwen3.8-Flash-Next",
            )
            self.assertNotIn("reasoning_effort", san)
            self.assertNotIn("store", san)
            self.assertEqual(san["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(san["model"], "Qwen3.8-Flash-Next")

        # 3. End-to-end GPU-0 dispatch strips reasoning_effort & store before wire send
        gpu0_srv, gpu0_cls, gpu0_port = _make_server("json_200")
        try:
            with tempfile.TemporaryDirectory() as td:
                eng = self._engine(td, gpu0_url=f"http://127.0.0.1:{gpu0_port}", gpu0_token="tok")
                code, _ct, _raw, hdrs = eng._execute_inference(
                    "openai",
                    {
                        "model": "fusen-fast",
                        "messages": [{"role": "user", "content": "Say hi"}],
                        "reasoning_effort": "none",
                        "store": False,
                    },
                    {},
                )
                self.assertEqual(code, 200)
                self.assertEqual(hdrs.get("X-Fusen-Target-Model"), "Qwen4-35B-A3B")
                sent = gpu0_cls.records[-1]["body"]
                self.assertEqual(sent["model"], "Qwen4-35B-A3B")
                self.assertNotIn("reasoning_effort", sent)
                self.assertNotIn("store", sent)
                self.assertEqual(sent.get("chat_template_kwargs"), {"enable_thinking": False})
        finally:
            gpu0_srv.shutdown()
            gpu0_srv.server_close()

    def test_401_fast_failover_to_gpu1_qwen4_tee_before_headers_committed(self) -> None:
        lg_srv, lg_cls, lg_port = _make_server("401")
        tee_srv, tee_cls, tee_port = _make_server("sse_200")
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"FUSEN_PREFER_NEON_ESCALATION": "0", "FUSEN_CERE_LOOP_GEAR_ENABLED": "0"}
            ), mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
                eng = self._engine(td, loopgate_url=f"http://127.0.0.1:{lg_port}", gpu0_url=f"http://127.0.0.1:{lg_port}")
                eng.qwen_tee_url = f"http://127.0.0.1:{tee_port}"

                # Streaming Tier-3 turn hitting 401 on Loopgate must fail over to GPU-1 tee BEFORE committing headers
                writer = _RecordingStreamWriter()
                body = {
                    "model": "fusen",
                    "stream": True,
                    "reasoning_effort": "medium",
                    "store": False,
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": f"tool_{i}",
                                "description": f"Tool {i}",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                        for i in range(6)
                    ],
                    "messages": [
                        {
                            "role": "user",
                            "content": "Design distributed consensus architecture and compare Raft vs Paxos in detail.",
                        }
                    ],
                }
                code, ctype, _raw, hdrs = eng.handle_inference("openai", body, {"x-cere-loop-gear": "3"}, stream_writer=writer)
                self.assertEqual(code, 200)
                self.assertEqual(ctype, "text/event-stream")
                self.assertTrue(writer.headers_sent)
                self.assertEqual(writer.status, 200)
                self.assertEqual(writer.headers.get("X-Fusen-Qwen-Path"), "loopgate-tee")
                self.assertEqual(writer.headers.get("X-Fusen-Target-Model"), "claude-qwen")
                self.assertEqual(hdrs.get("X-Fusen-Streamed"), "1")
                self.assertIn(b"OK_FROM_GPU1_TEE", b"".join(writer.chunks))
                self.assertEqual(eng.stats["fast_failover_429_529"], 1)
                self.assertEqual(eng.stats["errors"], 0)

                # Confirm Loopgate got the initial Tier-3 attempt and returned 401, then GPU-1 tee served cleanly
                self.assertGreaterEqual(len(lg_cls.records), 1)
                self.assertEqual(len(tee_cls.records), 1)
                tee_rec = tee_cls.records[0]
                self.assertEqual(tee_rec["body"]["model"], "Qwen4-35B-A3B")
                self.assertNotIn("reasoning_effort", tee_rec["body"])
                self.assertNotIn("store", tee_rec["body"])
                self.assertNotIn("x-cere-loop-gear", tee_rec["headers"])
        finally:
            lg_srv.shutdown()
            lg_srv.server_close()
            tee_srv.shutdown()
            tee_srv.server_close()

    def test_live_gemini_model_mapping_preserves_client_aliases(self) -> None:
        self.assertEqual(fr.resolve_gemini_upstream_model("gemini-2.5-flash"), "gemini-3.8-flash")
        self.assertEqual(fr.resolve_gemini_upstream_model("claude-gemini-flash"), "gemini-3.8-flash")
        self.assertEqual(fr.resolve_gemini_upstream_model("gemini-flash"), "gemini-3.8-flash")
        self.assertEqual(fr.resolve_gemini_upstream_model("gemini-2.5-pro"), "gemini-3.1-pro-preview")
        self.assertEqual(fr.resolve_gemini_upstream_model("claude-gemini-pro"), "gemini-3.1-pro-preview")
        self.assertEqual(fr.resolve_gemini_upstream_model("gemini-pro"), "gemini-3.1-pro-preview")

        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value="k"):
            eng = self._engine(td)
            for alias, expected in [
                ("gemini-2.5-flash", "gemini-3.8-flash"),
                ("claude-gemini-flash", "gemini-3.8-flash"),
                ("gemini-3.8-flash", "gemini-3.8-flash"),
                ("gemini-2.5-pro", "gemini-3.1-pro-preview"),
                ("claude-gemini-pro", "gemini-3.1-pro-preview"),
                ("gemini-3.1-pro-preview", "gemini-3.1-pro-preview"),
            ]:
                plan = eng.select_target(alias, {"messages": [{"role": "user", "content": "hi"}]}, "hi")
                self.assertEqual(plan["upstream"], "google_gemini", alias)
                self.assertEqual(plan["upstream_model"], expected, alias)

            # Tier 2.5 long-context lane maps to live gemini-3.8-flash
            long_plan = eng.select_target(
                "fusen",
                {"messages": [{"role": "user", "content": "a" * 130_000}]},
                "summarize huge repo",
            )
            self.assertEqual(long_plan["tier"], "tier_2_5_gemini_flash_longctx")
            self.assertEqual(long_plan["upstream_model"], "gemini-3.8-flash")

    def test_evo_blackout_guard_et_window_est_and_edt(self) -> None:
        # Winter EST (UTC-5): 2026-12-08
        for hh, mm, expected in [
            (3, 49, False),
            (3, 50, True),
            (4, 0, True),
            (6, 30, True),
            (7, 4, True),
            (7, 5, False),
            (2, 33, False),
        ]:
            dt_est = datetime(2026, 12, 8, hh, mm, 0, tzinfo=ET)
            in_b, meta = fr.is_evo_blackout_et(dt_est)
            self.assertEqual(in_b, expected, f"EST {hh:02d}:{mm:02d} -> {meta}")

        # Summer EDT (UTC-4): 2026-07-15 (proves America/New_York DST awareness!)
        for hh, mm, expected in [
            (3, 49, False),
            (3, 50, True),
            (5, 15, True),
            (7, 4, True),
            (7, 5, False),
        ]:
            dt_edt = datetime(2026, 7, 15, hh, mm, 0, tzinfo=ET)
            in_b, meta = fr.is_evo_blackout_et(dt_edt)
            self.assertEqual(in_b, expected, f"EDT {hh:02d}:{mm:02d} -> {meta}")

        # Naive UTC datetime inside EST blackout (09:00Z == 04:00 AM EST)
        in_b_utc, _ = fr.is_evo_blackout_et(datetime(2026, 12, 8, 9, 0, 0, tzinfo=timezone.utc))
        self.assertTrue(in_b_utc)

        # Verify _dispatch_evo, probe_fleet_status, wave6_status, and _execute_inference NEVER touch Evo in blackout
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)

            # 1. _dispatch_evo raises _EvoBlackoutError before any HTTP call
            with mock.patch.object(eng, "_call_openai_compatible_and_adapt") as m_call:
                with self.assertRaises(fr._EvoBlackoutError):
                    eng._dispatch_evo(
                        "openai",
                        {"messages": [{"role": "user", "content": "hi"}]},
                        "fusen-local",
                        "tr-evo",
                        "tier_2_cere_evo",
                        False,
                        now=datetime(2026, 12, 8, 4, 30, 0, tzinfo=ET),
                    )
                m_call.assert_not_called()

            # 2. probe_fleet_status skips evo_vulkan_tunnel without any urllib call to :18351
            probed_urls: list[str] = []

            def fake_urlopen(req: Any, timeout: float = 2.0) -> Any:
                probed_urls.append(req.full_url)
                raise OSError("blocked in test")

            with mock.patch.object(
                fr,
                "is_evo_blackout_et",
                return_value=(True, {"in_blackout": True, "now_et": "2026-12-08 04:15:00 EST", "window_et": "03:50-07:05 America/New_York"}),
            ), mock.patch.object(fr.urllib.request, "urlopen", side_effect=fake_urlopen):
                fleet = eng.probe_fleet_status()
                self.assertTrue(fleet["nodes"]["evo_vulkan_tunnel"]["skipped"])
                self.assertEqual(fleet["nodes"]["evo_vulkan_tunnel"]["reason"], "evo_blackout_window_0350_0705_et")
                self.assertFalse(any("18351" in u for u in probed_urls), f"Evo was probed during blackout: {probed_urls}")

                w6 = eng.wave6_status()
                self.assertFalse(w6["evo_offpeak"]["allowed"])
                self.assertTrue(w6["evo_offpeak"]["in_blackout"])

            # 3. _execute_inference reroutes evo_vllm away from Evo during blackout
            eng.select_target = lambda *a, **k: {
                "mode": "local",
                "tier": "tier_2_cere_evo",
                "phase": "edit_refactor",
                "domain": "general",
                "allow_cloud": False,
                "upstream": "evo_vllm",
                "upstream_model": "Qwen4-35B-A3B",
            }
            with mock.patch.object(
                fr,
                "is_evo_blackout_et",
                return_value=(True, {"in_blackout": True, "now_et": "2026-12-08 05:00:00 EST", "window_et": "03:50-07:05 America/New_York"}),
            ), mock.patch.object(eng, "_dispatch_evo") as m_evo, mock.patch.object(
                eng,
                "_dispatch_gpu0_inkling",
                return_value=(200, "application/json", json.dumps({"choices": [{"message": {"content": "rerouted"}}]}).encode(), False),
            ) as m_gpu0:
                code, _ct, _raw, hdrs = eng._execute_inference(
                    "openai",
                    {"model": "fusen-local", "messages": [{"role": "user", "content": "hi"}]},
                    {},
                )
                self.assertEqual(code, 200)
                m_evo.assert_not_called()
                m_gpu0.assert_called_once()
                self.assertEqual(hdrs.get("X-Fusen-Target-Model"), "Qwen4-35B-A3B")
                self.assertGreaterEqual(eng.stats.get("failover_reasons", {}).get("evo_blackout_0350_0705_et", 0), 1)

    def test_gpu0_stopped_or_unhealthy_fast_skip_zero_wasted_retries(self) -> None:
        # 1. FleetLoadBalancer marks state="stopped" as unhealthy
        srv, _cls, port = _make_server("json_200")
        try:
            lb = fr.FleetLoadBalancer(nodes={"gpu0_inkling": (f"http://127.0.0.1:{port}/stopped", {})})
            snap = lb.poll_once()
            self.assertFalse(snap["gpu0_inkling"]["healthy"])
            self.assertEqual(snap["gpu0_inkling"]["error"], "state=stopped")
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. select_target fast-skips unhealthy gpu0_inkling without trying it
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.load_balancer.set_node_health("gpu0_inkling", False)

            p_local = eng.select_target("fusen-local", {"messages": [{"role": "user", "content": "hi"}]}, "hi")
            self.assertEqual(p_local["upstream"], "megapc_5090_vllm")
            self.assertEqual(p_local["upstream_model"], "Qwen4-35B-A3B")

            p_fast = eng.select_target("fusen-fast", {"messages": [{"role": "user", "content": "hi"}]}, "hi")
            self.assertEqual(p_fast["upstream"], "loopgate_qwen")
            self.assertEqual(p_fast["upstream_model"], "claude-qwen")
            self.assertEqual(p_fast.get("reason"), "gpu0_unhealthy_fast_skip")


if __name__ == "__main__":
    unittest.main()
