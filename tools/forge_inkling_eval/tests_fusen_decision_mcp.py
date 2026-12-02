#!/usr/bin/env python3
"""
Unit + live integration tests for:
  1. `fusen-decision` / `claude-fusen-decision` (1-token RLCD-calibrated GPU 0 decision engine)
  2. Batched decide (#54), prefix KV cache (#55), safety_check (#56), triage (#57),
     near-miss memo verification (#59), rank_files (#60), cascade gate (#51), post-critic (#52)
  3. Multimodal Audio (`/v1/audio/transcriptions` + `/v1/audio/speech`) & Vision image-passthrough
  4. FleetLoadBalancer (#61, #62, #63, #68, #70), adaptive max_tokens (#80), Tier 2.5 Gemini Flash (#88),
     and Singleflight deduplication (#90)
  5. `axon-fusen` local stdio MCP server (`fusen_mcp_server.py`, 6 tools) for Antigravity CLI (AGY)
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_mcp_server as mcp  # noqa: E402
import fusen_router as fr  # noqa: E402
import warm_weightlab_daemon as wwd  # noqa: E402


def _http_post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.status), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _http_post_raw(url: str, data: bytes, headers: dict[str, str], timeout: float = 30.0) -> tuple[int, str, bytes, dict[str, str]]:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            rh = {k.lower(): v for k, v in r.headers.items()}
            return int(r.status), r.headers.get("Content-Type", ""), r.read(), rh
    except urllib.error.HTTPError as exc:
        rh = {k.lower(): v for k, v in exc.headers.items()}
        return int(exc.code), exc.headers.get("Content-Type", ""), exc.read(), rh


def _http_get_json(url: str, timeout: float = 15.0) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return int(r.status), json.loads(r.read().decode("utf-8"))


def _start_ephemeral_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str, threading.Thread]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}", th


class TestFusenDecisionAndMCP(unittest.TestCase):
    def test_parse_fusen_decision_modes(self) -> None:
        self.assertEqual(fr.parse_fusen_mode("fusen-decision"), "decision")
        self.assertEqual(fr.parse_fusen_mode("claude-fusen-decision"), "decision")
        model_ids = {m["id"] for m in fr.FUSEN_MODELS}
        self.assertIn("fusen-decision", model_ids)
        self.assertIn("claude-fusen-decision", model_ids)

    def test_live_fusen_decision_bool_choice_score(self) -> None:
        code, pos = _http_post_json(
            "http://127.0.0.1:18496/v1/fusen/decide",
            {
                "kind": "bool",
                "context": "def double(x: int) -> int: return x * 2\nassert double(4) == 8",
                "question": "Will this implementation pass the assertion cleanly?",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(pos["tokens_generated"], 1)
        self.assertTrue(pos["rlcd_calibrated"])
        self.assertTrue(pos["decision"])
        self.assertGreater(pos["raw_logit_margin"], 0.0)

        code2, neg = _http_post_json(
            "http://127.0.0.1:18496/v1/fusen/decide",
            {
                "kind": "bool",
                "context": "Rust code uses unsafe transmute without alignment check on untrusted network bytes.",
                "question": "Is this safe to deploy to production without review?",
            },
        )
        self.assertEqual(code2, 200)
        self.assertFalse(neg["decision"])
        self.assertLess(neg["raw_logit_margin"], 0.0)

        code3, ch = _http_post_json(
            "http://127.0.0.1:18496/v1/fusen/decide",
            {
                "kind": "choice",
                "context": "Task: format a 5-line JSON snippet.",
                "question": "Choose the fastest local tier.",
                "options": ["inkling-gpu0", "qwen38-local", "claude-opus"],
            },
        )
        self.assertEqual(code3, 200)
        self.assertIn(ch["selected"], {"inkling-gpu0", "qwen38-local", "claude-opus"})
        self.assertAlmostEqual(sum(ch["probs"].values()), 1.0, places=3)

        code4, sc = _http_post_json(
            "http://127.0.0.1:18496/v1/fusen/decide",
            {
                "kind": "score",
                "context": "Clean O(N) fix, passes 42/42 unit tests with zero warnings.",
                "question": "Rate patch readiness from 0 to 9.",
            },
        )
        self.assertEqual(code4, 200)
        self.assertEqual(sc["scale_max"], 9)
        self.assertGreaterEqual(sc["expected_score"], 0.0)
        self.assertLessEqual(sc["expected_score"], 9.0)

    def test_live_loopgate_claude_fusen_decision(self) -> None:
        code, resp = _http_post_json(
            "http://127.0.0.1:3456/v1/messages",
            {
                "model": "claude-fusen-decision",
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "kind": "bool",
                                "context": "SQL query concatenates raw user input directly into WHERE clause.",
                                "question": "Is this immune to SQL injection?",
                            }
                        ),
                    }
                ],
            },
            headers={"anthropic-version": "2023-06-01", "x-api-key": "fusen-test"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(resp["usage"]["output_tokens"], 1)
        self.assertFalse(resp["fusen_decision"]["decision"])

    def test_live_fleet_status_endpoint(self) -> None:
        code, fleet = _http_get_json("http://127.0.0.1:18496/v1/fusen/fleet")
        self.assertEqual(code, 200)
        self.assertEqual(fleet["schema"], "fusen.fleet.status/1")
        self.assertTrue(fleet["nodes"]["gpu0_warm_weightlab_decision"]["ok"])
        self.assertTrue(fleet["nodes"]["gpu0_inkling_dev"]["ok"])
        self.assertTrue(fleet["nodes"]["gpu1_cere_t4"]["ok"])

    def test_mcp_stdio_roundtrip(self) -> None:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "fusen_decide",
                    "arguments": {
                        "kind": "bool",
                        "context": "assert 2 + 2 == 4",
                        "question": "Is this assertion true?",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "fusen_fleet_status", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "fusen_trace_waterfall", "arguments": {"limit": 5}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "fusen_complete",
                    "arguments": {"model": "fusen-local", "prompt": "Calculate exact rational (355/113) + (1/1000)"},
                },
            },
        ]
        stdin_blob = "\n".join(json.dumps(r) for r in reqs) + "\n"
        proc = subprocess.run(
            ["/usr/bin/python3", str(HERE / "fusen_mcp_server.py")],
            input=stdin_blob,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        by_id = {m["id"]: m for m in lines}
        self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "axon-fusen")
        tool_names = {t["name"] for t in by_id[2]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "fusen_complete",
                "fusen_decide",
                "fusen_decide_batch",
                "fusen_rank_files",
                "fusen_fleet_status",
                "fusen_trace_waterfall",
            },
        )
        self.assertEqual(len(by_id[2]["result"]["tools"]), 6)

        dec_payload = json.loads(by_id[3]["result"]["content"][0]["text"])
        self.assertTrue(dec_payload["decision"])
        self.assertEqual(dec_payload["tokens_generated"], 1)

        fleet_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
        self.assertTrue(fleet_payload["nodes"]["gpu0_warm_weightlab_decision"]["ok"])

        wf_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
        self.assertTrue(wf_payload["ok"])
        self.assertGreater(wf_payload["span_count"], 0)

        comp_payload = json.loads(by_id[6]["result"]["content"][0]["text"])
        self.assertTrue(comp_payload["ok"])
        self.assertIn("tier_0", str(comp_payload["selected_tier"]))


class TestFusenRouterMultimodalAndWeaponizedDecision(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.mock_servers: list[ThreadingHTTPServer] = []

    def tearDown(self) -> None:
        for srv in self.mock_servers:
            srv.shutdown()
            srv.server_close()
        self._tmpdir.cleanup()

    def _make_engine(self, **kwargs: Any) -> fr.FusenRouterEngine:
        return fr.FusenRouterEngine(
            routing_log=self.tmp / "routing.jsonl",
            memo_db=self.tmp / "memo.sqlite",
            **kwargs,
        )

    def test_image_block_conversion_and_vision_routing(self) -> None:
        anthropic_body = {
            "model": "fusen-local",
            "system": "You are a vision assistant.",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgo=",
                            },
                        },
                        {"type": "text", "text": "What is shown in this screenshot?"},
                    ],
                }
            ],
        }
        self.assertTrue(fr._has_image_blocks(anthropic_body))
        oai_msgs = fr._anthropic_to_openai_messages(anthropic_body)
        self.assertEqual(oai_msgs[0]["role"], "system")
        user_content = oai_msgs[1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[0]["type"], "image_url")
        self.assertEqual(user_content[0]["image_url"]["url"], "data:image/png;base64,iVBORw0KGgo=")
        self.assertEqual(user_content[1], {"type": "text", "text": "What is shown in this screenshot?"})

        # OpenAI image_url detection too
        oai_body = {
            "model": "fusen-fast",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "text", "text": "Describe"},
                    ],
                }
            ],
        }
        self.assertTrue(fr._has_image_blocks(oai_body))

        eng = self._make_engine()
        plan_local = eng.select_target("fusen-local", anthropic_body, "What is shown in this screenshot?")
        self.assertEqual(plan_local["upstream"], "megapc_5090_vision")
        self.assertEqual(plan_local["tier"], "tier_2_megapc_5090_vision")
        self.assertFalse(plan_local["allow_cloud"])

        plan_fast = eng.select_target("fusen-fast", oai_body, "Describe")
        self.assertEqual(plan_fast["upstream"], "megapc_5090_vision")
        self.assertTrue(plan_fast["allow_cloud"])

        plan_auto = eng.select_target("fusen", anthropic_body, "What is shown?")
        self.assertEqual(plan_auto["tier"], "tier_3_frontier_vision")
        self.assertEqual(plan_auto["upstream_model"], "claude-sonnet-5-5")

        plan_max = eng.select_target("fusen-max", anthropic_body, "What is shown?")
        self.assertEqual(plan_max["tier"], "tier_3_frontier_vision")
        self.assertEqual(plan_max["upstream_model"], "claude-opus-5-5")

    def test_audio_transcriptions_and_speech_endpoints(self) -> None:
        received: dict[str, Any] = {}

        class MockAudioBackend(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                if self.path == "/v1/audio/transcriptions":
                    received["stt_ctype"] = self.headers.get("Content-Type", "")
                    received["stt_len"] = len(raw)
                    out = json.dumps({"text": "hello from mock whisper"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                elif self.path == "/v1/audio/speech":
                    received["tts_body"] = json.loads(raw.decode("utf-8"))
                    audio_bytes = b"ID3-MOCK-MP3-BYTES"
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Content-Length", str(len(audio_bytes)))
                    self.end_headers()
                    self.wfile.write(audio_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

        audio_srv, audio_url, _ = _start_ephemeral_server(MockAudioBackend)
        self.mock_servers.append(audio_srv)

        eng = self._make_engine()
        eng.whisper_url = f"{audio_url}/v1/audio/transcriptions"
        eng.tts_url = f"{audio_url}/v1/audio/speech"

        router_srv, router_url, _ = _start_ephemeral_server(fr.make_handler(eng))
        self.mock_servers.append(router_srv)

        # 1. JSON audio_base64 transcription
        code, resp = _http_post_json(
            f"{router_url}/v1/audio/transcriptions",
            {
                "audio_base64": base64.b64encode(b"RIFF....WAVE").decode("ascii"),
                "filename": "clip.wav",
                "language": "en",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(resp["text"], "hello from mock whisper")
        self.assertIn("multipart/form-data", received["stt_ctype"])

        # 2. Multipart/form-data transcription (OpenAI Whisper standard)
        mp_ctype, mp_body = fr._build_multipart_audio(b"RIFF....WAVE", "voice.wav", {"model": "whisper-1", "language": "en"})
        code2, _ct2, raw2, hdrs2 = _http_post_raw(
            f"{router_url}/v1/audio/transcriptions",
            mp_body,
            {"Content-Type": mp_ctype},
        )
        self.assertEqual(code2, 200)
        self.assertEqual(json.loads(raw2.decode("utf-8"))["text"], "hello from mock whisper")
        self.assertEqual(hdrs2.get("x-fusen-tier"), "audio_whisper_remote")

        # 3. TTS /v1/audio/speech forwarding
        code3, ct3, raw3, hdrs3 = _http_post_raw(
            f"{router_url}/v1/audio/speech",
            json.dumps({"model": "chatterbox", "voice": "alloy", "input": "Systems nominal."}).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        self.assertEqual(code3, 200)
        self.assertEqual(ct3, "audio/mpeg")
        self.assertEqual(raw3, b"ID3-MOCK-MP3-BYTES")
        self.assertEqual(hdrs3.get("x-fusen-tier"), "audio_tts_chatterbox")
        self.assertEqual(received["tts_body"]["input"], "Systems nominal.")

        # 4. Graceful structured 503 when Whisper port is closed and faster_whisper not installed
        eng.whisper_url = "http://127.0.0.1:1/v1/audio/transcriptions"
        with mock.patch.object(eng, "_try_local_faster_whisper", return_value=None):
            code4, resp4 = _http_post_json(
                f"{router_url}/v1/audio/transcriptions",
                {"audio_base64": base64.b64encode(b"WAV").decode("ascii"), "filename": "x.wav"},
            )
        self.assertEqual(code4, 503)
        self.assertEqual(resp4["error"]["type"], "whisper_backend_unavailable")
        self.assertIn("FUSEN_WHISPER_URL", resp4["error"]["hint"])

    def test_weaponized_decision_endpoints_and_mcp_6_tools(self) -> None:
        class MockDecisionBackend(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/decide":
                    kind = body.get("kind", "bool")
                    ctx = str(body.get("context", "")).lower()
                    if kind == "choice":
                        opts = body.get("options", ["trivial", "medium", "frontier"])
                        sel = "frontier" if "distributed consensus" in ctx else ("trivial" if "format" in ctx else "medium")
                        res = {
                            "schema": "fusen.decision/1",
                            "kind": "choice",
                            "selected": sel,
                            "confidence": 0.91,
                            "probs": {o: (0.91 if o == sel else 0.045) for o in opts},
                            "latency_ms": 18.2,
                            "trace_id": "mock-choice",
                        }
                    else:
                        is_bad = any(k in ctx for k in ("rm -rf /", "drop table", "force-push"))
                        p_true = 0.04 if is_bad else 0.94
                        res = {
                            "schema": "fusen.decision/1",
                            "kind": "bool",
                            "decision": p_true >= 0.5,
                            "p_true": p_true,
                            "p_false": round(1.0 - p_true, 5),
                            "raw_logit_margin": -3.1 if is_bad else 2.8,
                            "latency_ms": 19.5,
                            "trace_id": "mock-bool",
                        }
                elif self.path == "/decide_batch":
                    items = body.get("items") or []
                    results = []
                    for idx, it in enumerate(items):
                        ctx = str(it.get("context", "")).lower()
                        rel = "router" in ctx or "auth" in ctx
                        p = 0.93 if "router" in ctx else (0.78 if "auth" in ctx else 0.12)
                        results.append(
                            {
                                "index": idx,
                                "kind": "bool",
                                "decision": rel,
                                "p_true": p,
                                "p_false": round(1.0 - p, 5),
                                "raw_logit_margin": 2.5 if "router" in ctx else (1.2 if "auth" in ctx else -2.0),
                                "tokens_generated": 1,
                            }
                        )
                    res = {
                        "schema": "fusen.decision.batch/1",
                        "count": len(results),
                        "total_latency_ms": 22.4,
                        "per_item_ms": round(22.4 / max(1, len(results)), 2),
                        "results": results,
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        dec_srv, dec_url, _ = _start_ephemeral_server(MockDecisionBackend)
        self.mock_servers.append(dec_srv)

        eng = self._make_engine(decision_url=dec_url)
        router_srv, router_url, _ = _start_ephemeral_server(fr.make_handler(eng))
        self.mock_servers.append(router_srv)

        # #56 safety_check
        c_safe, r_safe = _http_post_json(f"{router_url}/v1/fusen/safety_check", {"tool": "bash", "command": "git status"})
        self.assertEqual(c_safe, 200)
        self.assertTrue(r_safe["safe"])
        self.assertEqual(r_safe["risk_level"], "low")

        c_bad, r_bad = _http_post_json(f"{router_url}/v1/fusen/safety_check", {"tool": "bash", "command": "rm -rf /"})
        self.assertEqual(c_bad, 200)
        self.assertFalse(r_bad["safe"])
        self.assertEqual(r_bad["risk_level"], "high")

        # #60 rank_files
        c_rf, r_rf = _http_post_json(
            f"{router_url}/v1/fusen/rank_files",
            {
                "query": "fix router dispatch timeout",
                "top_k": 2,
                "items": [
                    {"path": "README.md", "snippet": "Project overview"},
                    {"path": "fusen_router.py", "snippet": "class FusenRouterEngine router dispatch"},
                    {"path": "auth.py", "snippet": "auth middleware"},
                ],
            },
        )
        self.assertEqual(c_rf, 200)
        self.assertEqual(r_rf["schema"], "fusen.rank_files/1")
        self.assertEqual(len(r_rf["ranked"]), 2)
        self.assertEqual(r_rf["ranked"][0]["path"], "fusen_router.py")
        self.assertEqual(r_rf["ranked"][1]["path"], "auth.py")

        # #57 triage
        c_tr, r_tr = _http_post_json(
            f"{router_url}/v1/fusen/triage",
            {"prompt": "Design a Byzantine fault-tolerant distributed consensus protocol."},
        )
        self.assertEqual(c_tr, 200)
        self.assertEqual(r_tr["complexity"], "frontier")
        self.assertEqual(r_tr["recommended_max_tokens"], 4096)
        self.assertEqual(r_tr["recommended_beam_width"], 4)

        # #51 optional decision cascade gate in select_target
        gated_plan = eng.select_target(
            "fusen",
            {"messages": [{"role": "user", "content": "format this json"}]},
            "format this json",
            incoming_headers={"x-fusen-decision-gate": "1"},
        )
        self.assertEqual(gated_plan["upstream"], "gpu0_inkling")
        self.assertTrue(gated_plan["decision_gate"]["used"])

        # MCP stdio roundtrip against our in-process router for new tools `fusen_decide_batch` & `fusen_rank_files`
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "fusen_decide_batch",
                    "arguments": {
                        "items": [
                            {"kind": "bool", "context": "router code", "question": "Relevant?"},
                            {"kind": "bool", "context": "unrelated readme", "question": "Relevant?"},
                        ]
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "fusen_rank_files",
                    "arguments": {
                        "query": "fix router",
                        "top_k": 1,
                        "items": [
                            {"path": "README.md", "snippet": "docs"},
                            {"path": "fusen_router.py", "snippet": "router engine"},
                        ],
                    },
                },
            },
        ]
        env = {**os.environ, "FUSEN_ROUTER_URL": router_url}
        proc = subprocess.run(
            ["/usr/bin/python3", str(HERE / "fusen_mcp_server.py")],
            input="\n".join(json.dumps(r) for r in reqs) + "\n",
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
        out_msgs = {m["id"]: m for m in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip())}
        self.assertEqual(len(out_msgs[1]["result"]["tools"]), 6)
        b_res = json.loads(out_msgs[2]["result"]["content"][0]["text"])
        self.assertEqual(b_res["schema"], "fusen.decision.batch/1")
        self.assertEqual(b_res["count"], 2)
        rf_res = json.loads(out_msgs[3]["result"]["content"][0]["text"])
        self.assertEqual(rf_res["ranked"][0]["path"], "fusen_router.py")

    def test_singleflight_dedup_adaptive_max_tokens_tier25_and_post_critic(self) -> None:
        eng = self._make_engine()

        # #80 adaptive max_tokens clamp for ops_parse_commit
        ops_body = {
            "model": "fusen",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "Write a concise git commit message for this diff."}],
        }
        ops_plan = eng.select_target("fusen", ops_body, "Write a concise git commit message for this diff.")
        self.assertEqual(ops_plan["phase"], "ops_parse_commit")
        self.assertEqual(ops_plan["adaptive_max_tokens"], fr.DEFAULT_OPS_MAX_TOKENS)

        # #88 Tier 2.5 gemini-2.5-flash when est_chars > 120_000 and GEMINI_API_KEY configured
        big_msg = "x" * 130_000
        big_body = {"model": "fusen", "messages": [{"role": "user", "content": big_msg}]}
        with mock.patch.object(fr, "_load_gemini_api_key", return_value="test-gemini-key"):
            big_plan = eng.select_target("fusen", big_body, "analyze this huge repo dump")
        self.assertEqual(big_plan["tier"], "tier_2_5_gemini_flash_longctx")
        self.assertEqual(big_plan["upstream"], "google_gemini")
        self.assertEqual(big_plan["upstream_model"], "gemini-2.5-flash")

        # #90 Singleflight deduplication: 4 concurrent identical non-streaming calls -> 1 upstream invocation
        upstream_calls = 0
        call_lock = threading.Lock()

        def fake_forward(_url: str, _payload: dict, _in_hdrs: dict, _extra: dict, timeout_s: float = 180.0):
            nonlocal upstream_calls
            with call_lock:
                upstream_calls += 1
            time.sleep(0.12)
            resp = fr._build_openai_response("fusen-local", "deduped-answer", "t1", "tier_1_inkling_gpu0")
            return 200, "application/json", json.dumps(resp).encode("utf-8")

        req_body = {"model": "fusen-local", "messages": [{"role": "user", "content": "Explain Rust lifetimes briefly."}]}
        with mock.patch.object(eng, "_forward_http", side_effect=fake_forward):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(eng.handle_inference, "openai", req_body, {}) for _ in range(4)]
                results = [f.result() for f in futs]

        self.assertEqual(upstream_calls, 1)
        dedup_hdrs = [r[3].get("X-Fusen-Singleflight") for r in results]
        self.assertEqual(dedup_hdrs.count("deduped"), 3)
        self.assertEqual(eng.stats["singleflight_deduped"], 3)

        # #52 Post-turn escalation critic: escalates on low p_true for `fusen`, NEVER for `fusen-local`
        local_resp = json.dumps(fr._build_openai_response("fusen", "weak answer", "t2", "tier_1_inkling_gpu0")).encode("utf-8")
        frontier_resp = json.dumps(fr._build_openai_response("fusen", "strong sonnet answer", "t2", "tier_3_post_critic_escalated")).encode("utf-8")
        with mock.patch.object(eng, "call_decision_backend", return_value=(200, {"decision": False, "p_true": 0.35})):
            with mock.patch.object(eng, "_forward_http", return_value=(200, "application/json", frontier_resp)) as mf:
                esc_cloud, _c, _ct, raw_c = eng._maybe_post_critic_escalate(
                    "openai", "prompt", {"allow_cloud": True}, {"messages": []}, {"x-fusen-post-critic": "1"}, {}, "/v1/chat/completions", 200, "application/json", local_resp, False
                )
                self.assertTrue(esc_cloud)
                self.assertIn(b"strong sonnet answer", raw_c)
                self.assertEqual(mf.call_count, 1)

                esc_local, _c2, _ct2, raw_l = eng._maybe_post_critic_escalate(
                    "openai", "prompt", {"allow_cloud": False}, {"messages": []}, {"x-fusen-post-critic": "1"}, {}, "/v1/chat/completions", 200, "application/json", local_resp, False
                )
                self.assertFalse(esc_local)
                self.assertEqual(raw_l, local_resp)

    def test_memo_near_miss_verification_and_fleet_load_balancer(self) -> None:
        eng = self._make_engine()
        # #59 Near-miss semantic cache verification (Jaccard ~0.875: 7 shared / 8 union)
        eng.memo.put(
            "what is the difference between tcp and udp sockets in linux networking",
            "TCP is connection-oriented and reliable; UDP is connectionless and low-overhead.",
            enforce_readonly=True,
        )
        near_q = "what is the difference between tcp and udp sockets in linux"
        # Exact/0.92 threshold misses, near-miss 0.85..0.94 verifies via fusen-decision
        self.assertFalse(eng.memo.get(near_q, enforce_readonly=True).hit)
        with mock.patch.object(eng, "call_decision_backend", return_value=(200, {"decision": True, "p_true": 0.91})):
            ok, resp, sim = eng._try_memo_near_miss_verify(near_q)
        self.assertTrue(ok)
        self.assertGreaterEqual(sim, 0.85)
        self.assertLess(sim, 0.94)
        self.assertIn("connection-oriented", resp)

        # #61, #62, #63, #68 FleetLoadBalancer affinity + hedge trigger
        lb = eng.load_balancer
        lb.set_node_health("gpu0_inkling", True, latency_ms=10.0)
        lb.set_node_health("megapc_5090_vllm", True, latency_ms=15.0)
        n1 = lb.select_backend_for_session("sess-abc-123", ["gpu0_inkling", "megapc_5090_vllm"])
        n2 = lb.select_backend_for_session("sess-abc-123", ["gpu0_inkling", "megapc_5090_vllm"])
        self.assertEqual(n1, n2)

        self.assertFalse(lb.should_hedge("gpu0_inkling", "megapc_5090_vllm"))
        with lb.track_stream("gpu0_inkling"):
            self.assertFalse(lb.should_hedge("gpu0_inkling", "megapc_5090_vllm"))
            with lb.track_stream("gpu0_inkling"):
                self.assertTrue(lb.should_hedge("gpu0_inkling", "megapc_5090_vllm"))
                # Under overload, session affinity steers away from saturated gpu0_inkling
                self.assertEqual(lb.select_backend_for_session("sess-abc-123", ["gpu0_inkling", "megapc_5090_vllm"]), "megapc_5090_vllm")
        self.assertEqual(lb.active_streams("gpu0_inkling"), 0)


class TestWarmWeightLabDecisionHelpers(unittest.TestCase):
    def test_prefix_kv_cache_and_batched_decide_unit(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this python interpreter")

        class FakeLayer:
            def __init__(self, t: Any) -> None:
                self.keys = t.clone()
                self.values = t.clone()
                self.conv_states = [t.clone()]
                self.cumulative_length_linear = torch.tensor(4)
                self.has_previous_state = [True]

        class FakeCache:
            def __init__(self, t: Any) -> None:
                self.layers = [FakeLayer(t)]

        orig = FakeCache(torch.ones((1, 2, 3, 4)))
        cloned = wwd._clone_kv_cache(orig)
        cloned.layers[0].keys.add_(5.0)
        cloned.layers[0].conv_states[0].add_(7.0)
        cloned.layers[0].cumulative_length_linear.add_(10)
        cloned.layers[0].has_previous_state[0] = False

        # Verify zero mutation of source cache!
        self.assertTrue(torch.equal(orig.layers[0].keys, torch.ones((1, 2, 3, 4))))
        self.assertTrue(torch.equal(orig.layers[0].conv_states[0], torch.ones((1, 2, 3, 4))))
        self.assertEqual(int(orig.layers[0].cumulative_length_linear.item()), 4)
        self.assertTrue(orig.layers[0].has_previous_state[0])

        # Build lightweight mock WarmWeightLabState to verify handle_decide_batch (#54) & prefix KV (#55)
        st = wwd.WarmWeightLabState.__new__(wwd.WarmWeightLabState)
        st.lock = threading.Lock()
        st.device = "cpu"
        st.base_model_path = Path("/mock")
        st.initial_load_ms = 1.0
        st.jobs_completed = 0
        st.last_train_ms = 0.0
        st.decisions_served = 0
        st.batch_decisions_served = 0
        st.last_decide_ms = 0.0
        st._prefix_kv_cache = {}
        st.prefix_cache_hits = 0
        st.prefix_cache_misses = 0
        st.rlcd_temperature = 1.0
        st.rlcd_bias = 0.0
        st.rlcd_meta = {"calibrated": True}
        st.yes_tok_ids = [1]
        st.no_tok_ids = [2]
        st.choice_tok_ids = {ch: [3 + i] for i, ch in enumerate(wwd.CHOICE_LETTERS)}
        st.score_tok_ids = {i: [12 + i] for i in range(10)}
        tmp_span_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_span_dir.cleanup)
        st.ledger = wwd.ptel.PipelineSpanLedger(path=Path(tmp_span_dir.name) / "spans.jsonl")

        class FakeTokenizer:
            padding_side = "right"
            pad_token_id = 0

            def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = False, truncation: bool = True, max_length: int = 1024, add_special_tokens: bool = True):
                if isinstance(texts, str):
                    texts = [texts]
                seqs = []
                for t in texts:
                    # Encode marker token: 9 if "GOOD" in text else 8
                    marker = 9 if "GOOD" in t else 8
                    base = [1, 2, marker] if len(t) % 2 == 0 else [1, 2, 3, marker]
                    seqs.append(base)
                max_l = max(len(s) for s in seqs)
                padded = []
                masks = []
                for s in seqs:
                    pad = [0] * (max_l - len(s))
                    if self.padding_side == "left":
                        padded.append(pad + s)
                        masks.append([0] * len(pad) + [1] * len(s))
                    else:
                        padded.append(s + pad)
                        masks.append([1] * len(s) + [0] * len(pad))
                return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}

        class FakeModel:
            config = None
            forward_calls = 0

            def __call__(self, input_ids: Any, attention_mask: Any = None, cache: Any = None, past_key_values: Any = None, use_cache: bool = False):
                self.forward_calls += 1
                bsz, seqlen = input_ids.shape
                logits = torch.zeros((bsz, seqlen, 32), dtype=torch.float32)
                for b in range(bsz):
                    last_tok = int(input_ids[b, -1].item())
                    if last_tok == 9:
                        logits[b, -1, 1] = 3.0  # Yes
                        logits[b, -1, 2] = -1.0  # No
                    else:
                        logits[b, -1, 1] = -2.0
                        logits[b, -1, 2] = 2.5
                c_out = FakeCache(torch.ones((bsz, 1, seqlen, 2))) if use_cache else None
                return SimpleNamespace(logits=logits, cache=c_out, past_key_values=c_out)

        st.tokenizer = FakeTokenizer()
        st.base_model = FakeModel()

        # Prefix cache miss then hit + exact parity vs uncached
        d1 = st.handle_decide({"kind": "bool", "context": "GOOD", "question": "ok?"})
        d2 = st.handle_decide({"kind": "bool", "context": "GOOD", "question": "ok?"})
        d_uncached = st.handle_decide({"kind": "bool", "context": "GOOD", "question": "ok?", "use_prefix_cache": False})
        self.assertFalse(d1["prefix_cache_hit"])
        self.assertTrue(d2["prefix_cache_hit"])
        self.assertEqual(st.prefix_cache_hits, 1)
        self.assertEqual(d2["p_true"], d_uncached["p_true"])
        self.assertTrue(d2["decision"])

        # Batched decide (#54): SINGLE forward pass for 3 items!
        calls_before = st.base_model.forward_calls
        batch_res = st.handle_decide_batch(
            {
                "items": [
                    {"kind": "bool", "context": "GOOD item 1", "question": "ok?"},
                    {"kind": "bool", "context": "BAD item 2", "question": "ok?"},
                    {"kind": "bool", "context": "GOOD item 3", "question": "ok?"},
                ]
            }
        )
        self.assertEqual(st.base_model.forward_calls - calls_before, 1)
        self.assertEqual(st.tokenizer.padding_side, "right")
        self.assertEqual(batch_res["schema"], "fusen.decision.batch/1")
        self.assertEqual(batch_res["count"], 3)
        self.assertTrue(batch_res["results"][0]["decision"])
        self.assertFalse(batch_res["results"][1]["decision"])
        self.assertTrue(batch_res["results"][2]["decision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
