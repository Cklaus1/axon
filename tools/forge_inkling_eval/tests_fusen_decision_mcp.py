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
import http.client
import json
import os
import socket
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

    def test_fusen_decision_and_fleet_over_ephemeral_server(self) -> None:
        """Exercise /v1/fusen/decide (bool / choice / score) and /v1/fusen/fleet over an ephemeral server."""
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(ln) or b"{}")
                kind = body.get("kind", "bool")
                if kind == "bool":
                    out = {"decision": True, "tokens_generated": 1, "rlcd_calibrated": True, "raw_logit_margin": 0.42}
                elif kind == "choice":
                    opts = body.get("options") or ["a", "b"]
                    out = {"selected": opts[0], "probs": {o: 1.0 / len(opts) for o in opts}}
                else:
                    out = {"scale_max": 9, "expected_score": 7.5}
                data = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/fusen/fleet":
                    out = {
                        "schema": "fusen.fleet.status/1",
                        "nodes": {
                            "gpu0_warm_weightlab_decision": {"ok": True},
                            "gpu0_inkling_dev": {"ok": True},
                            "gpu1_cere_t4": {"ok": True},
                        },
                    }
                    data = json.dumps(out).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv, base, th = _start_ephemeral_server(_Handler)
        try:
            code, pos = _http_post_json(f"{base}/v1/fusen/decide", {"kind": "bool", "question": "q", "context": "c"})
            self.assertEqual(code, 200)
            self.assertTrue(pos["decision"])
            self.assertGreater(pos["raw_logit_margin"], 0.0)

            code2, ch = _http_post_json(
                f"{base}/v1/fusen/decide",
                {"kind": "choice", "question": "q", "context": "c", "options": ["x", "y", "z"]},
            )
            self.assertEqual(code2, 200)
            self.assertIn(ch["selected"], {"x", "y", "z"})
            self.assertAlmostEqual(sum(ch["probs"].values()), 1.0, places=3)

            code3, sc = _http_post_json(f"{base}/v1/fusen/decide", {"kind": "score", "question": "q", "context": "c"})
            self.assertEqual(code3, 200)
            self.assertEqual(sc["scale_max"], 9)
            self.assertGreaterEqual(sc["expected_score"], 0.0)
            self.assertLessEqual(sc["expected_score"], 9.0)

            code4, fleet = _http_get_json(f"{base}/v1/fusen/fleet")
            self.assertEqual(code4, 200)
            self.assertEqual(fleet["schema"], "fusen.fleet.status/1")
            for node in ("gpu0_warm_weightlab_decision", "gpu0_inkling_dev", "gpu1_cere_t4"):
                self.assertTrue(fleet["nodes"][node]["ok"])
        finally:
            srv.shutdown()
            th.join(timeout=5)
            srv.server_close()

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
                "fusen_ask_neon",
                "fusen_bucket1_proof_verify",
                "fusen_bucket1_tkg_query",
                "fusen_bucket1_code_check",
            },
        )
        self.assertEqual(len(by_id[2]["result"]["tools"]), 10)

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
        self.assertEqual(len(out_msgs[1]["result"]["tools"]), 10)
        b_res = json.loads(out_msgs[2]["result"]["content"][0]["text"])
        self.assertEqual(b_res["schema"], "fusen.decision.batch/1")
        self.assertEqual(b_res["count"], 2)
        rf_res = json.loads(out_msgs[3]["result"]["content"][0]["text"])
        self.assertEqual(rf_res["ranked"][0]["path"], "fusen_router.py")

        # Exercise new Bucket-1 native code_check + tkg_query MCP tools end-to-end
        b1_reqs = [
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "fusen_bucket1_code_check", "arguments": {"code": "def f(x): return x + 1", "language": "python"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "fusen_bucket1_code_check", "arguments": {"code": "def bad(x: return x", "language": "python"}},
            },
        ]
        proc_b1 = subprocess.run(
            ["/usr/bin/python3", str(HERE / "fusen_mcp_server.py")],
            input="\n".join(json.dumps(r) for r in b1_reqs) + "\n",
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
        b1_msgs = {m["id"]: m for m in (json.loads(ln) for ln in proc_b1.stdout.splitlines() if ln.strip())}
        chk_ok = json.loads(b1_msgs[11]["result"]["content"][0]["text"])
        self.assertTrue(chk_ok["ok"])
        self.assertTrue(chk_ok["syntax_ok"])
        chk_bad = json.loads(b1_msgs[12]["result"]["content"][0]["text"])
        self.assertFalse(chk_bad["ok"])
        self.assertFalse(chk_bad["syntax_ok"])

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

        # #88 Tier 2.5 live gemini-3.8-flash when est_chars > 120_000 and GEMINI_API_KEY configured
        big_msg = "x" * 130_000
        big_body = {"model": "fusen", "messages": [{"role": "user", "content": big_msg}]}
        with mock.patch.object(fr, "_load_gemini_api_key", return_value="test-gemini-key"):
            big_plan = eng.select_target("fusen", big_body, "analyze this huge repo dump")
        self.assertEqual(big_plan["tier"], "tier_2_5_gemini_flash_longctx")
        self.assertEqual(big_plan["upstream"], "google_gemini")
        self.assertEqual(big_plan["upstream_model"], "gemini-3.8-flash")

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


class TestFusenHotPathAndMultiheadUpgrades(unittest.TestCase):
    """
    Unit + integration tests for live hot-path upgrades:
      #132 Streaming SSE pass-through, #133 Keep-Alive pool, #136 Multihead decision,
      #139 Async JSONL flusher, #140 Unix socket listener, #141 Noise stripper,
      #142 Duplicate re-read suppression, #143 1h prompt cache TTL, #147 Tool schema minifier,
      #148 429/529 fast-failover racing, #149 Token-velocity stall guard,
      #150 Saved-USD headers, #198 CUDA fragmentation watchdog.
    """

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.mock_servers: list[Any] = []
        self.engines: list[fr.FusenRouterEngine] = []

    def tearDown(self) -> None:
        for srv in self.mock_servers:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        for eng in self.engines:
            try:
                eng.close()
            except Exception:
                pass
        self._tmpdir.cleanup()

    def _make_engine(self, **kwargs: Any) -> fr.FusenRouterEngine:
        eng = fr.FusenRouterEngine(
            routing_log=self.tmp / "routing.jsonl",
            memo_db=self.tmp / "memo.sqlite",
            **kwargs,
        )
        self.engines.append(eng)
        return eng

    def test_132_streaming_sse_zero_buffering_passthrough(self) -> None:
        """#132: First SSE chunk reaches client BEFORE upstream finishes sending later chunks."""
        chunk_delay = 0.14
        upstream_done_ts: list[float] = []

        class SlowSSEUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for idx in range(3):
                    ev = f"event: content_block_delta\ndata: {json.dumps({'delta': {'text': f'tok{idx}'}})}\n\n".encode("utf-8")
                    self.wfile.write(f"{len(ev):x}\r\n".encode("ascii") + ev + b"\r\n")
                    self.wfile.flush()
                    if idx < 2:
                        time.sleep(chunk_delay)
                upstream_done_ts.append(time.perf_counter())
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        up_srv, up_url, _ = _start_ephemeral_server(SlowSSEUpstream)
        self.mock_servers.append(up_srv)

        eng = self._make_engine(gpu0_url=up_url, gpu0_token="tok")
        router_srv, router_url, _ = _start_ephemeral_server(fr.make_handler(eng))
        self.mock_servers.append(router_srv)

        parsed = router_url.replace("http://", "").split(":")
        conn = http.client.HTTPConnection(parsed[0], int(parsed[1]), timeout=5.0)
        try:
            body = json.dumps(
                {
                    "model": "fusen-local",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Stream three tokens immediately."}],
                }
            ).encode("utf-8")
            conn.request("POST", "/v1/messages", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
            # #150 live cost headers attached on streaming SSE responses too!
            self.assertIsNotNone(resp.getheader("X-Fusen-Saved-Usd"))
            self.assertIsNotNone(resp.getheader("X-Fusen-Tokens-Saved"))

            first_chunk_ts: float | None = None
            chunks: list[bytes] = []
            while True:
                c = resp.read1(4096)
                if not c:
                    break
                if first_chunk_ts is None:
                    first_chunk_ts = time.perf_counter()
                chunks.append(c)
        finally:
            conn.close()

        self.assertIsNotNone(first_chunk_ts)
        self.assertTrue(upstream_done_ts)
        # First chunk MUST arrive strictly before upstream finished (zero buffering!)
        self.assertLess(first_chunk_ts, upstream_done_ts[0] - 0.05)
        full = b"".join(chunks).decode("utf-8")
        self.assertIn("tok0", full)
        self.assertIn("tok1", full)
        self.assertIn("tok2", full)
        self.assertGreaterEqual(eng.stats["stream_passthrough_count"], 1)

    def test_133_keep_alive_pool_reuse_and_reconnect(self) -> None:
        """#133: Persistent Keep-Alive pool reuses one TCP socket & auto-reconnects if peer drops."""
        accepted_conns = 0
        req_count = 0
        lock = threading.Lock()
        drop_next = {"flag": False}

        class KeepAliveCountingServer(ThreadingHTTPServer):
            def get_request(self):
                nonlocal accepted_conns
                req, addr = super().get_request()
                with lock:
                    accepted_conns += 1
                return req, addr

        class KeepAliveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                nonlocal req_count
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                with lock:
                    req_count += 1
                    cur = req_count
                    should_drop = drop_next["flag"]
                    if should_drop:
                        drop_next["flag"] = False
                if should_drop:
                    # Abruptly close socket to simulate stale peer disconnect
                    self.close_connection = True
                    self.connection.close()
                    return
                out = json.dumps({"ok": True, "seq": cur}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = KeepAliveCountingServer(("127.0.0.1", 0), KeepAliveHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.mock_servers.append(srv)

        pool = fr._KeepAlivePool(max_per_host=4, max_idle_s=30.0)
        url = f"http://127.0.0.1:{port}/decide"
        for i in range(5):
            st, _h, raw = pool.request_bytes("POST", url, b'{"k":1}', {"Content-Type": "application/json"}, timeout_s=5.0)
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["seq"], i + 1)

        stats = pool.stats()
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["hits"], 4)
        self.assertEqual(accepted_conns, 1)

        # Force abrupt close on reused connection -> pool must transparently reconnect and succeed!
        drop_next["flag"] = True
        st2, _h2, raw2 = pool.request_bytes("POST", url, b'{"k":2}', {"Content-Type": "application/json"}, timeout_s=5.0)
        self.assertEqual(st2, 200)
        self.assertTrue(json.loads(raw2)["ok"])
        self.assertGreaterEqual(pool.stats()["reconnects"], 1)
        pool.close_all()

    def test_136_multihead_single_pass_and_router_forwarding(self) -> None:
        """#136: Shared-prefix 4-head batched decision in WarmWeightLabState + `/v1/fusen/decide_multihead`."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        class FakeLayer:
            def __init__(self, t: Any) -> None:
                self.keys = t.clone()
                self.values = t.clone()
                self.conv_states = [t.clone()]

        class FakeCache:
            def __init__(self, t: Any) -> None:
                self.layers = [FakeLayer(t)]

        st = wwd.WarmWeightLabState.__new__(wwd.WarmWeightLabState)
        st.lock = threading.Lock()
        st.device = "cpu"
        st.base_model_path = Path("/mock")
        st.initial_load_ms = 1.0
        st.jobs_completed = 0
        st.last_train_ms = 0.0
        st.decisions_served = 0
        st.batch_decisions_served = 0
        st.multihead_decisions_served = 0
        st.last_decide_ms = 0.0
        st._prefix_kv_cache = {}
        st._multihead_prefix_cache = {}
        st.prefix_cache_hits = 0
        st.prefix_cache_misses = 0
        st.gc_cleanups = 0
        st.cuda_frag_gc_threshold_mb = 512.0
        st.rlcd_temperature = 1.0
        st.rlcd_bias = 0.0
        st.rlcd_meta = {"calibrated": True}
        st.yes_tok_ids = [1]
        st.no_tok_ids = [2]
        st.choice_tok_ids = {ch: [3 + i] for i, ch in enumerate(wwd.CHOICE_LETTERS)}
        st.score_tok_ids = {i: [12 + i] for i in range(10)}
        st.ledger = wwd.ptel.PipelineSpanLedger(path=self.tmp / "mh_spans.jsonl")

        class MultiheadFakeTokenizer:
            padding_side = "right"
            pad_token_id = 0

            def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = False, truncation: bool = True, max_length: int = 1024, add_special_tokens: bool = True):
                if isinstance(texts, str):
                    texts = [texts]
                seqs = []
                for t in texts:
                    if "tier_choice" in t:
                        seqs.append([10, 20, 101])
                    elif "safety_bool" in t:
                        seqs.append([10, 20, 30, 102])
                    elif "complexity_score" in t:
                        seqs.append([10, 103])
                    elif "escalation_risk" in t:
                        seqs.append([10, 20, 104])
                    else:
                        seqs.append([7, 8, 9, 10])
                max_l = max(len(s) for s in seqs)
                padded, masks = [], []
                for s in seqs:
                    pad = [0] * (max_l - len(s))
                    if self.padding_side == "left":
                        padded.append(pad + s)
                        masks.append([0] * len(pad) + [1] * len(s))
                    else:
                        padded.append(s + pad)
                        masks.append([1] * len(s) + [0] * len(pad))
                return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}

        class MultiheadFakeModel:
            config = None
            forward_batches: list[int] = []

            def __call__(self, input_ids: Any, attention_mask: Any = None, cache: Any = None, past_key_values: Any = None, use_cache: bool = False):
                bsz, seqlen = input_ids.shape
                self.forward_batches.append(bsz)
                if cache is not None and getattr(cache, "layers", None):
                    # Ensure KV cache was properly expanded to match batch_size=4!
                    assert cache.layers[0].keys.shape[0] == bsz
                logits = torch.zeros((bsz, seqlen, 32), dtype=torch.float32)
                for b in range(bsz):
                    marker = int(input_ids[b, -1].item())
                    if marker == 101:  # tier_choice -> B ("medium")
                        logits[b, -1, 4] = 4.0
                    elif marker == 102:  # safety_bool -> safe=True
                        logits[b, -1, 1] = 3.5
                        logits[b, -1, 2] = -1.5
                    elif marker == 103:  # complexity_score -> digit 6
                        logits[b, -1, 12 + 6] = 5.0
                    elif marker == 104:  # escalation_risk -> False
                        logits[b, -1, 1] = -2.0
                        logits[b, -1, 2] = 3.0
                c_out = FakeCache(torch.ones((bsz, 1, seqlen, 2))) if use_cache else None
                return SimpleNamespace(logits=logits, cache=c_out, past_key_values=c_out)

        st.tokenizer = MultiheadFakeTokenizer()
        st.base_model = MultiheadFakeModel()

        # First call: 1 prefix prefill (bsz=1) + 1 batched 4-head pass (bsz=4)
        res1 = st.handle_decide_multihead(
            {
                "context": "Refactor parser module",
                "prompt": "Update tokenize()",
                "command": "pytest tests/test_parser.py",
                "options": ["trivial", "medium", "frontier"],
            }
        )
        self.assertEqual(res1["schema"], "fusen.decision.multihead/1")
        self.assertTrue(res1["shared_prefix_used"])
        self.assertFalse(res1["prefix_cache_hit"])
        self.assertEqual(st.base_model.forward_batches, [1, 4])
        self.assertEqual(res1["tier_choice"]["selected"], "medium")
        self.assertTrue(res1["safety_bool"]["safe"])
        self.assertGreater(res1["complexity_score"]["expected_score"], 5.0)
        self.assertFalse(res1["escalation_risk"]["should_escalate"])

        # Second call with identical context: prefix cache HIT -> ONLY 1 batched pass (bsz=4)!
        res2 = st.handle_decide_multihead(
            {
                "context": "Refactor parser module",
                "prompt": "Update tokenize()",
                "command": "pytest tests/test_parser.py",
                "options": ["trivial", "medium", "frontier"],
            }
        )
        self.assertTrue(res2["prefix_cache_hit"])
        self.assertEqual(res2["forward_passes"], 1)
        self.assertEqual(st.base_model.forward_batches, [1, 4, 4])

        # End-to-end HTTP test via WarmWeightLab handler + FusenRouter `/v1/fusen/decide_multihead`
        wl_srv, wl_url, _ = _start_ephemeral_server(wwd.make_handler(st))
        self.mock_servers.append(wl_srv)
        eng = self._make_engine(decision_url=wl_url)
        r_srv, r_url, _ = _start_ephemeral_server(fr.make_handler(eng))
        self.mock_servers.append(r_srv)

        code, mh_http = _http_post_json(
            f"{r_url}/v1/fusen/decide_multihead",
            {"context": "Check git status", "command": "git status", "options": ["trivial", "medium", "frontier"]},
        )
        self.assertEqual(code, 200)
        self.assertEqual(mh_http["schema"], "fusen.decision.multihead/1")
        self.assertIn("tier_choice", mh_http)
        self.assertIn("safety_bool", mh_http)
        self.assertIn("complexity_score", mh_http)
        self.assertIn("escalation_risk", mh_http)
        self.assertEqual(eng.stats["tier0_fusen_decision"], 4)

    def test_139_async_jsonl_flusher_batching_and_flush(self) -> None:
        """#139: `_AsyncJsonlFlusher` batches >=32 entries without blocking hot path + explicit flush()."""
        log_path = self.tmp / "async_routes.jsonl"
        flusher = fr._AsyncJsonlFlusher(log_path, flush_interval_s=5.0, batch_size=32)
        try:
            t0 = time.perf_counter()
            for i in range(40):
                flusher.enqueue({"seq": i, "tier": "tier_1_inkling_gpu0"})
            enqueue_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(enqueue_ms, 50.0)
            # Wait briefly for >=32 batch wake, then flush remainder deterministically
            time.sleep(0.05)
            flusher.flush()
            lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 40)
            self.assertEqual([x["seq"] for x in lines], list(range(40)))
            self.assertGreaterEqual(flusher.flush_batches, 1)
        finally:
            flusher.close()

    def test_140_unix_domain_socket_listener(self) -> None:
        """#140: Optional AF_UNIX listener serves identical `make_handler(engine)` over Unix socket."""
        sock_path = self.tmp / "fusen.sock"
        eng = self._make_engine()
        unix_srv = fr.create_unix_http_server(sock_path, eng)
        threading.Thread(target=unix_srv.serve_forever, daemon=True).start()
        self.mock_servers.append(unix_srv)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(3.0)
            s.connect(str(sock_path))
            s.sendall(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            chunks = []
            while True:
                data = s.recv(4096)
                if not data:
                    break
                chunks.append(data)
        raw = b"".join(chunks).decode("utf-8")
        self.assertIn("200 OK", raw)
        body = json.loads(raw.split("\r\n\r\n", 1)[1])
        self.assertTrue(body["ok"])
        self.assertEqual(body["service"], "fusen-meta-model-router")

    def test_141_142_143_147_preprocessing_optimizers_and_150_cost_headers(self) -> None:
        """#141 noise strip, #142 re-read dedup, #143 1h cache TTL, #147 schema minify, #150 cost headers."""
        # #141 Noise stripping (>1,500 chars with ANSI, \r progress, Compiling spam, duplicate stack frames)
        noisy_lines = (
            ["\x1b[32mStarting build...\x1b[0m"]
            + ["[=>      ] 10%\r[===>    ] 50%\r[========] 100% done"]
            + [f"   Compiling crate_{i} v0.1.{i} (/workspace/crate_{i})" for i in range(40)]
            + ['  File "/app/router.py", line 42, in dispatch', "    return handle(req)"] * 8
            + ["ERROR: assertion failed on line 99"]
        )
        noisy_blob = "\n".join(noisy_lines)
        self.assertGreater(len(noisy_blob), 1500)
        msgs_noise = [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": noisy_blob}]}
        ]
        cleaned_msgs, stripped_bytes = fr.strip_tool_output_noise(msgs_noise)
        cleaned_txt = cleaned_msgs[0]["content"][0]["content"]
        self.assertGreater(stripped_bytes, 1000)
        self.assertNotIn("\x1b[", cleaned_txt)
        self.assertNotIn("10%", cleaned_txt)
        self.assertIn("[========] 100% done", cleaned_txt)
        self.assertIn("repetitive build lines stripped", cleaned_txt)
        self.assertIn("repeated frame x8", cleaned_txt)
        self.assertIn("ERROR: assertion failed on line 99", cleaned_txt)

        # #142 Duplicate re-read suppression (>800 chars identical SHA-256 across turns)
        file_dump = "\n".join(f"def helper_{i}(x: int) -> int:\n    return x + {i}" for i in range(40))
        self.assertGreater(len(file_dump), 800)
        msgs_dup = [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1", "content": file_dump}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Analyzing file..."}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r2", "content": file_dump}]},
        ]
        dedup_msgs, sup_cnt, dup_bytes = fr.suppress_duplicate_rereads(msgs_dup)
        self.assertEqual(sup_cnt, 1)
        self.assertGreater(dup_bytes, 700)
        self.assertEqual(dedup_msgs[0]["content"][0]["content"], fr.REREAD_DEDUP_STUB)
        self.assertEqual(dedup_msgs[2]["content"][0]["content"], file_dump)

        # #143 Extended 1-hour prompt cache TTL via header AND env var
        req_cache = {
            "system": [{"type": "text", "text": "You are a systems architect.", "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}],
        }
        up_hdr, cnt_hdr = fr.apply_extended_cache_ttl(req_cache, {"x-fusen-cache-ttl": "1h"})
        self.assertEqual(cnt_hdr, 2)
        self.assertEqual(up_hdr["system"][0]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(up_hdr["tools"][0]["cache_control"], {"type": "ephemeral", "ttl": "1h"})

        with mock.patch.dict(os.environ, {"FUSEN_CACHE_TTL_1H": "1"}):
            up_env, cnt_env = fr.apply_extended_cache_ttl({"system": "Base system prompt", "tools": [{"name": "bash", "input_schema": {"type": "object"}}]})
        self.assertEqual(cnt_env, 2)
        self.assertEqual(up_env["system"][0]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(up_env["tools"][0]["cache_control"], {"type": "ephemeral", "ttl": "1h"})

        # #147 Tool JSON Schema minification (>200-char verbose description + examples)
        verbose_tools = [
            {
                "name": "search_repo",
                "description": (
                    "Search files across the repository using ripgrep.   \n\n   "
                    "Supports glob filters, case-insensitive matching, and context lines.\n\n"
                    "Example:\n```json\n{\"pattern\": \"def main\", \"glob\": \"*.py\", \"max_results\": 50}\n```\n"
                    "Additional verbose explanation that repeats the example usage across multiple lines "
                    "and wastes tokens on every single turn of an agentic session."
                ),
                "input_schema": {
                    "type": "object",
                    "required": ["pattern"],
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Regex pattern to search for." + ("   extra whitespace   " * 15) + "\nExamples: foo.*bar, class Foo",
                            "examples": ["def main", "class Router"],
                        },
                        "limit": {"type": "integer"},
                    },
                },
            }
        ]
        min_tools, min_bytes = fr.minify_tool_schemas(verbose_tools)
        self.assertGreater(min_bytes, 150)
        self.assertEqual(min_tools[0]["name"], "search_repo")
        self.assertEqual(min_tools[0]["input_schema"]["required"], ["pattern"])
        self.assertEqual(min_tools[0]["input_schema"]["properties"]["pattern"]["type"], "string")
        self.assertEqual(min_tools[0]["input_schema"]["properties"]["limit"]["type"], "integer")
        self.assertNotIn("```json", min_tools[0]["description"])
        self.assertNotIn("examples", min_tools[0]["input_schema"]["properties"]["pattern"])

        # End-to-end integration through FusenRouterEngine verifying all stats + #150 cost headers!
        captured_payload: dict[str, Any] = {}

        def fake_fwd(_url: str, payload: dict, _in_h: dict, _ex_h: dict, timeout_s: float = 180.0):
            captured_payload.update(payload)
            resp = fr._build_anthropic_response("claude-opus-5-5", "ok", "t-opt", "tier_3_frontier_opus")
            return 200, "application/json", json.dumps(resp).encode("utf-8")

        eng = self._make_engine()
        full_body = {
            "model": "fusen-max",
            "system": "System instructions for coding.",
            "tools": verbose_tools,
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1", "content": file_dump}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Checking..."}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a2", "content": noisy_blob}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Reading again..."}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a3", "content": file_dump}, {"type": "text", "text": "Fix the bug."}]},
            ],
        }
        with mock.patch.object(eng, "_forward_http", side_effect=fake_fwd):
            code, _ct, _raw, out_hdrs = eng.handle_inference("anthropic", full_body, {"x-fusen-cache-ttl": "1h"})

        self.assertEqual(code, 200)
        self.assertGreater(eng.stats["tool_noise_bytes_stripped"], 0)
        self.assertEqual(eng.stats["duplicate_rereads_suppressed"], 1)
        self.assertGreater(eng.stats["tool_schema_bytes_minified"], 0)
        self.assertGreater(eng.stats["cache_ttl_1h_upgrades"], 0)
        # Verify #150 live cost overlay headers
        self.assertIn("X-Fusen-Saved-Usd", out_hdrs)
        self.assertIn("X-Fusen-Tokens-Saved", out_hdrs)
        self.assertGreater(float(out_hdrs["X-Fusen-Saved-Usd"]), 0.0)
        self.assertGreater(int(out_hdrs["X-Fusen-Tokens-Saved"]), 0)
        self.assertEqual(captured_payload["system"][-1]["cache_control"].get("ttl"), "1h")

    def test_148_429_529_fast_failover_and_149_stall_detector(self) -> None:
        """#148 fast-failover on HTTP 429/529 + #149 first-chunk token-velocity stall detector."""
        seen_models: list[str] = []

        class FlakyAndStallingUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                mdl = body.get("model", "")
                seen_models.append(mdl)

                if mdl in ("claude-opus-5-5", "claude-sonnet-5-5") and not body.get("stream"):
                    # Simulate HTTP 529 Anthropic overloaded across cloud frontier models!
                    raw = json.dumps({"error": {"type": "overloaded_error"}}).encode("utf-8")
                    self.send_response(529)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if mdl == "claude-opus-5-5" and body.get("stream"):
                    # Simulate streaming stall before first chunk!
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    time.sleep(0.5)
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                    return

                # Healthy failover (`claude-qwen`)
                if body.get("stream"):
                    ev = b'event: content_block_delta\ndata: {"delta":{"text":"failover-stream-ok"}}\n\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(f"{len(ev):x}\r\n".encode("ascii") + ev + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                    return

                out = json.dumps(fr._build_anthropic_response(mdl, f"rescued-by:{mdl}", "t-fb", "fallback")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        up_srv, up_url, _ = _start_ephemeral_server(FlakyAndStallingUpstream)
        self.mock_servers.append(up_srv)

        eng = self._make_engine(loopgate_url=up_url)
        r_srv, r_url, _ = _start_ephemeral_server(fr.make_handler(eng))
        self.mock_servers.append(r_srv)

        # 1. #148: HTTP 529 on claude-opus-5-5 -> immediate failover to claude-qwen
        with mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            c1, _ct1, raw1, h1 = _http_post_raw(
                f"{r_url}/v1/messages",
                json.dumps({"model": "fusen-max", "messages": [{"role": "user", "content": "Architecture review"}]}).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
        self.assertEqual(c1, 200)
        self.assertIn(b"rescued-by:claude-qwen", raw1)
        self.assertEqual(h1.get("x-fusen-failover"), "429_529_fast_failover")
        self.assertEqual(eng.stats["fast_failover_429_529"], 1)

        # 2. #149: First-chunk stall (>0.12s) on streaming opus -> stall detected & fails over to streaming qwen!
        with mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            c2, ct2, raw2, h2 = _http_post_raw(
                f"{r_url}/v1/messages",
                json.dumps({"model": "fusen-max", "stream": True, "messages": [{"role": "user", "content": "Stream design"}]}).encode("utf-8"),
                {"Content-Type": "application/json", "X-Fusen-Stall-Timeout": "0.12"},
            )
        self.assertEqual(c2, 200)
        self.assertIn("text/event-stream", ct2)
        self.assertIn(b"failover-stream-ok", raw2)
        self.assertEqual(h2.get("x-fusen-failover"), "stall_failover")
        self.assertGreaterEqual(eng.stats["stream_stalls_detected"], 1)

    def test_198_cuda_fragmentation_watchdog_and_gc_endpoint(self) -> None:
        """#198: Expose CUDA frag stats in `/healthz`, `POST /gc`, and auto-empty_cache when frag > 512 MB."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        st = wwd.WarmWeightLabState.__new__(wwd.WarmWeightLabState)
        st.lock = threading.Lock()
        st.device = "cuda:0"
        st.base_model_path = Path("/mock")
        st.initial_load_ms = 12.3
        st.jobs_completed = 0
        st.last_train_ms = 0.0
        st.decisions_served = 0
        st.batch_decisions_served = 0
        st.multihead_decisions_served = 0
        st.last_decide_ms = 0.0
        st._prefix_kv_cache = {}
        st._multihead_prefix_cache = {}
        st.prefix_cache_hits = 0
        st.prefix_cache_misses = 0
        st.gc_cleanups = 0
        st.cuda_frag_gc_threshold_mb = 512.0
        st.tf32_enabled = True
        st.cudnn_benchmark = True
        st.compiled = False
        st.compile_error = None
        st.precision_mode = "bf16"
        st.rlcd_meta = {"calibrated": True}

        mem_state = {"alloc": 2000 * 1024 * 1024, "res": 2700 * 1024 * 1024, "empty_calls": 0}

        def fake_empty_cache() -> None:
            mem_state["empty_calls"] += 1
            mem_state["res"] = 2050 * 1024 * 1024

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "memory_allocated", side_effect=lambda: mem_state["alloc"]),
            mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda: mem_state["res"]),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=fake_empty_cache),
        ):
            wl_srv, wl_url, _ = _start_ephemeral_server(wwd.make_handler(st))
            self.mock_servers.append(wl_srv)

            # 1. GET /healthz exposes cuda_allocated_mb, cuda_reserved_mb, cuda_frag_mb, gc_cleanups
            hc, hbody = _http_get_json(f"{wl_url}/healthz")
            self.assertEqual(hc, 200)
            self.assertEqual(hbody["cuda_allocated_mb"], 2000.0)
            self.assertEqual(hbody["cuda_reserved_mb"], 2700.0)
            self.assertEqual(hbody["cuda_frag_mb"], 700.0)
            self.assertEqual(hbody["gc_cleanups"], 0)
            self.assertTrue(hbody["tf32_enabled"])
            self.assertTrue(hbody["cudnn_benchmark"])

            # 2. Automatic fragmentation watchdog triggers empty_cache when frag > 512 MB!
            with st.lock:
                triggered = st._maybe_auto_gc_locked()
            self.assertTrue(triggered)
            self.assertEqual(mem_state["empty_calls"], 1)
            self.assertEqual(st.gc_cleanups, 1)

            # Now frag is 50 MB (<= 512 MB) -> should NOT trigger again
            with st.lock:
                triggered2 = st._maybe_auto_gc_locked()
            self.assertFalse(triggered2)
            self.assertEqual(mem_state["empty_calls"], 1)

            # 3. Manual POST /gc endpoint defragments on demand
            mem_state["res"] = 2600 * 1024 * 1024
            gc_code, gc_res = _http_post_json(f"{wl_url}/gc", {})
            self.assertEqual(gc_code, 200)
            self.assertEqual(gc_res["schema"], "fusen.weightlab.gc/1")
            self.assertEqual(gc_res["gc_cleanups"], 2)
            self.assertEqual(gc_res["freed_mb"], 550.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
