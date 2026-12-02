#!/usr/bin/env python3
"""
Unit + live integration tests for:
  1. `fusen-decision` / `claude-fusen-decision` (1-token RLCD-calibrated GPU 0 decision engine)
  2. `axon-fusen` local stdio MCP server (`fusen_mcp_server.py`) for Antigravity CLI (AGY)
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_mcp_server as mcp  # noqa: E402
import fusen_router as fr  # noqa: E402


def _http_post_json(url: str, payload: dict, headers: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.status), json.loads(r.read().decode("utf-8"))


def _http_get_json(url: str, timeout: float = 15.0) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return int(r.status), json.loads(r.read().decode("utf-8"))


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
        self.assertEqual(tool_names, {"fusen_complete", "fusen_decide", "fusen_fleet_status", "fusen_trace_waterfall"})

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
