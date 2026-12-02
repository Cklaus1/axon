#!/usr/bin/env python3
"""
Unit tests for `loopgate_optimizer.py` (Tier 2 + #19).

Uses temporary directories, synthetic v2 `turnrefs-*.jsonl` + `turn-messages-*.jsonl`
+ `outcomes-*.jsonl`, and ephemeral loopback HTTP mocks (NEVER touches live `:3456`
or GPU 1 `:18307`).
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import loopgate_optimizer as lgo  # noqa: E402


def _make_v2_message(msg_obj: dict[str, Any]) -> tuple[str, str]:
    raw = json.dumps(msg_obj, separators=(",", ":"))
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    line = f'{{"h":"{h}","m":{raw}}}'
    return h, line


def _start_mock_server(handler_fn):
    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            code, payload = handler_fn(self.path, raw, dict(self.headers.items()))
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class TestLoopgateOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cap_dir = self.root / "capture"
        self.cap_dir.mkdir(parents=True, exist_ok=True)
        self._build_synthetic_capture()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_synthetic_capture(self) -> None:
        msg_lines: list[str] = []
        turn_lines: list[str] = []

        # System prompts differing ONLY by volatile cch/timestamp/UUID
        sys1_h, sys1_l = _make_v2_message(
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc123; ts=2026-12-01T00:01:02.123Z; id=550e8400-e29b-41d4-a716-446655440000",
                    },
                    {"type": "text", "text": "You are a deterministic coding agent."},
                ],
            }
        )
        sys2_h, sys2_l = _make_v2_message(
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "x-anthropic-billing-header: cc_version=2.1; cch=def999; ts=2026-12-01T05:09:11.999Z; id=123e4567-e89b-12d3-a456-426614174000",
                    },
                    {"type": "text", "text": "You are a deterministic coding agent."},
                ],
            }
        )
        msg_lines.extend([sys1_l, sys2_l])

        u_math_h, u_math_l = _make_v2_message(
            {"role": "user", "content": [{"type": "text", "text": "Compute exact rational value of (19/7 + 31/11) * 5/3"}]}
        )
        u_bug_h, u_bug_l = _make_v2_message(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<system-reminder>\nToday: 2026-12-01\n</system-reminder>\nFix the Rust parser bug with key sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                    }
                ],
            }
        )
        tool_res_h, tool_res_l = _make_v2_message(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01AAAAAAAAAAAAAAAAAAAA",
                        "content": [{"type": "text", "text": "error[E0308]: mismatched types in src/parser.rs:42 token ghp_1234567890abcdefghijklmnopqrstuv"}],
                    }
                ],
            }
        )
        asst_fail_h, asst_fail_l = _make_v2_message(
            {"role": "assistant", "content": [{"type": "text", "text": "Let me inspect src/parser.rs:1-120 and retry with backoff."}]}
        )
        u_big_h, u_big_l = _make_v2_message(
            {"role": "user", "content": [{"type": "text", "text": "Audit JWT auth and seccomp sandbox across entire monorepo."}]}
        )
        msg_lines.extend([u_math_l, u_bug_l, tool_res_l, asst_fail_l, u_big_l])

        tools_a = [
            {
                "name": "_edit",
                "description": "Edit   file   contents",
                "input_schema": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "required": ["path", "old_str"],
                    "properties": {"path": {"type": "string"}, "old_str": {"type": "string"}},
                    "additionalProperties": None,
                },
            },
            {
                "name": "_bash",
                "description": "Run shell command",
                "input_schema": {"type": "object", "required": ["command"], "properties": {"command": {"type": "string"}}},
            },
            # Duplicate tool entry to verify deduplication
            {
                "name": "_bash",
                "description": "Run shell command",
                "input_schema": {"type": "object", "required": ["command"], "properties": {"command": {"type": "string"}}},
            },
        ]
        tools_b = [tools_a[1], tools_a[0]]  # reversed order, no dup

        turns = [
            # Turn 1: Tier-0 primitive eligible paid Anthropic turn
            {
                "turn_id": "t-001",
                "session_id": "sess-math",
                "ts": "2026-12-01T00:00:00Z",
                "route": "anthropic-direct",
                "status": 200,
                "latency_ms": 900,
                "rework_kind": "fresh_user",
                "signals": {"tool_calls": [{"name": "_read"}]},
                "input": {
                    "model": "claude-opus-5-5",
                    "max_tokens": 8192,
                    "messages_ref": [sys1_h, u_math_h],
                    "tools": tools_a,
                },
                "output": {
                    "model": "claude-opus-5-5",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "The exact rational value is 2130/231 = 710/77."}],
                    "usage": {"input_tokens": 500, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1000, "output_tokens": 120},
                },
            },
            # Turn 2: Bug-fix retry turn (Tier 2 due to retry) with secrets in prompt & tool_result
            {
                "turn_id": "t-002",
                "session_id": "sess-bugfix",
                "ts": "2026-12-01T06:00:00Z",
                "route": "anthropic-direct",
                "status": 200,
                "latency_ms": 2500,
                "rework_kind": "retry",
                "signals": {"tool_calls": [{"name": "_read"}, {"name": "_bash"}, {"name": "_wait"}]},
                "input": {
                    "model": "claude-opus-5-5",
                    "max_tokens": 16384,
                    "messages_ref": [sys2_h, u_bug_h, asst_fail_h, tool_res_h],
                    "tools": tools_b,
                },
                "output": {
                    "model": "claude-opus-5-5",
                    "stop_reason": "tool_use",
                    "content": [{"type": "text", "text": "Retrying after backoff sleep 200ms on src/parser.rs:10-80"}],
                    "usage": {"input_tokens": 1200, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 8000, "output_tokens": 300},
                },
            },
            # Turn 3: Successful recovery turn in same session (`sess-bugfix`)
            {
                "turn_id": "t-003",
                "session_id": "sess-bugfix",
                "ts": "2026-12-01T06:01:00Z",
                "route": "anthropic-direct",
                "status": 200,
                "latency_ms": 1400,
                "rework_kind": "tool_continuation",
                "signals": {"tool_calls": [{"name": "_edit"}, {"name": "_bash"}]},
                "input": {
                    "model": "claude-opus-5-5",
                    "max_tokens": 16384,
                    "messages_ref": [sys1_h, u_bug_h, asst_fail_h, tool_res_h],
                    "tools": tools_a,
                },
                "output": {
                    "model": "claude-opus-5-5",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "Fixed return type mismatch in src/parser.rs:42; cargo test passes (14/14)."}],
                    "usage": {"input_tokens": 800, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 9000, "output_tokens": 220},
                },
            },
            # Turn 4: Huge >64k context frontier escalation (Tier 3)
            {
                "turn_id": "t-004",
                "session_id": "sess-big",
                "ts": "2026-12-01T12:00:00Z",
                "route": "anthropic-direct",
                "status": 200,
                "latency_ms": 4200,
                "rework_kind": "retry",
                "signals": {"tool_calls": [{"name": "_read"}, {"name": "_wait"}]},
                "input": {
                    "model": "claude-opus-5-5",
                    "max_tokens": 32768,
                    "messages_ref": [sys2_h, u_big_h],
                    "tools": tools_b,
                },
                "output": {
                    "model": "claude-opus-5-5",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "Completed full security audit of JWT auth and seccomp rules."}],
                    "usage": {"input_tokens": 4000, "cache_creation_input_tokens": 2000, "cache_read_input_tokens": 75000, "output_tokens": 900},
                },
            },
            # Turn 5: Local model-substitute turn (zero USD, excluded from paid distillation)
            {
                "turn_id": "t-005",
                "session_id": "sess-local",
                "ts": "2026-12-01T23:59:59Z",
                "route": "model-substitute",
                "status": 200,
                "latency_ms": 300,
                "rework_kind": "fresh_user",
                "signals": {"tool_calls": [{"name": "_bash"}]},
                "input": {
                    "model": "claude-qwen",
                    "max_tokens": 4096,
                    "messages_ref": [sys1_h, u_math_h],
                    "tools": tools_a,
                },
                "output": {
                    "model": "claude-qwen",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "Local qwen response"}],
                    "usage": {"input_tokens": 500, "output_tokens": 50},
                },
            },
        ]

        for t in turns:
            turn_lines.append(json.dumps(t))

        (self.cap_dir / "turn-messages-2026-12-01.jsonl").write_text("\n".join(msg_lines) + "\n", encoding="utf-8")
        (self.cap_dir / "turnrefs-2026-12-01.jsonl").write_text("\n".join(turn_lines) + "\n", encoding="utf-8")

        # Hard outcome + tool outcome for sess-bugfix
        outcome_rec = {
            "schema_version": "v1",
            "session_id": "sess-bugfix",
            "turn_id": "t-003",
            "outcome": {"compiled": True, "tests_passed": 14, "tests_failed": 0},
            "outcome_source": "unit_test",
        }
        (self.cap_dir / "outcomes-2026-12-01.jsonl").write_text(json.dumps(outcome_rec) + "\n", encoding="utf-8")

        tool_outcome_fail = {
            "turn_id": "t-002",
            "session_id": "sess-bugfix",
            "tool_calls": [{"name": "_bash", "outcome": "error", "extra": {"bash_exit_nonzero": True}}],
        }
        tool_outcome_ok = {
            "turn_id": "t-003",
            "session_id": "sess-bugfix",
            "tool_calls": [{"name": "_bash", "outcome": "success", "extra": {"bash_exit_nonzero": False}}],
        }
        (self.cap_dir / "outcomes-tools-2026-12-01.jsonl").write_text(
            json.dumps(tool_outcome_fail) + "\n" + json.dumps(tool_outcome_ok) + "\n", encoding="utf-8"
        )

    # ── #5 Shadow Cascade Replay ─────────────────────────────────────────────

    def test_shadow_cascade_replay(self) -> None:
        res = lgo.shadow_cascade_replay(capture_dir=self.cap_dir, max_files=2, max_turns=100)
        self.assertEqual(res["turns_analyzed"], 5)
        self.assertEqual(res["paid_anthropic_turns"], 4)
        self.assertGreaterEqual(res["tier_distribution"].get("tier_0_forge_primitive", 0), 1)
        self.assertGreaterEqual(res["tier_distribution"].get("tier_1_inkling_gpu0", 0), 1)
        self.assertGreaterEqual(res["tier_distribution"].get("tier_2_qwen38_oracle", 0), 1)
        self.assertEqual(res["tier_distribution"].get("tier_3_frontier_loopgate", 0), 1)
        self.assertGreater(res["local_offload_pct"], 50.0)
        self.assertGreater(res["projected_usd_per_day_savings"], 0.0)
        self.assertGreater(res["baseline_usd_per_day"], res["cascade_usd_per_day"])

    # ── #5 Live Loopback Cascade Sidecar HTTP Proxy ──────────────────────────

    def test_cascade_sidecar_local_and_fallback(self) -> None:
        calls = {"tier1": 0, "fallback": 0}
        tier1_mode = {"mode": "good"}

        def tier1_handler(path: str, raw: bytes, hdrs: dict[str, str]):
            calls["tier1"] += 1
            if tier1_mode["mode"] == "good":
                return 200, {
                    "id": "msg_t1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Resolved cleanly on local Inkling GPU 0."}],
                    "stop_reason": "end_turn",
                }
            if tier1_mode["mode"] == "low_conf":
                return 200, {
                    "id": "msg_t1_low",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "unsure"}],
                    "confidence": 0.25,
                    "stop_reason": "end_turn",
                }
            return 503, {"error": {"message": "tier1 overloaded"}}

        def fallback_handler(path: str, raw: bytes, hdrs: dict[str, str]):
            calls["fallback"] += 1
            return 200, {
                "id": "msg_fb",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Fallback response from Loopgate."}],
                "stop_reason": "end_turn",
            }

        t1_srv, t1_url = _start_mock_server(tier1_handler)
        fb_srv, fb_url = _start_mock_server(fallback_handler)
        sidecar = lgo.LoopgateCascadeSidecar(
            host="127.0.0.1",
            port=0,
            tier1_url=t1_url,
            tier2_url=t1_url,
            fallback_url=fb_url,
            min_confidence=0.70,
            local_timeout_s=2.0,
            fallback_timeout_s=2.0,
        )
        sc_srv = sidecar.make_server()
        sc_thread = threading.Thread(target=sc_srv.serve_forever, daemon=True)
        sc_thread.start()
        base = f"http://127.0.0.1:{sidecar.port}"

        try:
            # 1) Good Tier-1 request -> handled locally, fallback untouched
            req_body = json.dumps(
                {
                    "model": "claude-opus-5-5",
                    "system": "ts=2026-12-01T01:02:03Z id=550e8400-e29b-41d4-a716-446655440000",
                    "messages": [{"role": "user", "content": "Write a Python binary search function."}],
                    "tools": [{"name": "b"}, {"name": "a"}, {"name": "a"}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(f"{base}/v1/messages", data=req_body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Axon-Cascade-Tier"), "tier_1_inkling_gpu0")
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["id"], "msg_t1")
            self.assertEqual(calls["fallback"], 0)

            # 2) Low confidence -> automatic fallback to Loopgate
            tier1_mode["mode"] = "low_conf"
            req2 = urllib.request.Request(f"{base}/v1/messages", data=req_body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req2, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Axon-Cascade-Tier"), "tier_3_frontier_loopgate")
                self.assertIn("low_confidence", resp.headers.get("X-Axon-Cascade-Fallback", ""))
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["id"], "msg_fb")
            self.assertEqual(calls["fallback"], 1)

            # 3) Local HTTP 503 -> automatic fallback to Loopgate
            tier1_mode["mode"] = "error"
            req3 = urllib.request.Request(f"{base}/v1/messages", data=req_body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req3, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("X-Axon-Cascade-Tier"), "tier_3_frontier_loopgate")
                self.assertEqual(resp.headers.get("X-Axon-Cascade-Fallback"), "local_http_503")
            self.assertEqual(calls["fallback"], 2)

            # 4) /healthz reflects live counters
            with urllib.request.urlopen(f"{base}/healthz", timeout=5) as resp:
                stats = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(stats["ok"])
                self.assertEqual(stats["requests_total"], 3)
                self.assertEqual(stats["fallbacks_total"], 2)
                self.assertGreater(stats["canonicalization_bytes_saved"], 0)
        finally:
            sc_srv.shutdown()
            sc_srv.server_close()
            t1_srv.shutdown()
            t1_srv.server_close()
            fb_srv.shutdown()
            fb_srv.server_close()

    # ── #6 Automated Loopgate -> `.wasm` Primitive Miner ─────────────────────

    def test_mine_turnrefs_primitives_compiles_real_wasm(self) -> None:
        self.assertTrue(lgo.DEFAULT_FORGE_INTEL.is_file(), "forge-intel binary must exist")
        out_dir = self.root / "mined_primitives"
        res = lgo.mine_turnrefs_primitives(
            capture_dir=self.cap_dir,
            out_dir=out_dir,
            forge_bin=lgo.DEFAULT_FORGE_INTEL,
            max_files=2,
            max_turns=100,
            min_occurrences=2,
        )
        self.assertGreaterEqual(res["primitives_mined_count"], 4)
        self.assertTrue((out_dir / "mined_index.json").is_file())
        for prim in res["compiled_primitives"]:
            wasm_p = Path(prim["wasm_path"])
            self.assertTrue(wasm_p.is_file())
            raw = wasm_p.read_bytes()
            self.assertEqual(raw[:4], b"\x00asm")
            self.assertGreater(prim["tests_verified"], 0)
            self.assertGreater(prim["fuzz_cases_verified"], 0)

    # ── #7 Targeted OPD + Multi-Turn RLVR Cluster Distiller ──────────────────

    def test_distill_top_frontier_clusters_and_weightlab_trigger(self) -> None:
        received_jobs: list[dict[str, Any]] = []

        def mock_weightlab(path: str, raw: bytes, hdrs: dict[str, str]):
            body = json.loads(raw.decode("utf-8"))
            received_jobs.append(body)
            obj = body["objective"]
            return 200, {
                "status": "ok",
                "mode": "warm_daemon",
                "objective": obj,
                "edit_name": body["edit_name"],
                "train_ms": 123.4,
                "sha256": hashlib.sha256(obj.encode()).hexdigest(),
                "trajectory_count": 3,
                "weights_path": f"{body['out_dir']}/adapter_model.safetensors",
            }

        wl_srv, wl_url = _start_mock_server(mock_weightlab)
        traj_path = self.root / "distill" / "top_clusters_multiturn.jsonl"
        try:
            res = lgo.distill_top_frontier_clusters(
                capture_dir=self.cap_dir,
                out_traj_path=traj_path,
                weightlab_url=wl_url,
                max_files=2,
                max_turns=100,
                top_k_clusters=5,
                trigger_training=True,
            )
            self.assertEqual(res["paid_turns_scanned"], 4)
            self.assertGreaterEqual(res["trajectories_exported"], 3)
            self.assertTrue(traj_path.is_file())
            self.assertTrue(res["invariants"]["all_split_dev"])
            self.assertTrue(res["invariants"]["zero_wrong_accepted"])
            self.assertTrue(res["invariants"]["all_tool_output_masked"])
            self.assertGreaterEqual(res["secrets_redacted"], 1)

            # Verify every line in exported JSONL obeys strict safety & tool-masking invariants
            raw_text = traj_path.read_text(encoding="utf-8")
            self.assertNotIn("sk-ant-api03-", raw_text)
            self.assertNotIn("ghp_1234567890", raw_text)
            self.assertFalse(lgo.has_any_secret(raw_text))
            for line in raw_text.strip().splitlines():
                row = json.loads(line)
                self.assertEqual(row["split"], "dev")
                self.assertIs(row["verified"], True)
                self.assertIs(row["wrong_accepted"], False)
                self.assertTrue(any(t["role"] == "assistant" and t["loss_mask"] == 1 for t in row["turns"]))
                for t in row["turns"]:
                    if t["role"] in ("tool", "user"):
                        self.assertEqual(t["loss_mask"], 0)

            # Verify BOTH OPD and multi_turn_rl triggered on WeightLab
            objs = [j["objective"] for j in received_jobs]
            self.assertEqual(objs, ["opd", "multi_turn_rl"])
            self.assertIn("opd", res["weightlab_training_runs"])
            self.assertIn("multi_turn_rl", res["weightlab_training_runs"])
        finally:
            wl_srv.shutdown()
            wl_srv.server_close()

    # ── #8 Prompt & Tool-Schema Canonicalizer ────────────────────────────────

    def test_canonicalize_anthropic_request_stability_and_savings(self) -> None:
        req1 = {
            "model": "claude-opus-5-5",
            "system": [
                {"type": "text", "text": "cc_version=2.1; cch=aaaa1; ts=2026-12-01T00:01:02Z; id=550e8400-e29b-41d4-a716-446655440000"},
                {"type": "text", "text": "You are an engineer.\n\n\n\nFollow rules.   \n"},
            ],
            "tools": [
                {
                    "name": "zeta",
                    "description": "Zeta   tool",
                    "input_schema": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "required": ["b", "a"],
                        "properties": {"b": {"type": "string"}, "a": {"type": "integer"}},
                        "additionalProperties": None,
                        "examples": [],
                    },
                },
                {"name": "alpha", "description": "Alpha tool", "input_schema": {"type": "object"}},
                {"name": "alpha", "description": "Alpha tool", "input_schema": {"type": "object"}},
            ],
        }
        req2 = {
            "model": "claude-opus-5-5",
            "system": [
                {"type": "text", "text": "cc_version=2.1; cch=ffff9; ts=2026-12-02T19:45:00Z; id=123e4567-e89b-12d3-a456-426614174000"},
                {"type": "text", "text": "You are an engineer.\n\nFollow rules."},
            ],
            "tools": [
                {"name": "alpha", "description": "Alpha tool", "input_schema": {"type": "object"}},
                {
                    "name": "zeta",
                    "description": "Zeta tool",
                    "input_schema": {
                        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
                        "required": ["a", "b"],
                    },
                },
            ],
        }
        orig_req1 = json.dumps(req1)
        c1 = lgo.canonicalize_anthropic_request(req1)
        c2 = lgo.canonicalize_anthropic_request(req2)

        # Input not mutated
        self.assertEqual(json.dumps(req1), orig_req1)
        # Prefix hashes differed before, match identically after
        self.assertNotEqual(c1["original_prefix_hash"], c2["original_prefix_hash"])
        self.assertEqual(c1["canonical_prefix_hash"], c2["canonical_prefix_hash"])
        # Tools sorted & deduplicated
        self.assertEqual(c1["tools_before"], 3)
        self.assertEqual(c1["tools_after"], 2)
        self.assertEqual(c1["tools_deduplicated"], 1)
        self.assertEqual([t["name"] for t in c1["canonical_request"]["tools"]], ["alpha", "zeta"])
        self.assertGreater(c1["bytes_saved"], 0)

        bench = lgo.benchmark_canonicalization(capture_dir=self.cap_dir, max_files=2, sample_size=20)
        self.assertEqual(bench["requests_sampled"], 5)
        self.assertGreater(bench["total_bytes_saved"], 0)
        self.assertGreater(bench["unique_prefix_hashes_before"], bench["unique_prefix_hashes_after"])
        self.assertGreater(bench["prefix_hash_stability_gain_pct"], 0.0)

    # ── #19 Real-Bug Regression Harvester ────────────────────────────────────

    def test_harvest_real_bugs_to_regression_bank(self) -> None:
        out_path = self.root / "benchmarks" / "loopgate_real_bugs.jsonl"
        manifest = lgo.harvest_real_bugs_to_regression_bank(
            capture_dir=self.cap_dir,
            out_path=out_path,
            max_files=2,
            max_turns=100,
            max_bugs=50,
        )
        self.assertEqual(manifest["real_bugs_harvested"], 1)
        self.assertEqual(manifest["hard_outcomes_joined"], 1)
        self.assertTrue(out_path.is_file())
        self.assertTrue((out_path.with_name("loopgate_real_bugs_manifest.json")).is_file())

        raw = out_path.read_text(encoding="utf-8")
        self.assertNotIn("sk-ant-api03-", raw)
        self.assertNotIn("ghp_1234567890", raw)
        self.assertFalse(lgo.has_any_secret(raw))

        row = json.loads(raw.strip())
        self.assertEqual(row["split"], "regression")
        self.assertIs(row["frozen"], True)
        self.assertEqual(row["rework_kind"], "retry")
        self.assertEqual(row["failing_turn_id"], "t-002")
        self.assertEqual(row["recovery_turn_id"], "t-003")
        self.assertTrue(row["outcome_verified"])


if __name__ == "__main__":
    unittest.main()
