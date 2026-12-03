#!/usr/bin/env python3
"""Unit tests for Wave 6 O551 shared-prefix parallel fanout + live PromptPrefixCanonicalizer."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_router as fr  # noqa: E402
import shared_prefix_fanout as spf  # noqa: E402

VOL_A = "You are Fusen.\nCurrent time: 2026-03-14T10:22:31Z\ntrace 6f1c4e4b-9a5d-4b8f-9c3e-7a2d0f1b9c88\nsession 11111111-2222-3333-4444-555555555555 done"
VOL_B = "You are Fusen.\nCurrent time: 2027-11-01T23:59:59Z\ntrace e04aa55e-34b5-4f8c-9d10-77e2ff04f1c2\nsession aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee done"
CODE_SNIPPET = "const ts = '2026-03-14T10:22:31Z'; const id = '6f1c4e4b-9a5d-4b8f-9c3e-7a2d0f1b9c88';"


def _engine(td: str) -> fr.FusenRouterEngine:
    return fr.FusenRouterEngine(
        loopgate_url="http://127.0.0.1:1",
        routing_log=Path(td) / "route.jsonl",
        memo_db=Path(td) / "memo.sqlite",
    )


class TestCanonicalizeSystemPrefix(unittest.TestCase):
    def test_stability_across_varying_timestamps_and_uuids(self) -> None:
        a, ai = spf.canonicalize_system_prefix(VOL_A)
        b, bi = spf.canonicalize_system_prefix(VOL_B)
        self.assertEqual(a, b)
        self.assertEqual(ai["prefix_sha256"], bi["prefix_sha256"])
        self.assertGreaterEqual(ai["replacements"], 3)

    def test_placeholders_present_and_volatile_gone(self) -> None:
        c, _ = spf.canonicalize_system_prefix(VOL_A)
        self.assertIn("<TS>", c)
        self.assertIn("<UUID>", c)
        self.assertNotIn("2026-03-14", c)
        self.assertNotIn("6f1c4e4b", c)
        self.assertNotIn("Current time:", c)

    def test_stable_text_untouched(self) -> None:
        stable = "You are a concise assistant.\nNever invent tool results."
        c, info = spf.canonicalize_system_prefix(stable)
        self.assertEqual(c, stable)
        self.assertEqual(info["replacements"], 0)
        self.assertEqual(len(info["prefix_sha256"]), 64)

    def test_sha256_is_deterministic_hex(self) -> None:
        import hashlib
        c, info = spf.canonicalize_system_prefix("hello <TS>")
        self.assertEqual(info["prefix_sha256"], hashlib.sha256(c.encode("utf-8")).hexdigest())

    def test_idempotent(self) -> None:
        c1, _ = spf.canonicalize_system_prefix(VOL_A)
        c2, info2 = spf.canonicalize_system_prefix(c1)
        self.assertEqual(c1, c2)
        self.assertEqual(info2["replacements"], 0)

    def test_iso_offsets_and_fractional_seconds(self) -> None:
        c, info = spf.canonicalize_system_prefix("at 2026-01-02T03:04:05.123Z and 2026-01-02T03:04:05+02:00")
        self.assertNotIn("2026-01-02", c)
        self.assertEqual(info["replacements"], 2)

    def test_non_string_input_safe(self) -> None:
        c, info = spf.canonicalize_system_prefix(None)  # type: ignore[arg-type]
        self.assertEqual(c, "")
        self.assertEqual(info["replacements"], 0)


class TestCanonicalizeAnthropicPayload(unittest.TestCase):
    def test_string_system_canonicalized(self) -> None:
        payload = {"system": VOL_A, "messages": [{"role": "user", "content": "hi"}]}
        cap, info = spf.canonicalize_anthropic_payload(payload)
        self.assertNotIn("2026-03-14", cap["system"])
        self.assertTrue(info["canonicalized"])
        self.assertGreaterEqual(info["replacements"], 3)

    def test_list_system_blocks_canonicalized(self) -> None:
        payload = {
            "system": [
                {"type": "text", "text": VOL_A, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "stable block"},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }
        cap, info = spf.canonicalize_anthropic_payload(payload)
        self.assertNotIn("2026-03-14", cap["system"][0]["text"])
        self.assertEqual(cap["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(cap["system"][1]["text"], "stable block")
        self.assertTrue(info["canonicalized"])

    def test_non_destructive_original_untouched(self) -> None:
        payload = {"system": VOL_A, "messages": [{"role": "user", "content": CODE_SNIPPET}]}
        before = copy.deepcopy(payload)
        cap, _ = spf.canonicalize_anthropic_payload(payload)
        self.assertEqual(payload, before)
        self.assertIsNot(cap, payload)

    def test_user_and_assistant_code_blocks_never_touched(self) -> None:
        payload = {
            "system": "sys",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": CODE_SNIPPET}]},
                {"role": "assistant", "content": [{"type": "text", "text": CODE_SNIPPET}]},
            ],
        }
        cap, info = spf.canonicalize_anthropic_payload(payload)
        for m in cap["messages"]:
            self.assertEqual(m["content"][0]["text"], CODE_SNIPPET)
        self.assertFalse(info["canonicalized"])

    def test_disabled_via_flag_and_env(self) -> None:
        payload = {"system": VOL_A, "messages": []}
        cap, info = spf.canonicalize_anthropic_payload(payload, enabled=False)
        self.assertIs(cap, payload)
        self.assertFalse(info["canonicalized"])
        with mock.patch.dict(os.environ, {"FUSEN_PREFIX_CANONICALIZE": "0"}):
            cap2, info2 = spf.canonicalize_anthropic_payload(payload)
        self.assertIs(cap2, payload)
        self.assertFalse(info2["canonicalized"])

    def test_env_default_enabled(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(spf.canonical_env_enabled())
        payload = {"system": VOL_A, "messages": []}
        cap, info = spf.canonicalize_anthropic_payload(payload)
        self.assertTrue(info["canonicalized"])

    def test_openai_style_system_message(self) -> None:
        payload = {"model": "m", "messages": [{"role": "system", "content": VOL_A}, {"role": "user", "content": "hi"}]}
        cap, info = spf.canonicalize_anthropic_payload(payload)
        self.assertNotIn("2026-03-14", cap["messages"][0]["content"])
        self.assertEqual(cap["messages"][1]["content"], "hi")
        self.assertTrue(info["canonicalized"])

    def test_non_dict_payload_passthrough(self) -> None:
        cap, info = spf.canonicalize_anthropic_payload("not a dict")  # type: ignore[arg-type]
        self.assertEqual(cap, "not a dict")
        self.assertFalse(info["canonicalized"])


class TestSharedPrefixFanoutRunner(unittest.TestCase):
    def _fake(self, delay=0.01, out_tok=40, in_tok=120, cached=100):
        seen: list[dict] = []
        lock = threading.Lock()

        def call_fn(p: dict) -> dict:
            with lock:
                seen.append(p)
            time.sleep(delay)
            return {"ok": True, "text": "hello", "input_tokens": in_tok, "output_tokens": out_tok, "cached_tokens": cached}
        return call_fn, seen

    def test_warm_then_parallel_speedup(self) -> None:
        call_fn, _ = self._fake()
        r = spf.SharedPrefixFanoutRunner(lanes=4, call_fn=call_fn, system_prefix=VOL_A, warm=True)
        res = r.run()
        self.assertGreater(res["speedup_vs_serial"], 1.0)
        self.assertGreaterEqual(res["serial_equiv_s"], res["wall_s"] - 0.005)
        self.assertEqual(res["lanes"], 4)
        self.assertTrue(res["warm"])

    def test_all_lanes_share_one_byte_identical_prefix(self) -> None:
        call_fn, seen = self._fake()
        spf.SharedPrefixFanoutRunner(lanes=5, call_fn=call_fn, system_prefix=VOL_A).run()
        systems = {p["system"] for p in seen}
        self.assertEqual(len(systems), 1)
        canonical, info = spf.canonicalize_system_prefix(VOL_A)
        self.assertEqual(next(iter(systems)), canonical)
        self.assertNotIn("2026-03-14", canonical)

    def test_cache_hit_and_token_aggregation(self) -> None:
        call_fn, _ = self._fake(out_tok=40, in_tok=120, cached=100)
        res = spf.SharedPrefixFanoutRunner(lanes=4, call_fn=call_fn).run()
        self.assertEqual(res["total_output_tokens"], 160)
        self.assertEqual(res["total_cached_tokens"], 400)
        self.assertAlmostEqual(res["cache_hit_rate"], 400 / 480, places=3)
        self.assertGreater(res["aggregate_tok_s"], 0)
        self.assertEqual(len(res["per_lane_tok_s"]), 4)

    def test_no_warm_fires_all_lanes_parallel(self) -> None:
        call_fn, seen = self._fake(delay=0.02)
        res = spf.SharedPrefixFanoutRunner(lanes=4, call_fn=call_fn, warm=False).run()
        self.assertEqual(len(seen), 4)
        self.assertFalse(res["warm"])
        self.assertGreater(res["speedup_vs_serial"], 1.5)

    def test_lane_error_is_isolated(self) -> None:
        def call_fn(p: dict) -> dict:
            if p["messages"][0]["content"] == "p1":
                raise RuntimeError("boom")
            return {"ok": True, "output_tokens": 10, "input_tokens": 20, "cached_tokens": 15}
        r = spf.SharedPrefixFanoutRunner(lanes=3, call_fn=call_fn, prompts=["p0", "p1", "p2"])
        res = r.run()
        lanes = {l["lane"]: l for l in res["lane_results"]}
        self.assertFalse(lanes[1]["ok"])
        self.assertTrue(lanes[0]["ok"] and lanes[2]["ok"])
        self.assertIn("boom", lanes[1]["error"])

    def test_requires_call_fn_or_url(self) -> None:
        with self.assertRaises(ValueError):
            spf.SharedPrefixFanoutRunner(lanes=2)

    def test_live_call_fn_against_local_server(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self._body = body
                resp = {
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {"input_tokens": 50, "output_tokens": 12, "cache_read_input_tokens": 45},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):  # noqa: D102
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            r = spf.SharedPrefixFanoutRunner(
                lanes=3, url=f"http://127.0.0.1:{port}/v1/messages", model="claude-fusen-local",
                system_prefix=VOL_A, warm=True,
            )
            res = r.run()
            self.assertTrue(all(l["ok"] for l in res["lane_results"]))
            self.assertEqual(res["total_output_tokens"], 36)
            self.assertEqual(res["total_cached_tokens"], 135)
            self.assertAlmostEqual(res["cache_hit_rate"], 135 / 150, places=3)
        finally:
            srv.shutdown()
            srv.server_close()


class TestFusenRouterIntegration(unittest.TestCase):
    def test_router_canonicalizes_system_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            body = {"model": "claude-fusen-local", "system": VOL_A, "messages": [{"role": "user", "content": "hi"}]}
            with mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
                eng._execute_inference("anthropic", body, {})
            self.assertGreaterEqual(eng.stats["prefix_canonicalized_count"], 1)
            w6 = eng.wave6_status()
            self.assertGreaterEqual(w6["prefix_canonicalized_count"], 1)

    def test_router_env_disabled_no_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            body = {"model": "claude-fusen-local", "system": VOL_A, "messages": [{"role": "user", "content": "hi"}]}
            with mock.patch.dict(os.environ, {"FUSEN_PREFIX_CANONICALIZE": "0"}), \
                 mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
                eng._execute_inference("anthropic", body, {})
            self.assertEqual(eng.stats["prefix_canonicalized_count"], 0)

    def test_router_stable_system_not_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            body = {"model": "claude-fusen-local", "system": "stable persona", "messages": [{"role": "user", "content": "hi"}]}
            with mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
                eng._execute_inference("anthropic", body, {})
            self.assertEqual(eng.stats["prefix_canonicalized_count"], 0)

    def test_wave6_status_has_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            self.assertIn("prefix_canonicalized_count", eng.wave6_status())


class TestSelfTestCli(unittest.TestCase):
    def test_self_test_passes_fast(self) -> None:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(HERE / "shared_prefix_fanout.py"), "--self-test"],
            capture_output=True, text=True, timeout=30,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("SELF-TEST PASS", proc.stdout)
        self.assertNotIn("unittest.discover", proc.stdout + proc.stderr)
        self.assertLess(elapsed_ms, 5000.0)  # subprocess spawn budget; in-process checks are <50ms

    def test_self_test_in_process_fast_and_no_discover(self) -> None:
        with mock.patch("unittest.loader.TestLoader.discover") as disc:
            t0 = time.perf_counter()
            rc = spf._self_test()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(rc, 0)
        self.assertLess(elapsed_ms, 5000.0)
        disc.assert_not_called()

    def test_live_bench_requires_url(self) -> None:
        rc = spf.main(["--live-bench"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
