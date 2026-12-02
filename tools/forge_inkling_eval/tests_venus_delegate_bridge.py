#!/usr/bin/env python3
"""
Unit + Live Integration Tests for Realtime-Venus Duplex & <delegate> Bridge.

Run:
    python3 -m unittest tests_venus_delegate_bridge.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

os.environ["VENUS_BRIDGE_QUIET"] = "1"

import venus_delegate_bridge as vdb  # noqa: E402


FUSEN_LIVE_URL = os.environ.get("FUSEN_BASE_URL", "http://127.0.0.1:18496")
WASM_EXACT_PROMPT = "Calculate exact rational (355/113) + (1/1000)"
WASM_EXACT_ANSWER = "355113/113000"


def _http_json(
    method: str,
    url: str,
    payload: Dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.getcode() or 200, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            try:
                body = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                body = {"raw": raw}
            return exc.code, body
        finally:
            exc.close()


def _fusen_is_live() -> bool:
    try:
        code, body = _http_json("GET", f"{FUSEN_LIVE_URL}/healthz", timeout=2.0)
        return code == 200 and bool(body.get("ok"))
    except Exception:
        return False


class TestDelegateTagParser(unittest.TestCase):
    def test_single_bare_delegate_tag(self) -> None:
        text = "Sure, I'll look that up. <delegate>Check cluster GPU memory</delegate> Keep going!"
        parsed = vdb.parse_venus_delegates(text)
        self.assertTrue(parsed["has_delegates"])
        self.assertEqual(parsed["spoken_text"], "Sure, I'll look that up. Keep going!")
        self.assertEqual(len(parsed["delegates"]), 1)
        d0 = parsed["delegates"][0]
        self.assertEqual(d0["task"], "Check cluster GPU memory")
        self.assertEqual(d0["mode"], "auto")
        self.assertEqual(d0["priority"], "normal")
        self.assertTrue(d0["id"].startswith("vdel_"))

    def test_multi_delegate_with_attributes_and_multiline(self) -> None:
        text = (
            "I'll kick off two checks now. "
            '<delegate id="d_fast" mode="fusen-fast" priority="high">Compute 2^32</delegate> '
            "Meanwhile, let's keep chatting. "
            "<delegate priority='low' mode='fusen-max' id='d_deep'>\n"
            "Audit lock contention\nin fusen router\n</delegate>"
        )
        parsed = vdb.parse_venus_delegates(text)
        self.assertEqual(
            parsed["spoken_text"],
            "I'll kick off two checks now. Meanwhile, let's keep chatting.",
        )
        self.assertEqual(len(parsed["delegates"]), 2)
        d0, d1 = parsed["delegates"]
        self.assertEqual(d0["id"], "d_fast")
        self.assertEqual(d0["mode"], "fusen-fast")
        self.assertEqual(d0["priority"], "high")
        self.assertEqual(d0["task"], "Compute 2^32")
        self.assertEqual(d1["id"], "d_deep")
        self.assertEqual(d1["mode"], "fusen-max")
        self.assertEqual(d1["priority"], "low")
        self.assertIn("Audit lock contention", d1["task"])

    def test_passthrough_and_empty_or_partial_tags(self) -> None:
        plain = vdb.parse_venus_delegates("Everything looks healthy right now.")
        self.assertFalse(plain["has_delegates"])
        self.assertEqual(plain["spoken_text"], "Everything looks healthy right now.")
        self.assertEqual(plain["delegates"], [])

        partial = vdb.parse_venus_delegates(
            "One moment <delegate></delegate> checking now <delegate id='cut'"
        )
        self.assertFalse(partial["has_delegates"])
        self.assertEqual(partial["spoken_text"], "One moment checking now")


class TestVoiceSummarizer(unittest.TestCase):
    def test_strips_code_fences_tables_and_markdown(self) -> None:
        raw = """
## Deployment Status

All **3 nodes** are healthy! See [dashboard](https://example.internal/dash).

| Node | VRAM Free | Status |
| :--- | :---: | :--- |
| gpumaster | 64 GB | OK |
| megapc-wsl | 18 GB | OK |

```python
def deploy():
    print("secret internal code")
```

Run `systemctl status axon-venus-delegate` for logs.
"""
        summary = vdb.format_for_voice(raw, max_words=40)
        self.assertNotIn("```", summary)
        self.assertNotIn("def deploy", summary)
        self.assertNotIn("|", summary)
        self.assertNotIn("https://", summary)
        self.assertNotIn("**", summary)
        self.assertNotIn("`", summary)
        self.assertIn("All 3 nodes are healthy!", summary)
        self.assertLessEqual(len(summary.split()), 40)

    def test_strips_stack_trace_preserving_error_line(self) -> None:
        raw = """
Request failed during build.
Traceback (most recent call last):
  File "/app/worker.py", line 42, in run
    do_work()
  File "/app/core.py", line 18, in do_work
    raise ValueError("port 18497 busy")
ValueError: port 18497 busy
"""
        summary = vdb.format_for_voice(raw, max_words=30)
        self.assertNotIn("Traceback", summary)
        self.assertNotIn("/app/worker.py", summary)
        self.assertIn("Request failed during build.", summary)
        self.assertIn("ValueError: port 18497 busy", summary)

    def test_code_only_and_max_words_limit(self) -> None:
        code_only = "```bash\necho hello world\n```"
        self.assertEqual(
            vdb.format_for_voice(code_only, max_words=20),
            "Code output is ready in the full result.",
        )

        long_prose = " ".join(f"word{i}" for i in range(80))
        clipped = vdb.format_for_voice(long_prose, max_words=15)
        self.assertLessEqual(len(clipped.split()), 15)
        self.assertTrue(clipped.endswith("..."))

        self.assertEqual(vdb.format_for_voice(WASM_EXACT_ANSWER), WASM_EXACT_ANSWER)


class TestFusenDecisionTriage(unittest.TestCase):
    def test_triage_fallback_when_unreachable(self) -> None:
        res = vdb.triage_delegate_mode(
            task="Quick arithmetic",
            fusen_base_url="http://127.0.0.1:19999",
            timeout_s=0.3,
        )
        self.assertEqual(res["selected_model"], "fusen")
        self.assertTrue(res["fallback"])
        self.assertIsNotNone(res["fallback_reason"])

    def test_live_fusen_decision_triage(self) -> None:
        if not _fusen_is_live():
            self.skipTest(f"Live Fusen not reachable at {FUSEN_LIVE_URL}")

        res = vdb.triage_delegate_mode(
            task=WASM_EXACT_PROMPT,
            fusen_base_url=FUSEN_LIVE_URL,
            trace_id="venus-test-triage-001",
            timeout_s=2.0,
        )
        self.assertFalse(res["fallback"], f"Unexpected fallback: {res}")
        self.assertIn(res["selected_model"], vdb.TRIAGE_OPTIONS)
        self.assertIsNotNone(res["decision_trace_id"])
        self.assertIsInstance(res["confidence"], (int, float))
        self.assertLess(res["wall_ms"], 1000.0)
        print(
            f"\n[metric] live fusen-decision triage: selected={res['selected_model']} "
            f"model_latency_ms={res['latency_ms']} wall_ms={res['wall_ms']} "
            f"confidence={res['confidence']}"
        )


class TestLiveBridgeHTTPAndEndToEnd(unittest.TestCase):
    server: vdb.ReusableThreadingHTTPServer
    bridge: vdb.VenusDelegateBridge
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = vdb.VenusDelegateBridge(fusen_base_url=FUSEN_LIVE_URL, max_workers=4)
        cls.server, _ = vdb.create_server(host="127.0.0.1", port=0, bridge=cls.bridge)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.bridge.shutdown(wait=False)

    def _poll_until_done(self, delegate_id: str, timeout_s: float = 5.0) -> Dict[str, Any]:
        deadline = time.perf_counter() + timeout_s
        last: Dict[str, Any] = {}
        while time.perf_counter() < deadline:
            code, body = _http_json("GET", f"{self.base_url}/v1/venus/delegate/{delegate_id}")
            self.assertEqual(code, 200)
            last = body
            if body.get("status") in vdb.TERMINAL_STATES:
                return body
            time.sleep(0.015)
        self.fail(f"Delegate {delegate_id} did not finish within {timeout_s}s; last={last}")

    def test_healthz_and_not_found(self) -> None:
        code, body = _http_json("GET", f"{self.base_url}/healthz")
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["service"], "venus-delegate-bridge")

        code_404, _ = _http_json("GET", f"{self.base_url}/v1/venus/delegate/does_not_exist")
        self.assertEqual(code_404, 404)

    def test_live_async_delegate_wasm_zero_spend(self) -> None:
        if not _fusen_is_live():
            self.skipTest(f"Live Fusen not reachable at {FUSEN_LIVE_URL}")

        t0 = time.perf_counter()
        code, accepted = _http_json(
            "POST",
            f"{self.base_url}/v1/venus/delegate",
            {"task": WASM_EXACT_PROMPT, "mode": "auto", "priority": "high"},
        )
        accept_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.assertEqual(code, 202)
        self.assertEqual(accepted["status"], "running")
        self.assertIn(accepted["selected_model"], vdb.TRIAGE_OPTIONS)
        self.assertFalse(accepted["triage_fallback"])
        did = accepted["delegate_id"]

        done = self._poll_until_done(did, timeout_s=5.0)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["full_text"], WASM_EXACT_ANSWER)
        self.assertEqual(done["voice_summary"], WASM_EXACT_ANSWER)
        self.assertTrue(str(done["selected_tier"]).startswith("tier_0_wasm"))
        self.assertEqual(done["usage"], {"input_tokens": 0, "output_tokens": 0})
        self.assertTrue(done["injectable"])
        self.assertIsNotNone(done["timeline_injection"])
        self.assertIn(f'<delegate_result id="{did}" status="completed"', done["timeline_injection"])
        self.assertIn(WASM_EXACT_ANSWER, done["timeline_injection"])
        self.assertTrue(done["timeline_injection"].endswith("</delegate_result>"))
        self.assertLess(done["duration_ms"], 1000.0)
        print(
            f"\n[metric] live delegate e2e (.wasm $0): accept_ms={accept_ms} "
            f"triage_ms={done['triage_latency_ms']} exec_ms={done['duration_ms']} "
            f"total_ms={total_ms} tier={done['selected_tier']}"
        )

    def test_live_stream_parse_and_list_delegates(self) -> None:
        if not _fusen_is_live():
            self.skipTest(f"Live Fusen not reachable at {FUSEN_LIVE_URL}")

        utterance = (
            "Checking that exact fraction in the background. "
            f'<delegate id="live_wasm_1" mode="auto" priority="high">{WASM_EXACT_PROMPT}</delegate> '
            "What else should we review?"
        )
        t0 = time.perf_counter()
        code, resp = _http_json(
            "POST",
            f"{self.base_url}/v1/venus/stream_parse",
            {"text": utterance},
        )
        parse_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.assertEqual(code, 200)
        self.assertEqual(
            resp["spoken_text"],
            "Checking that exact fraction in the background. What else should we review?",
        )
        self.assertTrue(resp["has_delegates"])
        self.assertEqual(len(resp["delegates"]), 1)
        did = resp["delegates"][0]["delegate_id"]
        self.assertEqual(did, "live_wasm_1")

        done = self._poll_until_done(did, timeout_s=5.0)
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["full_text"], WASM_EXACT_ANSWER)
        self.assertIn(WASM_EXACT_ANSWER, done["timeline_injection"])

        list_code, list_body = _http_json("GET", f"{self.base_url}/v1/venus/delegates?limit=10")
        self.assertEqual(list_code, 200)
        ids = [d["delegate_id"] for d in list_body["delegates"]]
        self.assertIn(did, ids)
        print(
            f"\n[metric] live stream_parse (.wasm $0): parse_ms={parse_ms} "
            f"exec_ms={done['duration_ms']} tier={done['selected_tier']}"
        )


class TestSemanticInterruptionCancellation(unittest.TestCase):
    def test_cancel_mid_flight_blocks_stale_injection(self) -> None:
        started_evt = threading.Event()
        release_evt = threading.Event()
        finished_evt = threading.Event()

        def slow_execute(**kwargs: Any) -> Dict[str, Any]:
            started_evt.set()
            release_evt.wait(timeout=3.0)
            finished_evt.set()
            return {
                "full_text": "STALE RESULT THAT MUST NEVER BE SPOKEN",
                "selected_tier": "mock_slow",
                "trace_id": kwargs.get("trace_id"),
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }

        def fast_triage(**_kwargs: Any) -> Dict[str, Any]:
            return {
                "selected_model": "fusen-fast",
                "confidence": 0.91,
                "latency_ms": 12.0,
                "decision_trace_id": "dec-mock-cancel",
                "fallback": False,
            }

        bridge = vdb.VenusDelegateBridge(
            max_workers=2,
            triage_fn=fast_triage,
            execute_fn=slow_execute,
        )
        server, _ = vdb.create_server(host="127.0.0.1", port=0, bridge=bridge)
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            code, accepted = _http_json(
                "POST",
                f"{base_url}/v1/venus/delegate",
                {"task": "Long running research task", "mode": "auto"},
            )
            self.assertEqual(code, 202)
            did = accepted["delegate_id"]
            self.assertTrue(started_evt.wait(timeout=2.0), "Background task did not start")

            # Semantic interruption arrives while background task is in flight!
            t0 = time.perf_counter()
            cancel_code, cancelled = _http_json(
                "POST",
                f"{base_url}/v1/venus/delegate/{did}/cancel",
                {"reason": "user_changed_mind"},
            )
            cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.assertEqual(cancel_code, 200)
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertEqual(cancelled["cancel_reason"], "user_changed_mind")
            self.assertFalse(cancelled["injectable"])
            self.assertIsNone(cancelled["timeline_injection"])

            # Let the underlying upstream call finish AFTER cancellation.
            release_evt.set()
            self.assertTrue(finished_evt.wait(timeout=2.0))
            time.sleep(0.05)

            # Verify stale result was discarded and never injected!
            poll_code, after = _http_json("GET", f"{base_url}/v1/venus/delegate/{did}")
            self.assertEqual(poll_code, 200)
            self.assertEqual(after["status"], "cancelled")
            self.assertFalse(after["injectable"])
            self.assertIsNone(after["timeline_injection"])
            self.assertIsNone(after["voice_summary"])
            self.assertIsNone(after["full_text"])
            print(f"\n[metric] semantic interruption cancel_ms={cancel_ms}")
        finally:
            release_evt.set()
            server.shutdown()
            server.server_close()
            bridge.shutdown(wait=False)


class TestDeployScriptValidation(unittest.TestCase):
    def test_bash_syntax_and_readonly_modes(self) -> None:
        script = THIS_DIR / "venus_rtx5090_deploy.sh"
        self.assertTrue(script.exists(), "venus_rtx5090_deploy.sh missing")

        syn = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syn.returncode, 0, f"bash -n failed: {syn.stderr}")

        chk = subprocess.run(
            [
                str(script),
                "--model",
                "omni",
                "--precision",
                "fp8",
                "--fusen-bridge",
                "http://100.83.207.2:18497",
                "--check-vram",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, f"--check-vram failed: {chk.stderr}")
        self.assertIn("inclusionAI/Realtime-Venus-Omni", chk.stdout)
        self.assertIn("Protected services check", chk.stdout)

        dry = subprocess.run(
            [
                str(script),
                "--model",
                "audio",
                "--precision",
                "bf16",
                "--fusen-bridge",
                "http://100.83.207.2:18497",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, f"--dry-run failed: {dry.stderr}")
        self.assertIn("VENUS_FUSEN_BRIDGE_URL=http://100.83.207.2:18497", dry.stdout)
        self.assertIn("Dry-run complete", dry.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
