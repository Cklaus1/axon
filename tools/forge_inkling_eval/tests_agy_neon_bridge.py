#!/usr/bin/env python3
"""
Unit + live integration tests for `agy_neon_bridge.py` and `fusen_router.py`
`/v1/fusen/escalate_agy` + `fusen-max` local-failure>=2 Neon escalation.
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

import agy_neon_bridge as anb  # noqa: E402


def _post(url: str, payload: dict, headers: dict | None = None, timeout: float = 90.0) -> tuple[int, dict, dict]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.status), json.loads(r.read().decode("utf-8")), {k.lower(): v for k, v in r.headers.items()}


class TestAgyNeonBridge(unittest.TestCase):
    def test_prompt_builder_and_health(self) -> None:
        bridge = anb.AgyNeonBridge()
        h = bridge.health()
        self.assertTrue(h["ok"])
        self.assertIn(h["active_backend"], ("google-antigravity-sdk", "agy-cli"))
        p = anb.build_escalation_prompt("Fix lifetime bug", context="attempt 1 failed", reason="local_failed_2x")
        self.assertIn("local_failed_2x", p)
        self.assertIn("attempt 1 failed", p)

    def test_mcp_stdio_initialize_list_and_status(self) -> None:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "agy_bridge_status", "arguments": {}}},
        ]
        py_bin = "/home/cklaus/.venvs/agy-bridge/bin/python" if Path("/home/cklaus/.venvs/agy-bridge/bin/python").is_file() else sys.executable
        proc = subprocess.run(
            [py_bin, str(HERE / "agy_neon_bridge.py"), "--mcp"],
            input="\n".join(json.dumps(r) for r in reqs) + "\n",
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        by_id = {m["id"]: m for m in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip())}
        self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "agy-neon-bridge")
        names = {t["name"] for t in by_id[2]["result"]["tools"]}
        self.assertEqual(names, {"agy_escalate", "agy_bridge_status"})
        st = json.loads(by_id[3]["result"]["content"][0]["text"])
        self.assertTrue(st["ok"])
        self.assertTrue(st["sdk_installed"])

    def test_live_fusen_escalate_agy_endpoint(self) -> None:
        code, res, hdrs = _post(
            "http://127.0.0.1:18496/v1/fusen/escalate_agy",
            {
                "prompt": "Reply with exactly one word: BRIDGE_NEON_OK",
                "reason": "unit_test_smoke",
                "effort": "low",
                "timeout_s": 60,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertIn("BRIDGE_NEON_OK", res["response"])
        self.assertEqual(hdrs.get("x-fusen-tier"), "tier_3_agy_neon")

    def test_live_fusen_max_local_failures_triggers_agy_neon(self) -> None:
        code, res, hdrs = _post(
            "http://127.0.0.1:18496/v1/messages",
            {
                "model": "fusen-max",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Reply with exactly one word: ESCALATED_NEON"}],
            },
            headers={"X-Fusen-Local-Failures": "2", "X-Fusen-Agy-Effort": "low"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(hdrs.get("x-fusen-tier"), "tier_3_agy_neon")
        self.assertEqual(hdrs.get("x-fusen-target-model"), "gemini-4-neon")
        txt = "".join(b.get("text", "") for b in res.get("content", []) if isinstance(b, dict))
        self.assertIn("ESCALATED_NEON", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
