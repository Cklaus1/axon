#!/usr/bin/env python3
"""Unit tests for Pillar 1 Production Hot-Path Cutovers (#201, #204-#206, #208-#210)."""
from __future__ import annotations

import json
import math
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fusen_router as fr
import hotpath_cutover_p201_210 as p1


class Test201RustFrontProxyCutover(unittest.TestCase):
    def test_systemd_units_and_validation(self) -> None:
        cut = p1.RustFrontProxyCutover()
        u_front = cut.generate_systemd_unit(unix=True)
        u_py = cut.generate_python_upstream_unit()
        self.assertEqual(cut.validate_systemd_unit(u_front), [])
        self.assertEqual(cut.validate_systemd_unit(u_py), [])
        self.assertIn("18496", u_front)
        self.assertIn("python.sock", u_front)
        args = cut.generate_proxy_args(unix=True)
        self.assertTrue(len(args) >= 2)
        rd = cut.check_readiness(timeout_s=0.1)
        self.assertIn("binary_present", rd)


class Test204AstSurgicalSlicer(unittest.TestCase):
    def test_slices_old_large_file_read_over_55_pct(self) -> None:
        slicer = p1.AstSurgicalSlicerMiddleware(line_threshold=400, min_age_turns=2, enabled=True)
        lines = []
        for i in range(60):
            lines.append(f"def helper_{i}(x: int) -> int:")
            for j in range(9):
                lines.append(f"    v_{j} = x + {i * 10 + j}  # filler computation line")
            lines.append("    return v_8")
        big_file = "\n".join(lines)  # 660 lines
        self.assertGreater(len(lines), 400)
        messages = [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": big_file}]},
            {"role": "assistant", "content": "Looking at helper_10"},
            {"role": "user", "content": "next turn 1"},
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": "next turn 2"},
            {"role": "assistant", "content": "still working"},
            {"role": "user", "content": "latest turn"},
        ]
        res = slicer.process(messages)
        self.assertTrue(res["sliced"])
        self.assertGreater(res["tokens_saved"], 0)
        orig_tok = slicer.estimate_tokens(big_file)
        new_text = res["messages"][0]["content"][0]["content"]
        new_tok = slicer.estimate_tokens(new_text)
        reduction = 1.0 - (new_tok / max(orig_tok, 1))
        self.assertGreater(reduction, 0.55, f"expected >55% token reduction, got {reduction:.2%}")
        self.assertIn("def helper_0", new_text)


class Test205FusenPlanMode(unittest.TestCase):
    def test_turn1_frontier_turn2_local_and_escalation(self) -> None:
        self.assertTrue(p1.FusenPlanSessionManager.is_plan_mode("fusen-plan"))
        self.assertTrue(p1.FusenPlanSessionManager.is_plan_mode("claude-fusen-plan"))
        self.assertEqual(fr.parse_fusen_mode("fusen-plan"), "plan")
        self.assertEqual(fr.parse_fusen_mode("claude-fusen-plan"), "plan")

        mgr = p1.FusenPlanSessionManager(
            planner=lambda prompt, ctx: "1. Edit a.py\n2. Run tests",
            executor=lambda prompt, ctx: "local-exec-ok",
            verifier=lambda ctx: (ctx.get("turn", 2) != 3, "verify-fail-on-3"),
        )
        t1 = mgr.run_turn("s1", 1, "Add feature X")
        self.assertEqual(t1["target"], "frontier")

        t2 = mgr.run_turn("s1", 2, "Execute step 1")
        self.assertEqual(t2["target"], "local")
        self.assertFalse(t2["escalated"])

        t3 = mgr.run_turn("s1", 3, "Execute step 2")
        self.assertTrue(t3["escalated"])

    def test_router_select_target_plan_mode(self) -> None:
        eng = fr.FusenRouterEngine()
        plan1 = eng.select_target("fusen-plan", {"model": "fusen-plan", "messages": [{"role": "user", "content": "Plan this"}]}, "Plan this")
        self.assertEqual(plan1["mode"], "plan")
        self.assertEqual(plan1["plan_target"], "frontier")
        self.assertTrue(plan1["allow_cloud"])

        plan2 = eng.select_target(
            "fusen-plan",
            {
                "model": "fusen-plan",
                "messages": [
                    {"role": "user", "content": "Plan this"},
                    {"role": "assistant", "content": "1. Do X"},
                    {"role": "user", "content": "Execute step 1"},
                ],
            },
            "Execute step 1",
        )
        self.assertEqual(plan2["mode"], "plan")
        self.assertEqual(plan2["plan_target"], "local")
        self.assertFalse(plan2["allow_cloud"])


class Test206AudioMelSidecar(unittest.TestCase):
    def test_ephemeral_http_healthz_and_mel(self) -> None:
        svc = p1.AudioMelSidecarService(binary_path="/nonexistent/axon-audio-mel", port=0)
        self.assertEqual(svc.validate_systemd_unit(), [])
        port = svc.start()
        try:
            self.assertGreater(port, 0)
            hz = svc.healthz()
            self.assertEqual(hz.get("status"), "ok")
            samples = [math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(1600)]
            mel = svc.mel(samples)
            self.assertIn("n_frames", mel)
            self.assertGreater(mel["n_frames"], 0)
        finally:
            svc.stop()


class Test208DynamicCacheTtlUpgrader(unittest.TestCase):
    def test_upgrades_only_after_6_turns_or_10_min(self) -> None:
        up = p1.DynamicCacheTtlUpgrader(max_turns=6, max_elapsed_s=600.0, enabled=True)
        self.assertFalse(up.should_upgrade(turns=6, elapsed_s=100.0))
        self.assertTrue(up.should_upgrade(turns=7, elapsed_s=100.0))
        self.assertTrue(up.should_upgrade(turns=2, elapsed_s=601.0))

        body = {
            "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "hi"}],
        }
        same = up.upgrade_body(body, turns=4, elapsed_s=60.0)
        self.assertNotIn("ttl", same["system"][0]["cache_control"])
        upgraded = up.upgrade_body(body, turns=7, elapsed_s=60.0)
        self.assertEqual(upgraded["system"][0]["cache_control"].get("ttl"), "1h")


class Test209LocalPreCompactor(unittest.TestCase):
    def test_compacts_above_140k_preserving_system_and_tail(self) -> None:
        comp = p1.LocalPreCompactorMiddleware(char_threshold=140_000, keep_recent_turns=4, enabled=True)
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + ("x" * 16_000)} for i in range(12)]
        body = {"system": "SYS_KEEP", "messages": msgs}
        self.assertGreater(comp.prompt_chars(body), 140_000)
        res = comp.maybe_compact(body)
        self.assertTrue(res["compacted"])
        new_body = res["body"]
        self.assertEqual(new_body["system"], "SYS_KEEP")
        self.assertLess(comp.prompt_chars(new_body), comp.prompt_chars(body))
        self.assertEqual(new_body["messages"][-4:], msgs[-4:])


class Test210MultiheadDecisionClient(unittest.TestCase):
    def test_single_multihead_rpc_replaces_4_calls(self) -> None:
        calls: list[str] = []

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                calls.append(self.path)
                ln = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(ln)
                out = json.dumps({
                    "triage": "local_ok",
                    "safety_ok": True,
                    "should_escalate": False,
                    "verified": True,
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            cli = p1.MultiheadDecisionClient(base_url=f"http://127.0.0.1:{port}", enabled=True)
            res = cli.decide("Is this edit safe?")
            self.assertEqual(len(calls), 1)
            self.assertIn("decide_multihead", calls[0])
            self.assertTrue(res["safety_ok"])
            self.assertFalse(res["should_escalate"])
            self.assertTrue(res["verified"])
            self.assertIn("latency_ms", res)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
