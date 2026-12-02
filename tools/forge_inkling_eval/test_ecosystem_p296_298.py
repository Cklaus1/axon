#!/usr/bin/env python3
"""Tests for #296 contract canary, #297 self-healing watchdog, #298 KG memory."""

from __future__ import annotations

import http.server
import json
import os
import socket
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import contract_canary_p296 as c296          # noqa: E402
import systemd_watchdog_p297 as c297          # noqa: E402
import kg_memory_consolidator_p298 as c298    # noqa: E402


# ==========================================================================
# helpers
# ==========================================================================

class Handler(http.server.BaseHTTPRequestHandler):
    routes = {}
    delay_ms = 0.0
    code = 200

    def log_message(self, *args, **kwargs):
        pass

    def _respond(self, payload=b"{}"):
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        body = payload
        if callable(self.routes.get("__body__")):
            body = self.routes["__body__"](self.path)
        self.send_response(self.routes.get("__code__", self.code))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._respond(self.routes.get(self.path, b'{"ok":true}'))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length:
            self.rfile.read(length)
        self._respond(self.routes.get(self.path, b'{"ok":true}'))


def serve(routes, delay_ms=0.0, code=200):
    handler = type("Bound", (Handler,), {
        "routes": routes, "delay_ms": delay_ms, "code": code,
    })
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, "http://127.0.0.1:%d" % port


# ==========================================================================
# #296
# ==========================================================================

class TestContractCanary(unittest.TestCase):

    def setUp(self):
        self.servers = []

    def tearDown(self):
        for srv in self.servers:
            srv.shutdown()
            srv.server_close()
        self.servers = []

    def _start(self, routes, delay_ms=0.0, code=200):
        srv, base = serve(routes, delay_ms, code)
        self.servers.append(srv)
        return base

    def _config(self, healthy=True, delay_ms=0.0):
        metrics = (b"gateway_requests_total{status=\"5xx\"} 0\n"
                   b"gateway_requests_total{status=\"2xx\"} 412\n" if healthy
                   else b"gateway_requests_total{status=\"5xx\"} 7\n")
        routes = {
            "/health": b'{"status":"ok"}',
            "/__gateway/metrics": metrics,
            "/health_fusen": b'{"status":"ok"}',
            "/v1/fusen/stats": b'{"turns":12}',
            "/v1/chat/completions": b'{"choices":[]}',
            "/v1/fusen/decide": b'{"tier":"tier1"}',
            "/v1/fusen/decide_multihead": b'{"tier":"cere"}',
        }
        return {
            "loopgate_base": self._start(dict(routes)),
            "fusen_base": self._start({k: v for k, v in routes.items()
                                       if k in ("/health", "/v1/fusen/stats", "/v1/chat/completions")},
                                      delay_ms=delay_ms),
            "weightlab_base": self._start({k: v for k, v in routes.items()
                                           if k.startswith("/v1/fusen/decide")}),
            "micode_binary": "definitely-not-a-real-binary-xyz",
            "fast_verifier_binary": "definitely-not-a-real-binary-xyz",
            "fast_verifier_wasm": "",
            "sla": {"ttft_ms": 100.0, "weightlab_ms": 30.0, "fast_verify_ms": 5.0, "http_ms": 2000.0},
            "timeout_s": 4.0,
            "ttft_samples": 2,
        }

    def test_all_contracts_pass(self):
        report = c296.run_contract_canary(self._config())
        self.assertTrue(report["ok"], json.dumps(report["failed"]))
        self.assertEqual(report["total"], len(report["checks"]))
        names = {c["name"] for c in report["checks"]}
        for expected in ("loopgate.health", "loopgate.metrics_5xx", "fusen.health",
                         "fusen.stats", "fusen.ttft", "weightlab.decide",
                         "tier0.fast_verify", "micode.version"):
            self.assertIn(expected, names)
        micode = [c for c in report["checks"] if c["name"] == "micode.version"][0]
        self.assertEqual(micode["status"], "skip")

    def test_sla_breach_detected_on_slow_weightlab(self):
        cfg = self._config()
        for srv in self.servers:
            srv.shutdown()
        self.servers = []
        slow = self._start({"/v1/fusen/decide": b"{}", "/v1/fusen/decide_multihead": b"{}"},
                           delay_ms=120.0)
        cfg["weightlab_base"] = slow
        report = c296.run_contract_canary(cfg)
        self.assertFalse(report["ok"])
        self.assertIn("weightlab.decide", report["failed"])
        wl = [c for c in report["checks"] if c["name"] == "weightlab.decide"][0]
        self.assertEqual(wl["status"], "fail")
        self.assertGreater(wl["value"], 30.0)

    def test_5xx_breach_detected(self):
        cfg = self._config(healthy=False)
        report = c296.run_contract_canary(cfg)
        self.assertFalse(report["ok"])
        self.assertIn("loopgate.metrics_5xx", report["failed"])

    def test_dead_endpoints_fail_not_raise(self):
        cfg = self._config()
        cfg["loopgate_base"] = "http://127.0.0.1:1"
        cfg["fusen_base"] = "http://127.0.0.1:1"
        cfg["weightlab_base"] = "http://127.0.0.1:1"
        report = c296.run_contract_canary(cfg)
        self.assertFalse(report["ok"])
        self.assertTrue(report["failed"])
        self.assertTrue(all(c["status"] in ("pass", "fail", "skip") for c in report["checks"]))

    def test_http_500_counts_as_breach(self):
        cfg = self._config()
        for srv in self.servers:
            srv.shutdown()
        self.servers = []
        cfg["loopgate_base"] = self._start({"/__gateway/metrics": b"x"}, code=500)
        report = c296.run_contract_canary(cfg)
        self.assertIn("loopgate.metrics_5xx", report["failed"])

    def test_ledger_written_as_jsonl(self):
        cfg = self._config()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "nested", "contract_canary.jsonl")
            for _ in range(3):
                report = c296.run_contract_canary(cfg)
                self.assertTrue(c296.write_ledger(report, path))
            lines = Path(path).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            for line in lines:
                rec = json.loads(line)
                self.assertIn("checks", rec)
                self.assertIn("iso", rec)
                self.assertIsInstance(rec["ok"], bool)

    def test_cli_once_and_json_and_systemd_unit(self):
        cfg_path = None
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "cfg.json")
            ledger = os.path.join(td, "led.jsonl")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(self._config(), fh)
            rc = c296.main(["--once", "--json", "--config", cfg_path, "--write-ledger", ledger])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(ledger))
            rc = c296.main(["--once", "--config", cfg_path, "--write-ledger", ledger, "--iterations", "1"])
            self.assertEqual(rc, 0)
            rc = c296.main(["--print-systemd-unit", "--write-ledger", ledger])
            self.assertEqual(rc, 0)

    def test_systemd_unit_content(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c296.print_systemd_unit("/var/lib/axon-forge/telemetry/contract_canary.jsonl")
        text = buf.getvalue()
        for needle in ("[Unit]", "[Service]", "[Timer]", "ExecStart=", "OnUnitActiveSec=5min",
                       "contract_canary.jsonl"):
            self.assertIn(needle, text)

    def test_interval_loop_iterations(self):
        cfg_path = None
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "cfg.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(self._config(), fh)
            t0 = time.time()
            rc = c296.main(["--interval", "0.05", "--iterations", "2", "--config", cfg_path,
                            "--write-ledger", os.path.join(td, "l.jsonl")])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(time.time() - t0, 0.05)


# ==========================================================================
# #297
# ==========================================================================

class TestSdNotify(unittest.TestCase):

    def setUp(self):
        self._old = os.environ.pop("NOTIFY_SOCKET", None)

    def tearDown(self):
        if self._old is not None:
            os.environ["NOTIFY_SOCKET"] = self._old
        else:
            os.environ.pop("NOTIFY_SOCKET", None)

    def test_noop_when_unset(self):
        self.assertFalse(c297.sd_notify("READY=1"))
        self.assertFalse(c297.sd_notify("READY=1", debug=True))

    def test_filesystem_socket_receives_ready_and_watchdog(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "notify")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            srv.bind(path)
            srv.settimeout(3.0)
            os.environ["NOTIFY_SOCKET"] = path
            self.assertTrue(c297.sd_notify("READY=1"))
            self.assertEqual(srv.recv(256).decode(), "READY=1")
            self.assertTrue(c297.sd_notify("WATCHDOG=1"))
            self.assertEqual(srv.recv(256).decode(), "WATCHDOG=1")
            self.assertTrue(c297.sd_notify("STATUS=draining: 0 in flight"))
            self.assertEqual(srv.recv(256).decode(), "STATUS=draining: 0 in flight")
            srv.close()

    def test_abstract_socket(self):
        name = "\x00axon-test-notify-%d" % os.getpid()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            srv.bind(name)
        except OSError:
            self.skipTest("abstract sockets unavailable")
        srv.settimeout(3.0)
        os.environ["NOTIFY_SOCKET"] = "@axon-test-notify-%d" % os.getpid()
        try:
            self.assertTrue(c297.sd_notify("READY=1"))
            self.assertEqual(srv.recv(256).decode(), "READY=1")
        finally:
            srv.close()

    def test_bad_socket_is_clean_failure(self):
        os.environ["NOTIFY_SOCKET"] = "/nonexistent/dir/notify.sock"
        self.assertFalse(c297.sd_notify("READY=1"))


class TestInFlightTracker(unittest.TestCase):

    def test_counts_and_context_manager(self):
        t = c297.InFlightTracker()
        self.assertEqual(t.in_flight, 0)
        with t.turn():
            self.assertEqual(t.in_flight, 1)
            with t.turn():
                self.assertEqual(t.in_flight, 2)
        self.assertEqual(t.in_flight, 0)

    def test_exception_still_decrements(self):
        t = c297.InFlightTracker()
        with self.assertRaises(RuntimeError):
            with t.turn():
                raise RuntimeError("boom")
        self.assertEqual(t.in_flight, 0)

    def test_wait_idle_blocks_until_drained(self):
        t = c297.InFlightTracker()
        t._begin()
        released = []

        def finish():
            time.sleep(0.15)
            t._end()
            released.append(True)

        th = threading.Thread(target=finish, daemon=True)
        th.start()
        self.assertTrue(t.wait_idle(timeout=5.0))
        th.join(timeout=2.0)
        self.assertEqual(t.in_flight, 0)
        self.assertTrue(released)

    def test_wait_idle_times_out(self):
        t = c297.InFlightTracker()
        t._begin()
        try:
            self.assertFalse(t.wait_idle(timeout=0.1))
        finally:
            t._end()


class TestPercentile(unittest.TestCase):

    def test_empty_and_single(self):
        self.assertEqual(c297.percentile([], 99), 0.0)
        self.assertEqual(c297.percentile([7.5], 99), 7.5)

    def test_p99_tracks_tail(self):
        vals = [10.0] * 98 + [900.0] * 2
        self.assertGreater(c297.percentile(vals, 99), 100.0)
        self.assertLess(c297.percentile([10.0] * 100, 99), 11.0)

    def test_latency_window_rolls(self):
        w = c297.LatencyWindow(maxlen=4)
        for v in (1, 2, 3, 4, 5):
            w.record(v)
        self.assertEqual(len(w), 4)
        self.assertGreaterEqual(w.p99(), 4)


class TestSelfHealingWatchdog(unittest.TestCase):

    def _wd(self, **kw):
        exits = []
        notes = []
        opts = dict(max_rss_mb=1.0, max_p99_ms=1.0, consecutive_breaches=3,
                    sample_interval_s=0.02, drain_timeout_s=2.0, poll_s=0.01,
                    exit_fn=lambda: exits.append(True),
                    notify_fn=lambda s: (notes.append(s), True)[1],
                    log_fn=lambda m: None)
        opts.update(kw)
        wd = c297.SelfHealingWatchdog(**opts)
        return wd, exits, notes

    def test_heartbeats_emitted(self):
        wd, exits, notes = self._wd(max_rss_mb=1e9, max_p99_ms=1e9)
        wd.start()
        time.sleep(0.12)
        wd.stop()
        self.assertGreaterEqual(wd.heartbeats, 2)
        self.assertIn("READY=1", notes)
        self.assertIn("WATCHDOG=1", notes)
        self.assertFalse(wd.restart_triggered)
        self.assertEqual(exits, [])

    def test_rss_breach_triggers_drained_restart(self):
        wd, exits, notes = self._wd(max_rss_mb=0.0001, max_p99_ms=1e9)
        wd.start()
        deadline = time.time() + 5.0
        while not wd.restart_triggered and time.time() < deadline:
            time.sleep(0.02)
        wd.stop()
        self.assertTrue(wd.degraded)
        self.assertTrue(wd.restart_triggered)
        self.assertEqual(exits, [True])
        self.assertEqual(wd.tracker.in_flight, 0)
        self.assertIn("STOPPING=1", notes)

    def test_zero_drop_waits_for_in_flight_turn(self):
        wd, exits, notes = self._wd(max_rss_mb=0.0001, max_p99_ms=1e9)
        wd.tracker._begin()  # a turn is in flight before we even start
        wd.start()
        time.sleep(0.35)
        self.assertGreaterEqual(wd.breaches, 3, "should have breached by now")
        self.assertTrue(wd.degraded)
        self.assertFalse(wd.restart_triggered)
        self.assertEqual(exits, [], "must NOT restart while a turn is in flight")
        self.assertEqual(wd.tracker.in_flight, 1)

        released = []

        def finish():
            time.sleep(0.15)
            wd.tracker._end()
            released.append(True)

        th = threading.Thread(target=finish, daemon=True)
        th.start()
        deadline = time.time() + 5.0
        while not wd.restart_triggered and time.time() < deadline:
            time.sleep(0.02)
        th.join(timeout=2.0)
        wd.stop()
        self.assertTrue(wd.restart_triggered, "restart should fire once drained")
        self.assertEqual(exits, [True])
        self.assertEqual(wd.tracker.in_flight, 0)
        self.assertTrue(released)

    def test_p99_breach_triggers_restart(self):
        wd, exits, _notes = self._wd(max_rss_mb=1e9, max_p99_ms=1.0)
        for _ in range(6):
            wd.latency.record(500.0)
        wd.record_sample()
        wd.record_sample()
        self.assertFalse(wd.restart_triggered)
        wd.record_sample()
        self.assertTrue(wd.degraded)
        self.assertTrue(wd.trigger_restart())
        self.assertEqual(exits, [True])

    def test_breaches_reset_on_healthy_sample(self):
        wd, exits, _ = self._wd(max_rss_mb=0.0001, max_p99_ms=1e9, consecutive_breaches=3)
        for _ in range(2):
            wd.record_sample()
        self.assertEqual(wd.breaches, 2)
        wd.max_rss_mb = 1e9
        wd.record_sample()
        self.assertEqual(wd.breaches, 0)
        self.assertFalse(wd.degraded)

    def test_trigger_restart_is_idempotent(self):
        wd, exits, _ = self._wd(max_rss_mb=1e9, max_p99_ms=1e9)
        self.assertTrue(wd.trigger_restart())
        self.assertFalse(wd.trigger_restart())
        self.assertEqual(exits, [True])
        self.assertEqual(wd.exit_calls, 1)

    def test_drain_timeout_refuses_restart(self):
        wd, exits, _ = self._wd(max_rss_mb=1e9, max_p99_ms=1e9, drain_timeout_s=0.1)
        wd.tracker._begin()
        try:
            self.assertFalse(wd.trigger_restart())
        finally:
            wd.tracker._end()
        self.assertEqual(exits, [])
        self.assertFalse(wd.restart_triggered)

    def test_turn_context_records_latency_and_inflight(self):
        wd, _exits, _ = self._wd(max_rss_mb=1e9, max_p99_ms=1e9)
        with wd.turn():
            self.assertEqual(wd.tracker.in_flight, 1)
            time.sleep(0.01)
        self.assertEqual(wd.tracker.in_flight, 0)
        self.assertEqual(len(wd.latency), 1)
        self.assertGreater(wd.latency.p99(), 0.0)

    def test_snapshot_shape(self):
        wd, _, _ = self._wd(max_rss_mb=1e9, max_p99_ms=1e9)
        snap = wd.snapshot()
        for key in ("degraded", "breaches", "in_flight", "p99_ms", "rss_mb",
                    "heartbeats", "restart_triggered"):
            self.assertIn(key, snap)

    def test_read_rss_self_is_positive(self):
        self.assertGreater(c297.read_rss_mb(), 0.0)
        self.assertGreater(c297.read_rss_bytes(), 0.0)

    def test_cli_check_services_json(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rows, ok = c297.check_services(("axon-fusen-router",), as_json=True)
        self.assertEqual(len(rows), 1)
        self.assertIn("service", rows[0])
        self.assertIsInstance(ok, bool)
        json.loads(buf.getvalue().strip())

    def test_cli_main_check_services(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = c297.main(["--check-services", "--services", "axon-fusen-router"])
        self.assertIn(rc, (0, 1))
        self.assertIn("SERVICE", buf.getvalue())


# ==========================================================================
# #298
# ==========================================================================

MD_SAMPLE = """\
# Ops Notes

NEVER touch executor/ — it is owned by the scheduler team.
NEVER touch evo during 07:25Z-09:55Z while the federated worker runs.
MUST NOT restart the router mid-turn.

- GPU 1 cere-t4 -> :18307
- weightlab listens on :18495
- fusen-router binds to :18496
- loopgate on :3456

- **tier0_verifier**: axon-fusen-fast wasm micro-verifier
- **default_route**: tier1 -> cere-t4
- **fallback_route**: cere -> gemini-flash

Verified paths: crates/axon-core/src/interp.rs and tools/forge_inkling_eval/fusen_router.py
"""

JSONL_SAMPLE = """\
{"subject": "GPU 2 cere-t4", "predicate": "service_port", "object": ":18308", "confidence": 0.9, "evidence_count": 4, "source": "session"}
{"subject": "GPU 2 cere-t4", "predicate": "service_port", "object": ":18308", "confidence": 0.9, "evidence_count": 3, "source": "session2"}
{"tier": "tier1", "target": "cere-t4", "ts": 1}
{"tier": "tier1", "target": "cere-t4", "ts": 2}
{"not_json_at_all"
"""


class TestKGExtraction(unittest.TestCase):

    def test_safety_facts_extracted_with_high_confidence(self):
        facts = c298.extract_facts_from_text(MD_SAMPLE, "ops.md")
        safety = [f for f in facts if f.predicate == c298.PRED_SAFETY]
        self.assertGreaterEqual(len(safety), 3)
        objs = " | ".join(f.object.lower() for f in safety)
        self.assertIn("executor/", objs)
        self.assertIn("evo", objs)
        self.assertIn("07:25z", objs.replace(" ", ""))
        self.assertTrue(all(f.confidence >= 0.9 for f in safety))

    def test_service_ports_extracted(self):
        facts = c298.extract_facts_from_text(MD_SAMPLE, "ops.md")
        ports = {(f.subject.lower(), f.object) for f in facts if f.predicate == c298.PRED_PORT}
        self.assertIn(("gpu 1 cere-t4", ":18307"), ports)
        self.assertIn(("weightlab", ":18495"), ports)
        self.assertIn(("fusen-router", ":18496"), ports)

    def test_paths_and_routing_and_config(self):
        facts = c298.extract_facts_from_text(MD_SAMPLE, "ops.md")
        preds = {f.predicate for f in facts}
        self.assertIn(c298.PRED_PATH, preds)
        self.assertIn(c298.PRED_ROUTE, preds)
        self.assertIn(c298.PRED_CONFIG, preds)
        paths = {f.object for f in facts if f.predicate == c298.PRED_PATH}
        self.assertIn("crates/axon-core/src/interp.rs", paths)

    def test_jsonl_explicit_and_routing_rows(self):
        facts = c298.extract_facts_from_jsonl(JSONL_SAMPLE, "sess.jsonl")
        ports = [f for f in facts if f.predicate == c298.PRED_PORT]
        self.assertTrue(ports)
        self.assertEqual(ports[0].evidence_count, 4)
        routes = [f for f in facts if f.predicate == c298.PRED_ROUTE]
        self.assertGreaterEqual(len(routes), 2)

    def test_malformed_jsonl_line_does_not_raise(self):
        facts = c298.extract_facts_from_jsonl('{"a": 1}\nnot json\n{"subject":"x","predicate":"p","object":"y"}\n', "s")
        self.assertTrue(any(f.subject == "x" for f in facts))


class TestKGConsolidation(unittest.TestCase):

    def test_dedup_merges_evidence_and_confidence(self):
        facts = [
            c298.Fact("gpu 1 cere-t4", c298.PRED_PORT, ":18307", 0.6, 1, "a.md"),
            c298.Fact("GPU 1 cere-t4", c298.PRED_PORT, ":18307", 0.9, 2, "b.md"),
        ]
        merged = c298.consolidate(facts)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].evidence_count, 3)
        self.assertAlmostEqual(merged[0].confidence, 0.9)
        self.assertIn("a.md", merged[0].source)
        self.assertIn("b.md", merged[0].source)

    def test_safety_priority_outranks_frequency(self):
        facts = [
            c298.Fact("router", c298.PRED_PORT, ":18496", 0.9, 50, "a.md"),
            c298.Fact("repo", c298.PRED_SAFETY, "NEVER touch executor/", 0.95, 1, "a.md"),
        ]
        ranked = c298.rank(facts)
        self.assertEqual(ranked[0].predicate, c298.PRED_SAFETY)

    def test_frequency_breaks_ties_within_predicate(self):
        facts = [
            c298.Fact("aaa", c298.PRED_PORT, ":1", 0.5, 1, "a.md"),
            c298.Fact("bbb", c298.PRED_PORT, ":2", 0.5, 20, "a.md"),
        ]
        ranked = c298.rank(facts)
        self.assertEqual(ranked[0].subject, "bbb")


class TestKGBudget(unittest.TestCase):

    def _many_facts(self, n=400):
        facts = []
        for i in range(n):
            facts.append(c298.Fact("svc-%04d" % i, c298.PRED_PORT, ":%d" % (20000 + i), 0.5, 1, "bulk.md"))
        facts.append(c298.Fact("repo", c298.PRED_SAFETY, "NEVER touch executor/", 0.95, 1, "CLAUDE.md"))
        return facts

    def test_strict_500_token_cap(self):
        kg = c298.build_kg(self._many_facts(400), max_tokens=500)
        self.assertTrue(kg["within_budget"])
        self.assertLessEqual(kg["token_estimate"], 500)
        self.assertLessEqual(len(kg["markdown"]), 2000)
        self.assertLess(kg["fact_count"], 401)

    def test_safety_survives_tight_budget(self):
        kg = c298.build_kg(self._many_facts(400), max_tokens=40)
        self.assertTrue(kg["within_budget"])
        preds = {f["predicate"] for f in kg["facts"]}
        self.assertIn(c298.PRED_SAFETY, preds)

    def test_custom_max_tokens_respected(self):
        for cap in (50, 120, 500, 1000):
            kg = c298.build_kg(self._many_facts(300), max_tokens=cap)
            self.assertLessEqual(kg["token_estimate"], cap, "cap %d" % cap)

    def test_empty_facts_still_valid(self):
        kg = c298.build_kg([], max_tokens=500)
        self.assertEqual(kg["fact_count"], 0)
        self.assertTrue(kg["within_budget"])
        self.assertIn("sha256:", kg["markdown"])


class TestKGDeterminism(unittest.TestCase):

    def test_content_hash_is_order_independent(self):
        a = [c298.Fact("s1", c298.PRED_PORT, ":1", 0.5, 1, "x"),
             c298.Fact("s2", c298.PRED_SAFETY, "NEVER do it", 0.9, 1, "x")]
        b = list(reversed(a))
        self.assertEqual(c298.content_hash(a), c298.content_hash(b))

    def test_idempotent_markdown_and_hash(self):
        facts = c298.extract_facts_from_text(MD_SAMPLE, "ops.md")
        kg1 = c298.build_kg(list(facts), 500)
        kg2 = c298.build_kg(list(reversed(facts)), 500)
        self.assertEqual(kg1["content_sha256"], kg2["content_sha256"])
        self.assertEqual(kg1["markdown"], kg2["markdown"])

    def test_hash_changes_when_facts_change(self):
        facts = c298.extract_facts_from_text(MD_SAMPLE, "ops.md")
        kg1 = c298.build_kg(list(facts), 500)
        facts.append(c298.Fact("repo", c298.PRED_SAFETY, "NEVER force push to main", 0.95, 1, "x"))
        kg2 = c298.build_kg(facts, 500)
        self.assertNotEqual(kg1["content_sha256"], kg2["content_sha256"])


class TestKGEndToEnd(unittest.TestCase):

    def test_consolidate_sources_and_write_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "CLAUDE.md").write_text(MD_SAMPLE, encoding="utf-8")
            (src / "DAILY_TREND_DIGEST.md").write_text(
                "NEVER touch evo during 07:25Z-09:55Z.\n- GPU 3 cere-t5 -> :18309\n", encoding="utf-8")
            (src / "fusen_routing.jsonl").write_text(JSONL_SAMPLE, encoding="utf-8")
            (src / "PIPELINE_HEALTH_REPORT.md").write_text(
                "- **loopgate**: :3456 healthy\n", encoding="utf-8")
            out = Path(td) / "out"

            kg = c298.consolidate_sources(
                [str(src / "CLAUDE.md"), str(src / "DAILY_TREND_DIGEST.md"),
                 str(src / "PIPELINE_HEALTH_REPORT.md"), str(src / "fusen_routing.jsonl"),
                 str(src / "missing.md")],
                max_tokens=500)
            self.assertGreater(kg["fact_count"], 5)
            self.assertTrue(kg["within_budget"])
            self.assertEqual(len(kg["sources_read"]), 4)
            self.assertEqual(len(kg["sources_requested"]), 5)

            written = c298.write_outputs(kg, str(out), "both")
            self.assertTrue(os.path.isfile(written["json"]))
            self.assertTrue(os.path.isfile(written["md"]))
            payload = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["content_sha256"], kg["content_sha256"])
            self.assertNotIn("markdown", payload)
            md = Path(written["md"]).read_text(encoding="utf-8")
            self.assertEqual(md, kg["markdown"])
            self.assertLessEqual(c298.estimate_tokens(md), 500)

            # idempotent: re-running produces byte-identical files
            kg2 = c298.consolidate_sources(
                [str(src / "CLAUDE.md"), str(src / "DAILY_TREND_DIGEST.md"),
                 str(src / "PIPELINE_HEALTH_REPORT.md"), str(src / "fusen_routing.jsonl")],
                max_tokens=500)
            self.assertEqual(kg2["content_sha256"], kg["content_sha256"])
            c298.write_outputs(kg2, str(out), "both")
            self.assertEqual(Path(written["md"]).read_text(encoding="utf-8"), md)

    def test_directory_source_walk(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "s"
            (src / "nested").mkdir(parents=True)
            (src / "a.md").write_text(MD_SAMPLE, encoding="utf-8")
            (src / "nested" / "b.jsonl").write_text(JSONL_SAMPLE, encoding="utf-8")
            (src / "ignore.bin").write_text("nothing here", encoding="utf-8")
            kg = c298.consolidate_sources([str(src)], 500)
            self.assertGreater(kg["fact_count"], 3)
            self.assertEqual(len(kg["sources_read"]), 2)

    def test_cli_main(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "CLAUDE.md"
            src.write_text(MD_SAMPLE, encoding="utf-8")
            out = Path(td) / "out"
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                rc = c298.main(["--sources", str(src), "--out-dir", str(out),
                                "--max-tokens", "500", "--format", "both"])
            self.assertEqual(rc, 0)
            self.assertTrue((out / "kg_memory.json").is_file())
            self.assertTrue((out / "PINNED_REPO_MEMORY.md").is_file())
            self.assertIn("sha256:", err.getvalue())

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc = c298.main(["--sources", str(src), "--out-dir", str(out), "--format", "md"])
            self.assertEqual(rc, 0)

    def test_missing_sources_do_not_crash(self):
        kg = c298.consolidate_sources(["/definitely/not/here.md"], 500)
        self.assertEqual(kg["fact_count"], 0)
        self.assertEqual(kg["sources_read"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
