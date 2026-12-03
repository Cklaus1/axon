#!/usr/bin/env python3
"""Tests for the 4 RSI measurement-gap / prefix-affinity fixes.

Run: python3 -m unittest -v tools/forge_inkling_eval/tests_rsi_gaps_and_affinity.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import fusen_router as fr  # noqa: E402
import hourly_metrics_sweep as hms  # noqa: E402
import inkling_woud_trainer as wt  # noqa: E402
import loopgate_rsi_runner as lrr  # noqa: E402


# ── 1. Session-sticky prefix-cache affinity ─────────────────────────────────
class SessionAffinityKeyTests(unittest.TestCase):
    BODY = {
        "system": "You are MiCode, a coding agent. " * 20,
        "messages": [{"role": "user", "content": "fix the failing test in foo.rs"}],
    }

    def test_fusen_header_wins(self) -> None:
        k = fr.derive_session_affinity_key(
            {"x-fusen-session-id": "S1", "x-axon-session-id": "S2", "x-micode-cwd": "/a"}, self.BODY
        )
        self.assertEqual(k, "S1")

    def test_axon_header_second(self) -> None:
        self.assertEqual(fr.derive_session_affinity_key({"x-axon-session-id": "S2", "x-micode-cwd": "/a"}, self.BODY), "S2")

    def test_header_lookup_case_insensitive(self) -> None:
        self.assertEqual(fr.derive_session_affinity_key({"X-Fusen-Session-Id": "ABC"}, self.BODY), "ABC")

    def test_micode_hash_is_16_hex_and_stable(self) -> None:
        h = {"x-micode-cwd": "/repo", "x-micode-mode": "code"}
        a = fr.derive_session_affinity_key(h, self.BODY)
        b = fr.derive_session_affinity_key(dict(h), self.BODY)
        self.assertEqual(a, b)
        self.assertRegex(a, r"^[0-9a-f]{16}$")

    def test_micode_hash_differs_by_cwd_and_mode(self) -> None:
        a = fr.derive_session_affinity_key({"x-micode-cwd": "/a", "x-micode-mode": "code"}, self.BODY)
        b = fr.derive_session_affinity_key({"x-micode-cwd": "/b", "x-micode-mode": "code"}, self.BODY)
        c = fr.derive_session_affinity_key({"x-micode-cwd": "/a", "x-micode-mode": "plan"}, self.BODY)
        self.assertEqual(len({a, b, c}), 3)

    def test_body_fallback_stable_across_later_turns(self) -> None:
        t1 = dict(self.BODY)
        t2 = {**self.BODY, "messages": self.BODY["messages"] + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]}
        k1, k2 = fr.derive_session_affinity_key({}, t1), fr.derive_session_affinity_key({}, t2)
        self.assertEqual(k1, k2)
        self.assertRegex(k1, r"^[0-9a-f]{16}$")

    def test_body_fallback_differs_for_different_first_user(self) -> None:
        other = {**self.BODY, "messages": [{"role": "user", "content": "totally different task"}]}
        self.assertNotEqual(fr.derive_session_affinity_key({}, self.BODY), fr.derive_session_affinity_key({}, other))

    def test_block_content_and_empty(self) -> None:
        body = {"system": [{"type": "text", "text": "SYS"}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
        self.assertRegex(fr.derive_session_affinity_key(None, body), r"^[0-9a-f]{16}$")
        self.assertEqual(fr.derive_session_affinity_key({}, {}), "")
        self.assertEqual(fr.derive_session_affinity_key(None, None), "")


class SessionPinTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.eng = fr.FusenRouterEngine(routing_log=tmp / "r.jsonl", memo_db=tmp / "m.sqlite")
        self.cands = ["gpu0_inkling", "megapc_5090_vllm"]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_stats_exposed_initially_zero(self) -> None:
        for k in ("prefix_affinity_hits", "prefix_affinity_misses", "prefix_affinity_hit_rate"):
            self.assertIn(k, self.eng.stats)
        self.assertEqual(self.eng.stats["prefix_affinity_hit_rate"], 0.0)

    def test_first_turn_miss_then_hits(self) -> None:
        calls: list[int] = []

        def chooser() -> str:
            calls.append(1)
            return "gpu0_inkling"

        for _ in range(4):
            self.assertEqual(self.eng.resolve_pinned_target("k", self.cands, chooser), "gpu0_inkling")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.eng.stats["prefix_affinity_misses"], 1)
        self.assertEqual(self.eng.stats["prefix_affinity_hits"], 3)
        self.assertAlmostEqual(self.eng.stats["prefix_affinity_hit_rate"], 0.75)

    def test_pin_reused_even_if_chooser_would_change(self) -> None:
        self.eng.resolve_pinned_target("k", self.cands, lambda: "megapc_5090_vllm")
        self.assertEqual(self.eng.resolve_pinned_target("k", self.cands, lambda: "gpu0_inkling"), "megapc_5090_vllm")

    def test_unhealthy_pin_repicks(self) -> None:
        self.eng.resolve_pinned_target("k", self.cands, lambda: "gpu0_inkling")
        self.eng.load_balancer.set_node_health("gpu0_inkling", False)
        got = self.eng.resolve_pinned_target("k", self.cands, lambda: "megapc_5090_vllm")
        self.assertEqual(got, "megapc_5090_vllm")
        self.assertEqual(self.eng._pin_get("k"), "megapc_5090_vllm")

    def test_overloaded_pin_repicks(self) -> None:
        self.eng.resolve_pinned_target("k", self.cands, lambda: "gpu0_inkling")
        thr = self.eng.load_balancer.overload_threshold
        with self.eng.load_balancer._lock:
            self.eng.load_balancer._state["gpu0_inkling"]["active_streams"] = thr
        self.assertFalse(self.eng.load_balancer.is_available("gpu0_inkling"))
        self.assertEqual(self.eng.resolve_pinned_target("k", self.cands, lambda: "megapc_5090_vllm"), "megapc_5090_vllm")

    def test_ttl_expiry(self) -> None:
        self.eng._pin_set("k", "gpu0_inkling", now=1000.0)
        self.assertEqual(self.eng._pin_get("k", now=1000.0 + self.eng.SESSION_PIN_TTL_S - 1), "gpu0_inkling")
        self.assertIsNone(self.eng._pin_get("k", now=1000.0 + 2 * self.eng.SESSION_PIN_TTL_S))
        self.assertNotIn("k", self.eng._session_target_pins)

    def test_constants(self) -> None:
        self.assertEqual(self.eng.SESSION_PIN_MAX, 512)
        self.assertEqual(self.eng.SESSION_PIN_TTL_S, 1800.0)

    def test_bounded_size(self) -> None:
        for i in range(700):
            self.eng._pin_set(f"k{i}", "gpu0_inkling", now=float(i) * 0.001)
        self.assertEqual(len(self.eng._session_target_pins), 512)
        self.assertNotIn("k0", self.eng._session_target_pins)
        self.assertIn("k699", self.eng._session_target_pins)

    def test_empty_key_does_not_pin_or_count(self) -> None:
        self.assertEqual(self.eng.resolve_pinned_target("", self.cands, lambda: "gpu0_inkling"), "gpu0_inkling")
        self.assertEqual(len(self.eng._session_target_pins), 0)
        self.assertEqual(self.eng.stats["prefix_affinity_misses"], 0)

    def test_select_target_local_mode_pins_without_session_header(self) -> None:
        body = {
            "system": "You are MiCode.",
            "messages": [{"role": "user", "content": "hello there"}],
        }
        hdrs = {"x-micode-cwd": "/repo", "x-micode-mode": "code"}
        for _ in range(3):
            plan = self.eng.select_target("fusen-local", body, "hello there", hdrs)
            self.assertEqual(plan["upstream"], "gpu0_inkling")
        self.assertEqual(self.eng.stats["prefix_affinity_misses"], 1)
        self.assertEqual(self.eng.stats["prefix_affinity_hits"], 2)


# ── 2. WOUD trainer -> RSI ledger ───────────────────────────────────────────
class WoudLedgerTests(unittest.TestCase):
    MANIFEST = {
        "edit_name": "woud-x",
        "adapter_weights_sha256": "ab" * 32,
        "loss_before": 2.5,
        "loss_after": 1.25,
        "train_pairs": 17,
        "parse_lora_ok": True,
    }

    def test_appends_unified_record(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            led = Path(d) / "sub" / "rsi_cycle_ledger.jsonl"
            rec = wt.append_woud_cycle_to_rsi_ledger(self.MANIFEST, led)
            rows = [json.loads(x) for x in led.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["schema"], "loopgate.rsi.cycle/1")
        self.assertEqual(row["mode"], "editswap_woud")
        self.assertEqual(row["loss_before"], 2.5)
        self.assertEqual(row["loss_after"], 1.25)
        self.assertEqual(row["adapter_sha256"], "ab" * 32)
        self.assertEqual(row["train_pairs"], 17)
        self.assertIs(row["parse_lora_ok"], True)
        self.assertEqual(row["wrong_acc"], 0)
        self.assertIs(row["promoted"], False)
        self.assertEqual(rec["mode"], "editswap_woud")

    def test_append_is_additive(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            led = Path(d) / "l.jsonl"
            wt.append_woud_cycle_to_rsi_ledger(self.MANIFEST, led)
            wt.append_woud_cycle_to_rsi_ledger({**self.MANIFEST, "promoted": True}, led)
            rows = [json.loads(x) for x in led.read_text().splitlines()]
        self.assertEqual([r["promoted"] for r in rows], [False, True])

    def test_failsoft_on_unwritable_path(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            blocker = Path(d) / "file"
            blocker.write_text("x")
            rec = wt.append_woud_cycle_to_rsi_ledger(self.MANIFEST, blocker / "ledger.jsonl")
        self.assertEqual(rec["schema"], "loopgate.rsi.cycle/1")

    def test_default_ledger_path_and_cli_flag(self) -> None:
        self.assertEqual(str(wt.DEFAULT_RSI_LEDGER), "/var/lib/axon-forge/telemetry/rsi_cycle_ledger.jsonl")
        src = (THIS_DIR / "inkling_woud_trainer.py").read_text()
        self.assertIn("--rsi-ledger", src)
        self.assertIn("append_woud_cycle_to_rsi_ledger(manifest, rsi_ledger_path)", src)


# ── 3. Loopgate health KPIs + coding-quality delta ──────────────────────────
KPIS = {
    "total_turns": 1234,
    "upstream_model_null_pct": 1.5,
    "max_tokens_truncations": 7,
    "hits_16k_output": 3,
    "prompt_cache_read_pct": 61.25,
    "permission_gate_denied": 4,
    "edit_target_not_found": 9,
    "preference_pairs_count": 42,
}


class HealthKpiTests(unittest.TestCase):
    def test_absent_script_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(lrr.collect_loopgate_health_kpis(Path(d), "2026-01-01", lambda *a, **k: self.fail("must not run")))
        self.assertIsNone(lrr.collect_loopgate_health_kpis(None, "24h", None))

    def _trainloop(self, d: str) -> Path:
        root = Path(d)
        (root / "tools").mkdir()
        (root / "tools" / "rsi-health-kpis.js").write_text("// stub")
        return root

    def test_invokes_node_with_expected_argv(self) -> None:
        seen: list[list[str]] = []

        def fake(cmd, timeout_s=None, **kw):  # noqa: ANN001
            seen.append(list(cmd))
            return {"returncode": 0, "stdout": json.dumps(KPIS), "stderr": ""}

        with tempfile.TemporaryDirectory() as d:
            root = self._trainloop(d)
            out = lrr.collect_loopgate_health_kpis(root, "2026-05-01", fake)
        self.assertEqual(out, KPIS)
        self.assertEqual(seen[0][0], "node")
        self.assertTrue(seen[0][1].endswith("tools/rsi-health-kpis.js"))
        self.assertEqual(seen[0][2:], ["--since", "2026-05-01", "--json"])

    def test_nonzero_exit_and_bad_json_failsoft(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = self._trainloop(d)
            self.assertIsNone(lrr.collect_loopgate_health_kpis(root, "x", lambda *a, **k: {"returncode": 1, "stdout": "{}"}))
            self.assertIsNone(lrr.collect_loopgate_health_kpis(root, "x", lambda *a, **k: {"returncode": 0, "stdout": "not json"}))

            def boom(*a, **k):  # noqa: ANN002, ANN003
                raise RuntimeError("no node")

            self.assertIsNone(lrr.collect_loopgate_health_kpis(root, "x", boom))

    def test_tolerates_log_noise_before_json(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = self._trainloop(d)
            out = lrr.collect_loopgate_health_kpis(
                root, "x", lambda *a, **k: {"returncode": 0, "stdout": "warn: x\n" + json.dumps(KPIS)}
            )
        self.assertEqual(out["total_turns"], 1234)

    def test_report_renders_kpi_table(self) -> None:
        text = "\n".join(lrr._render_health_kpi_lines(KPIS))
        self.assertIn("## Live Loopgate Health KPIs", text)
        for needle in ("1234", "1.50%", "61.25%", "42", "null_model %", "16K hits", "DPO pairs", "edit_miss", "perm_denied"):
            self.assertIn(needle, text)
        self.assertEqual(lrr._render_health_kpi_lines(None), [])


class CodingDeltaTests(unittest.TestCase):
    def _hb(self, d: str, rows: list[dict]) -> Path:
        res = Path(d) / "results"
        res.mkdir()
        (res / "runs-2026-01-01.jsonl").write_text("\n".join(json.dumps(r) for r in [{"pass_at_1": 0.1}]) + "\n")
        (res / "runs-2026-02-01.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return Path(d)

    def test_delta_against_prev_record(self) -> None:
        prev = {"coding_quality_delta": {"pass_at_1_after": 0.5, "tok_per_pass_after": 1000.0, "shadow_agreement_after": 0.6}}
        with tempfile.TemporaryDirectory() as d:
            hb = self._hb(d, [{"pass_at_1": 0.4}, {"pass_at_1": 0.65, "tok_per_pass": 800.0}])
            out = lrr.compute_adapter_coding_delta(hb, {"agreement": 0.75}, prev)
        self.assertEqual(out["pass_at_1_before"], 0.5)
        self.assertEqual(out["pass_at_1_after"], 0.65)
        self.assertAlmostEqual(out["delta_pass_at_1"], 0.15)
        self.assertEqual(out["tok_per_pass_after"], 800.0)
        self.assertAlmostEqual(out["delta_tok_per_pass"], -200.0)
        self.assertEqual(out["shadow_agreement_after"], 0.75)
        self.assertAlmostEqual(out["delta_shadow_agreement"], 0.15)

    def test_tok_per_pass_derived_from_totals(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            hb = self._hb(d, [{"pass_at_1": 0.5, "total_tokens": 9000, "passed": 3}])
            out = lrr.compute_adapter_coding_delta(hb, None, None)
        self.assertEqual(out["tok_per_pass_after"], 3000.0)

    def test_failsoft_when_everything_absent(self) -> None:
        out = lrr.compute_adapter_coding_delta(Path("/nonexistent/hb"), None, None)
        self.assertEqual(
            set(out),
            {
                "pass_at_1_before", "pass_at_1_after", "delta_pass_at_1",
                "tok_per_pass_before", "tok_per_pass_after", "delta_tok_per_pass",
                "shadow_agreement_before", "shadow_agreement_after", "delta_shadow_agreement",
            },
        )
        self.assertTrue(all(v is None for v in out.values()))

    def test_no_before_means_no_delta(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            hb = self._hb(d, [{"pass_at_1": 0.7}])
            out = lrr.compute_adapter_coding_delta(hb, None, {})
        self.assertEqual(out["pass_at_1_after"], 0.7)
        self.assertIsNone(out["delta_pass_at_1"])

    def test_report_renders_delta_section(self) -> None:
        delta = {
            "pass_at_1_before": 0.5, "pass_at_1_after": 0.65, "delta_pass_at_1": 0.15,
            "tok_per_pass_before": 1000.0, "tok_per_pass_after": 800.0, "delta_tok_per_pass": -200.0,
            "shadow_agreement_before": 0.6, "shadow_agreement_after": 0.75, "delta_shadow_agreement": 0.15,
        }
        text = "\n".join(lrr._render_coding_delta_lines(delta))
        self.assertIn("## Adapter Coding-Quality Delta (Δpass@1 / Δtok/pass / Δshadow)", text)
        self.assertIn("-200.0", text)
        self.assertEqual(lrr._render_coding_delta_lines({}), [])

    def test_full_report_contains_both_sections(self) -> None:
        rec = {
            "schema": "loopgate.rsi.cycle/1",
            "ts": "2026-05-01T00:00:00+00:00",
            "mode": "fast",
            "status": "ok",
            "health_kpis": KPIS,
            "coding_quality_delta": {"pass_at_1_before": 0.5, "pass_at_1_after": 0.6, "delta_pass_at_1": 0.1},
        }
        md = lrr.generate_markdown_report([rec], {}, now_utc=dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc))
        self.assertIn("## Live Loopgate Health KPIs", md)
        self.assertIn("## Adapter Coding-Quality Delta", md)


# ── 4. Hourly metrics sweep ─────────────────────────────────────────────────
NOW = dt.datetime(2026, 5, 2, 12, 5, tzinfo=dt.timezone.utc)


def _turn(ts: str, **kw):  # noqa: ANN202
    base = {"ts": ts, "route": "local", "upstream_model": "inkling-2-mini", "latency_ms": 1000,
            "output": {"stop_reason": "end_turn", "usage": {"input_tokens": 100, "cache_read_input_tokens": 300, "output_tokens": 250}}}
    base.update(kw)
    return base


class HourlySweepTests(unittest.TestCase):
    def test_hour_bucketing_and_window(self) -> None:
        turns = [
            _turn("2026-05-02T11:10:00Z"),
            _turn("2026-05-02T11:50:00Z", route="cloud"),
            _turn("2026-05-02T10:01:00Z"),
            _turn("2026-05-01T11:59:00Z"),  # older than 24h -> dropped
            {"ts": "garbage"},
        ]
        b = hms.aggregate(NOW, turns=turns)
        self.assertEqual(set(b), {"2026-05-02T11:00Z", "2026-05-02T10:00Z"})
        rows = {r["hour"]: r for r in hms.finalize(b)}
        r = rows["2026-05-02T11:00Z"]
        self.assertEqual(r["turns_per_hr"], 2)
        self.assertEqual(r["local_route_pct"], 50.0)
        self.assertEqual(r["cache_read_pct"], 75.0)  # 600 / (200 + 600)

    def test_tool_error_max_tokens_dpo(self) -> None:
        h = "2026-05-02T09:30:00Z"
        b = hms.aggregate(
            NOW,
            turns=[_turn(h, output={"stop_reason": "max_tokens", "usage": {}})],
            tool_joins=[{"ts": h, "tool_result": {"is_error": True}}, {"ts": h, "tool_result": {"is_error": False}},
                        {"ts": h}, {"ts": h, "tool_result": {"is_error": False}}],
            pref_pairs=[{"ts": h}, {"ts": h}, {"ts": h}],
        )
        r = hms.finalize(b)[0]
        self.assertEqual(r["tool_error_pct"], 25.0)
        self.assertEqual(r["max_tokens_per_hr"], 1)
        self.assertEqual(r["dpo_pairs_per_hr"], 3)

    def test_roofline_utilization(self) -> None:
        b = hms.aggregate(NOW, turns=[_turn("2026-05-02T08:00:00Z", latency_ms=1000,
                                           output={"usage": {"output_tokens": 210}}),
                                      _turn("2026-05-02T08:10:00Z", latency_ms=1000, upstream_model="qwen3",
                                           output={"usage": {"output_tokens": 230}}),
                                      _turn("2026-05-02T08:20:00Z", compress_ms=2.5, upstream_model="other")])
        r = hms.finalize(b)[0]
        self.assertEqual(r["gpu0_inkling_tok_s"], 210.0)
        self.assertAlmostEqual(r["roofline"]["gpu0_inkling_util_pct"], 50.0)
        self.assertAlmostEqual(r["roofline"]["gpu1_qwen_util_pct"], 50.0)
        self.assertEqual(r["roofline"]["loopgate_proxy_util_pct"], 100.0)

    def test_velocities_across_hours(self) -> None:
        rsi = [
            {"ts": "2026-05-02T01:10:00Z", "learning": {"brier_after": 0.30, "ece_after": 0.10}},
            {"ts": "2026-05-02T02:10:00Z", "learning": {"brier_after": 0.25, "ece_after": 0.12}},
            {"ts": "2026-05-02T03:10:00Z", "mode": "editswap_woud", "loss_after": 1.0},
            {"ts": "2026-05-02T04:10:00Z", "mode": "editswap_woud", "loss_after": 0.75},
        ]
        rows = {r["hour"]: r for r in hms.finalize(hms.aggregate(NOW, rsi_rows=rsi))}
        self.assertIsNone(rows["2026-05-02T01:00Z"]["brier_velocity"])
        self.assertAlmostEqual(rows["2026-05-02T02:00Z"]["brier_velocity"], -0.05)
        self.assertAlmostEqual(rows["2026-05-02T02:00Z"]["ece_velocity"], 0.02)
        self.assertAlmostEqual(rows["2026-05-02T04:00Z"]["loss_velocity"], -0.25)

    def test_axon_compile_latency(self) -> None:
        ar = [{"ts": "2026-05-02T05:00:00Z", "performance": {"check": {"total_ms": 800.0, "modules": 4}}}]
        r = hms.finalize(hms.aggregate(NOW, autoresearch_rows=ar))[0]
        self.assertEqual(r["axon_compile_ms"], 200.0)
        self.assertEqual(r["roofline"]["axon_compile_util_pct"], 50.0)

    def test_run_sweep_writes_md_and_ledger_with_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tel, lg = Path(d) / "tel", Path(d) / "lg"
            tel.mkdir()
            lg.mkdir()
            (tel / "rsi_cycle_ledger.jsonl").write_text(json.dumps({"ts": "2026-05-02T10:00:00Z", "learning": {"brier_after": 0.2}}) + "\n")
            (tel / "autoresearch_axon_ledger.jsonl").write_text("not json\n")
            (lg / "turns-2026-05-02.jsonl").write_text(json.dumps(_turn("2026-05-02T10:30:00Z")) + "\n")
            (lg / "tool-joins-2026-05-02.jsonl").write_text(json.dumps({"ts": "2026-05-02T10:31:00Z", "tool_result": {"is_error": True}}) + "\n")
            rec = hms.run_sweep(tel, lg, now=NOW)
            md = (tel / "HOURLY_METRICS_SWEEP.md").read_text()
            rows = [json.loads(x) for x in (tel / "hourly_metrics_ledger.jsonl").read_text().splitlines()]
            hms.run_sweep(tel, lg, now=NOW)
            self.assertEqual(len((tel / "hourly_metrics_ledger.jsonl").read_text().splitlines()), 2)
        self.assertEqual(rec["schema"], "axon.hourly_sweep/1")
        self.assertEqual(rows[0]["schema"], "axon.hourly_sweep/1")
        self.assertEqual(rows[0]["summary"]["turns"], 1)
        self.assertEqual(rows[0]["summary"]["tool_error_pct"], 100.0)
        self.assertIn("# Hourly Metrics Sweep", md)
        self.assertIn("Roofline Utilization", md)
        self.assertIn("2026-05-02 06:00 EDT", md)

    def test_run_sweep_failsoft_when_nothing_readable(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rec = hms.run_sweep(Path(d) / "none", Path(d) / "nolg", now=NOW, out_dir=Path(d) / "out")
            self.assertTrue((Path(d) / "out" / "HOURLY_METRICS_SWEEP.md").is_file())
        self.assertEqual(rec["summary"]["turns"], 0)
        self.assertEqual(rec["hours"], [])

    def test_systemd_units(self) -> None:
        timer = (THIS_DIR / "systemd" / "axon-metrics-hourly.timer").read_text()
        svc = (THIS_DIR / "systemd" / "axon-metrics-hourly.service").read_text()
        self.assertIn("OnCalendar=*-*-* *:05:00 UTC", timer)
        self.assertIn("Persistent=false", timer)
        self.assertIn("Nice=15", svc)
        self.assertIn("hourly_metrics_sweep.py", svc)


if __name__ == "__main__":
    unittest.main()
