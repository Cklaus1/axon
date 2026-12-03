"""Unit tests for Wave 4 Pillar 10 items #391-#400 (`fleet_flywheel_v4.py`).

Offline only: no sockets, no subprocess against live services, no writes outside a
temp dir.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fleet_flywheel_v4 as ff  # noqa: E402

UTC = dt.timezone.utc


def at(h: int, m: int = 0, day: int = 14) -> dt.datetime:
    return dt.datetime(2026, 1, day, h, m, tzinfo=UTC)


class TestQueueAwareFleetRouter(unittest.TestCase):  # #391
    def make(self):
        r = ff.QueueAwareFleetRouter()
        r.observe("gpu0", 300, 2)
        r.observe("megapc-wsl", 500, 2)
        r.observe("cloud", 400, 0, usd_per_1k_tok=0.015)
        return r

    def test_prefers_fastest_local_host(self):
        d = self.make().route(tokens=1000)
        self.assertEqual(d["host"], "gpu0")
        self.assertFalse(d["overflowed"])
        self.assertNotIn("cloud", d["scores"])

    def test_queue_depth_shifts_to_other_local(self):
        r = self.make()
        r.observe("gpu0", 300, 7)
        self.assertEqual(r.route()["host"], "megapc-wsl")

    def test_cloud_overflow_when_local_saturated(self):
        r = self.make()
        r.observe("gpu0", 800, 9)
        r.observe("megapc-wsl", 900, 9)
        d = r.route(tokens=2000)
        self.assertEqual(d["host"], "cloud")
        self.assertTrue(d["overflowed"])
        self.assertAlmostEqual(d["usd"], 0.03, places=6)
        self.assertTrue(any(x.startswith("local_queue") for x in d["reasons"]))

    def test_cloud_when_no_healthy_local(self):
        r = self.make()
        r.set_enabled("gpu0", False)
        r.set_enabled("megapc-wsl", False)
        d = r.route()
        self.assertEqual(d["host"], "cloud")
        self.assertIn("no_healthy_local_host", d["reasons"])

    def test_price_penalty_applies_to_cloud_only(self):
        r = self.make()
        r.observe("cloud", 400, 0, usd_per_1k_tok=0.04)
        self.assertGreater(r.score("cloud"), 400 / 750 + 1.9)
        self.assertAlmostEqual(r.score("gpu0"), 300 / 750 + 2 / 4, places=5)

    def test_unobserved_host_ineligible_and_no_host(self):
        r = ff.QueueAwareFleetRouter()
        self.assertIsNone(r.route()["host"])
        with self.assertRaises(ValueError):
            r.observe("nope", 1, 1)

    def test_stats_and_complete(self):
        r = self.make()
        h = r.route()["host"]
        self.assertEqual(r.stats()["hosts"][h]["queue_depth"], 3)
        r.complete(h, ttft_ms=310)
        s = r.stats()
        self.assertEqual(s["hosts"][h]["queue_depth"], 2)
        self.assertEqual(s["requests"], 1)
        self.assertEqual(s["overflow_share_pct"], 0.0)


class TestTOUScheduler(unittest.TestCase):  # #392
    def test_blackout_window_edges(self):
        self.assertFalse(ff.in_blackout(at(7, 24)))
        self.assertTrue(ff.in_blackout(at(7, 25)))
        self.assertTrue(ff.in_blackout(at(9, 54)))
        self.assertFalse(ff.in_blackout(at(9, 55)))

    def test_segments_exclude_blackout(self):
        segs = ff.offpeak_segments([(0, 1440)])
        self.assertEqual(segs, [(0, 445), (595, 1440)])

    def test_job_requested_in_blackout_is_deferred_past_it(self):
        s = ff.TOUElectricityJobScheduler()
        # earliest 08:00Z is in the blackout; off-peak [22:00,24:00) -> starts 22:00
        rec = s.schedule({"job": "wl", "class": "weightlab", "duration_min": 90, "earliest": at(8)})
        self.assertEqual(rec["status"], "scheduled")
        start = ff._utc(rec["start"])
        self.assertFalse(ff.in_blackout(start))
        self.assertTrue(rec["deferred"])
        self.assertEqual(rec["start"], "2026-01-14T22:00:00Z")

    def test_burst_never_straddles_blackout(self):
        s = ff.TOUElectricityJobScheduler()
        # 06:00 + 120 min would cross 07:25 -> must defer to 22:00 (never truncate)
        rec = s.schedule({"job": "cb", "class": "compilebench", "duration_min": 120, "earliest": at(6)})
        self.assertEqual(rec["start"], "2026-01-14T22:00:00Z")
        end = ff._utc(rec["end"])
        self.assertTrue(end <= at(23, 59) + dt.timedelta(minutes=1))

    def test_fits_before_blackout_runs_immediately(self):
        s = ff.TOUElectricityJobScheduler()
        rec = s.schedule({"job": "x", "class": "weightlab", "duration_min": 60, "earliest": at(5)})
        self.assertEqual(rec["start"], "2026-01-14T05:00:00Z")
        self.assertFalse(rec["deferred"])

    def test_too_long_for_any_window_refused(self):
        s = ff.TOUElectricityJobScheduler()
        rec = s.schedule({"job": "huge", "class": "weightlab", "duration_min": 700, "earliest": at(1)})
        self.assertEqual(rec["status"], "refused")
        self.assertEqual(s.report()["refused"], 1)

    def test_interactive_class_exempt_and_savings(self):
        s = ff.TOUElectricityJobScheduler()
        self.assertEqual(s.schedule({"job": "i", "class": "interactive", "earliest": at(8)})["status"], "exempt")
        s.schedule({"job": "wl", "class": "weightlab", "duration_min": 60, "earliest": at(1)})
        rep = s.report()
        self.assertTrue(rep["all_offpeak_and_outside_blackout"])
        self.assertAlmostEqual(rep["kwh"], 0.3, places=4)
        self.assertGreater(rep["saved_usd"], 0)
        self.assertEqual(rep["blackout_utc"], "07:25Z-09:55Z")

    def test_bad_window_rejected(self):
        with self.assertRaises(ValueError):
            ff.offpeak_segments([(600, 600)])


class TestUnifiedLeaderboard(unittest.TestCase):  # #393
    def build(self):
        a = ff.UnifiedLeaderboardAggregator(now=at(12))
        a.add_compilebench([{"target": "fib", "speedup_x": 2.0}, {"target": "fib", "speedup_x": 1.0},
                            {"target": "nbody", "speedup_x": 0.5}])
        a.add_harnessbench([{"harness": "micode", "task": "swe", "pass_at_1_pct": 60},
                            {"harness": "micode", "task": "swe", "pass_at_1_pct": 70}])
        a.add_fusen_savings([{"usd": 1.0, "usd_baseline": 4.0, "route": "tier0"}])
        a.add_rsi_loop_report({"iteration": 7, "bottlenecks": [{"name": "a", "share_pct": 5},
                                                               {"name": "b", "share_pct": 40}]})
        a.add_service_sla([{"service": "fusen", "p95_ms": 30}, {"service": "loopgate", "p95_ms": 80,
                                                               "slo_ok": False}])
        return a

    def test_snapshot_joins_all_pillars(self):
        s = self.build().snapshot()
        self.assertEqual(s["port"], 18499)
        self.assertEqual(s["pillars_missing"], [])
        self.assertEqual(s["pillars"]["compilebench"]["entries"][0]["target"], "fib")
        self.assertEqual(s["pillars"]["compilebench"]["entries"][0]["speedup_x"], 2.0)
        self.assertEqual(s["pillars"]["compilebench"]["regressions"], ["nbody"])
        self.assertEqual(s["headline"]["harnessbench_mean_pass_at_1_pct"], 65.0)
        self.assertEqual(s["pillars"]["fusen"]["savings_pct"], 75.0)
        self.assertEqual(s["pillars"]["rsi"]["bottlenecks"][0]["name"], "b")
        self.assertEqual(s["headline"]["slo_breaches"], ["loopgate"])
        json.dumps(s)

    def test_markdown_render(self):
        md = self.build().render_markdown()
        self.assertIn(":18499", md)
        self.assertIn("| compilebench | yes |", md)
        self.assertIn("## Live service SLAs", md)
        self.assertIn("| loopgate | 80.0 | 1 | NO |", md)

    def test_missing_pillars_degrade_gracefully(self):
        a = ff.UnifiedLeaderboardAggregator(now=at(1))
        a.add_compilebench("/nonexistent/path.jsonl")
        s = a.snapshot()
        self.assertEqual(len(s["pillars_missing"]), 5)
        self.assertIn("_missing pillars", a.render_markdown())

    def test_jsonl_path_ingest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cb.jsonl"
            p.write_text('{"target":"a","speedup_x":3}\nnot json\n{"target":"b","speedup_x":3}\n')
            a = ff.UnifiedLeaderboardAggregator(now=at(1)).add_compilebench(str(p))
            self.assertEqual(a.snapshot()["pillars"]["compilebench"]["rows"], 2)
            self.assertEqual(a.snapshot()["headline"]["compilebench_geomean_speedup_x"], 3.0)


class TestTraceCorrelator(unittest.TestCase):  # #394
    def spans(self, tid="t1", base=1000.0, cere=400.0):
        plan = [("micode", 0, 40), ("loopgate", 40, 20), ("fusen", 60, 30),
                ("cere", 90, cere), ("weightlab", 90 + cere, 60)]
        return [{"trace_id": tid, "stage": s, "span_id": "%s-%s" % (tid, s),
                 "start_ms": base + o, "duration_ms": d} for s, o, d in plan]

    def test_exact_waterfall_and_bottleneck_share(self):
        c = ff.DistributedTraceCorrelator()
        self.assertEqual(c.add_spans(self.spans()), 5)
        w = c.waterfall("t1")
        self.assertEqual([r["stage"] for r in w["stages"]], list(ff.TRACE_STAGES))
        self.assertEqual([r["offset_ms"] for r in w["stages"]], [0, 40, 60, 90, 490])
        self.assertEqual(w["total_ms"], 550.0)
        self.assertEqual(w["bottleneck"], "cere")
        self.assertAlmostEqual(w["bottleneck_share_pct"], 72.73, places=2)
        self.assertEqual(w["missing_stages"], [])
        self.assertEqual(w["gaps"], [])
        self.assertTrue(w["slow"])

    def test_gap_detected_between_stages(self):
        c = ff.DistributedTraceCorrelator()
        s = self.spans()
        s[2]["start_ms"] += 15  # fusen starts 15 ms late
        for x in s:
            c.add_span(x)
        gaps = c.waterfall("t1")["gaps"]
        self.assertEqual(gaps[0]["after"], "loopgate")
        self.assertEqual(gaps[0]["before"], "fusen")
        self.assertEqual(gaps[0]["gap_ms"], 15.0)

    def test_dedup_invalid_and_missing_stage(self):
        c = ff.DistributedTraceCorrelator()
        sp = self.spans()
        self.assertTrue(c.add_span(sp[0]))
        self.assertFalse(c.add_span(sp[0]))
        self.assertFalse(c.add_span({"trace_id": "t1", "stage": "bogus"}))
        self.assertFalse(c.add_span({"stage": "cere"}))
        self.assertEqual(c.waterfall("t1")["missing_stages"], ["loopgate", "fusen", "cere", "weightlab"])
        self.assertFalse(c.waterfall("nope")["found"])

    def test_multi_trace_report(self):
        c = ff.DistributedTraceCorrelator()
        c.add_spans(self.spans("a", 0, 400))
        c.add_spans(self.spans("b", 5000, 100))
        r = c.report()
        self.assertEqual(r["traces"], 2)
        self.assertEqual(r["complete_traces"], 2)
        self.assertEqual(r["bottleneck_counts"], {"cere": 2})
        self.assertEqual(r["slow_traces"], ["a"])
        self.assertEqual(r["stage_rollup"]["cere"]["samples"], 2)


class TestPRProposalPlanner(unittest.TestCase):  # #395
    REPORT = {"bottlenecks": [
        {"name": "fusen_decide_latency", "share_pct": 40, "severity": "high", "kind": "perf"},
        {"name": "cere_prefill", "share_pct": 25, "severity": "critical", "kind": "perf"},
        {"name": "weightlab_queue", "share_pct": 12, "kind": "perf"},
        {"name": "fusen_cache_miss", "share_pct": 9},
        {"name": "tiny", "share_pct": 0.2},
        "loopgate_retry"]}

    def test_ranked_bounded_and_gated(self):
        p = ff.AutonomousPRProposalPlanner(max_proposals=3, min_impact_pct=1.0)
        p.add_rsi_loop_report(self.REPORT)
        out = p.plan()
        props = out["proposals"]
        self.assertLessEqual(len(props), 3)
        self.assertEqual([x["rank"] for x in props], list(range(1, len(props) + 1)))
        scores = [x["gain_score"] for x in props]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(props[0]["metric"], "cere_prefill")  # critical x perf wins over bigger-share high
        for x in props:
            self.assertTrue(x["test_gates"])
            self.assertTrue(x["draft_only"])
            self.assertFalse(x["auto_merge"])
        self.assertTrue(out["summary"]["all_test_gated"] and out["summary"]["all_draft_only"])

    def test_low_impact_rejected_and_repo_cap(self):
        p = ff.AutonomousPRProposalPlanner(max_proposals=10, per_repo_cap=1)
        p.add_rsi_loop_report(self.REPORT)
        out = p.plan()
        reasons = {r["metric"]: r["reason"] for r in out["rejected"]}
        self.assertIn("tiny", reasons)
        self.assertTrue(reasons["tiny"].startswith("impact"))
        self.assertIn("repo_fanout_cap", reasons.values())
        self.assertEqual(max(out["summary"]["repos"].values()), 1)

    def test_trend_digest_and_contract_gates(self):
        p = ff.AutonomousPRProposalPlanner()
        n = p.add_trend_digest({"trends": [
            {"metric": "loopgate_schema_drift", "kind": "schema", "impact_pct": 15, "repo": "loopgate"},
            {"metric": "", "impact_pct": 50}]})
        self.assertEqual(n, 1)
        prop = p.plan()["proposals"][0]
        self.assertEqual(prop["test_gates"], ["contract", "smoke"])
        self.assertEqual(prop["source"], "daily_trend_digest")
        self.assertEqual(prop["repo"], "loopgate")

    def test_deterministic_ids(self):
        a, b = ff.AutonomousPRProposalPlanner(), ff.AutonomousPRProposalPlanner()
        a.add_rsi_loop_report(self.REPORT)
        b.add_rsi_loop_report(self.REPORT)
        self.assertEqual([x["id"] for x in a.plan()["proposals"]], [x["id"] for x in b.plan()["proposals"]])


class TestCloudBurstPlanner(unittest.TestCase):  # #396
    def test_window_excludes_blackout(self):
        # [0,445) + [1320,1440) = 565 min, capped at 480-min budget
        self.assertEqual(ff.PreemptibleCloudBurstPlanner().local_window_min, 480.0)
        self.assertEqual(ff.PreemptibleCloudBurstPlanner(local_budget_min=9999).local_window_min, 565.0)

    def test_fits_local_no_burst(self):
        out = ff.PreemptibleCloudBurstPlanner().plan(500_000_000)
        self.assertTrue(out["fits_local"])
        self.assertEqual(out["action"], "local_only")
        self.assertEqual(out["usd"], 0.0)

    def test_burst_when_exceeds_window(self):
        p = ff.PreemptibleCloudBurstPlanner()
        out = p.plan(3_000_000_000)
        self.assertTrue(out["burst_required"])
        self.assertEqual(out["action"], "spot_burst")
        self.assertGreater(out["overflow_tokens"], 0)
        self.assertLessEqual(out["usd"], out["cost_cap_usd"])
        self.assertEqual(out["sku"], "b200-spot")  # cheapest total $ (finishes ~2x sooner)
        self.assertTrue(out["checkpoint_sync"]["resume_on_interrupt"])
        self.assertGreaterEqual(out["checkpoint_sync"]["checkpoints"], 1)
        self.assertEqual(out["auto_teardown"]["hard_cap_usd"], 40.0)
        self.assertEqual(p.report()["bursts"], 1)

    def test_cost_cap_refuses(self):
        out = ff.PreemptibleCloudBurstPlanner(cost_cap_usd=1.0).plan(5_000_000_000)
        self.assertEqual(out["action"], "refused")
        self.assertEqual(out["reason"], "over_cost_cap")

    def test_risk_filter_skips_cheaper_but_interruptible_sku(self):
        cat = [{"sku": "cheap-risky", "gpu": "H100", "usd_per_hr": 1.0, "tok_per_s": 100_000.0,
                "interrupt_prob_per_hr": 0.40},
               {"sku": "safe", "gpu": "B200", "usd_per_hr": 2.0, "tok_per_s": 100_000.0,
                "interrupt_prob_per_hr": 0.05}]
        out = ff.PreemptibleCloudBurstPlanner(catalog=cat).plan(3_000_000_000)
        self.assertEqual(out["sku"], "safe")
        loose = ff.PreemptibleCloudBurstPlanner(catalog=cat, interrupt_risk_max=0.5).plan(3_000_000_000)
        self.assertEqual(loose["sku"], "cheap-risky")


class TestCanaryDeploy(unittest.TestCase):  # #397
    def test_five_percent_mirror_share(self):
        c = ff.CanaryDeployController()
        n = 20000
        hit = sum(c.is_shadow({"trace_id": "t%d" % i, "route": "r"}, i) for i in range(n))
        self.assertAlmostEqual(100.0 * hit / n, 5.0, delta=0.8)
        self.assertEqual(c.is_shadow({"trace_id": "x"}, 3), c.is_shadow({"trace_id": "x"}, 3))
        with self.assertRaises(ValueError):
            ff.CanaryDeployController(traffic_pct=10)

    def test_healthy_canary_promotes_atomically(self):
        calls = []
        c = ff.CanaryDeployController(promote_fn=lambda r: calls.append(r["release"]))
        c.start("router", "v2", baseline_p95_ms=100)
        for _ in range(20):
            c.sample("router", "v2", 102, True)
        self.assertEqual(c.releases["router:v2"]["state"], "gated")
        rec = c.promote("router", "v2")
        self.assertEqual(rec["state"], "promoted")
        self.assertEqual(rec["downtime_ms"], 0)
        self.assertTrue(rec["atomic"])
        self.assertEqual(calls, ["v2"])

    def test_error_rate_triggers_instant_rollback(self):
        rolled = []
        c = ff.CanaryDeployController(rollback_fn=lambda r: rolled.append(r["rollback_reason"]))
        c.start("loopgate", "v9", baseline_p95_ms=100)
        for i in range(6):          # well before min_samples=20
            c.sample("loopgate", "v9", 100, ok=(i < 3))
        rec = c.releases["loopgate:v9"]
        self.assertEqual(rec["state"], "rolled_back")
        self.assertEqual(rec["traffic_pct"], 0.0)
        self.assertTrue(rec["rollback_reason"].startswith("error_rate"))
        self.assertEqual(len(rolled), 1)
        self.assertEqual(rec["samples"], 5)            # stopped at first hard breach
        c.sample("loopgate", "v9", 1, True)            # ignored after rollback
        self.assertEqual(rec["samples"], 5)

    def test_latency_regression_rolls_back_and_blocks_promote(self):
        c = ff.CanaryDeployController()
        c.start("adapter", "a1", baseline_p95_ms=100)
        for _ in range(20):
            c.sample("adapter", "a1", 120, True)
        self.assertEqual(c.releases["adapter:a1"]["state"], "rolled_back")
        self.assertIn("p95_regress", c.releases["adapter:a1"]["rollback_reason"])
        with self.assertRaises(RuntimeError):
            c.promote("adapter", "a1")

    def test_promote_refused_before_gate(self):
        c = ff.CanaryDeployController()
        c.start("router", "v3", baseline_p95_ms=50)
        c.sample("router", "v3", 50)
        with self.assertRaises(RuntimeError):
            c.promote("router", "v3")
        with self.assertRaises(ValueError):
            c.start("database", "x", 1)

    def test_shadow_batch_only_mirrors_slice(self):
        c = ff.CanaryDeployController(min_samples=1000)   # keep the window open for the whole batch
        c.start("router", "v4", baseline_p95_ms=100)
        reqs = [{"trace_id": "t%d" % i, "route": "r", "latency_ms": 99, "ok": True} for i in range(4000)]
        rec = c.shadow("router", "v4", reqs)
        self.assertEqual(rec["shadow_total"], 4000)
        self.assertLess(rec["shadow_mirrored"], 4000 * 0.08)
        self.assertGreater(rec["shadow_mirrored"], 4000 * 0.02)
        self.assertEqual(rec["state"], "canary")
        self.assertEqual(rec["samples"], rec["shadow_mirrored"])
        small = ff.CanaryDeployController(min_samples=5)
        small.start("router", "v5", baseline_p95_ms=100)
        small.shadow("router", "v5", reqs)
        self.assertEqual(small.releases["router:v5"]["state"], "gated")   # mirroring stops once gated
        self.assertEqual(small.releases["router:v5"]["samples"], 5)
        self.assertTrue(any(a["event"] == "gate_passed" for a in small.report()["audit"]))


class TestEngineeringEfficiencyKPI(unittest.TestCase):  # #398
    def test_week_key_and_ratios(self):
        k = ff.EngineeringEfficiencyKPI()
        self.assertEqual(k.week_of("2026-01-05T10:00:00Z"), "2026-W02")
        k.add_merged_pr("2026-01-05T10:00:00Z", 4)
        k.add_loopgate_usd("2026-01-06T10:00:00Z", 8.0)
        k.add_nvml_wh("2026-01-07T10:00:00Z", watts=300, seconds=4800)  # 400 Wh
        w = k.weekly()[0]
        self.assertEqual(w["usd_per_pr"], 2.0)
        self.assertEqual(w["nvml_wh"], 400.0)
        self.assertEqual(w["wh_per_pr"], 100.0)

    def test_improving_and_regressing_trends(self):
        k = ff.EngineeringEfficiencyKPI()
        for i, (prs, usd, wh) in enumerate([(2, 10, 300), (4, 10, 300), (5, 10, 300)]):
            ts = dt.datetime(2026, 1, 5, tzinfo=UTC) + dt.timedelta(weeks=i)
            k.add_merged_pr(ts, prs)
            k.add_loopgate_usd(ts, usd)
            k.add_nvml_wh(ts, wh)
        r = k.report()
        self.assertEqual(r["usd_trend"]["direction"], "improving")
        self.assertLess(r["usd_trend"]["wow_pct"], 0)
        k2 = ff.EngineeringEfficiencyKPI()
        for i, prs in enumerate([5, 3, 2]):
            ts = dt.datetime(2026, 1, 5, tzinfo=UTC) + dt.timedelta(weeks=i)
            k2.add_merged_pr(ts, prs)
            k2.add_loopgate_usd(ts, 10)
        self.assertEqual(k2.report()["usd_trend"]["direction"], "regressing")

    def test_idle_spend_has_no_fake_ratio(self):
        k = ff.EngineeringEfficiencyKPI()
        k.add_loopgate_usd("2026-01-05T00:00:00Z", 5)
        w = k.weekly()[0]
        self.assertIsNone(w["usd_per_pr"])
        self.assertTrue(w["idle_spend"])
        r = k.report()
        self.assertIsNone(r["usd_per_pr"])
        self.assertEqual(r["usd_trend"]["direction"], "insufficient_data")
        self.assertEqual(r["idle_spend_weeks"], ["2026-W02"])


GOOD = {
    "micode_headers": {"X-MiCode-Gen": "7", "X-MiCode-Session": "s1"},
    "loopgate_v4": {"trace_id": "t", "outcome": "success", "usd": 0.1, "model": "m"},
    "trainloop_bridge": {"session_id": "s", "outcome": "failure", "messages": [{"role": "user"}]},
    "fusen_headers": {"x-fusen-tier": "0", "x-fusen-trace-id": "t", "x-fusen-resolved-model": "m"},
    "weightlab_ledger": {"ts": "2026-01-14T12:00:00Z", "adapter": "a", "wrong_acc": 0, "loss": 0.3},
}


class TestCrossRepoContractCanary(unittest.TestCase):  # #399
    def test_all_good(self):
        rep = ff.CrossRepoContractCanary().run_cycle(GOOD, at(12))
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["drifted"], [])
        self.assertTrue(rep["cadence_meets_sla"])
        self.assertEqual(set(rep["contracts"]), set(GOOD))

    def test_loopgate_v4_missing_outcome_caught(self):
        bad = dict(GOOD, loopgate_v4={"trace_id": "t", "usd": 0.1, "model": "m"})
        rep = ff.CrossRepoContractCanary().run_cycle(bad, at(12))
        self.assertEqual(rep["drifted"], ["loopgate_v4"])
        v = rep["contracts"]["loopgate_v4"]["violations"]
        self.assertEqual((v[0]["field"], v[0]["kind"]), ("outcome", "missing"))

    def test_loopgate_v4_outcome_must_be_string_enum(self):
        c = ff.CrossRepoContractCanary()
        legacy_bool = c.check("loopgate_v4", dict(GOOD["loopgate_v4"], outcome=True))
        self.assertEqual(legacy_bool[0]["kind"], "type")
        unknown = c.check("loopgate_v4", dict(GOOD["loopgate_v4"], outcome="WIN"))
        self.assertEqual(unknown[0]["kind"], "enum")
        for ok in ff.LOOPGATE_V4_OUTCOMES:
            self.assertEqual(c.check("loopgate_v4", dict(GOOD["loopgate_v4"], outcome=ok)), [])

    def test_header_contracts_case_insensitive_and_missing(self):
        c = ff.CrossRepoContractCanary()
        self.assertEqual(c.check("fusen_headers", {"X-FUSEN-TIER": "1", "X-Fusen-Trace-Id": "t",
                                                   "x-fusen-resolved-model": "m"}), [])
        miss = c.check("micode_headers", {"X-MiCode-Gen": "1"})
        self.assertEqual([m["field"] for m in miss], ["x-micode-session"])

    def test_ledger_and_bridge_type_drift(self):
        c = ff.CrossRepoContractCanary()
        self.assertEqual(c.check("weightlab_ledger", dict(GOOD["weightlab_ledger"], wrong_acc="0"))[0]["kind"], "type")
        self.assertEqual(c.check("weightlab_ledger", dict(GOOD["weightlab_ledger"], wrong_acc=True))[0]["kind"], "type")
        self.assertEqual(c.check("trainloop_bridge", dict(GOOD["trainloop_bridge"], messages="x"))[0]["field"],
                         "messages")
        self.assertEqual(c.check("nope", {})[0]["kind"], "unknown_contract")
        self.assertEqual(c.check("loopgate_v4", [1])[0]["kind"], "not_an_object")

    def test_silent_drop_and_30_min_sla(self):
        c = ff.CrossRepoContractCanary(cycle_min=10)
        partial = {k: v for k, v in GOOD.items() if k != "weightlab_ledger"}
        r1 = c.run_cycle(partial, at(12, 0))
        self.assertEqual(r1["contracts"]["weightlab_ledger"]["violations"][0]["kind"], "no_samples")
        self.assertTrue(r1["contracts"]["weightlab_ledger"]["detected_within_sla"])
        r2 = c.run_cycle(partial, at(12, 10))
        self.assertEqual(r2["contracts"]["weightlab_ledger"]["drift_age_min"], 10.0)
        r4 = c.run_cycle(partial, at(12, 40))
        self.assertFalse(r4["contracts"]["weightlab_ledger"]["detected_within_sla"])
        self.assertTrue(c.run_cycle(GOOD, at(12, 50))["ok"])  # recovery clears first_seen
        self.assertEqual(c.first_seen, {})

    def test_jsonl_samples(self):
        rows = [{"contract": "loopgate_v4", "sample": GOOD["loopgate_v4"]},
                {"contract": "loopgate_v4", "sample": {"trace_id": "t"}}, {"x": 1}]
        s = ff.CrossRepoContractCanary.samples_from_jsonl(rows)
        rep = ff.CrossRepoContractCanary().run_cycle(dict(GOOD, **s), at(12))
        self.assertFalse(rep["contracts"]["loopgate_v4"]["ok"])
        self.assertEqual({v["sample"] for v in rep["contracts"]["loopgate_v4"]["violations"]}, {1})


class TestCoDesignCoordinator(unittest.TestCase):  # #400
    CB = [{"target": "nbody", "slowdown_vs_c_x": 2.0,
           "tma": {"backend_bound": 60, "retiring": 20, "frontend_bound": 10, "bad_speculation": 10}},
          {"target": "fib", "tma": {"retiring": 80, "backend_bound": 10}},
          {"target": "sort", "slowdown_vs_c_x": 1.1,
           "tma": {"bad_speculation": 40, "retiring": 30, "backend_bound": 20, "frontend_bound": 10}},
          {"target": "noisy", "tma": {"backend_bound": 20, "retiring": 10}}]
    HB = [{"harness": "micode", "task": "swe", "tokens_used": 10000, "tokens_ideal": 5000},
          {"harness": "micode", "task": "easy", "tokens_used": 1000, "tokens_ideal": 950},
          {"harness": "axon", "task": "refactor", "tokens_used": 8000, "tokens_ideal": 6000}]

    def test_gate_open_emits_both_kinds_ranked(self):
        out = ff.ClosedLoopCoDesignCoordinator().coordinate(self.CB, self.HB, 0)
        self.assertTrue(out["gate_open"])
        self.assertEqual(out["gate"], "WrongAcc==0")
        targets = [t["target"] for t in out["axon_improve"]]
        self.assertEqual(targets, ["nbody", "sort"])          # retiring-dominant & sub-floor dropped
        self.assertEqual(out["axon_improve"][0]["bottleneck"], "backend_bound")
        self.assertEqual({t["task"] for t in out["curriculum_updates"]}, {"swe", "refactor"})
        pr = [t["priority"] for t in out["tasks"]]
        self.assertEqual(pr, sorted(pr, reverse=True))
        self.assertEqual([t["rank"] for t in out["tasks"]], list(range(1, len(out["tasks"]) + 1)))
        self.assertEqual(out["curriculum_held"], [])

    def test_wrong_acc_nonzero_holds_curriculum(self):
        out = ff.ClosedLoopCoDesignCoordinator().coordinate(self.CB, self.HB, 2)
        self.assertFalse(out["gate_open"])
        self.assertEqual(out["gate_reason"], "wrong_acc=2>0")
        self.assertEqual(out["curriculum_updates"], [])
        self.assertEqual(len(out["curriculum_held"]), 2)
        self.assertTrue(out["axon_improve"])                  # source patches still listed

    def test_missing_wrong_acc_fails_closed(self):
        out = ff.ClosedLoopCoDesignCoordinator().coordinate(self.CB, self.HB, None)
        self.assertFalse(out["gate_open"])
        self.assertEqual(out["gate_reason"], "wrong_acc_missing")
        self.assertIsNone(out["wrong_acc"])
        self.assertEqual(out["curriculum_updates"], [])

    def test_task_bound(self):
        out = ff.ClosedLoopCoDesignCoordinator(max_tasks=1).coordinate(self.CB, self.HB, 0)
        self.assertEqual(len(out["tasks"]), 1)


class TestCLI(unittest.TestCase):
    def test_self_test_in_process(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ff.main(["--self-test"])
        res = json.loads(buf.getvalue())
        self.assertEqual(rc, 0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["passed"], res["total"])

    def test_summary_in_process_covers_all_items(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ff.main(["--summary"]), 0)
        out = json.loads(buf.getvalue())
        for item in ff.ITEMS:
            self.assertIn(item, out)
        self.assertEqual(out["391"]["spill"], "cloud")
        self.assertEqual(out["397"]["states"], {"promoted": 1})
        self.assertEqual(out["393"]["port"], 18499)

    def test_subprocess_self_test_clean_json(self):
        p = subprocess.run([sys.executable, str(HERE / "fleet_flywheel_v4.py"), "--self-test"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["ok"])
        self.assertEqual(p.stderr, "")

    def test_summary_is_deterministic(self):
        a = json.dumps(ff.build_summary(), sort_keys=True, default=str)
        b = json.dumps(ff.build_summary(), sort_keys=True, default=str)
        self.assertEqual(a, b)

    def test_requires_a_mode(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ff.main([])


if __name__ == "__main__":
    unittest.main()
