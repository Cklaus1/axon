#!/usr/bin/env python3
"""Tests for #299 unified leaderboard and #300 autonomous flywheel (synthetic fixtures + live smoke)."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import autonomous_flywheel_p300 as fw  # noqa: E402
import unified_leaderboard_p299 as lb  # noqa: E402


# ------------------------------------------------------------------- fixtures

def _jl(path, rows, junk=True):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        if junk:
            fh.write("not json\n{broken\n\n")


def _hb_row(harness, ok, wall, variant=None, cost=0.01, tin=1000, tout=500, retry=0, ttft=300, par=1):
    r = {"timestamp": "2026-11-01T00:00:00Z", "taskName": "t", "harness": harness, "trial": 0,
         "status": "success" if ok else "failure", "durationMs": wall, "overallScore": 1.0 if ok else 0.0,
         "retryCount": retry, "ttftMs": ttft, "costUsd": cost, "numTurns": 4,
         "tokenUsage": {"inputTokens": tin, "outputTokens": tout},
         "diagnostics": {"maxParallelToolsInTurn": par, "editRetryCount": retry}}
    if variant:
        r["harnessVariant"] = variant
    return r


def _cb_record(bench, row, wall_s, ipc=2.0, compile_s=0.5, **extra):
    rec = {"format": "compilebench-record/1", "run_id": "synthetic", "bench": bench, "row": row,
           "runtime": {"status": "OK", "wall_s": {"median": wall_s},
                       "perf_stat": {"median": {"cycles": 1000.0, "instructions": 1000.0 * ipc},
                                     "derived": {"ipc": ipc, "l1d_miss_rate": extra.pop("l1d", 0.01),
                                                 "tma_backend_bound": extra.pop("tma", 20.0)}}},
           "compile": {"warm": {"wall_s": {"median": compile_s}}},
           "profile": {"per_function": {"self_top": [{"symbol": "hot_loop", "own": True, "pct": 80.0}]}}}
    rec.update(extra)
    return rec


def _write_compilebench(root):
    rec_dir = Path(root) / "records"
    rec_dir.mkdir(parents=True)
    for bench in ("fib", "sum", "sieve"):
        for row, wall, ipc in (("c-gcc", 1.0, 3.0), ("c-clang", 1.1, 3.0), ("rust", 1.05, 2.9),
                               ("axon-native", 2.5, 1.2), ("axon-interp", 40.0, 1.0), ("python", 80.0, 1.5)):
            _write_record(rec_dir, bench, row, wall, ipc)
    _write_record(rec_dir, "warmup", "c-gcc", 0.001, 1.0)
    (rec_dir / "garbage.json").write_text("{nope", encoding="utf-8")


def _write_record(rec_dir, bench, row, wall, ipc):
    extra = {"tma": 55.0, "l1d": 0.12} if row == "axon-native" else {}
    (rec_dir / ("%s__%s__1.json" % (bench, row))).write_text(
        json.dumps(_cb_record(bench, row, wall, ipc, **extra)), encoding="utf-8")


def _fusen_rows():
    rows = []
    for i in range(10):
        rows.append({"cache_hit": i < 4, "duration_ms": 5.0 + i, "tier": "tier_0_wasm:calc"})
    for i in range(6):
        rows.append({"cache_hit": False, "duration_ms": 900.0 + i, "tier": "tier_3_frontier"})
    for i in range(4):
        rows.append({"cache_hit": False, "duration_ms": 80.0, "tier": "tier_2_local"})
    return rows


def _turnrefs_rows():
    rows = []
    for i in range(30):
        rows.append({"route": "fusen-local", "upstream_model": None if i % 3 == 0 else "claude-sonnet-4",
                     "output": {"stop_reason": "max_tokens" if i % 10 == 0 else "end_turn",
                                "usage": {"input_tokens": 5000, "output_tokens": 800,
                                          "cache_read_input_tokens": 4000 if i % 5 == 0 else 0,
                                          "cache_creation_input_tokens": 100}}})
    return rows


class Fixtures:
    def __init__(self, tmp):
        self.root = Path(tmp)
        self.hb_dir = self.root / "hb"
        self.hb_dir.mkdir()
        rows = []
        rows += [_hb_row("micode", i < 8, 20000, variant="build", cost=0.20, tin=9000, tout=3000,
                         retry=2, ttft=900, par=1) for i in range(10)]
        rows += [_hb_row("micode", i < 9, 16000, variant="shell", cost=0.18, tin=9000, tout=3000,
                         retry=2, ttft=900, par=1) for i in range(10)]
        rows += [_hb_row("micode", True, 18000, variant="codemode", cost=0.19, tin=9000, tout=3000,
                         retry=2, ttft=900, par=1) for _ in range(2)]
        rows += [_hb_row("oh-my-pi", i < 9, 7000, cost=0.04, tin=2000, tout=600, retry=0, ttft=250, par=4)
                 for i in range(10)]
        rows += [_hb_row("pi", i < 9, 9000, cost=0.03, tin=1800, tout=500, retry=0, ttft=300, par=3)
                 for i in range(10)]
        rows += [_hb_row("weak", i < 2, 3000, cost=0.001) for i in range(10)]
        _jl(self.hb_dir / "runs-a.jsonl", rows)
        (self.hb_dir / "empty.jsonl").write_text("", encoding="utf-8")
        self.hb_glob = str(self.hb_dir / "*.jsonl")
        self.cb_dir = self.root / "cb"
        _write_compilebench(self.cb_dir)
        self.fusen = self.root / "fusen_routing.jsonl"
        _jl(self.fusen, _fusen_rows())
        self.tr_dir = self.root / "tr"
        self.tr_dir.mkdir()
        _jl(self.tr_dir / "turnrefs-2026-10-01.jsonl", _turnrefs_rows())
        self.tr_glob = str(self.tr_dir / "turnrefs-*.jsonl")


# ----------------------------------------------------------------------- #299

class LeaderboardAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fx = Fixtures(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def payload(self):
        return lb.build_payload(self.fx.hb_glob, str(self.fx.cb_dir), str(self.fx.fusen), live=False)

    def test_payload_shape(self):
        p = self.payload()
        for key in ("harnessbench", "compilebench", "fleet", "generated_at"):
            self.assertIn(key, p)
        json.dumps(p)  # must be serialisable

    def test_harnessbench_pass_at_1_and_latency(self):
        hb = self.payload()["harnessbench"]
        self.assertTrue(hb["available"])
        rows = {r["harness"]: r for r in hb["rows"]}
        self.assertEqual(rows["oh-my-pi"]["pass_at_1_pct"], 90.0)
        self.assertEqual(rows["oh-my-pi"]["median_wall_ms"], 7000.0)
        self.assertEqual(rows["oh-my-pi"]["median_ttft_ms"], 250.0)
        self.assertEqual(rows["weak"]["pass_at_1_pct"], 20.0)
        self.assertEqual(rows["oh-my-pi"]["tokens_per_pass"], 2600.0)
        self.assertAlmostEqual(rows["oh-my-pi"]["usd_per_pass"], 0.04, places=6)
        self.assertEqual(hb["rows"][0]["pass_at_1_pct"], max(r["pass_at_1_pct"] for r in hb["rows"]))

    def test_micode_mode_breakdown(self):
        modes = {m["mode"]: m for m in self.payload()["harnessbench"]["micode_modes"]}
        self.assertEqual(set(modes), {"build", "shell", "codemode"})
        self.assertEqual(modes["build"]["pass_at_1_pct"], 80.0)
        self.assertEqual(modes["shell"]["pass_at_1_pct"], 90.0)
        self.assertEqual(modes["codemode"]["pass_at_1_pct"], 100.0)
        self.assertEqual(modes["build"]["runs"], 10)

    def test_compilebench_speedup_vs_c(self):
        cb = self.payload()["compilebench"]
        self.assertTrue(cb["available"])
        self.assertEqual(cb["baseline"], "c-gcc")
        rows = {r["row"]: r for r in cb["rows"]}
        self.assertAlmostEqual(rows["c-gcc"]["geomean_speedup_vs_c"], 1.0, places=3)
        self.assertAlmostEqual(rows["axon-native"]["geomean_speedup_vs_c"], 0.4, places=3)
        self.assertAlmostEqual(rows["axon-interp"]["geomean_speedup_vs_c"], 0.025, places=3)
        self.assertEqual(rows["axon-native"]["benchmarks"], 3)
        self.assertEqual(rows["axon-native"]["median_ipc"], 1.2)
        self.assertEqual(rows["axon-native"]["median_compile_time_s"], 0.5)
        self.assertIsNone(rows["go"]["geomean_speedup_vs_c"])  # row absent from fixtures
        self.assertEqual(cb["rows"][0]["row"], "c-clang" if rows["c-clang"]["geomean_speedup_vs_c"] > 1 else "c-gcc")

    def test_fleet_metrics(self):
        fl = self.payload()["fleet"]
        self.assertTrue(fl["available"])
        self.assertEqual(fl["requests"], 20)
        self.assertEqual(fl["prompt_cache_hit_pct"], 20.0)
        self.assertEqual(fl["local_offload_pct"], 70.0)
        tiers = {t["tier"]: t for t in fl["tiers"]}
        self.assertEqual(tiers["tier_3_frontier"]["calls"], 6)
        self.assertEqual(tiers["tier_0_wasm"]["share_pct"], 50.0)
        self.assertGreater(fl["usd_saved_vs_frontier"], 0)
        self.assertGreater(fl["usd_actual"], 0)
        self.assertIsNone(fl["live"])

    def test_fleet_explicit_usd_and_live_stats(self):
        path = Path(self.tmp.name) / "explicit.jsonl"
        _jl(path, [{"tier": "tier_3", "usd_actual": 0.5, "usd_saved_vs_frontier": 0.0},
                   {"tier": "tier_1", "usd_actual": 0.0, "usd_saved_vs_frontier": 0.4}])
        live = {"schema": "fusen.router.stats/1", "ts_utc": "now", "total_saved_usd": 1.5,
                "stats": {"total_requests": 7, "tier0_memo_hits": 3}}
        fl = lb.aggregate_fusen(path, live_stats=live)
        self.assertEqual(fl["usd_model"], "explicit")
        self.assertEqual(fl["usd_actual"], 0.5)
        self.assertEqual(fl["usd_saved_vs_frontier"], 0.4)
        self.assertEqual(fl["live"]["total_requests"], 7)
        self.assertEqual(fl["live"]["total_saved_usd"], 1.5)

    def test_missing_sources_degrade_gracefully(self):
        missing = Path(self.tmp.name) / "does-not-exist"
        p = lb.build_payload(str(missing / "*.jsonl"), str(missing), str(missing / "x.jsonl"), live=False)
        self.assertFalse(p["harnessbench"]["available"])
        self.assertFalse(p["compilebench"]["available"])
        self.assertFalse(p["fleet"]["available"])
        self.assertEqual(p["harnessbench"]["rows"], [])
        self.assertEqual(len(p["compilebench"]["rows"]), len(lb.COMPILEBENCH_ROWS))
        html_out = lb.render_html(p)
        self.assertIn("no data", html_out)
        self.assertIn("# Forge Unified Leaderboard", lb.render_markdown(p))

    def test_unreachable_live_stats_is_none(self):
        self.assertIsNone(lb.fetch_fusen_stats("http://127.0.0.1:1/v1/fusen/stats", timeout=0.3))
        self.assertIsNone(lb.fetch_fusen_stats(None))

    def test_html_escapes_untrusted_values(self):
        p = self.payload()
        p["harnessbench"]["rows"][0]["harness"] = "<script>alert(1)</script>"
        out = lb.render_html(p)
        self.assertNotIn("<script>alert(1)</script>", out)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", out)

    def test_markdown_render(self):
        md = lb.render_markdown(self.payload())
        for needle in ("HarnessBench", "CompileBench", "Live Fleet", "oh-my-pi", "axon-native"):
            self.assertIn(needle, md)


class LeaderboardCliAndHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fx = Fixtures(cls.tmp.name)
        cfg = {"harnessbench_glob": cls.fx.hb_glob, "compilebench_dir": str(cls.fx.cb_dir),
               "fusen_jsonl": str(cls.fx.fusen), "no_live": True, "ttl": 0.0}
        cls.httpd = lb.LeaderboardServer(("127.0.0.1", 0), cfg)  # ephemeral port
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def get(self, path):
        url = "http://127.0.0.1:%d%s" % (self.port, path)
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.headers.get("Content-Type", ""), e.read().decode("utf-8")
            finally:
                e.close()

    def test_health(self):
        status, ctype, body = self.get("/health")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        self.assertEqual(json.loads(body), {"ok": True})

    def test_api_leaderboard(self):
        status, ctype, body = self.get("/api/leaderboard")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        data = json.loads(body)
        for key in ("harnessbench", "compilebench", "fleet", "generated_at"):
            self.assertIn(key, data)
        self.assertTrue(data["harnessbench"]["available"])
        self.assertEqual(data["fleet"]["requests"], 20)
        self.assertTrue(any(r["row"] == "axon-native" for r in data["compilebench"]["rows"]))

    def test_dashboard_html(self):
        status, ctype, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("<!doctype html>", body)
        self.assertIn("Auto-refresh", body)
        self.assertIn("sortTable", body)
        self.assertIn("oh-my-pi", body)
        self.assertIn("CompileBench", body)
        self.assertIn("Live Fleet", body)
        self.assertEqual(body.count("<table>"), 5)  # hb, modes, cb, fleet summary, fleet tiers

    def test_unknown_path_404(self):
        status, _, body = self.get("/nope")
        self.assertEqual(status, 404)
        self.assertFalse(json.loads(body)["ok"])

    def test_cli_snapshots_without_binding_port(self):
        out_json = Path(self.tmp.name) / "snap" / "lb.json"
        out_md = Path(self.tmp.name) / "snap" / "lb.md"
        rc = lb.main(["--no-live", "--harnessbench-glob", self.fx.hb_glob,
                      "--compilebench-dir", str(self.fx.cb_dir), "--fusen-jsonl", str(self.fx.fusen),
                      "--snapshot-json", str(out_json), "--snapshot-md", str(out_md)])
        self.assertEqual(rc, 0)
        data = json.loads(out_json.read_text())
        self.assertEqual(data["fleet"]["requests"], 20)
        self.assertIn("Forge Unified Leaderboard", out_md.read_text())


# ----------------------------------------------------------------------- #300

SAFE_NOW = dt.datetime(2026, 11, 3, 15, 0, tzinfo=dt.timezone.utc)
BLACKOUT_NOW = dt.datetime(2026, 11, 3, 8, 0, tzinfo=dt.timezone.utc)


class FlywheelSyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fx = Fixtures(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_fw(self, **kw):
        args = dict(harnessbench_glob=self.fx.hb_glob, compilebench_dir=str(self.fx.cb_dir),
                    fusen_jsonl=str(self.fx.fusen), turnrefs_glob=self.fx.tr_glob,
                    max_proposals=20, now=SAFE_NOW)
        args.update(kw)
        return fw.Flywheel(**args).run()

    def test_six_stage_state_machine(self):
        rep = self.run_fw()
        self.assertEqual(rep["stages"], ["BENCHMARK", "DIAGNOSE", "PATCH_BRIEF", "VERIFY", "CANARY", "MERGE_READY"])
        path = [h["from"] for h in rep["history"]] + [rep["history"][-1]["to"]]
        self.assertEqual(path, ["BENCHMARK", "DIAGNOSE", "PATCH_BRIEF", "VERIFY", "CANARY", "MERGE_READY", "MERGE_READY"])
        self.assertEqual(rep["final_stage"], "MERGE_READY")
        self.assertTrue(rep["dry_run"])

    def test_pillars_all_available(self):
        rep = self.run_fw()
        self.assertEqual({k: v["available"] for k, v in rep["pillars"].items()},
                         {"harnessbench": True, "compilebench": True, "fusen": True})

    def test_proposals_cover_all_three_pillars_and_are_ranked(self):
        rep = self.run_fw()
        props = rep["proposals"]
        self.assertEqual({p["pillar"] for p in props}, {"harnessbench", "compilebench", "fusen"})
        self.assertEqual([p["rank"] for p in props], list(range(1, len(props) + 1)))
        scores = [p["gain_score"] for p in props]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({p["id"] for p in props}), len(props))

    def test_proposal_schema_and_briefs(self):
        for p in self.run_fw()["proposals"]:
            for key in ("id", "pillar", "repo", "target_files", "severity", "estimated_gain", "diagnosis",
                        "micode_brief", "verify_cmd", "canary_sla", "auto_merge_gate"):
                self.assertTrue(p[key] not in (None, "", [], {}), "%s.%s empty" % (p["id"], key))
            self.assertIn(p["severity"], fw.SEVERITY_WEIGHT)
            self.assertIn("GOAL:", p["micode_brief"])
            self.assertIn("FILES:", p["micode_brief"])
            self.assertIn("VERIFY:", p["micode_brief"])
            self.assertIn("WrongAcc must stay 0", p["micode_brief"])
            self.assertIn(p["verify_cmd"], p["micode_brief"])
            self.assertGreater(len(p["verify_cmd"].split()), 2)
            self.assertTrue(all(isinstance(f, str) and f for f in p["target_files"]))

    def test_wrong_acc_zero_gate_enforced(self):
        for p in self.run_fw()["proposals"]:
            gate, sla = p["auto_merge_gate"], p["canary_sla"]
            self.assertEqual(gate["WrongAcc"], 0)
            self.assertTrue(gate["require_wrong_acc_eq_zero"])
            self.assertTrue(gate["no_merge_in_blackout"])
            self.assertTrue(gate["human_audit"])
            self.assertEqual(sla["WrongAcc"], 0)
            self.assertTrue(sla["rollback_on_breach"])

    def test_gate_decision_logic(self):
        p = fw.OptimizationProposal(id="x", pillar="fusen", repo="r", target_files=["f"], severity="low",
                                    estimated_gain="g", diagnosis="d", micode_brief="b", verify_cmd="v v v",
                                    canary_sla=fw.default_sla(), auto_merge_gate=fw.default_gate())
        G = fw.Flywheel.gate_decision
        self.assertTrue(G(p, SAFE_NOW, 0, True, True)["merge_ready"])
        self.assertIn("WrongAcc not measured", G(p, SAFE_NOW, None, True, True)["blocked_by"][0])
        self.assertIn("WrongAcc=1 != 0", G(p, SAFE_NOW, 1, True, True)["blocked_by"])
        self.assertFalse(G(p, SAFE_NOW, 0, False, True)["merge_ready"])
        self.assertFalse(G(p, SAFE_NOW, 0, True, False)["merge_ready"])
        blocked = G(p, BLACKOUT_NOW, 0, True, True)
        self.assertFalse(blocked["merge_ready"])
        self.assertTrue(any("blackout" in r for r in blocked["blocked_by"]))

    def test_blackout_window_boundaries(self):
        mk = lambda h, m: dt.datetime(2026, 11, 3, h, m, tzinfo=dt.timezone.utc)  # noqa: E731
        self.assertTrue(fw.in_blackout(mk(7, 25)))
        self.assertTrue(fw.in_blackout(mk(9, 54)))
        self.assertFalse(fw.in_blackout(mk(7, 24)))
        self.assertFalse(fw.in_blackout(mk(9, 55)))
        self.assertTrue(fw.in_blackout(dt.datetime(2026, 11, 3, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=2)))))

    def test_dry_run_never_merge_ready_and_never_runs_verify(self):
        calls = []
        rep = fw.Flywheel(self.fx.hb_glob, str(self.fx.cb_dir), str(self.fx.fusen), self.fx.tr_glob,
                          5, True, SAFE_NOW, verify_runner=lambda p: calls.append(p) or True).run()
        self.assertEqual(calls, [])
        for p in rep["proposals"]:
            self.assertEqual(p["evidence"]["verify"], {"status": "planned", "ran": False})
            self.assertFalse(p["evidence"]["gate"]["merge_ready"])
            self.assertIn("WrongAcc not measured", p["evidence"]["gate"]["blocked_by"])
            self.assertNotEqual(p["stage"], "MERGE_READY")

    def test_blackout_run_reports_blackout(self):
        rep = self.run_fw(now=BLACKOUT_NOW)
        self.assertTrue(rep["blackout_now"])
        for p in rep["proposals"]:
            self.assertTrue(any("blackout" in r for r in p["evidence"]["gate"]["blocked_by"]))

    def test_max_proposals_cap(self):
        rep = self.run_fw(max_proposals=3)
        self.assertEqual(len(rep["proposals"]), 3)
        self.assertEqual(len({p["pillar"] for p in rep["proposals"]}), 3)  # one slot per pillar kept
        self.assertEqual(len(self.run_fw(max_proposals=1)["proposals"]), 1)

    def test_harnessbench_gap_report(self):
        gap = fw.micode_gap_report(sorted(Path(self.fx.hb_dir).glob("*.jsonl")))
        self.assertTrue(gap["available"])
        metrics = {g["metric"]: g for g in gap["gaps"]}
        self.assertEqual(metrics["median_wall_ms"]["peer"], "oh-my-pi")
        self.assertEqual(metrics["median_ttft_ms"]["peer"], "oh-my-pi")
        self.assertEqual(metrics["usd_per_pass"]["peer"], "pi")  # cheapest passing peer
        self.assertIn("mean_retries", metrics)
        self.assertIn("mean_parallel_tools", metrics)
        self.assertNotIn("weak", [g["peer"] for g in gap["gaps"]])  # failing peer never a reference

    def test_compilebench_gap_and_hot_loop_diagnosis(self):
        cb = fw.compilebench_gaps(self.fx.cb_dir)
        self.assertTrue(cb["available"])
        self.assertEqual(cb["benches"], 3)  # warmup ignored
        native = [g for g in cb["gaps"] if g["subject"] == "axon-native"]
        self.assertEqual(len(native), 3)
        self.assertAlmostEqual(native[0]["ratio"], 2.5, places=2)
        self.assertEqual(native[0]["ref"], "c-gcc")
        self.assertEqual(native[0]["hot"], ["hot_loop"])
        cause, files, _ = fw._cb_cause(native[0])
        self.assertIn("backend-bound 55%", cause)
        self.assertIn("L1d miss 12%", cause)
        self.assertTrue(any(f.endswith("codegen/mod.rs") for f in files))
        interp = fw._cb_cause([g for g in cb["gaps"] if g["subject"] == "axon-interp"][0])
        self.assertTrue(interp[1][0].endswith("interp.rs"))

    def test_fusen_waste_audit(self):
        a = fw.fusen_waste_audit(self.fx.fusen, self.fx.tr_glob)
        self.assertTrue(a["available"])
        self.assertEqual(a["routing_requests"], 20)
        self.assertEqual(a["frontier_share_pct"], 30.0)
        self.assertEqual(a["router_cache_hit_pct"], 20.0)
        self.assertEqual(a["turns_sampled"], 30)
        self.assertEqual(a["max_tokens_truncations"], 3)
        self.assertEqual(a["missing_upstream_model"], 10)
        self.assertEqual(a["cache_eligible_turns"], 30)
        self.assertEqual(a["prompt_cache_miss_pct"], round(100 * 24 / 30, 2))
        self.assertEqual(a["top_burn_routes"][0]["route"], "fusen-local")
        self.assertGreater(a["top_burn_routes"][0]["usd"], 0)

    def test_fusen_byte_cap_is_respected(self):
        capped = fw.fusen_waste_audit(self.fx.fusen, self.fx.tr_glob, byte_cap=1500)
        self.assertLess(capped["turns_sampled"], 30)
        self.assertGreater(capped["turns_sampled"], 0)

    def test_fusen_proposals_from_audit(self):
        ids = {p.id for p in fw.fusen_proposals(fw.fusen_waste_audit(self.fx.fusen, self.fx.tr_glob))}
        self.assertEqual(ids, {"fw-prompt-cache-miss", "fw-max-tokens-truncation",
                               "fw-missing-upstream-model", "fw-frontier-burn"})

    def test_fusen_router_is_proposal_target_only(self):
        # #300 must never write to fusen_router.py; confirm the module has no write path to it.
        src = (HERE / "autonomous_flywheel_p300.py").read_text()
        self.assertNotIn("write_text(\"tools/forge_inkling_eval/fusen_router.py", src)
        self.assertNotIn("subprocess", src)

    def test_missing_everything_yields_empty_but_valid_report(self):
        nowhere = Path(self.tmp.name) / "nowhere"
        rep = fw.Flywheel(str(nowhere / "*.jsonl"), str(nowhere), str(nowhere / "r.jsonl"),
                          str(nowhere / "t-*.jsonl"), 5, True, SAFE_NOW).run()
        self.assertEqual(rep["proposals"], [])
        self.assertEqual(rep["final_stage"], "MERGE_READY")
        self.assertFalse(any(v["available"] for v in rep["pillars"].values()))
        self.assertIn("No proposals", fw.render_markdown(rep))

    def test_cli_json_and_markdown_outputs(self):
        out_json = Path(self.tmp.name) / "out" / "fw.json"
        out_md = Path(self.tmp.name) / "out" / "fw.md"
        rc = fw.main(["--dry-run", "--max-proposals", "4", "--harnessbench-glob", self.fx.hb_glob,
                      "--compilebench-dir", str(self.fx.cb_dir), "--fusen-jsonl", str(self.fx.fusen),
                      "--turnrefs-glob", self.fx.tr_glob, "--out-json", str(out_json), "--out-md", str(out_md)])
        self.assertEqual(rc, 0)
        data = json.loads(out_json.read_text())
        self.assertEqual(len(data["proposals"]), 4)
        self.assertTrue(data["dry_run"])
        md = out_md.read_text()
        self.assertIn("# Autonomous Flywheel Proposals (#300)", md)
        self.assertIn("BENCHMARK → DIAGNOSE → PATCH_BRIEF → VERIFY → CANARY → MERGE_READY", md)
        self.assertIn("WrongAcc == 0", md)
        for p in data["proposals"]:
            self.assertIn(p["id"], md)
            self.assertIn(p["verify_cmd"], md)


class LiveWorkspaceSmokeTests(unittest.TestCase):
    """Read-only smoke over the real local paths; skips pillars that are absent on this host."""

    def test_flywheel_live_smoke_is_read_only(self):
        watched = [Path(fw.FUSEN_ROUTING_JSONL), HERE / "fusen_router.py"]
        before = [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in watched]
        rep = fw.Flywheel(max_proposals=5, now=SAFE_NOW).run()
        after = [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in watched]
        self.assertEqual(before, after)
        self.assertTrue(rep["dry_run"])
        self.assertLessEqual(len(rep["proposals"]), 5)
        json.dumps(rep, default=str)
        for p in rep["proposals"]:
            self.assertEqual(p["auto_merge_gate"]["WrongAcc"], 0)
            self.assertIn("WrongAcc", p["micode_brief"])

    def test_leaderboard_live_smoke(self):
        p = lb.build_payload(live=False)
        json.dumps(p, default=str)
        self.assertIn("harnessbench", p)
        self.assertIn("<html", lb.render_html(p))

    def test_flywheel_cli_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o.json"
            r = subprocess.run([sys.executable, str(HERE / "autonomous_flywheel_p300.py"), "--dry-run",
                                "--max-proposals", "5", "--out-json", str(out)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("[p300]", r.stdout)
            self.assertLessEqual(len(json.loads(out.read_text())["proposals"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
