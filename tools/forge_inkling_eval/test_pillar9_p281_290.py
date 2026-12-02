#!/usr/bin/env python3
"""Tests for Pillar 9 cloud economics #281-#290 (synthetic fixtures, temp dirs)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cloud_economics_p281_290 as ce  # noqa: E402


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = ce.main(argv)
    return rc, out.getvalue(), err.getvalue()


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()


# --------------------------------------------------------------------------
class Test281Gemini(TmpCase):
    def test_missing_everything(self):
        pf = ce.GeminiTier25Preflight(self.td / "gemini.env", environ={})
        r = pf.check()
        self.assertFalse(r["ready"])
        self.assertFalse(r["env_file_exists"])
        self.assertTrue(any("GEMINI_API_KEY" in i for i in r["issues"]))

    def test_key_in_env_only(self):
        pf = ce.GeminiTier25Preflight(self.td / "nope.env", environ={"GEMINI_API_KEY": "x"})
        self.assertTrue(pf.check()["ready"])

    def test_file_key_and_mode(self):
        p = self.td / "gemini.env"
        p.write_text("# c\nGEMINI_API_KEY=secret123\n")
        os.chmod(p, 0o644)
        r = ce.GeminiTier25Preflight(p, environ={}).check()
        self.assertTrue(r["api_key_in_file"])
        self.assertFalse(r["env_file_mode_ok"])
        self.assertFalse(r["ready"])
        os.chmod(p, 0o600)
        r = ce.GeminiTier25Preflight(p, environ={}).check()
        self.assertTrue(r["ready"])
        self.assertNotIn("secret123", json.dumps(r))

    def test_template_is_chmod_600_and_no_real_key(self):
        pf = ce.GeminiTier25Preflight(self.td / "gemini.env", environ={})
        path = pf.write_template()
        self.assertTrue(path.endswith("gemini.env.example"))
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertIn("REPLACE_ME", Path(path).read_text())

    def test_savings_200k(self):
        s = ce.GeminiTier25Preflight.estimate_savings(200_000, output_tokens=0)
        self.assertAlmostEqual(s["opus_usd"], 3.0, places=4)
        self.assertAlmostEqual(s["gemini_flash_usd"], 0.03, places=4)
        self.assertGreater(s["saved_pct"], 98.0)

    def test_savings_1m_with_output(self):
        s = ce.GeminiTier25Preflight.estimate_savings(1_000_000, output_tokens=1000)
        self.assertAlmostEqual(s["opus_usd"], 15.075, places=3)
        self.assertAlmostEqual(s["gemini_flash_usd"], 0.1506, places=4)

    def test_negative_rejected(self):
        with self.assertRaises(ValueError):
            ce.GeminiTier25Preflight.estimate_savings(-1)


# --------------------------------------------------------------------------
class Test282Arbitrage(unittest.TestCase):
    def test_table_has_all_providers(self):
        names = ce.MultiProviderArbitrageRouter().table
        for k in ("anthropic/opus", "anthropic/sonnet", "anthropic/haiku",
                  "gemini/2.5-flash", "gemini/2.5-pro", "openai/gpt-4.1",
                  "deepseek/v3", "local/fleet"):
            self.assertIn(k, names)
        self.assertEqual(names["local/fleet"]["in"], 0.0)

    def test_local_wins_on_pure_score(self):
        r = ce.MultiProviderArbitrageRouter().rank(sensitivity="public")
        self.assertEqual(r["choice"], "local/fleet")

    def test_sensitive_never_leaves_host(self):
        r = ce.MultiProviderArbitrageRouter().rank(sensitivity="sensitive")
        self.assertEqual([x["provider"] for x in r["ranking"]], ["local/fleet"])
        self.assertTrue(all(e["reason"] == "privacy" for e in r["excluded"]))

    def test_sensitive_with_local_removed_has_no_choice(self):
        r = ce.MultiProviderArbitrageRouter().rank(sensitivity="sensitive",
                                                    deny={"local/fleet"})
        self.assertIsNone(r["choice"])

    def test_internal_excludes_public_deepseek(self):
        r = ce.MultiProviderArbitrageRouter().rank(sensitivity="internal")
        self.assertNotIn("deepseek/v3", [x["provider"] for x in r["ranking"]])

    def test_min_quality_filters(self):
        r = ce.MultiProviderArbitrageRouter().rank(sensitivity="public", min_quality=0.95)
        self.assertEqual(r["choice"], "anthropic/opus")

    def test_price_update_changes_choice(self):
        router = ce.MultiProviderArbitrageRouter()
        router.update_price("local/fleet", in_=0)  # extra key harmless
        router.update_price("gemini/2.5-flash", **{"in": 0.0, "out": 0.0, "latency_s": 0.1})
        self.assertEqual(router.select(sensitivity="internal"), "gemini/2.5-flash")
        with self.assertRaises(KeyError):
            router.update_price("nope", quality=1)

    def test_score_formula(self):
        router = ce.MultiProviderArbitrageRouter()
        r = router.rank(10_000, 500, sensitivity="public")
        row = next(x for x in r["ranking"] if x["provider"] == "anthropic/sonnet")
        usd = router.turn_cost("anthropic/sonnet", 10_000, 500)
        self.assertAlmostEqual(row["score"], 0.90 / (usd * 4.0), places=6)

    def test_bad_sensitivity(self):
        with self.assertRaises(ValueError):
            ce.MultiProviderArbitrageRouter().rank(sensitivity="secret")

    def test_from_file_merges(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.json"
            p.write_text(json.dumps({"openai/gpt-4.1": {"in": 0.01}}))
            r = ce.MultiProviderArbitrageRouter.from_file(p)
            self.assertEqual(r.table["openai/gpt-4.1"]["in"], 0.01)
            self.assertEqual(r.table["openai/gpt-4.1"]["out"], 8.0)


# --------------------------------------------------------------------------
class Test283Budget(TmpCase):
    def test_default_ceiling(self):
        self.assertEqual(ce.SessionFrontierBudgetGuard().ceiling, 2.50)

    def test_allow_then_confirm_then_downgrade(self):
        g = ce.SessionFrontierBudgetGuard()
        st = g.record("s1", input_tokens=100_000)  # $1.50
        self.assertEqual(st["action"], "allow")
        self.assertAlmostEqual(st["remaining_usd"], 1.0, places=4)
        st = g.record("s1", input_tokens=100_000)  # $3.00 > 2.5
        self.assertEqual(st["action"], "confirm")
        self.assertFalse(st["allowed"])
        self.assertEqual(st["remaining_usd"], 0.0)
        st = g.record("s1", input_tokens=200_000)  # $6.00 > 5.0 hard
        self.assertEqual(st["action"], "downgrade_local")

    def test_confirm_unlocks_up_to_hard_ceiling(self):
        g = ce.SessionFrontierBudgetGuard()
        g.record("s", input_tokens=200_000)  # $3.00
        self.assertEqual(g.status("s")["action"], "confirm")
        g.confirm("s")
        self.assertEqual(g.status("s")["action"], "allow")

    def test_sessions_isolated(self):
        g = ce.SessionFrontierBudgetGuard()
        g.record("a", input_tokens=500_000)
        self.assertEqual(g.status("b")["action"], "allow")
        self.assertEqual(g.status("b")["spent_usd"], 0.0)

    def test_cache_costs_tracked(self):
        g = ce.SessionFrontierBudgetGuard()
        st = g.record("c", cache_read=1_000_000, cache_write=100_000, output_tokens=10_000)
        # 1.5 + 1.875 + 0.75
        self.assertAlmostEqual(st["spent_usd"], 4.125, places=4)
        a = g.sessions["c"]
        self.assertEqual((a["cache_read"], a["cache_write"], a["output"]),
                         (1_000_000, 100_000, 10_000))

    def test_projected_turn_check(self):
        g = ce.SessionFrontierBudgetGuard()
        g.record("p", input_tokens=100_000)
        self.assertEqual(g.check_turn("p", 50_000)["action"], "allow")     # 2.25
        self.assertEqual(g.check_turn("p", 100_000)["action"], "confirm")  # 3.0

    def test_persistence(self):
        sp = self.td / "b.json"
        ce.SessionFrontierBudgetGuard(state_path=sp).record("z", input_tokens=10_000)
        g2 = ce.SessionFrontierBudgetGuard(state_path=sp)
        self.assertAlmostEqual(g2.status("z")["spent_usd"], 0.15, places=4)

    def test_status_shape(self):
        st = ce.SessionFrontierBudgetGuard().status("x")
        self.assertEqual(set(st), {"session_id", "allowed", "spent_usd",
                                   "remaining_usd", "action"})


# --------------------------------------------------------------------------
class Test284WarmKeeper(unittest.TestCase):
    def setUp(self):
        self.k = ce.PromptCacheWarmKeeper()

    def test_window_boundaries(self):
        self.assertFalse(self.k.should_ping(269.9, 200_000))
        self.assertTrue(self.k.should_ping(270, 200_000))
        self.assertTrue(self.k.should_ping(299.9, 200_000))
        self.assertFalse(self.k.should_ping(300, 200_000))

    def test_context_floor(self):
        self.assertFalse(self.k.should_ping(280, 149_999))
        self.assertTrue(self.k.should_ping(280, 150_000))

    def test_cold_cost_clamped_to_band(self):
        self.assertEqual(self.k.cold_rewrite_usd(10_000), 3.75)
        self.assertEqual(self.k.cold_rewrite_usd(150_000), 3.75)
        self.assertAlmostEqual(self.k.cold_rewrite_usd(300_000), 5.625, places=3)
        self.assertEqual(self.k.cold_rewrite_usd(2_000_000), 8.20)

    def test_roi_net(self):
        r = self.k.roi(300_000)
        self.assertAlmostEqual(r["net_usd"], 5.615, places=3)
        self.assertTrue(r["worthwhile"])
        r = self.k.roi(300_000, expected_resume_prob=0.001)
        self.assertFalse(r["worthwhile"])

    def test_plan_filters(self):
        plan = self.k.plan([
            {"session_id": "hot", "idle_s": 280, "context_tokens": 200_000},
            {"session_id": "small", "idle_s": 280, "context_tokens": 10_000},
            {"session_id": "early", "idle_s": 100, "context_tokens": 200_000},
            {"session_id": "dead", "idle_s": 400, "context_tokens": 200_000},
            {"session_id": "unlikely", "idle_s": 280, "context_tokens": 200_000,
             "resume_prob": 0.0},
        ])
        self.assertEqual([p["session_id"] for p in plan], ["hot"])
        self.assertEqual(plan[0]["ping_usd"], 0.01)


# --------------------------------------------------------------------------
class Test286Batch(TmpCase):
    def make(self):
        q = ce.BatchApiDeferralQueue(self.td / "q.jsonl", now=lambda: 1000.0)
        q.enqueue("doc1", "Write docs for module A", category="doc_gen", max_tokens=1000)
        q.enqueue("tests1", "Generate bulk tests", category="bulk_tests", priority=1,
                  system="You are a tester")
        q.enqueue("audit1", "Audit repo", category="repo_audit", model="claude-opus-4")
        return q

    def test_enqueue_persists_jsonl(self):
        q = self.make()
        lines = (self.td / "q.jsonl").read_text().strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(json.loads(lines[0])["enqueued_at"], 1000.0)
        self.assertEqual(len(q.pending()), 3)

    def test_enqueue_validation(self):
        q = ce.BatchApiDeferralQueue(self.td / "q.jsonl")
        with self.assertRaises(ValueError):
            q.enqueue("", "x")

    def test_payload_format_and_priority(self):
        q = self.make()
        pl = q.build_payloads()
        self.assertEqual(len(pl), 3)
        self.assertTrue(pl[0]["custom_id"].endswith("-tests1"))  # priority 1 first
        self.assertEqual(pl[0]["params"]["system"], "You are a tester")
        self.assertEqual(pl[0]["params"]["messages"][0]["role"], "user")
        self.assertNotIn("system", pl[1]["params"])
        ids = [p["custom_id"] for p in pl]
        self.assertEqual(len(set(ids)), 3)

    def test_write_jsonl_is_valid(self):
        q = self.make()
        dest, n = q.write_jsonl(self.td / "out" / "batch.jsonl")
        self.assertEqual(n, 3)
        for line in Path(dest).read_text().splitlines():
            obj = json.loads(line)
            self.assertIn("custom_id", obj)
            self.assertIn("max_tokens", obj["params"])

    def test_savings_is_50_percent(self):
        q = ce.BatchApiDeferralQueue(self.td / "q.jsonl")
        recs = [{"model": "claude-sonnet-4-5", "prompt_tokens": 1_000_000, "max_tokens": 0}]
        s = q.estimate_savings(recs)
        self.assertAlmostEqual(s["full_usd"], 3.0)
        self.assertAlmostEqual(s["saved_usd"], 1.5)
        self.assertEqual(s["discount_pct"], 50)

    def test_empty_queue_savings(self):
        q = ce.BatchApiDeferralQueue(self.td / "none.jsonl")
        self.assertEqual(q.estimate_savings()["tasks"], 0)
        self.assertEqual(q.build_payloads(), [])

    def test_submit_command_uses_batches_endpoint_and_is_not_run(self):
        q = self.make()
        cmd = q.submit_command(self.td / "b.jsonl")
        self.assertIn("/v1/messages/batches", cmd)
        self.assertIn("ANTHROPIC_API_KEY", cmd)


# --------------------------------------------------------------------------
class Test287GitHook(TmpCase):
    def setUp(self):
        super().setUp()
        (self.td / ".git" / "hooks").mkdir(parents=True)
        self.h = ce.LocalGitReviewHook()

    def test_scripts_target_local_router_and_model(self):
        for kind in ("pre-push", "prepare-commit-msg"):
            s = self.h.script(kind)
            self.assertTrue(s.startswith("#!/bin/sh"))
            self.assertIn("127.0.0.1:18496", s)
            self.assertIn("fusen-local", s)
            self.assertNotIn("api.anthropic.com", s)
            self.assertIn("exit 0", s)

    def test_bad_kind(self):
        with self.assertRaises(ValueError):
            self.h.script("post-commit")

    def test_dry_run_default_writes_nothing(self):
        r = self.h.install(self.td)
        self.assertTrue(r["dry_run"])
        self.assertFalse(r["installed"])
        self.assertFalse((self.td / ".git" / "hooks" / "pre-push").exists())

    def test_real_install_executable(self):
        r = self.h.install(self.td, kind="prepare-commit-msg", dry_run=False)
        p = Path(r["path"])
        self.assertTrue(p.is_file())
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o755)
        r2 = self.h.install(self.td, kind="prepare-commit-msg", dry_run=True)
        self.assertTrue(r2["would_overwrite"])

    def test_not_a_repo(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                self.h.install(td)

    def test_script_is_valid_sh(self):
        import shutil
        import subprocess
        sh = shutil.which("sh")
        if not sh:
            self.skipTest("no sh")
        for kind in ("pre-push", "prepare-commit-msg"):
            p = self.td / ("hook-" + kind)
            p.write_text(self.h.script(kind))
            res = subprocess.run([sh, "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)


# --------------------------------------------------------------------------
class Test288Alerts(TmpCase):
    def turns(self):
        return [
            {"session_id": "big", "usd": 3.0, "cache_read_tokens": 990, "cache_write_tokens": 10},
            {"session_id": "big", "usd": 2.5, "cache_read_tokens": 990, "cache_write_tokens": 10},
            {"session_id": "cold", "usd": 0.5, "cache_read_tokens": 500, "cache_write_tokens": 500},
            {"session_id": "fine", "usd": 1.0, "cache_read_tokens": 980, "cache_write_tokens": 20},
        ]

    def test_spend_and_cache_alerts(self):
        t = [0.0]
        al = ce.RealtimeSpendAndCacheAlert(now=lambda: t[0])
        alerts = al.evaluate(self.turns())
        kinds = {(a["alert"], a["session_id"]) for a in alerts}
        self.assertEqual(kinds, {("spend", "big"), ("cache_hit_rate", "cold")})

    def test_threshold_exact_not_alert(self):
        al = ce.RealtimeSpendAndCacheAlert()
        self.assertEqual(al.evaluate([{"session_id": "e", "usd": 5.0,
                                       "cache_read_tokens": 100}]), [])

    def test_cooldown_dedupe(self):
        t = [0.0]
        al = ce.RealtimeSpendAndCacheAlert(cooldown_s=600, now=lambda: t[0])
        self.assertEqual(len(al.evaluate(self.turns())), 2)
        t[0] = 100
        self.assertEqual(al.evaluate(self.turns()), [])
        t[0] = 700
        self.assertEqual(len(al.evaluate(self.turns())), 2)

    def test_reads_routing_log(self):
        p = self.td / "fusen_routing.jsonl"
        write_jsonl(p, self.turns())
        with open(p, "a") as fh:
            fh.write("not json\n")
        al = ce.RealtimeSpendAndCacheAlert()
        self.assertEqual(len(al.evaluate(routing_log=p)), 2)

    def test_emit_json_lines(self):
        al = ce.RealtimeSpendAndCacheAlert(now=lambda: 1.0)
        lines = al.emit(al.evaluate(self.turns()))
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["severity"], "warn")

    def test_webhook_called_only_when_configured(self):
        al = ce.RealtimeSpendAndCacheAlert(webhook_url="http://hook.invalid/x")
        calls = []
        al.post = lambda url, payload: calls.append((url, payload))
        al.emit(al.evaluate(self.turns()), sink="webhook")
        self.assertEqual(len(calls), 2)
        al2 = ce.RealtimeSpendAndCacheAlert()
        al2.post = lambda *a: calls.append("bad")
        al2.emit(al2.evaluate(self.turns()), sink="webhook")
        self.assertNotIn("bad", calls)

    def test_desktop_hook_invoked(self):
        al = ce.RealtimeSpendAndCacheAlert()
        seen = []
        al.desktop_notify = lambda a: seen.append(a["alert"])
        al.emit(al.evaluate(self.turns()), desktop=True)
        self.assertEqual(sorted(seen), ["cache_hit_rate", "spend"])

    def test_no_cache_data_no_cache_alert(self):
        al = ce.RealtimeSpendAndCacheAlert()
        self.assertEqual(al.evaluate([{"session_id": "n", "usd": 0.1}]), [])


# --------------------------------------------------------------------------
class Test289RoiReport(TmpCase):
    def recs(self):
        r = []
        for _ in range(10):
            r.append({"features": ["ToolRAG", "cache_control"], "model": "inkling-2-mini"})
        for _ in range(4):
            r.append({"features": "duplicate_reread_suppression,fusen-decision",
                      "model": "qwen3.8-coder", "device": "5090", "verifier": ".wasm"})
        r.append({"features": ["bogus"]})
        return r

    def test_all_features_present(self):
        rep = ce.WeeklyFeatureRoiReport().attribute(self.recs(), days=7)
        self.assertEqual({r["feature"] for r in rep["rows"]}, set(ce.FEATURES))
        self.assertEqual(len(ce.FEATURES), 8)

    def test_attribution_math(self):
        rep = ce.WeeklyFeatureRoiReport().attribute(self.recs(), days=7)
        row = {r["feature"]: r for r in rep["rows"]}
        self.assertEqual(row["ToolRAG"]["turns"], 10)
        self.assertAlmostEqual(row["ToolRAG"]["saved_usd_week"], 10 * 0.042 * 0.44, places=4)
        self.assertAlmostEqual(row["ToolRAG"]["saved_usd_day"],
                               row["ToolRAG"]["saved_usd_week"] / 7, places=4)
        self.assertEqual(row["Inkling-2-Mini"]["turns"], 10)
        self.assertEqual(row["Qwen3.8"]["turns"], 4)
        self.assertEqual(row["5090"]["turns"], 4)
        self.assertEqual(row[".wasm"]["turns"], 4)
        self.assertEqual(row["duplicate_reread_suppression"]["turns"], 4)
        self.assertAlmostEqual(rep["total_saved_usd_week"],
                               sum(r["saved_usd_week"] for r in rep["rows"]), places=3)

    def test_sorted_descending(self):
        rows = ce.WeeklyFeatureRoiReport().attribute(self.recs())["rows"]
        vals = [r["saved_usd_day"] for r in rows]
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_empty_records(self):
        rep = ce.WeeklyFeatureRoiReport().attribute([])
        self.assertEqual(rep["total_saved_usd_day"], 0.0)

    def test_markdown_and_json_written(self):
        w = ce.WeeklyFeatureRoiReport()
        rep = w.attribute(self.recs())
        paths = w.write(rep, self.td / "rep")
        md = Path(paths["markdown"]).read_text()
        self.assertIn("| ToolRAG |", md)
        self.assertIn("/day", md)
        self.assertEqual(json.loads(Path(paths["json"]).read_text())["records_scanned"], 15)

    def test_baseline_override(self):
        w = ce.WeeklyFeatureRoiReport(baselines={"ToolRAG": 1.0}, ratios={"ToolRAG": 0.5})
        rep = w.attribute([{"features": ["ToolRAG"]}], days=1)
        self.assertAlmostEqual(rep["rows"][0]["saved_usd_day"], 0.5)


# --------------------------------------------------------------------------
class Test290Checkpoint(TmpCase):
    def mgr(self, **kw):
        t = kw.pop("t", [0.0])
        return ce.GcpSpotCheckpointManager("run1", self.td / "ck", now=lambda: t[0], **kw), t

    def test_interval_default_120s(self):
        self.assertEqual(ce.GcpSpotCheckpointManager.INTERVAL_S, 120.0)

    def test_due_logic(self):
        m, t = self.mgr()
        self.assertTrue(m.due()[0])
        m.save(10)
        t[0] = 119
        self.assertFalse(m.due()[0])
        t[0] = 120
        self.assertTrue(m.due()[0])

    def test_versioned_save_and_resume(self):
        m, t = self.mgr()
        self.assertEqual(m.resume(), {"resumable": False, "start_step": 0})
        m.save(100, metrics={"loss": 1.5})
        t[0] = 130
        m.save(250, metrics={"loss": 0.9})
        r = m.resume()
        self.assertTrue(r["resumable"])
        self.assertEqual((r["start_step"], r["version"]), (250, 2))
        self.assertEqual(r["metrics"]["loss"], 0.9)
        self.assertEqual(len(list((self.td / "ck").glob("ckpt-*.json"))), 2)

    def test_resume_from_new_instance(self):
        m, _ = self.mgr()
        m.save(42)
        m2, _ = self.mgr()
        self.assertEqual(m2.resume()["start_step"], 42)

    def test_atomic_no_tmp_leftovers(self):
        m, _ = self.mgr()
        m.save(1)
        names = os.listdir(self.td / "ck")
        self.assertFalse([n for n in names if n.startswith("manifest.json.") or ".tmp" in n])
        json.loads((self.td / "ck" / "manifest.json").read_text())

    def test_corrupt_manifest_falls_back(self):
        m, _ = self.mgr()
        m.save(5)
        (self.td / "ck" / "manifest.json").write_text("{broken")
        self.assertFalse(m.resume()["resumable"])

    def test_gcs_commands(self):
        m, _ = self.mgr(bucket="my-bucket/")
        self.assertIn("gsutil -m rsync -r", m.gcs_sync_command())
        self.assertTrue(m.gcs_sync_command().endswith("gs://my-bucket/run1"))
        self.assertIn("gs://my-bucket/run1", m.gcs_restore_command())
        m2, _ = self.mgr()
        self.assertIsNone(m2.gcs_sync_command())
        self.assertIsNone(m2.gcs_restore_command())


# --------------------------------------------------------------------------
class TestCli(TmpCase):
    def test_help_without_args(self):
        rc, out, _ = run_cli([])
        self.assertEqual(rc, 0)
        self.assertIn("--roi-report", out)

    def test_gemini_preflight_json(self):
        rc, out, _ = run_cli(["--gemini-preflight", "--json",
                              "--gemini-env", str(self.td / "g.env"),
                              "--write-template"])
        data = json.loads(out)
        self.assertIn("savings", data)
        self.assertTrue((self.td / "g.env.example").is_file())
        self.assertIn(rc, (0, 1))

    def test_arbitrage_sensitive(self):
        rc, out, _ = run_cli(["--arbitrage", "--sensitivity", "sensitive", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["choice"], "local/fleet")

    def test_arbitrage_text(self):
        rc, out, _ = run_cli(["--arbitrage"])
        self.assertIn("choice:", out)

    def test_budget_status(self):
        rc, out, _ = run_cli(["--budget-status", "sess9", "--state-dir", str(self.td),
                              "--json"])
        self.assertEqual(json.loads(out)["action"], "allow")

    def test_alert_check(self):
        log = self.td / "r.jsonl"
        write_jsonl(log, [{"session_id": "a", "usd": 9.0, "cache_read_tokens": 100}])
        rc, out, _ = run_cli(["--alert-check", str(log)])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out.splitlines()[0])["alert"], "spend")
        write_jsonl(log, [{"session_id": "a", "usd": 1.0, "cache_read_tokens": 100}])
        rc, out, _ = run_cli(["--alert-check", str(log)])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out)["ok"])

    def test_roi_report(self):
        log = self.td / "r.jsonl"
        write_jsonl(log, [{"features": ["ToolRAG"]}, {"features": ["cache_control"]}])
        rc, out, _ = run_cli(["--roi-report", str(log), "--out-dir", str(self.td / "o")])
        self.assertEqual(rc, 0)
        self.assertIn("Weekly Feature ROI", out)
        self.assertTrue((self.td / "o" / "weekly_feature_roi.md").is_file())
        self.assertTrue((self.td / "o" / "weekly_feature_roi.json").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
