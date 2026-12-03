"""Unit tests for Wave 4 Pillar 4 items #331-#340 (`fusen_tier0_v4.py`)."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_tier0_v4 as t0  # noqa: E402


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _hdrs(**over: str) -> dict[str, str]:
    h = {k: "v" for k in t0.REQUIRED_FUSEN_HEADERS}
    h.update(over)
    return h


class RustProxyCutoverParityTests(unittest.TestCase):  # #331
    def test_identical_pairs_are_ready(self) -> None:
        p = t0.RustProxyCutoverParity(min_samples=5)
        for _ in range(5):
            r = p.compare({"status": 200, "headers": _hdrs(), "body": "a", "latency_ms": 1.0},
                          {"status": 200, "headers": _hdrs(), "body": "a", "latency_ms": 0.1})
            self.assertTrue(r["parity"])
        rep = p.report()
        self.assertEqual(rep["parity_rate"], 1.0)
        self.assertTrue(rep["meets_p50_target"])
        self.assertTrue(rep["ready_for_cutover"])
        self.assertEqual(rep["speedup_x"], 10.0)

    def test_missing_canonical_header_detected(self) -> None:
        p = t0.RustProxyCutoverParity()
        bad = _hdrs()
        del bad["X-Fusen-Trace-Id"]
        self.assertEqual(p.missing_headers(bad), ["X-Fusen-Trace-Id"])
        # header lookup is case-insensitive
        self.assertEqual(p.missing_headers({k.lower(): "v" for k in t0.REQUIRED_FUSEN_HEADERS}), [])
        r = p.compare({"status": 200, "headers": _hdrs()}, {"status": 200, "headers": bad})
        self.assertFalse(r["parity"])
        self.assertIn("rust missing X-Fusen-Trace-Id", r["problems"])

    def test_header_status_body_mismatch_blocks_cutover(self) -> None:
        p = t0.RustProxyCutoverParity(min_samples=1)
        r = p.compare({"status": 200, "headers": _hdrs(**{"X-Fusen-Tier": "a"}), "body": "x", "latency_ms": 1},
                      {"status": 500, "headers": _hdrs(**{"X-Fusen-Tier": "b"}), "body": "y", "latency_ms": 0.1})
        self.assertEqual(len(r["problems"]), 3)
        rep = p.report()
        self.assertFalse(rep["ready_for_cutover"])
        self.assertEqual(rep["mismatches"], 1)

    def test_slow_rust_misses_p50_target(self) -> None:
        p = t0.RustProxyCutoverParity(min_samples=1)
        p.compare({"status": 200, "headers": _hdrs(), "latency_ms": 1}, {"status": 200, "headers": _hdrs(), "latency_ms": 0.5})
        rep = p.report()
        self.assertFalse(rep["meets_p50_target"])
        self.assertFalse(rep["ready_for_cutover"])

    def test_insufficient_samples_not_ready(self) -> None:
        p = t0.RustProxyCutoverParity(min_samples=10)
        p.compare({"status": 200, "headers": _hdrs(), "latency_ms": 1}, {"status": 200, "headers": _hdrs(), "latency_ms": 0.1})
        self.assertFalse(p.report()["ready_for_cutover"])


class TwoTierSemanticMemoTests(unittest.TestCase):  # #332
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.db = Path(self._td.name) / "sub" / "fusen_memo.sqlite"
        self.clk = Clock()

    def _memo(self, **kw):
        m = t0.TwoTierSemanticMemo(self.db, clock=self.clk, **kw)
        self.addCleanup(m.close)
        return m

    def test_l1_hit_after_put_and_normalization(self) -> None:
        m = self._memo()
        self.assertTrue(m.put("What is  Rust?", "a language", saved_usd_per_hit=0.02))
        r = m.get("what is rust?")
        self.assertEqual((r["hit"], r["tier"], r["response"]), (True, "l1", "a language"))
        self.assertLess(r["latency_ms"], t0.L1_HIT_TARGET_MS)
        s = m.stats()
        self.assertEqual(s["l1_hits"], 1)
        self.assertTrue(s["meets_l1_target"])
        self.assertAlmostEqual(s["saved_usd"], 0.02)

    def test_miss_and_hit_rate(self) -> None:
        m = self._memo()
        self.assertEqual(m.get("nothing")["tier"], "miss")
        m.put("q", "a")
        m.get("q")
        self.assertEqual(m.stats()["hit_rate"], 0.5)
        self.assertFalse(m.put("   ", "x"))

    def test_l2_persistence_across_instances_and_promotion(self) -> None:
        m1 = self._memo()
        m1.put("persist me", "resp", saved_usd_per_hit=0.5)
        m1.close()
        m2 = t0.TwoTierSemanticMemo(self.db, clock=self.clk)
        self.addCleanup(m2.close)
        r = m2.get("persist me")
        self.assertEqual((r["tier"], r["response"]), ("l2", "resp"))
        self.assertEqual(m2.get("persist me")["tier"], "l1")  # promoted
        self.assertEqual(m2.stats()["l2_hits"], 1)
        self.assertAlmostEqual(m2.stats()["saved_usd"], 1.0)

    def test_l2_schema_compatible_with_fusen_memo(self) -> None:
        m = self._memo()
        m.put("schema check", "ok")
        con = sqlite3.connect(str(self.db))
        cols = {r[1] for r in con.execute("PRAGMA table_info(memo_entries)")}
        row = con.execute("SELECT namespace, response FROM memo_entries").fetchone()
        con.close()
        self.assertTrue({"norm_hash", "namespace", "response", "expires_at", "hit_count",
                         "saved_usd_per_hit", "tokens_json"} <= cols)
        self.assertEqual(row, ("qa", "ok"))
        # and the production reader can read our row
        import loopgate_cost_shield as lcs
        prod = lcs.SemanticMemoCache(db_path=self.db, clock=self.clk)
        self.addCleanup(prod._conn.close)
        self.assertTrue(prod.get("schema check").hit)

    def test_l1_ttl_expiry_falls_back_to_l2(self) -> None:
        m = self._memo(l1_ttl_s=10, l2_ttl_s=1000)
        m.put("ttl", "v")
        self.clk.now += 11
        self.assertEqual(m.get("ttl")["tier"], "l2")

    def test_l2_ttl_expiry_is_miss_and_deletes_row(self) -> None:
        m = self._memo(l1_ttl_s=5, l2_ttl_s=10)
        m.put("gone", "v")
        self.clk.now += 11
        self.assertEqual(m.get("gone")["tier"], "miss")
        con = sqlite3.connect(str(self.db))
        n = con.execute("SELECT COUNT(*) FROM memo_entries").fetchone()[0]
        con.close()
        self.assertEqual(n, 0)

    def test_lru_eviction_keeps_recent_but_l2_still_serves(self) -> None:
        m = self._memo(l1_capacity=2)
        for i in range(3):
            m.put(f"p{i}", f"r{i}")
        self.assertEqual(m.stats()["l1_size"], 2)
        self.assertEqual(m.get("p0")["tier"], "l2")
        with self.assertRaises(ValueError):
            t0.TwoTierSemanticMemo(":memory:", l1_capacity=0)


class PrefixCacheAffinityRouterTests(unittest.TestCase):  # #333
    def _body(self, user: str = "hi", sysmsg: str = "sys", tools=("Read", "Bash")) -> dict:
        return {"system": sysmsg, "tools": [{"name": n} for n in tools],
                "messages": [{"role": "user", "content": user}]}

    def test_prefix_hash_stable_across_turns(self) -> None:
        r = t0.PrefixCacheAffinityRouter(t0.UPSTREAMS)
        b1 = self._body()
        b2 = self._body()
        b2["messages"] += [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}]
        self.assertEqual(r.prefix_hash(b1), r.prefix_hash(b2))
        self.assertNotEqual(r.prefix_hash(b1), r.prefix_hash(self._body(sysmsg="other")))
        self.assertNotEqual(r.prefix_hash(b1), r.prefix_hash(self._body(tools=("Read",))))

    def test_multi_turn_sessions_stay_pinned_and_meet_target(self) -> None:
        r = t0.PrefixCacheAffinityRouter(t0.UPSTREAMS)
        sessions = [self._body(user=f"session {i}") for i in range(50)]
        first = {i: r.route(b)["backend"] for i, b in enumerate(sessions)}
        for _ in range(20):
            for i, b in enumerate(sessions):
                self.assertEqual(r.route(b)["backend"], first[i])
        s = r.stats()
        self.assertGreaterEqual(s["prefix_hit_rate"], t0.PREFIX_HIT_TARGET)
        self.assertTrue(s["meets_target"])
        self.assertGreater(len({*first.values()}), 1)  # load actually spreads

    def test_failover_only_moves_pins_on_dead_backend_and_recovery_is_sticky(self) -> None:
        r = t0.PrefixCacheAffinityRouter(t0.UPSTREAMS)
        hashes = [f"h{i}" for i in range(100)]
        before = {h: r.route(h)["backend"] for h in hashes}
        victim = before[hashes[0]]
        r.mark_down(victim)
        after = {h: r.route(h) for h in hashes}
        for h in hashes:
            if before[h] != victim:
                self.assertEqual(after[h]["backend"], before[h])
                self.assertFalse(after[h]["failover"])
            else:
                self.assertNotEqual(after[h]["backend"], victim)
                self.assertTrue(after[h]["failover"])
        r.mark_up(victim)
        for h in hashes:  # recovered node must not steal pins back
            self.assertEqual(r.route(h)["backend"], after[h]["backend"])

    def test_deterministic_across_instances_and_no_healthy_error(self) -> None:
        a = t0.PrefixCacheAffinityRouter(["a", "b", "c"])
        b = t0.PrefixCacheAffinityRouter(["c", "b", "a"])
        self.assertEqual(a.route("x")["backend"], b.route("x")["backend"])
        for n in "abc":
            a.mark_down(n)
        with self.assertRaises(RuntimeError):
            a.route("x")
        with self.assertRaises(ValueError):
            t0.PrefixCacheAffinityRouter([])


class FastDecisionScorerCacheTests(unittest.TestCase):  # #334
    def setUp(self) -> None:
        self.calls: list[list[str]] = []

        def scorer(prompts):
            self.calls.append(list(prompts))
            return [{"difficulty": 0.5, "p": p} for p in prompts]

        self.scorer = scorer

    def test_micro_batch_single_rpc_with_dedupe(self) -> None:
        c = t0.FastDecisionScorerCache(self.scorer)
        out = c.score_many(["Fix bug 12", "fix  bug 99", "other task"])
        self.assertEqual(len(out), 3)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.calls[0]), 2)  # digit-quantized duplicate shared
        self.assertEqual(out[0], out[1])

    def test_memoized_second_call_skips_scorer(self) -> None:
        c = t0.FastDecisionScorerCache(self.scorer)
        c.score("explain this")
        c.score("Explain  THIS")
        self.assertEqual(len(self.calls), 1)
        s = c.stats()
        self.assertEqual((s["hits"], s["misses"], s["scorer_calls"]), (1, 1, 1))
        self.assertEqual(s["hit_rate"], 0.5)

    def test_ttl_and_capacity(self) -> None:
        clk = Clock()
        c = t0.FastDecisionScorerCache(self.scorer, capacity=2, ttl_s=10, clock=clk)
        c.score("a")
        clk.now += 11
        c.score("a")
        self.assertEqual(len(self.calls), 2)
        for p in ("b", "c", "d"):
            c.score(p)
        self.assertLessEqual(len(c._cache), 2)

    def test_latency_tracking_meets_target_with_fast_scorer(self) -> None:
        c = t0.FastDecisionScorerCache(self.scorer)
        for i in range(20):
            c.score("same prompt")
        s = c.stats()
        self.assertTrue(s["meets_target"])
        self.assertLess(s["p50_ms"], t0.DECISION_EFFECTIVE_TARGET_MS)
        self.assertLessEqual(s["p50_ms"], s["p95_ms"])

    def test_returned_results_are_copies(self) -> None:
        c = t0.FastDecisionScorerCache(self.scorer)
        r = c.score("x")
        r["difficulty"] = 99
        self.assertEqual(c.score("x")["difficulty"], 0.5)


class DynamicThinkingBudgetControllerTests(unittest.TestCase):  # #335
    def test_difficulty_maps_to_four_levels(self) -> None:
        c = t0.DynamicThinkingBudgetController()
        self.assertEqual([c.budget(d) for d in (0.0, 0.1, 0.2, 0.39, 0.5, 0.74, 0.8, 1.0)],
                         [0, 0, 256, 256, 1024, 1024, 4096, 4096])
        self.assertEqual(c.budget(-5), 0)
        self.assertEqual(c.budget(5), 4096)

    def test_tool_depth_steps_down_but_not_for_hardest(self) -> None:
        c = t0.DynamicThinkingBudgetController()
        self.assertEqual(c.budget(0.5, tool_turn_depth=0), 1024)
        self.assertEqual(c.budget(0.5, tool_turn_depth=3), 256)
        self.assertEqual(c.budget(0.1, tool_turn_depth=9), 0)
        self.assertEqual(c.budget(0.95, tool_turn_depth=9), 4096)

    def test_requested_budget_is_an_upper_bound(self) -> None:
        c = t0.DynamicThinkingBudgetController()
        self.assertEqual(c.budget(0.95, requested=1024), 1024)
        self.assertEqual(c.budget(0.95, requested=0), 0)

    def test_apply_rewrites_thinking_and_counts_savings(self) -> None:
        c = t0.DynamicThinkingBudgetController()
        body = {"model": "m", "thinking": {"type": "enabled", "budget_tokens": 4096}}
        out = c.apply(body, 0.3)
        self.assertEqual(out["thinking"]["budget_tokens"], 256)
        self.assertEqual(body["thinking"]["budget_tokens"], 4096)  # input untouched
        off = c.apply(body, 0.0)
        self.assertEqual(off["thinking"], {"type": "disabled"})
        self.assertEqual(c.apply({"model": "m"}, 0.1), {"model": "m"})
        s = c.stats()
        self.assertEqual(s["tokens_saved"], (4096 - 256) + 4096)
        self.assertEqual(s["decisions"], 2)
        self.assertGreater(s["est_usd_saved"], 0)


class SpeculativeLocalFirstDispatcherTests(unittest.TestCase):  # #336
    def _make(self, verifier=None, **kw):
        self.log: list[str] = []
        return t0.SpeculativeLocalFirstDispatcher(
            lambda r: self.log.append("local") or "L",
            lambda r: self.log.append("frontier") or "F", verifier, **kw)

    def test_high_confidence_local_without_verifier(self) -> None:
        d = self._make(verifier=lambda r: False)
        out = d.dispatch({}, 0.95)
        self.assertEqual((out["model"], out["escalated"]), ("fusen-local", False))
        self.assertEqual(self.log, ["local"])

    def test_medium_confidence_local_when_verified(self) -> None:
        d = self._make(verifier=lambda r: True)
        out = d.dispatch({}, 0.7)
        self.assertEqual((out["model"], out["reason"]), ("fusen-local", "verified"))

    def test_medium_confidence_escalates_on_verifier_reject(self) -> None:
        d = self._make(verifier=lambda r: False)
        out = d.dispatch({}, 0.7)
        self.assertEqual((out["model"], out["reason"]), ("claude-sonnet-4-6", "verifier_rejected"))
        self.assertEqual(self.log, ["local", "frontier"])  # local ran speculatively first

    def test_low_confidence_goes_straight_to_sonnet(self) -> None:
        d = self._make()
        out = d.dispatch({}, 0.2)
        self.assertEqual((out["model"], out["reason"]), ("claude-sonnet-4-6", "low_confidence"))
        self.assertEqual(self.log, ["frontier"])

    def test_local_share_tracks_toward_target(self) -> None:
        d = self._make(verifier=lambda r: True)
        for c in [0.9] * 8 + [0.6] + [0.1]:
            d.dispatch({}, c)
        s = d.stats()
        self.assertEqual((s["total"], s["local_served"], s["escalations"]), (10, 9, 1))
        self.assertTrue(s["meets_target"])
        with self.assertRaises(ValueError):
            t0.SpeculativeLocalFirstDispatcher(lambda r: 0, lambda r: 0, medium=0.9, high=0.5)


class DynamicToolSchemaPrunerTests(unittest.TestCase):  # #337
    TOOLS = [{"name": n, "description": "d" * 200} for n in ("Read", "Bash", "Edit", "Grep")]

    def _body(self, text="explain this module", model="fusen-local", msgs=None):
        return {"model": model, "tools": [dict(t) for t in self.TOOLS],
                "messages": msgs or [{"role": "user", "content": text}]}

    def test_pure_qa_prunes_to_core_and_preserves_input(self) -> None:
        p = t0.DynamicToolSchemaPruner()
        body = self._body()
        r = p.prune(body)
        self.assertTrue(r["pruned"])
        self.assertEqual(r["reason"], "pure_qa")
        self.assertEqual([t["name"] for t in r["body"]["tools"]], ["Read"])
        self.assertEqual(len(body["tools"]), 4)
        self.assertGreater(p.stats()["chars_saved"], 0)

    def test_frontier_models_never_pruned(self) -> None:
        p = t0.DynamicToolSchemaPruner()
        r = p.prune(self._body(model="claude-sonnet-4-6"))
        self.assertFalse(r["pruned"])
        self.assertEqual(r["reason"], "non_local_model")

    def test_single_tool_turn_keeps_used_tool_in_original_order(self) -> None:
        p = t0.DynamicToolSchemaPruner()
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": [{"type": "tool_use", "name": "Grep", "id": "1", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "x"}]}]
        r = p.prune(self._body(msgs=msgs))
        self.assertEqual(r["reason"], "single_tool")
        self.assertEqual([t["name"] for t in r["body"]["tools"]], ["Read", "Grep"])

    def test_prompt_mention_keeps_tool(self) -> None:
        r = t0.DynamicToolSchemaPruner().prune(self._body(text="please run bash for me"))
        self.assertEqual([t["name"] for t in r["body"]["tools"]], ["Read", "Bash"])

    def test_session_sticky_set_only_grows_for_prefix_stability(self) -> None:
        p = t0.DynamicToolSchemaPruner()
        r1 = p.prune(self._body(text="use edit now"), session_id="s")
        r2 = p.prune(self._body(text="just explain"), session_id="s")
        n1 = [t["name"] for t in r1["body"]["tools"]]
        n2 = [t["name"] for t in r2["body"]["tools"]]
        self.assertEqual(n1, ["Read", "Edit"])
        self.assertEqual(n2, n1)  # Edit stays; prefix byte-identical
        r3 = p.prune(self._body(text="grep it"), session_id="s")
        self.assertEqual([t["name"] for t in r3["body"]["tools"]], ["Read", "Edit", "Grep"])

    def test_no_tools_noop(self) -> None:
        r = t0.DynamicToolSchemaPruner().prune({"model": "fusen-local", "messages": []})
        self.assertEqual((r["pruned"], r["reason"]), (False, "no_tools"))


class SessionCostCapGuardTests(unittest.TestCase):  # #338
    def _guard(self):
        return t0.SessionCostCapGuard(session_soft=2, session_hard=6, day_soft=20, day_hard=50, clock=Clock(1.7e9))

    def test_below_soft_cap_unchanged(self) -> None:
        g = self._guard()
        g.record("s", 1.0)
        d = g.decide("s", "claude-opus-4-6")
        self.assertEqual((d["model"], d["level"], d["downgraded"]), ("claude-opus-4-6", "ok", False))

    def test_soft_cap_ladder_steps(self) -> None:
        g = self._guard()
        g.record("s", 2.5)   # first half of soft..hard band -> 1 step
        self.assertEqual(g.decide("s", "claude-opus-4-6")["model"], "claude-sonnet-4-6")
        g.record("s", 2.0)   # 4.5 -> second half -> 2 steps
        d = g.decide("s", "claude-opus-4-6")
        self.assertEqual((d["model"], d["level"]), ("gemini-2.5-flash", "soft"))
        self.assertEqual(g.decide("s", "claude-sonnet-4-6")["model"], "fusen-local")

    def test_hard_cap_forces_local(self) -> None:
        g = self._guard()
        g.record("s", 6.0)
        for m in t0.DOWNGRADE_LADDER:
            d = g.decide("s", m)
            self.assertEqual(d["model"], "fusen-local")
        self.assertEqual(g.decide("s", "claude-opus-4-6")["level"], "hard")
        self.assertEqual(g.decide("s", "gemini-2.5-pro")["model"], "fusen-local")

    def test_session_isolation_and_day_cap(self) -> None:
        g = self._guard()
        g.record("a", 6.0)
        self.assertEqual(g.decide("b", "claude-opus-4-6")["model"], "claude-opus-4-6")
        g2 = self._guard()
        for i in range(6):
            g2.record(f"s{i}", 9.0)  # 54 > day hard 50, each session under its own cap? 9 > hard 6 -> still day
        self.assertEqual(g2.decide("fresh", "claude-opus-4-6")["model"], "fusen-local")

    def test_day_rollover_resets_day_spend(self) -> None:
        clk = Clock(1.7e9)
        g = t0.SessionCostCapGuard(session_soft=100, session_hard=200, day_soft=1, day_hard=2, clock=clk)
        g.record("s", 3.0)
        self.assertEqual(g.decide("s", "claude-opus-4-6")["model"], "fusen-local")
        clk.now += 86400
        self.assertEqual(g.decide("s", "claude-opus-4-6")["model"], "claude-opus-4-6")

    def test_ladder_order_and_validation(self) -> None:
        self.assertEqual(t0.DOWNGRADE_LADDER,
                         ("claude-opus-4-6", "claude-sonnet-4-6", "gemini-2.5-flash", "fusen-local"))
        with self.assertRaises(ValueError):
            t0.SessionCostCapGuard(session_soft=5, session_hard=1)


class AutoSonnetABTelemetryTests(unittest.TestCase):  # #339
    def _fill(self, ab, arm, n, solved_frac, cost):
        for i in range(n):
            ab.record(arm, i < int(n * solved_frac), cost)

    def test_usd_per_solved(self) -> None:
        ab = t0.AutoSonnetABTelemetry()
        ab.record("all-sonnet", True, 0.10)
        ab.record("all-sonnet", False, 0.10)
        ab.record("all-sonnet", True, 0.10)
        s = ab.arm_stats("all-sonnet")
        self.assertEqual((s["n"], s["solved"]), (3, 2))
        self.assertAlmostEqual(s["usd_per_solved"], 0.15)
        self.assertIsNone(ab.arm_stats("fusen-local")["usd_per_solved"])

    def test_equivalent_arm_and_savings(self) -> None:
        ab = t0.AutoSonnetABTelemetry()
        self._fill(ab, "all-sonnet", 400, 0.9, 0.10)   # n large enough to prove a 5pt margin
        self._fill(ab, "claude-fusen", 400, 0.9, 0.02)
        rep = ab.report()
        self.assertTrue(rep["comparison"]["claude-fusen"]["equivalent"])
        self.assertAlmostEqual(rep["comparison"]["claude-fusen"]["savings_vs_baseline_pct"], 80.0)

    def test_inferior_arm_not_equivalent(self) -> None:
        ab = t0.AutoSonnetABTelemetry()
        self._fill(ab, "all-sonnet", 100, 0.9, 0.10)
        self._fill(ab, "fusen-local", 100, 0.5, 0.0)
        self.assertFalse(ab.equivalence("fusen-local")["equivalent"])

    def test_insufficient_samples_and_baseline(self) -> None:
        ab = t0.AutoSonnetABTelemetry()
        ab.record("all-sonnet", True, 0.1)
        ab.record("fusen-local", True, 0.0)
        self.assertEqual(ab.equivalence("fusen-local")["reason"], "insufficient_samples")
        self.assertEqual(ab.equivalence("all-sonnet")["reason"], "baseline")
        self.assertEqual(json.loads(json.dumps(ab.report()))["baseline"], "all-sonnet")


class SubMsCircuitBreakerTests(unittest.TestCase):  # #340
    def _cb(self, **kw):
        self.clk = Clock(0.0)
        args = dict(clock=self.clk, consecutive=3, open_s=10, probe_successes=2, window_s=30,
                    min_requests=5, error_rate=0.5)
        args.update(kw)
        return t0.SubMsCircuitBreaker(**args)

    def test_covers_all_five_upstreams_closed_by_default(self) -> None:
        cb = self._cb()
        self.assertEqual(set(cb.snapshot()), {"gpu0", "megapc-wsl", "openai-codex", "anthropic", "gemini"})
        self.assertTrue(all(cb.state(u) == "closed" for u in t0.UPSTREAMS))

    def test_consecutive_failures_open_then_half_open_then_close(self) -> None:
        cb = self._cb()
        for _ in range(3):
            cb.record("gpu0", False)
        self.assertEqual(cb.state("gpu0"), "open")
        self.assertFalse(cb.allow("gpu0"))
        self.clk.now = 9.9
        self.assertEqual(cb.state("gpu0"), "open")
        self.clk.now = 10.0
        self.assertEqual(cb.state("gpu0"), "half_open")
        self.assertTrue(cb.allow("gpu0"))       # one probe slot
        self.assertFalse(cb.allow("gpu0"))      # no second concurrent probe
        cb.record("gpu0", True)
        self.assertEqual(cb.state("gpu0"), "half_open")  # needs 2 successes
        self.assertTrue(cb.allow("gpu0"))
        self.assertEqual(cb.record("gpu0", True), "closed")
        self.assertTrue(cb.allow("gpu0"))

    def test_half_open_probe_failure_reopens_with_fresh_cooldown(self) -> None:
        cb = self._cb()
        for _ in range(3):
            cb.record("anthropic", False)
        self.clk.now = 10.0
        self.assertTrue(cb.allow("anthropic"))
        self.assertEqual(cb.record("anthropic", False), "open")
        self.clk.now = 15.0
        self.assertEqual(cb.state("anthropic"), "open")
        self.clk.now = 20.0
        self.assertEqual(cb.state("anthropic"), "half_open")
        self.assertEqual(cb.trips, 2)

    def test_sliding_window_error_rate_trips_and_old_events_expire(self) -> None:
        cb = self._cb(consecutive=99)
        for ok in (True, False, True, False):   # 50% but only 4 samples
            cb.record("gemini", ok)
        self.assertEqual(cb.state("gemini"), "closed")
        self.assertEqual(cb.record("gemini", False), "open")  # 3/5 >= 0.5
        cb2 = self._cb(consecutive=99)
        for ok in (False, True, False, True):
            cb2.record("gpu0", ok)
        self.clk.now = 31.0                       # all four fall out of the window
        for ok in (True, True, True, True, False):
            cb2.record("gpu0", ok)
        self.assertEqual(cb2.state("gpu0"), "closed")

    def test_timeout_counts_as_failure_and_success_resets_streak(self) -> None:
        cb = self._cb()
        cb.record("megapc-wsl", True, timeout=True)
        cb.record("megapc-wsl", True, timeout=True)
        cb.record("megapc-wsl", True)
        cb.record("megapc-wsl", True, timeout=True)
        self.assertEqual(cb.state("megapc-wsl"), "closed")
        cb.record("megapc-wsl", True, timeout=True)
        self.assertEqual(cb.record("megapc-wsl", True, timeout=True), "open")

    def test_upstreams_are_independent_and_failover_is_fast(self) -> None:
        cb = self._cb()
        for _ in range(3):
            cb.record("gpu0", False)
        pick = cb.pick(["gpu0", "megapc-wsl", "anthropic"])
        self.assertEqual((pick["upstream"], pick["skipped"], pick["failover"]), ("megapc-wsl", ["gpu0"], True))
        self.assertLess(pick["decision_ms"], t0.FAILOVER_TARGET_MS)
        self.assertTrue(cb.stats()["meets_target"])
        self.assertEqual(cb.state("anthropic"), "closed")

    def test_all_open_returns_none(self) -> None:
        cb = self._cb()
        for u in ("gpu0", "gemini"):
            for _ in range(3):
                cb.record(u, False)
        self.assertIsNone(cb.pick(["gpu0", "gemini"])["upstream"])


class CliAndHelpersTests(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = t0.main(argv)
        return rc, buf.getvalue()

    def test_cli_summary_json(self) -> None:
        rc, out = self._run(["--summary"])
        data = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual((data["wave"], data["pillar"], data["items"]), (4, 4, "331-340"))
        self.assertTrue(data["self_test_ok"])
        self.assertEqual(sorted(data["components"]), [str(i) for i in range(331, 341)])
        self.assertEqual(data["targets"]["thinking_budgets"], [0, 256, 1024, 4096])
        self.assertEqual(data["downgrade_ladder"][-1], "fusen-local")

    def test_cli_self_test_all_pass(self) -> None:
        rc, out = self._run(["--self-test"])
        data = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["checks"]), 10)
        self.assertTrue(all(data["checks"].values()))

    def test_cli_no_args_prints_help(self) -> None:
        rc, out = self._run([])
        self.assertEqual(rc, 0)
        self.assertIn("--summary", out)

    def test_percentile_helper(self) -> None:
        self.assertEqual(t0._percentile([], 50), 0.0)
        self.assertEqual(t0._percentile([1, 2, 3, 4], 50), 2.0)
        self.assertEqual(t0._percentile([1, 2, 3, 4], 95), 4.0)


if __name__ == "__main__":
    unittest.main()
