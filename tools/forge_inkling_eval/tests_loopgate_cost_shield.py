#!/usr/bin/env python3
"""
Comprehensive unit tests for Loopgate Cost Shield (Pillar B #26-#30 + #49).

Run:
    python3 -m unittest /home/cklaus/projects/axon/tools/forge_inkling_eval/tests_loopgate_cost_shield.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import loopgate_cost_shield as lcs  # noqa: E402


def _make_turn(
    *,
    turn_id: str = "t1",
    session_id: str = "sess-1",
    ts: str = "2026-12-01T10:00:00.000Z",
    route: str = "anthropic-direct",
    model: str = "claude-opus-5-5",
    status: int = 200,
    stop_reason: str = "tool_use",
    rework_kind: str = "tool_continuation",
    prompt_prefix_hash: str = "pref-aaa",
    in_tok: int = 100,
    cw_tok: int = 0,
    cr_tok: int = 50_000,
    out_tok: int = 200,
    thinking_tok: int = 0,
    tool_uses: list[dict] | None = None,
    text_out: str = "",
    messages: list[dict] | None = None,
    messages_ref: list[str] | None = None,
) -> dict:
    content: list[dict] = []
    if text_out:
        content.append({"type": "text", "text": text_out})
    for idx, tu in enumerate(tool_uses or []):
        content.append({
            "type": "tool_use",
            "id": f"toolu_{idx}",
            "name": tu["name"],
            "input": tu.get("input", {}),
        })
    inp: dict = {"model": model}
    if messages is not None:
        inp["messages"] = messages
    if messages_ref is not None:
        inp["messages_ref"] = messages_ref
    return {
        "turn_id": turn_id,
        "session_id": session_id,
        "ts": ts,
        "route": route,
        "status": status,
        "rework_kind": rework_kind,
        "prompt_prefix_hash": prompt_prefix_hash,
        "latency_ms": 1200,
        "signals": {
            "rework_kind": rework_kind,
            "tool_calls": [{"name": tu["name"]} for tu in (tool_uses or [])],
        },
        "input": inp,
        "output": {
            "model": model,
            "stop_reason": stop_reason,
            "content": content,
            "usage": {
                "input_tokens": in_tok,
                "cache_creation_input_tokens": cw_tok,
                "cache_read_input_tokens": cr_tok,
                "output_tokens": out_tok,
                "output_tokens_details": {"thinking_tokens": thinking_tok},
            },
        },
    }


# ═════════════════════════════════════════════════════════════════════════════
# 1. (#26) SemanticMemoCache Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestSemanticMemoCache(unittest.TestCase):
    def test_disk_persistence_exact_and_normalized_hit(self) -> None:
        now = [1000.0]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "memo.sqlite3"
            cache = lcs.SemanticMemoCache(db, jaccard_threshold=0.92, default_ttl_seconds=600.0, clock=lambda: now[0])
            stored = cache.put(
                "Explain how cargo clippy lint warnings work in Rust workspace at 2026-12-01T10:00:00Z",
                "Clippy checks lints across all workspace crates.",
                namespace="doc",
                estimated_usd_per_hit=0.25,
            )
            self.assertTrue(stored)
            cache.close()

            # Reopen from disk and verify normalized exact hit despite different timestamp/UUID/case
            cache2 = lcs.SemanticMemoCache(db, jaccard_threshold=0.92, default_ttl_seconds=600.0, clock=lambda: now[0])
            res = cache2.get(
                "  EXPLAIN how cargo clippy lint warnings work in rust workspace at 2026-12-02T22:15:00Z  ",
                namespace="doc",
            )
            self.assertTrue(res.hit)
            self.assertEqual(res.match_type, "exact")
            self.assertEqual(res.similarity, 1.0)
            self.assertEqual(res.response, "Clippy checks lints across all workspace crates.")
            st = cache2.stats()
            self.assertEqual(st["hits"], 1)
            self.assertEqual(st["exact_hits"], 1)
            self.assertEqual(st["entries"], 1)
            self.assertAlmostEqual(st["estimated_usd_saved"], 0.25, places=4)
            cache2.close()

    def test_token_jaccard_threshold_boundary(self) -> None:
        cache = lcs.SemanticMemoCache(":memory:", jaccard_threshold=0.92)
        # 13 unique tokens
        base_q = "what does rust borrow checker enforce for mutable references across async tokio tasks"
        self.assertTrue(cache.put(base_q, "Exclusive mutable aliasing rules apply.", namespace="qa"))

        # Add 1 extra token -> 13 / 14 = 0.9285 >= 0.92 -> Jaccard HIT!
        near_q = base_q + " today"
        res_hit = cache.get(near_q, namespace="qa")
        self.assertTrue(res_hit.hit)
        self.assertEqual(res_hit.match_type, "jaccard")
        self.assertGreaterEqual(res_hit.similarity, 0.92)

        # Add 2 extra tokens -> 13 / 15 = 0.8667 < 0.92 -> MISS!
        far_q = base_q + " today please"
        res_miss = cache.get(far_q, namespace="qa")
        self.assertFalse(res_miss.hit)
        self.assertEqual(res_miss.match_type, "miss")

        st = cache.stats()
        self.assertEqual(st["jaccard_hits"], 1)
        self.assertEqual(st["misses"], 1)
        cache.close()

    def test_ttl_expiration_and_purge(self) -> None:
        now = [5000.0]
        cache = lcs.SemanticMemoCache(":memory:", default_ttl_seconds=60.0, clock=lambda: now[0])
        self.assertTrue(cache.put("what is wilson score interval in python", "Binomial CI formula.", namespace="qa"))

        now[0] = 5059.0
        self.assertTrue(cache.get("what is wilson score interval in python", namespace="qa").hit)

        now[0] = 5061.0
        res_exp = cache.get("what is wilson score interval in python", namespace="qa")
        self.assertFalse(res_exp.hit)
        self.assertEqual(res_exp.match_type, "expired")
        self.assertEqual(cache.stats()["ttl_expirations"], 1)

        # Test purge_expired for another entry
        self.assertTrue(cache.put("explain git status porcelain output", "Machine readable status.", namespace="doc", ttl_seconds=10.0))
        now[0] = 5080.0
        purged = cache.purge_expired()
        self.assertEqual(purged, 1)
        self.assertEqual(cache.stats()["entries"], 0)
        cache.close()

    def test_zero_leak_secret_rejection_and_readonly_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "sec.sqlite3"
            cache = lcs.SemanticMemoCache(db, reject_secrets=True)

            # Secrets in prompt, response, and metadata must ALL be rejected
            self.assertFalse(cache.put("explain sk-ant-api03-SECRETSECRETSECRETSECRET1234", "No.", namespace="qa"))
            self.assertFalse(cache.put("what is the token format", "Use ghp_1234567890abcdefghij1234567890", namespace="qa"))
            self.assertFalse(cache.put("explain aws auth", "ok", namespace="qa", metadata={"k": "AKIAIOSFODNN7EXAMPLE"}))
            self.assertFalse(cache.put("explain pem", "-----BEGIN RSA PRIVATE KEY-----\nabc", namespace="qa"))

            st = cache.stats()
            self.assertEqual(st["secret_rejections"], 4)
            self.assertEqual(st["entries"], 0)

            # Mutating tool / bash must be rejected by read-only gate
            self.assertFalse(cache.put("update main.rs", "done", tools=["_edit"], namespace="qa"))
            self.assertFalse(cache.put("run git commit", "done", bash_commands=["git commit -m 'x'"], namespace="lint"))
            self.assertTrue(cache.put("run clippy check", "0 warnings", bash_commands=["cargo clippy --all"], namespace="lint"))
            self.assertEqual(cache.stats()["non_cacheable_skips"], 2)
            self.assertEqual(cache.stats()["entries"], 1)
            cache.close()

            # Verify raw SQLite file bytes contain none of the rejected secrets
            raw_db = db.read_bytes()
            self.assertNotIn(b"sk-ant-api03", raw_db)
            self.assertNotIn(b"ghp_1234567890", raw_db)
            self.assertNotIn(b"AKIAIOSFODNN7EXAMPLE", raw_db)

    def test_scrub_before_store_mode(self) -> None:
        cache = lcs.SemanticMemoCache(":memory:", reject_secrets=False, scrub_before_store=True)
        ok = cache.put(
            "explain why Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456ghi789 fails",
            "Expired JWT token header.",
            namespace="qa",
        )
        self.assertTrue(ok)
        # Ensure nothing stored contains a secret
        rows = cache._conn.execute("SELECT norm_text, response FROM memo_entries").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertFalse(lcs.contains_secret(rows[0][0]))
        self.assertFalse(lcs.contains_secret(rows[0][1]))
        cache.close()


# ═════════════════════════════════════════════════════════════════════════════
# 2. (#27) TurnPhaseDownshifter Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestTurnPhaseDownshifter(unittest.TestCase):
    def test_phase_classification_all_three_phases(self) -> None:
        ds = lcs.TurnPhaseDownshifter()

        # 1) plan_arch -> Opus
        plan_turn = _make_turn(
            rework_kind="first_turn",
            out_tok=1500,
            thinking_tok=800,
            text_out="Let's design the architecture and invariants for the system.",
        )
        d_plan = ds.classify_turn(plan_turn)
        self.assertEqual(d_plan.phase, lcs.PHASE_PLAN_ARCH)
        self.assertEqual(d_plan.target_model, "claude-opus-5-5")
        self.assertEqual(d_plan.saved_usd, 0.0)

        # 2) edit_refactor -> Sonnet / Qwen3.8
        edit_turn = _make_turn(
            out_tok=400,
            tool_uses=[{"name": "_edit", "input": {"input": "[src/lib.rs#ABCD]\nPUT 10:\n+fn foo() {}"}}],
        )
        d_edit = ds.classify_turn(edit_turn)
        self.assertEqual(d_edit.phase, lcs.PHASE_EDIT_REFACTOR)
        self.assertIn("sonnet", d_edit.target_model.lower())
        self.assertGreater(d_edit.saved_usd, 0.0)
        self.assertLess(d_edit.downshifted_usd, d_edit.original_usd)

        # 3) ops_parse_commit -> GPU 0 Inkling-2-Mini ($0.00)
        ops_turn = _make_turn(
            out_tok=120,
            tool_uses=[{"name": "_bash", "input": {"command": "git status && cargo test --lib"}}],
        )
        d_ops = ds.classify_turn(ops_turn)
        self.assertEqual(d_ops.phase, lcs.PHASE_OPS_PARSE_COMMIT)
        self.assertIn("inkling-2-mini", d_ops.target_model.lower())
        self.assertEqual(d_ops.downshifted_usd, 0.0)
        self.assertAlmostEqual(d_ops.saved_usd, d_ops.original_usd, places=6)

        # 4) Already-local turn never produces negative or bogus savings
        local_turn = _make_turn(route="model-substitute", model="claude-qwen", out_tok=200)
        d_loc = ds.classify_turn(local_turn)
        self.assertEqual(d_loc.original_usd, 0.0)
        self.assertEqual(d_loc.saved_usd, 0.0)

    def test_replay_turnrefs_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "turnrefs-2026-12-01.jsonl"
            turns = [
                _make_turn(turn_id="t1", ts="2026-12-01T00:00:00Z", rework_kind="first_turn", out_tok=1600),
                _make_turn(turn_id="t2", ts="2026-12-01T06:00:00Z", out_tok=350, tool_uses=[{"name": "_edit", "input": {"path": "a.rs"}}]),
                _make_turn(turn_id="t3", ts="2026-12-01T12:00:00Z", out_tok=100, tool_uses=[{"name": "_read", "input": {"path": "a.rs"}}]),
                _make_turn(turn_id="t4", ts="2026-12-02T00:00:00Z", out_tok=90, tool_uses=[{"name": "_wait", "input": {}}]),
            ]
            p.write_text("\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8")

            ds = lcs.TurnPhaseDownshifter()
            rep = ds.replay_turnrefs(capture_dir=Path(tmp), max_files=2, max_turns=100)
            self.assertEqual(rep["turns_replayed"], 4)
            self.assertEqual(rep["phase_breakdown"]["plan_arch"]["turns"], 1)
            self.assertEqual(rep["phase_breakdown"]["edit_refactor"]["turns"], 1)
            self.assertEqual(rep["phase_breakdown"]["ops_parse_commit"]["turns"], 2)
            self.assertAlmostEqual(rep["time_span_hours"], 24.0, places=1)
            self.assertGreater(rep["projected_usd_per_day_saved"], 0.0)
            self.assertGreater(rep["savings_pct"], 20.0)


# ═════════════════════════════════════════════════════════════════════════════
# 3. (#28) StaleToolOutputCompactor Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestStaleToolOutputCompactor(unittest.TestCase):
    def _build_conversation(self, num_turns: int = 6) -> list[dict]:
        msgs: list[dict] = []
        cargo_out = (
            "   Compiling axon-core v0.1.0\n"
            + "\n".join(f"test module::case_{i} ... ok" for i in range(60))
            + "\ntest module::case_fail ... FAILED\n"
            + "failures:\n"
            + "    module::case_fail\n"
            + "error[E0308]: mismatched types\n"
            + "test result: FAILED. 60 passed; 1 failed; 0 ignored; 0 measured\n"
        )
        for t in range(num_turns):
            msgs.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"toolu_{t}",
                        "is_error": (t == 0),
                        "content": [{"type": "text", "text": cargo_out}],
                    }
                ],
            })
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"Ack turn {t}"}]})
        return msgs

    def test_compacts_only_gt_3_turn_old_tool_results_and_preserves_key_lines(self) -> None:
        msgs = self._build_conversation(num_turns=6)
        orig_snapshot = json.dumps(msgs)

        compactor = lcs.StaleToolOutputCompactor(keep_recent_turns=3)
        compacted, rep = compactor.compact_messages(msgs)

        # Non-mutating
        self.assertEqual(json.dumps(msgs), orig_snapshot)

        # 6 turns total -> first 3 turns (indices 0, 2, 4) are >3 turns old; last 3 turns (6, 8, 10) kept verbatim
        self.assertEqual(rep.tool_results_seen, 3)
        self.assertEqual(rep.tool_results_compacted, 3)
        self.assertGreater(rep.bytes_saved, 2000)
        self.assertGreater(rep.token_reduction_pct, 25.0)

        # Verify compacted format & preserved key lines on turn 0
        t0_blk = compacted[0]["content"][0]
        self.assertEqual(t0_blk["tool_use_id"], "toolu_0")
        self.assertTrue(t0_blk["is_error"])
        t0_text = t0_blk["content"][0]["text"]
        self.assertTrue(t0_text.startswith("[compacted tool_result:"))
        self.assertIn("exit/key lines preserved]", t0_text)
        self.assertIn("test result: FAILED. 60 passed; 1 failed", t0_text)
        self.assertIn("error[E0308]: mismatched types", t0_text)
        self.assertIn("sha256=", t0_text)

        # Verify recent turn 5 (message index 10) is completely untouched
        t5_text = compacted[10]["content"][0]["content"][0]["text"]
        self.assertFalse(t5_text.startswith("[compacted tool_result:"))
        self.assertIn("test module::case_59 ... ok", t5_text)

        # Verify idempotence: compacting already-compacted messages changes 0 bytes
        compacted2, rep2 = compactor.compact_messages(compacted)
        self.assertEqual(rep2.bytes_saved, 0)
        self.assertEqual(rep2.tool_results_compacted, 0)
        self.assertEqual(compacted2, compacted)

    def test_benchmark_on_synthetic_turn_messages_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            msgs = self._build_conversation(num_turns=6)
            msg_path = Path(tmp) / "turn-messages-2026-12-01.jsonl"
            refs: list[str] = []
            with msg_path.open("w", encoding="utf-8") as mf:
                for m in msgs:
                    raw = json.dumps(m, separators=(",", ":"))
                    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                    refs.append(h)
                    mf.write(f'{{"h":"{h}","m":{raw}}}\n')
            turn_path = Path(tmp) / "turnrefs-2026-12-01.jsonl"
            turn = _make_turn(turn_id="t_bench", messages_ref=refs)
            turn_path.write_text(json.dumps(turn) + "\n", encoding="utf-8")

            compactor = lcs.StaleToolOutputCompactor(keep_recent_turns=3)
            bench = compactor.benchmark_live_turn_messages(
                capture_dir=Path(tmp), max_files=1, max_turns_sampled=10, stride=1
            )
            self.assertEqual(bench["turns_benchmarked"], 1)
            self.assertEqual(bench["tool_results_compacted"], 3)
            self.assertGreater(bench["bytes_saved"], 2000)
            self.assertGreater(bench["stale_tool_result_reduction_pct"], 50.0)


# ═════════════════════════════════════════════════════════════════════════════
# 4. (#29) CacheWindowAffinityRouter Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestCacheWindowAffinityRouter(unittest.TestCase):
    def test_sticky_slot_and_300s_window_expiry(self) -> None:
        router = lcs.CacheWindowAffinityRouter(window_seconds=300.0, num_slots=4, burst_coalesce_seconds=30.0)
        d1 = router.route("sessA:pref1", 1000.0)
        self.assertFalse(d1.is_warm_hit)
        self.assertEqual(d1.window_id, 3)

        # Within 30s -> warm hit + burst coalesced + identical sticky slot
        d2 = router.route("sessA:pref1", 1012.0)
        self.assertTrue(d2.is_warm_hit)
        self.assertTrue(d2.coalesced_burst)
        self.assertEqual(d2.sticky_slot, d1.sticky_slot)

        # 250s later -> still within sliding 300s TTL -> warm hit, not burst coalesced
        d3 = router.route("sessA:pref1", 1262.0)
        self.assertTrue(d3.is_warm_hit)
        self.assertFalse(d3.coalesced_burst)
        self.assertEqual(d3.sticky_slot, d1.sticky_slot)

        # 305s later -> expired cold miss
        d4 = router.route("sessA:pref1", 1567.0)
        self.assertFalse(d4.is_warm_hit)
        self.assertEqual(d4.sticky_slot, d1.sticky_slot)

        st = router.stats()
        self.assertEqual(st["total_routed"], 4)
        self.assertEqual(st["warm_hits"], 2)
        self.assertEqual(st["cold_misses"], 2)
        self.assertEqual(st["burst_coalesced_turns"], 1)

    def test_replay_measures_cache_creation_to_read_lift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "turnrefs-2026-12-01.jsonl"
            turns = []
            # 12 rapid turns on same session+prefix 5 seconds apart (would thrash across 4 round-robin slots)
            for i in range(12):
                ts = f"2026-12-01T10:00:{i*5:02d}Z"
                turns.append(_make_turn(
                    turn_id=f"t{i}",
                    session_id="sess-burst",
                    prompt_prefix_hash="pref-stable",
                    ts=ts,
                    cw_tok=2000 if i == 0 else 500,
                    cr_tok=0 if i == 0 else 80_000,
                ))
            # Add a burst prefix-churn spike within 10 seconds
            turns.append(_make_turn(
                turn_id="t_churn",
                session_id="sess-burst",
                prompt_prefix_hash="pref-mutated",
                ts="2026-12-01T10:01:05Z",
                cw_tok=40_000,
                cr_tok=10_000,
            ))
            p.write_text("\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8")

            router = lcs.CacheWindowAffinityRouter(window_seconds=300.0, num_slots=4)
            rep = router.replay_turnrefs(capture_dir=Path(tmp), max_files=1, max_turns=100)
            self.assertEqual(rep["paid_turns_replayed"], 13)
            self.assertGreater(rep["cache_hit_rate_lift_pp"], 20.0)
            self.assertGreater(rep["converted_cw_to_cr_tokens"], 200_000)
            self.assertGreater(rep["sticky_affinity_usd_saved"], 3.0)
            self.assertEqual(rep["real_log_intra_burst_churn_turns"], 1)
            self.assertEqual(rep["real_log_intra_burst_churn_cw_tokens"], 40_000)


# ═════════════════════════════════════════════════════════════════════════════
# 5. (#30) SessionUsdCircuitBreaker Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestSessionUsdCircuitBreaker(unittest.TestCase):
    def test_trips_on_3_identical_tool_error_signatures(self) -> None:
        cb = lcs.SessionUsdCircuitBreaker(session_usd_limit=50.0, max_repeated_failures=3)
        errs = [
            "src/main.rs:42:10: error[E0308]: mismatched types expected u32 found &str",
            "src/main.rs:45:12: error[E0308]: mismatched types expected u32 found &str",
            "src/main.rs:48:14: error[E0308]: mismatched types expected u32 found &str",
        ]
        dossier = None
        for idx, err in enumerate(errs):
            turn = _make_turn(turn_id=f"te{idx}", session_id="s-err")
            dossier = cb.observe_turn(turn, tool_error_text=err, usd_override=1.5)
            if idx < 2:
                self.assertIsNone(dossier)
        self.assertIsNotNone(dossier)
        assert dossier is not None
        self.assertEqual(dossier.trigger_reason, "repeated_tool_error_signature")
        self.assertEqual(dossier.failure_count, 3)
        self.assertEqual(dossier.recommended_action, "clean_context_reset_with_dossier")
        self.assertIn("CLEAN-CONTEXT RESET DOSSIER", dossier.clean_context_reset_prompt)

        # Subsequent turns accrue post_trip_usd (avoidable spend)
        cb.observe_turn(_make_turn(turn_id="te_post", session_id="s-err"), usd_override=4.25)
        summ = cb.get_session_summary("s-err")
        assert summ is not None
        self.assertTrue(summ["tripped"])
        self.assertEqual(summ["post_trip_turns"], 1)
        self.assertAlmostEqual(summ["post_trip_usd"], 4.25, places=4)

    def test_trips_on_3_repeated_failing_edits_same_file(self) -> None:
        cb = lcs.SessionUsdCircuitBreaker(session_usd_limit=100.0, max_repeated_failures=3)
        dossier = None
        for i in range(3):
            t = _make_turn(
                turn_id=f"ed{i}",
                session_id="s-edit",
                tool_uses=[{"name": "_edit", "input": {"input": "[crates/core/src/plan.rs#1A2B]\nPUT 10:\n+x"}}],
            )
            dossier = cb.observe_turn(t, usd_override=2.0)
        self.assertIsNotNone(dossier)
        assert dossier is not None
        self.assertEqual(dossier.trigger_reason, "repeated_failing_edits")
        self.assertIn("crates/core/src/plan.rs", dossier.repeated_targets)

    def test_trips_on_session_usd_budget_exceeded(self) -> None:
        cb = lcs.SessionUsdCircuitBreaker(session_usd_limit=10.0, max_repeated_failures=3)
        self.assertIsNone(cb.observe_turn(_make_turn(turn_id="u1", session_id="s-usd"), usd_override=4.5))
        self.assertIsNone(cb.observe_turn(_make_turn(turn_id="u2", session_id="s-usd"), usd_override=4.5))
        d = cb.observe_turn(_make_turn(turn_id="u3", session_id="s-usd"), usd_override=2.0)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertEqual(d.trigger_reason, "session_usd_budget_exceeded")
        self.assertAlmostEqual(d.session_usd_at_trigger, 11.0, places=2)

    def test_scan_turnrefs_sessions_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "turnrefs-2026-12-01.jsonl"
            turns = []
            # Runaway session: 3 upstream_request_error retries followed by 2 expensive turns
            for i in range(5):
                is_err = i < 3
                turns.append(_make_turn(
                    turn_id=f"r{i}",
                    session_id="sess-runaway",
                    ts=f"2026-12-01T11:00:{i*5:02d}Z",
                    status=500 if is_err else 200,
                    stop_reason="upstream_request_error" if is_err else "end_turn",
                    rework_kind="retry" if is_err else "tool_continuation",
                    in_tok=10_000,
                    out_tok=2_000,
                ))
            # Healthy session: 2 normal turns
            for i in range(2):
                turns.append(_make_turn(
                    turn_id=f"ok{i}",
                    session_id="sess-ok",
                    ts=f"2026-12-01T11:05:{i*5:02d}Z",
                    out_tok=100,
                ))
            p.write_text("\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8")

            cb = lcs.SessionUsdCircuitBreaker(session_usd_limit=25.0, max_repeated_failures=3)
            rep = cb.scan_turnrefs_sessions(capture_dir=Path(tmp), max_files=1, max_turns=100)
            self.assertEqual(rep["sessions_scanned"], 2)
            self.assertEqual(rep["runaway_sessions_caught"], 1)
            self.assertEqual(rep["post_trip_turns_prevented"], 2)
            self.assertGreater(rep["usd_saved_if_halted_at_trip"], 0.5)


# ═════════════════════════════════════════════════════════════════════════════
# 6. (#49) CanaryTrafficSplitter Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestCanaryTrafficSplitter(unittest.TestCase):
    def test_wilson_ci_95_values(self) -> None:
        lo, hi = lcs.wilson_ci_95(95, 100)
        self.assertGreater(lo, 0.88)
        self.assertLess(lo, 0.90)
        self.assertGreater(hi, 0.97)
        self.assertLess(hi, 0.99)
        self.assertEqual(lcs.wilson_ci_95(0, 0), (0.0, 1.0))
        lo100, hi100 = lcs.wilson_ci_95(100, 100)
        self.assertGreater(lo100, 0.96)
        self.assertAlmostEqual(hi100, 1.0, places=6)

    def test_deterministic_5pct_hash_routing(self) -> None:
        s1 = lcs.CanaryTrafficSplitter(canary_lora_id="dare-lora-v1", canary_fraction=0.05)
        s2 = lcs.CanaryTrafficSplitter(canary_lora_id="dare-lora-v1", canary_fraction=0.05)
        canary_cnt = 0
        n = 10_000
        for i in range(n):
            k = f"session-{i}"
            r1 = s1.route(k)
            r2 = s2.route(k)
            self.assertEqual(r1["arm"], r2["arm"])
            self.assertEqual(r1["bucket"], r2["bucket"])
            if r1["arm"] == "canary":
                canary_cnt += 1
        frac = canary_cnt / n
        # Within reasonable binomial tolerance around 5.0%
        self.assertGreater(frac, 0.042)
        self.assertLess(frac, 0.058)

    def test_wilson_95_auto_promote_and_100pct_traffic_shift(self) -> None:
        splitter = lcs.CanaryTrafficSplitter(
            canary_lora_id="dare-lora-v2",
            canary_fraction=0.05,
            min_promote_samples=100,
            min_promote_wilson_lower=0.88,
        )
        # Feed 120 control observations at 92% success, 3% rework
        for i in range(120):
            splitter.record_outcome("control", success=(i % 12 != 0), rework=(i % 33 == 0), wrong_accepted=False)
        # Feed 100 canary observations at 98% success, 1% rework, 0 WrongAcc -> Wilson lower ~0.930 > 0.90
        for i in range(100):
            splitter.record_outcome("canary", success=(i % 50 != 0), rework=(i == 0), wrong_accepted=False)

        self.assertEqual(splitter.state, lcs.CanaryTrafficSplitter.STATE_PROMOTED)
        self.assertIn("wilson_95_confident_promote", splitter.transition_reason or "")
        self.assertEqual(len(splitter.history), 1)

        # Post-promotion: 100% of keys must route to canary!
        for i in range(50):
            self.assertEqual(splitter.route(f"any-key-{i}")["arm"], "canary")

    def test_wrong_acc_immediate_zero_tolerance_rollback(self) -> None:
        splitter = lcs.CanaryTrafficSplitter(
            canary_lora_id="dare-lora-bad",
            canary_fraction=0.05,
            max_wrong_accepted=0,
        )
        splitter.record_outcome("canary", success=True, wrong_accepted=False)
        self.assertEqual(splitter.state, lcs.CanaryTrafficSplitter.STATE_CANARY)

        # Single WrongAcc triggers immediate rollback even before min_rollback_samples!
        splitter.record_outcome("canary", success=True, wrong_accepted=True)
        self.assertEqual(splitter.state, lcs.CanaryTrafficSplitter.STATE_ROLLED_BACK)
        self.assertIn("wrong_acc_detected", splitter.transition_reason or "")

        # Post-rollback: 100% of keys must route to control!
        for i in range(50):
            self.assertEqual(splitter.route(f"any-key-{i}")["arm"], "control")

    def test_rework_spike_auto_rollback(self) -> None:
        splitter = lcs.CanaryTrafficSplitter(
            canary_lora_id="dare-lora-reworky",
            canary_fraction=0.05,
            min_rollback_samples=20,
            max_rework_spike=0.08,
        )
        for i in range(50):
            splitter.record_outcome("control", success=True, rework=(i < 1), wrong_accepted=False)  # 2% rework
        for i in range(20):
            splitter.record_outcome("canary", success=True, rework=(i < 6), wrong_accepted=False)  # 30% rework

        self.assertEqual(splitter.state, lcs.CanaryTrafficSplitter.STATE_ROLLED_BACK)
        self.assertIn("rework_spike", splitter.transition_reason or "")

    def test_wilson_ci_regression_auto_rollback(self) -> None:
        splitter = lcs.CanaryTrafficSplitter(
            canary_lora_id="dare-lora-regressed",
            canary_fraction=0.05,
            min_rollback_samples=25,
            max_rework_spike=0.50,  # isolate success regression check
        )
        for _ in range(80):
            splitter.record_outcome("control", success=True, rework=False, wrong_accepted=False)
        for i in range(25):
            splitter.record_outcome("canary", success=(i < 15), rework=False, wrong_accepted=False)  # 60% vs 100%

        self.assertEqual(splitter.state, lcs.CanaryTrafficSplitter.STATE_ROLLED_BACK)
        self.assertIn("wilson_ci_regression", splitter.transition_reason or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
