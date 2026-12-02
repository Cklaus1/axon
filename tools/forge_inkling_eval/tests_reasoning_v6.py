#!/usr/bin/env python3
"""
Unit & live-integration tests for Pillar C (#31–#35) in `reasoning_v6.py`.

Covers:
  - #31 SharedKvBeamSearch (k=4 -> mid-stream PRM prune bottom 2 -> full decode top 2 only + token accounting)
  - #32 TracebackPreDigester (Rust error[E...], TypeScript TS..., Python Traceback/pytest -> 3-line witness + compression)
  - #33 5 New 0-Token `.wasm` Forge Primitives compiled & live-executed via real `forge-intel`
  - #34 EpisodicLedgerRag (BM25/TF-IDF top-2 retrieval across real corpora + strict split=="heldout" refusal)
  - #35 SelectiveVerificationGate (PRM > 0.95 fast-path skipping heavy passes + full verification on uncertain/risky edits + WrongAcc == 0)
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reasoning_v6 as rv6  # noqa: E402


# ═════════════════════════════════════════════════════════════════════════════
# #31 — SharedKvBeamSearch Tests
# ═════════════════════════════════════════════════════════════════════════════


class TestSharedKvBeamSearch(unittest.TestCase):
    def test_forks_k4_prunes_bottom2_and_completes_only_top2(self) -> None:
        phase1_calls: list[str] = []
        phase2_calls: list[str] = []
        cancelled_events: list[rv6.BeamEvent] = []

        strategy_scores = {
            "direct_minimal": 0.41,
            "invariant_first": 0.93,
            "edge_case_defensive": 0.87,
            "speculative_refactor": 0.35,
        }

        def fake_gen(
            prefix: rv6.KvPrefixState,
            strategy: str,
            temperature: float,
            max_tokens: int,
            prior_text: str,
        ) -> tuple[str, int]:
            if not prior_text:
                phase1_calls.append(strategy)
                return f"phase1({strategy})", max_tokens
            phase2_calls.append(strategy)
            return f"phase2({strategy})", max_tokens

        def fake_prm(prompt: str, text: str, meta: dict) -> float:
            base = strategy_scores[meta["strategy"]]
            return base + (0.04 if meta["phase"] == "final" else 0.0)

        beam = rv6.SharedKvBeamSearch(
            k=4,
            survivors_k=2,
            midstream_checkpoint_tokens=500,
            full_decode_target_tokens=1500,
            prm_scorer=fake_prm,
            generator_fn=fake_gen,
            cancel_hook=cancelled_events.append,
        )
        res = beam.run("Solve graph shortest path with deterministic tie-breaking.", prefix_tokens_override=200)

        # All 4 forked & ran Phase 1; ONLY top 2 ran Phase 2
        self.assertEqual(len(phase1_calls), 4)
        self.assertEqual(phase2_calls, ["invariant_first", "edge_case_defensive"])

        survivor_strats = [b.strategy for b in res.survivors]
        pruned_strats = [b.strategy for b in res.pruned]
        self.assertEqual(survivor_strats, ["invariant_first", "edge_case_defensive"])
        self.assertEqual(pruned_strats, ["direct_minimal", "speculative_refactor"])

        # Pruned branches never decoded Phase 2
        for b in res.pruned:
            self.assertEqual(b.status, "pruned")
            self.assertEqual(b.phase1_tokens, 500)
            self.assertEqual(b.phase2_tokens, 0)
            self.assertEqual(b.total_decode_tokens, 500)
            self.assertIsNotNone(b.cancel_reason)

        # Survivors completed full 1500 decode tokens
        for b in res.survivors:
            self.assertEqual(b.status, "completed")
            self.assertEqual(b.phase1_tokens, 500)
            self.assertEqual(b.phase2_tokens, 1000)
            self.assertEqual(b.total_decode_tokens, 1500)

        self.assertEqual(res.best_branch.strategy, "invariant_first")

        # Cancel & prune events emitted for both pruned branches
        prune_evs = [e for e in res.events if e.event_type == "branch_pruned"]
        cancel_evs = [e for e in res.events if e.event_type == "branch_cancelled"]
        self.assertEqual(len(prune_evs), 2)
        self.assertEqual(len(cancel_evs), 2)
        self.assertEqual(len(cancelled_events), 4)  # 2 prune + 2 cancel delivered to hook

        # Exact token-savings accounting
        acct = res.token_accounting
        self.assertEqual(acct["shared_prefix_tokens"], 200)
        self.assertEqual(acct["baseline_prefill_tokens"], 800)
        self.assertEqual(acct["actual_prefill_tokens"], 200)
        self.assertEqual(acct["prefill_tokens_saved"], 600)
        self.assertEqual(acct["prefill_savings_pct"], 75.0)

        # Decode: baseline = 4 * 1500 = 6000; actual = 2*500 + 2*1500 = 4000; saved = 2000 (33.33%)
        self.assertEqual(acct["baseline_full_decode_tokens"], 6000)
        self.assertEqual(acct["actual_decode_tokens"], 4000)
        self.assertEqual(acct["decode_tokens_saved"], 2000)
        self.assertEqual(acct["decode_savings_pct"], 33.33)

        # Total: baseline = 6800; actual = 4200; saved = 2600
        self.assertEqual(acct["baseline_total_tokens"], 6800)
        self.assertEqual(acct["actual_total_tokens"], 4200)
        self.assertEqual(acct["total_tokens_saved"], 2600)

    def test_default_generator_and_prm_deterministic(self) -> None:
        beam = rv6.SharedKvBeamSearch()
        prompt = "Design deterministic bounded queue with invariants and boundary checks."
        r1 = beam.run(prompt)
        r2 = beam.run(prompt)
        self.assertEqual([b.branch_id for b in r1.survivors], [b.branch_id for b in r2.survivors])
        self.assertEqual(r1.token_accounting, r2.token_accounting)
        self.assertEqual(r1.best_branch.branch_id, r2.best_branch.branch_id)
        self.assertGreater(r1.token_accounting["decode_tokens_saved"], 0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rv6.SharedKvBeamSearch(k=1, survivors_k=1)
        with self.assertRaises(ValueError):
            rv6.SharedKvBeamSearch(k=4, survivors_k=4)
        with self.assertRaises(ValueError):
            rv6.SharedKvBeamSearch(midstream_checkpoint_tokens=600, full_decode_target_tokens=500)


# ═════════════════════════════════════════════════════════════════════════════
# #32 — TracebackPreDigester Tests
# ═════════════════════════════════════════════════════════════════════════════


class TestTracebackPreDigester(unittest.TestCase):
    def setUp(self) -> None:
        self.digester = rv6.TracebackPreDigester()

    def test_rust_e0308_primary_caret_and_compression(self) -> None:
        sample = rv6.TRACEBACK_BENCHMARK_CORPUS[0]["dump"]
        res = self.digester.digest(sample)
        self.assertEqual(res.language, "rust")
        self.assertEqual(res.location, "crates/axon-forge-intel/src/primitive/wasm.rs:247")
        self.assertEqual(res.error_class, "error[E0308]")
        self.assertIn("expected `u64`, found `i64`", res.core_mismatch)
        self.assertEqual(len(res.witness_lines), 3)
        self.assertEqual(len(res.witness_text.splitlines()), 3)
        self.assertGreater(res.char_compression_ratio, 5.0)
        self.assertGreater(res.token_compression_ratio, 5.0)
        self.assertGreater(res.char_reduction_pct, 80.0)

    def test_rust_borrow_checker_e0382(self) -> None:
        dump = """   Compiling demo v0.1.0
error[E0382]: borrow of moved value: `tokens`
  --> src/beam/pool.rs:91:20
   |
88 |     let tokens = build_tokens();
   |         ------ move occurs because `tokens` has type `Vec<u32>`
89 |     consume(tokens);
   |             ------ value moved here
91 |     println!("{:?}", tokens);
   |                    ^^^^^^ value borrowed here after move
"""
        res = self.digester.digest(dump)
        self.assertEqual(res.language, "rust")
        self.assertEqual(res.location, "src/beam/pool.rs:91")
        self.assertEqual(res.error_class, "error[E0382]")
        self.assertIn("value borrowed here after move", res.core_mismatch)
        self.assertEqual(len(res.witness_lines), 3)

    def test_typescript_paren_and_colon_formats(self) -> None:
        ts_paren = rv6.TRACEBACK_BENCHMARK_CORPUS[1]["dump"]
        r1 = self.digester.digest(ts_paren)
        self.assertEqual(r1.language, "typescript")
        self.assertEqual(r1.location, "src/router/kv_beam.ts:118")
        self.assertEqual(r1.error_class, "TS2322")
        self.assertIn("ScoredBranch", r1.core_mismatch)
        self.assertEqual(len(r1.witness_lines), 3)
        self.assertGreater(r1.char_reduction_pct, 60.0)

        ts_colon = """
web/src/components/GateBadge.tsx:52:9 - error TS2345: Argument of type 'number | null' is not assignable to parameter of type 'number'.
  Type 'null' is not assignable to type 'number'.

52   renderScore(gate.prmScore);
                 ~~~~~~~~~~~~~
"""
        r2 = self.digester.digest(ts_colon)
        self.assertEqual(r2.language, "typescript")
        self.assertEqual(r2.location, "web/src/components/GateBadge.tsx:52")
        self.assertEqual(r2.error_class, "TS2345")
        self.assertIn("number | null", r2.core_mismatch)
        self.assertEqual(len(r2.witness_lines), 3)

    def test_python_traceback_skips_stdlib_and_extracts_pytest_assert(self) -> None:
        py_dump = rv6.TRACEBACK_BENCHMARK_CORPUS[2]["dump"]
        res = self.digester.digest(py_dump)
        self.assertEqual(res.language, "python")
        self.assertEqual(
            res.location,
            "/home/cklaus/projects/axon/tools/forge_inkling_eval/verifier_gate.py:84",
        )
        self.assertEqual(res.error_class, "AssertionError")
        self.assertIn("FAST_PATH_SKIP_HEAVY", res.core_mismatch)
        self.assertEqual(len(res.witness_lines), 3)
        self.assertGreater(res.token_compression_ratio, 8.0)

    def test_benchmark_corpus_aggregate_metrics(self) -> None:
        bench = self.digester.benchmark_corpus(rv6.TRACEBACK_BENCHMARK_CORPUS)
        self.assertEqual(bench["sample_count"], 3)
        self.assertGreater(bench["aggregate_char_reduction_pct"], 75.0)
        self.assertGreater(bench["aggregate_token_reduction_pct"], 80.0)


# ═════════════════════════════════════════════════════════════════════════════
# #33 — 5 New 0-Token `.wasm` Forge Primitives Tests
# ═════════════════════════════════════════════════════════════════════════════


class TestPillarCWasmPrimitives(unittest.TestCase):
    EXPECTED_CAPABILITIES = {
        "forge.pillar_c.regex_glob_score@1",
        "forge.pillar_c.cron_next_minute@1",
        "forge.pillar_c.semver_compat_gate@1",
        "forge.pillar_c.jsonpath_row_offset@1",
        "forge.pillar_c.bitwise_frame_crc@1",
    }

    def test_compile_fuzz32_and_live_run_all_five_primitives(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pillar_c_wasm_test_") as td:
            reg = rv6.PillarCWasmPrimitiveRegistry(out_dir=Path(td))
            report = reg.compile_and_verify_all()

            self.assertEqual(report["primitives_compiled"], 5)
            self.assertEqual(report["total_test_cases_verified"], 15)
            self.assertEqual(report["total_fuzz_cases_verified"], 160)
            self.assertEqual(report["total_live_runs_verified"], 15)
            self.assertTrue(report["zero_llm_tokens"])

            caps = {p["capability"] for p in report["primitives"]}
            self.assertEqual(caps, self.EXPECTED_CAPABILITIES)

            by_cap = {p["capability"]: p for p in report["primitives"]}

            # Verify additional edge-case executions via real `forge-intel primitive run`
            extra_checks = [
                ("forge.pillar_c.regex_glob_score@1", [0, 0, 5, 0], 50),  # anchors clamped to 2 -> 50
                ("forge.pillar_c.cron_next_minute@1", [55, 10, 5], 5),  # hour wraparound to phase=5
                ("forge.pillar_c.semver_compat_gate@1", [0, 3, 1, 0, 4, 0], 0),  # 0.x minor bump incompatible
                ("forge.pillar_c.semver_compat_gate@1", [0, 0, 5, 0, 0, 5], 1),  # 0.0.x exact patch match
                ("forge.pillar_c.jsonpath_row_offset@1", [0, 0, 10, 0], -1),  # empty array -> -1
                ("forge.pillar_c.bitwise_frame_crc@1", [-1, -2, -3, -4], 26630),  # deterministic negative wrap
            ]
            # Verify negative CRC expected value against exact mathematical formula
            m = 65521
            def _mod(x: int) -> int:
                r = abs(x) % m
                r = -r if x < 0 else r
                return (r + m) % m
            h, a, b, l = _mod(-1), _mod(-2), _mod(-3), _mod(-4)
            expected_neg_crc = ((((h * 257 + a) % m) * 257 + b) % m * 257 + l) % m
            extra_checks[-1] = ("forge.pillar_c.bitwise_frame_crc@1", [-1, -2, -3, -4], expected_neg_crc)

            for cap, args, expected in extra_checks:
                info = by_cap[cap]
                out = reg.run_primitive(
                    capability=cap,
                    args=args,
                    manifest_path=Path(info["manifest_path"]),
                    wasm_path=Path(info["wasm_path"]),
                )
                self.assertEqual(out["status"], "SUCCESS", msg=f"{cap} args={args}")
                self.assertEqual(out["output"]["result"], expected, msg=f"{cap} args={args}")
                self.assertTrue(out["witness"]["digest"].startswith("sha256:"))

    def test_persistent_wasm_dir_populated_and_valid(self) -> None:
        out_dir = rv6.DEFAULT_PILLAR_C_WASM_DIR
        index_path = out_dir / "pillar_c_index.json"
        if not index_path.exists():
            rv6.PillarCWasmPrimitiveRegistry(out_dir=out_dir).compile_and_verify_all()
        index = json.loads(index_path.read_text(encoding="utf-8"))
        self.assertEqual(index["primitives_compiled"], 5)
        for prim in index["primitives"]:
            wasm_bytes = Path(prim["wasm_path"]).read_bytes()
            self.assertEqual(wasm_bytes[:4], b"\x00asm")
            self.assertEqual(prim["tests_verified"], 3)
            self.assertEqual(prim["fuzz_cases_verified"], 32)


# ═════════════════════════════════════════════════════════════════════════════
# #34 — EpisodicLedgerRag Tests
# ═════════════════════════════════════════════════════════════════════════════


class TestEpisodicLedgerRag(unittest.TestCase):
    def test_strictly_refuses_heldout_entries_everywhere(self) -> None:
        rag = rv6.EpisodicLedgerRag()

        # Direct refusal across all heldout split aliases & casings
        for split_variant in ("heldout", "HELDOUT", " heldout ", "held_out", "held-out"):
            ok = rag.add_entry(
                rv6.EpisodicRecoveryEntry(
                    entry_id=f"bad-{split_variant.strip()}",
                    source="custom",
                    split=split_variant,
                    domain_or_bucket="security",
                    failure_dossier="unique_heldout_canary_token_999 error E0308",
                    verified_fix="secret heldout fix",
                )
            )
            self.assertFalse(ok)

        with self.assertRaises(PermissionError):
            rag.add_entry(
                rv6.EpisodicRecoveryEntry(
                    entry_id="bad-strict",
                    source="custom",
                    split="heldout",
                    domain_or_bucket="sec",
                    failure_dossier="strict test",
                    verified_fix="fix",
                ),
                raise_on_heldout=True,
            )

        # JSONL file containing both dev and heldout entries must ONLY index dev
        with tempfile.TemporaryDirectory(prefix="rag_heldout_test_") as td:
            fp = Path(td) / "mixed.jsonl"
            rows = [
                {
                    "task_id": "dev-1",
                    "split": "dev",
                    "bucket": "rust-types",
                    "prompt": "Fix E0308 return type mismatch u64 i64",
                    "failed_code": "return requested;",
                    "verified_fix": "return requested.try_into().unwrap();",
                    "verified": True,
                    "wrong_accepted": False,
                },
                {
                    "task_id": "heldout-secret-1",
                    "split": "heldout",
                    "bucket": "rust-types",
                    "prompt": "Fix E0308 return type mismatch u64 i64 heldout_canary_xyz",
                    "failed_code": "return requested;",
                    "verified_fix": "SHOULD NEVER LEAK",
                    "verified": True,
                    "wrong_accepted": False,
                },
                {
                    "task_id": "wrong-acc-1",
                    "split": "dev",
                    "bucket": "rust-types",
                    "prompt": "Fix E0308 bad fix",
                    "failed_code": "return requested;",
                    "verified_fix": "wrong fix",
                    "verified": True,
                    "wrong_accepted": True,
                },
            ]
            fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            added = rag.index_trainloop_trajectories(fp)
            self.assertEqual(added, 1)
            self.assertTrue(rag.validate_no_heldout_leakage())
            self.assertEqual(rag.refused_wrong_accepted_count, 1)

            hits = rag.retrieve("E0308 return type mismatch u64 i64 heldout_canary_xyz", top_k=2)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].entry_id, "trainloop:dev-1")
            self.assertNotEqual(hits[0].split, "heldout")

    def test_bm25_and_tfidf_top2_ranking(self) -> None:
        rag = rv6.EpisodicLedgerRag()
        docs = [
            ("e1", "dev", "rust", "error[E0308] mismatched types expected u64 found i64 in wasm.rs", "Cast with try_into() or clamp to u64."),
            ("e2", "dev", "rust", "error[E0308] return type u64 vs i64 overflow guard in primitive", "Use u64::try_from(val).unwrap_or(0)."),
            ("e3", "regression", "typescript", "TS2322 Type undefined is not assignable to ScoredBranch prmScore", "Guard prmScore with nullish coalescing ?? 0."),
            ("e4", "archive", "python", "AssertionError pytest selective gate threshold 0.95 boundary", "Use strict > 0.95 comparison."),
        ]
        for eid, sp, dom, fd, vf in docs:
            self.assertTrue(
                rag.add_entry(
                    rv6.EpisodicRecoveryEntry(
                        entry_id=eid,
                        source="custom",
                        split=sp,
                        domain_or_bucket=dom,
                        failure_dossier=fd,
                        verified_fix=vf,
                    )
                )
            )

        for mode in ("bm25", "tfidf", "hybrid"):
            hits = rag.retrieve("error[E0308] mismatched types expected u64 found i64", top_k=2, scoring=mode)
            self.assertEqual(len(hits), 2, msg=f"mode={mode}")
            self.assertEqual({h.entry_id for h in hits}, {"e1", "e2"}, msg=f"mode={mode}")
            self.assertIn("[1-Shot Episodic Hint #1", hits[0].prompt_injection_block)

    def test_live_indexing_over_real_corpora(self) -> None:
        rag = rv6.EpisodicLedgerRag()
        counts = rag.index_default_sources()
        self.assertGreaterEqual(counts["trainloop_verified"], 100)
        self.assertGreaterEqual(counts["loopgate_real_bugs"], 100)
        self.assertGreaterEqual(counts["axon_loop_archive"], 1)
        self.assertTrue(rag.validate_no_heldout_leakage())

        hits = rag.retrieve("apply_patch reverse.js module exports exec_command", top_k=2)
        self.assertEqual(len(hits), 2)
        for h in hits:
            self.assertFalse(rv6.EpisodicLedgerRag.is_heldout_split(h.split))
            self.assertGreater(h.bm25_score, 0.0)
            self.assertGreater(h.tfidf_cosine, 0.0)


# ═════════════════════════════════════════════════════════════════════════════
# #35 — SelectiveVerificationGate Tests
# ═════════════════════════════════════════════════════════════════════════════


class TestSelectiveVerificationGate(unittest.TestCase):
    def test_fast_path_skips_heavy_strictly_above_095_and_forces_full_at_095(self) -> None:
        calls = {"fuzz": 0, "guard": 0, "vm": 0}

        def fuzz_fn(o: rv6.Wave0Outcome) -> tuple[bool, str]:
            calls["fuzz"] += 1
            return True, "fuzz ok"

        def guard_fn(o: rv6.Wave0Outcome) -> tuple[bool, str]:
            calls["guard"] += 1
            return True, "guard ok"

        def vm_fn(o: rv6.Wave0Outcome) -> tuple[bool, str]:
            calls["vm"] += 1
            return True, "vm ok"

        gate = rv6.SelectiveVerificationGate()

        # PRM = 0.96 (> 0.95) + static & visible tests pass -> FAST_PATH_SKIP_HEAVY
        d_fast = gate.evaluate(
            rv6.Wave0Outcome("t-fast", "def add(a, b):\n    return a + b\n", True, True, 0.96, 5),
            heavy_fuzz_fn=fuzz_fn,
            heavy_guard_fn=guard_fn,
            microvm_fn=vm_fn,
            ground_truth_correct=True,
        )
        self.assertEqual(d_fast.route, "FAST_PATH_SKIP_HEAVY")
        self.assertTrue(d_fast.accepted)
        self.assertEqual(calls, {"fuzz": 0, "guard": 0, "vm": 0})
        self.assertEqual(d_fast.skipped_stages, ["heavy_fuzz", "heavy_guard", "microvm"])
        self.assertGreater(d_fast.estimated_ms_saved, 0.0)

        # Boundary PRM = 0.95 (NOT > 0.95!) -> FULL_VERIFICATION
        d_edge = gate.evaluate(
            rv6.Wave0Outcome("t-edge", "def add(a, b):\n    return a + b\n", True, True, 0.95, 5),
            heavy_fuzz_fn=fuzz_fn,
            heavy_guard_fn=guard_fn,
            microvm_fn=vm_fn,
            ground_truth_correct=True,
        )
        self.assertEqual(d_edge.route, "FULL_VERIFICATION")
        self.assertTrue(d_edge.accepted)
        self.assertEqual(calls, {"fuzz": 1, "guard": 1, "vm": 1})
        self.assertEqual(d_edge.skipped_stages, [])

    def test_uncertain_buggy_edit_and_unsafe_code_preserve_zero_wrong_acc(self) -> None:
        gate = rv6.SelectiveVerificationGate()

        # Uncertain edit with hidden fuzz bug -> caught by heavy fuzz, rejected
        d_fuzz_fail = gate.evaluate(
            rv6.Wave0Outcome("t-bug", "def f(x):\n    return x  # BUG_HIDDEN\n", True, True, 0.88, 10),
            ground_truth_correct=False,
        )
        self.assertEqual(d_fuzz_fail.route, "FULL_VERIFICATION")
        self.assertFalse(d_fuzz_fail.accepted)

        # High PRM but forbidden eval() -> caught by fast safety screen, rejected
        d_unsafe = gate.evaluate(
            rv6.Wave0Outcome("t-eval", "def f(x):\n    return eval(x)\n", True, True, 0.99, 3),
            ground_truth_correct=False,
        )
        self.assertEqual(d_unsafe.route, "REJECT_SAFETY_SCREEN")
        self.assertFalse(d_unsafe.accepted)

        # High PRM but touches_security_sensitive=True -> forced FULL_VERIFICATION
        d_sec = gate.evaluate(
            rv6.Wave0Outcome(
                "t-sec",
                "def check_auth(tok):\n    return tok == 'ok'  # HIDDEN_TEST_FAIL\n",
                True,
                True,
                0.99,
                6,
                touches_security_sensitive=True,
            ),
            ground_truth_correct=False,
        )
        self.assertEqual(d_sec.route, "FULL_VERIFICATION")
        self.assertFalse(d_sec.accepted)

        # Wave 0 visible tests failed -> rejected immediately
        d_w0 = gate.evaluate(
            rv6.Wave0Outcome("t-w0", "def f(x):\n    return x\n", True, False, 0.99, 2),
            ground_truth_correct=False,
        )
        self.assertEqual(d_w0.route, "REJECT_WAVE0_FAILED")
        self.assertFalse(d_w0.accepted)

        summary = gate.summary()
        self.assertEqual(summary["wrong_accepted"], 0)
        self.assertEqual(summary["accepted_count"], 0)
        self.assertEqual(summary["rejected_count"], 4)

    def test_calibration_raises_threshold_above_miscalibrated_wrong_sample(self) -> None:
        gate = rv6.SelectiveVerificationGate()
        cal = gate.calibrate_threshold(
            [
                (0.99, True),
                (0.98, True),
                (0.965, False),  # miscalibrated wrong sample above 0.95!
                (0.85, False),
            ],
            margin=0.005,
        )
        self.assertEqual(cal["calibrated_threshold"], 0.97)
        self.assertEqual(cal["fast_path_wrong_accepted"], 0)

        # Candidate at 0.965 is now forced into FULL_VERIFICATION and rejected!
        dec = gate.evaluate(
            rv6.Wave0Outcome("t-cal-guard", "def f(x):\n    return x  # OFF_BY_ONE\n", True, True, 0.965, 5),
            ground_truth_correct=False,
        )
        self.assertEqual(dec.route, "FULL_VERIFICATION")
        self.assertFalse(dec.accepted)
        self.assertEqual(gate.summary()["wrong_accepted"], 0)


# ═════════════════════════════════════════════════════════════════════════════
# End-to-End `--verify-all` Integration Test
# ═════════════════════════════════════════════════════════════════════════════


class TestVerifyAllEndToEnd(unittest.TestCase):
    def test_verify_all_succeeds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pillar_c_e2e_") as td:
            report = rv6.verify_all(wasm_out_dir=Path(td))
            self.assertEqual(report["status"], "ALL_VERIFIED")
            self.assertEqual(report["p33_wasm_primitives"]["primitives_compiled"], 5)
            self.assertEqual(report["p33_wasm_primitives"]["total_fuzz_cases_verified"], 160)
            self.assertTrue(report["p34_episodic_ledger_rag"]["stats"]["heldout_leakage_free"])
            self.assertEqual(report["p35_selective_verification_gate"]["summary"]["wrong_accepted"], 0)


if __name__ == "__main__":
    unittest.main()
