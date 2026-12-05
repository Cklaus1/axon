#!/usr/bin/env python3
"""Unit and integration tests for `axon_superopt_worker.py` (Lever #1 — Track C Flywheel)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = THIS_DIR.parent
LOOPED_DIR = TOOLS_DIR / "looped_coder"
for p in (str(THIS_DIR), str(LOOPED_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import axon_superopt_worker as worker  # noqa: E402


BRANCHY_C_SOURCE = """#include <stdint.h>

int64_t filter_weighted_sum(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return sum + cnt;
}
"""

RUST_PURE_NUMERIC_SOURCE = """pub fn rust_branchy_filter(a: &[i64]) -> i64 {
    let mut sum: i64 = 0;
    let mut cnt: i64 = 0;
    for i in 0..a.len() {
        if a[i] > 0 {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    sum + cnt
}
"""

RUST_COMPLEX_SOURCE = """pub fn lex_python(src: &str) -> Result<Vec<PyTok>> {
    let mut toks = Vec::new();
    for ch in src.chars() {
        toks.push(ch);
    }
    Ok(toks)
}
"""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
        encoding="utf-8",
    )


class TestAxonSuperoptWorker(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test-axon-superopt-worker-")
        self.root = Path(self._tmp.name)
        self.tickets_path = self.root / "superopt_hot_loop_tickets.jsonl"
        self.state_path = self.root / "superopt_worker_state.json"
        self.lockfile_path = self.root / "superopt.lock.json"
        self.dapo_out = self.root / "superopt_wins_dapo.jsonl"
        self.cx_out = self.root / "superopt_counterexamples.jsonl"
        self.ledger_out = self.root / "superopt_worker_ledger.jsonl"
        self.report_out = self.root / "SUPEROPT_WORKER_REPORT.md"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "tickets_path": self.tickets_path,
            "state_path": self.state_path,
            "lockfile_path": self.lockfile_path,
            "dapo_out": self.dapo_out,
            "counterexamples_out": self.cx_out,
            "ledger_out": self.ledger_out,
            "report_out": self.report_out,
            "max_tickets": 5,
            "min_speedup": 1.5,
            "mode": "gear1",
            "knowledge_ledger_dir": None,
            "looped_mirror_path": None,
        }
        defaults.update(kwargs)
        return worker.run_worker_cycle(**defaults)

    def test_signature_parser_and_rust_lowering(self) -> None:
        self.assertEqual(worker.parse_c_abi_signature("int64_t f(int64_t x)"), "ScalarI64")
        self.assertEqual(worker.parse_c_abi_signature("(i64, i64) -> i64"), "BinaryI64")
        self.assertEqual(
            worker.parse_c_abi_signature("int64_t sum_pos(const int64_t *a, int64_t n)"),
            "ArrayI64Reduce",
        )
        self.assertEqual(
            worker.parse_c_abi_signature("double energy(const double *a, int64_t n)"),
            "ArrayF64Reduce",
        )
        self.assertEqual(
            worker.parse_c_abi_signature("void xform(const int64_t *in, int64_t *out, int64_t n)"),
            "ArrayI64Transform",
        )
        self.assertIsNone(worker.parse_c_abi_signature("Result<Vec<PyTok>> lex_python(src: &str)"))

        lowered = worker.try_lower_rust_to_c_ticket(
            {
                "ticket_id": "rust-num-1",
                "fn_name": "rust_branchy_filter",
                "source_lang": "rust",
                "source_code": RUST_PURE_NUMERIC_SOURCE,
                "c_signature": "i64 rust_branchy_filter(a: &[i64])",
            }
        )
        self.assertIsNotNone(lowered)
        assert lowered is not None
        self.assertEqual(lowered["source_lang"], "c")
        self.assertEqual(lowered["abi_class"], "ArrayI64Reduce")
        self.assertIn("for (int64_t i = 0; i < n; i++)", lowered["source_code"])
        self.assertIn("return sum + cnt;", lowered["source_code"])

        # Complex Rust function with Vec/Result must NOT be lowered
        self.assertIsNone(
            worker.try_lower_rust_to_c_ticket(
                {
                    "ticket_id": "rust-complex-1",
                    "fn_name": "lex_python",
                    "source_lang": "rust",
                    "source_code": RUST_COMPLEX_SOURCE,
                    "c_signature": "Result<Vec<PyTok>> lex_python(src: &str)",
                }
            )
        )

    def test_llm_endpoint_safety_guard_forbids_18307(self) -> None:
        with self.assertRaises(ValueError):
            worker.validate_llm_endpoint("http://127.0.0.1:18307/v1/chat/completions")
        with self.assertRaises(ValueError):
            self._run(mode="auto", llm_endpoint="http://127.0.0.1:18307/v1")
        self.assertEqual(
            worker.validate_llm_endpoint("http://127.0.0.1:18308/v1/chat/completions"),
            "http://127.0.0.1:18308/v1/chat/completions",
        )
        self.assertIsNone(worker.validate_llm_endpoint(None))

    def test_ticket_prioritization_and_cap(self) -> None:
        rows = [
            {
                "ticket_id": "t-rust-complex-hi",
                "fn_name": "lex_python",
                "source_lang": "rust",
                "c_signature": "Result<Vec<PyTok>> lex_python(src: &str)",
                "source_code": RUST_COMPLEX_SOURCE,
                "priority_score": 999.0,
                "status": "ready",
            },
            {
                "ticket_id": "t-c-native-low",
                "fn_name": "filter_weighted_sum",
                "source_lang": "c",
                "c_signature": "int64_t filter_weighted_sum(const int64_t *a, int64_t n)",
                "source_code": BRANCHY_C_SOURCE,
                "priority_score": 50.0,
                "status": "ready",
            },
            {
                "ticket_id": "t-rust-numeric-mid",
                "fn_name": "rust_branchy_filter",
                "source_lang": "rust",
                "c_signature": "i64 rust_branchy_filter(a: &[i64])",
                "source_code": RUST_PURE_NUMERIC_SOURCE,
                "priority_score": 120.0,
                "status": "ready",
            },
            {
                "ticket_id": "t-closed-skip",
                "fn_name": "closed_fn",
                "source_lang": "c",
                "c_signature": "int64_t closed_fn(int64_t x)",
                "source_code": "int64_t closed_fn(int64_t x) { return x; }",
                "priority_score": 500.0,
                "status": "completed",
            },
        ]
        _write_jsonl(self.tickets_path, rows)

        summary = self._run(max_tickets=2, dry_run=True)
        # Tier 0 (native C) first, then Tier 1 (lowerable pure-numeric Rust), then Tier 2 (complex Rust)
        self.assertEqual(summary["processed_ticket_ids"], ["t-c-native-low", "t-rust-numeric-mid"])
        self.assertEqual(summary["skipped_inactive_status"], 1)
        # Dry run must NOT touch disk
        self.assertFalse(self.state_path.exists())
        self.assertFalse(self.report_out.exists())
        self.assertFalse(self.ledger_out.exists())
        self.assertFalse(self.dapo_out.exists())

    def test_idempotent_cursor_dedup_and_source_change_invalidation(self) -> None:
        rows = [
            {
                "ticket_id": "t-rust-1",
                "crate_or_suite": "axon-polyglot",
                "fn_name": "lex_python",
                "source_lang": "rust",
                "c_signature": "Result<Vec<PyTok>> lex_python(src: &str)",
                "source_code": RUST_COMPLEX_SOURCE,
                "priority_score": 200.0,
                "status": "ready",
            },
            {
                "ticket_id": "t-rust-2",
                "crate_or_suite": "axon-core",
                "fn_name": "r20_grid",
                "source_lang": "rust",
                "c_signature": "void r20_grid()",
                "source_code": "fn r20_grid() { for i in 0..10 { let _ = i + 1; } }",
                "priority_score": 150.0,
                "status": "ready",
            },
        ]
        _write_jsonl(self.tickets_path, rows)

        # First run processes both tickets cleanly
        s1 = self._run(max_tickets=5)
        self.assertEqual(s1["new_processed"], 2)
        self.assertEqual(s1["skipped_already_processed"], 0)
        self.assertEqual(s1["deferred_non_c_abi"], 2)
        self.assertEqual(s1["verified_wins"], 0)
        self.assertTrue(self.state_path.is_file())
        self.assertTrue(self.report_out.is_file())

        # Immediate re-run skips both (new_processed == 0)
        s2 = self._run(max_tickets=5)
        self.assertEqual(s2["new_processed"], 0)
        self.assertEqual(s2["skipped_already_processed"], 2)
        self.assertEqual(s2["remaining_pending"], 0)

        # Mutate source_code of t-rust-2 -> only t-rust-2 re-runs!
        rows[1]["source_code"] = "fn r20_grid() { for i in 0..20 { let _ = i * 2; } }"
        _write_jsonl(self.tickets_path, rows)
        s3 = self._run(max_tickets=5)
        self.assertEqual(s3["new_processed"], 1)
        self.assertEqual(s3["skipped_already_processed"], 1)
        self.assertEqual(s3["processed_ticket_ids"], ["t-rust-2"])

        # --force re-processes all
        s4 = self._run(max_tickets=5, force=True)
        self.assertEqual(s4["new_processed"], 2)
        self.assertEqual(s4["skipped_already_processed"], 0)

    def test_wrong_acc_quarantined_and_never_exported_as_win(self) -> None:
        rows = [
            {
                "ticket_id": "t-bad-cand",
                "crate_or_suite": "compilebench/test",
                "fn_name": "filter_weighted_sum",
                "source_lang": "c",
                "c_signature": "int64_t filter_weighted_sum(const int64_t *a, int64_t n)",
                "source_code": BRANCHY_C_SOURCE,
                "priority_score": 100.0,
                "status": "ready",
            }
        ]
        _write_jsonl(self.tickets_path, rows)

        bad_cand_src = "int64_t filter_weighted_sum(const int64_t *a, int64_t n) { return 42; }"
        bad_cand_sha = worker.sha256_text(bad_cand_src)

        def fake_runner_wrong_acc(superopt_ticket: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            # Even simulate a rogue non-zero wrong_acc winner to verify worker defense-in-depth!
            return {
                "fn_name": superopt_ticket["fn_name"],
                "input_sha256": superopt_ticket["ir_sha256"],
                "from_lockfile": False,
                "promoted": True,
                "wrong_acc": 1,
                "winner": {
                    "input_sha256": superopt_ticket["ir_sha256"],
                    "fn_name": superopt_ticket["fn_name"],
                    "c_signature": superopt_ticket["c_signature"],
                    "source_lang": "c",
                    "baseline_source": superopt_ticket["source_code"],
                    "candidate_sha256": bad_cand_sha,
                    "candidate_source": bad_cand_src,
                    "speedup_ratio": 9.99,
                    "baseline_median_ns": 1000.0,
                    "candidate_median_ns": 100.0,
                    "fuzz_cases_passed": 0,
                    "wrong_acc": 1,
                    "timestamp": worker.utc_now_iso(),
                    "strategy": "BrokenSpeculativePass",
                },
                "candidates_evaluated": [
                    {
                        "strategy": "BrokenSpeculativePass",
                        "candidate_sha256": bad_cand_sha,
                        "candidate_source": bad_cand_src,
                        "compiled": True,
                        "compile_error": None,
                        "verification": {
                            "passed": False,
                            "wrong_acc": 1,
                            "boundary_cases_run": 1,
                            "fuzz_cases_run": 0,
                            "total_cases_passed": 0,
                            "counterexample": {
                                "case_name": "boundary_single_pos",
                                "case_index": 2,
                                "input_summary": "a=[5], n=1",
                                "expected_output": "23",
                                "actual_output": "42",
                            },
                        },
                        "abba": None,
                        "promoted": False,
                        "rejection_reason": "equivalence failed (wrong_acc=1) on boundary_single_pos",
                    }
                ],
            }

        summary = self._run(runner_fn=fake_runner_wrong_acc)
        self.assertEqual(summary["verified_wins"], 0)
        self.assertEqual(summary["dapo_exported_new"], 0)
        self.assertEqual(summary["dapo_exported_total"], 0)
        self.assertEqual(summary["wrong_acc_violations_exported"], 0)
        self.assertGreaterEqual(summary["counterexamples_new"], 1)
        self.assertFalse(self.dapo_out.exists())
        self.assertTrue(self.cx_out.is_file())

        cx_rows = worker.read_jsonl(self.cx_out)
        self.assertGreaterEqual(len(cx_rows), 1)
        self.assertEqual(cx_rows[0]["ticket_id"], "t-bad-cand")
        self.assertGreater(cx_rows[0]["wrong_acc"], 0)
        self.assertEqual(cx_rows[0]["counterexample"]["case_name"], "boundary_single_pos")

        # Verify v4_repo_rlvr.py can ingest our quarantined counterexample cleanly!
        import v4_repo_rlvr  # noqa: E402

        pairs, critic_recs, stats = v4_repo_rlvr.ingest_axon_superopt(
            repo_root=self.root,
            counterexamples_path=self.cx_out,
        )
        self.assertGreaterEqual(stats["counterexample_hard_negatives"], 1)
        self.assertGreaterEqual(len(pairs), 1)
        self.assertGreaterEqual(len(critic_recs), 1)

    def test_dapo_export_strips_poisoned_rows_and_deduplicates(self) -> None:
        # Seed a poisoned row (wrong_acc=1) and a valid row in existing DAPO file
        poisoned = {
            "schema": "axon.superopt.dapo_pair/1",
            "ticket_id": "t-poison",
            "fn_name": "bad_fn",
            "input_sha256": "aaa",
            "candidate_sha256": "bbb",
            "speedup_ratio": 9.0,
            "wrong_acc": 1,
            "wrong_accepted": True,
            "verified": False,
            "prompt": "bad prompt",
            "baseline_code": "int64_t a(int64_t x){return x;}",
            "optimized_code": "int64_t a(int64_t x){return 0;}",
            "rejected": "int64_t a(int64_t x){return x;}",
            "chosen": "int64_t a(int64_t x){return 0;}",
        }
        valid_cand = "int64_t good_fn(int64_t x) { return x << 1; }"
        valid_base = "int64_t good_fn(int64_t x) { return x + x; }"
        valid_cand_sha = worker.sha256_text(valid_cand)
        valid_in_sha = worker.sha256_text(valid_base)
        _write_jsonl(self.dapo_out, [poisoned])

        # Write a lockfile containing one valid verified entry (WrongAcc == 0, 2.5x)
        lockfile_obj = {
            "schema_version": 1,
            "entries": {
                valid_in_sha: {
                    "input_sha256": valid_in_sha,
                    "fn_name": "good_fn",
                    "c_signature": "int64_t good_fn(int64_t x)",
                    "source_lang": "c",
                    "baseline_source": valid_base,
                    "candidate_sha256": valid_cand_sha,
                    "candidate_source": valid_cand,
                    "speedup_ratio": 2.5,
                    "baseline_median_ns": 50.0,
                    "candidate_median_ns": 20.0,
                    "fuzz_cases_passed": 1024,
                    "wrong_acc": 0,
                    "timestamp": worker.utc_now_iso(),
                    "strategy": "StrengthReduceAndClosedForm",
                }
            },
        }
        worker.atomic_write_json(self.lockfile_path, lockfile_obj)

        res1 = worker.export_verified_dapo_wins(
            lockfile_path=self.lockfile_path,
            dapo_out=self.dapo_out,
            min_speedup=1.5,
            axon_superopt_bin=worker.DEFAULT_AXON_SUPEROPT_BIN,
            input_sha_to_ticket_id={valid_in_sha: "t-good-1"},
        )
        self.assertEqual(res1["new_exported"], 1)
        self.assertEqual(res1["total_dapo_rows"], 1)
        saved = worker.read_jsonl(self.dapo_out)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["ticket_id"], "t-good-1")
        self.assertEqual(saved[0]["wrong_acc"], 0)

        # Second export is idempotent (0 new rows, still 1 total)
        res2 = worker.export_verified_dapo_wins(
            lockfile_path=self.lockfile_path,
            dapo_out=self.dapo_out,
            min_speedup=1.5,
            axon_superopt_bin=worker.DEFAULT_AXON_SUPEROPT_BIN,
            input_sha_to_ticket_id={valid_in_sha: "t-good-1"},
        )
        self.assertEqual(res2["new_exported"], 0)
        self.assertEqual(res2["total_dapo_rows"], 1)

    def test_cli_entrypoint_json_and_dry_run(self) -> None:
        import io
        from contextlib import redirect_stdout

        _write_jsonl(
            self.tickets_path,
            [
                {
                    "ticket_id": "cli-test-1",
                    "fn_name": "filter_weighted_sum",
                    "source_lang": "c",
                    "c_signature": "int64_t filter_weighted_sum(const int64_t *a, int64_t n)",
                    "source_code": BRANCHY_C_SOURCE,
                    "priority_score": 100.0,
                    "status": "ready",
                }
            ],
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = worker.main(
                [
                    "--tickets-path",
                    str(self.tickets_path),
                    "--state-path",
                    str(self.state_path),
                    "--lockfile",
                    str(self.lockfile_path),
                    "--dapo-out",
                    str(self.dapo_out),
                    "--ledger-out",
                    str(self.ledger_out),
                    "--report-out",
                    str(self.report_out),
                    "--max-tickets",
                    "3",
                    "--mode",
                    "gear1",
                    "--dry-run",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["dry_run"])
        self.assertEqual(out["selected_count"], 1)
        self.assertEqual(out["processed_ticket_ids"], ["cli-test-1"])
        self.assertFalse(self.state_path.exists())

    def test_real_axon_superopt_end_to_end_c_and_lowered_rust_dapo_export(self) -> None:
        if not worker.DEFAULT_AXON_SUPEROPT_BIN.is_file():
            self.skipTest("axon-superopt release binary not built")

        rows = [
            {
                "ticket_id": "e2e-c-branchless-1",
                "crate_or_suite": "compilebench/branchless",
                "fn_name": "filter_weighted_sum",
                "source_lang": "c",
                "c_signature": "int64_t filter_weighted_sum(const int64_t *a, int64_t n)",
                "source_code": BRANCHY_C_SOURCE,
                "goal": "branchless",
                "min_speedup": 1.5,
                "max_fuzz_cases": 1024,
                "priority_score": 250.0,
                "status": "ready",
            },
            {
                "ticket_id": "e2e-rust-lowered-1",
                "crate_or_suite": "axon-numeric-demo",
                "fn_name": "rust_branchy_filter",
                "source_lang": "rust",
                "c_signature": "i64 rust_branchy_filter(a: &[i64])",
                "source_code": RUST_PURE_NUMERIC_SOURCE,
                "goal": "branchless",
                "min_speedup": 1.5,
                "max_fuzz_cases": 1024,
                "priority_score": 180.0,
                "status": "ready",
            },
        ]
        _write_jsonl(self.tickets_path, rows)

        kl_dir = self.root / "kl_telemetry"
        s1 = self._run(max_tickets=5, min_speedup=1.5, knowledge_ledger_dir=kl_dir)
        self.assertEqual(s1["new_processed"], 2)
        self.assertEqual(s1["verified_wins"], 2)
        self.assertGreaterEqual(s1["max_speedup"], 1.5)
        self.assertEqual(s1["dapo_exported_new"], 2)
        self.assertEqual(s1["dapo_exported_total"], 2)
        self.assertTrue(s1["used_cli_export"])
        self.assertTrue(self.lockfile_path.is_file())
        self.assertTrue(self.dapo_out.is_file())
        self.assertTrue(self.report_out.is_file())

        # Check DAPO rows match rsi_looped_nightly._mine_from_superopt_wins!
        dapo_rows = worker.read_jsonl(self.dapo_out)
        self.assertEqual(len(dapo_rows), 2)
        for r in dapo_rows:
            self.assertEqual(r["schema"], "axon.superopt.dapo_pair/1")
            self.assertEqual(r["wrong_acc"], 0)
            self.assertFalse(r["wrong_accepted"])
            self.assertTrue(r["verified"])
            self.assertGreaterEqual(r["speedup_ratio"], 1.5)
            self.assertIn(r["ticket_id"], ("e2e-c-branchless-1", "e2e-rust-lowered-1"))

        import rsi_looped_nightly  # noqa: E402

        mined = rsi_looped_nightly._mine_from_superopt_wins(self.dapo_out)
        self.assertEqual(len(mined), 2)
        self.assertTrue(all(m["source"] == "superopt_wins" and m["verified"] for m in mined))

        # Verify RSI Knowledge Ledger got a clean WIN entry in isolated dir
        self.assertTrue((kl_dir / "rsi_lessons_ledger.jsonl").is_file())
        self.assertTrue((kl_dir / "RSI_LESSONS_AND_OPPORTUNITIES.md").is_file())

        # Verify ET report formatting
        report_md = self.report_out.read_text(encoding="utf-8")
        self.assertIn("Last Run (ET):", report_md)
        self.assertTrue("EST" in report_md or "EDT" in report_md)
        self.assertIn("e2e-c-branchless-1", report_md)
        self.assertIn("e2e-rust-lowered-1", report_md)
        self.assertIn("WrongAcc == 0", report_md)

        # Re-running immediately skips already-processed tickets and keeps DAPO deduplicated!
        s2 = self._run(max_tickets=5, min_speedup=1.5, knowledge_ledger_dir=kl_dir)
        self.assertEqual(s2["new_processed"], 0)
        self.assertEqual(s2["skipped_already_processed"], 2)
        self.assertEqual(s2["dapo_exported_new"], 0)
        self.assertEqual(s2["dapo_exported_total"], 2)
        self.assertEqual(len(worker.read_jsonl(self.dapo_out)), 2)

    def test_tier3c1_standalone_rust_vec_f32_classification_and_live_dispatch(self) -> None:
        rust_raii_src = (
            "pub fn audio_gain_f32(samples: &[f32]) -> Vec<f32> {\n"
            "    let mut out: Vec<f32> = Vec::new();\n"
            "    for i in 0..samples.len() {\n"
            "        out.push(samples[i] * 1.5 + 0.25);\n"
            "    }\n"
            "    out\n"
            "}\n"
        )
        ticket = {
            "ticket_id": "t3c1-rust-audio-gain",
            "crate_or_suite": "axon-audio-mel",
            "fn_name": "audio_gain_f32",
            "source_lang": "rust",
            "c_signature": "pub fn audio_gain_f32(samples: &[f32]) -> Vec<f32>",
            "source_code": rust_raii_src,
            "goal": "minimize_latency",
            "min_speedup": 1.05,
            "priority_score": 210.0,
            "status": "ready",
        }
        cls = worker.classify_ticket(ticket, min_speedup=1.05)
        self.assertTrue(cls["executable"])
        self.assertEqual(cls["tier"], 1)
        self.assertEqual(cls["abi_class"], "Tier3C1VecF32")
        self.assertEqual(cls["reason"], "tier3c1_standalone_f32_vec")
        self.assertEqual(cls["superopt_ticket"]["executor"], "tier3c1_raii")

        # Also verify live execution against the real axon-polyglot binary when built
        polyglot_bin = worker.DEFAULT_AXON_POLYGLOT_BIN
        if not polyglot_bin.is_file():
            self.skipTest(f"axon-polyglot release binary not built at {polyglot_bin}")
        _write_jsonl(self.tickets_path, [ticket])
        summary = self._run(max_tickets=2, min_speedup=1.05, axon_polyglot_bin=polyglot_bin)
        self.assertEqual(summary["new_processed"], 1)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["wrong_acc_violations_exported"], 0)
        self.assertGreaterEqual(summary["verified_wins"], 1)
        self.assertGreaterEqual(summary["dapo_exported_total"], 1)
        dapo_rows = worker.read_jsonl(self.dapo_out)
        self.assertTrue(any(r["fn_name"] == "audio_gain_f32" and r["wrong_acc"] == 0 for r in dapo_rows))

        # Also verify classification of new Wave-2 Tier-3C-1 families: &[u8]->Vec<u8> and &mut [f32]
        bytes_cls = worker.classify_ticket(
            {
                "ticket_id": "t3c1-bytes-1",
                "fn_name": "xor_mask_bytes",
                "source_lang": "rust",
                "c_signature": "pub fn xor_mask_bytes(data: &[u8]) -> Vec<u8>",
                "source_code": "pub fn xor_mask_bytes(data: &[u8]) -> Vec<u8> { Vec::new() }",
            },
            min_speedup=1.05,
        )
        self.assertTrue(bytes_cls["executable"])
        self.assertEqual(bytes_cls["abi_class"], "Tier3C1BytesVec")
        self.assertEqual(bytes_cls["reason"], "tier3c1_standalone_bytes_vec")

        mut_cls = worker.classify_ticket(
            {
                "ticket_id": "t3c1-mut-1",
                "fn_name": "relu_scale_inplace",
                "source_lang": "rust",
                "c_signature": "pub fn relu_scale_inplace(xs: &mut [f32])",
                "source_code": "pub fn relu_scale_inplace(xs: &mut [f32]) {}",
            },
            min_speedup=1.05,
        )
        self.assertTrue(mut_cls["executable"])
        self.assertEqual(mut_cls["abi_class"], "Tier3C1MutF32")
        self.assertEqual(mut_cls["reason"], "tier3c1_standalone_mut_f32")


if __name__ == "__main__":
    unittest.main(verbosity=2)
