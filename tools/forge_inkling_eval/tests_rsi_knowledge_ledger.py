#!/usr/bin/env python3
"""Unit tests for the Unified Automatic RSI Lessons, Failures & Opportunities Ledger
and the superopt_wins -> rsi_looped_nightly DAPO mining bridge.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
LOOPED_DIR = THIS_DIR.parent / "looped_coder"
for _p in (THIS_DIR, LOOPED_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import rsi_knowledge_ledger as rkl  # noqa: E402
import rsi_looped_nightly as rln  # noqa: E402


class TestRsiKnowledgeLedger(unittest.TestCase):
    def test_deduplication_increments_occurrences_and_avoids_markdown_bloat(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_ledger_dedup_") as td:
            tdir = Path(td)
            why = "Un-gated softmax over repo_mem injected symbol noise on general prompts"
            rule = "Always add a learned null-sink logit and cos_tau threshold to external memory cross-attention"

            r1 = rkl.record_rsi_cycle_lesson(
                loop="ablation_v2_v5",
                cycle_id="cyc-001",
                outcome="FAIL",
                what_changed="v5 naive repo_mem eval #1",
                metrics={"pref_acc": 0.5385},
                failure_root_cause=why,
                lesson_rule=rule,
                ts="2026-12-04T15:00:00Z",
                telemetry_dir=tdir,
            )
            r2 = rkl.record_rsi_cycle_lesson(
                loop="looped_coder_v5",
                cycle_id="cyc-002",
                outcome="FAIL",
                what_changed="v5 naive repo_mem eval #2",
                metrics={"pref_acc": 0.5410},
                failure_root_cause=why + "  ",  # trailing whitespace must normalize identically
                lesson_rule=rule + ".",
                ts="2026-12-04T16:00:00Z",
                telemetry_dir=tdir,
            )
            r3 = rkl.record_rsi_cycle_lesson(
                loop="looped_coder_v5",
                cycle_id="cyc-003",
                outcome="FAIL",
                what_changed="v5 naive repo_mem eval #3",
                metrics={"pref_acc": 0.5390},
                failure_root_cause=why.upper(),
                lesson_rule=rule,
                ts="2026-12-04T17:00:00Z",
                telemetry_dir=tdir,
            )

            self.assertTrue(r1["ok"] and r2["ok"] and r3["ok"])
            self.assertEqual(r1["occurrences"], 1)
            self.assertEqual(r2["occurrences"], 2)
            self.assertEqual(r3["occurrences"], 3)

            # JSONL remains strictly append-only (3 lines)
            rows = rkl.load_rsi_lessons(tdir / rkl.DEFAULT_LEDGER_FILENAME)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["schema"], rkl.SCHEMA_RSI_LESSON)
            self.assertEqual(rows[2]["occurrences"], 3)

            # Aggregation deduplicates to 1 unique failure & 1 unique rule with occurrences == 3
            agg = rkl.aggregate_rsi_lessons(rows)
            self.assertEqual(len(agg["failures"]), 1)
            self.assertEqual(agg["failures"][0]["occurrences"], 3)
            self.assertEqual(set(agg["failures"][0]["loops"]), {"ablation_v2_v5", "looped_coder_v5"})
            self.assertEqual(len(agg["rules"]), 1)
            self.assertEqual(agg["rules"][0]["occurrences"], 3)

            # Markdown renders cleanly once with ×3 and ET timestamp (EST/EDT)
            md_path = tdir / rkl.DEFAULT_MARKDOWN_FILENAME
            self.assertTrue(md_path.is_file())
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("## 1. Recent Wins & Promotions", md)
            self.assertIn('## 2. Failures & Exact Root Causes ("Why")', md)
            self.assertIn("## 3. Distilled Engineering Rules (Deduplicated)", md)
            self.assertIn("## 4. Ranked Open Opportunities", md)
            self.assertIn("`×3`", md)
            self.assertIn("[×3 |", md)
            self.assertTrue("EST" in md or "EDT" in md)
            # Ensure the failure root cause row is NOT duplicated 3 times in section 2
            self.assertEqual(md.lower().count("un-gated softmax over repo_mem"), 1)

    def test_opportunity_ranking_and_resolution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_ledger_opp_") as td:
            tdir = Path(td)
            rkl.record_rsi_cycle_lesson(
                loop="loopgate_rsi_fast",
                cycle_id="opp-1",
                outcome="NEUTRAL",
                what_changed="health sweep 1",
                opportunities=[
                    {"title": "Low priority cleanup", "priority": "P3", "impact": "minor"},
                    {"title": "Fix OOM VRAM guard", "priority": "P0", "impact": "critical"},
                    {"title": "Reduce max_tokens_truncations", "priority": "P1", "impact": "high"},
                    {"title": "Already solved bug", "priority": "P0", "status": "open"},
                ],
                ts="2026-12-04T15:00:00Z",
                telemetry_dir=tdir,
            )
            # Mark "Already solved bug" resolved and repeat P1 opportunity twice
            rkl.record_rsi_cycle_lesson(
                loop="loopgate_rsi_fast",
                cycle_id="opp-2",
                outcome="WIN",
                what_changed="health sweep 2",
                opportunities=[
                    {"title": "Reduce max_tokens_truncations", "priority": "P1", "impact": "high"},
                    {"title": "Already solved bug", "priority": "P0", "status": "resolved"},
                ],
                ts="2026-12-04T16:00:00Z",
                telemetry_dir=tdir,
            )

            rows = rkl.load_rsi_lessons(tdir / rkl.DEFAULT_LEDGER_FILENAME)
            agg = rkl.aggregate_rsi_lessons(rows)
            titles = [o["title"] for o in agg["opportunities"]]
            self.assertNotIn("Already solved bug", titles)
            self.assertEqual(titles, [
                "Fix OOM VRAM guard",
                "Reduce max_tokens_truncations",
                "Low priority cleanup",
            ])
            # Repeated P1 got occurrence boost (80 + 5 = 85)
            p1 = agg["opportunities"][1]
            self.assertEqual(p1["occurrences"], 2)
            self.assertEqual(p1["rank_score"], 85)

    def test_fail_soft_returns_error_dict_without_raising(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_ledger_fs_") as td:
            # Pass a regular file where a directory is expected to trigger OSError
            blocker = Path(td) / "not_a_dir"
            blocker.write_text("x", encoding="utf-8")
            res = rkl.record_rsi_cycle_lesson(
                loop="test_loop",
                cycle_id="fs-1",
                outcome="FAIL",
                what_changed="test fail soft",
                telemetry_dir=blocker,
                fail_soft=True,
            )
            self.assertFalse(res["ok"])
            self.assertIn("error", res)

    def test_three_loop_extractors_capture_wins_failures_and_opportunities(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_ledger_ext_") as td:
            tdir = Path(td)

            # 1. Loopgate RSI extractor (OOM error + max_tokens_truncations)
            lg_res = rkl.record_loopgate_rsi_cycle(
                {
                    "cycle_id": "rsi-fast-test-1",
                    "ts": "2026-12-04T18:00:00Z",
                    "mode": "fast",
                    "status": "error",
                    "errors": ["train_rlcd_lora HTTP 500: CUDA out of memory"],
                    "lora_skip_reason": None,
                    "learning": {
                        "promoted": False,
                        "brier_delta": -0.05,
                        "ece_delta": -0.10,
                        "wrong_acc": 0,
                    },
                    "health_kpis": {"max_tokens_truncations": 28, "upstream_model_null_pct": 25.0},
                    "diagnostics": {"issues": ["max_tokens_truncations>10"]},
                },
                telemetry_dir=tdir,
            )
            self.assertTrue(lg_res["ok"])
            self.assertEqual(lg_res["record"]["outcome"], "FAIL")
            self.assertIn("GPU 0 OOM", lg_res["record"]["failure_root_cause"])

            # 2. Looped-Qwen3.8 v5 extractor (promoted win)
            lc_res = rkl.record_looped_coder_cycle(
                {
                    "event": "e2e_v5_rsi",
                    "cycle_id": "looped-v5-test-1",
                    "ts": "2026-12-04T18:10:00Z",
                    "status": "promoted",
                    "promoted": True,
                    "gate_passed": True,
                    "gate_reasons": [],
                    "eval_metrics": {
                        "wrong_acc": 0,
                        "direct_parity": 1.0,
                        "suite_a_pass": 0.78,
                        "suite_c_acc": 0.73,
                        "suite_d_pass": 0.85,
                    },
                    "mining": {"deduped_curated_pairs": 120, "sources": {"superopt_wins": 4}},
                    "promotion_manifest": {"adapter_sha256": "abc123def4567890"},
                },
                telemetry_dir=tdir,
            )
            self.assertTrue(lc_res["ok"])
            self.assertEqual(lc_res["record"]["outcome"], "WIN")
            self.assertTrue(lc_res["record"]["promoted"])
            self.assertEqual(lc_res["record"]["artifact_sha"], "abc123def4567890")

            # 3. Auto-upgrade extractor (1 win + 2 failures + 1 up_to_date skipped)
            au_res = rkl.record_auto_upgrade_run(
                {
                    "mode": "apply",
                    "finished_utc": "2026-12-04T18:20:00Z",
                    "components": [
                        {"name": "axon_daemons", "status": "deployed", "head": "1111aaaa2222", "detail": "ok", "wall_ms": 12.0},
                        {
                            "name": "micode",
                            "status": "failed_install",
                            "head": "bab226faa835",
                            "detail": "[Errno 30] Read-only file system: '/usr/local/bin/micode.prev'",
                            "wall_ms": 21000.0,
                        },
                        {
                            "name": "axon_compiler",
                            "status": "failed_oracle",
                            "head": "9b8129940a5e",
                            "detail": "1-bench oracle failed (WrongAcc must be 0)",
                            "wall_ms": 33000.0,
                        },
                        {"name": "gpu1_prod_t4", "status": "up_to_date", "head": "d06e49dad8fd", "detail": "unchanged"},
                    ],
                },
                telemetry_dir=tdir,
            )
            self.assertEqual(len(au_res), 3)  # up_to_date skipped
            md = (tdir / rkl.DEFAULT_MARKDOWN_FILENAME).read_text(encoding="utf-8")
            self.assertIn("axon_daemons deployed", md)
            self.assertIn("ReadWritePaths=/usr/local/bin", md)
            self.assertIn("1-bench oracle failed", md)

    def test_seed_verified_session_lessons_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_ledger_seed_") as td:
            tdir = Path(td)
            first = rkl.seed_verified_session_lessons(telemetry_dir=tdir)
            second = rkl.seed_verified_session_lessons(telemetry_dir=tdir)
            self.assertGreaterEqual(first["added"], 8)
            self.assertEqual(second["added"], 0)
            self.assertEqual(first["total_records"], second["total_records"])

    def test_superopt_wins_dapo_mining_link_c(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_superopt_linkc_") as td:
            root = Path(td)
            superopt_jsonl = root / "superopt_wins_dapo.jsonl"
            rows = [
                {
                    "schema": "axon.superopt.dapo_pair/1",
                    "source": "superopt_wins",
                    "bucket": "superopt_verified_speedup",
                    "fn_name": "filter_weighted_sum",
                    "c_signature": "int64_t filter_weighted_sum(const int64_t *a, int64_t n)",
                    "speedup_ratio": 4.4,
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                    "prompt": "Superoptimize filter_weighted_sum for maximum speed over clang -O3 with WrongAcc == 0.",
                    "baseline_code": "int64_t filter_weighted_sum(const int64_t *a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) if(a[i]>0) s+=a[i]*3+7; return s; }",
                    "optimized_code": "int64_t filter_weighted_sum(const int64_t * __restrict__ a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) { uint64_t m=(uint64_t)(-(int64_t)(a[i]>0)); s+=(int64_t)(((uint64_t)(a[i]*3+7))&m); } return s; }",
                },
                {
                    "schema": "axon.superopt.dapo_pair/1",
                    "source": "superopt_wins",
                    "fn_name": "poisoned_kernel",
                    "speedup_ratio": 9.0,
                    "wrong_acc": 1,
                    "wrong_accepted": False,
                    "prompt": "Superoptimize poisoned_kernel for maximum speed over clang -O3.",
                    "baseline_code": "int64_t poisoned_kernel(int64_t x) { return x; }",
                    "optimized_code": "int64_t poisoned_kernel(int64_t x) { return 0; }",
                },
            ]
            superopt_jsonl.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            pairs, summary = rln.mine_coding_failure_recoveries(
                intake_dir=root / "empty_intake",
                tee_traj_path=root / "empty_tee.jsonl",
                compilebench_dir=root / "empty_cb",
                harnessbench_dir=root / "empty_hb",
                benchmarks_dir=root / "empty_bm",
                superopt_dapo_path=superopt_jsonl,
            )
            self.assertEqual(summary["sources"]["superopt_wins"], 1)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["source"], "superopt_wins")
            self.assertFalse(pairs[0]["wrong_accepted"])
            self.assertGreater(pairs[0]["reward_margin"], 0.0)


if __name__ == "__main__":
    unittest.main()
