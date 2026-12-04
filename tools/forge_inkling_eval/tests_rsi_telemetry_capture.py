#!/usr/bin/env python3
"""Comprehensive unit tests for the 12-Signal RSI Telemetry Capture Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import rsi_telemetry_capture as cap


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestRsiTelemetryCapture12Signals(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.telemetry_dir = self.root / "telemetry"
        self.intake_dir = self.root / "intake"
        self.looped_dir = self.root / "looped_coder_data"
        self.micode_sessions = self.root / "micode_sessions"
        self.crates_dir = self.root / "crates"
        self.compilebench_dir = self.root / "compilebench"
        self.manifest_path = self.root / "active_manifest.json"
        self.cered_tap = self.root / "cered_tap.jsonl"

        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.intake_dir.mkdir(parents=True, exist_ok=True)
        self.looped_dir.mkdir(parents=True, exist_ok=True)

        self.cfg = cap.CaptureConfig(
            telemetry_dir=self.telemetry_dir,
            intake_dir=self.intake_dir,
            looped_coder_data_dir=self.looped_dir,
            cered_tap_paths=[self.cered_tap],
            micode_session_dirs=[self.micode_sessions],
            active_manifest_paths=[self.manifest_path],
            axon_crates_dir=self.crates_dir,
            compilebench_dir=self.compilebench_dir,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Signal #1: MTP Draft-Miss & High-Entropy Surprise Token Capture
    # ------------------------------------------------------------------
    def test_signal1_draft_miss_and_surprise_tokens(self) -> None:
        _write_jsonl(
            self.cfg.tee_path,
            [
                {
                    "ts_ms": 1796353634259,
                    "model": "Qwen3.8-Flash-Next",
                    "upstream": "cere-t4-gpu1",
                    "status": 200,
                    "ttfb_ms": 48,
                    "duration_ms": 120,
                    "response": {
                        "cere": {
                            "request_id": "req-draft-1",
                            "execution_mode": "native",
                            "speculative": {
                                "draft_accepted": 12,
                                "draft_rejected": 4,
                                "rejected_positions": [3, 7, 11, 15],
                            },
                        },
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": "fn main() {}"},
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "fn",
                                            "logprob": -0.05,
                                            "top_logprobs": [
                                                {"token": "fn", "logprob": -0.05},
                                                {"token": "pub", "logprob": -2.50},
                                            ],
                                        },
                                        {
                                            "token": "solve",
                                            "logprob": -0.70,
                                            "top_logprobs": [
                                                {"token": "solve", "logprob": -0.70},
                                                {"token": "compute", "logprob": -0.95},
                                            ],
                                        },
                                    ]
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 16},
                    },
                }
            ],
        )
        _write_jsonl(
            self.cered_tap,
            [
                {
                    "ts_utc": "2026-12-04T18:00:00Z",
                    "request_id": "cered-tap-99",
                    "model": "Inkling-2-Mini",
                    "draft_accepted": 8,
                    "draft_rejected": 2,
                    "rejected_positions": [2, 9],
                }
            ],
        )
        res = cap.extract_draft_miss_and_surprise_tokens(self.cfg)
        self.assertEqual(res["new_rows"], 2)
        self.assertEqual(res["draft_miss_rows"], 2)
        self.assertEqual(res["surprise_rows"], 1)

        rows = _read_jsonl(self.cfg.signal1_path)
        tee_row = [r for r in rows if r["request_id"] == "req-draft-1"][0]
        self.assertEqual(tee_row["draft_accepted"], 12)
        self.assertEqual(tee_row["draft_rejected"], 4)
        self.assertEqual(tee_row["rejected_positions"], [3, 7, 11, 15])
        self.assertEqual(tee_row["surprise_token_count"], 1)
        self.assertAlmostEqual(tee_row["min_margin"], 0.25, places=3)
        self.assertTrue(tee_row["ready_for_drafttrain"])
        self.assertTrue(tee_row["ready_for_halting_gate"])

        # Idempotent re-run appends 0 rows
        res2 = cap.extract_draft_miss_and_surprise_tokens(self.cfg)
        self.assertEqual(res2["new_rows"], 0)
        self.assertEqual(res2["total_rows"], 2)

    # ------------------------------------------------------------------
    # Signal #2: Request-to-Outcome Linkage
    # ------------------------------------------------------------------
    def test_signal2_request_outcome_links_and_implicit_revert(self) -> None:
        sess_dir = self.micode_sessions / "micode-sess-001"
        _write_jsonl(
            sess_dir / "events.jsonl",
            [
                {"ts_ms": 1796243400000, "event": {"type": "session_start", "session_id": "micode-sess-001", "model": "claude-fusen", "workspace_root": "/home/cklaus/projects/axon"}},
                {"ts_ms": 1796243401000, "event": {"type": "turn_start", "turn": 1}},
                {"ts_ms": 1796243402000, "event": {"type": "tool_call", "id": "c1", "name": "edit", "args": {"path": "crates/axon-core/src/lib.rs"}}},
                {"ts_ms": 1796243403000, "event": {"type": "tool_call", "id": "c2", "name": "bash", "args": {"command": "cargo test"}}},
                {"ts_ms": 1796243404000, "event": {"type": "tool_result", "id": "c2", "name": "bash", "outcome": {"Success": {"output": json.dumps({"exit_code": 101, "stderr": "error[E0308]: mismatched types"})}}}},
                {"ts_ms": 1796243405000, "event": {"type": "turn_end", "reason": "stop"}},
                {"ts_ms": 1796243440000, "event": {"type": "turn_start", "turn": 2}},
                # Same file edited again 38s later (< 120s) -> implicit revert!
                {"ts_ms": 1796243440500, "event": {"type": "tool_call", "id": "c3", "name": "edit", "args": {"path": "crates/axon-core/src/lib.rs"}}},
                {"ts_ms": 1796243441000, "event": {"type": "turn_end", "reason": "stop"}},
            ],
        )
        res = cap.link_request_outcomes(self.cfg)
        self.assertEqual(res["new_rows"], 2)
        self.assertEqual(res["implicit_reverts"], 1)
        self.assertGreaterEqual(res["nonzero_diag_count"], 1)

        rows = _read_jsonl(self.cfg.signal2_path)
        t1 = [r for r in rows if r["turn_id"] == "1"][0]
        t2 = [r for r in rows if r["turn_id"] == "2"][0]
        self.assertEqual(t1["test_exit_code"], 101)
        self.assertNotEqual(t1["diag_code"], 0)
        self.assertTrue(t2["implicit_revert"])
        self.assertLessEqual(t2["revert_delta_s"], 120.0)
        self.assertEqual(t2["revert_file"], "crates/axon-core/src/lib.rs")

    # ------------------------------------------------------------------
    # Signal #3: Targeted Frontier-Escalation Distillation Capture
    # ------------------------------------------------------------------
    def test_signal3_frontier_escalations(self) -> None:
        _write_jsonl(
            self.cfg.fusen_routing_path,
            [
                {
                    "ts_utc": "2026-12-04T15:00:00Z",
                    "trace_id": "fusen-abc",
                    "tier": "tier_3_frontier_opus",
                    "requested_model": "claude-qwen",
                    "target_model": "claude-sonnet-5-5",
                    "duration_ms": 1450.0,
                },
                {
                    "ts_utc": "2026-12-04T15:01:00Z",
                    "trace_id": "fusen-local",
                    "tier": "tier_2_qwen_local",
                    "requested_model": "claude-qwen",
                    "target_model": "claude-qwen",
                    "duration_ms": 210.0,
                },
            ],
        )
        _write_jsonl(
            self.intake_dir / "shadow_dpo_pairs.jsonl",
            [
                {
                    "pair_id": "pair-sonnet-1",
                    "session_id": "sess-1",
                    "ts": "2026-12-04T15:02:00Z",
                    "harvest_kind": "shadow:divergent",
                    "agreement": 0.2,
                    "input": {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "Fix lifetime error E0597"}]},
                    "preferred_output": "Use owned String instead of &str reference.",
                    "rejected_output": "Add 'static everywhere (error[E0597] still fails).",
                }
            ],
        )
        res = cap.extract_frontier_escalations(self.cfg)
        self.assertEqual(res["new_rows"], 2)
        self.assertEqual(res["paired_distill_ready"], 1)
        self.assertEqual(res["routing_escalations"], 1)
        rows = _read_jsonl(self.cfg.signal3_path)
        paired = [r for r in rows if r["pair_complete"]][0]
        self.assertIn("Fix lifetime", paired["prompt"])
        self.assertIn("owned String", paired["frontier_winning_response"])
        self.assertEqual(paired["frontier_model"], "claude-sonnet-5-5")

    # ------------------------------------------------------------------
    # Signal #4: Truncation Anatomy Capture
    # ------------------------------------------------------------------
    def test_signal4_truncation_anatomy_all_four_root_causes(self) -> None:
        rep_text = " ".join(["the quick brown fox jumps over the lazy dog"] * 6)
        diverse_think = (
            "First inspect the trait signature on the async executor and check Send bounds. "
            "Second verify whether the arena allocator holds a mutable reference across yield points. "
            "Third compare using Arc with RwLock versus a channel message passing worker design. "
            "Fourth trace how cancellation safety interacts with partial buffer flushes during shutdown. "
            "Fifth evaluate zero-copy slicing tradeoffs when forwarding frames to the downstream socket."
        )
        _write_jsonl(
            self.cfg.tee_path,
            [
                # 1. over_thinking
                {
                    "ts_ms": 1796353600000,
                    "model": "Qwen3.8-Flash-Next",
                    "request": {"max_tokens": 200, "reasoning_effort": "high"},
                    "response": {
                        "cere": {"request_id": "trunc-think"},
                        "choices": [{"finish_reason": "length", "message": {"content": f"<think>{diverse_think}</think>\nx = 1"}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 200},
                    },
                },
                # 2. repetition_loop
                {
                    "ts_ms": 1796353601000,
                    "model": "Qwen3.8-Flash-Next",
                    "request": {"max_tokens": 200},
                    "response": {
                        "cere": {"request_id": "trunc-rep", "loop_guard_triggered": True},
                        "choices": [{"finish_reason": "length", "message": {"content": rep_text}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 200},
                    },
                },
                # 3. prompt_bloat
                {
                    "ts_ms": 1796353602000,
                    "model": "Qwen3.8-Flash-Next",
                    "request": {"max_tokens": 256},
                    "response": {
                        "cere": {"request_id": "trunc-bloat"},
                        "choices": [{"finish_reason": "length", "message": {"content": "def clean_fn(x):\n    return x + 1\n"}}],
                        "usage": {"prompt_tokens": 20000, "completion_tokens": 256},
                    },
                },
                # 4. budget_cap
                {
                    "ts_ms": 1796353603000,
                    "model": "Qwen3.8-Flash-Next",
                    "request": {"max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False}},
                    "response": {
                        "cere": {"request_id": "trunc-budget"},
                        "choices": [{"finish_reason": "length", "message": {"content": "def quicksort(a):\n    if len(a) <= 1:\n        return a\n"}}],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 128},
                    },
                },
            ],
        )
        res = cap.analyze_truncation_anatomy(self.cfg)
        self.assertEqual(res["new_rows"], 4)
        by_id = {r["request_id"]: r for r in _read_jsonl(self.cfg.signal4_path)}
        self.assertEqual(by_id["trunc-think"]["root_cause"], "over_thinking")
        self.assertGreater(by_id["trunc-think"]["think_ratio"], 0.6)
        self.assertEqual(by_id["trunc-rep"]["root_cause"], "repetition_loop")
        self.assertTrue(by_id["trunc-rep"]["repetition_detected"])
        self.assertTrue(by_id["trunc-rep"]["loop_guard_triggered"])
        self.assertEqual(by_id["trunc-bloat"]["root_cause"], "prompt_bloat")
        self.assertEqual(by_id["trunc-budget"]["root_cause"], "budget_cap")
        self.assertEqual(by_id["trunc-budget"]["reasoning_effort"], "off")

    # ------------------------------------------------------------------
    # Signal #5: Production Adapter & Feature Attribution
    # ------------------------------------------------------------------
    def test_signal5_adapter_attribution_and_rollback_flag(self) -> None:
        self.manifest_path.write_text(
            json.dumps({"adapter_sha256": "deadbeef1234567890abcdef", "promoted_at": "2026-12-04T06:00:00Z"}),
            encoding="utf-8",
        )
        # 6 truncated/slow turns for a regressed adapter group -> should recommend rollback
        tee_rows = []
        for i in range(6):
            tee_rows.append(
                {
                    "ts_ms": 1796353600000 + i * 1000,
                    "adapter_sha": "badadapter000000",
                    "gear": "tier_2_qwen_local",
                    "diag_code": 0,
                    "repo_bank_fp": "axon_core",
                    "status": 200,
                    "ttfb_ms": 18000,
                    "duration_ms": 20000,
                    "response": {
                        "choices": [{"finish_reason": "length", "message": {"content": "x"}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 50},
                    },
                }
            )
        # 6 healthy turns falling back to active manifest SHA
        for i in range(6):
            tee_rows.append(
                {
                    "ts_ms": 1796353700000 + i * 1000,
                    "gear": "tier_2_qwen_local",
                    "diag_code": 0,
                    "repo_bank_fp": "axon_core",
                    "status": 200,
                    "ttfb_ms": 40,
                    "duration_ms": 500,
                    "response": {
                        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 32}},
                    },
                }
            )
        _write_jsonl(self.cfg.tee_path, tee_rows)
        res = cap.build_adapter_attribution(self.cfg)
        self.assertEqual(res["group_count"], 2)
        self.assertEqual(res["rollback_recommended_groups"], 1)
        latest = json.loads(self.cfg.signal5_latest_path.read_text(encoding="utf-8"))
        self.assertTrue(latest["rollback_recommended_any"])
        by_sha = {g["adapter_sha"]: g for g in latest["groups"]}
        self.assertTrue(by_sha["badadapter000000"]["rollback_recommended"])
        self.assertFalse(by_sha["deadbeef12345678"]["rollback_recommended"])
        self.assertEqual(by_sha["deadbeef12345678"]["cache_hit_pct"], 100.0)

    # ------------------------------------------------------------------
    # Signal #6: Real Hot-Loop IR / Kernel Ticket Capture for axon-superopt
    # ------------------------------------------------------------------
    def test_signal6_hot_loop_tickets(self) -> None:
        rs_file = self.crates_dir / "axon-audio-mel" / "src" / "fft.rs"
        rs_file.parent.mkdir(parents=True, exist_ok=True)
        rs_file.write_text(
            """
pub fn mel_matmul_f32(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut acc: f32 = 0.0;
            for k in 0..n {
                acc += a[i * n + k] * b[k * n + j];
            }
            out[i * n + j] = acc;
        }
    }
}
""",
            encoding="utf-8",
        )
        c_file = self.compilebench_dir / "benchmarks" / "arr-sum" / "c" / "main.c"
        c_file.parent.mkdir(parents=True, exist_ok=True)
        c_file.write_text(
            """
double sum_squares(const double *arr, size_t n) {
    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
        double v = arr[i];
        total += v * v;
    }
    return total;
}
""",
            encoding="utf-8",
        )
        res = cap.capture_hot_loop_tickets(self.cfg)
        self.assertEqual(res["new_rows"], 4)  # mel_matmul_f32 + sum_squares + 2 axon-audio-mel C-ABI kernels
        self.assertGreaterEqual(res["c_abi_tickets_count"], 3)
        tickets = _read_jsonl(self.cfg.signal6_path)
        by_fn = {t["fn_name"]: t for t in tickets}
        self.assertIn("mel_matmul_f32", by_fn)
        self.assertEqual(by_fn["mel_matmul_f32"]["loop_depth"], 3)
        self.assertEqual(by_fn["mel_matmul_f32"]["status"], "ready")
        self.assertIn("sum_squares", by_fn)
        self.assertEqual(by_fn["sum_squares"]["source_lang"], "c")
        self.assertIn("mel_power_energy_f64", by_fn)
        self.assertEqual(by_fn["mel_power_energy_f64"]["source_lang"], "c")
        self.assertEqual(by_fn["mel_power_energy_f64"]["abi_class"], "ArrayF64Reduce")
        self.assertGreater(by_fn["mel_matmul_f32"]["priority_score"], by_fn["sum_squares"]["priority_score"])

    def test_signal6_filters_test_files_test_attrs_and_cfg_test_blocks(self) -> None:
        # 1. File under /tests/, *_test.rs, tests.rs must all be strictly skipped
        for rel in (
            "axon-core/tests/grid_perf.rs",
            "axon-core/src/kernel_test.rs",
            "axon-core/src/tests.rs",
            "axon-core/src/tests/sub.rs",
        ):
            p = self.crates_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                """
pub fn fake_hot_in_test_file(a: &[i64], n: usize) -> i64 {
    let mut s: i64 = 0;
    for i in 0..n {
        for j in 0..n {
            s += a[i] * a[j];
        }
    }
    s
}
""",
                encoding="utf-8",
            )

        # 2. Production file mixing #[cfg(test)] use, real hot fn, #[test] fn, and #[cfg(test)] mod tests
        prod_file = self.crates_dir / "axon-core" / "src" / "kernel.rs"
        prod_file.parent.mkdir(parents=True, exist_ok=True)
        prod_file.write_text(
            """
#[cfg(test)]
use crate::test_helpers::Grid;

pub fn real_prod_dot(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut acc: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            acc += a[i] * b[j];
        }
    }
    acc
}

#[test]
fn r20_mint_obligations_hold_on_the_real_impl_over_a_grid() {
    let mut acc: i64 = 0;
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    acc += a + b + c + d;
                }
            }
        }
    }
    assert!(acc > 0);
}

#[allow(dead_code)]
#[tokio::test]
fn async_grid_check() {
    let mut s: i64 = 0;
    for i in 0..8 {
        for j in 0..8 {
            s += i * j;
        }
    }
    assert!(s >= 0);
}

#[cfg(test)]
mod tests {
    fn cfg_test_helper_grid(xs: &[i64], n: usize) -> i64 {
        let mut t: i64 = 0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    t += xs[i] + xs[j] + xs[k];
                }
            }
        }
        t
    }
}
""",
            encoding="utf-8",
        )

        res = cap.capture_hot_loop_tickets(self.cfg)
        self.assertEqual(res["new_rows"], 1)
        tickets = _read_jsonl(self.cfg.signal6_path)
        fn_names = [t["fn_name"] for t in tickets]
        self.assertEqual(fn_names, ["real_prod_dot"])
        self.assertNotIn("r20_mint_obligations_hold_on_the_real_impl_over_a_grid", fn_names)
        self.assertNotIn("async_grid_check", fn_names)
        self.assertNotIn("cfg_test_helper_grid", fn_names)
        self.assertNotIn("fake_hot_in_test_file", fn_names)

    def test_signal6_emits_c_abi_kernels_for_dsp_scoring_and_vm_crates(self) -> None:
        import axon_superopt_worker as superopt_worker

        for crate, fname, fn_body in (
            (
                "axon-audio-mel",
                "mel.rs",
                "pub fn apply_mel(p: &[f32], w: &[f32], out: &mut [f32], n: usize) {\n"
                "    for m in 0..n {\n        let mut acc: f32 = 0.0;\n"
                "        for k in 0..n {\n            acc += p[k] * w[m * n + k];\n        }\n"
                "        out[m] = acc;\n    }\n}\n",
            ),
            (
                "axon-fusen-fast",
                "semantic_index.rs",
                "pub fn dot_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {\n"
                "    let mut acc: f32 = 0.0;\n    for i in 0..n {\n"
                "        acc += a[i] * b[i] + a[i];\n    }\n    acc\n}\n",
            ),
            (
                "axon-vm",
                "admit.rs",
                "pub fn score_policy(xs: &[i64], n: usize) -> i64 {\n"
                "    let mut acc: i64 = 0;\n    for i in 0..n {\n"
                "        acc += xs[i] * 3 + 1;\n    }\n    acc\n}\n",
            ),
        ):
            fp = self.crates_dir / crate / "src" / fname
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(fn_body, encoding="utf-8")

        res = cap.capture_hot_loop_tickets(self.cfg)
        self.assertEqual(res["c_abi_tickets_count"], 6)
        tickets = _read_jsonl(self.cfg.signal6_path)
        c_tickets = [t for t in tickets if t["source_lang"] == "c"]
        self.assertEqual(len(c_tickets), 6)
        crates_covered = {t["crate_or_suite"] for t in c_tickets}
        self.assertEqual(crates_covered, {"axon-audio-mel", "axon-fusen-fast", "axon-vm"})

        # Every emitted C-ABI ticket MUST parse cleanly under axon_superopt_worker's C-ABI validator
        for ct in c_tickets:
            parsed_abi = superopt_worker.parse_c_abi_signature(ct["c_signature"])
            self.assertIsNotNone(parsed_abi, f"Invalid C ABI signature: {ct['c_signature']}")
            self.assertEqual(parsed_abi, ct["abi_class"])
            self.assertIn("#include <stdint.h>", ct["source_code"])
            self.assertEqual(ct["status"], "ready")

    # ------------------------------------------------------------------
    # Signal #7: Prefix-Cache Invalidation Offsets
    # ------------------------------------------------------------------
    def test_signal7_prefix_cache_invalidations(self) -> None:
        _write_jsonl(
            self.cfg.tee_path,
            [
                # Session A: timestamp churn inside prompt
                {
                    "ts_ms": 1796353600000,
                    "session_id": "sess-ts",
                    "model": "claude-qwen",
                    "request": {"messages": [{"role": "system", "content": "You are Axon. current_date: 2026-12-04T14:00:01Z"}, {"role": "user", "content": "hi"}]},
                },
                {
                    "ts_ms": 1796353610000,
                    "session_id": "sess-ts",
                    "model": "claude-qwen",
                    "request": {"messages": [{"role": "system", "content": "You are Axon. current_date: 2026-12-04T14:00:11Z"}, {"role": "user", "content": "hi"}, {"role": "user", "content": "next"}]},
                },
                # Session B: unsorted JSON keys
                {
                    "ts_ms": 1796353620000,
                    "session_id": "sess-json",
                    "model": "claude-qwen",
                    "request": {"messages": [{"role": "system", "content": 'Config: {"alpha": 1, "beta": 2}'}, {"role": "user", "content": "go"}]},
                },
                {
                    "ts_ms": 1796353630000,
                    "session_id": "sess-json",
                    "model": "claude-qwen",
                    "request": {"messages": [{"role": "system", "content": 'Config: {"beta": 2, "alpha": 1}'}, {"role": "user", "content": "go"}, {"role": "user", "content": "more"}]},
                },
                # Session C: clean append-only prefix -> should NOT emit invalidation
                {
                    "ts_ms": 1796353640000,
                    "session_id": "sess-clean",
                    "model": "claude-qwen",
                    "request": {"messages": [{"role": "system", "content": "Stable system prompt."}]},
                },
                {
                    "ts_ms": 1796353650000,
                    "session_id": "sess-clean",
                    "model": "claude-qwen",
                    "request": {"messages": [{"role": "system", "content": "Stable system prompt."}, {"role": "user", "content": "new turn"}]},
                },
            ],
        )
        res = cap.analyze_prefix_cache_invalidations(self.cfg)
        self.assertEqual(res["new_rows"], 2)
        by_sess = {r["session_id"]: r for r in _read_jsonl(self.cfg.signal7_path)}
        self.assertEqual(by_sess["sess-ts"]["invalidator_category"], "timestamp_or_clock")
        self.assertEqual(by_sess["sess-json"]["invalidator_category"], "unsorted_json_keys")
        self.assertNotIn("sess-clean", by_sess)

    # ------------------------------------------------------------------
    # Signal #8: Context-Waste / Read-to-Edit Attribution
    # ------------------------------------------------------------------
    def test_signal8_context_waste_attribution(self) -> None:
        # Session 1: zero-edit spin (reads 4 files, 4 turns, 0 edits)
        _write_jsonl(
            self.micode_sessions / "spin-sess" / "events.jsonl",
            [
                {"ts_ms": 1796243400000, "event": {"type": "session_start", "session_id": "spin-sess", "model": "claude-fusen"}},
                {"ts_ms": 1796243401000, "event": {"type": "turn_start", "turn": 1}},
                {"ts_ms": 1796243402000, "event": {"type": "tool_call", "name": "read", "args": {"path": "src/a.rs"}}},
                {"ts_ms": 1796243403000, "event": {"type": "turn_start", "turn": 2}},
                {"ts_ms": 1796243404000, "event": {"type": "tool_call", "name": "read", "args": {"path": "src/b.rs"}}},
                {"ts_ms": 1796243405000, "event": {"type": "turn_start", "turn": 3}},
                {"ts_ms": 1796243406000, "event": {"type": "tool_call", "name": "read", "args": {"path": "src/c.rs"}}},
                {"ts_ms": 1796243407000, "event": {"type": "turn_start", "turn": 4}},
                {"ts_ms": 1796243408000, "event": {"type": "tool_call", "name": "read", "args": {"path": "src/d.rs"}}},
            ],
        )
        # Session 2: surgical read-then-edit (reads 2, edits 1 of them on turn 2 -> precision 0.5)
        _write_jsonl(
            self.micode_sessions / "good-sess" / "events.jsonl",
            [
                {"ts_ms": 1796243500000, "event": {"type": "session_start", "session_id": "good-sess", "model": "claude-fusen"}},
                {"ts_ms": 1796243501000, "event": {"type": "turn_start", "turn": 1}},
                {"ts_ms": 1796243502000, "event": {"type": "tool_call", "name": "read", "args": {"path": "src/x.rs"}}},
                {"ts_ms": 1796243503000, "event": {"type": "tool_call", "name": "read", "args": {"path": "src/y.rs"}}},
                {"ts_ms": 1796243504000, "event": {"type": "turn_start", "turn": 2}},
                {"ts_ms": 1796243505000, "event": {"type": "tool_call", "name": "edit", "args": {"path": "src/x.rs"}}},
            ],
        )
        res = cap.analyze_context_waste(self.cfg)
        self.assertEqual(res["new_rows"], 2)
        self.assertEqual(res["zero_edit_spins"], 1)
        by_sess = {r["session_id"]: r for r in _read_jsonl(self.cfg.signal8_path)}
        self.assertTrue(by_sess["spin-sess"]["zero_edit_spin"])
        self.assertEqual(by_sess["spin-sess"]["read_precision"], 0.0)
        self.assertIsNone(by_sess["spin-sess"]["turns_to_first_edit"])
        self.assertFalse(by_sess["good-sess"]["zero_edit_spin"])
        self.assertEqual(by_sess["good-sess"]["read_precision"], 0.5)
        self.assertEqual(by_sess["good-sess"]["turns_to_first_edit"], 2)

    # ------------------------------------------------------------------
    # Signal #9: Eval Ceiling & Auto-Graduating Hard Benchmarks
    # ------------------------------------------------------------------
    def test_signal9_eval_ceilings_and_hard_task_graduation(self) -> None:
        _write_jsonl(
            self.telemetry_dir / "autoresearch_micode_ledger.jsonl",
            [
                {"ts": "2026-12-04T10:00:00Z", "target": "micode", "performance": {"mean_score": 0.99}},
                {"ts": "2026-12-04T11:00:00Z", "target": "micode", "performance": {"mean_score": 1.00}},
                {"ts": "2026-12-04T12:00:00Z", "target": "micode", "performance": {"mean_score": 1.00}, "recommended_hard_tier": ["09-context-marathon"]},
            ],
        )
        # Seed Signal #3 output so Signal #9 graduates a hard task from it
        _write_jsonl(
            self.cfg.signal3_path,
            [
                {
                    "trace_id": "esc-hard-1",
                    "pair_complete": True,
                    "frontier_model": "claude-sonnet-5-5",
                    "failure_diag_code": 3,
                    "failure_diag_name": "borrow_checker",
                    "prompt": "Fix complex async borrow checker error across three traits in axon-meta-exec.",
                    "local_qwen_attempt": "clone everything incorrectly",
                    "frontier_winning_response": "Use Arc<RwLock<State>> with scoped guard drop before await.",
                }
            ],
        )
        res = cap.detect_eval_ceilings_and_graduate(self.cfg)
        self.assertIn("autoresearch_micode:micode", res["saturated_suites"])
        self.assertEqual(res["graduated_tasks_new"], 1)
        hard_tasks = _read_jsonl(self.cfg.signal9_hard_tasks_path)
        self.assertEqual(len(hard_tasks), 1)
        self.assertEqual(hard_tasks[0]["difficulty"], "hard")
        self.assertEqual(hard_tasks[0]["source_signal"], "signal3_frontier_escalation")

    # ------------------------------------------------------------------
    # Signal #10: Cross-Session Fix Pattern / Skill Mining
    # ------------------------------------------------------------------
    def test_signal10_cross_session_fix_patterns(self) -> None:
        _write_jsonl(
            self.intake_dir / "trainloop_verified_trajectories.jsonl",
            [
                {
                    "task_id": f"t-{i}",
                    "source_session_id": f"sess-{i}",
                    "bucket": "tool_recovery:_edit",
                    "outcome_kind": "tool_error_to_success",
                    "verified": True,
                    "prompt": f"Fix failed _edit invocation in /home/cklaus/projects/axon/crates/axon-core/src/a{i}.rs",
                    "failed_code": '{"input": "[src/a.rs#0000]\\nPUT 1=1"}',
                    "chosen": '{"input": "[src/a.rs#743B]\\nPUT 1=1"}',
                }
                for i in range(4)
            ],
        )
        res = cap.mine_cross_session_fix_patterns(self.cfg)
        self.assertEqual(res["clusters_total"], 1)
        self.assertEqual(res["promotion_ready_count"], 1)
        patterns = _read_jsonl(self.cfg.signal10_path)
        self.assertEqual(patterns[0]["count"], 4)
        self.assertEqual(patterns[0]["unique_sessions"], 4)
        self.assertIn("axon", patterns[0]["repos"])
        self.assertTrue(patterns[0]["promotion_ready"])

    # ------------------------------------------------------------------
    # Signal #11: Hardware Physics & Eval Noise Guard
    # ------------------------------------------------------------------
    def test_signal11_hardware_physics_guard_clean_and_risks(self) -> None:
        clean_gpus = cap._parse_nvidia_smi_csv(
            "0, NVIDIA RTX PRO 6000, 52, 65.0, 600.0, 2100, 12000, 96000, P0\n"
            "1, NVIDIA RTX 5090, 58, 120.0, 575.0, 2400, 22000, 32768, P0\n"
        )
        self.assertEqual(len(clean_gpus), 2)
        clean_mem = cap._parse_proc_meminfo("MemTotal: 131072000 kB\nMemAvailable: 90000000 kB\nSwapTotal: 8388608 kB\nSwapFree: 8300000 kB\n")
        clean_tmp = {"tmp_used_pct": 12.5, "tmp_free_mb": 40000.0}

        res = cap.capture_hardware_physics_guard(
            self.cfg,
            gpu_reader=lambda: clean_gpus,
            mem_reader=lambda: clean_mem,
            tmp_reader=lambda: clean_tmp,
        )
        self.assertEqual(res["eval_noise_risk"], "clean")
        self.assertEqual(res["gpu_count"], 2)
        rows = _read_jsonl(self.cfg.signal11_path)
        self.assertTrue(rows[0]["eval_gate_safe"])

        # Thermal throttle detection
        hot_gpus = [dict(clean_gpus[0], temp_c=86.0)]
        risk, flags = cap.classify_eval_noise_risk(hot_gpus, clean_mem, clean_tmp)
        self.assertEqual(risk, "thermal_throttle")
        self.assertTrue(any("thermal_throttle" in f for f in flags))

        # Power cap detection
        pcap_gpus = [dict(clean_gpus[0], power_w=590.0, power_cap_w=600.0, clocks_gr_mhz=850.0)]
        risk2, _ = cap.classify_eval_noise_risk(pcap_gpus, clean_mem, clean_tmp)
        self.assertEqual(risk2, "power_cap")

        # VRAM contention detection
        vram_gpus = [dict(clean_gpus[1], mem_used_mb=32000.0, mem_total_mb=32768.0)]
        risk3, _ = cap.classify_eval_noise_risk(vram_gpus, clean_mem, clean_tmp)
        self.assertEqual(risk3, "vram_contention")

        # Swap saturation detection
        bad_mem = {"swap_used_mb": 7500.0, "swap_total_mb": 8192.0, "swap_used_pct": 91.5, "ram_avail_mb": 2048.0}
        risk4, _ = cap.classify_eval_noise_risk(clean_gpus, bad_mem, clean_tmp)
        self.assertEqual(risk4, "swap_saturated")

    # ------------------------------------------------------------------
    # Signal #12: Tool-API & Harness Friction
    # ------------------------------------------------------------------
    def test_signal12_tool_harness_friction(self) -> None:
        _write_jsonl(
            self.intake_dir / "trainloop_verified_trajectories.jsonl",
            [
                {
                    "source_session_id": "s1",
                    "bucket": "tool_recovery:_edit",
                    "outcome_kind": "tool_error_to_success",
                    "prompt": "Fix failed _edit invocation: hash mismatch #0000",
                    "failed_code": '{"input": "[a.rs#0000]"}',
                },
                {
                    "source_session_id": "s2",
                    "bucket": "t4-format-correction",
                    "outcome_kind": "tool_error_to_success",
                    "prompt": "Fix failed apply_patch invocation: schema error missing required field",
                    "failed_code": '{"bad": true}',
                },
            ],
        )
        _write_jsonl(
            self.cfg.spans_path,
            [
                {
                    "trace_id": "tr-1",
                    "component": "micode",
                    "stage": "bash",
                    "status": "error",
                    "tokens": 300,
                    "meta": {"tool_name": "bash", "tool_error": "Permission denied writing /etc/foo", "retries": 2},
                },
                {
                    "trace_id": "tr-2",
                    "component": "micode",
                    "stage": "bash",
                    "status": "timeout",
                    "tokens": 500,
                    "meta": {"tool_name": "bash", "tool_error": "Command timed out after 30s", "retries": 1},
                },
            ],
        )
        res = cap.analyze_tool_harness_friction(self.cfg)
        self.assertEqual(res["total_tool_errors"], 4)
        rows = _read_jsonl(self.cfg.signal12_path)
        kinds = {(r["tool_name"], r["error_kind"]): r for r in rows}
        self.assertIn(("_edit", "edit_miss"), kinds)
        self.assertIn(("apply_patch", "schema_err"), kinds)
        self.assertIn(("bash", "perm_denied"), kinds)
        self.assertIn(("bash", "timeout"), kinds)
        self.assertEqual(kinds[("bash", "perm_denied")]["retry_count"], 2)

    # ------------------------------------------------------------------
    # End-to-End Orchestrator: --run-all, --dry-run, Summary MD & Idempotency
    # ------------------------------------------------------------------
    def test_run_all_dry_run_and_idempotency(self) -> None:
        # Dry-run creates no artifacts
        dry = cap.run_all_signals(self.cfg, dry_run=True)
        self.assertEqual(len(dry["results"]), 12)
        self.assertFalse(self.cfg.summary_md_path.exists())
        self.assertFalse(self.cfg.state_path.exists())

        # Live run creates summary MD with ET timestamp & state file
        live1 = cap.run_all_signals(self.cfg, dry_run=False)
        self.assertEqual(len(live1["results"]), 12)
        self.assertTrue(self.cfg.summary_md_path.is_file())
        md = self.cfg.summary_md_path.read_text(encoding="utf-8")
        self.assertIn("12-Signal RSI Telemetry Capture Summary", md)
        self.assertIn("Generated (ET):", md)

        # Second immediate live run appends 0 duplicate rows across all 12 signals
        live2 = cap.run_all_signals(self.cfg, dry_run=False)
        for sid in range(1, 13):
            self.assertEqual(
                live2["results"][sid]["new_rows"],
                0,
                f"Signal #{sid} emitted duplicate rows on idempotent re-run!",
            )


if __name__ == "__main__":
    unittest.main()
