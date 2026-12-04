#!/usr/bin/env python3
"""Pure-CPU unit tests for `agy_transcript_harvester.py`.

Verifies:
  1. Real-schema Antigravity transcript parsing (USER_INPUT + subagent SYSTEM_MESSAGE,
     edit_file/write_file/run_command -> fail -> fix -> pass!, plus transcript.jsonl fallback)
  2. Structured `diag_code` (`1..63`) classification matching `v5_compiler_oracle`
  3. Fail-closed secret scrubbing across all secret patterns (zero raw secret leakage!)
  4. Heldout eval anti-leakage guard (frozen Suite A/B/C/D task IDs & `split == "heldout"`)
  5. Incremental byte-offset cursor & dedup (re-run -> `new == 0`; append -> only new emitted)
  6. `--dry-run` zero-mutation guarantee
  7. ET (`America/New_York`) report rendering
  8. Direct ingestion compatibility with `rsi_looped_nightly.py`
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_THIS_DIR = Path(__file__).resolve().parent
_LOOPED_DIR = _THIS_DIR.parent / "looped_coder"
for _d in (_THIS_DIR, _LOOPED_DIR):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import agy_transcript_harvester as harv  # noqa: E402


def _write_transcript(brain_dir: Path, conv_id: str, events: list[dict[str, Any]], *, compact_only: bool = False) -> Path:
    logs_dir = brain_dir / conv_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    fname = "transcript.jsonl" if compact_only else "transcript_full.jsonl"
    p = logs_dir / fname
    with p.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")
    return p


def _generic_cmd(exit_code: int, output: str, step: int) -> dict[str, Any]:
    return {
        "step_index": step,
        "source": "agent",
        "type": "GENERIC",
        "status": "DONE",
        "created_at": "2026-12-04T20:00:00Z",
        "content": (
            "Created At: 2026-12-04T15:00:00-05:00\n"
            "Completed At: 2026-12-04T15:00:01-05:00\n"
            f"Command exited with code {exit_code}.\n\n"
            f"Command output:\n{output}"
        ),
    }


def _generic_edit_ok(path: str, step: int) -> dict[str, Any]:
    return {
        "step_index": step,
        "source": "agent",
        "type": "GENERIC",
        "status": "DONE",
        "created_at": "2026-12-04T20:00:00Z",
        "content": (
            "Created At: 2026-12-04T15:00:00-05:00\n"
            "Completed At: 2026-12-04T15:00:01-05:00\n"
            f"Made 1 replacement in {path} starting at line 10 (+1/-1 lines)."
        ),
    }


def _make_edit_fail_fix_pass_events(
    *,
    prompt: str = "Fix the borrow checker and type bug in src/kv_pool.rs and verify with cargo test.",
    use_subagent_sysmsg: bool = False,
    stderr_fail: str = "error[E0308]: mismatched types\n  --> src/kv_pool.rs:14:9\nexpected `usize`, found `i32`",
    verify_cmd: str = "cargo test -p axon-core kv_pool",
    target_bad: str = "let slots: usize = delta_i32;",
    repl_good: str = "let slots: usize = delta_i32.max(0) as usize;",
) -> list[dict[str, Any]]:
    first_ev: dict[str, Any]
    if use_subagent_sysmsg:
        first_ev = {
            "step_index": 0,
            "source": "system",
            "type": "SYSTEM_MESSAGE",
            "status": "DONE",
            "created_at": "2026-12-04T20:00:00Z",
            "content": (
                "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n"
                "<SYSTEM_MESSAGE>\n"
                f"[Message] timestamp=2026-12-04T20:00:00Z sender=parent priority=HIGH content={prompt}\n"
                "</SYSTEM_MESSAGE>"
            ),
        }
    else:
        first_ev = {
            "step_index": 0,
            "source": "user_interact",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-12-04T20:00:00Z",
            "content": prompt,
        }

    return [
        first_ev,
        # Turn 1: initial edit that introduces a type error + run cargo test (fails!)
        {
            "step_index": 1,
            "source": "agent",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-04T20:00:05Z",
            "tool_calls": [
                {
                    "name": "edit_file",
                    "args": {
                        "Path": "/home/cklaus/projects/axon/src/kv_pool.rs",
                        "Target": "let slots: usize = 0;",
                        "Replacement": target_bad,
                    },
                },
                {
                    "name": "run_command",
                    "args": {"CommandLine": verify_cmd, "WaitMsBeforeAsync": 5000},
                },
            ],
        },
        _generic_edit_ok("/home/cklaus/projects/axon/src/kv_pool.rs", 2),
        _generic_cmd(101, stderr_fail, 3),
        # Turn 2: winning edit + re-run cargo test (exit 0!)
        {
            "step_index": 4,
            "source": "agent",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-04T20:00:15Z",
            "tool_calls": [
                {
                    "name": "edit_file",
                    "args": {
                        "Path": "/home/cklaus/projects/axon/src/kv_pool.rs",
                        "Target": target_bad,
                        "Replacement": repl_good,
                    },
                },
                {
                    "name": "run_command",
                    "args": {"CommandLine": verify_cmd, "WaitMsBeforeAsync": 5000},
                },
            ],
        },
        _generic_edit_ok("/home/cklaus/projects/axon/src/kv_pool.rs", 5),
        _generic_cmd(0, "running 4 tests\ntest result: ok. 4 passed; 0 failed;", 6),
        {
            "step_index": 7,
            "source": "agent",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-04T20:00:20Z",
            "content": "Fixed the E0308 cast in kv_pool.rs and verified all 4 tests pass.",
        },
    ]


class TestAgyTranscriptHarvester(unittest.TestCase):
    def test_real_schema_edit_fail_fix_pass_and_compact_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="agy_harv_parse_") as td:
            root = Path(td)
            brain = root / "brain"
            out_dir = root / "out"
            state_path = root / "telemetry" / "state.json"
            report_path = root / "telemetry" / "AGY_HARVESTER_REPORT.md"

            # Conversation 1: USER_INPUT in transcript_full.jsonl -> Rust E0308 (diag_code=2)
            _write_transcript(brain, "conv-rust-001", _make_edit_fail_fix_pass_events())
            # Conversation 2: Subagent SYSTEM_MESSAGE in fallback transcript.jsonl -> Python KeyError (diag_code=8)
            _write_transcript(
                brain,
                "conv-py-subagent-002",
                _make_edit_fail_fix_pass_events(
                    prompt="Fix missing key lookup in cache_index.py and pass python3 -m unittest.",
                    use_subagent_sysmsg=True,
                    stderr_fail="Traceback (most recent call last):\n  File 'cache_index.py', line 9\nKeyError: 'missing_slot'",
                    verify_cmd="python3 -m unittest test_cache_index.py",
                    target_bad="return table[key]",
                    repl_good="return table.get(key, 0)",
                ),
                compact_only=True,
            )

            res = harv.run_harvest(
                brain_dir=brain,
                out_dir=out_dir,
                state_path=state_path,
                report_path=report_path,
            )

            self.assertEqual(res["conversations_discovered"], 2)
            self.assertEqual(res["conversations_scanned"], 2)
            self.assertEqual(res["new_sft"], 2)
            self.assertEqual(res["new_repair"], 2)
            self.assertEqual(res["new_dapo"], 2)
            self.assertEqual(res["heldout_rows_blocked"], 0)
            self.assertEqual(res["diag_code_counts"], {"2": 1, "8": 1})

            sft_rows = [json.loads(ln) for ln in (out_dir / harv.SFT_FILENAME).read_text(encoding="utf-8").splitlines()]
            rep_rows = [json.loads(ln) for ln in (out_dir / harv.REPAIR_FILENAME).read_text(encoding="utf-8").splitlines()]
            dapo_rows = [json.loads(ln) for ln in (out_dir / harv.DAPO_FILENAME).read_text(encoding="utf-8").splitlines()]

            self.assertEqual(len(sft_rows), 2)
            self.assertEqual(sft_rows[0]["schema"], harv.SCHEMA_SFT)
            self.assertEqual(sft_rows[0]["verify_exit_code"], 0)
            self.assertEqual(sft_rows[0]["wrong_acc"], 0)
            self.assertEqual(sft_rows[0]["split"], "train")
            self.assertGreaterEqual(len(sft_rows[0]["edits"]), 1)
            self.assertEqual(len(sft_rows[0]["messages"]), 2)

            self.assertEqual(len(rep_rows), 2)
            by_dc = {r["diag_code"]: r for r in rep_rows}
            self.assertIn(2, by_dc)
            self.assertEqual(by_dc[2]["diag_name"], "type_mismatch")
            self.assertEqual(by_dc[2]["schema"], harv.SCHEMA_REPAIR)
            self.assertEqual(len(by_dc[2]["messages_chosen"]), 4)
            self.assertEqual(len(by_dc[2]["messages_rejected"]), 4)
            self.assertNotEqual(by_dc[2]["winning_fix"], by_dc[2]["failed_attempt"])
            self.assertIn(8, by_dc)
            self.assertEqual(by_dc[8]["diag_name"], "key_error")

            self.assertEqual(len(dapo_rows), 2)
            self.assertTrue(all(r["source"] == "agy_frontier_transcript" for r in dapo_rows))
            self.assertTrue(all(r["verified"] is True and r["wrong_acc"] == 0 and r["split"] == "train" for r in dapo_rows))

            # Verify ET report rendered properly
            report_md = report_path.read_text(encoding="utf-8")
            self.assertIn("Updated (ET):", report_md)
            self.assertTrue("EST" in report_md or "EDT" in report_md or "ET" in report_md)
            self.assertIn("type_mismatch", report_md)
            self.assertIn("key_error", report_md)

    def test_diag_code_classification_coverage(self) -> None:
        cases = [
            ("error[E0382]: use of moved value: `buf`", 4, "borrow_err"),
            ("SyntaxError: invalid syntax", 1, "syntax_err"),
            ("NameError: name 'foo_bar' is not defined", 3, "undefined_sym"),
            ("AssertionError: expected 7 got 6", 7, "assertion_fail"),
            ("test result: FAILED. 3 passed; 1 failed;", 7, "assertion_fail"),
            ("ModuleNotFoundError: No module named 'missing_mod'", 12, "import_error"),
            ("bash: line 1: cargo: command not found", 60, "env_missing_err"),
        ]
        for stderr_txt, expected_code, expected_name in cases:
            dc, dn, _ = harv.classify_stderr_diagnostic("", stderr=stderr_txt)
            self.assertEqual(dc, expected_code, f"Failed for {stderr_txt!r}: got {(dc, dn)}")
            self.assertEqual(dn, expected_name)

    def test_fail_closed_secret_scrubbing_all_patterns_zero_leakage(self) -> None:
        # Synthetic dummy secrets for every required secret class (never real credentials!)
        fake_secrets = [
            "sk-" + "proj-TestDummyOpenAIKey1234567890ABCDEF",
            "sk-" + "ant-api03-TestDummyAnthropicKey1234567890",
            "AIza" + "SyDummyGoogleApiKey1234567890ABCD",
            "ghp_" + "DummyGitHubPersonalToken1234567890",
            "gho_" + "DummyGitHubOAuthToken123456789012",
            "ghu_" + "DummyGitHubUserToken1234567890123",
            "ghs_" + "DummyGitHubServerToken12345678901",
            "github_" + "pat_11DUMMYPATTOKEN1234567890ABCDEF",
            "xox" + "b-123456789012-123456789012-DummySlackBotTok",
            "AKIA" + "IOSFODNN7DUMMYEX",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9." + "eyJzdWIiOiJkdW1teV91c2VyIn0.DummySig1234567890abcd",
            "DummyBearerVal9876543210",
            "DummyBasicAuthVal987654",
            "DummyApiKeyVal12345",
            "DummyTokenVal98765",
            "DummyPasswdVal54321",
            "DummySecretVal67890",
            "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQDUMMYKEYBODY",
            "session_id=DummyCookieSecretValue9999",
        ]
        secret_blob = (
            f"OPENAI={fake_secrets[0]}\n"
            f"ANTHROPIC={fake_secrets[1]}\n"
            f"GOOGLE={fake_secrets[2]}\n"
            f"GHP={fake_secrets[3]} GHO={fake_secrets[4]} GHU={fake_secrets[5]} GHS={fake_secrets[6]} PAT={fake_secrets[7]}\n"
            f"SLACK={fake_secrets[8]} AWS={fake_secrets[9]}\n"
            f"JWT={fake_secrets[10]}\n"
            f"Bearer {fake_secrets[11]}\n"
            f"Authorization: Basic {fake_secrets[12]}\n"
            f"api_key={fake_secrets[13]} token={fake_secrets[14]} password={fake_secrets[15]} secret={fake_secrets[16]}\n"
            f"-----BEGIN RSA PRIVATE KEY-----\n{fake_secrets[17]}\n-----END RSA PRIVATE KEY-----\n"
            f"Cookie: {fake_secrets[18]}\n"
        )

        with tempfile.TemporaryDirectory(prefix="agy_harv_secrets_") as td:
            root = Path(td)
            brain = root / "brain"
            out_dir = root / "out"
            state_path = root / "telemetry" / "state.json"
            report_path = root / "telemetry" / "report.md"

            events = _make_edit_fail_fix_pass_events(
                prompt=f"Fix auth client config bug cleanly. Context:\n{secret_blob}",
                stderr_fail=f"AssertionError: failed with Bearer {fake_secrets[11]} and {fake_secrets[0]}",
                target_bad=f"let key = \"{fake_secrets[3]}\";",
                repl_good="let key = std::env::var(\"GH_TOKEN\").unwrap_or_default();",
            )
            _write_transcript(brain, "conv-secrets-001", events)

            res = harv.run_harvest(
                brain_dir=brain,
                out_dir=out_dir,
                state_path=state_path,
                report_path=report_path,
            )
            self.assertGreater(res["secrets_redacted_count"], 15)
            self.assertEqual(res["dropped_unscrubbed_secret"], 0)
            self.assertEqual(res["new_sft"], 1)
            self.assertEqual(res["new_repair"], 1)
            self.assertEqual(res["new_dapo"], 1)

            # Inspect EVERY written file on disk: ZERO raw secret substrings may exist anywhere!
            written_files = [
                out_dir / harv.SFT_FILENAME,
                out_dir / harv.REPAIR_FILENAME,
                out_dir / harv.DAPO_FILENAME,
                state_path,
                report_path,
            ]
            for wf in written_files:
                blob = wf.read_text(encoding="utf-8")
                for secret_val in fake_secrets:
                    self.assertNotIn(
                        secret_val,
                        blob,
                        f"RAW SECRET LEAKED into {wf.name}!",
                    )

    def test_heldout_anti_leakage_guard_blocks_all_frozen_suites(self) -> None:
        with tempfile.TemporaryDirectory(prefix="agy_harv_heldout_") as td:
            root = Path(td)
            brain = root / "brain"
            out_dir = root / "out"
            state_path = root / "telemetry" / "state.json"
            report_path = root / "telemetry" / "report.md"

            _write_transcript(
                brain,
                "conv-heldout-suite-a",
                _make_edit_fail_fix_pass_events(
                    prompt="Implement hard_pratt_precedence_ast parser and verify tests.",
                ),
            )
            _write_transcript(
                brain,
                "conv-heldout-synth",
                _make_edit_fail_fix_pass_events(
                    prompt="Optimize synth_lru_ttl_cache eviction and pass pytest.",
                ),
            )
            _write_transcript(
                brain,
                "conv-heldout-suite-d",
                _make_edit_fail_fix_pass_events(
                    prompt="Build repo_diag_taxonomy_classifier for Suite D.",
                ),
            )

            res = harv.run_harvest(
                brain_dir=brain,
                out_dir=out_dir,
                state_path=state_path,
                report_path=report_path,
            )
            self.assertEqual(res["new_sft"], 0)
            self.assertEqual(res["new_repair"], 0)
            self.assertEqual(res["new_dapo"], 0)
            # 3 conversations x (1 SFT + 1 repair + 1 DAPO) = 9 blocked rows
            self.assertEqual(res["heldout_rows_blocked"], 9)

            # Also test direct `split == "heldout"` guard
            blocked, reason = harv.is_heldout_contaminated({"prompt": "Benign task", "split": "heldout"})
            self.assertTrue(blocked)
            self.assertIn("heldout", reason)

    def test_incremental_byte_offset_idempotency_append_and_force(self) -> None:
        with tempfile.TemporaryDirectory(prefix="agy_harv_incr_") as td:
            root = Path(td)
            brain = root / "brain"
            out_dir = root / "out"
            state_path = root / "telemetry" / "state.json"
            report_path = root / "telemetry" / "report.md"

            tpath = _write_transcript(brain, "conv-incr-001", _make_edit_fail_fix_pass_events())

            # Run 1: harvests 1 SFT, 1 repair, 1 DAPO
            r1 = harv.run_harvest(brain_dir=brain, out_dir=out_dir, state_path=state_path, report_path=report_path)
            self.assertEqual((r1["new_sft"], r1["new_repair"], r1["new_dapo"]), (1, 1, 1))
            self.assertEqual(r1["conversations_scanned"], 1)
            self.assertEqual(r1["conversations_skipped_unchanged"], 0)

            # Run 2 (immediate re-run, unchanged file): byte-offset cursor skips file -> new == 0!
            r2 = harv.run_harvest(brain_dir=brain, out_dir=out_dir, state_path=state_path, report_path=report_path)
            self.assertEqual((r2["new_sft"], r2["new_repair"], r2["new_dapo"]), (0, 0, 0))
            self.assertEqual(r2["conversations_scanned"], 0)
            self.assertEqual(r2["conversations_skipped_unchanged"], 1)

            # Append a second episode to the SAME transcript file -> incremental seek reads ONLY appended bytes!
            ep2 = _make_edit_fail_fix_pass_events(
                prompt="Fix IndexError off-by-one in ring_window.py and verify unittest.",
                stderr_fail="IndexError: list index out of range",
                verify_cmd="python3 -m unittest test_ring_window.py",
                target_bad="return arr[len(arr)]",
                repl_good="return arr[-1] if arr else None",
            )
            with tpath.open("a", encoding="utf-8") as fh:
                for ev in ep2:
                    fh.write(json.dumps(ev) + "\n")

            r3 = harv.run_harvest(brain_dir=brain, out_dir=out_dir, state_path=state_path, report_path=report_path)
            self.assertEqual((r3["new_sft"], r3["new_repair"], r3["new_dapo"]), (1, 1, 1))
            self.assertEqual((r3["total_sft"], r3["total_repair"], r3["total_dapo"]), (2, 2, 2))
            self.assertEqual(r3["conversations_scanned"], 1)

            # Run 4 with --force: re-scans from byte 0, dedup prevents any duplicate emission!
            r4 = harv.run_harvest(
                brain_dir=brain,
                out_dir=out_dir,
                state_path=state_path,
                report_path=report_path,
                force=True,
            )
            self.assertEqual((r4["new_sft"], r4["new_repair"], r4["new_dapo"]), (0, 0, 0))
            self.assertEqual(r4["conversations_scanned"], 1)
            self.assertGreaterEqual(r4["duplicates_skipped"], 6)
            self.assertEqual(len((out_dir / harv.SFT_FILENAME).read_text(encoding="utf-8").splitlines()), 2)

    def test_dry_run_zero_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="agy_harv_dry_") as td:
            root = Path(td)
            brain = root / "brain"
            out_dir = root / "out"
            state_path = root / "telemetry" / "state.json"
            report_path = root / "telemetry" / "report.md"

            _write_transcript(brain, "conv-dry-001", _make_edit_fail_fix_pass_events())

            res = harv.run_harvest(
                brain_dir=brain,
                out_dir=out_dir,
                state_path=state_path,
                report_path=report_path,
                dry_run=True,
            )
            self.assertTrue(res["dry_run"])
            self.assertEqual((res["new_sft"], res["new_repair"], res["new_dapo"]), (1, 1, 1))
            self.assertFalse(out_dir.exists())
            self.assertFalse(state_path.exists())
            self.assertFalse(report_path.exists())

    def test_direct_ingestion_compatibility_with_rsi_looped_nightly(self) -> None:
        import rsi_looped_nightly as rsi

        with tempfile.TemporaryDirectory(prefix="agy_harv_rsi_") as td:
            root = Path(td)
            brain = root / "brain"
            agy_dir = root / "agy_frontier"
            intake_dir = root / "intake"
            intake_dir.mkdir(parents=True, exist_ok=True)
            state_path = root / "telemetry" / "state.json"
            report_path = root / "telemetry" / "report.md"

            _write_transcript(brain, "conv-rsi-001", _make_edit_fail_fix_pass_events())

            h_res = harv.run_harvest(
                brain_dir=brain,
                out_dir=agy_dir,
                state_path=state_path,
                report_path=report_path,
            )
            self.assertEqual(h_res["new_dapo"], 1)
            self.assertEqual(h_res["new_repair"], 1)

            # Ingest directly into rsi_looped_nightly.mine_coding_failure_recoveries
            pairs, summary = rsi.mine_coding_failure_recoveries(
                intake_dir=intake_dir,
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
            )
            self.assertEqual(summary["sources"]["agy_frontier"], 1)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["diag_code"], 2)
            self.assertEqual(pairs[0]["wrong_acc"], 0)

            # Ingest directly into rsi_looped_nightly.merge_multiturn_repair_curriculum
            merged_out = root / "multiturn_repair_rsi.jsonl"
            m_res = rsi.merge_multiturn_repair_curriculum(
                merged_out,
                root / "compiler_curriculum" / "compiler_curriculum_repair_multiturn.jsonl",
                agy_repair_path=agy_dir / harv.REPAIR_FILENAME,
            )
            self.assertEqual(m_res["agy_frontier_ingested"], 1)
            self.assertEqual(m_res["total_merged"], 1)
            rows = [json.loads(ln) for ln in merged_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(rows[0]["diag_code"], 2)
            self.assertEqual(len(rows[0]["messages_chosen"]), 4)
            self.assertEqual(len(rows[0]["messages_rejected"]), 4)


if __name__ == "__main__":
    unittest.main()
