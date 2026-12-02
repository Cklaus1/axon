#!/usr/bin/env python3
"""
Unit tests for Loopgate Cost Shield v2 (#81-#87, #89).
Run with:
  python3 -m unittest tests_loopgate_cost_shield_v2.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import loopgate_cost_shield_v2 as cs2

AXON_ROOT = THIS_DIR.parent.parent


class Test81SearchReplaceDiffEnforcer(unittest.TestCase):
    def setUp(self) -> None:
        self.enforcer = cs2.SearchReplaceDiffEnforcer()

    def test_inject_diff_instructions_idempotent(self) -> None:
        s1 = self.enforcer.inject_diff_instructions("You are an assistant.")
        self.assertIsInstance(s1, str)
        self.assertIn("SEARCH/REPLACE", s1)
        s2 = self.enforcer.inject_diff_instructions(s1)
        self.assertEqual(s1, s2)

        blocks = [{"type": "text", "text": "Base prompt"}]
        b1 = self.enforcer.inject_diff_instructions(blocks)
        self.assertEqual(len(b1), 2)
        b2 = self.enforcer.inject_diff_instructions(b1)
        self.assertEqual(len(b2), 2)

    def test_generate_parse_apply_and_validate_savings(self) -> None:
        lines = [f"def helper_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(40)]
        original = "\n".join(lines)
        modified = original.replace("return x + 20", "return x * 20 + 1")

        diff_text = self.enforcer.generate_search_replace_blocks(original, modified, context_lines=2)
        blocks = self.enforcer.parse_search_replace_blocks(diff_text)
        self.assertEqual(len(blocks), 1)

        applied = self.enforcer.apply_search_replace(original, blocks, strict=True)
        self.assertTrue(applied.ok)
        self.assertEqual(applied.updated_content, modified)

        rep_good = self.enforcer.validate_output_policy(original, diff_text)
        self.assertTrue(rep_good.compliant)
        self.assertEqual(rep_good.mode, "search_replace")
        self.assertGreater(rep_good.savings_pct, 85.0)

        # Full-file rewrite should be flagged as non-compliant and converted
        rep_bad = self.enforcer.validate_output_policy(original, modified)
        self.assertFalse(rep_bad.compliant)
        self.assertEqual(rep_bad.mode, "full_rewrite")
        self.assertIsNotNone(rep_bad.converted_diff)
        self.assertGreater(rep_bad.tokens_saved, 200)

    def test_ambiguous_and_missing_search_blocks_fail_strict(self) -> None:
        orig = "alpha = 1\nbeta = 2\nalpha = 1\n"
        amb = self.enforcer.parse_search_replace_blocks(
            "<<<<<<< SEARCH\nalpha = 1\n=======\nalpha = 9\n>>>>>>> REPLACE"
        )
        res = self.enforcer.apply_search_replace(orig, amb, strict=True)
        self.assertFalse(res.ok)
        self.assertIn("ambiguous_match", res.failed_blocks[0]["error"])

        missing = self.enforcer.parse_search_replace_blocks(
            "<<<<<<< SEARCH\ndoes_not_exist\n=======\nnoop\n>>>>>>> REPLACE"
        )
        res2 = self.enforcer.apply_search_replace(orig, missing, strict=True)
        self.assertFalse(res2.ok)
        self.assertEqual(res2.failed_blocks[0]["error"], "search_block_not_found")

    def test_benchmark_real_axon_python_and_rust_files(self) -> None:
        py_file = THIS_DIR / "fleet_governor.py"
        rs_file = AXON_ROOT / "crates" / "axon-ledger" / "src" / "store.rs"
        targets = [p for p in (py_file, rs_file) if p.is_file()]
        self.assertGreaterEqual(len(targets), 1)

        bench = self.enforcer.benchmark_files(targets, edit_line_count=3)
        self.assertEqual(bench["files_benchmarked"], len(targets))
        self.assertGreater(bench["aggregate_savings_pct"], 80.0)
        for item in bench["results"]:
            self.assertTrue(item["apply_exact_match"], msg=f"Exact apply failed on {item['file']}")


class Test82AstSurgicalSlicer(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = cs2.AstSurgicalSlicer()

    def test_python_ast_slicing_reduces_tokens_50_to_75_plus(self) -> None:
        py_src = "import math\nimport json\n\n" + "\n\n".join(
            f"def compute_metric_{i}(values: list[float]) -> float:\n"
            f"    \"\"\"Compute metric {i} over numeric window.\"\"\"\n"
            f"    acc = 0.0\n"
            f"    for idx, val in enumerate(values):\n"
            f"        acc += math.sqrt(abs(val) + {i}) * (idx + 1)\n"
            f"    return round(acc / max(1, len(values)), 6)\n"
            for i in range(25)
        )
        res = self.slicer.slice_file(
            py_src,
            language="python",
            file_path="metrics.py",
            target_symbols=["compute_metric_12"],
            context_lines=20,
        )
        self.assertIn("compute_metric_12", res.matched_symbols)
        self.assertIn("def compute_metric_12", res.sliced_content)
        self.assertIn("File Outline", res.sliced_content)
        self.assertIn("import math", res.sliced_content)
        self.assertGreaterEqual(res.reduction_pct, 50.0)

    def test_rust_and_typescript_brace_slicing(self) -> None:
        rs_src = "use std::collections::HashMap;\n\n" + "\n\n".join(
            f"/// Doc for fn_{i}\npub fn process_batch_{i}(items: &[u64]) -> u64 {{\n"
            f"    let mut sum = {i}u64;\n"
            f"    for x in items {{\n"
            f"        sum = sum.wrapping_add(*x * 3 + 1);\n"
            f"    }}\n"
            f"    sum\n"
            f"}}"
            for i in range(36)
        )
        rs_res = self.slicer.slice_file(
            rs_src,
            file_path="engine.rs",
            target_symbols=["process_batch_18"],
            context_lines=20,
        )
        self.assertEqual(rs_res.language, "rust")
        self.assertIn("process_batch_18", rs_res.matched_symbols)
        self.assertGreaterEqual(rs_res.reduction_pct, 60.0)

        ts_src = "import { EventEmitter } from 'events';\n\n" + "\n\n".join(
            f"export function renderPanel_{i}(rows: string[]): string {{\n"
            f"  const header = 'panel-{i}';\n"
            f"  const body = rows.map((r, idx) => `${{idx}}: ${{r}}`).join('\\n');\n"
            f"  return `${{header}}\\n${{body}}`;\n"
            f"}}"
            for i in range(36)
        )
        ts_res = self.slicer.slice_file(
            ts_src,
            file_path="tui.ts",
            target_symbols=["renderPanel_18"],
            context_lines=20,
        )
        self.assertEqual(ts_res.language, "typescript")
        self.assertIn("renderPanel_18", ts_res.matched_symbols)
        self.assertGreaterEqual(ts_res.reduction_pct, 50.0)

    def test_benchmark_real_axon_files(self) -> None:
        py_file = THIS_DIR / "loopgate_cost_shield.py"
        rs_file = AXON_ROOT / "crates" / "axon-ledger" / "src" / "store.rs"
        targets = [p for p in (py_file, rs_file) if p.is_file()]
        bench = self.slicer.benchmark_files(targets, context_lines=20)
        self.assertEqual(bench["files_benchmarked"], len(targets))
        self.assertGreaterEqual(bench["aggregate_reduction_pct"], 50.0)


class Test83AnthropicBatchExporter(unittest.TestCase):
    def test_export_jsonl_and_exact_50pct_discount(self) -> None:
        exporter = cs2.AnthropicBatchExporter()
        records = [
            {
                "bucket": "t4-format-correction",
                "prompt": "Fix reverse.js with token sk-ant-secretvalue1234567890",
                "chosen": "module.exports = (s) => Array.from(s).reverse().join('');",
                "failed_code": "module.exports = (s) => s.split('').reverse().join('');",
            },
            {
                "id": "eval item / #2",
                "prompt": "Optimize SQLite pragma tuning",
                "chosen": "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;",
                "rejected": "PRAGMA synchronous=OFF;",
            },
            {
                "id": "eval item / #2",  # duplicate ID should be deduplicated
                "prompt": "Second copy",
                "chosen": "ok",
                "rejected": "bad",
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "batch.jsonl"
            items, summary = exporter.export_jsonl(
                records,
                out_path,
                model="claude-sonnet-4-5",
                mode="judge",
                max_tokens=1024,
            )
            self.assertEqual(summary.records_exported, 3)
            self.assertEqual(summary.secrets_redacted, 1)
            self.assertAlmostEqual(summary.discount_pct, 50.0, places=2)
            self.assertAlmostEqual(summary.batch_cost_usd, summary.standard_cost_usd * 0.5, places=6)

            # Verify written JSONL format and custom_id uniqueness/regex
            lines = out_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            ids = set()
            for ln in lines:
                obj = json.loads(ln)
                self.assertIn("custom_id", obj)
                self.assertIn("params", obj)
                self.assertNotIn("sk-ant-secretvalue", ln)
                self.assertRegex(obj["custom_id"], r"^[a-zA-Z0-9_-]{1,64}$")
                ids.add(obj["custom_id"])
            self.assertEqual(len(ids), 3)


class Test84DynamicToolSubsetPruner(unittest.TestCase):
    def _build_40_tools(self) -> list[dict]:
        tools = [
            {"name": name, "description": f"Core tool {name} for workspace files and shell", "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}, "content": {"type": "string", "description": "payload"}}}}
            for name in ("Read", "Edit", "Bash", "Grep", "Glob")
        ]
        domains = [
            ("git_status", "Inspect git repository status, branch, and diff"),
            ("git_commit", "Create a git commit on current branch"),
            ("git_rebase", "Rebase git branch onto main"),
            ("sql_query", "Run read-only postgres SQL query on database table"),
            ("sql_migrate", "Apply database schema migration"),
            ("docker_build", "Build docker container image from Dockerfile"),
            ("k8s_deploy", "Deploy pod manifest to kubernetes cluster"),
            ("web_search", "Search web documentation and URLs"),
            ("browser_open", "Open URL in headless browser"),
            ("gpu_vram_stat", "Check nvidia CUDA GPU VRAM and utilization"),
            ("weightlab_train", "Launch LoRA training on WeightLab GPU"),
            ("cargo_test", "Run rust cargo test and clippy verification"),
        ]
        for idx in range(35):
            base_name, base_desc = domains[idx % len(domains)]
            tname = f"{base_name}_{idx:02d}"
            tools.append(
                {
                    "name": tname,
                    "description": f"{base_desc} (variant {idx}) with detailed schema options for diagnostics",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "description": "target resource identifier"},
                            "options": {"type": "object", "description": "extended execution flags"},
                            "timeout_s": {"type": "integer", "description": "timeout seconds"},
                        },
                        "required": ["target"],
                    },
                }
            )
        return tools

    def test_prunes_40_tools_preserves_canonical_prefix_and_saves_tokens(self) -> None:
        tools = self._build_40_tools()
        self.assertEqual(len(tools), 40)
        pruner = cs2.DynamicToolSubsetPruner(core_tools=["Read", "Edit", "Bash", "Grep", "Glob"])

        r1 = pruner.prune(tools, "Check git diff and commit the rust cargo test fixes", top_k=5)
        self.assertTrue(r1.canonical_order_preserved)
        self.assertEqual(r1.core_names, ["Bash", "Edit", "Glob", "Grep", "Read"])
        self.assertEqual(r1.selected_names[:5], r1.core_names)
        self.assertLessEqual(r1.pruned_tool_count, 10)
        self.assertGreater(r1.savings_pct, 65.0)
        self.assertTrue(any("git" in n or "cargo" in n for n in r1.dynamic_names))

        # Re-ordering input tools must yield identical canonical prefix hash
        r2 = pruner.prune(list(reversed(tools)), "Check git diff and commit the rust cargo test fixes", top_k=5)
        self.assertEqual(r1.selected_names, r2.selected_names)
        self.assertEqual(r1.prefix_hash, r2.prefix_hash)


class Test85CacheControlBreakpointOptimizer(unittest.TestCase):
    def test_enforces_max_4_breakpoints_and_covers_prefix(self) -> None:
        opt = cs2.CacheControlBreakpointOptimizer(min_block_tokens=64)
        payload = {
            "model": "claude-opus-4-5",
            "tools": [
                {"name": f"tool_{i}", "description": "Detailed tool schema " * 25, "cache_control": {"type": "ephemeral"}}
                for i in range(6)
            ],
            "system": "You are a principal Rust and Python systems engineer. " * 40,
            "messages": [
                {"role": "user", "content": "Initial architecture context " * 80},
                {"role": "assistant", "content": "Understood, analyzing modules " * 80},
                {"role": "user", "content": "Inspect store.rs " * 80},
                {"role": "assistant", "content": "Found root cause " * 80},
                {"role": "user", "content": "Now run tests " * 80},
                {"role": "assistant", "content": "Tests passed " * 80},
                {"role": "user", "content": "Latest volatile turn"},
            ],
        }
        report = opt.optimize(payload)
        self.assertLessEqual(report.breakpoints_placed, 4)
        self.assertEqual(report.breakpoints_placed, 4)
        self.assertEqual(opt.count_breakpoints(report.payload), 4)
        self.assertIn("tools[5]", report.locations)
        self.assertIn("system[0]", report.locations)
        self.assertIn("messages[5]", report.locations)
        # Volatile final message must NOT be marked cached
        self.assertNotIn("messages[6]", report.locations)
        self.assertGreater(report.cache_coverage_pct, 90.0)
        self.assertGreater(report.projected_next_turn_savings_pct, 80.0)


class Test86OpusPlanLocalExecuteOrchestrator(unittest.TestCase):
    def test_plan_local_execute_escalate_only_on_persistent_blocker(self) -> None:
        orch = cs2.OpusPlanLocalExecuteOrchestrator("sess-86", max_local_retries=2, escalation_tier="sonnet")
        orch.start_frontier_plan(
            [
                {"step_id": "s1", "description": "Add AST parser"},
                {"step_id": "s2", "description": "Fix borrow checker edge case"},
                {"step_id": "s3", "description": "Add unit tests"},
            ],
            input_tokens=15_000,
            output_tokens=1_200,
        )
        self.assertEqual(orch.state, "EXECUTING_LOCAL")

        # Step 1 succeeds locally on GPU 1
        r1 = orch.record_local_attempt("s1", success=True, worker="gpu1_qwen38")
        self.assertFalse(r1["escalate"])
        self.assertEqual(orch.state, "EXECUTING_LOCAL")

        # Step 2 fails once -> retry locally first (no escalation yet!)
        r2a = orch.record_local_attempt("s2", success=False, worker="gpu1_qwen38", blocker_reason="lifetime error")
        self.assertFalse(r2a["escalate"])
        self.assertEqual(orch.state, "EXECUTING_LOCAL")

        # Step 2 fails second time -> persistent blocker triggers escalation
        r2b = orch.record_local_attempt("s2", success=False, worker="gpu1_qwen38", blocker_reason="persistent lifetime error")
        self.assertTrue(r2b["escalate"])
        self.assertEqual(orch.state, "ESCALATED_FRONTIER")

        # Frontier resolves blocker and returns control to local execution
        esc = orch.resolve_frontier_escalation("s2", resolved=True)
        self.assertEqual(esc["state"], "EXECUTING_LOCAL")

        # Step 3 succeeds locally on GPU 0 Inkling
        r3 = orch.record_local_attempt("s3", success=True, worker="gpu0_inkling_2_mini")
        self.assertFalse(r3["escalate"])
        self.assertEqual(orch.state, "COMPLETED")

        summary = orch.summarize_savings()
        self.assertEqual(summary.steps_completed, 3)
        self.assertEqual(summary.escalations, 1)
        self.assertEqual(summary.local_turns, 4)
        self.assertEqual(summary.frontier_turns, 2)
        self.assertGreater(summary.savings_usd, 0.5)
        self.assertGreater(summary.savings_pct, 55.0)


class Test87LocalPreCompactor(unittest.TestCase):
    def test_proactive_compaction_avoids_180k_cliff_and_preserves_verified_outputs(self) -> None:
        compactor = cs2.LocalPreCompactor(
            cliff_threshold_tokens=180_000,
            trigger_threshold_tokens=150_000,
            preserve_recent_turns=4,
        )
        # Construct realistic bloated history (~165K tokens -> triggers BEFORE 180K cliff)
        big_log = ("cargo compile unit module_alpha warning unused variable\n" * 1050)
        messages = []
        for i in range(16):
            messages.append({"role": "user", "content": f"Step {i}: inspect src/store.rs and run checks."})
            if i == 3:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t3",
                                "content": big_log + "\ntest result: ok. 42 passed; 0 failed; exit=0",
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": big_log + f"\nCompleted step {i}."})

        dec = compactor.should_compact(messages)
        self.assertTrue(dec.should_compact)
        self.assertGreaterEqual(dec.estimated_tokens, 150_000)

        res = compactor.compact(messages)
        self.assertTrue(res.compacted)
        self.assertEqual(res.method, "deterministic_extractive")
        self.assertTrue(res.avoided_cliff)
        self.assertLess(res.compacted_tokens, 180_000)
        self.assertEqual(res.preserved_recent_count, 4)
        self.assertGreaterEqual(res.preserved_verified_outputs, 1)
        self.assertIn("42 passed", res.messages[0]["content"])
        self.assertGreater(res.reduction_pct, 60.0)

        # Custom local Qwen3.8 summarizer hook
        res_qwen = compactor.compact(
            messages,
            local_summarizer=lambda txt: "Concise Qwen3.8 summary of prior steps in src/store.rs.",
        )
        self.assertEqual(res_qwen.method, "qwen38_local")
        self.assertIn("Concise Qwen3.8 summary", res_qwen.messages[0]["content"])


class Test89RepoToolSpendTracker(unittest.TestCase):
    def test_scan_handles_missing_and_partial_files_and_triggers_soft_cap(self) -> None:
        # Missing directory must not crash
        empty_tracker = cs2.RepoToolSpendTracker("/tmp/does-not-exist-turnrefs-dir-xyz")
        empty_rep = empty_tracker.scan()
        self.assertEqual(empty_rep.turns_parsed, 0)
        self.assertEqual(empty_rep.total_usd, 0.0)
        self.assertEqual(empty_rep.soft_cap_policy.recommended_profile, "fusen")

        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "turnrefs-2026-12-02.jsonl"
            records = [
                # High-spend Opus turn in axon via claude-code
                json.dumps(
                    {
                        "session_id": "s-axon-1",
                        "ts": "2026-12-02T14:00:00Z",
                        "route": "anthropic-direct",
                        "input": {"model": "claude-opus-5-5", "harness": "claude_code", "user_agent": "claude-cli/2.1"},
                        "output": {
                            "model": "claude-opus-5-5",
                            "usage": {
                                "input_tokens": 1_000_000,
                                "cache_creation_input_tokens": 200_000,
                                "cache_read_input_tokens": 500_000,
                                "output_tokens": 500_000,
                            },
                            "content": [
                                {"type": "tool_use", "name": "Read", "input": {"file_path": "/home/cklaus/projects/axon/crates/axon-ledger/src/store.rs"}}
                            ],
                        },
                    }
                ),
                # Follow-up turn in same session without path -> inherits repo "axon"
                json.dumps(
                    {
                        "session_id": "s-axon-1",
                        "ts": "2026-12-02T14:01:00Z",
                        "route": "anthropic-direct",
                        "input": {"model": "claude-sonnet-5-5", "harness": "claude_code"},
                        "output": {
                            "model": "claude-sonnet-5-5",
                            "usage": {"input_tokens": 50_000, "output_tokens": 10_000},
                        },
                    }
                ),
                # MiCode turn on cere
                json.dumps(
                    {
                        "session_id": "s-cere-1",
                        "ts": "2026-12-02T14:05:00Z",
                        "route": "anthropic-direct",
                        "input": {"model": "claude-sonnet-5-5", "harness": "micode"},
                        "output": {
                            "model": "claude-sonnet-5-5",
                            "usage": {"input_tokens": 100_000, "output_tokens": 20_000},
                            "content": [{"type": "tool_use", "name": "Bash", "input": {"command": "cd /home/cklaus/projects/aicoding/cere && cargo test"}}],
                        },
                    }
                ),
                # OMP turn on local model ($0)
                json.dumps(
                    {
                        "session_id": "s-omp-1",
                        "ts": "2026-12-02T14:10:00Z",
                        "route": "model-substitute",
                        "upstream_model": "Qwen3.8-Flash-Next",
                        "input": {"harness": "omp", "cwd": "/home/cklaus/projects/axon"},
                        "output": {"usage": {"input_tokens": 10_000, "output_tokens": 1_000}},
                    }
                ),
                # Corrupted/truncated trailing line (must be tolerated gracefully!)
                '{"session_id": "truncated-line", "ts": "2026-12-02T14:',
            ]
            f1.write_text("\n".join(records) + "\n", encoding="utf-8")

            tracker = cs2.RepoToolSpendTracker(td, daily_soft_cap_usd=50.0, daily_hard_cap_usd=150.0)
            rep = tracker.scan()
            self.assertEqual(rep.turns_parsed, 4)
            self.assertEqual(rep.malformed_lines, 1)
            self.assertIn("axon", rep.by_repo)
            self.assertIn("cere", rep.by_repo)
            self.assertIn("claude-code", rep.by_tool)
            self.assertIn("micode", rep.by_tool)
            self.assertIn("omp", rep.by_tool)
            self.assertEqual(rep.by_tool["omp"]["usd"], 0.0)
            self.assertEqual(rep.local_turns, 1)
            self.assertEqual(rep.frontier_turns, 3)
            # Total spend ~$57.90 -> triggers soft cap downshift (fusen -> fusen-fast)
            self.assertTrue(rep.soft_cap_policy.triggered)
            self.assertEqual(rep.soft_cap_policy.severity, "soft_cap_downshift")
            self.assertEqual(rep.soft_cap_policy.recommended_profile, "fusen-fast")
            self.assertEqual(rep.soft_cap_policy.top_repo_driver, "axon")
            self.assertEqual(rep.soft_cap_policy.top_tool_driver, "claude-code")


if __name__ == "__main__":
    unittest.main()
