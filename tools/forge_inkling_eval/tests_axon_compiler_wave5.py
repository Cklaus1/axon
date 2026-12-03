"""Tests for Wave 5 Pillar F compiler tooling (#483-#490)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import axon_compiler_wave5 as w5  # noqa: E402

SRC = "use std::io\npub fn add(a: i64) -> i64 { a }\nfn helper() {}\nstruct P {}\nenum E {}\n"


class TestModuleSummaryCache(unittest.TestCase):  # #483
    def test_summary_lists_interface(self) -> None:
        s = w5.summarize_module(SRC)
        self.assertEqual(s["fns"], ["add", "helper"])
        self.assertEqual(s["types"], ["E", "P"])
        self.assertEqual(s["imports"], ["std::io"])

    def test_miss_then_hit_and_edit_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            c = w5.ModuleSummaryCache(Path(d), "v1")
            _, hit = c.get_or_compute(SRC)
            self.assertFalse(hit)
            summary, hit = c.get_or_compute(SRC)
            self.assertTrue(hit)
            self.assertEqual(summary["fns"], ["add", "helper"])
            _, hit = c.get_or_compute(SRC + "fn extra() {}\n")
            self.assertFalse(hit)
            self.assertEqual((c.stats.hits, c.stats.misses, c.stats.stores), (1, 2, 2))
            self.assertAlmostEqual(c.stats.hit_rate, 1 / 3)

    def test_compiler_version_is_part_of_the_key(self) -> None:
        self.assertNotEqual(w5.content_key(SRC, "v1"), w5.content_key(SRC, "v2"))
        with tempfile.TemporaryDirectory() as d:
            w5.ModuleSummaryCache(Path(d), "v1").get_or_compute(SRC)
            _, hit = w5.ModuleSummaryCache(Path(d), "v2").get_or_compute(SRC)
            self.assertFalse(hit)

    def test_corrupt_entry_is_a_miss_and_is_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            c = w5.ModuleSummaryCache(Path(d), "v1")
            path = c.put(SRC, w5.summarize_module(SRC))
            path.write_text("{not json", encoding="utf-8")
            _, hit = c.get_or_compute(SRC)
            self.assertFalse(hit)
            _, hit = c.get_or_compute(SRC)
            self.assertTrue(hit)


class TestTargetMachineReuse(unittest.TestCase):  # #484
    def test_parse_time_passes_sums_repeats(self) -> None:
        text = "time: parse 1.500\ntime: backend 4.000\ntime: backend 6.000\ntime: total 12.000\n"
        self.assertEqual(
            w5.parse_time_passes(text),
            {"parse": 1.5, "backend": 10.0, "total": 12.0},
        )

    def test_estimate_keeps_first_construction(self) -> None:
        p = w5.TargetMachineReuseProfiler()
        for ms in (10.0, 4.0, 6.0):
            p.record(ms)
        e = p.estimate(total_build_ms=100.0)
        self.assertEqual((e.machines_created, e.reusable), (3, 2))
        self.assertAlmostEqual(e.saved_ms, 10.0)
        self.assertAlmostEqual(e.saved_pct_of_build, 10.0)
        self.assertAlmostEqual(e.mean_create_ms, 20.0 / 3)

    def test_empty_and_invalid(self) -> None:
        p = w5.TargetMachineReuseProfiler()
        self.assertEqual(p.estimate(50.0).saved_ms, 0.0)
        with self.assertRaises(ValueError):
            p.record(-1.0)

    def test_counts_call_sites_in_this_repo(self) -> None:
        root = HERE.parents[1] / "crates" / "axon-core" / "src" / "codegen"
        if not root.is_dir():
            self.skipTest("codegen sources not present")
        sites = w5.count_target_machine_sites(root)
        self.assertTrue(any(k.endswith("link.rs") for k in sites))


HOISTED = """define i64 @f(i64 %n, i64 %len) {
entry:
  %ok = icmp ult i64 %n, %len
  br i1 %ok, label %loop, label %oob
oob:
  call void @__axon_bounds_panic(i64 %n, i64 %len)
  unreachable
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = add i64 %i, 1
  %c = icmp ult i64 %next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 0
}
"""

UNHOISTED = """define i64 @g(i64 %n, i64 %len) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %ok = icmp ult i64 %i, %len
  br i1 %ok, label %latch, label %oob
oob:
  call void @__axon_bounds_panic(i64 %i, i64 %len)
  unreachable
latch:
  %next = add i64 %i, 1
  %c = icmp ult i64 %next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i64 0
}
"""


class TestBoundsHoist(unittest.TestCase):  # #485
    def test_guard_before_loop_is_hoisted(self) -> None:
        r = w5.check_bounds_hoist(HOISTED)
        self.assertTrue(r["ok"])
        self.assertEqual((r["guards_total"], r["guards_in_loops"]), (1, 0))
        self.assertEqual(r["functions"][0]["loops"], 1)
        self.assertTrue(r["functions"][0]["hoisted"])

    def test_guard_inside_loop_is_flagged(self) -> None:
        r = w5.check_bounds_hoist(UNHOISTED)
        self.assertFalse(r["ok"])
        self.assertEqual(r["guards_in_loops"], 1)
        self.assertFalse(r["functions"][0]["hoisted"])

    def test_budget_and_multiple_functions(self) -> None:
        both = HOISTED + "\n" + UNHOISTED
        r = w5.check_bounds_hoist(both)
        self.assertEqual([f["name"] for f in r["functions"]], ["f", "g"])
        self.assertEqual(r["guards_total"], 2)
        self.assertTrue(w5.check_bounds_hoist(both, max_in_loop=1)["ok"])

    def test_no_guards_is_ok(self) -> None:
        r = w5.check_bounds_hoist("define void @h() {\nentry:\n  ret void\n}\n")
        self.assertTrue(r["ok"])
        self.assertEqual(r["guards_total"], 0)


class TestPgoOrchestrator(unittest.TestCase):  # #487
    def _runner(self, fail_at=None):
        calls = []

        def run(argv, env):
            calls.append((list(argv), dict(env)))
            if fail_at and fail_at in argv[0]:
                return 1, "boom"
            return 0, ""

        return run, calls

    def test_plan_order_and_env(self) -> None:
        o = w5.PgoOrchestrator("axon", "p.ax", Path("/w"))
        plan = o.plan()
        self.assertEqual(
            [s for s, _, _ in plan],
            ["build-baseline", "build-gen", "train", "merge", "build-use"],
        )
        envs = {s: e for s, _, e in plan}
        self.assertIn("AXON_PGO_GEN", envs["build-gen"])
        self.assertIn("AXON_PGO_USE", envs["build-use"])
        self.assertNotIn("AXON_PGO_GEN", envs["build-use"])
        self.assertEqual(plan[3][1][:2], ["llvm-profdata", "merge"])

    def test_run_measures_speedup(self) -> None:
        run, calls = self._runner()
        # Pre-run stages don't touch the timer; only the 6 timed runs do.
        ticks = iter(
            [0.0, 0.100, 1.0, 1.100, 2.0, 2.100]  # baseline: 100ms x3
            + [3.0, 3.050, 4.0, 4.050, 5.0, 5.050]  # pgo: 50ms x3
        )
        with tempfile.TemporaryDirectory() as d:
            o = w5.PgoOrchestrator("axon", "p.ax", Path(d), runner=run, timer=lambda: next(ticks))
            r = o.run(repeats=3)
        self.assertTrue(r.ok)
        self.assertEqual(r.stage, "done")
        self.assertAlmostEqual(r.speedup, 2.0, places=3)
        self.assertEqual(len(r.commands), 5)

    def test_failure_stops_at_stage(self) -> None:
        run, calls = self._runner(fail_at="llvm-profdata")
        with tempfile.TemporaryDirectory() as d:
            r = w5.PgoOrchestrator("axon", "p.ax", Path(d), runner=run).run()
        self.assertFalse(r.ok)
        self.assertEqual(r.stage, "merge")
        self.assertEqual(len(calls), 4)  # build-use never ran


class TestArenaAst(unittest.TestCase):  # #488
    def test_arena_and_objects_agree(self) -> None:
        for depth in (0, 1, 2, 5, 9):
            ast, root = w5.build_arena(depth)
            self.assertEqual(w5.eval_arena(ast, root), w5.eval_objects(w5.build_objects(depth)), depth)
            self.assertEqual(len(ast), 2 ** (depth + 1) - 1)

    def test_bench_reports_agreement_and_shape(self) -> None:
        r = w5.bench_arena_ast(depth=8, repeats=1)
        self.assertTrue(r["agree"])
        self.assertEqual(r["nodes"], 511)
        self.assertGreater(r["arena_ms"], 0)
        self.assertGreater(r["objects_ms"], 0)


BASE = {"fib": {"compile_ms": 100.0, "run_ms": 50.0}, "sort": {"compile_ms": 80.0, "run_ms": 20.0}}


class TestCompilebenchGate(unittest.TestCase):  # #490
    def test_within_threshold_passes(self) -> None:
        cand = {"fib": {"compile_ms": 103.0, "run_ms": 48.0}, "sort": {"compile_ms": 80.0, "run_ms": 20.5}}
        r = w5.compilebench_gate(BASE, cand)
        self.assertTrue(r["ok"], r["regressions"])
        self.assertEqual(len(r["rows"]), 4)

    def test_regression_fails_with_row(self) -> None:
        cand = {"fib": {"compile_ms": 130.0, "run_ms": 50.0}, "sort": BASE["sort"]}
        r = w5.compilebench_gate(BASE, cand)
        self.assertFalse(r["ok"])
        self.assertEqual(
            [(x["bench"], x["metric"]) for x in r["regressions"]], [("fib", "compile_ms")]
        )
        self.assertAlmostEqual(r["regressions"][0]["delta_pct"], 30.0)

    def test_noise_floor_ignores_tiny_absolute_changes(self) -> None:
        base = {"tiny": {"compile_ms": 0.2}}
        cand = {"tiny": {"compile_ms": 0.6}}  # +200% but only 0.4ms
        self.assertTrue(w5.compilebench_gate(base, cand)["ok"])

    def test_dropped_benchmark_fails(self) -> None:
        r = w5.compilebench_gate(BASE, {"fib": BASE["fib"]})
        self.assertFalse(r["ok"])
        self.assertEqual(r["missing"], ["sort"])

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            b, ok, bad = (Path(d) / n for n in ("b.json", "ok.json", "bad.json"))
            b.write_text(json.dumps(BASE))
            ok.write_text(json.dumps(BASE))
            bad.write_text(json.dumps({"fib": {"compile_ms": 500.0, "run_ms": 50.0}, "sort": BASE["sort"]}))
            self.assertEqual(w5.main(["gate", str(b), str(ok)]), 0)
            self.assertEqual(w5.main(["gate", str(b), str(bad)]), 1)


if __name__ == "__main__":
    unittest.main()
