#!/usr/bin/env python3
"""Offline tests: standalone axon-check module selection, hourly economics metrics, editswap promotion
gate + auto-rollback, and local distillation / synthetic compiler-fix generation."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ecosystem_autoresearch as ear  # noqa: E402
import hourly_metrics_sweep as hms  # noqa: E402
import local_distill_and_synth as lds  # noqa: E402
import loopgate_rsi_runner as rsi  # noqa: E402

NOW = dt.datetime(2026, 5, 1, 12, 30, tzinfo=dt.timezone.utc)
SYSTEMD = HERE / "systemd"
GOOD_PY = "def add(a, b):\n    return a + b\n"


def _utc(h: int, m: int = 0) -> dt.datetime:
    return dt.datetime(2026, 5, 1, h, m, tzinfo=dt.timezone.utc)


class StandaloneAxonModules(unittest.TestCase):
    def test_skips_use_imports_and_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.ax").write_text("fn main() {}\n", encoding="utf-8")
            (d / "b.ax").write_text("use foo::bar\nfn main() {}\n", encoding="utf-8")
            (d / "contained_violation.ax").write_text("fn main() {}\n", encoding="utf-8")
            (d / "c.ax").write_text("  use x\n", encoding="utf-8")
            (d / "d.ax").write_text("// use in a comment is fine\nfn main() {}\n", encoding="utf-8")
            names = [p.name for p in ear.select_standalone_axon_modules(d)]
            self.assertEqual(names, ["a.ax", "d.ax"])

    def test_limit_is_twenty_five(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for i in range(30):
                (Path(td) / f"m{i:02}.ax").write_text("fn main() {}\n", encoding="utf-8")
            self.assertEqual(len(ear.select_standalone_axon_modules(Path(td))), 25)

    def test_bin_preference_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, cb = Path(td) / "r", Path(td) / "cb"
            dbg = root / "target" / "debug" / "axon"
            dbg.parent.mkdir(parents=True)
            dbg.write_text("", encoding="utf-8")
            self.assertEqual(ear.resolve_axon_bin(root, cb), dbg)
            rel = root / "target" / "release" / "axon"
            rel.parent.mkdir(parents=True)
            rel.write_text("", encoding="utf-8")
            self.assertEqual(ear.resolve_axon_bin(root, cb), rel)
            tc = cb / ".toolchains" / "axon-target" / "release" / "axon"
            tc.parent.mkdir(parents=True)
            tc.write_text("", encoding="utf-8")
            self.assertEqual(ear.resolve_axon_bin(root, cb), tc)
            self.assertIsNone(ear.resolve_axon_bin(Path(td) / "none", None))

    def test_cycle_no_false_revert_with_multifile_example(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root = tmp / "axon"
            (root / "target" / "debug").mkdir(parents=True)
            (root / "target" / "debug" / "axon").write_text("", encoding="utf-8")
            asi = root / "examples" / "asi"
            asi.mkdir(parents=True)
            (asi / "a_multi.ax").write_text("use other\nfn main() {}\n", encoding="utf-8")
            for i in range(10):
                (asi / f"m{i}.ax").write_text("fn main() {}\n", encoding="utf-8")

            def cmd(c: list[str], **_: Any) -> dict[str, Any]:
                return {"returncode": 2 if "a_multi" in c[2] else 0, "elapsed_ms": 1.0}

            res = ear.run("axon", out_dir=tmp / "t", now=_utc(1, 20), compilebench_dir=tmp / "none", axon_root=root, cmd_fn=cmd)
            chk = res["axon"]["performance"]["check"]
            self.assertEqual((chk["modules"], chk["passed"]), (10, 10))
            self.assertNotIn("axon_check_failures=1", res["axon"]["issues"])

    def test_live_repo_twenty_five_of_twenty_five(self) -> None:
        axon = ear.resolve_axon_bin(lds.REPO_ROOT, None) or lds.resolve_axon_bin()
        if axon is None:
            self.skipTest("no axon binary available")
        mods = ear.select_standalone_axon_modules(lds.REPO_ROOT / "examples" / "asi")
        self.assertEqual(len(mods), 25)
        for m in mods:
            r = lds.default_run_cmd([str(axon), "check", str(m)])
            self.assertEqual(r["returncode"], 0, f"{m.name}: {r['stderr'][:200]}")


class HourlyEconomics(unittest.TestCase):
    def _rows(self, **kw: Any) -> list[dict[str, Any]]:
        b = hms.aggregate(NOW, window_h=24, **kw)
        return hms.finalize(b)

    def test_new_metrics_computed(self) -> None:
        ts = "2026-05-01T12:10:00Z"
        turns = [
            {"ts": ts, "route": "local", "ttft_ms": 100, "output": {"usage": {"output_tokens": 4000}}},
            {"ts": ts, "route": "local", "ttft_ms": 300, "output": {"usage": {"output_tokens": 2000}}},
            {"ts": ts, "route": "cloud", "ttft_ms": 9000},
        ]
        rsi_rows = [{
            "ts": ts, "resources": {"est_gpu_joules": 7200000.0},
            "data_funnel": {"hard_outcome_verified_passes": 4},
            "coding_quality_delta": {"delta_pass_at_1": 0.05},
            "health_kpis": {"turns_to_first_edit": {"p50": 3}, "pct_sessions_zero_edits_gt_15_turns": 12.5},
        }]
        row = self._rows(turns=turns, rsi_rows=rsi_rows)[0]
        self.assertEqual(row["ttft_local_p50_ms"], 200.0)  # median of 100,300 (cloud excluded)
        self.assertEqual(row["turns_to_first_edit_p50"], 3.0)
        self.assertEqual(row["zero_edit_spin_pct"], 12.5)
        self.assertEqual(row["kj_per_verified_pass"], 1800.0)  # 7200 kJ / 4
        self.assertEqual(row["ktok_per_merged_pr"], 1.5)  # 6 ktok / 4 verified fallback
        self.assertEqual(row["delta_pass_at_1_per_gpu_kwh"], 0.025)  # 0.05 / 2 kWh

    def test_merged_pr_denominator_and_zero_pass_guard(self) -> None:
        ts = "2026-05-01T12:10:00Z"
        turns = [{"ts": ts, "route": "local", "output": {"usage": {"output_tokens": 6000}}}]
        rsi_rows = [{"ts": ts, "resources": {"est_gpu_joules": 5000.0}, "data_funnel": {}}]
        row = self._rows(turns=turns, rsi_rows=rsi_rows, merged_pr_times=[ts, ts, ts])[0]
        self.assertEqual(row["ktok_per_merged_pr"], 2.0)
        self.assertEqual(row["kj_per_verified_pass"], 5.0)  # max(1, 0) guard

    def test_absent_data_is_none(self) -> None:
        row = self._rows(turns=[{"ts": "2026-05-01T12:10:00Z", "route": "local"}])[0]
        for k in ("ttft_local_p50_ms", "turns_to_first_edit_p50", "zero_edit_spin_pct", "kj_per_verified_pass",
                  "ktok_per_merged_pr", "delta_pass_at_1_per_gpu_kwh"):
            self.assertIsNone(row[k], k)

    def test_markdown_renders_section(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tele = Path(td) / "tele"
            tele.mkdir()
            (tele / "rsi_cycle_ledger.jsonl").write_text(json.dumps({
                "ts": "2026-05-01T12:05:00Z", "resources": {"est_gpu_joules": 2000.0},
                "data_funnel": {"hard_outcome_verified_passes": 2}}) + "\n", encoding="utf-8")
            rec = hms.run_sweep(tele, None, now=NOW, out_dir=Path(td) / "out")
            md = (Path(td) / "out" / "HOURLY_METRICS_SWEEP.md").read_text(encoding="utf-8")
            self.assertIn("## Economics, Latency & Spin", md)
            self.assertIn("kJ / verified pass", md)
            self.assertEqual(rec["hours"][0]["kj_per_verified_pass"], 1.0)
            self.assertIn("1.000", md)

    def test_merged_pr_git_failsoft(self) -> None:
        self.assertEqual(hms.count_merged_pr_times(Path("/nonexistent-repo-xyz"), NOW, NOW), [])


class PromotionGate(unittest.TestCase):
    B = {"pass_at_1": 0.50, "tok_per_pass": 1000.0, "shadow_agreement": 0.90}

    def test_promote_on_improvement(self) -> None:
        r = rsi.evaluate_editswap_promotion_gate(self.B, {"pass_at_1": 0.6, "tok_per_pass": 1050.0, "shadow_agreement": 0.92}, 0)
        self.assertTrue(r["promote"])
        self.assertEqual(r["reasons"], [])
        self.assertEqual(r["delta_pass_at_1"], 0.1)
        self.assertEqual(r["delta_tok_per_pass"], 50.0)
        self.assertEqual(r["delta_shadow_agreement"], 0.02)

    def test_wrong_acc_hard_fail(self) -> None:
        r = rsi.evaluate_editswap_promotion_gate(self.B, dict(self.B), 1)
        self.assertFalse(r["promote"])
        self.assertTrue(any("wrong_acc" in x for x in r["reasons"]))

    def test_pass_regression(self) -> None:
        r = rsi.evaluate_editswap_promotion_gate(self.B, {**self.B, "pass_at_1": 0.49}, 0)
        self.assertFalse(r["promote"])
        self.assertTrue(any("pass_at_1" in x for x in r["reasons"]))

    def test_min_pass_delta_enforced(self) -> None:
        after = {**self.B, "pass_at_1": 0.52}
        self.assertTrue(rsi.evaluate_editswap_promotion_gate(self.B, after, 0, min_pass_delta=0.01)["promote"])
        self.assertFalse(rsi.evaluate_editswap_promotion_gate(self.B, after, 0, min_pass_delta=0.05)["promote"])

    def test_shadow_regression_and_min_delta(self) -> None:
        after = {**self.B, "shadow_agreement": 0.85}
        self.assertFalse(rsi.evaluate_editswap_promotion_gate(self.B, after, 0)["promote"])
        eq = dict(self.B)
        self.assertTrue(rsi.evaluate_editswap_promotion_gate(self.B, eq, 0)["promote"])
        self.assertFalse(rsi.evaluate_editswap_promotion_gate(self.B, eq, 0, min_shadow_delta=0.01)["promote"])

    def test_token_bloat_boundary(self) -> None:
        self.assertTrue(rsi.evaluate_editswap_promotion_gate(self.B, {**self.B, "tok_per_pass": 1150.0}, 0)["promote"])
        r = rsi.evaluate_editswap_promotion_gate(self.B, {**self.B, "tok_per_pass": 1151.0}, 0)
        self.assertFalse(r["promote"])
        self.assertTrue(any("tok_per_pass" in x for x in r["reasons"]))

    def test_missing_metrics_not_judged(self) -> None:
        r = rsi.evaluate_editswap_promotion_gate({}, {"pass_at_1": 0.1}, 0)
        self.assertTrue(r["promote"])
        self.assertIsNone(r["delta_pass_at_1"])
        self.assertTrue(rsi.evaluate_editswap_promotion_gate(None, None, 0)["promote"])

    def test_multiple_reasons(self) -> None:
        r = rsi.evaluate_editswap_promotion_gate(self.B, {"pass_at_1": 0.1, "tok_per_pass": 5000.0, "shadow_agreement": 0.1}, 2)
        self.assertEqual(len(r["reasons"]), 4)


class LiveRollback(unittest.TestCase):
    def test_no_regression(self) -> None:
        calls: list[Any] = []
        r = rsi.check_live_post_promotion_regression(
            {"tool_error_pct": 5.0, "shadow_agreement": 0.9}, {"tool_error_pct": 6.9, "shadow_agreement": 0.88},
            operator_token="t", post_fn=lambda *a: calls.append(a) or 200)
        self.assertFalse(r["rollback_needed"])
        self.assertEqual(calls, [])

    def test_tool_error_jump_posts_rollback(self) -> None:
        calls: list[Any] = []

        def post(url: str, headers: dict[str, str], body: dict[str, Any]) -> int:
            calls.append((url, headers))
            return 200

        r = rsi.check_live_post_promotion_regression(
            {"tool_error_pct": 5.0}, {"tool_error_pct": 7.5}, operator_token="tok", post_fn=post)
        self.assertTrue(r["rollback_needed"])
        self.assertEqual(r["tool_error_delta_pp"], 2.5)
        self.assertTrue(r["rollback_ok"])
        self.assertEqual(calls[0][0], "http://127.0.0.1:18485/v1/cere/edits/forge-rsi-active/off")
        self.assertEqual(calls[0][1]["Authorization"], "Bearer tok")

    def test_shadow_drop_triggers(self) -> None:
        r = rsi.check_live_post_promotion_regression({"shadow_agreement": 0.90}, {"shadow_agreement": 0.85}, edit_name="e1")
        self.assertTrue(r["rollback_needed"])
        self.assertFalse(r["rollback_attempted"])  # no token -> no POST
        self.assertEqual(r["shadow_agreement_delta"], -0.05)

    def test_dry_run_and_failure(self) -> None:
        calls: list[Any] = []
        r = rsi.check_live_post_promotion_regression(
            {"tool_error_pct": 1.0}, {"tool_error_pct": 9.0}, operator_token="t", dry_run=True, post_fn=lambda *a: calls.append(a))
        self.assertTrue(r["rollback_needed"])
        self.assertEqual(calls, [])

        def boom(*a: Any) -> int:
            raise OSError("refused")

        r = rsi.check_live_post_promotion_regression(
            {"tool_error_pct": 1.0}, {"tool_error_pct": 9.0}, operator_token="t", post_fn=boom, front_url="http://x:1/")
        self.assertTrue(r["rollback_attempted"])
        self.assertFalse(r["rollback_ok"])
        self.assertIn("refused", r["rollback_error"])

    def test_missing_kpis_safe(self) -> None:
        self.assertFalse(rsi.check_live_post_promotion_regression(None, None)["rollback_needed"])


class RsiReportKpis(unittest.TestCase):
    def test_report_surfaces_new_kpis(self) -> None:
        rec = {
            "ts": "2026-05-01T12:00:00Z", "cycle_id": "c1", "mode": "fast", "status": "ok",
            "resources": {"est_gpu_joules": 8000.0}, "data_funnel": {"hard_outcome_verified_passes": 4},
            "health_kpis": {"total_turns": 10, "ttft_by_route": {"local": {"p50_ms": 210}, "cloud": 1900},
                            "turns_to_first_edit": 4, "pct_sessions_zero_edits_gt_15_turns": 8.0},
        }
        md = rsi.generate_markdown_report([rec], rsi.default_state(), now_utc=NOW)
        self.assertIn("TTFT by route", md)
        self.assertIn("local=210ms", md)
        self.assertIn("cloud=1900ms", md)
        self.assertIn("2.000 kJ", md)
        self.assertIn("8.0%", md)

    def test_report_omits_when_absent(self) -> None:
        rec = {"ts": "2026-05-01T12:00:00Z", "health_kpis": {"total_turns": 3}}
        md = rsi.generate_markdown_report([rec], rsi.default_state(), now_utc=NOW)
        self.assertNotIn("TTFT by route", md)
        self.assertEqual(rsi.compute_kj_per_verified_pass({}), None)


class SynthAndDistill(unittest.TestCase):
    def test_blackout_window(self) -> None:
        self.assertFalse(lds.in_blackout(_utc(6, 59)))
        self.assertTrue(lds.in_blackout(_utc(7, 0)))
        self.assertTrue(lds.in_blackout(_utc(9, 59)))
        self.assertFalse(lds.in_blackout(_utc(10, 0)))

    def test_mutations_deterministic_and_break_py(self) -> None:
        for name, fn in lds.MUTATIONS:
            a, b = fn("py", GOOD_PY), fn("py", GOOD_PY)
            self.assertEqual(a, b, name)
        broken, line = lds._mut_missing_colon("py", GOOD_PY)
        self.assertEqual(line, 1)
        self.assertEqual(lds.check_source("py", broken, axon_bin=None)["returncode"], 1)
        self.assertEqual(lds.check_source("py", GOOD_PY, axon_bin=None)["returncode"], 0)

    def test_py_synth_records_verified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.py"
            p.write_text(GOOD_PY, encoding="utf-8")
            (Path(td) / "bad.py").write_text("def x(:\n", encoding="utf-8")  # original fails -> skipped
            (Path(td) / "imp.py").write_text("import os\n" + GOOD_PY, encoding="utf-8")  # not standalone
            srcs = lds.discover_sources([Path(td)])
            self.assertEqual([s.name for s in srcs], ["bad.py", "good.py"])
            recs = lds.generate_synth_records(srcs, max_pairs=10, axon_bin=None)
            self.assertGreaterEqual(len(recs), 1)
            r = recs[0]
            self.assertEqual(r["schema"], "forge.local_distill/1")
            self.assertEqual(r["source"], "synth_compiler_fix")
            self.assertTrue(r["verified"])
            self.assertFalse(r["wrong_accepted"])
            self.assertEqual(r["split"], "train")
            self.assertEqual(r["verified_fix"], GOOD_PY)
            self.assertNotEqual(r["rejected"], GOOD_PY)
            self.assertIn("SyntaxError", r["diagnostic"])
            self.assertIn(r["diagnostic"], r["prompt"])
            self.assertTrue(r["task_id"].startswith("synth-"))

    def test_mutant_that_still_passes_is_dropped(self) -> None:
        def cmd(c: list[str], **_: Any) -> dict[str, Any]:
            return {"returncode": 0, "stdout": "", "stderr": ""}
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "g.py").write_text(GOOD_PY, encoding="utf-8")
            self.assertEqual(lds.generate_synth_records(lds.discover_sources([Path(td)]), max_pairs=5, axon_bin=None, cmd_fn=cmd), [])

    def test_max_pairs_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "g.py").write_text(GOOD_PY, encoding="utf-8")
            srcs = lds.discover_sources([Path(td)])
            seen: set[str] = set()
            first = lds.generate_synth_records(srcs, max_pairs=1, axon_bin=None, seen=seen)
            self.assertEqual(len(first), 1)
            again = lds.generate_synth_records(srcs, max_pairs=5, axon_bin=None, seen=seen)
            self.assertTrue(all(r["task_id"] != first[0]["task_id"] for r in again))

    def test_live_ax_synth_with_real_checker(self) -> None:
        axon = lds.resolve_axon_bin()
        if axon is None:
            self.skipTest("no axon binary")
        srcs = lds.discover_sources([lds.REPO_ROOT / "examples" / "asi"])[:6]
        recs = lds.generate_synth_records(srcs, max_pairs=3, axon_bin=axon, root=lds.REPO_ROOT)
        self.assertGreaterEqual(len(recs), 1)
        for r in recs:
            self.assertEqual(r["lang"], "ax")
            self.assertTrue(r["diagnostic"])
            self.assertTrue(lds.make_verifier(axon)("ax", r["verified_fix"]))
            self.assertFalse(lds.make_verifier(axon)("ax", r["rejected"]))

    def test_extract_code(self) -> None:
        self.assertEqual(lds.extract_code("hi\n```python\nx = 1\n```\nbye"), "x = 1\n")
        self.assertEqual(lds.extract_code("x = 2"), "x = 2\n")
        self.assertEqual(lds.extract_code(""), "")

    def _task(self) -> dict[str, Any]:
        return {"task_id": "synth-abc", "prompt": "fix it", "lang": "py", "diagnostic": "SyntaxError"}

    def test_distill_pair_when_teacher_passes_student_fails(self) -> None:
        def http(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
            txt = "```python\n" + (GOOD_PY if ":18307" in url else "def add(:\n") + "```"
            return {"choices": [{"message": {"content": txt}}]}
        pairs = lds.distill_pairs([self._task()], http_fn=http, verifier=lds.make_verifier(None), max_pairs=5)
        self.assertEqual(len(pairs), 1)
        p = pairs[0]
        self.assertEqual(p["source"], "local_distill_gpu1_to_gpu0")
        self.assertTrue(p["verified"])
        self.assertFalse(p["wrong_accepted"])
        self.assertEqual(p["verified_fix"], GOOD_PY)
        self.assertEqual(p["rejected"], "def add(:\n")
        self.assertEqual((p["teacher"], p["student"]), ("Qwen3.8-Flash-Next", "Inkling-2-Mini"))
        self.assertEqual(p["task_id"], "distill-abc")

    def test_distill_no_pair_cases(self) -> None:
        def mk(teacher: str, student: str):
            def http(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
                return {"choices": [{"message": {"content": teacher if ":18307" in url else student}}]}
            return http
        v = lds.make_verifier(None)
        both_ok = mk(GOOD_PY, "def add(a, b):\n    return b + a\n")
        self.assertEqual(lds.distill_pairs([self._task()], http_fn=both_ok, verifier=v, max_pairs=5), [])
        teacher_bad = mk("def x(:\n", "def y(:\n")
        self.assertEqual(lds.distill_pairs([self._task()], http_fn=teacher_bad, verifier=v, max_pairs=5), [])

        def dead(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
            raise OSError("down")
        self.assertEqual(lds.distill_pairs([self._task()], http_fn=dead, verifier=v, max_pairs=5), [])

    def test_run_distill_blackout_makes_no_http(self) -> None:
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "src").mkdir()
            (Path(td) / "src" / "g.py").write_text(GOOD_PY, encoding="utf-8")
            res = lds.run(mode="distill", max_pairs=3, out=Path(td) / "o.jsonl", now=_utc(8, 0),
                          src_dirs=[Path(td) / "src"], http_fn=lambda *a: calls.append(a[0]) or {})
            self.assertEqual(calls, [])
            self.assertIn("distill_blackout_07:00Z-10:00Z", res["skipped"])
            self.assertFalse((Path(td) / "o.jsonl").exists())

    def test_run_synth_writes_jsonl_and_dedups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "g.py").write_text(GOOD_PY, encoding="utf-8")
            out = Path(td) / "o.jsonl"
            r1 = lds.run(mode="synth", max_pairs=5, out=out, now=_utc(8, 0), src_dirs=[src])  # synth ok in blackout
            self.assertGreaterEqual(r1["written"], 1)
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), r1["written"])
            self.assertTrue(all(x["verified"] and not x["wrong_accepted"] for x in rows))
            r2 = lds.run(mode="synth", max_pairs=5, out=out, now=_utc(8, 0), src_dirs=[src])
            self.assertEqual(r2["written"], 0)
            dry = lds.run(mode="synth", max_pairs=5, out=Path(td) / "d.jsonl", src_dirs=[src], dry_run=True)
            self.assertFalse((Path(td) / "d.jsonl").exists())
            self.assertEqual(dry["written"], 0)

    def test_run_all_distills_outside_blackout(self) -> None:
        def http(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
            txt = GOOD_PY if ":18307" in url else "def add(:\n"
            return {"choices": [{"message": {"content": txt}}]}
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "g.py").write_text(GOOD_PY, encoding="utf-8")
            out = Path(td) / "o.jsonl"
            res = lds.run(mode="all", max_pairs=2, out=out, now=_utc(12, 0), src_dirs=[src], http_fn=http)
            self.assertGreaterEqual(res["synth"], 1)
            self.assertGreaterEqual(res["distill"], 1)
            sources = {json.loads(x)["source"] for x in out.read_text(encoding="utf-8").splitlines()}
            self.assertEqual(sources, {"synth_compiler_fix", "local_distill_gpu1_to_gpu0"})

    def test_run_all_backfills_distill_after_synth_exhausted_and_reports_reason(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "src"
            src.mkdir()
            (src / "g.py").write_text(GOOD_PY, encoding="utf-8")
            out = tmp / "o.jsonl"
            # Exhaust synth first
            r1 = lds.run(mode="synth", max_pairs=10, out=out, now=_utc(12, 0), src_dirs=[src])
            self.assertGreaterEqual(r1["written"], 1)

            # Now run mode=all: synth=0, but distill MUST backfill from persisted synth-* tasks!
            def http(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
                txt = GOOD_PY if ":18307" in url else "def add(:\n"
                return {"choices": [{"message": {"content": txt}}]}

            r2 = lds.run(mode="all", max_pairs=2, out=out, now=_utc(12, 0), src_dirs=[src], http_fn=http)
            self.assertEqual(r2["synth"], 0)
            self.assertGreaterEqual(r2["distill"], 1)
            self.assertGreaterEqual(r2["written"], 1)
            self.assertIsNone(r2["reason"])

            # Student auth error must surface diagnostic reason instead of silent written=0
            out2 = tmp / "err.jsonl"

            def err_http(url: str, payload: dict[str, Any], t: float) -> dict[str, Any]:
                if ":18485" in url:
                    raise RuntimeError("HTTP Error 401: Unauthorized")
                return {"choices": [{"message": {"content": GOOD_PY}}]}

            r3 = lds.run(mode="distill", max_pairs=1, out=out2, now=_utc(12, 0), src_dirs=[src], http_fn=err_http)
            self.assertEqual(r3["written"], 0)
            self.assertIn("student_endpoint_error", str(r3.get("reason") or ""))


class SystemdUnits(unittest.TestCase):
    def test_timer(self) -> None:
        t = (SYSTEMD / "axon-local-distill.timer").read_text(encoding="utf-8")
        self.assertIn("OnCalendar=*-*-* *:50:00 UTC", t)
        self.assertIn("Persistent=false", t)

    def test_service(self) -> None:
        s = (SYSTEMD / "axon-local-distill.service").read_text(encoding="utf-8")
        self.assertIn("Nice=15", s)
        self.assertIn("local_distill_and_synth.py", s)
        self.assertIn("Type=oneshot", s)


if __name__ == "__main__":
    unittest.main()
