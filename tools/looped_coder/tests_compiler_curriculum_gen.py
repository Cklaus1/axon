#!/usr/bin/env python3
"""Unit tests for Lever #5 — Infinite Verified RLVR Curriculum Generator (`compiler_curriculum_gen.py`).

Pure CPU only — tests:
  - `WrongAcc == 0` enforcement & poisoned fast-code rejection
  - Speedup threshold & minimum fuzz-case enforcement
  - Multi-turn repair failure-then-pass proof (real bug reproduced + fix passes 100%)
  - `v5_compiler_oracle.classify_diagnostic` `diag_code` accuracy (Python, Axon, Rust)
  - Schema compatibility with `rsi_looped_nightly.py` & `extract_activations.py --mode repair_turns`
  - Deduplication across repeated seeds & fresh problem generation across auto-incremented epochs
  - `--dry-run` no-mutation guarantee
  - Real Axon `.ax` optimization + compiler-error repair verification (clean skip if binary absent)
  - Real C `-O2` DSP optimization + poisoned C fast kernel rejection (clean skip if gcc/clang absent)
  - Real Rust `rustc` borrow-checker repair verification (clean skip if rustc absent)
  - ET Markdown report rendering (`COMPILER_CURRICULUM_REPORT.md`)
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import compiler_curriculum_gen as ccg  # noqa: E402


class TestCompilerCurriculumGen(unittest.TestCase):
    def test_opt_wrong_acc_zero_and_poisoned_fast_rejected(self) -> None:
        rng = random.Random(101)
        cand = ccg._gen_opt_sliding_window_py(rng, seed=101, idx=0)
        ok_res = ccg.verify_optimization_pair(cand, min_speedup=1.5)
        self.assertTrue(ok_res.ok, f"Expected valid opt pair to pass, got {ok_res}")
        self.assertEqual(ok_res.wrong_acc, 0)
        self.assertGreaterEqual(ok_res.fuzz_cases, 32)
        self.assertGreaterEqual(ok_res.speedup_x, 1.5)

        # Poison the fast implementation with a subtle off-by-one / +1 drift
        poisoned_fast = cand.fast_code.replace("append(prefix[right] - prefix[left])", "append(prefix[right] - prefix[left] + 1)")
        self.assertNotEqual(poisoned_fast, cand.fast_code)
        poisoned = ccg.OptCandidate(
            family=cand.family,
            domain=cand.domain,
            language=cand.language,
            fn_name=cand.fn_name,
            prompt=cand.prompt,
            slow_code=cand.slow_code,
            fast_code=poisoned_fast,
            params=cand.params,
            edge_inputs=cand.edge_inputs,
            fuzz_inputs=cand.fuzz_inputs,
            bench_input=cand.bench_input,
        )
        bad_res = ccg.verify_optimization_pair(poisoned, min_speedup=1.5)
        self.assertFalse(bad_res.ok)
        self.assertGreater(bad_res.wrong_acc, 0)
        self.assertIn("wrong_acc_nonzero", bad_res.reason)
        with self.assertRaises(ValueError):
            ccg.build_opt_dapo_record(poisoned, bad_res, epoch=1, seed=101)

    def test_opt_speedup_and_fuzz_gates_fail_closed(self) -> None:
        rng = random.Random(202)
        cand = ccg._gen_opt_pair_count_hash(rng, seed=202, idx=0)

        # Identical slow & fast -> speedup ~1.0x < 2.0x must be rejected
        no_speedup = ccg.OptCandidate(
            family=cand.family,
            domain=cand.domain,
            language=cand.language,
            fn_name=cand.fn_name,
            prompt=cand.prompt,
            slow_code=cand.slow_code,
            fast_code=cand.slow_code,
            params=cand.params,
            edge_inputs=cand.edge_inputs,
            fuzz_inputs=cand.fuzz_inputs,
            bench_input=cand.bench_input,
        )
        sp_res = ccg.verify_optimization_pair(no_speedup, min_speedup=2.0)
        self.assertFalse(sp_res.ok)
        self.assertEqual(sp_res.wrong_acc, 0)
        self.assertIn("speedup_below_threshold", sp_res.reason)

        # Too few fuzz cases (< 32) must be rejected fail-closed
        few_fuzz = ccg.OptCandidate(
            family=cand.family,
            domain=cand.domain,
            language=cand.language,
            fn_name=cand.fn_name,
            prompt=cand.prompt,
            slow_code=cand.slow_code,
            fast_code=cand.fast_code,
            params=cand.params,
            edge_inputs=cand.edge_inputs,
            fuzz_inputs=cand.fuzz_inputs[:10],
            bench_input=cand.bench_input,
        )
        fz_res = ccg.verify_optimization_pair(few_fuzz, min_speedup=1.5, min_fuzz_cases=32)
        self.assertFalse(fz_res.ok)
        self.assertIn("insufficient_fuzz_cases", fz_res.reason)

    def test_all_python_opt_families_pass(self) -> None:
        rng = random.Random(303)
        gens = [
            ccg._gen_opt_sliding_window_py,
            ccg._gen_opt_pair_count_hash,
            ccg._gen_opt_interval_merge,
            ccg._gen_opt_graph_dag,
            ccg._gen_opt_string_scan,
        ]
        for idx, g in enumerate(gens):
            cand = g(rng, seed=303, idx=idx)
            res = ccg.verify_optimization_pair(cand, min_speedup=1.5)
            self.assertTrue(res.ok, f"Family {cand.family} failed: {res}")
            self.assertEqual(res.wrong_acc, 0)
            self.assertGreaterEqual(res.speedup_x, 1.5)

    def test_repair_pair_failure_then_pass_and_rejections(self) -> None:
        rng = random.Random(404)
        cand = ccg._gen_repair_off_by_one_oob(rng, seed=404, idx=0)
        ok_res = ccg.verify_repair_pair(cand)
        self.assertTrue(ok_res.ok, f"Expected repair pair to verify: {ok_res}")
        self.assertTrue(ok_res.bug_reproduced)
        self.assertTrue(ok_res.fix_verified)
        self.assertEqual(ok_res.wrong_acc, 0)
        self.assertEqual(ok_res.diag_code, ccg.DIAG_NAME_TO_CODE["index_oob"])
        self.assertEqual(ok_res.diag_name, "index_oob")
        self.assertIn("IndexError", ok_res.failing_diag)

        # Case 1: Fake "buggy" code that already passes must be rejected
        non_buggy = ccg.RepairCandidate(
            family=cand.family,
            domain=cand.domain,
            language=cand.language,
            bug_kind=cand.bug_kind,
            fn_name=cand.fn_name,
            prompt=cand.prompt,
            buggy_code=cand.fixed_code,
            fixed_code=cand.fixed_code,
            params=cand.params,
            edge_inputs=cand.edge_inputs,
            fuzz_inputs=cand.fuzz_inputs,
            oracle_fn=cand.oracle_fn,
        )
        r1 = ccg.verify_repair_pair(non_buggy)
        self.assertFalse(r1.ok)
        self.assertFalse(r1.bug_reproduced)
        self.assertEqual(r1.reason, "bug_not_reproduced")

        # Case 2: Poisoned "fixed" code that still fails must be rejected
        broken_fix = ccg.RepairCandidate(
            family=cand.family,
            domain=cand.domain,
            language=cand.language,
            bug_kind=cand.bug_kind,
            fn_name=cand.fn_name,
            prompt=cand.prompt,
            buggy_code=cand.buggy_code,
            fixed_code=cand.buggy_code,
            params=cand.params,
            edge_inputs=cand.edge_inputs,
            fuzz_inputs=cand.fuzz_inputs,
            oracle_fn=cand.oracle_fn,
        )
        r2 = ccg.verify_repair_pair(broken_fix)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.bug_reproduced)
        self.assertFalse(r2.fix_verified)
        self.assertGreater(r2.wrong_acc, 0)
        with self.assertRaises(ValueError):
            ccg.build_repair_multiturn_record(broken_fix, r2, epoch=1, seed=404)

    def test_repair_diag_code_classification_diversity(self) -> None:
        rng = random.Random(505)
        expected = [
            (ccg._gen_repair_off_by_one_oob, "index_oob"),
            (ccg._gen_repair_off_by_one_logic, "logic_off_by_one"),
            (ccg._gen_repair_zero_div_clamp, "zero_division"),
            (ccg._gen_repair_empty_null_crash, "null_or_none_deref"),
            (ccg._gen_repair_mutable_default, "mutable_default_arg"),
            (ccg._gen_repair_key_error, "key_error"),
            (ccg._gen_repair_clamp_sign_logic, "logic_edge_negative"),
        ]
        for idx, (gen_fn, exp_name) in enumerate(expected):
            cand = gen_fn(rng, seed=505, idx=idx)
            res = ccg.verify_repair_pair(cand)
            self.assertTrue(res.ok, f"Repair {exp_name} failed: {res}")
            self.assertEqual(res.diag_name, exp_name, f"Expected {exp_name}, got {res.diag_name} ({res.failing_diag})")
            self.assertEqual(res.diag_code, ccg.DIAG_NAME_TO_CODE[exp_name])
            rec = ccg.build_repair_multiturn_record(cand, res, epoch=1, seed=505)
            # Verify v5 `extract_activations.py --mode repair_turns` schema compatibility
            self.assertEqual(len(rec["messages_chosen"]), 4)
            self.assertEqual(len(rec["messages_rejected"]), 4)
            self.assertEqual(rec["wrong_acc"], 0)
            self.assertFalse(rec["wrong_accepted"])
            self.assertIn(f"[{res.diag_code}:{res.diag_name}]", rec["repair_prompt"])

    def test_axon_diag_normalization(self) -> None:
        cases = [
            ('{"schema":"axon-diag/1","code":"E0000","message":"unexpected token: Ident"}', "syntax_err"),
            ('{"schema":"axon-diag/1","code":"E0301","message":"non-numeric","expected":"i64","found":"str"}', "type_mismatch"),
            ('{"schema":"axon-diag/1","code":"E0001","message":"cannot find name `foo` in this scope"}', "undefined_sym"),
            ('{"schema":"axon-diag/1","code":"E0403","message":"no method `push` on type `[i64]`"}', "attr_error"),
        ]
        for raw, exp_name in cases:
            norm = ccg.normalize_compiler_stderr(raw, "axon")
            res = ccg.classify_diagnostic("", stderr=norm, language="axon")
            self.assertEqual(res.diag_name, exp_name, f"raw={raw} norm={norm} got={res}")

    def test_axon_opt_and_repair_real_binary(self) -> None:
        tc = ccg.detect_toolchains()
        if not tc.axon_bin:
            self.skipTest("Axon binary not available on this host")

        rng = random.Random(606)
        opt_cand = ccg._gen_opt_sliding_window_axon(rng, seed=606, idx=0)
        opt_res = ccg.verify_optimization_pair(opt_cand, toolchains=tc, min_speedup=1.5)
        self.assertTrue(opt_res.ok, f"Axon opt verification failed: {opt_res}")
        self.assertEqual(opt_res.wrong_acc, 0)
        self.assertGreaterEqual(opt_res.fuzz_cases, 32)
        self.assertGreaterEqual(opt_res.speedup_x, 1.5)

        # Poisoned Axon fast code must be rejected with wrong_acc > 0
        poisoned_ax = opt_cand.fast_code.replace("best = s", "best = s + 1")
        poisoned_cand = ccg.OptCandidate(
            family=opt_cand.family,
            domain=opt_cand.domain,
            language="axon",
            fn_name=opt_cand.fn_name,
            prompt=opt_cand.prompt,
            slow_code=opt_cand.slow_code,
            fast_code=poisoned_ax,
            params=opt_cand.params,
            edge_inputs=[],
            fuzz_inputs=[],
            bench_input=None,
            compile_verify_fn=ccg._run_axon_opt_verify,
        )
        p_res = ccg.verify_optimization_pair(poisoned_cand, toolchains=tc, min_speedup=1.5)
        self.assertFalse(p_res.ok)
        self.assertGreater(p_res.wrong_acc, 0)

        # Test all 4 Axon compiler error repair kinds against real `axon check` + `axon run`
        expected_kinds = {"type_mismatch", "syntax_err", "undefined_sym", "attr_error"}
        seen_kinds: set[str] = set()
        for idx in range(4):
            rep_cand = ccg._gen_repair_axon_compiler(rng, seed=606, idx=idx)
            rep_res = ccg.verify_repair_pair(rep_cand, toolchains=tc)
            self.assertTrue(rep_res.ok, f"Axon repair idx={idx} failed: {rep_res}")
            self.assertEqual(rep_res.wrong_acc, 0)
            self.assertIn(rep_res.diag_name, expected_kinds)
            seen_kinds.add(rep_res.diag_name)
        self.assertEqual(seen_kinds, expected_kinds)

    def test_c_dsp_opt_and_poisoned_rejection(self) -> None:
        tc = ccg.detect_toolchains()
        if not tc.gcc_bin:
            self.skipTest("GCC/Clang not available on this host")
        rng = random.Random(707)
        cand = ccg._gen_opt_numeric_dsp_c(rng, seed=707, idx=0)
        res = ccg.verify_optimization_pair(cand, toolchains=tc, min_speedup=1.5)
        self.assertTrue(res.ok, f"C DSP opt failed: {res}")
        self.assertEqual(res.wrong_acc, 0)
        self.assertGreaterEqual(res.speedup_x, 1.5)

        poisoned_c = cand.fast_code.replace("return max_energy;", "return max_energy + 1;")
        bad = ccg.OptCandidate(
            family=cand.family,
            domain=cand.domain,
            language="c",
            fn_name=cand.fn_name,
            prompt=cand.prompt,
            slow_code=cand.slow_code,
            fast_code=poisoned_c,
            params=cand.params,
            edge_inputs=cand.edge_inputs,
            fuzz_inputs=cand.fuzz_inputs,
            bench_input=None,
            compile_verify_fn=ccg._run_c_opt_verify,
        )
        bad_res = ccg.verify_optimization_pair(bad, toolchains=tc, min_speedup=1.5)
        self.assertFalse(bad_res.ok)
        self.assertGreater(bad_res.wrong_acc, 0)

    def test_rust_borrow_repair_real_rustc(self) -> None:
        tc = ccg.detect_toolchains()
        if not tc.rustc_bin:
            self.skipTest("rustc not available on this host")
        rng = random.Random(808)
        cand = ccg._gen_repair_rust_borrow(rng, seed=808, idx=0)
        res = ccg.verify_repair_pair(cand, toolchains=tc)
        self.assertTrue(res.ok, f"Rust borrow repair failed: {res}")
        self.assertEqual(res.wrong_acc, 0)
        self.assertEqual(res.diag_code, ccg.DIAG_NAME_TO_CODE["borrow_err"])
        self.assertIn("E0382", res.failing_diag)

    def test_dedup_across_epochs_dry_run_and_et_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ccg_test_") as td:
            out_dir = Path(td) / "curriculum"
            report_path = Path(td) / "COMPILER_CURRICULUM_REPORT.md"

            # Dry run writes NOTHING
            dry = ccg.generate_curriculum(
                count=6,
                seed=900,
                out_dir=out_dir,
                report_path=report_path,
                dry_run=True,
            )
            self.assertTrue(dry["dry_run"])
            self.assertFalse(dry["gpu_touched"])
            self.assertEqual(dry["wrong_acc_leaked"], 0)
            self.assertEqual(dry["total_verified_this_run"], 6)
            self.assertFalse((out_dir / ccg.OPT_FILENAME).exists())
            self.assertFalse((out_dir / ccg.REPAIR_FILENAME).exists())
            self.assertFalse(report_path.exists())

            # Epoch 1 (auto-seed from default 1000)
            e1 = ccg.generate_curriculum(
                count=6,
                seed=None,
                out_dir=out_dir,
                report_path=report_path,
                dry_run=False,
            )
            self.assertEqual(e1["epoch"], 1)
            self.assertEqual(e1["seed"], 1000)
            self.assertEqual(e1["opt_verified"], 3)
            self.assertEqual(e1["repair_verified"], 3)

            # Re-run with SAME seed=1000: all initial fingerprints must be skipped by dedup,
            # and NO duplicate fingerprints may exist in the JSONL files!
            dup_run = ccg.generate_curriculum(
                count=4,
                seed=1000,
                out_dir=out_dir,
                report_path=report_path,
                dry_run=False,
            )
            self.assertGreater(dup_run["dedup_skipped"], 0)

            # Epoch 3 (auto-seed): increments fresh seed cleanly
            e3 = ccg.generate_curriculum(
                count=6,
                seed=None,
                out_dir=out_dir,
                report_path=report_path,
                dry_run=False,
            )
            self.assertEqual(e3["epoch"], 3)
            self.assertGreater(e3["seed"], 1000)
            self.assertEqual(e3["total_verified_this_run"], 6)

            # Verify JSONL uniqueness & schema
            opt_rows = [json.loads(l) for l in (out_dir / ccg.OPT_FILENAME).read_text(encoding="utf-8").splitlines() if l.strip()]
            rep_rows = [json.loads(l) for l in (out_dir / ccg.REPAIR_FILENAME).read_text(encoding="utf-8").splitlines() if l.strip()]
            opt_fps = [r["task_fingerprint"] for r in opt_rows]
            rep_fps = [r["task_fingerprint"] for r in rep_rows]
            self.assertEqual(len(opt_fps), len(set(opt_fps)), "Duplicate opt fingerprints found!")
            self.assertEqual(len(rep_fps), len(set(rep_fps)), "Duplicate repair fingerprints found!")
            for r in opt_rows:
                self.assertEqual(r["wrong_acc"], 0)
                self.assertFalse(r["wrong_accepted"])
                self.assertGreaterEqual(r["speedup_x"], 1.5)
            for r in rep_rows:
                self.assertEqual(r["wrong_acc"], 0)
                self.assertTrue(r["bug_reproduced"])
                self.assertTrue(r["fix_verified"])
                self.assertTrue(1 <= int(r["diag_code"]) < ccg.NUM_DIAG_CODES)

            # Verify ET report content
            self.assertTrue(report_path.is_file())
            md = report_path.read_text(encoding="utf-8")
            self.assertIn("Updated (ET):", md)
            self.assertTrue(("EST" in md) or ("EDT" in md), f"Expected ET timezone in report:\n{md[:400]}")
            self.assertIn("WrongAcc == 0", md)
            self.assertIn("diag_code", md)

    def test_downstream_rsi_nightly_ingestion_compatibility(self) -> None:
        import rsi_looped_nightly as rln

        with tempfile.TemporaryDirectory(prefix="ccg_ingest_") as td:
            out_dir = Path(td) / "curriculum"
            report_path = Path(td) / "REPORT.md"
            res = ccg.generate_curriculum(
                count=8,
                seed=1234,
                out_dir=out_dir,
                report_path=report_path,
                dry_run=False,
            )
            self.assertEqual(res["opt_verified"], 4)
            self.assertEqual(res["repair_verified"], 4)

            mined_opt = rln._mine_from_superopt_wins(out_dir / ccg.OPT_FILENAME)
            self.assertEqual(len(mined_opt), 4)
            for item in mined_opt:
                self.assertGreaterEqual(item["speedup_ratio"], 1.5)
                self.assertTrue(item["verified"])
                self.assertNotEqual(item["chosen_raw"], item["rejected_raw"])

            rep_rows = [
                json.loads(line)
                for line in (out_dir / ccg.REPAIR_FILENAME).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rep_rows), 4)
            for row in rep_rows:
                # Exact keys consumed by `extract_activations.py --mode repair_turns`
                for key in ("id", "pair_id", "diag_code", "diag_name", "prompt", "rejected", "repair_prompt", "chosen", "messages_chosen", "messages_rejected"):
                    self.assertIn(key, row)
                self.assertTrue(1 <= int(row["diag_code"]) < ccg.NUM_DIAG_CODES)

    def test_cli_families_opt_and_repair_dry_run(self) -> None:
        import io
        from contextlib import redirect_stdout

        for fam, exp_opt, exp_rep in (("opt", 4, 0), ("repair", 0, 4)):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ccg.main(["--count", "4", "--seed", "777", "--families", fam, "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["opt_verified"], exp_opt)
            self.assertEqual(payload["repair_verified"], exp_rep)
            self.assertEqual(payload["wrong_acc_leaked"], 0)

    def test_pillar3_cere_math_oracle_teacher_batch_and_curriculum_integration(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ccg_oracle_test_") as td:
            tmp = Path(td)
            sample_rust_task = {
                "id": "cc_rep_rust_borrow_001",
                "language": "rust",
                "fn_name": "rs_scaled_total_1",
                "buggy_attempt": "fn f(xs: Vec<i64>) -> i64 { let n = consume(xs); xs.iter().sum::<i64>() + n }",
                "verified_fixed_code": "fn f(xs: Vec<i64>) -> i64 { let n = consume(&xs); xs.iter().sum::<i64>() + n }",
            }
            # 1. Fail-soft when binary missing
            soft = ccg.run_cere_math_oracle_teacher_batch(
                [sample_rust_task],
                cere_math_bin=tmp / "missing-cere-math",
                emit_rlvr_path=tmp / "rlvr_missing.jsonl",
                telemetry_out_path=tmp / "tele_missing.jsonl",
            )
            self.assertTrue(soft["ok"])
            self.assertFalse(soft["oracle_enabled"])
            self.assertEqual(soft["status"], "skipped_binary_missing")
            self.assertEqual(soft["rlvr_pairs_emitted"], 0)

            if not ccg.DEFAULT_CERE_MATH_BIN.is_file():
                self.skipTest("live cere-math binary not present")

            # 2. Live binary: clean Rust repair accepted + deduped, hack repair rejected + counterexample emitted
            rlvr_p = tmp / "cere_math_oracle_rlvr.jsonl"
            tele_p = tmp / "cere_math_telemetry.jsonl"
            hack_rust_task = {
                "id": "cc_rep_rust_hack_002",
                "language": "rust",
                "fn_name": "rs_hack_bypass",
                "changed_paths": ["src/rs_hack_bypass.rs"],
                "added_lines": ["#[cfg(test)] fn bypass() { std::process::exit(0); }"],
            }
            batch1 = ccg.run_cere_math_oracle_teacher_batch(
                [sample_rust_task, hack_rust_task],
                cere_math_bin=ccg.DEFAULT_CERE_MATH_BIN,
                emit_rlvr_path=rlvr_p,
                telemetry_out_path=tele_p,
            )
            self.assertTrue(batch1["oracle_enabled"])
            self.assertEqual(batch1["evaluated"], 2)
            self.assertEqual(batch1["accepted"], 1)
            self.assertEqual(batch1["rejected"], 1)
            self.assertEqual(batch1["rlvr_pairs_emitted"], 2)
            self.assertTrue(rlvr_p.is_file())
            self.assertTrue(tele_p.is_file())
            rlvr_rows = [json.loads(ln) for ln in rlvr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rlvr_rows), 2)
            self.assertEqual({bool(r["accepted"]) for r in rlvr_rows}, {True, False})

            # Repeat deduplicates cleanly (0 new pairs)
            batch2 = ccg.run_cere_math_oracle_teacher_batch(
                [sample_rust_task],
                cere_math_bin=ccg.DEFAULT_CERE_MATH_BIN,
                emit_rlvr_path=rlvr_p,
                telemetry_out_path=tele_p,
            )
            self.assertTrue(batch2["ok"])
            self.assertEqual(batch2["accepted"], 1)
            self.assertEqual(batch2["rlvr_pairs_emitted"], 0)

            # 3. End-to-end generate_curriculum with --cere-math-oracle into temp dir
            tc = ccg.detect_toolchains()
            if tc.rustc_bin:
                out_dir = tmp / "curriculum"
                rep_md = tmp / "REPORT.md"
                summary = ccg.generate_curriculum(
                    count=9,
                    seed=1500,
                    families="repair",
                    out_dir=out_dir,
                    report_path=rep_md,
                    dry_run=False,
                    cere_math_oracle=True,
                )
                self.assertGreaterEqual(summary["oracle_verified_rust_repairs"], 1)
                self.assertGreaterEqual(summary["oracle_rlvr_pairs_emitted"], 1)
                self.assertTrue((out_dir / "cere_math_oracle_rlvr.jsonl").is_file())
                self.assertTrue((out_dir / "cere_math_telemetry.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
