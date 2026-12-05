#!/usr/bin/env python3
"""Unit & End-to-End Tests for CERE-Math RSI 100-Loop Autonomous Controller.

All tests execute strictly inside `tempfile.TemporaryDirectory()` with ZERO writes to
`/var/lib/axon-forge`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import cere_math_rsi_100loop as cm100  # noqa: E402


class TestSafetyInvariants(unittest.TestCase):
    def test_blocks_prod_gpu1_18307_and_cere_t4(self) -> None:
        for bad_url in (
            "http://127.0.0.1:18307",
            "http://localhost:18307/v1",
            "http://cere-t4:8000",
            "http://megapc-wsl:8000",
            "http://host-5090:8000",
        ):
            with self.assertRaises(cm100.SafetyInvariantError):
                cm100.validate_no_prod_gpu1(urls=[bad_url])

        with self.assertRaises(cm100.SafetyInvariantError):
            cm100.validate_no_prod_gpu1(ports=[18307])

        for bad_lock in (
            Path("/tmp/gpu1-dev.lock"),
            Path("/tmp/cere-bench-g1.lock"),
            Path("/tmp/cere-t4.lock"),
            Path("/tmp/other.lock"),
        ):
            with self.assertRaises(cm100.SafetyInvariantError):
                cm100.validate_no_prod_gpu1(lock_path=bad_lock)

    def test_blocks_cuda_visible_devices_gpu1(self) -> None:
        for bad_cvd in ("1", "0,1", "1,0"):
            with self.assertRaises(cm100.SafetyInvariantError):
                cm100.validate_no_prod_gpu1(cuda_visible_devices=bad_cvd)

        # Environment variable check via assert_safe_config
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = cm100.LoopConfig(
                telemetry_dir=root / "tele",
                editswap_active_dir=root / "active",
                staging_root=root / "staging",
                forbid_var_lib_writes=True,
                now_et="2026-12-04T21:00:00-05:00",
            )
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
                with self.assertRaises(cm100.SafetyInvariantError):
                    cm100.assert_safe_config(cfg, cm100.parse_now_et(cfg.now_et))

    def test_blocks_frozen_axon_tools_perf_baseline_write(self) -> None:
        forbidden = Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
        with self.assertRaises(cm100.SafetyInvariantError):
            cm100.validate_no_forbidden_baseline_write(forbidden)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = cm100.LoopConfig(
                telemetry_dir=root / "tele",
                editswap_active_dir=root / "active",
                staging_root=root / "staging",
                cere_math_baseline_path=root / "axon_tools_perf_baseline.json",
                forbid_var_lib_writes=True,
                now_et="2026-12-04T21:00:00-05:00",
            )
            with self.assertRaises(cm100.SafetyInvariantError):
                cm100.assert_safe_config(cfg, cm100.parse_now_et(cfg.now_et))

    def test_evo_blackout_window_0350_0705_et(self) -> None:
        cases = [
            ("2026-12-04T03:49:00-05:00", False),
            ("2026-12-04T03:50:00-05:00", True),
            ("2026-12-04T05:30:00-05:00", True),
            ("2026-12-04T07:04:59-05:00", True),
            ("2026-12-04T07:05:00-05:00", False),
            ("2026-12-04T21:00:00-05:00", False),
        ]
        for ts, expected_blocked in cases:
            blk = cm100.check_evo_blackout_et(cm100.parse_now_et(ts))
            self.assertEqual(blk["in_blackout"], expected_blocked, f"Failed for {ts}: {blk}")

        # touch_evo=True inside blackout fails closed
        with self.assertRaises(cm100.SafetyInvariantError):
            cm100.validate_no_evo_touch(cm100.parse_now_et("2026-12-04T05:00:00-05:00"), touch_evo=True)

        # touch_evo=True outside blackout allowed
        cm100.validate_no_evo_touch(cm100.parse_now_et("2026-12-04T07:05:00-05:00"), touch_evo=True)

    def test_forbid_var_lib_writes_guard(self) -> None:
        with self.assertRaises(cm100.SafetyInvariantError):
            cm100.validate_no_var_lib_writes([Path("/var/lib/axon-forge/telemetry/test.jsonl")])


class TestRecipeGeneratorAndConvergence(unittest.TestCase):
    def test_non_repeating_200_recipes(self) -> None:
        gen = cm100.InklingRecipeGenerator(base_seed=2026)
        recipes = [gen.next_recipe(iter_num=i, exploration_tier=i // 25) for i in range(1, 201)]
        hashes = {r["recipe_hash"] for r in recipes}
        self.assertEqual(len(hashes), 200)
        # Ensure diversity across dimensions
        self.assertGreaterEqual(len({r["rank"] for r in recipes}), 4)
        self.assertGreaterEqual(len({r["kl_lambda"] for r in recipes}), 5)
        self.assertGreaterEqual(len({r["layer_band"] for r in recipes}), 6)
        self.assertGreaterEqual(len({r["curriculum_mix"] for r in recipes}), 6)

    def test_diminishing_returns_early_stop_patience_3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Baseline established on iter 1 (0.70), then 3 non-improving iters (2, 3, 4) -> stops at iter 4!
            def flat_track(**kwargs: Any) -> dict[str, Any]:
                return {
                    "track": "inkling_coding",
                    "status": "evaluated",
                    "score": 0.70,
                    "wrong_acc": 0,
                    "gate_ok": True,
                    "promoted": False,
                    "gate_reason": "flat_score",
                }

            cfg = cm100.LoopConfig(
                tracks=("inkling_coding",),
                min_iters=0,
                max_iters=100,
                patience=3,
                dry_run=True,
                forbid_var_lib_writes=True,
                telemetry_dir=root / "tele",
                editswap_active_dir=root / "active",
                staging_root=root / "staging",
                now_et="2026-12-04T21:00:00-05:00",
            )
            res = cm100.run_100loop(cfg, track_overrides={"inkling_coding": flat_track})
            self.assertEqual(res["stop_reason"], "converged_diminishing_returns")
            self.assertEqual(res["completed_iters"], 4)
            self.assertTrue(res["track_states"]["inkling_coding"]["converged"])

            # With seeded initial incumbent score (0.80) and worse scores -> stops right at iter 3!
            cfg2 = cm100.LoopConfig(
                tracks=("inkling_coding",),
                min_iters=0,
                max_iters=100,
                patience=3,
                dry_run=True,
                forbid_var_lib_writes=True,
                telemetry_dir=root / "tele2",
                editswap_active_dir=root / "active2",
                staging_root=root / "staging2",
                initial_scores={"inkling_coding": 0.80},
                now_et="2026-12-04T21:00:00-05:00",
            )
            res2 = cm100.run_100loop(cfg2, track_overrides={"inkling_coding": flat_track})
            self.assertEqual(res2["stop_reason"], "converged_diminishing_returns")
            self.assertEqual(res2["completed_iters"], 3)

    def test_min_iters_floor_and_continue_beyond_on_improvement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Case 1: flat scores with min_iters=6, patience=2 -> must run full 6 iters (expanding exploration), then stop at 6!
            def flat_coding(**kwargs: Any) -> dict[str, Any]:
                return {
                    "track": "inkling_coding",
                    "status": "evaluated",
                    "score": 0.65,
                    "wrong_acc": 0,
                    "gate_ok": True,
                    "promoted": False,
                    "gate_reason": "flat",
                }

            cfg_flat = cm100.LoopConfig(
                tracks=("inkling_coding",),
                min_iters=6,
                max_iters=20,
                patience=2,
                dry_run=True,
                forbid_var_lib_writes=True,
                telemetry_dir=root / "tele_flat",
                editswap_active_dir=root / "act_flat",
                staging_root=root / "stg_flat",
                initial_scores={"inkling_coding": 0.70},
                now_et="2026-12-04T21:00:00-05:00",
            )
            res_flat = cm100.run_100loop(cfg_flat, track_overrides={"inkling_coding": flat_coding})
            self.assertEqual(res_flat["completed_iters"], 6)
            self.assertEqual(res_flat["stop_reason"], "converged_diminishing_returns")
            self.assertGreaterEqual(res_flat["track_states"]["inkling_coding"]["exploration_expansions"], 3)

            # Case 2: improvement at iter 6 -> must continue PAST min_iters=6 until patience=2 expires at iter 8!
            def late_improve(**kwargs: Any) -> dict[str, Any]:
                it = kwargs["iter_num"]
                sc = 0.75 if it == 6 else 0.70
                return {
                    "track": "inkling_coding",
                    "status": "evaluated",
                    "score": sc,
                    "wrong_acc": 0,
                    "gate_ok": True,
                    "promoted": False,
                    "gate_reason": "late_lift" if it == 6 else "flat",
                }

            cfg_cont = cm100.LoopConfig(
                tracks=("inkling_coding",),
                min_iters=6,
                max_iters=20,
                patience=2,
                dry_run=True,
                forbid_var_lib_writes=True,
                telemetry_dir=root / "tele_cont",
                editswap_active_dir=root / "act_cont",
                staging_root=root / "stg_cont",
                initial_scores={"inkling_coding": 0.70},
                now_et="2026-12-04T21:00:00-05:00",
            )
            res_cont = cm100.run_100loop(cfg_cont, track_overrides={"inkling_coding": late_improve})
            self.assertEqual(res_cont["completed_iters"], 8)
            self.assertEqual(res_cont["stop_reason"], "converged_diminishing_returns")
            self.assertEqual(res_cont["track_states"]["inkling_coding"]["best_iter"], 6)

    def test_multi_track_independent_convergence_skips_converged_track(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calls: dict[str, int] = {"inkling_coding": 0, "formal_rlvr": 0}

            def coding_fn(**kwargs: Any) -> dict[str, Any]:
                calls["inkling_coding"] += 1
                return {"track": "inkling_coding", "status": "ok", "score": 0.50, "wrong_acc": 0, "gate_ok": True, "promoted": False}

            def formal_fn(**kwargs: Any) -> dict[str, Any]:
                calls["formal_rlvr"] += 1
                it = kwargs["iter_num"]
                sc = 0.50 + 0.05 * it if it <= 4 else 0.70
                return {"track": "formal_rlvr", "status": "ok", "score": sc, "wrong_acc": 0, "gate_ok": True, "promoted": False}

            cfg = cm100.LoopConfig(
                tracks=("inkling_coding", "formal_rlvr"),
                min_iters=0,
                max_iters=20,
                patience=2,
                dry_run=True,
                forbid_var_lib_writes=True,
                telemetry_dir=root / "tele",
                editswap_active_dir=root / "act",
                staging_root=root / "stg",
                initial_scores={"inkling_coding": 0.60, "formal_rlvr": 0.40},
                now_et="2026-12-04T21:00:00-05:00",
            )
            res = cm100.run_100loop(
                cfg,
                track_overrides={"inkling_coding": coding_fn, "formal_rlvr": formal_fn},
            )
            self.assertEqual(res["stop_reason"], "converged_diminishing_returns")
            # inkling_coding converged after 2 iters and was skipped on iters 3..6!
            self.assertEqual(calls["inkling_coding"], 2)
            # formal_rlvr improved on iters 1..4, then failed patience on 5, 6 -> stopped at iter 6!
            self.assertEqual(calls["formal_rlvr"], 6)
            self.assertEqual(res["completed_iters"], 6)


class TestStrictKeepOrRevertPromotion(unittest.TestCase):
    def _make_fake_cmd(self, payload: bytes, sha: str, recorded_cmds: list[list[str]]) -> Any:
        def fake_cmd(argv: list[str], **kwargs: Any) -> cm100.CmdResult:
            recorded_cmds.append(list(argv))
            if "verify-all" in argv:
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": json.dumps({"all_pass": True, "s2a_all_pass": True, "models": []}),
                    "stderr": "",
                    "wall_ms": 1.0,
                }
            if any(p in argv for p in cm100.OPTIONAL_CERE_MATH_PROBES):
                return {"ok": False, "returncode": 2, "stdout": "", "stderr": "unknown subcommand", "wall_ms": 0.5}
            if any("inkling_woud_trainer.py" in str(a) for a in argv):
                out_dir = Path(argv[argv.index("--out-dir") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "adapter_model.safetensors").write_bytes(payload)
                (out_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")
                (out_dir / "eval_manifest.json").write_text(
                    json.dumps({"edit_name": "forge-rsi-active", "adapter_weights_sha256": sha}) + "\n",
                    encoding="utf-8",
                )
                return {"ok": True, "returncode": 0, "stdout": json.dumps({"status": "ok", "sha256": sha}), "stderr": "", "wall_ms": 3.0}
            return {"ok": True, "returncode": 0, "stdout": "{}", "stderr": "", "wall_ms": 1.0}

        return fake_cmd

    def test_keep_or_revert_rejections_and_atomic_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            active_dir = root / "editswap" / "active"
            active_dir.mkdir(parents=True)
            (active_dir / "adapter_model.safetensors").write_bytes(b"INCUMBENT_ADAPTER_V0")
            (active_dir / "eval_manifest.json").write_text(
                json.dumps({"coding_score": 0.80, "adapter_weights_sha256": "sha_v0"}) + "\n",
                encoding="utf-8",
            )

            recorded_cmds: list[list[str]] = []

            def run_one_iter(
                *,
                cand_bytes: bytes,
                cand_sha: str,
                eval_score: float,
                wrong_acc: int,
                gate_ok: bool,
                gpu_queue_preempt: bool = False,
            ) -> dict[str, Any]:
                cfg = cm100.LoopConfig(
                    tracks=("inkling_coding",),
                    min_iters=0,
                    max_iters=1,
                    patience=3,
                    min_coding_delta=0.005,
                    dry_run=False,
                    cpu_only=not gpu_queue_preempt,
                    gpu_queue_preempt=gpu_queue_preempt,
                    forbid_var_lib_writes=True,
                    telemetry_dir=root / "tele",
                    intake_dir=root / "intake",
                    editswap_active_dir=active_dir,
                    staging_root=root / "staging",
                    now_et="2026-12-04T21:30:00-05:00",
                )
                # Pre-screen passes; post-gate returns `gate_ok`
                gate_calls = {"n": 0}

                def fake_gate(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    gate_calls["n"] += 1
                    ok = True if gate_calls["n"] == 1 else gate_ok
                    return {
                        "ok": ok,
                        "editswap_gate_ok": ok,
                        "status": "promoted" if ok else "denied",
                        "asset_id": "asset-1",
                        "hwm_epoch": gate_calls["n"],
                        "rollback_epoch_ready": ok,
                        "denial_reason": None if ok else "refusal_safety_failed",
                    }

                return cm100.run_100loop(
                    cfg,
                    cmd_fn=self._make_fake_cmd(cand_bytes, cand_sha, recorded_cmds),
                    coding_eval_fn=lambda **kw: {"coding_score": eval_score, "wrong_acc": wrong_acc},
                    editswap_gate_fn=fake_gate,
                )

            # 1. Worse coding score (0.75 < 0.805) -> preserve incumbent & discard staging
            r1 = run_one_iter(cand_bytes=b"BAD_WORSE", cand_sha="sha_bad1", eval_score=0.75, wrong_acc=0, gate_ok=True)
            self.assertEqual((active_dir / "adapter_model.safetensors").read_bytes(), b"INCUMBENT_ADAPTER_V0")
            self.assertFalse((root / "staging" / "iter_001").exists())
            self.assertEqual(r1["track_states"]["inkling_coding"]["accepted_count"], 0)

            # 2. Insufficient delta (0.802 < 0.805) -> preserve incumbent
            run_one_iter(cand_bytes=b"TINY_LIFT", cand_sha="sha_bad2", eval_score=0.802, wrong_acc=0, gate_ok=True)
            self.assertEqual((active_dir / "adapter_model.safetensors").read_bytes(), b"INCUMBENT_ADAPTER_V0")

            # 3. WrongAcc > 0 even with 0.95 score -> preserve incumbent
            run_one_iter(cand_bytes=b"WRONG_ACC", cand_sha="sha_bad3", eval_score=0.95, wrong_acc=1, gate_ok=True)
            self.assertEqual((active_dir / "adapter_model.safetensors").read_bytes(), b"INCUMBENT_ADAPTER_V0")

            # 4. Failed cere-math editswap-gate even with 0.95 score & wrong_acc==0 -> preserve incumbent
            run_one_iter(cand_bytes=b"GATE_DENIED", cand_sha="sha_bad4", eval_score=0.95, wrong_acc=0, gate_ok=False)
            self.assertEqual((active_dir / "adapter_model.safetensors").read_bytes(), b"INCUMBENT_ADAPTER_V0")

            # 5. Valid lift (0.86 >= 0.805) + wrong_acc==0 + editswap_gate_ok==True + gpu_queue_preempt -> PROMOTES!
            r5 = run_one_iter(
                cand_bytes=b"WINNING_ADAPTER_V1",
                cand_sha="sha_win1",
                eval_score=0.86,
                wrong_acc=0,
                gate_ok=True,
                gpu_queue_preempt=True,
            )
            self.assertEqual((active_dir / "adapter_model.safetensors").read_bytes(), b"WINNING_ADAPTER_V1")
            manifest = json.loads((active_dir / "eval_manifest.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(manifest["coding_score"], 0.86, places=4)
            self.assertTrue(manifest["promoted"])
            self.assertEqual(r5["track_states"]["inkling_coding"]["accepted_count"], 1)

            # Verify gpu_queue.py preemption command targeted gpu0-dev.lock + CUDA_VISIBLE_DEVICES=0
            gpu_q_cmds = [c for c in recorded_cmds if any("gpu_queue.py" in str(a) for a in c)]
            self.assertEqual(len(gpu_q_cmds), 1)
            self.assertIn("CUDA_VISIBLE_DEVICES=0", gpu_q_cmds[0])
            self.assertTrue(any("gpu0-dev.lock" in str(a) for a in gpu_q_cmds[0]))


class TestEndToEndLiveCereMathDryRun(unittest.TestCase):
    def test_dry_run_4_iters_live_cere_math_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cm100_e2e_dry4_") as td:
            root = Path(td)
            cfg = cm100.LoopConfig(
                tracks=cm100.ALL_TRACKS,
                min_iters=100,
                max_iters=4,
                patience=8,
                dry_run=True,
                forbid_var_lib_writes=True,
                telemetry_dir=root / "tele",
                editswap_active_dir=root / "active",
                staging_root=root / "staging",
                now_et="2026-12-04T21:20:00-05:00",
            )
            res = cm100.run_100loop(cfg)
            self.assertEqual(res["completed_iters"], 4)
            self.assertEqual(res["stop_reason"], "max_iters_reached")
            self.assertEqual(res["mode"], "dry-run")

            ledger_rows = cm100._read_jsonl(Path(res["ledger_path"]))
            self.assertEqual(len(ledger_rows), 4)
            seen_recipe_hashes: set[str] = set()
            all_replay_targets: set[str] = set()
            for idx, row in enumerate(ledger_rows, start=1):
                self.assertEqual(row["schema"], cm100.SCHEMA_100LOOP)
                self.assertEqual(row["iter"], idx)
                tracks = row["tracks"]
                self.assertEqual(set(tracks.keys()), set(cm100.ALL_TRACKS))

                # inkling_coding: live verify-all + physics/dynamics/intelligence + editswap-gate passed + non-repeating recipe
                ic = tracks["inkling_coding"]
                self.assertTrue(ic["editswap_gate_ok"], f"iter {idx} editswap_gate failed: {ic}")
                self.assertTrue(ic["verify_all"]["all_pass"])
                self.assertTrue(ic["probes"]["ok"])
                self.assertFalse(ic["promoted"])  # dry-run NEVER promotes
                seen_recipe_hashes.add(ic["recipe"]["recipe_hash"])

                # inkling_superopt: live superopt-gate passed + cross-model replay targets recorded
                iso = tracks["inkling_superopt"]
                self.assertTrue(iso["superopt_gate_ok"], f"iter {idx} superopt_gate failed: {iso}")
                if cm100.DEFAULT_CERE_MATH_BIN.is_file():
                    self.assertTrue(len(iso["replay_targets"]) >= 1)
                    all_replay_targets.update(iso["replay_targets"])
                    if iso["kernels"] in ("rmsnorm", "swiglu"):
                        self.assertIn("qwen38-flash-next", iso["replay_targets"])
                        self.assertIn("dice-8b", iso["replay_targets"])

                # qwen38_staged: curriculum gen + mine-plan + rsi_looped_nightly dry-run passed
                qs = tracks["qwen38_staged"]
                self.assertTrue(qs["gate_ok"], f"iter {idx} qwen38_staged failed: {qs}")
                self.assertTrue(qs["looped_dry_run"])

                # formal_rlvr: cere_math_rsi_runner + z3/cvc5/cbmc + pr_factory dry-run passed
                fr = tracks["formal_rlvr"]
                self.assertTrue(fr["gate_ok"], f"iter {idx} formal_rlvr failed: {fr}")
                self.assertEqual(fr["solvers_healthy"], 3)
                self.assertEqual(fr["pr_factory_mode"], "dry-run")

            self.assertEqual(len(seen_recipe_hashes), 4)
            if cm100.DEFAULT_CERE_MATH_BIN.is_file():
                self.assertIn("qwen38-flash-next", all_replay_targets)
                self.assertIn("dice-8b", all_replay_targets)

            # Verify ET report exists and NEVER puts UTC in headings
            report_text = Path(res["report_path"]).read_text(encoding="utf-8")
            headings = [ln for ln in report_text.splitlines() if ln.startswith("#")]
            self.assertGreaterEqual(len(headings), 3)
            for h in headings:
                self.assertNotIn("UTC", h, f"Heading must use ET, not UTC: {h}")
            self.assertIn("EST", headings[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
