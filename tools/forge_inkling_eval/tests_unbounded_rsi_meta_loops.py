#!/usr/bin/env python3
"""Unit tests for the 3 unbounded-RSI meta-loop mechanisms:
  1. Signal #9 Auto-Graduating Evals (autoresearch, run_eval, promotion gates)
  2. Breaking the Teacher Ceiling (verifier-backed super-teacher corpus > distillation)
  3. Breaking the Adapter Ceiling (plateau detection -> rank/module expansion -> base fold)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOOPED_DIR = HERE.parent / "looped_coder"
for p in (str(HERE), str(LOOPED_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ecosystem_autoresearch as ear  # noqa: E402
import eval_graduation as eg  # noqa: E402
import local_distill_and_synth as lds  # noqa: E402
import loopgate_rsi_runner as lrr  # noqa: E402
import rsi_looped_nightly as rln  # noqa: E402


class TestPillar1AutoGraduatingEvals(unittest.TestCase):
    def test_builtin_graduated_hard_tasks_pass_own_tests(self) -> None:
        for task in eg.BUILTIN_GRADUATED_HARD_TASKS:
            ns: dict[str, object] = {}
            exec(task["reference_solution"], ns)  # noqa: S102
            exec(task["visible_tests"], ns)  # noqa: S102
            exec(task["hidden_tests"], ns)  # noqa: S102

    def test_signal9_saturation_and_promotion_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_grad_") as td:
            tmp = Path(td)
            ceil = tmp / "eval_ceiling_and_graduates.jsonl"
            ceil.write_text(
                json.dumps(
                    {
                        "suite": "autoresearch_axon:axon_fast_check",
                        "consecutive_runs": 5,
                        "recent_scores": [1.0, 1.0, 1.0, 1.0, 1.0],
                        "event_type": "ceiling_saturated",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            sat, info = eg.is_suite_saturated(("autoresearch_axon:",), ceiling_path=ceil)
            self.assertTrue(sat)
            self.assertEqual(info["matched_count"], 1)

            # Fail-closed on WrongAcc != 0
            ok, reasons = eg.evaluate_graduated_promotion_gate(
                saturated=True, graduated_wrong_acc=1, graduated_pass_rate=0.9
            )
            self.assertFalse(ok)
            self.assertTrue(any("graduated_wrong_acc" in r for r in reasons))

            # Fail-closed on regression below incumbent when saturated
            ok2, reasons2 = eg.evaluate_graduated_promotion_gate(
                saturated=True,
                graduated_wrong_acc=0,
                graduated_pass_rate=0.60,
                incumbent_graduated_pass_rate=0.75,
            )
            self.assertFalse(ok2)
            self.assertTrue(any("regressed" in r for r in reasons2))

            # Pass when WrongAcc == 0 and non-regressing
            ok3, reasons3 = eg.evaluate_graduated_promotion_gate(
                saturated=True,
                graduated_wrong_acc=0,
                graduated_pass_rate=0.80,
                incumbent_graduated_pass_rate=0.75,
            )
            self.assertTrue(ok3, reasons3)

            # Also verify v5 E2E promotion gate integrates graduated gate
            v5_ok, v5_reasons = rln.evaluate_v5_e2e_promotion_gate(
                wrong_acc=0,
                direct_parity=1.0,
                suite_c_acc=0.75,
                suite_a_pass=0.80,
                graduated_saturated=True,
                graduated_wrong_acc=1,
            )
            self.assertFalse(v5_ok)
            self.assertTrue(any("graduated_wrong_acc" in r for r in v5_reasons))

    def test_autoresearch_widens_axon_and_writes_micode_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_ar_grad_") as td:
            tmp = Path(td)
            tele = tmp / "tele"
            tele.mkdir()
            # Seed 3 saturated axon runs
            for _ in range(3):
                ear.append_jsonl(
                    tele / "autoresearch_axon_ledger.jsonl",
                    {
                        "schema": ear.SCHEMA_AXON,
                        "performance": {"check": {"modules": 25, "passed": 25, "total_ms": 100.0}},
                    },
                )
            hard = tele / "auto_graduated_hard_tasks.jsonl"
            hard.write_text(
                json.dumps({"task_id": "grad-frontier-abc", "prompt": "fix bug", "status": "proposed"}) + "\n",
                encoding="utf-8",
            )
            row = ear.run_axon_cycle(
                out_dir=tele,
                now=dt.datetime(2026, 12, 5, 1, 0, tzinfo=dt.timezone.utc),
                dry_run=True,
                hard_tasks_path=hard,
            )
            self.assertTrue(row.get("auto_graduated"))
            self.assertEqual(row.get("graduated_module_limit"), 45)
            self.assertEqual(row.get("signal9_hard_tasks_available"), 1)


class TestPillar2VerifierBackedSuperTeacher(unittest.TestCase):
    def test_verifier_backed_corpus_prioritized_and_fail_closed(self) -> None:
        self.assertEqual(lrr.ALL_DPO_SOURCES[0], lrr.VERIFIER_SUPER_TEACHER_DPO)
        with tempfile.TemporaryDirectory(prefix="test_vb_") as td:
            tmp = Path(td)
            intake = tmp / "intake"
            tel = tmp / "tel"
            lc = tmp / "lc"
            (lc / "compiler_curriculum").mkdir(parents=True)
            intake.mkdir()
            tel.mkdir()

            # 1. Compiler curriculum opt pair (valid) + poisoned row (must be dropped)
            (lc / "compiler_curriculum" / "compiler_curriculum_opt_dapo.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "task_id": "cc-1",
                                "prompt": "Optimize O(n^2) prefix sum scan to O(n) verified.",
                                "chosen": "def fast_scan(a): return sum(a)",
                                "rejected": "def slow_scan(a): return sum(x for x in a)",
                                "wrong_acc": 0,
                                "wrong_accepted": False,
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": "cc-poison",
                                "prompt": "Poisoned candidate must never enter training.",
                                "chosen": "def bad(a): return 0",
                                "rejected": "def slow(a): return sum(a)",
                                "wrong_acc": 1,
                                "wrong_accepted": True,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # 2. GPU SM120 superopt win
            (tel / "superopt_gpu_wins_dapo.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "gpu-sm120-1",
                        "prompt": "Optimize SM120 rmsnorm kernel with warp shuffle.",
                        "chosen": "triton_fused_rmsnorm_v2()",
                        "rejected": "torch_rmsnorm_baseline()",
                        "wrong_acc": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # 3. CERE-Math formal RLVR proof pair
            (intake / "cere_math_rlvr_pairs.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "cm-1",
                        "prompt": "Implement checked_mul bound check for s2a contract.",
                        "chosen": "elements.checked_mul(elem_bytes)",
                        "rejected": "elements.wrapping_mul(elem_bytes)",
                        "wrong_acc": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # 4. Pure local distillation pair for share comparison
            (intake / "local_distill_dpo.jsonl").write_text(
                json.dumps({"task_id": "distill-1", "prompt": "p", "chosen": "c", "rejected": "r"}) + "\n",
                encoding="utf-8",
            )

            res = lrr.build_verifier_backed_dpo_corpus(intake, tel, lc, dry_run=False)
            self.assertTrue(res["ok"])
            self.assertEqual(res["total_verifier_backed"], 3)
            self.assertEqual(res["rejected_poisoned"], 1)
            self.assertEqual(res["pure_distill_count"], 1)
            self.assertEqual(res["verifier_backed_share_pct"], 75.0)
            self.assertTrue((intake / lrr.VERIFIER_SUPER_TEACHER_DPO).is_file())

            # Verify looped_coder miner also ingests GPU superopt + cere-math RLVR with priority boost
            mined, summary = rln.mine_coding_failure_recoveries(
                intake_dir=intake,
                tee_traj_path=tel / "missing.jsonl",
                compilebench_dir=tmp / "cb",
                harnessbench_dir=tmp / "hb",
                benchmarks_dir=tmp / "bm",
                superopt_dapo_path=tel / "superopt_wins_dapo.jsonl",
                superopt_gpu_dapo_path=tel / "superopt_gpu_wins_dapo.jsonl",
                curriculum_opt_path=lc / "compiler_curriculum" / "compiler_curriculum_opt_dapo.jsonl",
                cere_math_rlvr_paths=[intake / "cere_math_rlvr_pairs.jsonl"],
            )
            self.assertEqual(summary["sources"]["superopt_gpu_wins"], 1)
            self.assertEqual(summary["sources"]["cere_math_rlvr"], 1)
            self.assertGreaterEqual(summary["verifier_backed_count"], 3)
            self.assertTrue(all(m["wrong_acc"] == 0 for m in mined))

    def test_local_distill_teacher_ceiling_shift(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_tc_") as td:
            tmp = Path(td)
            src = tmp / "src"
            src.mkdir()
            for i in range(15):
                (src / f"m{i}.py").write_text(f"def fn_{i}(x):\n    return x + {i}\n", encoding="utf-8")
            out = tmp / "dpo.jsonl"

            def matching_http(url: str, payload: dict[str, object], timeout_s: float) -> dict[str, object]:
                # Student matches teacher 100% of the time -> teacher ceiling reached
                return {"choices": [{"message": {"content": "def ok(x):\n    return x + 1\n"}}]}

            res = lds.run(
                mode="all",
                max_pairs=12,
                out=out,
                now=dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc),
                src_dirs=[src],
                http_fn=matching_http,
                verifier=lambda code, lang: True,
            )
            self.assertTrue(res.get("teacher_ceiling_reached"))
            self.assertGreaterEqual(res.get("teacher_agreement_rate", 0.0), 0.85)


class TestPillar3AdapterCeilingAndBaseFold(unittest.TestCase):
    def test_loopgate_adapter_plateau_escalation_and_auto_fold(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_fold_") as td:
            tmp = Path(td)
            tel = tmp / "tel"
            adapters = tmp / "adapters"
            active = adapters / "rlcd-lora-active"
            active.mkdir(parents=True)
            weights = active / "adapter_model.safetensors"
            weights.write_bytes(b"fake-adapter-weights")
            sha = hashlib.sha256(weights.read_bytes()).hexdigest()

            state = lrr.default_state()
            state["last_promoted_adapter_sha256"] = sha

            # 3 plateaued cycles -> Tier 1 (rank 16, down+gate)
            for _ in range(3):
                info = lrr.update_adapter_plateau_state(
                    state,
                    had_fresh_outcomes=True,
                    promoted=False,
                    brier_delta=0.0,
                    telemetry_dir=tel,
                    adapters_dir=adapters,
                    weightlab_url="http://127.0.0.1:18495",
                    dry_run=False,
                )
            self.assertEqual(info["adapter_capacity_tier"], 1)
            self.assertEqual(info["rank"], 16)
            self.assertEqual(len(info["target_templates"]), 2)

            # 3 more plateaued cycles -> Tier 2 (rank 32, down+gate+up)
            for _ in range(3):
                info = lrr.update_adapter_plateau_state(
                    state,
                    had_fresh_outcomes=True,
                    promoted=False,
                    brier_delta=-0.001,
                    telemetry_dir=tel,
                    adapters_dir=adapters,
                    weightlab_url="http://127.0.0.1:18495",
                    dry_run=False,
                )
            self.assertEqual(info["adapter_capacity_tier"], 2)
            self.assertEqual(info["rank"], 32)
            self.assertEqual(len(info["target_templates"]), 3)

            # 3 more plateaued cycles -> Tier 3 (base fold plan + auto-fold resets tier to 0!)
            fold_calls: list[dict[str, object]] = []

            def fake_http(method: str, url: str, payload: dict[str, object], timeout_s: float = 300.0):
                fold_calls.append({"method": method, "url": url, "payload": payload})
                return 200, {"status": "folded", "adapter_sha256": sha, "wrong_acc": 0}

            for i in range(3):
                info = lrr.update_adapter_plateau_state(
                    state,
                    had_fresh_outcomes=True,
                    promoted=False,
                    brier_delta=0.0,
                    telemetry_dir=tel,
                    adapters_dir=adapters,
                    weightlab_url="http://127.0.0.1:18495",
                    dry_run=False,
                    auto_fold_base=(i == 2),
                    http_fn=fake_http,
                )
            self.assertEqual(info["action"], "base_checkpoint_fold_recommended")
            self.assertTrue((tel / lrr.DEFAULT_BASE_FOLD_PLAN_NAME).is_file())
            self.assertTrue(info["base_fold_triggered"])
            self.assertEqual(len(fold_calls), 1)
            self.assertTrue(fold_calls[0]["url"].endswith("/fold_rlcd_lora"))
            # After successful fold, tier & streak reset cleanly to 0!
            self.assertEqual(state["base_folds_completed"], 1)
            self.assertEqual(state["adapter_capacity_tier"], 0)
            self.assertEqual(state["promotion_plateau_streak"], 0)

    def test_looped_v5_plateau_escalation_and_fold_plan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_lv5_fold_") as td:
            tmp = Path(td)
            active = tmp / "active"
            active.mkdir()
            (active / "ckpt.safetensors").write_bytes(b"v5-ckpt")
            plan = tmp / "looped_v5_base_fold_plan.json"
            st: dict[str, object] = {}
            for _ in range(9):
                info = rln.update_looped_adapter_plateau_state(
                    st,
                    had_fresh_data=True,
                    promoted=False,
                    active_dir=active,
                    fold_plan_path=plan,
                    dry_run=False,
                )
            self.assertEqual(info["adapter_capacity_tier"], 3)
            self.assertEqual(info["action"], "base_checkpoint_fold_recommended")
            self.assertTrue(plan.is_file())
            doc = json.loads(plan.read_text(encoding="utf-8"))
            self.assertFalse(doc["gpu1_prod_touched"])
            self.assertEqual(doc["wrong_acc_required"], 0)


if __name__ == "__main__":
    unittest.main()
