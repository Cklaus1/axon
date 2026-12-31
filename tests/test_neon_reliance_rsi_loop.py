import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))
from neon_reliance_rsi_loop import *

def run(**kw):
    r = {"event": "micode_run", "success": True, "task_class": "surgical_edit", "domain": "core"}
    r.update(kw); return r

class TestNeonReliance(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(SCHEMA, "axon.neon_reliance_rsi_loop/1")
        self.assertEqual(SEVERITY_ORDER, ("critical", "high", "medium", "low"))
        self.assertEqual(AUTO_FIX_SEVERITIES, frozenset({"critical", "high", "medium"}))
        self.assertEqual(DEFAULT_MICODE_RECEIPTS, Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl"))
        self.assertEqual(DEFAULT_DUAL_REVIEW_HISTORY, Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl"))
        self.assertEqual(DEFAULT_DISTILL_PATH, Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl"))
        self.assertEqual(DEFAULT_LEDGER_PATH, Path("/var/lib/axon-forge/telemetry/NEON_RELIANCE_RSI_LEDGER.jsonl"))

    def test_escalation_resolved_never_counted(self):
        rows = [run(), {"event": "escalation_resolved", "success": True}, {"event": "escalation_resolved"}]
        m = compute_neon_reliance_metrics(rows, [])
        self.assertEqual(m["total_runs"], 1)
        self.assertEqual(m["local_resolved_count"], 1)
        self.assertEqual(m["local_solve_rate"], 1.0)

    def test_empty_windows_zero(self):
        m = compute_neon_reliance_metrics([], [])
        self.assertEqual(m["total_runs"], 0)
        self.assertEqual(m["local_solve_rate"], 0.0)
        self.assertEqual(m["neon_escalation_rate"], 0.0)
        self.assertEqual(m["raw_local_recall_of_neon"], 0.0)
        self.assertEqual(m["failure_counts"], {k: 0 for k in ("stall_cut_0_file_edits","missing_required_file_or_test","verify_or_test_failed","timeout","other")})
        self.assertEqual(m["unconsumed_distill_pairs"], 0)

    def test_window_and_task_class_and_domain(self):
        rows = [run(domain="core") for _ in range(4)] + [run(domain="core", success=False, error="timeout")]
        rows += [run(task_class="greenfield_large", domain="rare") for _ in range(2)]
        m = compute_neon_reliance_metrics(rows, [], coding_window=5)
        self.assertEqual(m["total_runs"], 5)  # last 5 only
        self.assertEqual(m["by_domain"], {})  # last 5: core n=3, rare n=2 (<5)
        m2 = compute_neon_reliance_metrics([run(domain="core") for _ in range(5)], [])
        self.assertIn("core", m2["by_domain"])
        m2 = compute_neon_reliance_metrics(rows, [], coding_window=200)
        self.assertIn("core", m2["by_domain"])
        self.assertNotIn("rare", m2["by_domain"])  # n<5
        self.assertEqual(m2["by_task_class"]["surgical_edit"]["n"], 5)
        self.assertEqual(m2["by_task_class"]["greenfield_large"]["n"], 2)
        self.assertEqual(m2["failure_counts"]["timeout"], 1)

    def test_review_recall_and_unconsumed(self):
        reviews = [
            {"local_raw_verdict": "cr", "neon_verdict": "cr"},
            {"local_verdict": "approve", "neon_verdict": "cr"},
            {"local_verdict": "cr", "neon_verdict": "approve"},
            {"local_verdict": "approve", "neon_verdict": "approve"},
        ]
        m = compute_neon_reliance_metrics([], reviews, distill_total=10, last_trained_distill_count=4)
        self.assertEqual(m["neon_cr_count"], 2)
        self.assertEqual(m["both_cr_count"], 1)
        self.assertEqual(m["neon_only_cr_count"], 1)
        self.assertEqual(m["local_only_cr_count"], 1)
        self.assertEqual(m["raw_local_recall_of_neon"], 0.5)
        self.assertEqual(m["false_approve_count"], 1)
        self.assertEqual(m["unconsumed_distill_pairs"], 6)
        m2 = compute_neon_reliance_metrics([], reviews, distill_total=2, last_trained_distill_count=5)
        self.assertEqual(m2["unconsumed_distill_pairs"], 0)

    def test_remediations_only_auto_fix_severities(self):
        m = compute_neon_reliance_metrics([run(success=False, error="stall 0 file edits")], [], distill_total=3)
        rems = generate_remediations(m)
        self.assertTrue(rems)
        self.assertTrue(all(r["severity"] in AUTO_FIX_SEVERITIES for r in rems))
        self.assertTrue(all(r["auto_fix"] for r in rems))

    def test_stall_cut_flag_and_select_actionable_skips_low(self):
        rows = [
            run(local_resolved=False, success=False, process_prm_stall_cut=True),
            run(local_resolved=False, success=False, attempt_1_error="file or directory not found: tests/test_x.py"),
        ]
        m = compute_neon_reliance_metrics(rows, [])
        self.assertEqual(m["failure_counts"]["stall_cut_0_file_edits"], 1)
        self.assertEqual(m["failure_counts"]["missing_required_file_or_test"], 1)
        picked = select_actionable_tickets([
            {"ticket": "L", "severity": "low"},
            {"ticket": "M", "severity": "medium"},
            {"ticket": "C", "severity": "critical"},
            {"ticket": "H", "severity": "high"},
        ])
        self.assertEqual([t["ticket"] for t in picked], ["C", "H", "M"])

if __name__ == "__main__":
    unittest.main()
