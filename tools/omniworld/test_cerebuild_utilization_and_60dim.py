import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cerebuild_living_world_forge as lwf
import cerebuild_utilization_auditor as cua
import cerebuild_world_recipe_bench as wrb
import cereworld_live_engine_api as api


class TestCereBuildUtilizationAnd60Dim(unittest.TestCase):
    def test_60_dimensions_forged_and_bench_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cb60_") as td:
            media = Path(td)
            wrb._build_passing_world(media / "neon_harbor", "neon_harbor")
            r = lwf.forge_world_living_assets("neon_harbor", media)
            self.assertEqual(r["dimensions_forged"], 30)
            rep = wrb.check_world("neon_harbor", media)
            self.assertEqual(rep["dimension_count"], 60)
            self.assertEqual(rep["score"], 100.0, rep["missing"])
            self.assertTrue(rep["passed"])

    def test_utilization_merkle_hlod_qa_and_api(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cbu_") as td:
            media = Path(td)
            lwf.forge_world_living_assets("aethergate_frontier", media)
            r1 = cua.audit_world_utilization("aethergate_frontier", media)
            self.assertTrue(r1["passed"], r1)
            self.assertEqual(r1["orphan_count"], 0)
            self.assertEqual(r1["utilization_coverage_pct"], 100.0)
            self.assertTrue(r1["hlod_batching"]["within_budget"])
            self.assertLessEqual(r1["hlod_batching"]["max_cell_draw_calls"], 120)
            self.assertTrue(r1["qa_linter"]["passed"], r1["qa_linter"])
            self.assertEqual(r1["merkle_cache"]["cache_hits"], 0)

            # Second pass must achieve 100% Merkle cache hit skip ratio
            r2 = cua.audit_world_utilization("aethergate_frontier", media)
            self.assertEqual(r2["merkle_cache"]["skip_ratio_pct"], 100.0)
            self.assertEqual(r2["merkle_cache"]["dirty_assets"], 0)

            # Live API handler returns 200 OK with full utilization proof
            code, pay = api.handle_cerebuild_utilization({"world_id": "aethergate_frontier"}, media_dir=media)
            self.assertEqual(code, 200)
            self.assertTrue(pay["passed"])
            self.assertEqual(pay["total_orphans"], 0)
            self.assertEqual(pay["min_utilization_coverage_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
