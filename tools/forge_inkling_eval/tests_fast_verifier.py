"""Unit & integration tests for Pillar E (#41-#45) fast verification suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fast_verifier as fv  # noqa: E402


class TestAstFailFastSelector(unittest.TestCase):
    def test_41_maps_modified_and_transitive_symbols_to_test_functions(self) -> None:
        old_src = (
            "def _scale(x):\n"
            "    return x * 2\n\n"
            "def compute(x):\n"
            "    return _scale(x) + 1\n\n"
            "def unrelated(y):\n"
            "    return y - 5\n"
        )
        new_src = old_src.replace("return x * 2", "return x * 3")
        test_src = (
            "def test_compute():\n"
            "    assert compute(4) == 9\n\n"
            "def test_unrelated():\n"
            "    assert unrelated(10) == 5\n"
        )
        sel = fv.select_affected_tests(old_src, new_src, test_src)
        self.assertIn("_scale", sel.modified_symbols)
        self.assertIn("compute", sel.transitive_symbols)
        self.assertEqual(sel.affected_test_names, ["test_compute"])
        self.assertEqual(sel.unaffected_test_names, ["test_unrelated"])
        self.assertTrue(sel.has_affected)
        self.assertFalse(sel.fallback_full)

    def test_41_maps_top_level_assertions_and_unittest_methods(self) -> None:
        old_src = (
            "class Calc:\n"
            "    def add(self, a, b): return a + b\n"
            "    def mul(self, a, b): return a * b\n"
            "def alpha(x): return x + 1\n"
            "def beta(x): return x + 2\n"
        )
        new_src = old_src.replace("def alpha(x): return x + 1", "def alpha(x): return x + 10")
        test_asserts = (
            "assert alpha(1) == 2\n"
            "assert beta(1) == 3\n"
        )
        sel = fv.select_affected_tests(old_src, new_src, test_asserts)
        self.assertEqual(sel.affected_assertion_lines, [1])
        self.assertEqual(sel.unaffected_assertion_lines, [2])

        test_ut = (
            "import unittest\n"
            "class CalcTests(unittest.TestCase):\n"
            "    def test_alpha(self):\n"
            "        self.assertEqual(alpha(1), 11)\n"
            "    def test_beta(self):\n"
            "        self.assertEqual(beta(1), 3)\n"
        )
        sel_ut = fv.select_affected_tests(old_src, new_src, test_ut)
        self.assertEqual(sel_ut.affected_test_names, ["CalcTests.test_alpha"])
        self.assertEqual(sel_ut.unaffected_test_names, ["CalcTests.test_beta"])

        with fv.WarmPythonWorkerPool(pool_size=2) as pool:
            res = fv.run_fail_fast_tests(old_src, new_src, test_ut, pool=pool)
            self.assertTrue(res["passed"])
            self.assertEqual(res["stage"], "full_after_affected")

    def test_41_fail_fast_skips_slow_unaffected_tests(self) -> None:
        old_src = (
            "def fast_fn(x):\n"
            "    return x + 1\n\n"
            "def slow_fn():\n"
            "    import time\n"
            "    time.sleep(0.15)\n"
            "    return 42\n"
        )
        new_src = old_src.replace("return x + 1", "return x - 1")
        test_src = (
            "def test_slow():\n"
            "    assert slow_fn() == 42\n\n"
            "def test_fast():\n"
            "    assert fast_fn(5) == 6\n"
        )
        with fv.WarmPythonWorkerPool(pool_size=2) as pool:
            pool.evaluate("x = 1", "assert x == 1")
            res = fv.run_fail_fast_tests(old_src, new_src, test_src, pool=pool)
            self.assertFalse(res["passed"])
            self.assertEqual(res["stage"], "affected_fail_fast")
            self.assertTrue(res["skipped_remaining"])
            # Should fail well before the 150ms slow_fn could ever execute.
            self.assertLess(res["total_ms"], 50.0)


class TestTmpfsScratchOverlay(unittest.TestCase):
    def test_42_tmpfs_health_and_overlay_isolation_with_guaranteed_cleanup(self) -> None:
        health = fv.check_tmpfs_health("/tmp", min_free_gb=1.0)
        self.assertTrue(health["is_tmpfs"], f"expected /tmp to be tmpfs: {health}")
        self.assertTrue(health["has_ample_headroom"], f"low headroom: {health}")
        self.assertGreater(health["free_gb"], 1.0)

        mgr = fv.TmpfsScratchOverlay(base_dir=fv.DEFAULT_TMPFS_OVERLAY_ROOT, min_free_gb=1.0, require_tmpfs=True)

        # Create a template directory inside tmpfs to test both reflink/auto and hardlink modes.
        with tempfile.TemporaryDirectory(prefix="axon-tpl-", dir="/tmp") as tpl_str:
            tpl = Path(tpl_str)
            (tpl / "src").mkdir()
            (tpl / "src" / "main.py").write_text("print('hello')\n", encoding="utf-8")

            # 1. Auto/reflink overlay + cleanup on normal exit
            with mgr.acquire("../../evil-cand", template_dir=tpl, mode="auto") as scratch:
                self.assertTrue(scratch.is_dir())
                self.assertEqual(scratch.parent, fv.DEFAULT_TMPFS_OVERLAY_ROOT)
                self.assertEqual((scratch / "src" / "main.py").read_text(encoding="utf-8"), "print('hello')\n")
                (scratch / "src" / "main.py").write_text("mutated\n", encoding="utf-8")
                # Template must remain untouched
                self.assertEqual((tpl / "src" / "main.py").read_text(encoding="utf-8"), "print('hello')\n")
                captured_path = scratch
            self.assertFalse(captured_path.exists())

            # 2. Hardlink overlay + guaranteed cleanup even on exception
            captured_err_path = None
            with self.assertRaises(RuntimeError):
                with mgr.acquire("cand-hardlink", template_dir=tpl, mode="hardlink") as scratch2:
                    captured_err_path = scratch2
                    self.assertTrue((scratch2 / "src" / "main.py").is_file())
                    raise RuntimeError("boom")
            assert captured_err_path is not None
            self.assertFalse(captured_err_path.exists())
            self.assertEqual(mgr.active_count(), 0)

    def test_42_headroom_guard_refuses_impossible_requirement(self) -> None:
        mgr = fv.TmpfsScratchOverlay(base_dir=fv.DEFAULT_TMPFS_OVERLAY_ROOT, min_free_gb=999999.0)
        with self.assertRaises(RuntimeError):
            mgr.create_overlay("too-big")


class TestMicroVmCargoCache(unittest.TestCase):
    def test_43_deterministic_manifest_and_sccache_env_generation(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        m1 = fv.prepare_microvm_cargo_cache(workspace_root=repo_root)
        m2 = fv.prepare_microvm_cargo_cache(workspace_root=repo_root)

        self.assertEqual(m1["schema"], "axon.fast-verifier.microvm-cargo-cache/1")
        self.assertEqual(m1["deterministic_manifest_sha256"], m2["deterministic_manifest_sha256"])
        self.assertEqual(m1["guest_env"]["CARGO_NET_OFFLINE"], "true")
        self.assertEqual(m1["guest_env"]["CARGO_TARGET_DIR"], "/tmp/axon-vm-fast/cargo-target")
        self.assertIsNotNone(m1["cargo_lock_sha256"])
        self.assertIsNotNone(m1["host_detection"]["cargo_bin"])
        self.assertTrue(m1["target_template_ready"])
        self.assertGreater(m1["host_detection"]["debug_rlib_count"], 0)

        # Verify sccache-enabled deterministic env + manifest writing
        with tempfile.TemporaryDirectory(prefix="axon-snap-", dir="/tmp") as td:
            m_sc = fv.prepare_microvm_cargo_cache(
                workspace_root=repo_root,
                snapshot_dir=td,
                write_manifest=True,
                force_sccache_path="/usr/local/bin/sccache",
            )
            self.assertTrue(m_sc["sccache_available"])
            self.assertEqual(m_sc["guest_env"]["RUSTC_WRAPPER"], "/usr/local/bin/sccache")
            self.assertEqual(m_sc["guest_env"]["CARGO_INCREMENTAL"], "0")
            self.assertTrue(Path(m_sc["written_files"]["manifest_path"]).is_file())
            env_sh = Path(m_sc["written_files"]["guest_env_sh"]).read_text(encoding="utf-8")
            self.assertIn("export RUSTC_WRAPPER='/usr/local/bin/sccache'", env_sh)
            self.assertIn("export CARGO_NET_OFFLINE='true'", env_sh)


class TestWarmPythonWorkerPool(unittest.TestCase):
    def test_44_pool_of_4_isolation_timeout_crash_recovery_and_benchmark(self) -> None:
        with fv.WarmPythonWorkerPool(pool_size=4) as pool:
            pids = pool.worker_pids()
            self.assertEqual(len(pids), 4)
            self.assertEqual(len(set(pids)), 4)

            # 1. Print output must not corrupt JSON-line pipe, and globals must not leak
            r1 = pool.evaluate(
                "LEAKED_GLOBAL = 999\nprint('noisy stdout line\\n{\"fake\": 1}')\ndef f(x): return x * 2",
                "assert f(21) == 42",
            )
            self.assertTrue(r1.passed, r1)
            self.assertIn("noisy stdout line", r1.stdout)

            # Verify no leakage across all 4 workers
            leak_checks = pool.evaluate_batch(
                [("", "assert 'LEAKED_GLOBAL' not in globals()")] * 8
            )
            self.assertTrue(all(r.passed for r in leak_checks))

            # 2. Timeout isolation kills and restarts worker cleanly
            t_res = pool.evaluate(
                "def hang():\n    while True:\n        pass",
                "hang()",
                timeout_s=0.15,
            )
            self.assertFalse(t_res.passed)
            self.assertTrue(t_res.timed_out)
            self.assertEqual(t_res.error_type, "TimeoutError")
            self.assertGreaterEqual(pool.stats()["total_restarts"], 1)

            # 3. Crash isolation (`os._exit`) restarts worker cleanly
            c_res = pool.evaluate("import os\nos._exit(7)", "assert True", timeout_s=2.0)
            self.assertFalse(c_res.passed)
            self.assertTrue(c_res.worker_crashed)

            # 4. Pool remains 100% healthy after timeout + crash
            after = pool.evaluate_batch([("def ok(x): return x + 1", "assert ok(1) == 2")] * 8)
            self.assertTrue(all(r.passed for r in after))
            self.assertEqual(len(set(pool.worker_pids())), 4)

    def test_44_benchmark_20_evals_warm_beats_cold(self) -> None:
        bench = fv.benchmark_warm_pool(n_evals=20, pool_size=4)
        self.assertTrue(bench["outputs_identical"])
        self.assertEqual(bench["evals"], 20)
        self.assertEqual(bench["pool_size"], 4)
        self.assertGreater(bench["speedup_seq_x"], 3.0)
        self.assertGreater(bench["speedup_parallel_x"], 3.0)


class TestStaticLintServeIntegration(unittest.TestCase):
    def test_45_forge_intel_serve_static_lint_rpc(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        binary = repo_root / "target" / "debug" / "forge-intel"
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            self.skipTest(f"forge-intel binary not built at {binary}")

        with tempfile.TemporaryDirectory(prefix="axon-lint-rpc-", dir="/tmp") as td:
            sock_path = Path(td) / "lint.sock"
            proc = subprocess.Popen(
                [str(binary), "serve", "--socket", str(sock_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if sock_path.exists():
                        break
                    time.sleep(0.01)
                self.assertTrue(sock_path.exists(), "forge-intel serve did not bind socket")

                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(5.0)
                    s.connect(str(sock_path))
                    with s.makefile("r", encoding="utf-8", newline="\n") as rf:
                        def call(payload: dict) -> dict:
                            wire = json.dumps({"op": "static_lint", "payload": payload}) + "\n"
                            s.sendall(wire.encode("utf-8"))
                            return json.loads(rf.readline())

                        py_bad = call({
                            "lang": "python",
                            "code": (
                                "KEY = 'sk-ant-secret123'\n"
                                "def f(x):\n"
                                "    try:\n"
                                "        return eval(x)\n"
                                "    except:\n"
                                "        while True:\n"
                                "            x = x\n"
                            ),
                        })
                        self.assertTrue(py_bad["ok"])
                        self.assertFalse(py_bad["result"]["clean"])
                        rule_ids = {f["rule_id"] for f in py_bad["result"]["findings"]}
                        self.assertTrue({
                            "secret.anthropic_key",
                            "unsafe_api.eval",
                            "bug.bare_except",
                            "bug.unbounded_while_true",
                        }.issubset(rule_ids))

                        rs_clean = call({
                            "lang": "rust",
                            "code": "// SAFETY: pointer is valid\nfn f(p: *const u8) -> u8 { unsafe { *p } }\n",
                        })
                        self.assertTrue(rs_clean["ok"])
                        self.assertTrue(rs_clean["result"]["clean"])
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if proc.stderr is not None:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
