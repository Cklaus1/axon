#!/usr/bin/env python3
"""Hermetic unit tests for Axon Toolchain Accelerator Shims (Phase 1).

Tests:
  a) Eligibility classifier (cc accepts/rejects various flag combinations)
  b) Transparent fallback preserves exact exit code and stdout/stderr
  c) Cache hit + JSONL receipt logging on a mock axon-metal executable
  d) Wrappers axon-cc, axon-rustc, axon-py, axon-ts exist and are executable
"""

import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest


# Resolve paths relative to this test file
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
SHIM_PY = os.path.join(TEST_DIR, "axon_shim.py")
WRAPPER_CC = os.path.join(TEST_DIR, "axon-cc")
WRAPPER_RUSTC = os.path.join(TEST_DIR, "axon-rustc")
WRAPPER_PY = os.path.join(TEST_DIR, "axon-py")
WRAPPER_TS = os.path.join(TEST_DIR, "axon-ts")


class TestEligibilityClassifier(unittest.TestCase):
    """Test (a): the cc eligibility classifier."""

    def _classify(self, argv):
        """Run the shim in cc mode with a non-existent real cc to test eligibility.
        If the shim falls through to exec, the process fails with rc=127.
        If the shim rejects (disqualifying flag), it also execs the real cc (rc=127).
        We use a mock axon-metal that always fails, so we can distinguish
        'rejected by classifier' from 'attempted but failed' by checking
        whether axon-metal was invoked."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a mock axon-metal that logs its invocation
            mock_bin = os.path.join(tmpdir, "axon-metal")
            invocation_log = os.path.join(tmpdir, "invocations.log")
            with open(mock_bin, "w") as f:
                f.write(f"""#!/bin/sh
echo "$@" >> "{invocation_log}"
exit 1
""")
            os.chmod(mock_bin, 0o755)

            # Create a dummy .c file
            c_file = os.path.join(tmpdir, "test.c")
            with open(c_file, "w") as f:
                f.write("int main() { return 0; }\n")

            env = os.environ.copy()
            env["AXON_METAL_BIN"] = mock_bin
            env["AXON_SHIM_REAL_CC"] = "/bin/true"  # always succeeds
            env["AXON_SHIM_CACHE_DIR"] = os.path.join(tmpdir, "cache")

            # Build argv with absolute path to .c file
            full_argv = [SHIM_PY, "cc"] + [a.replace("test.c", c_file) for a in argv]
            result = subprocess.run(
                full_argv,
                capture_output=True, text=True, env=env, timeout=10,
            )

            # Check if axon-metal was invoked
            metal_invoked = os.path.isfile(invocation_log)
            invoked_args = ""
            if metal_invoked:
                with open(invocation_log) as f:
                    invoked_args = f.read().strip()

            return result, metal_invoked, invoked_args

    def test_accepts_basic_compile(self):
        """-O3 -c foo.c -o foo.o should be accepted (attempt axon-metal)."""
        result, metal_invoked, _ = self._classify(["-O3", "-c", "test.c", "-o", "foo.o"])
        # axon-metal should have been invoked (even though it fails, fallback kicks in)
        self.assertTrue(metal_invoked,
                        f"axon-metal should be invoked for eligible compile, "
                        f"stdout={result.stdout!r}, stderr={result.stderr!r}")
        self.assertIn("build-obj", _)

    def test_rejects_debug_flag(self):
        """-g should be rejected (disqualifying flag)."""
        result, metal_invoked, _ = self._classify(["-g", "-c", "test.c", "-o", "foo.o"])
        self.assertFalse(metal_invoked,
                         f"axon-metal should NOT be invoked for -g, "
                         f"invoked_args={_!r}")

    def test_rejects_fpoc(self):
        """-fPIC should be rejected."""
        result, metal_invoked, _ = self._classify(["-fPIC", "-c", "test.c", "-o", "foo.o"])
        self.assertFalse(metal_invoked,
                         f"axon-metal should NOT be invoked for -fPIC, "
                         f"invoked_args={_!r}")

    def test_rejects_fsanitize(self):
        """-fsanitize=address should be rejected."""
        result, metal_invoked, _ = self._classify(
            ["-fsanitize=address", "-c", "test.c", "-o", "foo.o"])
        self.assertFalse(metal_invoked,
                         f"axon-metal should NOT be invoked for -fsanitize=address, "
                         f"invoked_args={_!r}")

    def test_rejects_md_flag(self):
        """-MD should be rejected."""
        result, metal_invoked, _ = self._classify(["-MD", "-c", "test.c", "-o", "foo.o"])
        self.assertFalse(metal_invoked,
                         f"axon-metal should NOT be invoked for -MD, "
                         f"invoked_args={_!r}")

    def test_rejects_multiple_c_inputs(self):
        """Multiple .c inputs should be rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            c1 = os.path.join(tmpdir, "a.c")
            c2 = os.path.join(tmpdir, "b.c")
            for p in (c1, c2):
                with open(p, "w") as f:
                    f.write("int main() { return 0; }\n")

            mock_bin = os.path.join(tmpdir, "axon-metal")
            invocation_log = os.path.join(tmpdir, "invocations.log")
            with open(mock_bin, "w") as f:
                f.write(f"""#!/bin/sh
echo "$@" >> "{invocation_log}"
exit 1
""")
            os.chmod(mock_bin, 0o755)

            env = os.environ.copy()
            env["AXON_METAL_BIN"] = mock_bin
            env["AXON_SHIM_REAL_CC"] = "/bin/true"
            env["AXON_SHIM_CACHE_DIR"] = os.path.join(tmpdir, "cache")

            result = subprocess.run(
                [SHIM_PY, "cc", "-c", c1, c2, "-o", "foo.o"],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertFalse(os.path.isfile(invocation_log),
                             "axon-metal should NOT be invoked for multiple .c inputs")

    def test_rejects_no_c_flag(self):
        """Missing -c should be rejected."""
        result, metal_invoked, _ = self._classify(["test.c", "-o", "foo.o"])
        self.assertFalse(metal_invoked,
                         "axon-metal should NOT be invoked without -c flag")


class TestTransparentFallback(unittest.TestCase):
    """Test (b): transparent fallback preserves exact exit code and stdout/stderr."""

    def test_fallback_preserves_rc_when_metal_absent(self):
        """When axon-metal is absent, fallback to real cc preserves rc."""
        with tempfile.TemporaryDirectory() as tmpdir:
            c_file = os.path.join(tmpdir, "test.c")
            with open(c_file, "w") as f:
                f.write("int main() { return 42; }\n")

            # Use a fake "real cc" that outputs specific text and exits with specific rc
            fake_cc = os.path.join(tmpdir, "fake_cc")
            with open(fake_cc, "w") as f:
                f.write("""#!/bin/sh
echo "fake cc stdout"
echo "fake cc stderr" >&2
exit 7
""")
            os.chmod(fake_cc, 0o755)

            env = os.environ.copy()
            env["AXON_METAL_BIN"] = "/nonexistent/axon-metal"
            env["AXON_SHIM_REAL_CC"] = fake_cc
            env["AXON_SHIM_CACHE_DIR"] = os.path.join(tmpdir, "cache")

            result = subprocess.run(
                [SHIM_PY, "cc", "-c", c_file, "-o", "out.o"],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertEqual(result.returncode, 7,
                             f"Expected rc=7, got {result.returncode}")
            self.assertIn("fake cc stdout", result.stdout)
            self.assertIn("fake cc stderr", result.stderr)

    def test_fallback_preserves_rc_when_metal_fails(self):
        """When axon-metal returns non-zero, fallback to real cc preserves rc."""
        with tempfile.TemporaryDirectory() as tmpdir:
            c_file = os.path.join(tmpdir, "test.c")
            with open(c_file, "w") as f:
                f.write("int main() { return 0; }\n")

            # Mock axon-metal that always fails
            mock_bin = os.path.join(tmpdir, "axon-metal")
            with open(mock_bin, "w") as f:
                f.write("""#!/bin/sh
echo "metal error" >&2
exit 1
""")
            os.chmod(mock_bin, 0o755)

            # Fake real cc that outputs specific text
            fake_cc = os.path.join(tmpdir, "fake_cc")
            with open(fake_cc, "w") as f:
                f.write("""#!/bin/sh
echo "cc fallback stdout"
echo "cc fallback stderr" >&2
exit 3
""")
            os.chmod(fake_cc, 0o755)

            env = os.environ.copy()
            env["AXON_METAL_BIN"] = mock_bin
            env["AXON_SHIM_REAL_CC"] = fake_cc
            env["AXON_SHIM_CACHE_DIR"] = os.path.join(tmpdir, "cache")

            result = subprocess.run(
                [SHIM_PY, "cc", "-c", c_file, "-o", "out.o"],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertEqual(result.returncode, 3,
                             f"Expected rc=3, got {result.returncode}")
            self.assertIn("cc fallback stdout", result.stdout)
            self.assertIn("cc fallback stderr", result.stderr)


class TestCacheAndReceipts(unittest.TestCase):
    """Test (c): cache hit + JSONL receipt logging on a mock axon-metal."""

    def test_cache_hit_and_receipt_logging(self):
        """First call populates cache, second call hits cache, receipts are logged."""
        with tempfile.TemporaryDirectory() as tmpdir:
            c_file = os.path.join(tmpdir, "test.c")
            with open(c_file, "w") as f:
                f.write("int helper() { return 42; }\n")

            cache_dir = os.path.join(tmpdir, "cache")
            receipt_log = os.path.join(tmpdir, "receipts.jsonl")
            out_file = os.path.join(tmpdir, "out.o")

            # Mock axon-metal that succeeds and writes a fake .o
            mock_bin = os.path.join(tmpdir, "axon-metal")
            with open(mock_bin, "w") as f:
                f.write(f"""#!/bin/sh
# Parse -o argument and write a fake ELF .o
OUT=""
PREV=""
for arg in "$@"; do
    if [ "$PREV" = "-o" ]; then
        OUT="$arg"
    fi
    PREV="$arg"
done
if [ -n "$OUT" ]; then
    printf '\\x7fELF\\x02\\x01\\x01\\x00' > "$OUT"
fi
echo '{{"schema":"axon.metal.build_obj/1","backend":"axon_metal_v15"}}'
exit 0
""")
            os.chmod(mock_bin, 0o755)

            env = os.environ.copy()
            env["AXON_METAL_BIN"] = mock_bin
            env["AXON_SHIM_REAL_CC"] = "/bin/true"
            env["AXON_SHIM_CACHE_DIR"] = cache_dir
            env["AXON_SHIM_RECEIPT_LOG"] = receipt_log

            # First call: should invoke axon-metal, populate cache
            result1 = subprocess.run(
                [SHIM_PY, "cc", "-c", c_file, "-o", out_file],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertEqual(result1.returncode, 0,
                             f"First call failed: {result1.stderr}")

            # Verify cache was populated
            src_hash = hashlib.sha256(
                b"int helper() { return 42; }\n").hexdigest()
            cache_path = os.path.join(cache_dir, src_hash)
            self.assertTrue(os.path.isfile(cache_path),
                            f"Cache file not found at {cache_path}")

            # Second call: should hit cache
            os.remove(out_file)
            result2 = subprocess.run(
                [SHIM_PY, "cc", "-c", c_file, "-o", out_file],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertEqual(result2.returncode, 0,
                             f"Second call failed: {result2.stderr}")
            self.assertTrue(os.path.isfile(out_file),
                            "Output file should exist after cache hit")

            # Verify receipt log
            self.assertTrue(os.path.isfile(receipt_log),
                            "Receipt log should exist")
            with open(receipt_log) as f:
                lines = f.readlines()
            self.assertGreaterEqual(len(lines), 2,
                                    "Should have at least 2 receipt entries")

            # First receipt: intercepted, not cache hit
            first = json.loads(lines[0])
            self.assertEqual(first["mode"], "cc")
            self.assertTrue(first["intercepted"])
            self.assertEqual(first["backend"], "axon_metal_v15")
            self.assertFalse(first["cache_hit"])
            self.assertEqual(first["rc"], 0)

            # Second receipt: intercepted, cache hit
            second = json.loads(lines[1])
            self.assertEqual(second["mode"], "cc")
            self.assertTrue(second["intercepted"])
            self.assertTrue(second["cache_hit"])
            self.assertEqual(second["rc"], 0)


class TestWrappersExist(unittest.TestCase):
    """Test (d): wrappers exist and are executable."""

    def test_axon_cc_exists_and_executable(self):
        self.assertTrue(os.path.isfile(WRAPPER_CC),
                        f"axon-cc not found at {WRAPPER_CC}")
        self.assertTrue(os.access(WRAPPER_CC, os.X_OK),
                        f"axon-cc is not executable")

    def test_axon_rustc_exists_and_executable(self):
        self.assertTrue(os.path.isfile(WRAPPER_RUSTC),
                        f"axon-rustc not found at {WRAPPER_RUSTC}")
        self.assertTrue(os.access(WRAPPER_RUSTC, os.X_OK),
                        f"axon-rustc is not executable")

    def test_axon_py_exists_and_executable(self):
        self.assertTrue(os.path.isfile(WRAPPER_PY),
                        f"axon-py not found at {WRAPPER_PY}")
        self.assertTrue(os.access(WRAPPER_PY, os.X_OK),
                        f"axon-py is not executable")

    def test_axon_ts_exists_and_executable(self):
        self.assertTrue(os.path.isfile(WRAPPER_TS),
                        f"axon-ts not found at {WRAPPER_TS}")
        self.assertTrue(os.access(WRAPPER_TS, os.X_OK),
                        f"axon-ts is not executable")

    def test_shim_py_exists_and_executable(self):
        self.assertTrue(os.path.isfile(SHIM_PY),
                        f"axon_shim.py not found at {SHIM_PY}")
        self.assertTrue(os.access(SHIM_PY, os.X_OK),
                        f"axon_shim.py is not executable")


class TestRustcPassthrough(unittest.TestCase):
    """Test that rustc mode is a pure passthrough."""

    def test_rustc_passthrough(self):
        """rustc mode should transparently exec the real rustc."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_rustc = os.path.join(tmpdir, "fake_rustc")
            with open(fake_rustc, "w") as f:
                f.write("""#!/bin/sh
echo "rustc called with: $@"
exit 5
""")
            os.chmod(fake_rustc, 0o755)

            env = os.environ.copy()
            env["AXON_SHIM_REAL_RUSTC"] = fake_rustc
            env["AXON_SHIM_CACHE_DIR"] = os.path.join(tmpdir, "cache")

            result = subprocess.run(
                [SHIM_PY, "rustc", "--edition", "2021", "main.rs"],
                capture_output=True, text=True, env=env, timeout=10,
            )
            self.assertEqual(result.returncode, 5)
            self.assertIn("rustc called with:", result.stdout)


if __name__ == "__main__":
    unittest.main()