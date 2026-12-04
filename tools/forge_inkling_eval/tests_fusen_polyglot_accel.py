#!/usr/bin/env python3
"""Comprehensive tests for `fusen_polyglot_accel.py` and its `fusen_router.py` hook.

Verifies:
  1. WrongAcc == 0 exact equivalence across 1,000+ diverse prompts & model IDs
     for both `axon-polyglot` ctypes `.so` and zero-copy CPython C-API `.so`.
  2. Real wall-clock speedup over the pure-Python regex reference.
  3. Clean, zero-error automatic Python fallback (both via `FUSEN_DISABLE_POLYGLOT_ACCEL=1`
     and when compilers are unavailable).
  4. SHA-256 cache miss -> cache hit reuse in a fresh cache directory.
  5. Exact checksum equivalence (`93c779f816e9132e`) with `axon_selfbench` v0 baseline.
"""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_polyglot_accel as fpa  # noqa: E402
import fusen_router as fr  # noqa: E402


_SYSTEMS_WORDS = [
    "compiler", "llvm", "rustc", "axon", "kernel", "cuda", "blackwell", "sm120",
    "nvfp4", "security", "exploit", "vulnerability", "pentest", "harness", "micode",
    "rsi", "editswap", "weightlab", "loopgate", "fusen", "reverse engineering",
    "reverse-engineering", "reverse -  engineering", "reverse---engineering",
    "syscall", "ebpf", "assembly", "wasm",
]

_WEB_WORDS = [
    "react", "next.js", "nextjs", "css", "html", "tailwind", "vue", "svelte",
    "frontend", "landing page", "landing  \t page", "express", "fastapi", "django",
    "crud", "rest api", "rest\napi", "dashboard", "ui component", "ui\tcomponent",
    "typescript app", "sql query", "sql  query",
]

_TRICKY_NON_MATCHES = [
    "my_kernel", "kernel2", "precompiler", "react_app", "next..js", "next.js_v2",
    "html5", "css3", "reverse-kernel_x", "sql_query", "rest-api", "ui-component",
    "landing-page", "typescript-app", "wasm32", "cudart", "llvmlite", "fusen2",
    "reverseengineering", "my_reverse-engineering", "reverse-engineering2",
]

_FILLER_WORDS = [
    "implement", "optimize", "refactor", "summarize", "readme", "buffer", "atomic",
    "quicksort", "diff", "avx2", "simd", "matrix", "pipeline", "telemetry", "cache",
    "latency", "throughput", "benchmark", "worker", "queue", "parser", "metric",
]

_MODEL_IDS = [
    "", None, "   ", "fusen", "FUSEN", "  fusen  ", "\tclaude-fusen\n",
    "fusen-fast", "claude-fusen-fast", "FUSEN-MAX", "claude-fusen-max",
    "fusen-local", "claude-fusen-local", "fusen-decision", "claude-fusen-decision",
    "fusen-plan", "claude-fusen-plan", "fusen-unknown", "fusen-fast-2",
    "gemini", "claude-gemini", "gemini-pro", "gemini-flash",
    "gemini-2.5-pro", "gemini-2.5-flash", "claude-gemini-2.5-pro",
    "claude-gemini-2.5-flash", "CLAUDE-GEMINI-FLASH", "gemini-2.5-ultra",
    "gemini-3.0-pro", "cere-fusen:auto", "cere-fusen:fast", "cere-fusen:deep",
    "cere-t4-default", "cere-fusen:gear3", "claude-sonnet-5-5",
    "fusen-fast\n", "\x1cfusen-max\x1f", "fusen-fast\nextra",
    "café-fusen", "gemini-pro-🚀",
]


def _generate_1000_prompts(seed: int = 20261204) -> list[str]:
    rng = random.Random(seed)
    prompts: list[str] = [
        "",
        "   ",
        "What is the capital of France?",
        "Implement a lock-free ring buffer in Rust with atomic Acquire/Release ordering",
        "Fix the SQL query injection bug in auth/login.py line 42",
        "Prove that quicksort worst-case comparisons equal n*(n-1)/2",
        "Summarize the diff in README.md",
        "Optimize AVX2 SIMD dot product loop for FP64 mel filterbanks",
        "Check café résumé kernel exploit with naïve unicode 🚀",
        "Check café résumé tailwind css with naïve unicode 🎨",
        "Check café résumé plain text without keywords 日本語",
        "reverse-engineering and react dashboard tie",
        "next.js + reverse - kernel (systems wins)",
    ]
    # Add every single keyword and tricky non-match verbatim and with varied case/punctuation
    for kw in _SYSTEMS_WORDS + _WEB_WORDS + _TRICKY_NON_MATCHES:
        prompts.append(kw)
        prompts.append(f"Please inspect ({kw.upper()}) right now!")
        prompts.append(f"prefix_{kw}_suffix")

    # Fill up to 1,050 diverse synthetic prompts
    while len(prompts) < 1050:
        n_words = rng.randint(3, 28)
        words = [rng.choice(_FILLER_WORDS) for _ in range(n_words)]
        bucket = rng.random()
        if bucket < 0.25:
            kw = rng.choice(_SYSTEMS_WORDS)
            if rng.random() < 0.5:
                kw = kw.upper()
            words.insert(rng.randint(0, len(words)), kw)
        elif bucket < 0.50:
            kw = rng.choice(_WEB_WORDS)
            if rng.random() < 0.5:
                kw = kw.title()
            words.insert(rng.randint(0, len(words)), kw)
        elif bucket < 0.65:
            # Tie case: both systems and web
            words.insert(rng.randint(0, len(words)), rng.choice(_WEB_WORDS))
            words.insert(rng.randint(0, len(words)), rng.choice(_SYSTEMS_WORDS))
        elif bucket < 0.80:
            words.insert(rng.randint(0, len(words)), rng.choice(_TRICKY_NON_MATCHES))
        sep = rng.choice([" ", "  ", "\n", " - ", ", ", "; "])
        body = sep.join(words)
        if rng.random() < 0.15:
            body += f"\n```c\nint x = {rng.randint(0, 9999)};\n```"
        prompts.append(body)
    return prompts


class TestFusenPolyglotAccel(unittest.TestCase):
    def test_wrong_acc_zero_1000_prompts_both_native_backends(self) -> None:
        accel = fpa.get_default_accel()
        self.assertTrue(
            accel.is_accelerated(),
            f"Expected native acceleration, got fallback: {accel.status_dict()}",
        )
        self.assertIsNotNone(accel.polyglot_so_path)
        self.assertTrue(accel.polyglot_so_path.is_file())

        # 1. Exact mode parsing across all edge cases (both ctypes and primary pyext)
        wrong_acc = 0
        for mid in _MODEL_IDS:
            ref = fpa.parse_fusen_mode_py(mid)
            got_primary = accel.parse_fusen_mode(mid)
            got_ctypes = accel.parse_fusen_mode_ctypes(mid)
            if got_primary != ref or got_ctypes != ref:
                wrong_acc += 1
                self.fail(
                    f"mode mismatch for {mid!r}: ref={ref!r}, primary={got_primary!r}, ctypes={got_ctypes!r}"
                )

        # 2. Exact domain classification & complexity scoring across 1,050 diverse prompts
        prompts = _generate_1000_prompts()
        self.assertGreaterEqual(len(prompts), 1000)
        for idx, p in enumerate(prompts):
            ref_dom = fpa.classify_escalation_domain_py(p)
            got_dom_primary = accel.classify_escalation_domain(p)
            got_dom_ctypes = accel.classify_escalation_domain_ctypes(p)
            if got_dom_primary != ref_dom or got_dom_ctypes != ref_dom:
                wrong_acc += 1
                self.fail(
                    f"domain mismatch at idx={idx} for {p!r}: "
                    f"ref={ref_dom!r}, primary={got_dom_primary!r}, ctypes={got_dom_ctypes!r}"
                )

            has_tools = (idx % 3 == 0)
            msg_count = (idx % 7) + 1
            ref_sc = fpa.score_complexity_py(p, has_tools, msg_count)
            got_sc_primary = accel.score_complexity(p, has_tools, msg_count)
            got_sc_ctypes = accel.score_complexity_ctypes(p, has_tools, msg_count)
            if abs(got_sc_primary - ref_sc) > 1e-12 or abs(got_sc_ctypes - ref_sc) > 1e-12:
                wrong_acc += 1
                self.fail(
                    f"score mismatch at idx={idx}: ref={ref_sc}, "
                    f"primary={got_sc_primary}, ctypes={got_sc_ctypes}"
                )

        self.assertEqual(wrong_acc, 0)

    def test_selfbench_baseline_checksum_identical(self) -> None:
        """Verify exact frozen v0 baseline digest `93c779f816e9132e` on axon_selfbench workload."""
        synth_models = [
            "cere-fusen:auto",
            "cere-fusen:fast",
            "cere-fusen:deep",
            "cere-t4-default",
            "cere-fusen:gear3",
        ]
        synth_prompts = [
            "Implement a lock-free ring buffer in Rust with atomic Acquire/Release ordering",
            "Fix the SQL query injection bug in auth/login.py line 42",
            "Prove that quicksort worst-case comparisons equal n*(n-1)/2",
            "Summarize the diff in README.md",
            "Optimize AVX2 SIMD dot product loop for FP64 mel filterbanks",
        ]
        reqs = [
            (synth_models[i % len(synth_models)], f"{synth_prompts[i % len(synth_prompts)]} #{i}")
            for i in range(1000)
        ]

        h_opt = hashlib.sha256()
        h_ref = hashlib.sha256()
        for m, p in reqs:
            h_opt.update(f"{fr.parse_fusen_mode(m)}:{fr.classify_escalation_domain(p)}\n".encode("utf-8"))
            h_ref.update(f"{fr._parse_fusen_mode_py(m)}:{fr._classify_escalation_domain_py(p)}\n".encode("utf-8"))

        self.assertEqual(h_opt.hexdigest()[:16], h_ref.hexdigest()[:16])
        self.assertEqual(h_opt.hexdigest()[:16], "93c779f816e9132e")

    def test_speedup_over_pure_python(self) -> None:
        accel = fpa.get_default_accel()
        self.assertTrue(accel.is_accelerated())
        prompts = _generate_1000_prompts()[:1000]
        models = ["claude-fusen", "fusen-fast", "gemini-2.5-pro", "cere-fusen:auto", "fusen-local"]
        reqs = [(models[i % len(models)], prompts[i]) for i in range(1000)]

        # Warmup
        for m, p in reqs[:50]:
            fpa.parse_fusen_mode_py(m)
            fpa.classify_escalation_domain_py(p)
            accel.parse_fusen_mode(m)
            accel.classify_escalation_domain(p)

        t0 = time.perf_counter()
        for m, p in reqs:
            fpa.parse_fusen_mode_py(m)
            fpa.classify_escalation_domain_py(p)
        py_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        for m, p in reqs:
            accel.parse_fusen_mode(m)
            accel.classify_escalation_domain(p)
        nat_ms = (time.perf_counter() - t1) * 1000.0

        speedup = py_ms / max(nat_ms, 1e-6)
        self.assertGreater(
            speedup,
            2.0,
            f"Expected >= 2.0x speedup over pure Python, got {speedup:.2f}x (py={py_ms:.3f}ms, native={nat_ms:.3f}ms)",
        )

    def test_cache_miss_then_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fusen_polyglot_cache_test_") as td:
            a1 = fpa.FusenPolyglotAccel(cache_dir=td)
            self.assertTrue(a1.is_accelerated())
            self.assertFalse(a1.polyglot_cache_hit)
            self.assertIsNotNone(a1.polyglot_so_path)
            self.assertTrue(a1.polyglot_so_path.is_file())
            if a1.pyext_so_path is not None:
                self.assertFalse(a1.pyext_cache_hit)
                self.assertTrue(a1.pyext_so_path.is_file())

            # Second load in same cache_dir MUST hit SHA-256 cache without recompiling
            a2 = fpa.FusenPolyglotAccel(cache_dir=td)
            self.assertTrue(a2.is_accelerated())
            self.assertTrue(a2.polyglot_cache_hit)
            self.assertEqual(a1.polyglot_so_path, a2.polyglot_so_path)
            if a2.pyext_so_path is not None:
                self.assertTrue(a2.pyext_cache_hit)
                self.assertEqual(a1.pyext_so_path, a2.pyext_so_path)

    def test_disable_env_and_compiler_unavailable_fallback(self) -> None:
        # 1. Explicit disable=True
        a_off = fpa.FusenPolyglotAccel(disable=True)
        self.assertFalse(a_off.is_accelerated())
        self.assertEqual(a_off.backend, "python_fallback")
        self.assertEqual(a_off.parse_fusen_mode("claude-fusen-max"), "max")
        self.assertEqual(a_off.classify_escalation_domain("audit the llvm kernel"), "systems_security_compiler")
        self.assertEqual(a_off.classify_escalation_domain("build a react dashboard"), "web_app_dev")

        # 2. Missing compilers -> silent graceful Python fallback with zero exceptions
        with tempfile.TemporaryDirectory(prefix="fusen_nocache_") as td, \
            mock.patch.object(fpa, "_find_polyglot_bin", return_value=None), \
            mock.patch.object(fpa, "_find_c_compiler", return_value=None):
            a_fb = fpa.FusenPolyglotAccel(cache_dir=td)
            self.assertFalse(a_fb.is_accelerated())
            self.assertEqual(a_fb.backend, "python_fallback")
            self.assertEqual(a_fb.parse_fusen_mode("gemini-2.5-flash"), "gemini-flash")
            self.assertEqual(a_fb.classify_escalation_domain("sql query fix"), "web_app_dev")
            self.assertEqual(a_fb.classify_escalation_domain("plain question"), "general")

        # 3. Subprocess import of fusen_router with FUSEN_DISABLE_POLYGLOT_ACCEL=1
        env = os.environ.copy()
        env["FUSEN_DISABLE_POLYGLOT_ACCEL"] = "1"
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(HERE)!r}); "
                    "import fusen_router as fr; "
                    "assert fr._POLYGLOT_ACCEL is None; "
                    "assert fr.parse_fusen_mode('claude-fusen-fast') == 'fast'; "
                    "assert fr.classify_escalation_domain('llvm kernel') == 'systems_security_compiler'; "
                    "print('OK')"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr}")
        self.assertIn("OK", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
