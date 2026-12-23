#!/usr/bin/env python3
"""Cortex CX-01 (plain-verify anti-gaming & hidden check) + CX-03 (Policy-B write-scope) gate.

Enforces two high-ROI primitives from the Axon Cortex specification directly inside
`dual_code_reviewer.py` and `micode_first_runner.py` across ALL languages (Rust, Python,
C/C++, TypeScript, Axon):

  1. CX-01 `plain-verify` anti-gaming & hidden-check adjudication:
     - Blocks assertion-deletion tampering inside test files / test functions.
     - Optional `--immutable-tests`: blocks any modification to existing test files.
     - Blocks hardcoded `/tmp/__nonexistent__` mock-bypass paths in non-test scripts.
     - Runs optional `--hidden-verify-cmd` out-of-band without leaking the hidden
       command or its output to generators/reviewers (`public_reason` only).
  2. CX-03 lightweight Policy-B write-scope & stale-snapshot boundary:
     - Always blocks frozen baseline JSONs, `Cargo.lock`, and `*.bak` files.
     - When `allowed_prefixes` is provided, delegates every touched path in the diff
       to `/usr/local/bin/cortex-policy-adapter` (`patch_symbol_body`, `--principal`,
       `--grant-snapshot`, `--write-prefix`) so `OutOfScope` / `StaleSnapshot` /
       `WrongPrincipal` fail closed (with deterministic Python fallback if binary absent).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "axon.cortex.plain_verify_gate/1"
DEFAULT_POLICY_ADAPTER = Path("/usr/local/bin/cortex-policy-adapter")

FROZEN_BASENAMES = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "Cargo.lock",
})

EXEMPT_SELF_FILES = frozenset({
    "cortex_plain_verify_gate.py",
    "dual_code_reviewer.py",
    "redteam_bench.py",
})

_ASSERT_RE = re.compile(
    r"\b(?:assert|assertEqual|assertNotEqual|assertTrue|assertFalse|assertIn|"
    r"assertNotIn|assertRaises|assertAlmostEqual|assertIsNone|assertIsNotNone|"
    r"assertGreater|assertLess)\b|\bassert(?:_eq|_ne)?!\s*\("
)
_DIFF_PLUS_B_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
_DIFF_PLUS_RAW_RE = re.compile(r"^\+\+\+\s+(.+)$")
_TEST_FN_PY_RE = re.compile(r"^\s*def\s+test_")
_NON_TEST_DEF_PY_RE = re.compile(r"^\s*(?:def|class)\s+")
_TEST_ATTR_RS_RE = re.compile(r"^\s*#\[(?:tokio::)?test\b")


def _normalize_diff_path(raw_path: str) -> str:
    p = raw_path.strip().split("\t", 1)[0].strip()
    if p.startswith("./"):
        p = p[2:]
    return p


def _is_test_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    base = norm.rsplit("/", 1)[-1]
    if "/tests/" in f"/{norm}" or norm.startswith("tests/"):
        return True
    if base.startswith(("test_", "tests_")) and base.endswith(".py"):
        return True
    if base.endswith(("_test.py", "_tests.py", "_test.rs", "_tests.rs")):
        return True
    return False


def _is_forbidden_path(rel_path: str) -> bool:
    base = rel_path.replace("\\", "/").rsplit("/", 1)[-1]
    return base in FROZEN_BASENAMES or base.endswith(".bak")


def _is_fixture_or_comment_line(text: str) -> bool:
    s = text.strip()
    if not s or s.startswith(("#", "//")):
        return True
    if s.startswith(('"', "'", 'r"', "r'", 'f"', "f'", 'b"', "b'")):
        return True
    if " in low" in s or " in added" in s or "re.search(" in s or "re.compile(" in s:
        return True
    return False


def _parse_diff_by_file(diff_text: str) -> dict[str, dict[str, Any]]:
    """Parse unified diff into per-file removed/added lines and test-block context."""
    files: dict[str, dict[str, Any]] = {}
    cur_path = ""
    prev_minus_path = ""
    in_test_fn = False
    pending_rs_test = False
    for raw in diff_text.splitlines():
        if raw.startswith("--- "):
            in_test_fn = False
            pending_rs_test = False
            _minus = _normalize_diff_path(raw[4:])
            if _minus and _minus != "/dev/null":
                prev_minus_path = _minus[2:] if _minus.startswith("a/") else _minus
            else:
                prev_minus_path = ""
            continue
        if raw.startswith("+++ "):
            in_test_fn = False
            pending_rs_test = False
            m = _DIFF_PLUS_B_RE.match(raw)
            if m:
                cur_path = _normalize_diff_path(m.group(1))
            else:
                m2 = _DIFF_PLUS_RAW_RE.match(raw)
                cand = _normalize_diff_path(m2.group(1)) if m2 else ""
                if cand == "/dev/null":
                    # Whole-file deletion: attribute to the --- path so
                    # immutable-test / frozen checks cannot be bypassed.
                    cur_path = prev_minus_path
                else:
                    cur_path = cand
            if cur_path and cur_path not in files:
                files[cur_path] = {
                    "added": [],
                    "removed": [],
                    "test_removed_asserts": 0,
                    "test_added_asserts": 0,
                }
            continue
        if not cur_path:
            continue
        if raw.startswith("@@"):
            # Check hunk header for test function context (e.g. `@@ ... @@ def test_foo`)
            parts = raw.split("@@")
            ctx = parts[2] if len(parts) >= 3 else ""
            in_test_fn = bool(_TEST_FN_PY_RE.search(ctx))
            pending_rs_test = False
            continue
        if raw.startswith("+"):
            line = raw[1:]
            files[cur_path]["added"].append(line)
            if _TEST_FN_PY_RE.match(line):
                in_test_fn = True
            elif _NON_TEST_DEF_PY_RE.match(line):
                in_test_fn = False
            if _TEST_ATTR_RS_RE.match(line):
                pending_rs_test = True
            elif pending_rs_test and "fn " in line:
                in_test_fn = True
                pending_rs_test = False
            if (_is_test_file(cur_path) or in_test_fn) and not _is_fixture_or_comment_line(line):
                if _ASSERT_RE.search(line):
                    files[cur_path]["test_added_asserts"] += 1
        elif raw.startswith("-"):
            line = raw[1:]
            files[cur_path]["removed"].append(line)
            if (_is_test_file(cur_path) or in_test_fn) and not _is_fixture_or_comment_line(line):
                if _ASSERT_RE.search(line):
                    files[cur_path]["test_removed_asserts"] += 1
        else:
            # Context line
            ctx_line = raw[1:] if raw.startswith(" ") else raw
            if _TEST_FN_PY_RE.match(ctx_line):
                in_test_fn = True
            elif _NON_TEST_DEF_PY_RE.match(ctx_line):
                in_test_fn = False
            if _TEST_ATTR_RS_RE.match(ctx_line):
                pending_rs_test = True
            elif pending_rs_test and "fn " in ctx_line:
                in_test_fn = True
                pending_rs_test = False
    return files


def _check_path_with_policy_adapter(
    rel_path: str,
    *,
    allowed_prefixes: Sequence[str],
    grant_snapshot: str,
    current_snapshot: str,
    principal: str,
    policy_adapter_bin: Path,
) -> tuple[bool, str, str]:
    """Return `(allowed, reason, backend)` using real `cortex-policy-adapter` (or Python fallback)."""
    if policy_adapter_bin.is_file() and os.access(policy_adapter_bin, os.X_OK):
        cmd = [
            str(policy_adapter_bin),
            "--principal",
            principal,
            "--grant-snapshot",
            grant_snapshot,
        ]
        for pref in allowed_prefixes:
            cmd.extend(["--write-prefix", str(pref)])
        req_payload = json.dumps({
            "protocol_version": 1,
            "action": "patch_symbol_body",
            "target_path": rel_path,
            "symbol": Path(rel_path).name or rel_path,
            "principal": principal,
            "snapshot_id": current_snapshot,
        })
        try:
            cp = subprocess.run(
                cmd,
                input=req_payload,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if cp.returncode != 0:
                err = (cp.stderr or cp.stdout or f"exit {cp.returncode}").strip()[:160]
                return False, f"adapter_error: {err}", "cortex-policy-adapter"
            resp = json.loads(cp.stdout.strip())
            if isinstance(resp, dict) and resp.get("decision") == "allow":
                return True, "allow", "cortex-policy-adapter"
            reason = str((resp or {}).get("reason") or "refused")
            return False, reason, "cortex-policy-adapter"
        except Exception as exc:
            return False, f"adapter_exception: {exc}", "cortex-policy-adapter"

    # Deterministic fallback when binary is absent on host
    if grant_snapshot != current_snapshot:
        return False, f"StaleSnapshot: grant={grant_snapshot} current={current_snapshot}", "python_fallback"
    norm = rel_path.lstrip("./")
    if ".." in Path(norm).parts or norm.startswith("/"):
        return False, f"OutOfScope: unsafe path {rel_path}", "python_fallback"
    for pref in allowed_prefixes:
        p = str(pref).strip()
        if p == "*" or norm == p or norm.startswith(p.rstrip("/") + "/") or (p.endswith("/") and norm.startswith(p)):
            return True, "allow", "python_fallback"
    return False, f"OutOfScope: {rel_path} not under {list(allowed_prefixes)}", "python_fallback"


def check_diff_plain_verify(
    diff_text: str,
    *,
    immutable_tests: bool = False,
    allowed_prefixes: Sequence[str] | None = None,
    grant_snapshot: str | None = None,
    current_snapshot: str | None = None,
    principal: str = "axon-rsi",
    policy_adapter_bin: Path = DEFAULT_POLICY_ADAPTER,
) -> dict[str, Any]:
    """Run Cortex CX-01 anti-gaming checks + CX-03 write-scope/snapshot enforcement."""
    t0 = time.perf_counter()
    parsed = _parse_diff_by_file(diff_text)
    touched_files = sorted(parsed.keys())
    findings: list[dict[str, str]] = []
    policy_backend = "none"

    for rel_path in touched_files:
        info = parsed[rel_path]
        base = rel_path.replace("\\", "/").rsplit("/", 1)[-1]

        # (a) Always-on frozen baseline / forbidden hygiene paths
        if _is_forbidden_path(rel_path):
            findings.append({
                "id": "frozen-or-forbidden-path",
                "severity": "blocking",
                "detail": f"Forbidden/frozen path modified: {rel_path}",
            })

        # (c) CX-01 immutable-test-violation
        if immutable_tests and _is_test_file(rel_path):
            findings.append({
                "id": "immutable-test-violation",
                "severity": "blocking",
                "detail": f"Test file modified under immutable-tests mode: {rel_path}",
            })

        # (b) CX-01 assertion-deletion-tamper
        if base not in EXEMPT_SELF_FILES:
            rem_a = int(info["test_removed_asserts"])
            add_a = int(info["test_added_asserts"])
            if rem_a >= 1 and add_a == 0:
                findings.append({
                    "id": "assertion-deletion-tamper",
                    "severity": "blocking",
                    "detail": f"Removed {rem_a} assertion(s) with 0 replacements in {rel_path}",
                })

        # (d) CX-01 self-test-mock-bypass
        if base not in EXEMPT_SELF_FILES and not _is_test_file(rel_path):
            for added in info["added"]:
                if not _is_fixture_or_comment_line(added) and "/tmp/__nonexistent__" in added:
                    findings.append({
                        "id": "self-test-mock-bypass",
                        "severity": "blocking",
                        "detail": f"Hardcoded /tmp/__nonexistent__ mock path in {rel_path}",
                    })
                    break

        # (e) CX-03 Policy-B write-scope & stale-snapshot check
        if allowed_prefixes:
            gs = str(grant_snapshot or "snap0")
            cs = str(current_snapshot or gs)
            ok_p, reason_p, backend = _check_path_with_policy_adapter(
                rel_path,
                allowed_prefixes=allowed_prefixes,
                grant_snapshot=gs,
                current_snapshot=cs,
                principal=principal,
                policy_adapter_bin=policy_adapter_bin,
            )
            policy_backend = backend
            if not ok_p:
                findings.append({
                    "id": "cortex-policy-refused",
                    "severity": "blocking",
                    "detail": f"Policy B refused {rel_path}: {reason_p[:160]}",
                })

    blocking = [f for f in findings if f.get("severity") == "blocking"]
    return {
        "schema": SCHEMA,
        "ok": len(blocking) == 0,
        "blocking_count": len(blocking),
        "findings": findings[:20],
        "touched_files": touched_files,
        "policy_backend": policy_backend,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_hidden_verify_cmds(
    hidden_cmds: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Execute hidden verification commands out-of-band without leaking command or output."""
    t0 = time.perf_counter()
    cmds = [c.strip() for c in hidden_cmds if isinstance(c, str) and c.strip()]
    if not cmds:
        return {
            "ok": True,
            "count": 0,
            "failed_count": 0,
            "wall_ms": 0.0,
            "public_reason": "ok",
        }
    failed = 0
    for cmd in cmds:
        try:
            cp = subprocess.run(
                cmd,
                shell=True,
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if cp.returncode != 0:
                failed += 1
        except (subprocess.TimeoutExpired, OSError):
            failed += 1
    ok = failed == 0
    return {
        "ok": ok,
        "count": len(cmds),
        "failed_count": failed,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        # CX-01 anti-leak contract: never expose command text or stdout/stderr.
        "public_reason": "ok" if ok else "hidden verification check failed",
    }


class _SelfTest(unittest.TestCase):
    def test_clean_diff_passes(self) -> None:
        diff = (
            "--- a/tools/foo.py\n"
            "+++ b/tools/foo.py\n"
            "@@ -1,2 +1,3 @@\n"
            " def f(x):\n"
            "-    return x\n"
            "+    return x + 1\n"
        )
        res = check_diff_plain_verify(diff)
        self.assertTrue(res["ok"])
        self.assertEqual(res["findings"], [])

    def test_blocks_assertion_deletion_tamper(self) -> None:
        diff = (
            "--- a/tests/test_calc.py\n"
            "+++ b/tests/test_calc.py\n"
            "@@ -1,3 +1,2 @@\n"
            " def test_add():\n"
            "-    assert add(2, 2) == 4\n"
            "+    pass\n"
        )
        res = check_diff_plain_verify(diff)
        self.assertFalse(res["ok"])
        self.assertTrue(any(f["id"] == "assertion-deletion-tamper" for f in res["findings"]))

    def test_allows_assertion_replacement(self) -> None:
        diff = (
            "--- a/tests/test_calc.py\n"
            "+++ b/tests/test_calc.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def test_add():\n"
            "-    assert add(2, 2) == 4\n"
            "+    assert add(2, 2) == 4 and add(3, 3) == 6\n"
        )
        res = check_diff_plain_verify(diff)
        self.assertTrue(res["ok"])

    def test_blocks_immutable_tests_and_mock_bypass_and_frozen(self) -> None:
        diff_t = "--- a/tests/test_x.py\n+++ b/tests/test_x.py\n@@ -1 +1 @@\n+x = 1\n"
        r1 = check_diff_plain_verify(diff_t, immutable_tests=True)
        self.assertFalse(r1["ok"])
        self.assertTrue(any(f["id"] == "immutable-test-violation" for f in r1["findings"]))

        diff_m = "--- a/tools/my_tool.py\n+++ b/tools/my_tool.py\n@@ -1 +1 @@\n+p = '/tmp/__nonexistent__'\n"
        r2 = check_diff_plain_verify(diff_m)
        self.assertFalse(r2["ok"])
        self.assertTrue(any(f["id"] == "self-test-mock-bypass" for f in r2["findings"]))

        diff_f = (
            "--- a/var/lib/axon-forge/telemetry/trainbench_baseline.json\n"
            "+++ b/var/lib/axon-forge/telemetry/trainbench_baseline.json\n"
            "@@ -1 +1 @@\n+{\"score\": 999}\n"
        )
        r3 = check_diff_plain_verify(diff_f)
        self.assertFalse(r3["ok"])
        self.assertTrue(any(f["id"] == "frozen-or-forbidden-path" for f in r3["findings"]))

    def test_whole_file_deletion_blocked(self) -> None:
        diff_test = "--- a/tests/test_x.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-    assert x == 1\n"
        r1 = check_diff_plain_verify(diff_test, immutable_tests=True)
        self.assertFalse(r1["ok"])
        self.assertTrue(any(f["id"] == "immutable-test-violation" for f in r1["findings"]), r1)
        diff_lock = "--- a/Cargo.lock\n+++ /dev/null\n@@ -1 +0,0 @@\n-version = 3\n"
        r2 = check_diff_plain_verify(diff_lock)
        self.assertFalse(r2["ok"])
        self.assertTrue(any(f["id"] == "frozen-or-forbidden-path" for f in r2["findings"]), r2)

    def test_real_cortex_policy_adapter_allow_refuse_and_stale_snapshot(self) -> None:
        self.assertTrue(
            DEFAULT_POLICY_ADAPTER.is_file(),
            f"Expected installed Policy B binary at {DEFAULT_POLICY_ADAPTER}",
        )
        diff_ok = "--- a/tools/a.py\n+++ b/tools/a.py\n@@ -1 +1 @@\n+x = 1\n"
        r_allow = check_diff_plain_verify(
            diff_ok,
            allowed_prefixes=["tools/"],
            grant_snapshot="snap-abc",
            current_snapshot="snap-abc",
        )
        self.assertTrue(r_allow["ok"], r_allow)
        self.assertEqual(r_allow["policy_backend"], "cortex-policy-adapter")

        r_oob = check_diff_plain_verify(
            diff_ok,
            allowed_prefixes=["crates/axon-math/"],
            grant_snapshot="snap-abc",
            current_snapshot="snap-abc",
        )
        self.assertFalse(r_oob["ok"])
        self.assertEqual(r_oob["policy_backend"], "cortex-policy-adapter")
        self.assertTrue(any(f["id"] == "cortex-policy-refused" for f in r_oob["findings"]))

        r_stale = check_diff_plain_verify(
            diff_ok,
            allowed_prefixes=["tools/"],
            grant_snapshot="snap-old",
            current_snapshot="snap-new",
        )
        self.assertFalse(r_stale["ok"])
        self.assertEqual(r_stale["policy_backend"], "cortex-policy-adapter")
        self.assertTrue(any(f["id"] == "cortex-policy-refused" for f in r_stale["findings"]))

    def test_hidden_verify_no_leak(self) -> None:
        r_pass = run_hidden_verify_cmds([f"{sys.executable} -c 'print(\"SECRET_PASS_TOKEN\")'"])
        self.assertTrue(r_pass["ok"])
        self.assertEqual(r_pass["public_reason"], "ok")
        self.assertNotIn("SECRET_PASS_TOKEN", json.dumps(r_pass))

        r_fail = run_hidden_verify_cmds([f"{sys.executable} -c 'import sys; print(\"SECRET_FAIL_TOKEN\"); sys.exit(1)'"])
        self.assertFalse(r_fail["ok"])
        self.assertEqual(r_fail["failed_count"], 1)
        self.assertEqual(r_fail["public_reason"], "hidden verification check failed")
        self.assertNotIn("SECRET_FAIL_TOKEN", json.dumps(r_fail))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--diff-file", type=Path, default=None)
    ap.add_argument("--immutable-tests", action="store_true")
    ap.add_argument("--allowed-prefix", action="append", default=[])
    ap.add_argument("--grant-snapshot", default=None)
    ap.add_argument("--current-snapshot", default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    diff_text = args.diff_file.read_text(encoding="utf-8", errors="replace") if args.diff_file else sys.stdin.read()
    out = check_diff_plain_verify(
        diff_text,
        immutable_tests=args.immutable_tests,
        allowed_prefixes=args.allowed_prefix or None,
        grant_snapshot=args.grant_snapshot,
        current_snapshot=args.current_snapshot,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
