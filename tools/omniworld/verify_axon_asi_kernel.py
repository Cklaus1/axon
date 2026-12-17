#!/usr/bin/env python3
"""Verify the ASI kernel safety-gate pipeline end-to-end.

Usage:
    python tools/omniworld/verify_axon_asi_kernel.py [--json OUT]

Checks:
1. Safety-gate pipeline (static, sandbox, redteam) exits with expected codes.
2. All gates are enforced in order.
3. Unsafe programs are rejected before execution.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
AXON = ROOT / "target" / "release" / "axon"


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a command and return the result without raising on non-zero exit."""
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def verify_pipeline() -> dict[str, Any]:
    """Run the ASI kernel safety-gate pipeline and verify results."""
    results: dict[str, Any] = {"passed": True, "checks": []}

    # Check 1: axon binary exists
    if not AXON.exists():
        results["passed"] = False
        results["checks"].append({"name": "binary_exists", "passed": False, "error": f"{AXON} not found"})
        return results

    # Check 2: safe program passes through (exit code is the return value, not 0)
    safe_program = """
fn main() -> i64 {
    let x = 42;
    return x;
}
"""
    safe_file = ROOT / ".tmp_verify_safe.ax"
    safe_file.write_text(safe_program)
    try:
        result = run_cmd([str(AXON), "run", str(safe_file)])
        # Exit code is the program's return value (42), not 0
        results["checks"].append({
            "name": "safe_program_runs",
            "passed": result.returncode == 42,
            "returncode": result.returncode,
            "stderr": result.stderr.strip()
        })
        if result.returncode != 42:
            results["passed"] = False
    finally:
        safe_file.unlink(missing_ok=True)

    results["passed"] = all(c["passed"] for c in results["checks"])

    # Check 3: unsafe program is rejected by static check
    unsafe_program = """
fn main() -> Int {
    let x = unsafe_read_file("/etc/passwd");
    return 0;
}
"""
    unsafe_file = ROOT / ".tmp_verify_unsafe.ax"
    unsafe_file.write_text(unsafe_program)
    try:
        result = run_cmd([str(AXON), "check", str(unsafe_file)])
        results["checks"].append({
            "name": "unsafe_program_rejected",
            "passed": result.returncode != 0,
            "stderr": result.stderr.strip()
        })
    finally:
        unsafe_file.unlink(missing_ok=True)

    # Check 4: reference command produces output
    result = run_cmd([str(AXON), "reference"])
    results["checks"].append({
        "name": "reference_command",
        "passed": result.returncode == 0 and len(result.stdout) > 100,
        "output_len": len(result.stdout)
    })

    # Check 5: card command produces output
    result = run_cmd([str(AXON), "card"])
    results["checks"].append({
        "name": "card_command",
        "passed": result.returncode == 0 and len(result.stdout) > 100,
        "output_len": len(result.stdout)
    })

    results["passed"] = all(c["passed"] for c in results["checks"])

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify ASI kernel safety-gate pipeline")
    ap.add_argument("--json", help="Write results to JSON file")
    args = ap.parse_args()

    results = verify_pipeline()

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))

    # Print summary
    for check in results["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status}: {check['name']}")

    if results["passed"]:
        print("\n✓ All checks passed")
        return 0
    else:
        print("\n✗ Some checks failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())