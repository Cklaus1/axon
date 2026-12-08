#!/usr/bin/env python3
"""Meta-compiler profiler harness for Axon Polyglot.

Benchmarks ``axon-polyglot build --bin --json`` on small Python, TypeScript,
and C compute workloads and reports per-phase timing breakdowns, external
clang/LTO share, and top ROI recommendations.

Usage:
    profile_metacompiler.py --self-test          # hermetic unit tests
    profile_metacompiler.py --run [--json]       # live benchmark run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
POLYGLOT_BIN = REPO_ROOT / "target" / "release" / "axon-polyglot"
METAL_BIN = REPO_ROOT / "target" / "release" / "axon-metal"

PYTHON_SRC = """\
def compute(n):
    total = 0
    for i in range(n):
        total += i * i
    return total

print(compute(1000))
"""

TS_SRC = """\
function compute(n: number): number {
    let total: number = 0;
    for (let i: number = 0; i < n; i++) {
        total += i * i;
    }
    return total;
}
console.log(String(compute(1000)));
"""

C_SRC = """\
#include <stdio.h>
long compute(long n) {
    long total = 0;
    for (long i = 0; i < n; i++) total += i * i;
    return total;
}
int main(void) { printf("%ld\\n", compute(1000)); return 0; }
"""

SAMPLE_RECEIPTS: List[Dict[str, Any]] = [
    {
        "language": "python",
        "mode": "python_pure_native_compute",
        "wall_ms": 120.5,
        "phase_ms": {
            "compile_ms": 95.0,
            "hash_ms": 2.1,
            "discover_ms": 3.4,
        },
    },
    {
        "language": "c",
        "mode": "c_native_lto",
        "wall_ms": 200.0,
        "phase_ms": {
            "compile_ms": 170.0,
            "hash_ms": 1.5,
            "outline_ms": 10.0,
        },
    },
    {
        "language": "typescript",
        "mode": "ts_pure_native_compute",
        "wall_ms": 80.0,
        "phase_ms": {
            "compile_ms": 60.0,
            "hash_ms": 1.0,
        },
    },
]


def _find_polyglot_bin() -> Optional[Path]:
    """Locate the axon-polyglot binary."""
    for cand in (POLYGLOT_BIN, REPO_ROOT / "target" / "debug" / "axon-polyglot"):
        if cand.is_file():
            return cand
    found = shutil.which("axon-polyglot")
    return Path(found) if found else None


def _find_metal_bin() -> Optional[Path]:
    """Locate the axon-metal binary."""
    for cand in (METAL_BIN, REPO_ROOT / "target" / "debug" / "axon-metal"):
        if cand.is_file():
            return cand
    return None


def _run_build(
    binary: Path,
    src_path: Path,
    cache_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Run ``axon-polyglot build --bin --json`` and return the receipt dict."""
    cmd = [
        str(binary),
        "build",
        "--bin",
        "--json",
        "--cache-dir", str(cache_dir),
        "-o", str(cache_dir / "output"),
        str(src_path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    stdout = result.stdout.strip()
    if not stdout:
        return None
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return None


def _aggregate_phases(receipts: List[Dict[str, Any]]) -> Dict[str, float]:
    """Sum phase_ms values across receipts, grouped by phase name."""
    agg: Dict[str, float] = {}
    for r in receipts:
        for phase, ms in r.get("phase_ms", {}).items():
            agg[phase] = agg.get(phase, 0.0) + ms
    return agg


def _roi_ranking(agg: Dict[str, float]) -> List[Tuple[str, float]]:
    """Return phases sorted by total ms descending (highest ROI first)."""
    return sorted(agg.items(), key=lambda kv: -kv[1])


def _external_share_pct(receipts: List[Dict[str, Any]]) -> float:
    """Estimate external clang/LTO share as compile_ms / wall_ms * 100."""
    total_wall = 0.0
    total_compile = 0.0
    for r in receipts:
        wall = r.get("wall_ms", 0.0)
        compile_ms = r.get("phase_ms", {}).get("compile_ms", 0.0)
        total_wall += wall
        total_compile += compile_ms
    if total_wall <= 0:
        return 0.0
    return (total_compile / total_wall) * 100.0


# ---------------------------------------------------------------------------
# --self-test
# ---------------------------------------------------------------------------

def self_test() -> int:
    """Run hermetic unit tests with synthetic receipts."""
    failures: List[str] = []

    # Test 1: Phase aggregation
    agg = _aggregate_phases(SAMPLE_RECEIPTS)
    expected_compile = 95.0 + 170.0 + 60.0  # 325.0
    expected_hash = 2.1 + 1.5 + 1.0  # 4.6
    if abs(agg.get("compile_ms", 0) - expected_compile) > 0.01:
        failures.append(
            f"Phase aggregation: compile_ms expected {expected_compile}, got {agg.get('compile_ms', 0)}"
        )
    if abs(agg.get("hash_ms", 0) - expected_hash) > 0.01:
        failures.append(
            f"Phase aggregation: hash_ms expected {expected_hash}, got {agg.get('hash_ms', 0)}"
        )
    if "discover_ms" not in agg:
        failures.append("Phase aggregation: discover_ms missing")
    if "outline_ms" not in agg:
        failures.append("Phase aggregation: outline_ms missing")

    # Test 2: ROI ranking (subprocess-vs-inprocess ordering)
    roi = _roi_ranking(agg)
    if not roi:
        failures.append("ROI ranking: empty result")
    else:
        # compile_ms should be the top ROI target
        if roi[0][0] != "compile_ms":
            failures.append(
                f"ROI ranking: expected compile_ms first, got {roi[0][0]}"
            )
        # Verify descending order
        for i in range(len(roi) - 1):
            if roi[i][1] < roi[i + 1][1]:
                failures.append(
                    f"ROI ranking: not descending at index {i}: {roi}"
                )
                break

    # Test 3: External share calculation
    share = _external_share_pct(SAMPLE_RECEIPTS)
    expected_share = (325.0 / (120.5 + 200.0 + 80.0)) * 100.0  # ~106.2%
    if abs(share - expected_share) > 0.1:
        failures.append(
            f"External share: expected ~{expected_share:.1f}%, got {share:.1f}%"
        )

    # Test 4: JSON output structure
    output = {
        "phases": agg,
        "roi": dict(roi),
        "external_share_pct": share,
        "receipt_count": len(SAMPLE_RECEIPTS),
    }
    try:
        json_str = json.dumps(output, indent=2)
        parsed = json.loads(json_str)
        if parsed["receipt_count"] != 3:
            failures.append("JSON output: receipt_count mismatch")
        if "phases" not in parsed:
            failures.append("JSON output: missing phases key")
    except (json.JSONDecodeError, KeyError) as e:
        failures.append(f"JSON output: serialization error: {e}")

    # Test 5: Empty receipts edge case
    empty_agg = _aggregate_phases([])
    if empty_agg != {}:
        failures.append("Empty receipts: aggregation should be empty dict")
    empty_roi = _roi_ranking(empty_agg)
    if empty_roi != []:
        failures.append("Empty receipts: ROI should be empty list")
    empty_share = _external_share_pct([])
    if empty_share != 0.0:
        failures.append("Empty receipts: external share should be 0.0")

    if failures:
        print("SELF-TEST FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("SELF-TEST PASSED: 5/5 tests OK")
    print(f"  Aggregated phases: {agg}")
    print(f"  ROI ranking: {dict(roi)}")
    print(f"  External share: {share:.1f}%")
    return 0


# ---------------------------------------------------------------------------
# --run
# ---------------------------------------------------------------------------

def run_benchmarks(as_json: bool) -> int:
    """Run live benchmarks on compute workloads."""
    binary = _find_polyglot_bin()
    if binary is None:
        print("ERROR: axon-polyglot binary not found. Build with:")
        print("  cargo build --release -p axon-polyglot")
        return 1

    workloads: List[Tuple[str, str, str]] = [
        ("python", "compute.py", PYTHON_SRC),
        ("typescript", "compute.ts", TS_SRC),
        ("c", "compute.c", C_SRC),
    ]

    receipts: List[Dict[str, Any]] = []
    temp_dir = Path(tempfile.mkdtemp(prefix="axon_selfbench_"))

    try:
        for lang, filename, source in workloads:
            src_path = temp_dir / filename
            src_path.write_text(source)
            cache_dir = temp_dir / f"cache_{lang}"
            cache_dir.mkdir()

            print(f"Benchmarking {lang}...", end=" ", flush=True)
            receipt = _run_build(binary, src_path, cache_dir)
            if receipt is None:
                print("SKIP (build failed)")
                continue

            receipts.append(receipt)
            wall = receipt.get("wall_ms", 0)
            phases = receipt.get("phase_ms", {})
            phase_str = ", ".join(f"{k}={v:.1f}ms" for k, v in phases.items()) or "(none)"
            print(f"wall={wall:.1f}ms  phases: {phase_str}")

        # Optional: axon-metal benchmark
        metal_bin = _find_metal_bin()
        if metal_bin is not None:
            print("Benchmarking axon-metal (self-test)...", end=" ", flush=True)
            try:
                result = subprocess.run(
                    [str(metal_bin), "self-test"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if result.returncode == 0:
                    print("OK")
                else:
                    print("SKIP (self-test failed)")
            except subprocess.TimeoutExpired:
                print("SKIP (timeout)")
        else:
            print("axon-metal not found, skipping")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    if not receipts:
        print("\nNo successful builds. Cannot compute aggregates.")
        return 1

    # Aggregate and report
    agg = _aggregate_phases(receipts)
    roi = _roi_ranking(agg)
    share = _external_share_pct(receipts)

    if as_json:
        output = {
            "receipt_count": len(receipts),
            "phases_ms": agg,
            "roi_ranking": {k: v for k, v in roi},
            "external_clang_lto_share_pct": round(share, 2),
            "workloads": [r.get("language", "?") for r in receipts],
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n{'=' * 60}")
        print("PHASE BREAKDOWN (aggregated across {0} workloads)".format(len(receipts)))
        print(f"{'=' * 60}")
        for phase, ms in roi:
            print(f"  {phase:20s} {ms:8.1f} ms")
        print(f"\nExternal clang/LTO share: {share:.1f}%")
        print("\nTOP ROI RECOMMENDATIONS:")
        for i, (phase, ms) in enumerate(roi[:3], 1):
            print(f"  {i}. Optimize {phase} ({ms:.1f} ms total)")

    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Axon meta-compiler profiler harness"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--self-test",
        action="store_true",
        help="Run hermetic unit tests with synthetic receipts",
    )
    group.add_argument(
        "--run",
        action="store_true",
        help="Benchmark axon-polyglot build on compute workloads",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON (only with --run)",
    )
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    else:
        return run_benchmarks(args.json)


if __name__ == "__main__":
    sys.exit(main())