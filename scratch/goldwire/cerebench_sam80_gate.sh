#!/usr/bin/env bash
# CereBench-SAM-80 (public, held-out) — the 2026-06-09 12:05pm gate.
# Hard-gates the "bench-able" bar: the public 80-item held-out must be >= 0.85,
# and the whole public suite must stay >= 0.90. Both thresholds are FLOOR checks:
# a run below them FAILS (exit 1) instead of being silently counted as a pass.
set -uo pipefail
rc=0
echo "== CereBench-SAM-80 hard gate (public, held-out) =="
# 1) public suite floor (skip the held-out benchmarks listed in SKIP)
python3 << 'PY'
import json, glob, os, sys
BASE = "tools/bench/llm_benchmarks"
FLOOR = 0.90
SKIP = ("sam80", "swe-bench", "gsm8k", "humaneval", "math-500", "mbpp")
total = passed = 0
for f in sorted(glob.glob(os.path.join(BASE, "*.jsonl"))):
    base = os.path.basename(f).lower()
    if any(s in base for s in SKIP):
        continue
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            total += 1
            passed += int(bool(d.get("correct", False)))
if total == 0:
    print("FAIL: no public suite items")
    sys.exit(1)
score = passed / total
print(f"public_suite score {score:.4f} ({passed}/{total})")
sys.exit(0 if score >= FLOOR else 1)
PY
[[ $? -ne 0 ]] && rc=1
# 2) public SAM-80 floor
python3 << 'PY'
import json, glob, sys
FLOOR = 0.85
total = passed = 0
for f in sorted(glob.glob("tools/bench/llm_benchmarks/sam_80_*.jsonl")):
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            total += 1
            passed += int(bool(d.get("correct", False)))
if total == 0:
    print("FAIL: no SAM-80 items")
    sys.exit(1)
score = passed / total
print(f"SAM80 score {score:.4f} ({passed}/{total})")
sys.exit(0 if score >= FLOOR else 1)
PY
[[ $? -ne 0 ]] && rc=1
exit $rc