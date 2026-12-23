#!/usr/bin/env python3
"""Shared paired A-B-B-A performance gate (`abba_perf_gate.py`).

Deterministic, interleaved A/B latency measurement for promotion gates:
each round runs baseline(A) then candidate(B) twice (A-B-B-A) so thermal /
load drift cancels out of the per-round speedup ratio. Pure aggregation is
hermetic and testable without any wall-clock timing.
"""

from __future__ import annotations

import time
from typing import Any, Callable

SCHEMA = "axon.abba_perf_gate/1"


def _p50(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = max(0, min(len(s) - 1, -(-int(len(s) * 95) // 100) - 1))
    return s[idx]


def _default_min_speedup(category: str) -> float:
    return 1.02 if category == "speed_kernel" else 0.95


def aggregate_abba_rounds(
    rounds: list[tuple[float, float, float, float]],
    *,
    category: str = "safety_or_accuracy",
    min_speedup_x: float | None = None,
    max_p95_delta_ms: float | None = None,
) -> dict[str, Any]:
    """Aggregate (a1_ms, b1_ms, b2_ms, a2_ms) ABBA rounds into a gate verdict.

    Per round the paired speedup r_i = (a1 + a2) / max(1e-9, b1 + b2), which
    cancels linear thermal/load drift across the pair. `p95_delta_ms` is the
    candidate-minus-baseline p95 latency delta; when `max_p95_delta_ms` is
    set the round passes even if the speedup is below `min_speedup_x`.
    """
    if not rounds:
        return {
            "schema": SCHEMA,
            "ok": False,
            "verdict": "PERF_REGRESSION",
            "category": category,
            "rounds": 0,
            "abba_speedup_x": 0.0,
            "baseline_p50_ms": 0.0,
            "baseline_p95_ms": 0.0,
            "candidate_p50_ms": 0.0,
            "candidate_p95_ms": 0.0,
            "p95_delta_ms": 0.0,
            "min_speedup_x": _default_min_speedup(category),
            "max_p95_delta_ms": max_p95_delta_ms,
            "wrong_acc": 0,
        }

    ratios: list[float] = []
    base: list[float] = []
    cand: list[float] = []
    for a1, b1, b2, a2 in rounds:
        ratios.append((a1 + a2) / max(1e-9, b1 + b2))
        base.extend([a1, a2])
        cand.extend([b1, b2])

    speedup = _p50(ratios)
    b50, b95 = _p50(base), _p95(base)
    c50, c95 = _p50(cand), _p95(cand)
    delta = c95 - b95
    thr = _default_min_speedup(category) if min_speedup_x is None else float(min_speedup_x)

    ok = speedup >= thr
    if (not ok) and max_p95_delta_ms is not None and delta <= float(max_p95_delta_ms):
        ok = True

    return {
        "schema": SCHEMA,
        "ok": bool(ok),
        "verdict": "PASS" if ok else "PERF_REGRESSION",
        "category": category,
        "rounds": len(rounds),
        "abba_speedup_x": speedup,
        "baseline_p50_ms": b50,
        "baseline_p95_ms": b95,
        "candidate_p50_ms": c50,
        "candidate_p95_ms": c95,
        "p95_delta_ms": delta,
        "min_speedup_x": thr,
        "max_p95_delta_ms": max_p95_delta_ms,
        "wrong_acc": 0,
    }


def run_abba_benchmark(
    baseline_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    *,
    rounds: int = 5,
    warmup: int = 1,
    sync_fn: Callable[[], None] | None = None,
    category: str = "safety_or_accuracy",
    min_speedup_x: float | None = None,
    max_p95_delta_ms: float | None = None,
) -> dict[str, Any]:
    """Run interleaved A-B-B-A wall-clock rounds and aggregate them."""

    def _sync() -> None:
        if sync_fn is not None:
            sync_fn()

    for _ in range(max(1, warmup)):
        baseline_fn()
        candidate_fn()

    timed_rounds: list[tuple[float, float, float, float]] = []
    for _ in range(rounds):
        _sync()
        t0 = time.perf_counter()
        baseline_fn()
        _sync()
        a1 = (time.perf_counter() - t0) * 1000.0
        _sync()
        t1 = time.perf_counter()
        candidate_fn()
        _sync()
        b1 = (time.perf_counter() - t1) * 1000.0
        _sync()
        t2 = time.perf_counter()
        candidate_fn()
        _sync()
        b2 = (time.perf_counter() - t2) * 1000.0
        _sync()
        t3 = time.perf_counter()
        baseline_fn()
        _sync()
        a2 = (time.perf_counter() - t3) * 1000.0
        timed_rounds.append((a1, b1, b2, a2))

    return aggregate_abba_rounds(
        timed_rounds,
        category=category,
        min_speedup_x=min_speedup_x,
        max_p95_delta_ms=max_p95_delta_ms,
    )


def _self_test() -> dict[str, Any]:
    # (a) thermal drift invariance: true 1.25x speedup with linear drift on both
    #     A and B both drift linearly over rounds by the
    #     same amount; the per-round paired ratio r_i = (a1+a2)/(b1+b2) cancels it
    #     and yields exactly the true 1.25x speedup.
    drift = 0.05
    rounds = []
    for i in range(6):
        a = 10.0 + drift * i
        b = a / 1.25
        rounds.append((a, b, b, a))
    res = aggregate_abba_rounds(rounds, category="speed_kernel")
    assert res["ok"] is True, res
    assert abs(res["abba_speedup_x"] - 1.25) < 1e-9, res

    # (b) 0.80x slowdown fails safety_or_accuracy
    bad = [(10.0 + i, 12.5 + i, 12.5 + i, 10.0 + i) for i in range(4)]
    res = aggregate_abba_rounds(bad, category="safety_or_accuracy")
    assert res["ok"] is False and res["verdict"] == "PERF_REGRESSION", res

    # (c) small overhead under p95 budget passes
    small = [(5.0, 5.005, 5.005, 5.0)] * 4
    res = aggregate_abba_rounds(small, max_p95_delta_ms=50.0)
    assert res["ok"] is True, res

    # (d) runner executes cleanly and returns valid schema
    res = run_abba_benchmark(lambda: sum(range(200)), lambda: sum(range(200)), rounds=2)
    assert res["schema"] == SCHEMA and res["wrong_acc"] == 0, res

    return {"ok": True, "tests": 4}


if __name__ == "__main__":
    import json as _json
    import sys

    if "--self-test" in sys.argv:
        out = _self_test()
        print(_json.dumps(out))
        sys.exit(0 if out["ok"] else 1)
    print(f"{SCHEMA}: paired A-B-B-A perf gate module")