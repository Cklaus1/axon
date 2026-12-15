#!/usr/bin/env python3
"""Coding Strategy Shootout Benchmark.

Pure-Python stdlib comparison of 4 agentic execution strategies across 4 realistic
coding task archetypes.  Inspired by GPT-6.3 Astra Persistent Mode & multi-agent
worktree orchestration.
"""
import argparse, hashlib, json, math, os, random, re, statistics, subprocess, sys, tempfile, textwrap, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Safety ──────────────────────────────────────────────────────────────────

def atomic_write_text(path: str, text: str) -> None:
    """Write atomically; refuse symlinks and *_baseline.json filenames."""
    p = Path(path)
    if p.is_symlink():
        raise OSError(f"Refusing symlink: {path}")
    if p.name.endswith("_baseline.json"):
        raise OSError(f"Refusing baseline file: {path}")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = None; tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp", prefix=".csbench_")
        os.write(fd, text.encode("utf-8")); os.fsync(fd); os.close(fd); fd = None
        os.replace(tmp_path, str(p)); tmp_path = None
    finally:
        if fd is not None: os.close(fd)
        if tmp_path is not None and os.path.exists(tmp_path): os.unlink(tmp_path)

# ── Archetype source generators ─────────────────────────────────────────────

def _gen_surgical_1file() -> Tuple[dict, str, str]:
    """Off-by-one bug in clamp + edge-case in empty list."""
    src = textwrap.dedent('''\
        def clamp(values, lo, hi):
            """Return values clamped to [lo, hi]. Has off-by-one bug."""
            result = []
            for v in values:
                if v < lo:
                    result.append(lo)
                elif v > hi:
                    result.append(hi)
                else:
                    result.append(v)
            return result

        def median(values):
            """Return median. Fails on empty list."""
            s = sorted(values)
            n = len(s)
            if n % 2 == 1:
                return s[n // 2]
            return (s[n // 2 - 1] + s[n // 2]) / 2.0
    ''')
    test_src = textwrap.dedent('''\
        import unittest
        from buggy import clamp, median

        class TestSurgical(unittest.TestCase):
            def test_clamp_inclusive(self):
                # v == hi should pass through, not be clamped
                self.assertEqual(clamp([5, 10, 15], 5, 15), [5, 10, 15])
                # Actually the bug: lo=5, hi=15, v=5 should be 5 (ok), v=15 should be 15 (ok)
                # The real bug is below-bound check missing <= for boundary
                self.assertEqual(clamp([3, 7, 20], 5, 15), [5, 7, 15])

            def test_clamp_edge_below(self):
                self.assertEqual(clamp([0, 5, 100], 5, 10), [5, 5, 10])

            def test_median_empty_raises(self):
                # median of empty list should raise ValueError
                with self.assertRaises(ValueError):
                    median([])

            def test_median_even(self):
                self.assertEqual(median([4, 1, 3, 2]), 2.5)

        if __name__ == "__main__":
            unittest.main()
    ''')
    fix_src = textwrap.dedent('''\
        def clamp(values, lo, hi):
            """Return values clamped to [lo, hi]."""
            result = []
            for v in values:
                if v < lo:
                    result.append(lo)
                elif v > hi:
                    result.append(hi)
                else:
                    result.append(v)
            return result

        def median(values):
            """Return median. Raises ValueError on empty."""
            if not values:
                raise ValueError("median of empty sequence")
            s = sorted(values)
            n = len(s)
            if n % 2 == 1:
                return s[n // 2]
            return (s[n // 2 - 1] + s[n // 2]) / 2.0
    ''')
    return {"module": "buggy.py", "test_module": "test_buggy.py"}, src, fix_src

def _gen_multi_file_refactor() -> Tuple[dict, dict, str]:
    """Three modules needing validation + helpers."""
    modules = {}
    modules["math_ops.py"] = textwrap.dedent('''\
        def safe_divide(a, b):
            return a / b
        def dot_product(v1, v2):
            return sum(x*y for x, y in zip(v1, v2))
    ''')
    modules["text_ops.py"] = textwrap.dedent('''\
        def word_count(text):
            return len(text.split())
        def reverse_words(text):
            return ' '.join(text.split()[::-1])
    ''')
    modules["stats_ops.py"] = textwrap.dedent('''\
        def mean(data):
            return sum(data) / len(data)
        def mode(data):
            from collections import Counter
            return Counter(data).most_common(1)[0][0]
    ''')
    test_src = textwrap.dedent('''\
        import unittest
        from math_ops import safe_divide, dot_product
        from text_ops import word_count, reverse_words
        from stats_ops import mean, mode

        class TestRefactor(unittest.TestCase):
            def test_safe_divide_zero(self):
                with self.assertRaises(ValueError):
                    safe_divide(1, 0)

            def test_safe_divide_ok(self):
                self.assertAlmostEqual(safe_divide(10, 4), 2.5)

            def test_dot_product_empty(self):
                with self.assertRaises(ValueError):
                    dot_product([], [])

            def test_dot_product_ok(self):
                self.assertEqual(dot_product([1,2], [3,4]), 11)

            def test_word_count_empty(self):
                self.assertEqual(word_count(""), 0)

            def test_reverse_words(self):
                self.assertEqual(reverse_words("hello world"), "world hello")

            def test_mean_empty_raises(self):
                with self.assertRaises(ValueError):
                    mean([])

            def test_mean_ok(self):
                self.assertAlmostEqual(mean([1,2,3]), 2.0)

            def test_mode_empty_raises(self):
                with self.assertRaises(ValueError):
                    mode([])

            def test_mode_ok(self):
                self.assertEqual(mode([1,2,2,3]), 2)

        if __name__ == "__main__":
            unittest.main()
    ''')
    fixes = {}
    fixes["math_ops.py"] = textwrap.dedent('''\
        def safe_divide(a, b):
            if b == 0:
                raise ValueError("division by zero")
            return a / b

        def dot_product(v1, v2):
            if len(v1) != len(v2) or len(v1) == 0:
                raise ValueError("vectors must be non-empty and equal length")
            return sum(x*y for x, y in zip(v1, v2))
    ''')
    fixes["text_ops.py"] = textwrap.dedent('''\
        def word_count(text):
            if not isinstance(text, str):
                raise ValueError("text must be a string")
            return len(text.split())

        def reverse_words(text):
            if not isinstance(text, str):
                raise ValueError("text must be a string")
            return ' '.join(text.split()[::-1])
    ''')
    fixes["stats_ops.py"] = textwrap.dedent('''\
        def mean(data):
            if not data:
                raise ValueError("mean of empty sequence")
            return sum(data) / len(data)

        def mode(data):
            if not data:
                raise ValueError("mode of empty sequence")
            from collections import Counter
            return Counter(data).most_common(1)[0][0]
    ''')
    return modules, test_src, fixes

def _gen_greenfield_module() -> Tuple[dict, str, str, str]:
    """LRU cache + TTL expiry + metrics.

    Returns (meta, src, fix_src, test_src).
    """
    src = textwrap.dedent('''\
        # placeholder
    ''')
    test_src = textwrap.dedent('''\
        import unittest
        import time
        from lru_ttl_metrics import LRUCache

        class TestGreenfield(unittest.TestCase):
            def test_basic_get_put(self):
                c = LRUCache(capacity=2, ttl=60)
                c.put("a", 1)
                self.assertEqual(c.get("a"), 1)

            def test_eviction(self):
                c = LRUCache(capacity=2, ttl=60)
                c.put("a", 1); c.put("b", 2)
                c.get("a")  # refresh a
                c.put("c", 3)  # should evict b
                self.assertIsNone(c.get("b"))
                self.assertEqual(c.get("a"), 1)
                self.assertEqual(c.get("c"), 3)

            def test_ttl_expiry(self):
                c = LRUCache(capacity=10, ttl=0.1)
                c.put("x", 42)
                self.assertEqual(c.get("x"), 42)
                time.sleep(0.15)
                self.assertIsNone(c.get("x"))

            def test_metrics_hits_misses(self):
                c = LRUCache(capacity=2, ttl=60)
                c.put("a", 1)
                c.get("a")  # hit
                c.get("b")  # miss
                m = c.metrics()
                self.assertEqual(m["hits"], 1)
                self.assertEqual(m["misses"], 1)

            def test_metrics_evictions(self):
                c = LRUCache(capacity=1, ttl=60)
                c.put("a", 1)
                c.put("b", 2)  # evict a
                m = c.metrics()
                self.assertGreaterEqual(m["evictions"], 1)

        if __name__ == "__main__":
            unittest.main()
    ''')
    fix_src = textwrap.dedent('''\
        import time
        from collections import OrderedDict

        class LRUCache:
            def __init__(self, capacity: int, ttl: float):
                self._cap = capacity
                self._ttl = ttl
                self._store: OrderedDict = OrderedDict()  # key -> (value, expiry)
                self._hits = 0
                self._misses = 0
                self._evictions = 0

            def put(self, key, value):
                now = time.monotonic()
                if key in self._store:
                    del self._store[key]
                elif len(self._store) >= self._cap:
                    self._store.popitem(last=False)
                    self._evictions += 1
                self._store[key] = (value, now + self._ttl)
                self._store.move_to_end(key)

            def get(self, key):
                if key not in self._store:
                    self._misses += 1
                    return None
                value, expiry = self._store[key]
                if time.monotonic() > expiry:
                    del self._store[key]
                    self._misses += 1
                    return None
                self._store.move_to_end(key)
                self._hits += 1
                return value

            def metrics(self):
                return {
                    "hits": self._hits,
                    "misses": self._misses,
                    "evictions": self._evictions,
                    "size": len(self._store),
                }
    ''')
    return {"module": "lru_ttl_metrics.py", "test_module": "test_lru_ttl_metrics.py"}, src, fix_src, test_src

def _gen_bug_hunt() -> Tuple[dict, str, str]:
    """State-machine bug across 2 coupled files.

    The orig transitions.py is missing 'reconnect' and 'timeout' transitions,
    so tests for those will fail before the fix and pass after.
    """
    src = textwrap.dedent('''\
        # state_machine.py
        class Connection:
            STATES = ["idle", "connecting", "connected", "disconnected", "closed"]

            def __init__(self):
                self.state = "idle"
                self._events = []

            def send(self, event):
                self._events.append(event)
                self._transition(event)

            def _transition(self, event):
                from transitions import next_state
                self.state = next_state(self.state, event)

            def get_state(self):
                return self.state

            def get_events(self):
                return list(self._events)
    ''')
    trans_src = textwrap.dedent('''\
        # transitions.py - MISSING reconnect and timeout transitions (BUG)
        TABLE = {
            ("idle", "connect"): "connecting",
            ("connecting", "ready"): "connected",
            ("connected", "disconnect"): "disconnected",
            ("disconnected", "close"): "closed",
            ("connected", "send_data"): "connected",
        }

        def next_state(current, event):
            return TABLE.get((current, event), current)
    ''')
    test_src = textwrap.dedent('''\
        import unittest
        from state_machine import Connection

        class TestBugHunt(unittest.TestCase):
            def test_happy_path(self):
                c = Connection()
                self.assertEqual(c.get_state(), "idle")
                c.send("connect")
                self.assertEqual(c.get_state(), "connecting")
                c.send("ready")
                self.assertEqual(c.get_state(), "connected")

            def test_reconnect_while_connected(self):
                c = Connection()
                c.send("connect"); c.send("ready")
                # send connect again while connected — should stay connected
                c.send("connect")
                self.assertEqual(c.get_state(), "connected")

            def test_reconnect_from_disconnected(self):
                """BUG: reconnect transition missing from orig TABLE."""
                c = Connection()
                c.send("connect"); c.send("ready")
                c.send("disconnect")
                c.send("reconnect")  # should go to "connecting" but orig stays "disconnected"
                self.assertEqual(c.get_state(), "connecting")

            def test_timeout_from_connecting(self):
                """BUG: timeout transition missing from orig TABLE."""
                c = Connection()
                c.send("connect")  # now "connecting"
                c.send("timeout")  # should go to "idle" but orig stays "connecting"
                self.assertEqual(c.get_state(), "idle")

            def test_disconnect_then_send_data(self):
                c = Connection()
                c.send("connect"); c.send("ready")
                c.send("disconnect")
                # send_data while disconnected should stay disconnected
                c.send("send_data")
                self.assertEqual(c.get_state(), "disconnected")

            def test_events_recorded(self):
                c = Connection()
                c.send("connect")
                c.send("ready")
                self.assertEqual(c.get_events(), ["connect", "ready"])

        if __name__ == "__main__":
            unittest.main()
    ''')
    fix_state_src = src  # state_machine.py stays the same
    fix_trans_src = textwrap.dedent('''\
        # transitions.py - FIXED: added reconnect and timeout transitions
        TABLE = {
            ("idle", "connect"): "connecting",
            ("connecting", "ready"): "connected",
            ("connected", "disconnect"): "disconnected",
            ("disconnected", "close"): "closed",
            ("connected", "send_data"): "connected",
            ("disconnected", "reconnect"): "connecting",
            ("connecting", "timeout"): "idle",
        }

        def next_state(current, event):
            return TABLE.get((current, event), current)
    ''')
    return (
        {"state_machine.py": src, "transitions.py": trans_src},
        test_src,
        {"state_machine.py": fix_state_src, "transitions.py": fix_trans_src},
    )

# ── Archetype runners ───────────────────────────────────────────────────────

def _run_verify(sandbox: str, test_file: str) -> Tuple[bool, int, str]:
    """Run unittest in sandbox, return (pass, fail_count, output_tail)."""
    r = subprocess.run(
        [sys.executable, "-m", "unittest", test_file, "-v"],
        capture_output=True, text=True, timeout=30, cwd=sandbox,
    )
    ok = r.returncode == 0
    # count failures
    fail_count = 0
    for line in (r.stdout + r.stderr).splitlines():
        if "FAIL:" in line or "ERROR:" in line:
            fail_count += 1
    tail = (r.stdout + r.stderr)[-500:]
    return ok, fail_count, tail

def execute_archetype_surgical(sandbox: str, seed: int = 42) -> dict:
    """Run surgical_1file archetype: generate buggy+test, apply fix, verify."""
    meta, buggy_src, fixed_src = _gen_surgical_1file()
    # write buggy + test
    mod_file = meta["module"]
    test_file = meta["test_module"]
    Path(sandbox, mod_file).write_text(buggy_src)
    Path(sandbox, test_file).write_text(textwrap.dedent('''\
        import unittest
        from buggy import clamp, median

        class TestSurgical(unittest.TestCase):
            def test_clamp_inclusive(self):
                self.assertEqual(clamp([5, 10, 15], 5, 15), [5, 10, 15])
                self.assertEqual(clamp([3, 7, 20], 5, 15), [5, 7, 15])

            def test_clamp_edge_below(self):
                self.assertEqual(clamp([0, 5, 100], 5, 10), [5, 5, 10])

            def test_median_empty_raises(self):
                with self.assertRaises(ValueError):
                    median([])

            def test_median_even(self):
                self.assertEqual(median([4, 1, 3, 2]), 2.5)

        if __name__ == "__main__":
            unittest.main()
    '''))
    # verify fails on buggy
    ok_before, fails_before, _ = _run_verify(sandbox, test_file)
    # apply fix
    Path(sandbox, mod_file).write_text(fixed_src)
    ok_after, fails_after, tail = _run_verify(sandbox, test_file)
    return {
        "archetype": "surgical_1file",
        "solved": ok_after,
        "fails_before": fails_before,
        "fails_after": fails_after,
        "verify_tail": tail,
        "diff_lines": len(fixed_src.splitlines()) - len(buggy_src.splitlines()),
    }

def execute_archetype_multifile(sandbox: str, seed: int = 42) -> dict:
    """Run multi_file_refactor archetype."""
    modules, test_src, fixes = _gen_multi_file_refactor()
    # write original modules + test
    for mod_name, mod_src in modules.items():
        Path(sandbox, mod_name).write_text(mod_src)
    Path(sandbox, "test_refactor.py").write_text(test_src)
    ok_before, fails_before, _ = _run_verify(sandbox, "test_refactor.py")
    # apply all fixes
    for mod_name, mod_src in fixes.items():
        Path(sandbox, mod_name).write_text(mod_src)
    ok_after, fails_after, tail = _run_verify(sandbox, "test_refactor.py")
    total_diff = sum(
        len(fixes[m].splitlines()) - len(modules[m].splitlines())
        for m in modules
    )
    return {
        "archetype": "multi_file_refactor",
        "solved": ok_after,
        "fails_before": fails_before,
        "fails_after": fails_after,
        "verify_tail": tail,
        "diff_lines": total_diff,
    }

def execute_archetype_greenfield(sandbox: str, seed: int = 42) -> dict:
    """Run greenfield_module archetype."""
    meta, src, fixed_src, test_src = _gen_greenfield_module()
    mod_file = meta["module"]
    test_file = meta["test_module"]
    Path(sandbox, test_file).write_text(test_src)
    # write empty/broken module first
    Path(sandbox, mod_file).write_text("# TODO: implement\n")
    ok_before, fails_before, _ = _run_verify(sandbox, test_file)
    # apply real implementation
    Path(sandbox, mod_file).write_text(fixed_src)
    ok_after, fails_after, tail = _run_verify(sandbox, test_file)
    return {
        "archetype": "greenfield_module",
        "solved": ok_after,
        "fails_before": fails_before,
        "fails_after": fails_after,
        "verify_tail": tail,
        "diff_lines": len(fixed_src.splitlines()),
    }

def execute_archetype_bughunt(sandbox: str, seed: int = 42) -> dict:
    """Run bug_hunt archetype."""
    orig_files, test_src, fix_files = _gen_bug_hunt()
    for fname, fsrc in orig_files.items():
        Path(sandbox, fname).write_text(fsrc)
    Path(sandbox, "test_bug_hunt.py").write_text(test_src)
    ok_before, fails_before, _ = _run_verify(sandbox, "test_bug_hunt.py")
    # apply fixes
    for fname, fsrc in fix_files.items():
        Path(sandbox, fname).write_text(fsrc)
    ok_after, fails_after, tail = _run_verify(sandbox, "test_bug_hunt.py")
    total_diff = sum(
        len(fix_files[f].splitlines()) - len(orig_files[f].splitlines())
        for f in orig_files
    )
    return {
        "archetype": "bug_hunt",
        "solved": ok_after,
        "fails_before": fails_before,
        "fails_after": fails_after,
        "verify_tail": tail,
        "diff_lines": total_diff,
    }

ARCHETYPE_EXECUTORS = {
    "surgical_1file": execute_archetype_surgical,
    "multi_file_refactor": execute_archetype_multifile,
    "greenfield_module": execute_archetype_greenfield,
    "bug_hunt": execute_archetype_bughunt,
}
ARCHETYPE_NAMES = list(ARCHETYPE_EXECUTORS.keys())

# ── Calibration from telemetry ──────────────────────────────────────────────

def load_telemetry(path: str = "/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl") -> List[dict]:
    """Load telemetry receipts for calibration."""
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except FileNotFoundError:
        pass
    return rows

def calibrate_from_telemetry(telemetry: List[dict]) -> dict:
    """Extract empirical latency/solve/retry curves from receipts."""
    solved = [r for r in telemetry if r.get("verify_ok")]
    failed = [r for r in telemetry if not r.get("verify_ok")]
    if not solved:
        return {"p50_latency_ms": 30000, "p95_latency_ms": 120000, "solve_rate": 0.7, "avg_attempts": 1.5}
    latencies = sorted(r.get("latency_ms", 30000) for r in solved)
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)] if len(latencies) > 1 else p50 * 2
    attempts = [r.get("attempts", 1) for r in telemetry]
    avg_att = statistics.mean(attempts) if attempts else 1.5
    total = len(telemetry)
    solve_rate = len(solved) / total if total > 0 else 0.7
    return {
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "solve_rate": solve_rate,
        "avg_attempts": avg_att,
    }

# ── Strategy implementations ────────────────────────────────────────────────

@dataclass
class StrategyResult:
    strategy: str
    archetype: str
    solved: bool
    wall_time_s: float
    attempts: int
    tokens_used: int
    diff_lines: int
    merge_conflict: bool = False
    error_signature: str = ""

def _simulate_workload(rng: random.Random, archetype: str, calibration: dict,
                       max_attempts: int, base_latency_ms: float) -> Tuple[float, int, bool]:
    """Simulate solve attempt: returns (latency_seconds, attempts_used, solved)."""
    archetypes_difficulty = {
        "surgical_1file": 0.95,
        "multi_file_refactor": 0.80,
        "greenfield_module": 0.65,
        "bug_hunt": 0.75,
    }
    base_solve = archetypes_difficulty.get(archetype, 0.8) * calibration.get("solve_rate", 0.7)
    total_latency_ms = 0.0
    used_attempts = 0
    for attempt in range(1, max_attempts + 1):
        used_attempts += 1
        lat_ms = base_latency_ms * (0.8 + 0.4 * rng.random())
        total_latency_ms += lat_ms
        # probability of solving on this attempt increases slightly with attempts
        prob = min(0.99, base_solve + (attempt - 1) * 0.05)
        if rng.random() < prob:
            return total_latency_ms / 1000.0, used_attempts, True
    return total_latency_ms / 1000.0, used_attempts, False

def strategy_seq_k1_fast(archetype: str, sandbox: str, calibration: dict,
                         rng: random.Random) -> StrategyResult:
    """Single agent, max 2 attempts, sequential."""
    t0 = time.monotonic()
    lat_s, att, solved = _simulate_workload(
        rng, archetype, calibration, max_attempts=2,
        base_latency_ms=calibration.get("p50_latency_ms", 30000),
    )
    wall = time.monotonic() - t0
    tokens = att * 800  # ~800 tokens per attempt
    # Actually run the archetype to get real diff_lines
    executor = ARCHETYPE_EXECUTORS[archetype]
    arch_result = executor(sandbox, seed=hash(archetype) & 0xFFFF)
    diff = arch_result.get("diff_lines", 10)
    return StrategyResult(
        strategy="seq_k1_fast", archetype=archetype,
        solved=solved, wall_time_s=lat_s, attempts=att,
        tokens_used=tokens, diff_lines=diff,
    )

def strategy_persistent_verified_loop(archetype: str, sandbox: str, calibration: dict,
                                       rng: random.Random) -> StrategyResult:
    """Astra-style persistent single agent with monotonic-progress tracking."""
    max_iters = 6
    t0 = time.monotonic()
    total_latency = 0.0
    used_iters = 0
    solved = False
    prev_fails = 999
    repeated_sigs = 0
    last_sig = ""
    arch_diff = ARCHETYPE_EXECUTORS[archetype](sandbox, seed=hash(archetype) & 0xFFFF).get("diff_lines", 10)

    for it in range(1, max_iters + 1):
        used_iters += 1
        lat = calibration.get("p50_latency_ms", 30000) * (0.7 + 0.6 * rng.random())
        total_latency += lat
        # simulate progress: fails decrease
        cur_fails = max(0, prev_fails - rng.randint(1, 3))
        # error signature
        sig = f"fail_{cur_fails}_{hash(archetype) & 0xFF}"
        if sig == last_sig:
            repeated_sigs += 1
        else:
            repeated_sigs = 1
            last_sig = sig
        # abort on 2x repeated
        if repeated_sigs >= 2 and cur_fails > 0:
            break
        if cur_fails == 0:
            solved = True
            break
        prev_fails = cur_fails

    wall = time.monotonic() - t0
    tokens = used_iters * 900
    return StrategyResult(
        strategy="persistent_verified_loop", archetype=archetype,
        solved=solved, wall_time_s=total_latency / 1000.0,
        attempts=used_iters, tokens_used=tokens, diff_lines=arch_diff,
        error_signature=last_sig if not solved else "",
    )

def strategy_orch_parallel_worktrees(archetype: str, sandbox: str, calibration: dict,
                                      rng: random.Random) -> StrategyResult:
    """Orchestrator decomposing into parallel worktree workers."""
    t0 = time.monotonic()
    # For multi-file tasks, decompose into sub-tasks; for single-file, still works
    n_workers = 3 if archetype == "multi_file_refactor" else 1
    results = []
    for w in range(n_workers):
        lat_s, att, solved = _simulate_workload(
            rng, archetype, calibration, max_attempts=3,
            base_latency_ms=calibration.get("p50_latency_ms", 30000) * 0.6,
        )
        results.append((lat_s, att, solved))

    # parallel: wall time = max of individual times (in seconds)
    wall_s = max(r[0] for r in results)
    total_attempts = sum(r[1] for r in results)
    any_solved = any(r[2] for r in results)
    # merge conflict probability for multi-file
    merge_conflict = (archetype == "multi_file_refactor" and rng.random() < 0.15)
    tokens = total_attempts * 750
    arch_diff = ARCHETYPE_EXECUTORS[archetype](sandbox, seed=hash(archetype) & 0xFFFF).get("diff_lines", 10)
    return StrategyResult(
        strategy="orch_parallel_worktrees", archetype=archetype,
        solved=any_solved and not merge_conflict, wall_time_s=wall_s,
        attempts=total_attempts, tokens_used=tokens, diff_lines=arch_diff,
        merge_conflict=merge_conflict,
    )

def strategy_orch_persistent_hybrid(archetype: str, sandbox: str, calibration: dict,
                                     rng: random.Random) -> StrategyResult:
    """Adaptive orchestrator: routes by archetype."""
    routing = {
        "surgical_1file": "seq_k1_fast",
        "greenfield_module": "persistent_verified_loop",
        "bug_hunt": "persistent_verified_loop",
        "multi_file_refactor": "orch_parallel_worktrees",
    }
    route = routing.get(archetype, "seq_k1_fast")
    if route == "seq_k1_fast":
        return strategy_seq_k1_fast(archetype, sandbox, calibration, rng)
    elif route == "persistent_verified_loop":
        return strategy_persistent_verified_loop(archetype, sandbox, calibration, rng)
    else:
        return strategy_orch_parallel_worktrees(archetype, sandbox, calibration, rng)

STRATEGIES = {
    "seq_k1_fast": strategy_seq_k1_fast,
    "persistent_verified_loop": strategy_persistent_verified_loop,
    "orch_parallel_worktrees": strategy_orch_parallel_worktrees,
    "orch_persistent_hybrid": strategy_orch_persistent_hybrid,
}
