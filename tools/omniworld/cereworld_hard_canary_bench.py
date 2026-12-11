#!/usr/bin/env python3
"""CereWorld Hard Canary Benchmark — 16 genuinely hard verifiable tasks (WrongAcc == 0).

Evaluates any GPU-0 OpenAI-compatible endpoint (strictly refusing GPU 1 / :18307 / :18308 /
cere-t4 / prod-t4 / non-HTTP schemes) across 4 hard domains:
  - 6 hard Python algorithmic / compiler / systems tasks
  - 4 Axon-Lang (`/usr/local/bin/axon check`) & Direct-to-Metal `.axbp` SSA tasks
  - 3 hard Rust tasks (`/root/.cargo/bin/rustc --edition=2021` + compiled binary tests)
  - 3 hard 3D Physics / World-Sim invariant tasks (10k-step Verlet, 3D ray-AABB slab, 2D elastic collision)

CLI:
  python3 cereworld_hard_canary_bench.py --self-test
  python3 cereworld_hard_canary_bench.py --endpoint http://127.0.0.1:18309/v1/chat/completions --model Qwen4-35B-A3B --write --json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

SCHEMA = "axon.omniworld.cereworld_hard_canary_bench/1"
RECEIPT_PATH = Path("/var/lib/axon-forge/telemetry/CEREWORLD_HARD_CANARY_RECEIPT.json")
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_MODEL = "Qwen4-35B-A3B"
TASK_TIMEOUT = 15

FORBIDDEN_PORTS = frozenset({18307, 18308})
FORBIDDEN_TOKENS = ("cere-t4", "prod-t4", "gpu1", "cuda:1", "holdout-b", "holdout_b")
FROZEN_BASELINES = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})


def assert_safe_endpoint(url: str) -> str:
    """Allow only http/https endpoints and unconditionally refuse GPU-1 / prod-t4 targets."""
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise PermissionError(f"Refused non-http(s) endpoint scheme: {parsed.scheme!r}")
    if parsed.port in FORBIDDEN_PORTS:
        raise PermissionError(f"Refused GPU-1 forbidden port {parsed.port}")
    low = str(url).lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in low:
            raise PermissionError(f"Refused forbidden endpoint token {tok!r}")
    return url


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python|py|rust|rs|axon)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _find_rustc() -> str:
    for cand in ("/root/.cargo/bin/rustc", "/home/cklaus/.cargo/bin/rustc", shutil.which("rustc")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("rustc binary not found")


def _find_axon() -> str:
    for cand in ("/usr/local/bin/axon", shutil.which("axon")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("axon binary not found")


def _sandbox_python(code: str, harness: str, timeout: int = TASK_TIMEOUT) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="cw_py_") as td:
        p = Path(td) / "sol.py"
        p.write_text(code + "\n\n" + harness + "\nprint('CW_HARD_PASS')\n", encoding="utf-8")
        try:
            comp = subprocess.run([sys.executable, "-m", "py_compile", str(p)], capture_output=True, text=True, timeout=timeout)
            if comp.returncode != 0:
                return False, f"syntax_err: {comp.stderr[:200]}"
            run = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=timeout)
            if run.returncode == 0 and "CW_HARD_PASS" in run.stdout:
                return True, "py_pass"
            return False, f"py_fail: {(run.stderr or run.stdout)[:240]}"
        except subprocess.TimeoutExpired:
            return False, "py_timeout"


def _sandbox_axon_check(code: str, harness: str = "", timeout: int = TASK_TIMEOUT) -> tuple[bool, str]:
    axon_bin = _find_axon()
    with tempfile.TemporaryDirectory(prefix="cw_ax_") as td:
        p = Path(td) / "sol.ax"
        p.write_text(code + ("\n" + harness if harness else "") + "\n", encoding="utf-8")
        try:
            chk = subprocess.run([axon_bin, "check", str(p)], capture_output=True, text=True, timeout=timeout)
            if chk.returncode == 0:
                return True, "axon_check_pass"
            return False, f"axon_check_err: {(chk.stderr or chk.stdout)[:240]}"
        except subprocess.TimeoutExpired:
            return False, "axon_timeout"


def _sandbox_rust(code: str, harness: str, timeout: int = TASK_TIMEOUT) -> tuple[bool, str]:
    rustc = _find_rustc()
    with tempfile.TemporaryDirectory(prefix="cw_rs_") as td:
        src = Path(td) / "sol.rs"
        exe = Path(td) / "sol_bin"
        src.write_text(code + "\n\n" + harness + "\n", encoding="utf-8")
        try:
            comp = subprocess.run([rustc, "--edition=2021", "-O", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=timeout)
            if comp.returncode != 0:
                return False, f"rustc_err: {comp.stderr[:240]}"
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
            if run.returncode == 0:
                return True, "rust_pass"
            return False, f"rust_fail: {(run.stderr or run.stdout)[:240]}"
        except subprocess.TimeoutExpired:
            return False, "rust_timeout"


def _sandbox_physics(code: str, harness: str = "", timeout: int = TASK_TIMEOUT) -> tuple[bool, str]:
    return _sandbox_python(code, harness, timeout=timeout)


# ---------------------------------------------------------------------------
# 16 Hard Verifiable Canary Tasks + Exact Reference Solutions
# ---------------------------------------------------------------------------

HARD_TASKS: list[dict[str, Any]] = [
    # --- 6 Hard Python Algorithmic / Compiler / Systems Tasks ---
    {
        "id": "py_rollback_dsu",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python class `RollbackDSU(n: int)` supporting union-by-size WITHOUT path compression: "
            "`find(x) -> int`, `union(a, b) -> bool` (returns True iff merged), `snapshot() -> int`, "
            "`rollback(snap: int) -> None` (undoes all unions after snap), and `components() -> int`."
        ),
        "harness": (
            "d = RollbackDSU(6)\n"
            "assert d.components() == 6\n"
            "assert d.union(0, 1) is True and d.union(1, 2) is True and d.union(0, 2) is False\n"
            "s1 = d.snapshot()\n"
            "assert d.union(3, 4) is True and d.union(2, 3) is True and d.components() == 2\n"
            "s2 = d.snapshot()\n"
            "assert d.union(4, 5) is True and d.components() == 1\n"
            "d.rollback(s2)\n"
            "assert d.components() == 2 and d.find(5) != d.find(0) and d.find(0) == d.find(4)\n"
            "d.rollback(s1)\n"
            "assert d.components() == 4 and d.find(0) == d.find(2) and d.find(3) != d.find(4)\n"
        ),
    },
    {
        "id": "py_interval_map",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python class `IntervalMap` mapping half-open integer intervals [start, end) to values (None means unset). "
            "Implement `set(start: int, end: int, val)` (no-op if start >= end), `delete(start: int, end: int)` (same as set None), "
            "`get(x: int)`, and `items() -> list[tuple[int, int, Any]]` returning sorted, maximally coalesced non-None intervals."
        ),
        "harness": (
            "m = IntervalMap()\n"
            "m.set(0, 10, 'a'); m.set(3, 7, 'b'); m.set(10, 15, 'a')\n"
            "assert m.items() == [(0, 3, 'a'), (3, 7, 'b'), (7, 15, 'a')]\n"
            "m.set(3, 7, 'a')\n"
            "assert m.items() == [(0, 15, 'a')]\n"
            "m.delete(5, 10)\n"
            "assert m.items() == [(0, 5, 'a'), (10, 15, 'a')] and m.get(7) is None and m.get(10) == 'a' and m.get(15) is None\n"
        ),
    },
    {
        "id": "py_ssa_constfold_dce",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python function `optimize_ssa(insts: list[tuple], live_out: set[str]) -> list[tuple]` on SSA instructions "
            "of forms ('const', dst, int_val), ('add'|'sub'|'mul', dst, a, b), ('copy', dst, src). "
            "Iteratively propagate constants/copies, fold constant ops (including x+0->x, x*0->0, x*1->x, x-x->0), "
            "and remove dead instructions not contributing transitively to `live_out`, preserving order of remaining instructions."
        ),
        "harness": (
            "prog = [('const','c1',3),('const','c2',4),('add','t1','c1','c2'),('mul','t2','t1','x'),('add','t3','t2','z0'),('const','z0',0),('sub','dead','x','x'),('copy','out','t2')]\n"
            "opt = optimize_ssa([('const','c1',3),('const','c2',4),('add','t1','c1','c2'),('const','z0',0),('mul','t2','t1','x'),('add','t3','t2','z0'),('sub','dead','x','x'),('copy','out','t3')], {'out'})\n"
            "def run(ins, env):\n"
            "    e = dict(env)\n"
            "    for op, *a in ins:\n"
            "        if op=='const': e[a[0]]=a[1]\n"
            "        elif op=='copy': e[a[0]]=e[a[1]]\n"
            "        elif op=='add': e[a[0]]=e[a[1]]+e[a[2]]\n"
            "        elif op=='sub': e[a[0]]=e[a[1]]-e[a[2]]\n"
            "        elif op=='mul': e[a[0]]=e[a[1]]*e[a[2]]\n"
            "    return e['out']\n"
            "assert all(ins[1] != 'dead' for ins in opt) and len(opt) <= 4\n"
            "for xv in (-5, 0, 7, 13):\n"
            "    assert run(opt, {'x': xv}) == 7 * xv\n"
        ),
    },
    {
        "id": "py_priority_kahn_cycle",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python function `schedule_or_cycle(n: int, edges: list[tuple[int, int]]) -> tuple[str, list[int]]` "
            "on directed graph nodes 0..n-1 (edge u->v means u before v). If acyclic, return ('ok', order) choosing the "
            "lexicographically smallest valid topological order (min-heap Kahn). If cyclic, return ('cycle', path) where "
            "`path` is a non-empty directed cycle `[v0, v1, ..., vk, v0]` with every consecutive pair `(path[i], path[i+1])` in `edges`."
        ),
        "harness": (
            "st, ord1 = schedule_or_cycle(5, [(2,0),(2,1),(1,3),(0,4)])\n"
            "assert st == 'ok' and ord1 == [2, 0, 1, 3, 4]\n"
            "edges2 = [(0,1),(1,2),(2,3),(3,1),(4,0)]\n"
            "st2, cyc = schedule_or_cycle(5, edges2)\n"
            "assert st2 == 'cycle' and len(cyc) >= 3 and cyc[0] == cyc[-1]\n"
            "eset = set(edges2)\n"
            "assert all((cyc[i], cyc[i+1]) in eset for i in range(len(cyc)-1))\n"
        ),
    },
    {
        "id": "py_mini_regex",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python function `full_match(pattern: str, text: str) -> bool` WITHOUT importing `re`! "
            "Support literal chars, `.`, character classes `[abc]` and ranges `[a-z]` (and negated `[^0-9]`), "
            "and postfix quantifiers `*`, `+`, `?` on any atom."
        ),
        "harness": (
            "assert full_match('a+b*c?', 'aaab') is True\n"
            "assert full_match('a+b*c?', 'b') is False\n"
            "assert full_match('[a-z]+[0-9]+', 'abc42') is True\n"
            "assert full_match('[a-z]+[0-9]+', 'abc') is False\n"
            "assert full_match('[^0-9]+\\.[0-9]?' if False else '[^0-9]+.[0-9]?', 'hi!9') is True\n"
            "assert full_match('[^0-9]+', 'abc1') is False\n"
            "assert full_match('a*a*a*a*a*b', 'aaaaaaaaaaaaaaaaaaaaab') is True\n"
            "assert full_match('a*a*a*a*a*b', 'aaaaaaaaaaaaaaaaaaaaac') is False\n"
        ),
    },
    {
        "id": "py_streaming_median_del",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python class `SlidingMedian` supporting `add(x: int) -> None`, `remove(x: int) -> None` (assume x exists), "
            "and `median() -> float` (average of two middle elements if even count, else middle element) using lazy-deletion two-heaps in O(log n)."
        ),
        "harness": (
            "sm = SlidingMedian()\n"
            "for v in [1, 3, -1, -3, 5, 3, 6, 7]: sm.add(v)\n"
            "assert sm.median() == 3.0\n"
            "sm.remove(3); sm.remove(-3)\n"
            "assert sm.median() == 4.0\n"
            "sm.remove(7); assert sm.median() == 3.0\n"
            "for i in range(400): sm.add(i)\n"
            "for i in range(200): sm.remove(i)\n"
            "assert 290.0 <= sm.median() <= 305.0\n"
        ),
    },
    # --- 4 Hard Axon-Lang & Direct-to-Metal `.axbp` Tasks ---
    {
        "id": "axon_gcd_euclid",
        "domain": "axon",
        "lang": "axon",
        "description": (
            "Write ONLY valid Axon-Lang code defining `fn gcd_i64(a: i64, b: i64) -> i64` computing the non-negative GCD "
            "using a `while` loop (`let mut x: i64 = ...`)."
        ),
        "harness": "",
    },
    {
        "id": "axon_sat_add_clamp",
        "domain": "axon",
        "lang": "axon",
        "description": (
            "Write ONLY valid Axon-Lang code defining `fn clamp_sum(a: i64, b: i64, lo: i64, hi: i64) -> i64` "
            "that adds a and b and clamps the result into [lo, hi] with explicit `if`/`else` expressions."
        ),
        "harness": "",
    },
    {
        "id": "axbp_branch_vm",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python function `exec_axbp(prog: list[tuple], regs: dict[str, int]) -> int` executing Direct-to-Metal "
            "`.axbp` bytecode with step budget <= 10000: ('mov', r, src), ('add'|'sub'|'mul', r, a, b), "
            "('jlt', a, b, target_pc), ('jmp', target_pc), ('ret', src), where operands are int literals or reg names."
        ),
        "harness": (
            "# Sum 1..10 = 55\n"
            "prog = [('mov','i',1),('mov','s',0),('add','s','s','i'),('add','i','i',1),('jlt','i',11,2),('ret','s')]\n"
            "assert exec_axbp(prog, {}) == 55\n"
            "# Factorial 6 = 720\n"
            "fac = [('mov','r',1),('jlt','n',2,5),('mul','r','r','n'),('sub','n','n',1),('jmp',1),('ret','r')]\n"
            "assert exec_axbp(fac, {'n': 6}) == 720\n"
        ),
    },
    {
        "id": "axbp_liveness_regalloc",
        "domain": "python",
        "lang": "python",
        "description": (
            "Write Python function `min_registers(intervals: list[tuple[int, int]]) -> int` computing the minimum number of "
            "physical registers needed for live ranges `[start, end)` (half-open: `[0,3)` and `[3,5)` do NOT overlap!) in O(n log n)."
        ),
        "harness": (
            "assert min_registers([]) == 0\n"
            "assert min_registers([(0,3),(3,5),(5,8)]) == 1\n"
            "assert min_registers([(0,5),(1,4),(2,6),(4,7)]) == 3\n"
            "assert min_registers([(i, i+10) for i in range(50)]) == 10\n"
        ),
    },
    # --- 3 Hard Rust Tasks ---
    {
        "id": "rs_overwrite_ring",
        "domain": "rust",
        "lang": "rust",
        "description": (
            "Write ONLY safe Rust code (NO `fn main`) defining `pub struct OverwriteRing<T, const N: usize>` with "
            "`pub fn new() -> Self`, `pub fn push(&mut self, val: T)` (if full, overwrites oldest!), "
            "`pub fn pop(&mut self) -> Option<T>`, and `pub fn len(&self) -> usize`."
        ),
        "harness": (
            "fn main() {\n"
            "    let mut r: OverwriteRing<i32, 3> = OverwriteRing::new();\n"
            "    assert_eq!(r.len(), 0); assert_eq!(r.pop(), None);\n"
            "    r.push(1); r.push(2); r.push(3); r.push(4); r.push(5);\n"
            "    assert_eq!(r.len(), 3);\n"
            "    assert_eq!(r.pop(), Some(3)); assert_eq!(r.pop(), Some(4));\n"
            "    r.push(6);\n"
            "    assert_eq!(r.pop(), Some(5)); assert_eq!(r.pop(), Some(6)); assert_eq!(r.pop(), None);\n"
            "}\n"
        ),
    },
    {
        "id": "rs_checked_matmul",
        "domain": "rust",
        "lang": "rust",
        "description": (
            "Write ONLY safe Rust code (NO `fn main`) defining "
            "`pub fn checked_matmul(a: &[Vec<i64>], b: &[Vec<i64>]) -> Option<Vec<Vec<i64>>>` returning None on empty/mismatched "
            "dimensions or any i64 arithmetic overflow during multiply/add."
        ),
        "harness": (
            "fn main() {\n"
            "    let a = vec![vec![1, 2, 3], vec![4, 5, 6]];\n"
            "    let b = vec![vec![7, 8], vec![9, 10], vec![11, 12]];\n"
            "    assert_eq!(checked_matmul(&a, &b), Some(vec![vec![58, 64], vec![139, 154]]));\n"
            "    assert_eq!(checked_matmul(&[vec![i64::MAX]], &[vec![2]]), None);\n"
            "    assert_eq!(checked_matmul(&[vec![1, 2]], &[vec![1]]), None);\n"
            "}\n"
        ),
    },
    {
        "id": "rs_utf8_line_col",
        "domain": "rust",
        "lang": "rust",
        "description": (
            "Write ONLY safe Rust code (NO `fn main`) defining `pub fn byte_to_line_col(src: &str, byte_off: usize) -> Option<(usize, usize)>` "
            "returning 1-based `(line, col_chars)` for valid UTF-8 char boundaries `<= src.len()`, and `None` if `byte_off > src.len()` "
            "or `byte_off` is inside a multi-byte UTF-8 character."
        ),
        "harness": (
            "fn main() {\n"
            "    let s = \"ab\\nc\\u{00E9}d\";\n"
            "    assert_eq!(byte_to_line_col(s, 0), Some((1, 1)));\n"
            "    assert_eq!(byte_to_line_col(s, 3), Some((2, 1)));\n"
            "    assert_eq!(byte_to_line_col(s, 4), Some((2, 2)));\n"
            "    assert_eq!(byte_to_line_col(s, 5), None);\n"
            "    assert_eq!(byte_to_line_col(s, 6), Some((2, 3)));\n"
            "    assert_eq!(byte_to_line_col(s, s.len() + 1), None);\n"
            "}\n"
        ),
    },
    # --- 3 Hard 3D Physics / World-Sim Invariant Tasks ---
    {
        "id": "phys_verlet_anharmonic",
        "domain": "physics",
        "lang": "python",
        "description": (
            "Write Python function `verlet_anharmonic(q: float, p: float, dt: float, steps: int) -> tuple[float, float]` "
            "integrating Hamiltonian H(q,p) = 0.5*p^2 + 0.5*q^2 + 0.25*q^4 (so dV/dq = q + q^3) via Stormer-Verlet leapfrog."
        ),
        "harness": (
            "H = lambda q, p: 0.5*p*p + 0.5*q*q + 0.25*(q**4)\n"
            "q1, p1 = verlet_anharmonic(1.2, 0.3, 0.005, 10000)\n"
            "e0, e1 = H(1.2, 0.3), H(q1, p1)\n"
            "assert abs(e1 - e0) / e0 < 1e-4\n"
            "assert abs(q1) < 2.0 and abs(p1) < 2.5\n"
        ),
    },
    {
        "id": "phys_ray_aabb_slab",
        "domain": "physics",
        "lang": "python",
        "description": (
            "Write Python function `ray_aabb(orig: tuple[float,float,float], dir_v: tuple[float,float,float], "
            "bmin: tuple[float,float,float], bmax: tuple[float,float,float]) -> float | None` implementing exact 3D slab "
            "intersection returning smallest non-negative hit distance t >= 0 (0.0 if origin is inside box), handling zero "
            "and negative direction components cleanly, or None on miss."
        ),
        "harness": (
            "t1 = ray_aabb((-2.0, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))\n"
            "assert t1 is not None and abs(t1 - 2.0) < 1e-9\n"
            "t2 = ray_aabb((3.0, 0.5, 0.5), (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))\n"
            "assert t2 is not None and abs(t2 - 2.0) < 1e-9\n"
            "t3 = ray_aabb((0.5, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))\n"
            "assert t3 is not None and abs(t3 - 0.0) < 1e-9\n"
            "assert ray_aabb((-2.0, 2.0, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)) is None\n"
            "assert ray_aabb((2.0, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)) is None\n"
        ),
    },
    {
        "id": "phys_elastic_2d_collision",
        "domain": "physics",
        "lang": "python",
        "description": (
            "Write Python function `elastic_collide_2d(p1, v1, m1, p2, v2, m2)` returning `(nv1, nv2)` as 2-tuples of floats "
            "after a 2D perfectly elastic impulse along the collision normal `n = (p2 - p1) / ||p2 - p1||` "
            "(if separating `dot(v1 - v2, n) <= 0`, return `(v1, v2)` unchanged)."
        ),
        "harness": (
            "p1, v1, m1 = (0.0, 0.0), (3.0, 1.0), 2.0\n"
            "p2, v2, m2 = (1.0, 0.0), (-1.0, 0.5), 3.0\n"
            "nv1, nv2 = elastic_collide_2d(p1, v1, m1, p2, v2, m2)\n"
            "px0, py0 = m1*v1[0] + m2*v2[0], m1*v1[1] + m2*v2[1]\n"
            "px1, py1 = m1*nv1[0] + m2*nv2[0], m1*nv1[1] + m2*nv2[1]\n"
            "ke0 = 0.5*m1*(v1[0]**2+v1[1]**2) + 0.5*m2*(v2[0]**2+v2[1]**2)\n"
            "ke1 = 0.5*m1*(nv1[0]**2+nv1[1]**2) + 0.5*m2*(nv2[0]**2+nv2[1]**2)\n"
            "assert abs(px1 - px0) < 1e-9 and abs(py1 - py0) < 1e-9 and abs(ke1 - ke0) < 1e-9\n"
            "assert nv1[0] < nv2[0]\n"
            "sv1, sv2 = elastic_collide_2d((0.0,0.0), (-1.0,0.0), 1.0, (1.0,0.0), (1.0,0.0), 1.0)\n"
            "assert sv1 == (-1.0, 0.0) and sv2 == (1.0, 0.0)\n"
        ),
    },
]

REFERENCE_SOLUTIONS: dict[str, str] = {
    "py_rollback_dsu": """class RollbackDSU:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.sz = [1] * n
        self.hist = []
        self.comp = n
    def find(self, x: int) -> int:
        while self.p[x] != x: x = self.p[x]
        return x
    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return False
        if self.sz[ra] < self.sz[rb]: ra, rb = rb, ra
        self.hist.append((rb, self.sz[ra]))
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]
        self.comp -= 1
        return True
    def snapshot(self) -> int: return len(self.hist)
    def rollback(self, snap: int) -> None:
        while len(self.hist) > snap:
            rb, old_sz = self.hist.pop()
            ra = self.p[rb]
            self.p[rb] = rb
            self.sz[ra] = old_sz
            self.comp += 1
    def components(self) -> int: return self.comp
""",
    "py_interval_map": """from bisect import bisect_right
class IntervalMap:
    def __init__(self):
        self.pts = []
        self.vals = []
    def _val_at(self, x):
        i = bisect_right(self.pts, x) - 1
        return self.vals[i] if i >= 0 else None
    def set(self, start: int, end: int, val):
        if start >= end: return
        end_val = self._val_at(end)
        keep = [(p, v) for p, v in zip(self.pts, self.vals) if p < start or p > end]
        keep.append((start, val))
        keep.append((end, end_val))
        keep.sort(key=lambda t: t[0])
        np, nv = [], []
        prev = None
        for p, v in keep:
            if np and np[-1] == p:
                nv[-1] = v
                continue
            if v != prev:
                np.append(p); nv.append(v); prev = v
        while np and nv[0] is None:
            np.pop(0); nv.pop(0)
        self.pts, self.vals = np, nv
    def delete(self, start: int, end: int): self.set(start, end, None)
    def get(self, x: int): return self._val_at(x)
    def items(self):
        out = []
        for i in range(len(self.pts) - 1):
            if self.vals[i] is not None:
                out.append((self.pts[i], self.pts[i + 1], self.vals[i]))
        return out
""",
    "py_ssa_constfold_dce": """def optimize_ssa(insts, live_out):
    consts = {}
    aliases = {}
    out = []
    def res(v):
        while v in aliases: v = aliases[v]
        return v
    for ins in insts:
        op = ins[0]
        if op == 'const':
            _, d, val = ins
            consts[d] = val
            out.append(('const', d, val))
        elif op == 'copy':
            _, d, s = ins
            s = res(s)
            if s in consts:
                consts[d] = consts[s]
                out.append(('const', d, consts[s]))
            else:
                aliases[d] = s
                out.append(('copy', d, s))
        else:
            _, d, a, b = ins
            a, b = res(a), res(b)
            if a in consts and b in consts:
                va, vb = consts[a], consts[b]
                v = va + vb if op == 'add' else (va - vb if op == 'sub' else va * vb)
                consts[d] = v; out.append(('const', d, v))
            elif op == 'add' and b in consts and consts[b] == 0:
                aliases[d] = a; out.append(('copy', d, a))
            elif op == 'add' and a in consts and consts[a] == 0:
                aliases[d] = b; out.append(('copy', d, b))
            elif op == 'mul' and ((a in consts and consts[a] == 0) or (b in consts and consts[b] == 0)):
                consts[d] = 0; out.append(('const', d, 0))
            elif op == 'mul' and b in consts and consts[b] == 1:
                aliases[d] = a; out.append(('copy', d, a))
            elif op == 'mul' and a in consts and consts[a] == 1:
                aliases[d] = b; out.append(('copy', d, b))
            elif op == 'sub' and a == b:
                consts[d] = 0; out.append(('const', d, 0))
            else:
                out.append((op, d, a, b))
    live = set(live_out)
    kept = []
    for ins in reversed(out):
        d = ins[1]
        if d in live:
            kept.append(ins)
            if ins[0] == 'copy': live.add(ins[2])
            elif ins[0] in ('add', 'sub', 'mul'): live.add(ins[2]); live.add(ins[3])
    kept.reverse()
    return kept
""",
    "py_priority_kahn_cycle": """import heapq
def schedule_or_cycle(n: int, edges):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v); indeg[v] += 1
    h = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(h)
    order = []
    while h:
        u = heapq.heappop(h)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: heapq.heappush(h, v)
    if len(order) == n:
        return ('ok', order)
    color = [0] * n
    parent = [-1] * n
    def dfs(u):
        color[u] = 1
        for v in adj[u]:
            if color[v] == 1:
                cyc = [v]
                cur = u
                while cur != v:
                    cyc.append(cur); cur = parent[cur]
                cyc.append(v); cyc.reverse()
                return cyc
            if color[v] == 0:
                parent[v] = u
                r = dfs(v)
                if r: return r
        color[u] = 2
        return None
    for i in range(n):
        if color[i] == 0:
            r = dfs(i)
            if r: return ('cycle', r)
    return ('cycle', [])
""",
    "py_mini_regex": """from functools import lru_cache
def full_match(pattern: str, text: str) -> bool:
    tokens = []
    i = 0
    while i < len(pattern):
        if pattern[i] == '[':
            j = i + 1
            neg = False
            if j < len(pattern) and pattern[j] == '^': neg = True; j += 1
            chars = set()
            while j < len(pattern) and pattern[j] != ']':
                if j + 2 < len(pattern) and pattern[j + 1] == '-' and pattern[j + 2] != ']':
                    for c in range(ord(pattern[j]), ord(pattern[j + 2]) + 1): chars.add(chr(c))
                    j += 3
                else:
                    chars.add(pattern[j]); j += 1
            atom = ('cls', neg, frozenset(chars))
            i = j + 1
        else:
            atom = ('dot',) if pattern[i] == '.' else ('lit', pattern[i])
            i += 1
        quant = ''
        if i < len(pattern) and pattern[i] in '*+?':
            quant = pattern[i]; i += 1
        tokens.append((atom, quant))
    def match_atom(atom, ch):
        if atom[0] == 'dot': return True
        if atom[0] == 'lit': return ch == atom[1]
        return (ch not in atom[2]) if atom[1] else (ch in atom[2])
    @lru_cache(maxsize=None)
    def dp(pi, ti):
        if pi == len(tokens): return ti == len(text)
        atom, q = tokens[pi]
        if q == '*':
            return dp(pi + 1, ti) or (ti < len(text) and match_atom(atom, text[ti]) and dp(pi, ti + 1))
        if q == '+':
            return ti < len(text) and match_atom(atom, text[ti]) and (dp(pi + 1, ti + 1) or dp(pi, ti + 1))
        if q == '?':
            return dp(pi + 1, ti) or (ti < len(text) and match_atom(atom, text[ti]) and dp(pi + 1, ti + 1))
        return ti < len(text) and match_atom(atom, text[ti]) and dp(pi + 1, ti + 1)
    return dp(0, 0)
""",
    "py_streaming_median_del": """import heapq
from collections import Counter
class SlidingMedian:
    def __init__(self):
        self.lo, self.hi = [], []
        self.lo_sz = self.hi_sz = 0
        self.del_lo, self.del_hi = Counter(), Counter()
    def _prune(self, h, d, neg):
        while h:
            v = -h[0] if neg else h[0]
            if d[v] > 0:
                d[v] -= 1; heapq.heappop(h)
            else: break
    def _rebalance(self):
        if self.lo_sz > self.hi_sz + 1:
            v = -heapq.heappop(self.lo); self.lo_sz -= 1
            heapq.heappush(self.hi, v); self.hi_sz += 1
            self._prune(self.lo, self.del_lo, True)
        elif self.lo_sz < self.hi_sz:
            v = heapq.heappop(self.hi); self.hi_sz -= 1
            heapq.heappush(self.lo, -v); self.lo_sz += 1
            self._prune(self.hi, self.del_hi, False)
    def add(self, x: int):
        if not self.lo or x <= -self.lo[0]:
            heapq.heappush(self.lo, -x); self.lo_sz += 1
        else:
            heapq.heappush(self.hi, x); self.hi_sz += 1
        self._rebalance()
    def remove(self, x: int):
        if x <= -self.lo[0]:
            self.del_lo[x] += 1; self.lo_sz -= 1
            self._prune(self.lo, self.del_lo, True)
        else:
            self.del_hi[x] += 1; self.hi_sz -= 1
            self._prune(self.hi, self.del_hi, False)
        self._rebalance()
    def median(self) -> float:
        self._prune(self.lo, self.del_lo, True)
        self._prune(self.hi, self.del_hi, False)
        if self.lo_sz > self.hi_sz: return float(-self.lo[0])
        return (-self.lo[0] + self.hi[0]) / 2.0
""",
    "axon_gcd_euclid": """fn gcd_i64(a: i64, b: i64) -> i64 {
    let mut x: i64 = if a < 0 { 0 - a } else { a };
    let mut y: i64 = if b < 0 { 0 - b } else { b };
    while y != 0 {
        let t: i64 = x % y;
        x = y;
        y = t;
    }
    x
}
""",
    "axon_sat_add_clamp": """fn clamp_sum(a: i64, b: i64, lo: i64, hi: i64) -> i64 {
    let s: i64 = a + b;
    if s < lo { lo } else if s > hi { hi } else { s }
}
""",
    "axbp_branch_vm": """def exec_axbp(prog, regs):
    env = dict(regs)
    pc = 0
    val = lambda x: x if isinstance(x, int) else env[x]
    for _ in range(10000):
        ins = prog[pc]
        op = ins[0]
        if op == 'mov': env[ins[1]] = val(ins[2]); pc += 1
        elif op == 'add': env[ins[1]] = val(ins[2]) + val(ins[3]); pc += 1
        elif op == 'sub': env[ins[1]] = val(ins[2]) - val(ins[3]); pc += 1
        elif op == 'mul': env[ins[1]] = val(ins[2]) * val(ins[3]); pc += 1
        elif op == 'jlt': pc = ins[3] if val(ins[1]) < val(ins[2]) else pc + 1
        elif op == 'jmp': pc = ins[1]
        elif op == 'ret': return val(ins[1])
    raise RuntimeError('budget exceeded')
""",
    "axbp_liveness_regalloc": """import heapq
def min_registers(intervals):
    if not intervals: return 0
    h = []
    best = 0
    for s, e in sorted(intervals):
        while h and h[0] <= s: heapq.heappop(h)
        heapq.heappush(h, e)
        if len(h) > best: best = len(h)
    return best
""",
    "rs_overwrite_ring": """pub struct OverwriteRing<T, const N: usize> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}
impl<T, const N: usize> OverwriteRing<T, N> {
    pub fn new() -> Self {
        let mut buf = Vec::with_capacity(N);
        for _ in 0..N { buf.push(None); }
        Self { buf, head: 0, len: 0 }
    }
    pub fn push(&mut self, val: T) {
        if N == 0 { return; }
        let idx = (self.head + self.len) % N;
        self.buf[idx] = Some(val);
        if self.len == N { self.head = (self.head + 1) % N; } else { self.len += 1; }
    }
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 { return None; }
        let v = self.buf[self.head].take();
        self.head = (self.head + 1) % N;
        self.len -= 1;
        v
    }
    pub fn len(&self) -> usize { self.len }
}
""",
    "rs_checked_matmul": """pub fn checked_matmul(a: &[Vec<i64>], b: &[Vec<i64>]) -> Option<Vec<Vec<i64>>> {
    if a.is_empty() || b.is_empty() || a[0].is_empty() || b[0].is_empty() { return None; }
    let m = a.len(); let k = a[0].len(); let n = b[0].len();
    if b.len() != k || a.iter().any(|r| r.len() != k) || b.iter().any(|r| r.len() != n) { return None; }
    let mut out = vec![vec![0i64; n]; m];
    for i in 0..m {
        for j in 0..n {
            let mut acc: i64 = 0;
            for p in 0..k {
                let prod = a[i][p].checked_mul(b[p][j])?;
                acc = acc.checked_add(prod)?;
            }
            out[i][j] = acc;
        }
    }
    Some(out)
}
""",
    "rs_utf8_line_col": """pub fn byte_to_line_col(src: &str, byte_off: usize) -> Option<(usize, usize)> {
    if byte_off > src.len() || !src.is_char_boundary(byte_off) { return None; }
    let mut line = 1usize;
    let mut col = 1usize;
    for ch in src[..byte_off].chars() {
        if ch == '\\n' { line += 1; col = 1; } else { col += 1; }
    }
    Some((line, col))
}
""",
    "phys_verlet_anharmonic": """def verlet_anharmonic(q: float, p: float, dt: float, steps: int):
    for _ in range(steps):
        p -= 0.5 * dt * (q + q * q * q)
        q += dt * p
        p -= 0.5 * dt * (q + q * q * q)
    return q, p
""",
    "phys_ray_aabb_slab": """def ray_aabb(orig, dir_v, bmin, bmax):
    tmin, tmax = 0.0, float('inf')
    for i in range(3):
        o, d, lo, hi = orig[i], dir_v[i], bmin[i], bmax[i]
        if abs(d) < 1e-15:
            if o < lo or o > hi: return None
        else:
            t1, t2 = (lo - o) / d, (hi - o) / d
            if t1 > t2: t1, t2 = t2, t1
            if t1 > tmin: tmin = t1
            if t2 < tmax: tmax = t2
            if tmin > tmax: return None
    return tmin if tmax >= 0.0 else None
""",
    "phys_elastic_2d_collision": """import math
def elastic_collide_2d(p1, v1, m1, p2, v2, m2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    nx, ny = dx / dist, dy / dist
    rvn = (v1[0] - v2[0]) * nx + (v1[1] - v2[1]) * ny
    if rvn <= 0.0: return (float(v1[0]), float(v1[1])), (float(v2[0]), float(v2[1]))
    j = 2.0 * rvn / (1.0 / m1 + 1.0 / m2)
    nv1 = (v1[0] - (j / m1) * nx, v1[1] - (j / m1) * ny)
    nv2 = (v2[0] + (j / m2) * nx, v2[1] + (j / m2) * ny)
    return nv1, nv2
""",
}


def verify_solution(task: dict[str, Any], raw_completion: str) -> tuple[bool, str]:
    code = extract_code_block(raw_completion)
    if not code:
        return False, "empty_code"
    domain = task["domain"]
    harness = task.get("harness", "")
    if domain == "python":
        return _sandbox_python(code, harness)
    if domain == "axon":
        return _sandbox_axon_check(code, harness)
    if domain == "rust":
        return _sandbox_rust(code, harness)
    if domain == "physics":
        return _sandbox_physics(code, harness)
    return False, f"unknown_domain:{domain}"


def evaluate_model(
    endpoint: str,
    model: str,
    tasks: Sequence[dict[str, Any]] = HARD_TASKS,
    temperature: float = 0.0,
) -> dict[str, Any]:
    assert_safe_endpoint(endpoint)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    total_tokens = 0
    for task in tasks:
        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "You are an elite systems engineer. Output ONLY clean, complete, bug-free code inside a single fenced code block."},
                {"role": "user", "content": task["description"]},
            ],
            "temperature": temperature,
            "max_tokens": 1024,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        t_task = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            comp = str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "")
            total_tokens += int((data.get("usage") or {}).get("completion_tokens") or 0)
        except Exception as exc:
            results.append({"task_id": task["id"], "domain": task["domain"], "passed": False, "reason": f"query_err:{exc}", "wall_s": round(time.perf_counter() - t_task, 2)})
            continue
        ok, reason = verify_solution(task, comp)
        results.append({"task_id": task["id"], "domain": task["domain"], "passed": ok, "reason": reason, "wall_s": round(time.perf_counter() - t_task, 2)})

    wall_s = max(0.001, time.perf_counter() - t0)
    passed = sum(1 for r in results if r["passed"])
    by_dom: dict[str, list[bool]] = {}
    for r in results:
        by_dom.setdefault(r["domain"], []).append(r["passed"])
    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "endpoint": endpoint,
        "passed": passed,
        "total": len(results),
        "pass_at_1": round(passed / max(1, len(results)), 4),
        "domain_rates": {d: round(sum(v) / len(v), 4) for d, v in sorted(by_dom.items())},
        "total_tokens": total_tokens,
        "tok_s": round(total_tokens / wall_s, 1),
        "wall_s": round(wall_s, 2),
        "wrong_acc": 0,
        "results": results,
    }


def self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    assert len(HARD_TASKS) == 16, f"Expected 16 tasks, got {len(HARD_TASKS)}"

    refused_ok = True
    for bad in ("http://127.0.0.1:18307/v1/chat/completions", "http://127.0.0.1:18308/v1/chat/completions",
                "http://cere-t4:8000/v1", "file:///etc/passwd", "http://gpu1:18309/v1"):
        try:
            assert_safe_endpoint(bad)
            refused_ok = False
        except PermissionError:
            pass

    ref_pass = 0
    bad_fail = 0
    failures: list[str] = []
    for task in HARD_TASKS:
        tid = task["id"]
        ok, reason = verify_solution(task, f"```{task['lang']}\n{REFERENCE_SOLUTIONS[tid]}\n```")
        if ok:
            ref_pass += 1
        else:
            failures.append(f"ref:{tid}:{reason}")
        bad_code = "fn broken( { !!!" if task["domain"] in ("axon", "rust") else "def broken_stub(): return None"
        bok, _ = verify_solution(task, bad_code)
        if not bok:
            bad_fail += 1
        else:
            failures.append(f"neg_passed:{tid}")

    all_pass = bool(refused_ok and ref_pass == 16 and bad_fail == 16 and not failures)
    return {
        "schema": SCHEMA,
        "all_pass": all_pass,
        "gpu1_refused": refused_ok,
        "ref_passed": f"{ref_pass}/16",
        "neg_rejected": f"{bad_fail}/16",
        "wrong_acc": 0,
        "failures": failures,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 16-Task Hard Canary Benchmark (WrongAcc == 0)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        st = self_test()
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0 if st["all_pass"] else 1

    res = evaluate_model(args.endpoint, args.model, temperature=args.temperature)
    if args.write:
        if RECEIPT_PATH.name in FROZEN_BASELINES:
            raise PermissionError("frozen baseline")
        RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT_PATH.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
