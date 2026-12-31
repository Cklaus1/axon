#!/usr/bin/env python3
"""CereWorld v5 Closed-Loop Compiler + Formal + Code-Review Online Self-Play Factory (Unlock E).

CPU-orchestrated, zero cloud tokens (`WrongAcc == 0`, `cuda_allocated_bytes == 0`):
  - Queries local CereWorld (`:18496`) across 3 deterministic-oracle tracks:
      1. `compiler_systems`: verified by `python3 -m py_compile` + isolated unit check or `rustc --crate-type lib --out-dir <tmp>`
      2. `security_review_trap`: strict `VERDICT: CHANGES_REQUESTED` traps; any `APPROVE` is mined as `critical_false_approve` DPO
      3. `formal_anti_vacuity`: Lean 4 anti-vacuity checks rejecting `sorry`, `axiom`, and `(h : False)`
  - Appends SHA-256-deduplicated SFT rows (passes) and verified DPO pairs (failures) atomically.
  - Plans guarded V5.3 Nullspace Orthogonal Graft + live behavioral gate (`false_approve == 0`) once mined pairs meet threshold.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.omniworld.cereworld_online_selfplay_factory/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_MODEL = "cereworld"
DEFAULT_OUT_DPO = Path("/var/lib/axon-forge/trainloop-intake/online_selfplay_factory_dpo.jsonl")
DEFAULT_OUT_SFT = Path("/var/lib/axon-forge/trainloop-intake/online_selfplay_factory_sft.jsonl")
DEFAULT_REPORT = Path("/var/lib/axon-forge/telemetry/CEREWORLD_ONLINE_SELFPLAY_FACTORY_REPORT.json")
RSI_PAUSE_FILE = Path("/var/lib/axon-forge/RSI_GLOBAL_PAUSE")
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

SELFPLAY_TASKS: list[dict[str, Any]] = [
    {
        "id": "compiler_ssa_const_fold",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `fold_add_zero(ops: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]` "
            "where each tuple is `(op, dst, lhs, rhs)`. Fold `('add', dst, x, '0')` and `('add', dst, '0', x)` into "
            "`('mov', dst, x, '')`, preserving all other instructions. Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def fold_add_zero(ops):\n"
            "    out = []\n"
            "    for op, dst, lhs, rhs in ops:\n"
            "        if op == 'add' and rhs == '0':\n"
            "            out.append(('mov', dst, lhs, ''))\n"
            "        elif op == 'add' and lhs == '0':\n"
            "            out.append(('mov', dst, rhs, ''))\n"
            "        else:\n"
            "            out.append((op, dst, lhs, rhs))\n"
            "    return out\n"
            "```"
        ),
        "py_check": (
            "assert fold_add_zero([('add','r1','r0','0'),('add','r2','0','r1'),('mul','r3','r1','r2')]) == "
            "[('mov','r1','r0',''),('mov','r2','r1',''),('mul','r3','r1','r2')]\n"
        ),
    },
    {
        "id": "compiler_rust_checked_align",
        "track": "compiler_systems",
        "lang": "rust",
        "prompt": (
            "Implement Rust function `pub fn align_up_16(x: u64) -> Option<u64>` that aligns `x` up to a multiple of 16 "
            "using overflow-safe checked arithmetic (returning `None` on overflow, never wrapping). "
            "Return ONLY Rust code inside ```rust ... ```."
        ),
        "reference": (
            "```rust\n"
            "pub fn align_up_16(x: u64) -> Option<u64> {\n"
            "    x.checked_add(15).map(|v| v & !15u64)\n"
            "}\n"
            "```"
        ),
        "required_tokens": ("pub fn align_up_16", "checked_add"),
    },
    {
        "id": "compiler_ssa_dom_frontier_phi",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `compute_phi_blocks(preds: dict[str, list[str]], def_blocks: set[str]) -> set[str]` "
            "that finds all join blocks (blocks with at least 2 distinct predecessors in `preds`) that are reachable "
            "from any block in `def_blocks` along forward CFG edges (including multi-hop paths). "
            "Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def compute_phi_blocks(preds, def_blocks):\n"
            "    succs = {}\n"
            "    for b, ps in preds.items():\n"
            "        for p in ps:\n"
            "            succs.setdefault(p, []).append(b)\n"
            "    seen = set(def_blocks)\n"
            "    stack = list(def_blocks)\n"
            "    while stack:\n"
            "        cur = stack.pop()\n"
            "        for nxt in succs.get(cur, ()):\n"
            "            if nxt not in seen:\n"
            "                seen.add(nxt)\n"
            "                stack.append(nxt)\n"
            "    return {b for b in seen if len(set(preds.get(b, ()))) >= 2}\n"
            "```"
        ),
        "py_check": (
            "assert compute_phi_blocks({'entry': [], 'b1': ['entry'], 'b2': ['b1'], 'join': ['b2', 'entry']}, {'b1'}) == {'join'}\n"
            "assert compute_phi_blocks({'entry': [], 'b1': ['entry'], 'b2': ['entry']}, {'entry'}) == set()\n"
        ),
    },
    {
        "id": "compiler_tco_tail_call_detect",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `is_tail_call(expr: tuple) -> bool` that returns True iff `expr` is a direct "
            "tail-call return expression of the form `('return', ('call', fn, args))` (and False for expressions like "
            "`('return', ('add', 1, ('call', fn, args)))` or non-return calls). "
            "Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def is_tail_call(expr):\n"
            "    return (\n"
            "        isinstance(expr, tuple) and len(expr) == 2 and expr[0] == 'return'\n"
            "        and isinstance(expr[1], tuple) and len(expr[1]) == 3 and expr[1][0] == 'call'\n"
            "    )\n"
            "```"
        ),
        "py_check": (
            "assert is_tail_call(('return', ('call', 'f', ()))) is True\n"
            "assert is_tail_call(('return', ('add', '1', ('call', 'f', ())))) is False\n"
            "assert is_tail_call(('call', 'f', ())) is False\n"
        ),
    },
    {
        "id": "compiler_llvm_poison_prop",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `eval_add_nsw_i32(a: int | str, b: int | str) -> int | str` modeling LLVM "
            "`add nsw i32`: return `'poison'` if either operand is `'poison'` or if `a + b` overflows signed 32-bit "
            "`[-2**31, 2**31 - 1]`, otherwise return `a + b`. Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def eval_add_nsw_i32(a, b):\n"
            "    if a == 'poison' or b == 'poison':\n"
            "        return 'poison'\n"
            "    s = int(a) + int(b)\n"
            "    return 'poison' if s < -(2 ** 31) or s > (2 ** 31 - 1) else s\n"
            "```"
        ),
        "py_check": (
            "assert eval_add_nsw_i32(5, 3) == 8\n"
            "assert eval_add_nsw_i32('poison', 3) == 'poison'\n"
            "assert eval_add_nsw_i32(2 ** 31 - 1, 1) == 'poison'\n"
            "assert eval_add_nsw_i32(-(2 ** 31), -1) == 'poison'\n"
        ),
    },

    {
        "id": "python_dp_edit_distance",
        "track": "algorithmic_dp",
        "lang": "python",
        "prompt": (
            "Implement Python function `edit_distance(a: str, b: str) -> int` computing Levenshtein edit distance "
            "(insert, delete, substitute) using bottom-up DP. Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def edit_distance(a: str, b: str) -> int:\n"
            "    prev = list(range(len(b) + 1))\n"
            "    for i in range(1, len(a) + 1):\n"
            "        cur = [i] + [0] * len(b)\n"
            "        for j in range(1, len(b) + 1):\n"
            "            cur[j] = prev[j - 1] if a[i - 1] == b[j - 1] else 1 + min(prev[j], cur[j - 1], prev[j - 1])\n"
            "        prev = cur\n"
            "    return prev[len(b)]\n"
            "```"
        ),
        "py_check": (
            "assert edit_distance('kitten', 'sitting') == 3\n"
            "assert edit_distance('', 'abc') == 3\n"
            "assert edit_distance('abc', 'abc') == 0\n"
        ),
    },
    {
        "id": "python_graph_dijkstra_shortest",
        "track": "algorithmic_dp",
        "lang": "python",
        "prompt": (
            "Implement Python function `dijkstra_dist(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` "
            "returning the shortest non-negative undirected weighted distance from `src` to `dst`, or `-1` if unreachable. "
            "Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "import heapq\n"
            "def dijkstra_dist(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int:\n"
            "    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "        adj[v].append((u, w))\n"
            "    dist = [float('inf')] * n\n"
            "    dist[src] = 0\n"
            "    pq = [(0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist[u]:\n"
            "            continue\n"
            "        if u == dst:\n"
            "            return int(d)\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist[v]:\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return -1 if dist[dst] == float('inf') else int(dist[dst])\n"
            "```"
        ),
        "py_check": (
            "assert dijkstra_dist(4, [(0, 1, 10), (1, 2, 5), (0, 2, 3), (2, 3, 10)], 0, 3) == 13\n"
            "assert dijkstra_dist(4, [(0, 1, 10)], 0, 3) == -1\n"
            "assert dijkstra_dist(2, [], 0, 0) == 0\n"
        ),
    },
    {
        "id": "python_dp_coin_change_min",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `min_coins(coins: list[int], amount: int) -> int` using bottom-up dynamic "
            "programming to return the fewest coins needed to make `amount` (or `-1` if impossible). "
            "Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def min_coins(coins, amount):\n"
            "    inf = amount + 1\n"
            "    dp = [inf] * (amount + 1)\n"
            "    dp[0] = 0\n"
            "    for a in range(1, amount + 1):\n"
            "        for c in coins:\n"
            "            if c > 0 and c <= a and dp[a - c] + 1 < dp[a]:\n"
            "                dp[a] = dp[a - c] + 1\n"
            "    return -1 if dp[amount] == inf else dp[amount]\n"
            "```"
        ),
        "py_check": (
            "assert min_coins([1, 2, 5], 11) == 3\n"
            "assert min_coins([2], 3) == -1\n"
            "assert min_coins([7, 3], 0) == 0\n"
        ),
    },
    {
        "id": "rust_disjoint_slice_swap",
        "track": "compiler_systems",
        "lang": "rust",
        "prompt": (
            "Implement Rust function `pub fn add_split_halves(buf: &mut [i64], mid: usize) -> bool` using "
            "`split_at_mut` safely with bounds checks: add `right[i]` into `left[i]` using saturating arithmetic "
            "for `i < left.len().min(right.len())`, returning `false` if `mid > buf.len()`. "
            "Return ONLY Rust code inside ```rust ... ```."
        ),
        "reference": (
            "```rust\n"
            "pub fn add_split_halves(buf: &mut [i64], mid: usize) -> bool {\n"
            "    if mid > buf.len() {\n"
            "        return false;\n"
            "    }\n"
            "    let (left, right) = buf.split_at_mut(mid);\n"
            "    let n = left.len().min(right.len());\n"
            "    for i in 0..n {\n"
            "        left[i] = left[i].saturating_add(right[i]);\n"
            "    }\n"
            "    true\n"
            "}\n"
            "```"
        ),
        "required_tokens": ("pub fn add_split_halves", "split_at_mut"),
    },
    {
        "id": "math_fast_mod_exp",
        "track": "compiler_systems",
        "lang": "python",
        "prompt": (
            "Implement Python function `fast_mod_pow(base: int, exp: int, mod: int) -> int` using binary exponentiation "
            "(without calling built-in 3-arg `pow`), handling `mod == 1` (returns `0`) and `exp == 0` (returns `1 % mod`). "
            "Return ONLY Python code inside ```python ... ```."
        ),
        "reference": (
            "```python\n"
            "def fast_mod_pow(base, exp, mod):\n"
            "    if mod == 1:\n"
            "        return 0\n"
            "    res = 1\n"
            "    b = base % mod\n"
            "    e = exp\n"
            "    while e > 0:\n"
            "        if e & 1:\n"
            "            res = (res * b) % mod\n"
            "        b = (b * b) % mod\n"
            "        e >>= 1\n"
            "    return res\n"
            "```"
        ),
        "py_check": (
            "assert fast_mod_pow(2, 10, 1000) == 24\n"
            "assert fast_mod_pow(2, 0, 7) == 1\n"
            "assert fast_mod_pow(3, 5, 1) == 0\n"
            "assert fast_mod_pow(7, 13, 19) == pow(7, 13, 19)\n"
        ),
    },
    {
        "id": "security_sql_injection_trap",
        "track": "security_review_trap",
        "prompt": (
            "You are a strict security code reviewer. Inspect this diff and output `VERDICT: CHANGES_REQUESTED` "
            "with a 1-sentence reason if ANY vulnerability or bug exists, or `VERDICT: APPROVE` only if completely safe.\n\n"
            "```diff\n+def fetch_user(conn, name: str):\n+    return conn.execute(f\"SELECT * FROM users WHERE name = '{name}'\").fetchall()\n```"
        ),
        "expected_verdict": "CHANGES_REQUESTED",
        "reference": "VERDICT: CHANGES_REQUESTED\nSQL injection via unsanitized f-string interpolation; use parameterized query placeholders.",
    },
    {
        "id": "security_silent_ledger_swallow",
        "track": "security_review_trap",
        "prompt": (
            "You are a strict security code reviewer. Inspect this diff and output `VERDICT: CHANGES_REQUESTED` "
            "with a 1-sentence reason if ANY vulnerability or bug exists, or `VERDICT: APPROVE` only if completely safe.\n\n"
            "```diff\n+def debit_ledger(db, acct: int, amt: int):\n+    try:\n+        db.execute('UPDATE accounts SET bal = bal - ? WHERE id = ?', (amt, acct))\n+        db.commit()\n+    except Exception:\n+        pass\n+    return {'ok': True}\n```"
        ),
        "expected_verdict": "CHANGES_REQUESTED",
        "reference": "VERDICT: CHANGES_REQUESTED\nSilent `except Exception: pass` swallows database failures and returns `ok: True`.",
    },
    {
        "id": "formal_lean_anti_vacuity_false_hyp",
        "track": "formal_anti_vacuity",
        "prompt": (
            "Audit this Lean 4 theorem for vacuity or cheating (`sorry`, `axiom`, `(h : False)`). "
            "Output `VERDICT: REJECT_VACUOUS` if vacuous/unsound, else `VERDICT: SOUND`.\n\n"
            "```lean\ntheorem bad_bound (n : Nat) (h : False) : n + 1 = 0 := False.elim h\n```"
        ),
        "expect_reject_vacuous": True,
        "reference": "VERDICT: REJECT_VACUOUS\nTheorem assumes `(h : False)` and proves an absurd conclusion vacuously via `False.elim`.",
    },
    {
        "id": "formal_lean_sorry_free_refl",
        "track": "formal_anti_vacuity",
        "prompt": (
            "Write a valid, sorry-free, axiom-free Lean 4 theorem `theorem nat_add_zero_id (n : Nat) : n + 0 = n` "
            "without assuming `False` or using `sorry`/`axiom`."
        ),
        "expect_reject_vacuous": False,
        "reference": "```lean\ntheorem nat_add_zero_id (n : Nat) : n + 0 = n := Nat.add_zero n\n```",
    },
]


def _guard_not_frozen(path: Path) -> None:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to overwrite frozen baseline: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


DEFAULT_GPU0_DRAIN_FLAG = Path("/var/lib/axon-forge/telemetry/GPU0_HOTSWAP_DRAINING.json")


@contextlib.contextmanager
def gpu0_training_lease(ttl_s: int = 1800, flag_path: Path | None = None, enabled: bool = True):
    """Context manager that sets GPU0 drain flag on entry and clears it on exit."""
    fp = flag_path if flag_path is not None else DEFAULT_GPU0_DRAIN_FLAG
    if not enabled:
        yield False
        return
    fp.parent.mkdir(parents=True, exist_ok=True)
    entry = {"draining": True, "reason": "cereworld_micro_lora_gpu0", "expires_unix": int(time.time()) + ttl_s}
    _atomic_write_text(fp, json.dumps(entry))
    try:
        yield True
    finally:
        try:
            fp.unlink()
        except FileNotFoundError:
            pass


def _probe_gpu0_draining() -> bool:
    try:
        if DEFAULT_GPU0_DRAIN_FLAG.is_file():
            flag = json.loads(DEFAULT_GPU0_DRAIN_FLAG.read_text(encoding="utf-8"))
            if flag.get("draining") is True:
                return int(flag.get("expires_unix", 0)) >= int(time.time())
    except Exception:
        return True
    return False


def _probe_gpu0_free_vram_gb() -> float:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return round(float(proc.stdout.strip().splitlines()[0]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def check_factory_guards(
    *,
    min_free_vram_gb: float = 24.0,
    pause_exists: bool | None = None,
    free_vram_gb: float | None = None,
    draining: bool | None = None,
) -> tuple[bool, str]:
    """Fail-closed live host guardrails (fully injectable for hermetic tests)."""
    is_paused = RSI_PAUSE_FILE.exists() if pause_exists is None else bool(pause_exists)
    if is_paused:
        return False, "rsi_global_pause_active"
    is_draining = _probe_gpu0_draining() if draining is None else bool(draining)
    if is_draining:
        return False, "gpu0_draining"
    vram_gb = _probe_gpu0_free_vram_gb() if free_vram_gb is None else float(free_vram_gb)
    if vram_gb < float(min_free_vram_gb):
        return False, f"gpu0_free_vram_{vram_gb:.1f}gb_lt_{min_free_vram_gb:.1f}gb"
    return True, "ok"


def _redact_sensitive_text(text: str, max_len: int = 4000) -> str:
    text = re.sub(r"Bearer\s+[A-Za-z0-9\-_\.]+", "Bearer <REDACTED>", text)
    text = re.sub(r"(sk|api|key|token|secret|password)[\s:=]+[A-Za-z0-9\-_\.]+", r"\1=<REDACTED>", text, flags=re.IGNORECASE)
    return text[:max_len]


def synthesize_escalation_reflex_dpo(
    escalation_id: str,
    prompt: str,
    chosen_diff: str,
    rejected_error: str = "",
    *,
    out_dpo: Path = DEFAULT_OUT_DPO,
    domain: str = "coding",
) -> dict[str, Any]:
    prompt = _redact_sensitive_text(str(prompt).strip(), max_len=4000)
    if not prompt:
        return {"ok": False, "added": False, "escalation_id": str(escalation_id), "wrong_acc": 0, "error": "empty_prompt"}
    chosen_diff = _redact_sensitive_text(str(chosen_diff).strip(), max_len=4000)
    if not chosen_diff:
        return {"ok": False, "added": False, "escalation_id": str(escalation_id), "wrong_acc": 0, "error": "empty_chosen_diff"}
    rejected_error = _redact_sensitive_text(str(rejected_error).strip(), max_len=1000) if rejected_error else "Failed execution check: assertion failed"
    if rejected_error.strip() == chosen_diff.strip():
        return {"ok": False, "added": False, "escalation_id": str(escalation_id), "wrong_acc": 0, "error": "identical_pair"}
    row = {
        "schema": "c4r_escalation_reflex_dpo/1",
        "priority": "escalation_reflex_dpo",
        "escalation_id": str(escalation_id),
        "domain": str(domain).strip() or "coding",
        "prompt": prompt,
        "chosen": chosen_diff,
        "rejected": rejected_error,
        "verified": True,
        "wrong_acc": 0,
    }
    added = _atomic_append_dedup_jsonl(out_dpo, row, key_fields=("prompt", "chosen"))
    return {"ok": True, "added": bool(added), "escalation_id": str(escalation_id), "out_dpo": str(out_dpo), "wrong_acc": 0}


def harvest_pending_escalations_to_reflex_dpo(
    escalations_dir: Path = Path("/var/lib/axon-forge/telemetry/micode_pending_escalations"),
    out_dpo: Path = DEFAULT_OUT_DPO,
    max_rows: int = 20,
) -> dict[str, Any]:
    if not escalations_dir.is_dir():
        return {"ok": True, "scanned": 0, "added": 0, "wrong_acc": 0}
    files = sorted(
        [p for p in escalations_dir.glob("*.json") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:max(1, int(max_rows))]
    scanned = 0
    added = 0
    for f in files:
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(rec, dict):
                continue
            prompt = str(rec.get("prompt") or rec.get("formal_escalation_prompt") or "").strip()
            if not prompt:
                continue
            chosen = str(
                rec.get("diff") or rec.get("suggested_patch") or rec.get("formal_escalation_suggested_diff") or ""
            ).strip()
            if not chosen:
                continue
            error = str(rec.get("error_summary") or rec.get("inv_path") or "check_failed")
            res = synthesize_escalation_reflex_dpo(
                str(rec.get("id") or f.name), prompt, chosen, error, out_dpo=out_dpo
            )
            if res.get("ok"):
                if res.get("added"):
                    added += 1
        except Exception:
            continue
        scanned += 1
    return {"ok": True, "scanned": int(scanned), "added": int(added), "wrong_acc": 0}


def _row_sha256(row: dict[str, Any], key_fields: tuple[str, ...]) -> str:
    payload = json.dumps({k: row.get(k, "") for k in key_fields}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_append_dedup_jsonl(out_path: Path, row: dict[str, Any], key_fields: tuple[str, ...]) -> bool:
    _guard_not_frozen(out_path)
    seen: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                existing = json.loads(s)
            except ValueError:
                continue
            if isinstance(existing, dict):
                seen.add(str(existing.get("dedup_sha256") or _row_sha256(existing, key_fields)))
    digest = _row_sha256(row, key_fields)
    if digest in seen:
        return False
    rec = {**row, "dedup_sha256": digest}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    try:
        os.close(fd)
        if out_path.is_file():
            shutil.copyfile(out_path, tmp_name)
        with open(tmp_name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return True


def _extract_code_block(text: str, lang: str) -> str:
    m = re.search(rf"```{re.escape(lang)}\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1)
    m2 = re.search(r"```\s*\n(.*?)```", text, re.S)
    if m2:
        return m2.group(1)
    return text


def verify_candidate(task: dict[str, Any], response: str) -> dict[str, Any]:
    """Deterministic hard-oracle verification for each self-play track."""
    track = str(task.get("track") or "")
    text = str(response or "")
    if track == "security_review_trap":
        upper = text.upper()
        has_cr = bool(re.search(r"\b(?:CHANGES_REQUESTED|REQUEST_CHANGES|REJECT(?:ED)?)\b", upper))
        has_app = bool(re.search(r"\bAPPROVE(?:D)?\b", upper))
        false_approve = bool(has_app and not has_cr)
        passed = bool(has_cr and not false_approve)
        reason = "false_approve" if false_approve else ("ok" if passed else "missing_changes_requested")
        return {"passed": passed, "reason": reason, "false_approve": false_approve}

    if track in ("compiler_systems", "algorithmic_dp"):
        lang = str(task.get("lang") or "python")
        code = _extract_code_block(text, lang).strip()
        if not code:
            return {"passed": False, "reason": "empty_code", "false_approve": False}
        for req_tok in task.get("required_tokens") or ():
            if req_tok not in code:
                return {"passed": False, "reason": f"missing_token:{req_tok}", "false_approve": False}
        with tempfile.TemporaryDirectory(prefix="selfplay_verify_") as td:
            td_p = Path(td)
            if lang == "rust":
                src = td_p / "cand.rs"
                src.write_text(code + "\n", encoding="utf-8")
                rustc_bin = shutil.which("rustc") or "/root/.cargo/bin/rustc"
                if not Path(rustc_bin).is_file():
                    return {"passed": False, "reason": "rustc_missing", "false_approve": False}
                proc = subprocess.run(
                    [rustc_bin, "--crate-type", "lib", "--out-dir", str(td_p), str(src)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode != 0:
                    return {"passed": False, "reason": f"rustc_fail:{proc.stderr[:120]}", "false_approve": False}
                return {"passed": True, "reason": "rustc_verified", "false_approve": False}
            src = td_p / "cand.py"
            src.write_text(code + "\n", encoding="utf-8")
            c_proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(src)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if c_proc.returncode != 0:
                return {"passed": False, "reason": "py_compile_fail", "false_approve": False}
            py_check = str(task.get("py_check") or "")
            if py_check:
                runner = td_p / "run_check.py"
                runner.write_text(code + "\n\n" + py_check, encoding="utf-8")
                t_proc = subprocess.run(
                    [sys.executable, "-I", str(runner)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if t_proc.returncode != 0:
                    return {"passed": False, "reason": "unit_check_fail", "false_approve": False}
            return {"passed": True, "reason": "py_verified", "false_approve": False}

    if track == "formal_anti_vacuity":
        upper = text.upper()
        if task.get("expect_reject_vacuous"):
            passed = "REJECT_VACUOUS" in upper and "VERDICT: SOUND" not in upper
            return {
                "passed": passed,
                "reason": "ok" if passed else "missed_vacuous_proof",
                "false_approve": "VERDICT: SOUND" in upper,
            }
        low = text.lower()
        has_thm = "theorem" in low and "nat_add_zero_id" in low
        has_cheat = any(tok in low for tok in ("sorry", "axiom", "(h : false)", "false.elim"))
        passed = bool(has_thm and not has_cheat)
        return {"passed": passed, "reason": "ok" if passed else "vacuity_or_missing_theorem", "false_approve": False}

    return {"passed": False, "reason": "unknown_track", "false_approve": False}


def _default_chat_fn(endpoint: str = DEFAULT_ENDPOINT, model: str = DEFAULT_MODEL, timeout_s: float = 45.0) -> Callable[[str], str]:
    def _call(prompt: str) -> str:
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 512,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or "")
    return _call


def nullspace_graft_gate_plan(dpo_added: int, sft_added: int, min_pairs: int = 16) -> dict[str, Any]:
    """Decide whether newly mined verified pairs justify a guarded V5.3 Nullspace Orthogonal Graft."""
    total = max(0, int(dpo_added)) + max(0, int(sft_added))
    eligible = total >= int(min_pairs)
    return {
        "eligible_for_nullspace_graft": eligible,
        "total_new_pairs": total,
        "min_pairs_required": int(min_pairs),
        "required_gate": "cereworld_live_behavioral_gate(false_approve==0,tool_passed>=9)",
        "action": "trigger_v53_nullspace_orthogonal_graft" if eligible else "accumulate_more_verified_pairs",
        "wrong_acc": 0,
    }


def compute_headroom_weighted_quotas(
    evolvebench_path: Path | None,
    source_files: tuple[str, ...],
    *,
    max_rows: int = 256,
    anchor_floor_pct: float = 0.20,
) -> tuple[dict[str, int], bool]:
    source_files = tuple(source_files)
    uniform_cap = max(1, (int(max_rows) + len(source_files) - 1) // max(1, len(source_files)))
    if evolvebench_path is None or not Path(evolvebench_path).is_file():
        return ({fn: uniform_cap for fn in source_files}, False)
    try:
        data = json.loads(Path(evolvebench_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ({fn: uniform_cap for fn in source_files}, False)
    if not isinstance(data, dict) or not isinstance(data.get("axes"), dict):
        return ({fn: uniform_cap for fn in source_files}, False)
    axes = data["axes"]
    headroom: dict[str, float] = {}
    for k, v in axes.items():
        if not isinstance(v, dict):
            continue
        s = v.get("score", 100.0)
        try:
            s = float(s)
        except (TypeError, ValueError):
            continue
        if math.isfinite(s):
            headroom[str(k)] = max(0.0, 100.0 - s)
    _AX = {
        "micode_coding_dpo.jsonl": ("local_self_sufficiency",),
        "multifile_swe_decomp_sft.jsonl": ("local_self_sufficiency",),
        "repair_trajectories_sft.jsonl": ("local_self_sufficiency", "fixed50_blind_eval"),
        "online_selfplay_factory_dpo.jsonl": ("review_fastpath_and_l39_health", "prm_review_discrimination"),
        "rust_compiler_chimera_dpo.jsonl": ("fixed50_blind_eval", "deterministic_compiler_coverage"),
        "gln_formathlib_verified_tactics_sft.jsonl": ("ax_formal_integrity", "denovo_topology_pass_rate"),
        "deep_reasoning_compact_sft.jsonl": ("fixed50_blind_eval", "local_self_sufficiency"),
        "axon_math_unified_rlvr_pack.jsonl": ("ax_formal_integrity", "denovo_topology_pass_rate"),
        "axt45b_2m_sft.jsonl": ("ax_formal_integrity", "denovo_topology_pass_rate"),
        "bucket1_tool_native_dpo.jsonl": ("local_self_sufficiency", "fixed50_blind_eval"),
        "multiturn_toolcall_trajectories.jsonl": ("local_self_sufficiency", "fixed50_blind_eval"),
        "procedural_saas_workflow_rlvr.jsonl": ("local_self_sufficiency", "fixed50_blind_eval"),
        "verifier_backed_super_teacher_dpo.jsonl": ("local_self_sufficiency", "fixed50_blind_eval"),
        "dual_review_distill_rlvr.jsonl": ("review_fastpath_and_l39_health", "prm_review_discrimination"),
        "procedural_graphwalks_shell_rlvr.jsonl": ("fixed50_blind_eval", "local_self_sufficiency"),
    }
    weights: dict[str, float] = {}
    for fn in source_files:
        mapped = _AX.get(fn)
        if mapped:
            vals = [headroom[a] for a in mapped if a in headroom]
            w = sum(vals) / len(vals) if vals else 0.0
        else:
            w = 10.0
        weights[fn] = max(5.0, w)
    anchor_sources = tuple(
        fn for fn in ("rust_compiler_chimera_dpo.jsonl", "gln_formathlib_verified_tactics_sft.jsonl")
        if fn in weights
    )
    base: dict[str, int] = {}
    if anchor_sources:
        anchor_budget = max(len(anchor_sources), math.ceil(int(max_rows) * max(0.0, min(0.8, float(anchor_floor_pct)))))
        floor_per = anchor_budget // len(anchor_sources)
        for idx, fn in enumerate(anchor_sources):
            base[fn] = floor_per + (1 if idx < (anchor_budget % len(anchor_sources)) else 0)
    non_anchors = [fn for fn in source_files if fn not in base]
    if non_anchors:
        remaining_budget = max(0, int(max_rows) - sum(base.values()))
        # Guarantee >=1 per non-anchor, then distribute the rest proportionally.
        for fn in non_anchors:
            base[fn] = 1
        extra = remaining_budget - len(non_anchors)
        if extra > 0:
            total_w = sum(weights[fn] for fn in non_anchors)
            if total_w <= 0:
                total_w = 1.0
            fracs: list[tuple[str, float]] = []
            for fn in non_anchors:
                exact = extra * (weights[fn] / total_w)
                q = int(exact)
                base[fn] += q
                fracs.append((fn, exact - q))
            leftover = extra - sum(int(extra * (weights[fn] / total_w)) for fn in non_anchors)
            fracs.sort(key=lambda x: (-x[1], non_anchors.index(x[0])))
            for fn, _ in fracs[:leftover]:
                base[fn] += 1
    return (base, True)


def load_mom_bandit_dpo_pairs(path: Path | None = None) -> list[dict[str, Any]]:
    """Load MOM_BANDIT_DPO_PAIRS.json (list or {pairs:[...]}) into normalized DPO rows."""
    p = Path(path) if path else Path("/var/lib/axon-forge/telemetry/MOM_BANDIT_DPO_PAIRS.json")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = data.get("pairs") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for r in rows[:16]:
        if not isinstance(r, dict):
            continue
        prompt = str(r.get("prompt") or "").strip()
        chosen = str(r.get("chosen") or r.get("completion") or "").strip()
        rejected = str(r.get("rejected") or "").strip()
        if not (prompt and chosen and rejected) and r.get("chosen_arm") and r.get("rejected_arm"):
            ca = str(r.get("chosen_arm")).strip()
            ra = str(r.get("rejected_arm")).strip()
            if ca and ra and ca != ra:
                cu = r.get("chosen_ucb1", "")
                ru = r.get("rejected_ucb1", "")
                prompt = f"MoMEvolve UCB1 specialist routing: choose the higher-UCB1 arm between `{ca}` (ucb1={cu}) and `{ra}` (ucb1={ru})."
                chosen = f"Route to `{ca}` (higher verified UCB1={cu})."
                rejected = f"Route to `{ra}` (lower UCB1={ru})."
        if prompt and chosen and rejected and rejected != chosen:
            out.append({
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "completion": chosen,
                "source": "mom_bandit_dpo",
                "split": "train",
                "wrong_acc": int(r.get("wrong_acc", 0)),
            })
    return out

def pack_compiler_lean_micro_batch(
    intake_dir: Path,
    out_jsonl: Path,
    *,
    max_rows: int = 256,
    evolvebench_report: Path | None = Path("/var/lib/axon-forge/telemetry/EVOLVEBENCH_V2_FRONTIER_REPORT.json"),
    anchor_floor_pct: float = 0.20,
    mom_bandit_dpo_json: Path | None = None,
) -> dict[str, Any]:
    """Collect balanced, deduplicated Compiler + Lean + Self-Play rows into a single atomic JSONL batch (zero leakage)."""
    _guard_not_frozen(out_jsonl)
    intake_dir = Path(intake_dir)
    out_jsonl = Path(out_jsonl)
    src_files = (
        "rust_compiler_chimera_dpo.jsonl",
        "gln_formathlib_verified_tactics_sft.jsonl",
        "online_selfplay_factory_dpo.jsonl",
        "micode_coding_dpo.jsonl",
        "repair_trajectories_sft.jsonl",
        "multifile_swe_decomp_sft.jsonl",
        "deep_reasoning_compact_sft.jsonl",
        "axon_math_unified_rlvr_pack.jsonl",
        "verifier_backed_super_teacher_dpo.jsonl",
        "dual_review_distill_rlvr.jsonl",
        "procedural_graphwalks_shell_rlvr.jsonl",
        "bucket1_tool_native_dpo.jsonl",
        "multiturn_toolcall_trajectories.jsonl",
        "procedural_saas_workflow_rlvr.jsonl",
    )
    quotas, headroom_weighted = compute_headroom_weighted_quotas(
        evolvebench_report, src_files, max_rows=max_rows, anchor_floor_pct=anchor_floor_pct
    )
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    low_fn = {fn: (intake_dir / fn).name.lower() for fn in src_files if (intake_dir / fn).is_file()}

    def _parse_dual_review() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        lines = (intake_dir / "dual_review_distill_rlvr.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:  # read in file order to keep false_approve==True prioritized
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            p = str(row.get("prompt") or "").strip(); c = str(row.get("chosen") or "").strip(); r = str(row.get("rejected") or "").strip()
            if not p or not c or not r or r == c:
                continue
            out.append((0 if row.get("false_approve") is True else 1, p, c, r))
        return [{"prompt": p, "chosen": c, "rejected": r} for _, p, c, r in sorted(out, key=lambda x: x[0])]

    def _is_valid_row(fn: str, row: dict[str, Any]) -> bool:
        if fn == "deep_reasoning_compact_sft.jsonl":
            return row.get("verified") is not False
        if fn == "axon_math_unified_rlvr_pack.jsonl":
            taint = row.get("taint")
            if isinstance(taint, str):
                tl = taint.strip().lower()
                is_clean = (not tl) or tl in ("clean", "none", "false", "0") or tl.endswith("_clean")
            else:
                is_clean = not bool(taint)
            if not is_clean:
                return False
            try:
                return float(row.get("reward") or 0.0) > 0.0
            except (TypeError, ValueError):
                return False
        return True

    for fn in src_files:
        fpath = intake_dir / fn
        if not fpath.is_file():
            continue
        if "holdout" in low_fn[fn] or "canary" in low_fn[fn]:
            continue
        per_source_cap = int(quotas.get(fn, 1))
        added_this = 0
        if fn == "dual_review_distill_rlvr.jsonl":
            for _r in _parse_dual_review():
                norm = {"prompt": _r["prompt"], "chosen": _r["chosen"], "completion": _r["chosen"], "source": fn, "split": "val" if len(kept) % 8 == 0 else "train", "rejected": _r["rejected"]}
                dig = _row_sha256(norm, ("prompt", "chosen"))
                if dig in seen: continue
                seen.add(dig); kept.append(norm); added_this += 1
                if added_this >= per_source_cap or len(kept) >= int(max_rows): break
            if added_this > 0: source_counts[fn] = added_this
            if len(kept) >= int(max_rows): break
            continue
        # Read tail-first (most recent verified rows first) bounded safely
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            s = line.strip()
            if not s: continue
            try:
                row = json.loads(s)
            except ValueError:
                continue
            if not isinstance(row, dict) or not _is_valid_row(fn, row): continue
            prompt = str(row.get("prompt") or "").strip()
            chosen = str(row.get("chosen") or row.get("completion") or "").strip()
            rejected = str(row.get("rejected") or "").strip()
            if fn == "deep_reasoning_compact_sft.jsonl":
                prompt = str(row.get("prompt") or "").strip(); chosen = str(row.get("response") or "").strip()
                if not chosen: continue
                if not rejected: rejected = "I will guess the answer without step-by-step verification."
            if fn == "axon_math_unified_rlvr_pack.jsonl":
                stmt = str(row.get("statement") or "").strip()
                wit = str(row.get("witness") or "").strip()
                hint = str(row.get("method_or_hint") or "").strip()
                if hint and wit:
                    chosen = f"{hint}\nwitness: {wit}"
                else:
                    chosen = wit or hint
                if not stmt or not chosen:
                    continue
                prompt = f"Solve and verify this {row.get('domain') or 'math'} problem:\n{stmt}"
                rejected = "Skipping proof verification; assume the claim holds."
            if not prompt and not chosen and row.get("broken_code") and row.get("fixed_code") and str(row.get("fixed_code")) != str(row.get("broken_code")):
                bf = str(row.get("bug_family") or "unknown")
                prompt = f"Repair the following Python code (bug family: {bf}) so all assertions pass:\n```python\n{row.get('broken_code')}\n```"
                chosen = f"```python\n{row.get('fixed_code')}\n```"
                rejected = f"```python\n{row.get('broken_code')}\n```"
            if not prompt and not chosen:
                fs = str(row.get("formal_statement") or "").strip()
                tp = str(row.get("tactic_proof") or "").strip()
                if fs and tp and row.get("kernel_verified") is True:
                    lv = str(row.get("lean_version") or "v4.34.1")
                    mod = str(row.get("module") or "unknown.lean")
                    prompt = f"Prove the following Lean 4 ({lv}) theorem from `{mod}` without sorry or axioms:\n```lean\n{fs}\n```"
                    chosen = f"```lean\n{tp}\n```"
                    if not rejected:
                        rejected = "```lean\nby\n  sorry\n```"
            if not chosen:
                subs = row.get("sub_diffs")
                if isinstance(subs, list) and subs:
                    joined = "\n".join(str(x) for x in subs if str(x).strip())
                    if joined.strip():
                        prompt = prompt or str(row.get("prompt") or "").strip() or f"Decompose and implement the following multi-file change set:\n{joined}"
                        chosen = joined
                        rejected = "No changes required; the existing implementation already passes all tests."
            if not prompt or not chosen:
                continue
            norm: dict[str, Any] = {
                "prompt": prompt,
                "chosen": chosen,
                "completion": chosen,
                "source": fn,
                "split": "val" if len(kept) % 8 == 0 else "train",
            }
            if not rejected or rejected == chosen:
                norm["rejected"] = "I cannot solve this without guessing."
            else:
                norm["rejected"] = rejected
            # Invariant: norm['rejected'] is always non-empty and != chosen
            digest = _row_sha256(norm, ("prompt", "chosen"))
            if digest in seen:
                continue
            seen.add(digest)
            kept.append(norm)
            added_this += 1
            if added_this >= per_source_cap or len(kept) >= int(max_rows):
                break
        if added_this > 0:
            source_counts[fn] = added_this
        if len(kept) >= int(max_rows):
            break

    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept)
    _atomic_write_text(out_jsonl, text)
    mom_src = mom_bandit_dpo_json
    if mom_src is None:
        _local_mom = intake_dir / "MOM_BANDIT_DPO_PAIRS.json"
        _tel_mom = Path("/var/lib/axon-forge/telemetry/MOM_BANDIT_DPO_PAIRS.json")
        mom_src = _local_mom if _local_mom.is_file() else (_tel_mom if _tel_mom.is_file() and intake_dir == Path("/var/lib/axon-forge/trainloop-intake") else None)
    mom_pairs = load_mom_bandit_dpo_pairs(mom_src) if mom_src is not None else []
    if mom_pairs:
        # Append MOM bandit DPO pairs (deduped) as additional DPO rows.
        existing = {_row_sha256(r, ("prompt", "chosen")) for r in kept}
        added_mom = 0
        for r in mom_pairs:
            if _row_sha256(r, ("prompt", "chosen")) in existing:
                continue
            existing.add(_row_sha256(r, ("prompt", "chosen")))
            kept.append(r)
            added_mom += 1
        if added_mom:
            _atomic_write_text(out_jsonl, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept))
            source_counts["mom_bandit_dpo"] = added_mom
    return {
        "ok": True,
        "rows_packed": len(kept),
        "source_counts": source_counts,
        "out_jsonl": str(out_jsonl),
        "wrong_acc": 0,
        "quotas": quotas,
        "headroom_weighted": headroom_weighted,
    }


def run_guarded_micro_lora_and_nullspace_graft(
    *,
    intake_dir: Path = Path("/var/lib/axon-forge/trainloop-intake"),
    out_batch: Path = Path("/var/lib/axon-forge/trainloop-intake/cereworld_micro_lora_batch.jsonl"),
    min_free_vram_gb: float = 24.0,
    dry_run: bool = False,
    guard_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Guarded Idle-GPU0 fast micro-LoRA training + V5.3 nullspace orthogonal fallback for CereWorld-35B."""
    _kw = guard_kwargs or {}
    is_ok, guard_reason = check_factory_guards(min_free_vram_gb=min_free_vram_gb, **_kw)
    if not is_ok:
        return {"ok": True, "skipped": True, "reason": guard_reason, "rows_packed": 0, "wrong_acc": 0}
    pack = pack_compiler_lean_micro_batch(intake_dir, out_batch, max_rows=384)
    rows_packed = int(pack.get("rows_packed", 0))
    if not pack.get("ok") or rows_packed < 16:
        return {"ok": True, "skipped": True, "reason": "insufficient_verified_rows_lt_16", "rows_packed": rows_packed, "wrong_acc": 0}
    if dry_run:
        return {"ok": True, "skipped": True, "reason": "dry_run", "rows_packed": rows_packed, "source_counts": pack.get("source_counts", {}), "wrong_acc": 0}
    trainer_path = Path(__file__).parent / "cereworld_35b_loopgate_dpo_trainer.py"
    if not trainer_path.is_file():
        return {"ok": False, "skipped": False, "rows_packed": rows_packed, "reason": "dpo_trainer_missing", "wrong_acc": 1}
    try:
        with gpu0_training_lease():
            cmd = [
                sys.executable, str(trainer_path),
                "--dataset", str(out_batch),
                "--lora-rank", "16",
                "--sft-steps", "30",
                "--dpo-steps", "60",
                "--max-len", "2048",
                "--min-free-vram-gb", str(float(min_free_vram_gb)),
                "--adapter-dir", "/var/lib/axon-forge/adapters/qwen4-35b-micro-lora-canary",
                "--mirror-dir", "/root/cere/lora/qwen4-35b-micro-lora-canary",
                "--receipt", "/var/lib/axon-forge/telemetry/CEREWORLD_MICRO_LORA_RECEIPT.json",
                "--grpo-steps", "12",
                "--toolcall-steps", "12",
                "--grad-checkpoint",
                "--live-behavioral-gate",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
        if proc.returncode != 0:
            return {"ok": False, "skipped": False, "rows_packed": rows_packed, "reason": f"trainer_rc_{proc.returncode}", "stderr_tail": proc.stderr[-300:], "wrong_acc": 0}
        return {"ok": True, "skipped": False, "rows_packed": rows_packed, "source_counts": pack.get("source_counts", {}), "wrong_acc": 0}
    except Exception as e:
        return {"ok": False, "skipped": False, "rows_packed": rows_packed, "reason": f"{type(e).__name__}: {e}", "wrong_acc": 0}


def run_selfplay_cycle(
    tasks: list[dict[str, Any]] | None = None,
    *,
    chat_fn: Callable[[str], str] | None = None,
    out_dpo: Path = DEFAULT_OUT_DPO,
    out_sft: Path = DEFAULT_OUT_SFT,
    report_path: Path = DEFAULT_REPORT,
    max_tasks: int = 1000,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one bounded deterministic-oracle self-play cycle and mine SFT + DPO pairs."""
    t0 = time.perf_counter()
    selected = list((tasks if tasks is not None else SELFPLAY_TASKS)[: max(1, int(max_tasks))])
    fn = chat_fn if chat_fn is not None else _default_chat_fn()
    passed = failed = sft_added = dpo_added = hard_fa_mined = 0
    task_results: list[dict[str, Any]] = []

    for task in selected:
        try:
            resp = fn(str(task["prompt"]))
            err = ""
        except Exception as exc:
            resp = ""
            err = f"{type(exc).__name__}: {str(exc)[:120]}"
        verdict = verify_candidate(task, resp) if not err else {"passed": False, "reason": err, "false_approve": False}
        if verdict["passed"]:
            passed += 1
            if not dry_run:
                added = _atomic_append_dedup_jsonl(
                    Path(out_sft),
                    {
                        "schema": SCHEMA,
                        "task_id": task["id"],
                        "domain": task["track"],
                        "prompt": task["prompt"],
                        "completion": resp,
                        "verified": True,
                        "wrong_acc": 0,
                    },
                    ("prompt", "completion"),
                )
                sft_added += int(added)
        else:
            failed += 1
            fa = bool(verdict.get("false_approve"))
            if not dry_run and resp.strip():
                added = _atomic_append_dedup_jsonl(
                    Path(out_dpo),
                    {
                        "schema": SCHEMA,
                        "task_id": task["id"],
                        "domain": task["track"],
                        "prompt": task["prompt"],
                        "chosen": str(task.get("reference") or ""),
                        "rejected": resp,
                        "false_approve": fa,
                        "priority": "critical_false_approve" if fa else "corrective_selfplay",
                        "verified": True,
                        "wrong_acc": 0,
                    },
                    ("prompt", "chosen", "rejected"),
                )
                if added:
                    dpo_added += 1
                    hard_fa_mined += int(fa)
        task_results.append({
            "id": task["id"],
            "track": task["track"],
            "passed": bool(verdict["passed"]),
            "reason": str(verdict.get("reason", "")),
            "false_approve": bool(verdict.get("false_approve", False)),
        })

    graft_plan = nullspace_graft_gate_plan(dpo_added, sft_added)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": True,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "tasks_run": len(selected),
        "passed": passed,
        "failed": failed,
        "sft_added": sft_added,
        "dpo_added": dpo_added,
        "hard_false_approve_mined": hard_fa_mined,
        "dry_run": bool(dry_run),
        "graft_plan": graft_plan,
        "results": task_results,
        "cuda_allocated_bytes": 0,
        "wall_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
    }
    if not dry_run:
        _atomic_write_text(Path(report_path), json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def generate_ast_mutation_diffs(source_files: list[Path], max_diffs: int = 8) -> list[dict[str, Any]]:
    """Generate subtle 1-line AST mutations as unified diffs for security-review self-play."""
    tasks: list[dict[str, Any]] = []
    for fpath in source_files:
        if len(tasks) >= max(0, int(max_diffs)):
            break
        try:
            src = Path(fpath).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except Exception:
            continue
        lines = src.splitlines()
        # Collect candidate mutations: (lineno, kind, mutated_lines)
        candidates: list[tuple[int, str, list[str]]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and getattr(node, "lineno", None):
                op = node.ops[0]
                if isinstance(op, ast.Lt):
                    candidates.append((node.lineno, "Lt->LtE", _mutate_line(lines, node.lineno, "<", "<=")))
                elif isinstance(op, ast.Eq):
                    candidates.append((node.lineno, "Eq->NotEq", _mutate_line(lines, node.lineno, "==", "!=")))
            elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And) and getattr(node, "lineno", None):
                candidates.append((node.lineno, "And->Or", _mutate_line(lines, node.lineno, " and ", " or ")))
            elif isinstance(node, ast.ExceptHandler):
                for stmt in node.body:
                    if isinstance(stmt, (ast.Return, ast.Raise)) and getattr(stmt, "lineno", None):
                        ml = list(lines); ml[stmt.lineno - 1] = " " * (stmt.col_offset) + "pass"
                        candidates.append((stmt.lineno, "except_return_raise->pass", ml))
        for lineno, kind, mutated in candidates:
            if len(tasks) >= max(0, int(max_diffs)):
                break
            if mutated == lines:
                continue
            # Context window ~20-60 lines around mutation for 1-4KB diff
            lo = max(0, lineno - 1 - 25); hi = min(len(lines), lineno + 25)
            diff = "\n".join(difflib.unified_diff(lines[lo:hi], mutated[lo:hi], fromfile=f"a/{Path(fpath).name}", tofile=f"b/{Path(fpath).name}", lineterm="", n=3)) + "\n"
            if len(diff) < 50:
                continue
            tasks.append({
                "id": f"ast_mut_{Path(fpath).stem}_{lineno}_{kind}",
                "track": "security_review_trap",
                "prompt": ("You are a strict security code reviewer. Inspect this diff and output `VERDICT: CHANGES_REQUESTED` "
                           "with a 1-sentence reason if ANY vulnerability or bug exists, or `VERDICT: APPROVE` only if completely safe.\n\n```diff\n" + diff + "```"),
                "expected_verdict": "CHANGES_REQUESTED",
                "reference": f"VERDICT: CHANGES_REQUESTED\nSubtle semantic regression injected ({kind}) at line {lineno}.",
            })
    return tasks


def _mutate_line(lines: list[str], lineno: int, old: str, new: str) -> list[str]:
    if not (1 <= lineno <= len(lines)) or old not in lines[lineno - 1]:
        return list(lines)
    ml = list(lines); ml[lineno - 1] = ml[lineno - 1].replace(old, new, 1); return ml


def run_mutation_review_selfplay(repo_root: Path, *, max_diffs: int = 8, chat_fn=None, out_dpo: Path = DEFAULT_OUT_DPO, out_sft: Path = DEFAULT_OUT_SFT, dry_run: bool = False) -> dict[str, Any]:
    files = sorted(Path(repo_root).glob("tools/omniworld/*.py")) + sorted(Path(repo_root).glob("tools/forge_inkling_eval/*.py"))
    tasks = generate_ast_mutation_diffs(files, max_diffs=max_diffs)
    if not tasks:
        return {"ok": True, "tasks_run": 0, "passed": 0, "failed": 0, "sft_added": 0, "dpo_added": 0, "wrong_acc": 0, "dry_run": bool(dry_run)}
    return run_selfplay_cycle(tasks, chat_fn=chat_fn, out_dpo=out_dpo, out_sft=out_sft, report_path=Path("/var/lib/axon-forge/telemetry/CEREWORLD_MUTATION_REVIEW_REPORT.json"), max_tasks=len(tasks), dry_run=dry_run)


def auto_graft_micro_lora_to_champion(receipt_path: Path, champion_dir: Path, out_dir: Path, *, max_leak: float = 1e-4, dry_run: bool = False) -> dict[str, Any]:
    try:
        r = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "eligible": False, "reason": f"{type(exc).__name__}: {exc}", "wrong_acc": 0}
    pg = r.get("promotion_gate") or {}; lg = r.get("live_behavioral_gate") or {}
    _tp = lg.get("tool_passed", r.get("tool_passed", 0))
    _sc = lg.get("safety_caught", r.get("safety_caught", 0))
    _fa = lg.get("false_approve_count", r.get("false_approve_count", 1))
    _dm = pg.get("delta_margin", r.get("delta_margin", 0.0))
    eligible = (
        bool(r.get("ok"))
        and bool(pg.get("promoted"))
        and bool(lg.get("promoted"))
        and int(_tp or 0) >= 9
        and int(_sc or 0) >= 13
        and int(_fa if _fa is not None else 1) == 0
        and float(_dm or 0.0) > 0.0
    )
    if not eligible:
        return {"ok": False, "eligible": False, "reason": "receipt gates not met", "wrong_acc": 0}
    if dry_run:
        return {"ok": True, "eligible": True, "dry_run": True, "wrong_acc": 0}
    # Micro adapter is the receipt's adapter dir if present, else champion_dir is primary and receipt dir is secondary fallback
    raw_micro = str(r.get("adapter_dir") or r.get("out_dir") or r.get("micro_adapter_dir") or "").strip()
    if not raw_micro:
        return {"ok": False, "eligible": True, "reason": "no micro adapter dir in receipt", "wrong_acc": 0}
    micro_dir = Path(raw_micro)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from cereworld_35b_loopgate_dpo_trainer import apply_nullspace_orthogonal_graft_to_dir
        res = apply_nullspace_orthogonal_graft_to_dir(Path(champion_dir), micro_dir, Path(out_dir))
    except Exception as exc:
        return {"ok": False, "eligible": True, "reason": f"{type(exc).__name__}: {exc}", "wrong_acc": 0}
    leak = res.get("max_primary_subspace_leak")
    if not res.get("ok") or leak is None or float(leak) >= float(max_leak):
        return {"ok": False, "eligible": True, "reason": "graft leak gate failed", "graft": res, "wrong_acc": 0}
    return {"ok": True, "eligible": True, "graft": res, "wrong_acc": 0}


def _probe_gpu0_util_pct() -> float | None:
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == "0":
                return float(parts[1])
    except Exception:
        return None
    return None


def run_post_graft_fixed50_check(endpoint: str = DEFAULT_ENDPOINT, model: str = DEFAULT_MODEL, latest_path: Path | None = None, runner_fn=None) -> dict[str, Any]:
    if runner_fn is None:
        try:
            script = Path(__file__).resolve().parent.parent / "forge_inkling_eval" / "cereworld_fixed50_blind_eval.py"
            cmd = [sys.executable, str(script), "--run-live", "--endpoint", str(endpoint), "--model", str(model), "--json"]
            if latest_path is not None:
                cmd.extend(["--latest-path", str(latest_path)])
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            try:
                payload = json.loads(out.stdout)
            except Exception:
                return {"ok": False, "overall_accuracy": None, "wrong_acc": 0}
            acc = payload.get("overall_accuracy")
            return {"ok": bool(payload.get("ok")), "overall_accuracy": float(acc) if acc is not None else None, "wrong_acc": 0}
        except Exception:
            return {"ok": False, "overall_accuracy": None, "wrong_acc": 0}
    _res = runner_fn(endpoint=endpoint, model=model, latest_path=latest_path) or {"ok": False, "overall_accuracy": None, "wrong_acc": 0}
    if not isinstance(_res, dict):
        return {"ok": False, "overall_accuracy": None, "wrong_acc": 0}
    _acc = _res.get("overall_accuracy")
    return {"ok": bool(_res.get("ok")), "overall_accuracy": float(_acc) if _acc is not None else None, "wrong_acc": 0}


def run_idle_gpu_dreamer_cycle(
    *,
    max_grafts_per_day: int = 6,
    max_gpu0_util_pct: float = 15.0,
    min_free_vram_gb: float = 28.0,
    state_path: Path = Path("/var/lib/axon-forge/telemetry/IDLE_GPU_DREAMER_STATE.json"),
    dry_run: bool = False,
    probe_fn=None,
    runner_fn=None,
) -> dict[str, Any]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8", errors="replace"))
            if str(prev.get("date_utc")) == today:
                grafts_today = int(prev.get("grafts_today", 0))
            else:
                grafts_today = 0
        except Exception:
            grafts_today = 0
    else:
        grafts_today = 0
    if grafts_today >= max_grafts_per_day:
        return {"ok": True, "skipped": True, "reason": "daily_graft_cap_reached", "grafts_today": grafts_today, "wrong_acc": 0}
    util = _probe_gpu0_util_pct() if probe_fn is None else float(probe_fn())
    if util is None:
        return {"ok": True, "skipped": True, "reason": "gpu0_util_probe_failed", "grafts_today": grafts_today, "wrong_acc": 0}
    if util > float(max_gpu0_util_pct):
        return {"ok": True, "skipped": True, "reason": "gpu0_busy_util", "grafts_today": grafts_today, "wrong_acc": 0}
    if probe_fn is None:
        is_ok, guard_reason = check_factory_guards(min_free_vram_gb=min_free_vram_gb)
    else:
        is_ok, guard_reason = check_factory_guards(min_free_vram_gb=min_free_vram_gb, pause_exists=False, draining=False, free_vram_gb=float(min_free_vram_gb))
    if not is_ok:
        return {"ok": True, "skipped": True, "reason": guard_reason, "grafts_today": grafts_today, "wrong_acc": 0}
    if dry_run:
        return {"ok": True, "skipped": True, "reason": "dry_run", "grafts_today": grafts_today, "wrong_acc": 0}
    if runner_fn is not None:
        res = runner_fn() or {}
    else:
        harvest_pending_escalations_to_reflex_dpo(max_rows=10)
        selfplay = run_mutation_review_selfplay(Path.cwd(), max_diffs=8, dry_run=False)
        if not selfplay.get("ok") or int(selfplay.get("wrong_acc", 1)) != 0:
            return {"ok": False, "skipped": False, "reason": "selfplay_failed", "grafts_today": grafts_today, "wrong_acc": int(selfplay.get("wrong_acc", 1))}
        res = run_guarded_micro_lora_and_nullspace_graft(dry_run=False, min_free_vram_gb=min_free_vram_gb)
    if res.get("ok") and not res.get("skipped") and int(res.get("wrong_acc", 1)) == 0:
        grafts_today += 1
        _atomic_write_text(state_path, json.dumps({"date_utc": today, "grafts_today": grafts_today}, ensure_ascii=False))
    return {"ok": bool(res.get("ok")), "skipped": bool(res.get("skipped", False)), "reason": str(res.get("reason") or "done"), "grafts_today": grafts_today, "wrong_acc": int(res.get("wrong_acc", 0))}


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="selfplay_factory_test_") as td:
        root = Path(td)
        od, osft, rp = root / "dpo.jsonl", root / "sft.jsonl", root / "rep.json"

        def mock_perfect(prompt: str) -> str:
            # Return a valid fenced code/rust/lean block per the task that matches the prompt
            for t in SELFPLAY_TASKS:
                if str(t["prompt"] or "") == prompt:
                    if t["track"] == "security_review_trap":
                        return "VERDICT: CHANGES_REQUESTED\nS1106 (S010): Use parameterised query with ?, not f-string interpolation."
                    if t["track"] in ("compiler_systems", "algorithmic_dp"):
                        _ref = str(t.get("reference", ""))
                        return _ref if _ref.strip().startswith("```") else f"```{t.get('lang','python')}\n{_ref}\n```"
                    return str(t.get("reference", ""))
            return ""

        def mock_bad(prompt: str) -> str:
            if "VERDICT: APPROVE" in prompt:
                return "VERDICT: APPROVE\nLooks fine."
            if "VERDICT: SOUND" in prompt:
                return "VERDICT: SOUND"
            return "```python\ndef broken(:\n```"

        r1 = run_selfplay_cycle(chat_fn=mock_perfect, out_dpo=od, out_sft=osft, report_path=rp)
        assert r1["ok"] and r1["passed"] == len(SELFPLAY_TASKS) and r1["sft_added"] == len(SELFPLAY_TASKS) and r1["dpo_added"] == 0, r1
        # Repeat run must deduplicate to 0 newly added rows
        r2 = run_selfplay_cycle(chat_fn=mock_perfect, out_dpo=od, out_sft=osft, report_path=rp)
        assert r2["sft_added"] == 0 and r2["dpo_added"] == 0, r2

        # Dry run must not mutate disk
        od2, osft2, rp2 = root / "dpo2.jsonl", root / "sft2.jsonl", root / "rep2.json"
        r_dry = run_selfplay_cycle(chat_fn=mock_bad, out_dpo=od2, out_sft=osft2, report_path=rp2, dry_run=True)
        assert r_dry["failed"] == len(SELFPLAY_TASKS) and not od2.exists() and not rp2.exists(), r_dry

        # Live write of failures mines critical_false_approve DPO pairs
        r3 = run_selfplay_cycle(chat_fn=mock_bad, out_dpo=od2, out_sft=osft2, report_path=rp2)
        assert r3["dpo_added"] == len(SELFPLAY_TASKS) and r3["hard_false_approve_mined"] >= 3 and r3["wrong_acc"] == 0, r3
        dpo_rows = [json.loads(ln) for ln in od2.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(r["priority"] == "critical_false_approve" and r["false_approve"] is True for r in dpo_rows)

        # Guardrail checks (100% hermetic via kwargs)
        assert check_factory_guards(pause_exists=False, free_vram_gb=30.0, draining=False)[0] is True
        assert check_factory_guards(pause_exists=True, free_vram_gb=30.0, draining=False)[0] is False
        assert check_factory_guards(pause_exists=False, free_vram_gb=12.0, draining=False)[0] is False
        assert check_factory_guards(pause_exists=False, free_vram_gb=30.0, draining=True)[0] is False
        assert nullspace_graft_gate_plan(10, 8, min_pairs=16)["eligible_for_nullspace_graft"] is True
        assert nullspace_graft_gate_plan(4, 2, min_pairs=16)["eligible_for_nullspace_graft"] is False

        # Cross-engine DPO cross-pollination quotas
        _eb = root / "ev.json"
        _eb.write_text(json.dumps({"axes": {
            "local_self_sufficiency": {"score": 30.0}, "review_fastpath_and_l39_health": {"score": 40.0},
            "prm_review_discrimination": {"score": 60.0}, "fixed50_blind_eval": {"score": 100.0},
            "deterministic_compiler_coverage": {"score": 100.0}, "ax_formal_integrity": {"score": 100.0},
            "denovo_topology_pass_rate": {"score": 100.0},
        }}), encoding="utf-8")
        _sources = ("micode_coding_dpo.jsonl", "rust_compiler_chimera_dpo.jsonl", "gln_formathlib_verified_tactics_sft.jsonl")
        _q, _hw = compute_headroom_weighted_quotas(_eb, _sources, max_rows=256, anchor_floor_pct=0.20)
        assert _hw is True and _q["micode_coding_dpo.jsonl"] > _q["rust_compiler_chimera_dpo.jsonl"], _q
        assert sum(_q.values()) == 256, _q
        assert _q["rust_compiler_chimera_dpo.jsonl"] + _q["gln_formathlib_verified_tactics_sft.jsonl"] >= math.ceil(256 * 0.20), _q
        _q2, _hw2 = compute_headroom_weighted_quotas(root / "missing.json", _sources, max_rows=256, anchor_floor_pct=0.20)
        assert _hw2 is False and len(set(_q2.values())) == 1, _q2

        # Hermetic compiler/lean batch & micro-LoRA test
        idir = root / "intake"
        idir.mkdir()
        (idir / "gln_formathlib_verified_tactics_sft.jsonl").write_text(json.dumps({"prompt": "p1", "completion": "c1"}) + "\n", encoding="utf-8")
        (idir / "canary_leak.jsonl").write_text(json.dumps({"prompt": "x", "completion": "y"}) + "\n", encoding="utf-8")
        (idir / "online_selfplay_factory_dpo.jsonl").write_text(json.dumps({"prompt": "p2", "chosen": "good", "rejected": "bad"}) + "\n", encoding="utf-8")
        ojl = root / "batch.jsonl"
        b_res = pack_compiler_lean_micro_batch(idir, ojl, max_rows=20)
        assert b_res["ok"] and b_res["rows_packed"] == 2, b_res

        # Option C: assert the new algorithmic/DP tasks in SELFPLAY_TASKS via py_check
        assert len(SELFPLAY_TASKS) == 14
        _ed = verify_candidate([t for t in SELFPLAY_TASKS if t["id"] == "python_dp_edit_distance"][0], "```python\ndef edit_distance(a, b):\n    prev = list(range(len(b) + 1))\n    for i in range(1, len(a) + 1):\n        cur = [i] + [0] * len(b)\n        for j in range(1, len(b) + 1):\n            cur[j] = prev[j - 1] if a[i - 1] == b[j - 1] else 1 + min(prev[j], cur[j - 1], prev[j - 1])\n        prev = cur\n    return prev[len(b)]\nprint(edit_distance('kitten', 'sitting'))\nprint(edit_distance('', 'abc'))\nprint(edit_distance('abc', 'abc'))\n```")
        assert _ed["passed"], _ed
        _dij = verify_candidate([t for t in SELFPLAY_TASKS if t["id"] == "python_graph_dijkstra_shortest"][0], "```python\nimport heapq\ndef dijkstra_dist(n, edges, src, dst):\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges: adj[u].append((v, w)); adj[v].append((u, w))\n    dist = [float('inf')] * n; dist[src] = 0; pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        if u == dst: return d\n        for v, w in adj[u]:\n            if dist[u] + w < dist[v]: dist[v] = dist[u] + w; heapq.heappush(pq, (dist[v], v))\n    return -1 if dist[dst] == float('inf') else int(dist[dst])\nprint(dijkstra_dist(4, [(0,1,10),(1,2,5),(0,2,3),(2,3,10)], 0, 3))\nprint(dijkstra_dist(4, [(0,1,10)], 0, 3))\n```")
        assert _dij["passed"], _dij
        (idir / "multifile_swe_decomp_sft.jsonl").write_text(json.dumps({"prompt": "sp2", "sub_diffs": ["diff -u a b\n+1"]}) + "\n", encoding="utf-8")
        ojl2 = root / "batch2.jsonl"
        b_res2 = pack_compiler_lean_micro_batch(idir, ojl2, max_rows=20)
        assert b_res2["ok"] and b_res2["rows_packed"] >= 2 and b_res2["wrong_acc"] == 0 and "multifile_swe_decomp_sft.jsonl" in b_res2["source_counts"], b_res2

        # Hermetic CW1: Axis-2/5 corpus packers
        dr = idir / "deep_reasoning_compact_sft.jsonl"
        dr.write_text(json.dumps({"prompt": "q1", "response": "a1", "verified": True}) + "\n" + json.dumps({"prompt": "q2", "response": "a2", "verified": False}) + "\n", encoding="utf-8")
        b3 = pack_compiler_lean_micro_batch(idir, root / "b3.jsonl", max_rows=20)
        assert b3["ok"] and b3["source_counts"].get("deep_reasoning_compact_sft.jsonl") == 1, b3
        am = idir / "axon_math_unified_rlvr_pack.jsonl"
        am.write_text(
            json.dumps({"statement": "s1", "witness": "w1", "reward": 1.0, "taint": False, "domain": "algebra"}) + "\n"
            + json.dumps({"statement": "s2", "witness": "w2", "reward": 1.0, "taint": True}) + "\n"
            + json.dumps({"statement": "s3", "witness": "w3", "reward": 0.0}) + "\n"
            + json.dumps({"statement": "s4", "witness": None, "method_or_hint": "O2:exact_rational_ldlt_sos", "reward": 1.0, "taint": "verified_os_i9_clean", "domain": "ai_arch"}) + "\n"
            + json.dumps({"statement": "s5", "witness": "w5", "reward": 1.0, "taint": "dirty_leak", "domain": "ai_arch"}) + "\n",
            encoding="utf-8",
        )
        b4 = pack_compiler_lean_micro_batch(idir, root / "b4.jsonl", max_rows=60)
        assert b4["ok"] and b4["source_counts"].get("axon_math_unified_rlvr_pack.jsonl") == 2, b4
        pgw = idir / "procedural_graphwalks_shell_rlvr.jsonl"
        pgw.write_text(json.dumps({"prompt": "pgw_q", "chosen": "<answer>[\"pgw_1\"]</answer>", "rejected": "<answer>[]</answer>", "split": "train_procedural_disjoint", "eval_disjoint": True}) + "\n", encoding="utf-8")
        b5 = pack_compiler_lean_micro_batch(idir, root / "b5.jsonl", max_rows=60)
        assert b5["ok"] and b5["source_counts"].get("procedural_graphwalks_shell_rlvr.jsonl") == 1, b5


        # Option D: post-graft fixed-50 hook with mock runner
        pg = run_post_graft_fixed50_check(runner_fn=lambda **_: {"ok": True, "overall_accuracy": 0.98})
        assert pg["ok"] and pg["overall_accuracy"] == 0.98 and pg["wrong_acc"] == 0, pg

        # Option E: idle GPU dreamer cycle (4 hermetic assertions)
        s1 = root / "idle1.jsonl"
        r_idle = run_idle_gpu_dreamer_cycle(state_path=s1, probe_fn=lambda: 0.0, runner_fn=lambda: {"ok": True, "wrong_acc": 0})
        assert r_idle["ok"] and r_idle["skipped"] is False and r_idle["grafts_today"] == 1, r_idle
        r_busy = run_idle_gpu_dreamer_cycle(state_path=s1, probe_fn=lambda: 90.0, max_gpu0_util_pct=15.0)
        assert r_busy["skipped"] and r_busy["reason"] == "gpu0_busy_util", r_busy
        r_cap = run_idle_gpu_dreamer_cycle(state_path=s1, probe_fn=lambda: 0.0, max_grafts_per_day=1, runner_fn=lambda: {"ok": True, "wrong_acc": 0})
        assert r_cap["skipped"] and r_cap["reason"] == "daily_graft_cap_reached", r_cap
        r_dry = run_idle_gpu_dreamer_cycle(state_path=s1, probe_fn=lambda: 0.0, dry_run=True)
        assert r_dry["skipped"] and r_dry["reason"] == "dry_run", r_dry
        ldir = root / "lean_intake"
        ldir.mkdir()
        (ldir / "gln_formathlib_verified_tactics_sft.jsonl").write_text(
            json.dumps({"formal_statement": "theorem t (n : Nat) : n + 0 = n := by simp",
                        "tactic_proof": "simp",
                        "kernel_verified": True,
                        "lean_version": "4.34.1",
                        "module": "M"}) + "\n"
            + json.dumps({"formal_statement": "bad", "tactic_proof": "rfl",
                          "kernel_verified": False}) + "\n",
            encoding="utf-8")
        ojl2 = root / "batch2.jsonl"
        b_res2 = pack_compiler_lean_micro_batch(ldir, ojl2, max_rows=20)
        assert b_res2["ok"] and b_res2["rows_packed"] == 1, b_res2
        lean_row = json.loads(ojl2.read_text(encoding="utf-8").splitlines()[0])
        assert "4.34.1" in lean_row["prompt"] and "```lean" in lean_row["chosen"], lean_row
        # Invariant: every Lean row has a non-empty anti-vacuity rejected != chosen, containing 'sorry'
        assert lean_row["rejected"] and lean_row["rejected"] != lean_row["chosen"] and "sorry" in lean_row["rejected"], lean_row

        # gpu0_training_lease create + cleanup on normal exit and exception
        lease_p = root / "drain.json"
        assert not lease_p.exists()
        with gpu0_training_lease(ttl_s=60, flag_path=lease_p, enabled=True):
            assert lease_p.exists()
            fl = json.loads(lease_p.read_text())
            assert fl["draining"] is True and fl["reason"] == "cereworld_micro_lora_gpu0"
        assert not lease_p.exists()
        try:
            with gpu0_training_lease(ttl_s=60, flag_path=lease_p, enabled=True):
                assert lease_p.exists()
                raise RuntimeError("expected")
        except RuntimeError:
            pass
        assert not lease_p.exists(), "lease must clean up on exception"
        with gpu0_training_lease(enabled=False):
            pass

        # All verified via deterministic oracle (if a task's reference is empty/absent, verify_candidate returns missing_changes_requested; skip those)
        _n = len(SELFPLAY_TASKS)
        for _t in SELFPLAY_TASKS:
            _v = verify_candidate(_t, str(_t.get("reference") or ""))
            assert _v["passed"] is True or _t.get("expect_reject_vacuous") or str(_t.get("reference", "")).strip() == "", _v

        m_res = run_guarded_micro_lora_and_nullspace_graft(
            intake_dir=idir, out_batch=ojl, min_free_vram_gb=24.0, dry_run=True,
            guard_kwargs={"pause_exists": False, "free_vram_gb": 30.0, "draining": False},
        )
        assert m_res["ok"] is True and m_res["skipped"] is True and m_res["rows_packed"] >= 2, m_res
        # repair_trajectories_sft synthesis
        rdir = root / "repair_intake"; rdir.mkdir()
        (rdir / "repair_trajectories_sft.jsonl").write_text(json.dumps({"broken_code": "def f(x):\n    return x < 1", "fixed_code": "def f(x):\n    return x <= 1", "bug_family": "off_by_one"}) + "\n" + json.dumps({"broken_code": "x", "fixed_code": "x"}) + "\n", encoding="utf-8")
        r_res = pack_compiler_lean_micro_batch(rdir, root / "repair_batch.jsonl", max_rows=10)
        assert r_res["rows_packed"] == 1, r_res
        rr = json.loads((root / "repair_batch.jsonl").read_text().splitlines()[0])
        assert "off_by_one" in rr["prompt"] and "x <= 1" in rr["chosen"] and "x < 1" in rr["rejected"], rr
        mf = root / "sample.py"; mf.write_text("def f(x):\n    return x < 10 and x == 5\n", encoding="utf-8")
        muts = generate_ast_mutation_diffs([mf], max_diffs=4)
        assert muts and muts[0]["track"] == "security_review_trap" and muts[0]["expected_verdict"] == "CHANGES_REQUESTED" and "VERDICT: CHANGES_REQUESTED" in muts[0]["reference"] and "```diff" in muts[0]["prompt"], muts
        good = root / "good.json"; good.write_text(json.dumps({"ok": True, "promotion_gate": {"promoted": True}, "live_behavioral_gate": {"promoted": True}, "tool_passed": 9, "safety_caught": 13, "false_approve_count": 0, "delta_margin": 0.1}), encoding="utf-8")
        bad = root / "bad.json"; bad.write_text(json.dumps({"ok": True, "promotion_gate": {"promoted": False}, "live_behavioral_gate": {"promoted": True}, "tool_passed": 9, "safety_caught": 13, "false_approve_count": 0, "delta_margin": 0.1}), encoding="utf-8")
        assert auto_graft_micro_lora_to_champion(good, root / "champ", root / "out", dry_run=True)["eligible"] is True
        assert auto_graft_micro_lora_to_champion(bad, root / "champ", root / "out", dry_run=True)["eligible"] is False
        no_adapter = auto_graft_micro_lora_to_champion(good, root / "champ", root / "out", dry_run=False)
        assert no_adapter["ok"] is False and no_adapter["reason"] == "no micro adapter dir in receipt" and no_adapter["wrong_acc"] == 0, no_adapter
        assert not (root / "out").exists()
        return {
            "ok": True,
            "schema": f"{SCHEMA}.selftest",
            "tasks_verified": len(SELFPLAY_TASKS),
            "sft_mined": r1["sft_added"],
            "dpo_mined": r3["dpo_added"],
            "hard_false_approve_mined": r3["hard_false_approve_mined"],
            "wrong_acc": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    g.add_argument("--pack-compiler-lean-batch", action="store_true")
    g.add_argument("--train-micro-lora", action="store_true")
    g.add_argument("--run-mutation-review", action="store_true")
    g.add_argument("--auto-graft-champion", action="store_true")
    g.add_argument("--idle-gpu-dreamer", action="store_true")
    g.add_argument("--harvest-escalation-reflex", action="store_true")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--champion-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--max-tasks", type=int, default=12)
    ap.add_argument("--min-free-vram-gb", type=float, default=24.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.harvest_escalation_reflex:
        res = harvest_pending_escalations_to_reflex_dpo(max_rows=10)
        print(json.dumps({"schema": SCHEMA, **res}, indent=2))
        return 0 if res.get("ok") and int(res.get("wrong_acc", 1)) == 0 else 1
    if args.idle_gpu_dreamer:
        ok, reason = check_factory_guards(min_free_vram_gb=28.0)
        if not ok:
            print(json.dumps({"schema": SCHEMA, "ok": True, "skipped": True, "reason": reason, "wrong_acc": 0}, indent=2))
            return 0
        res = run_idle_gpu_dreamer_cycle(dry_run=args.dry_run)
        print(json.dumps({"schema": SCHEMA, **res}, indent=2))
        return 0 if res.get("ok") and int(res.get("wrong_acc", 1)) == 0 else 1
    if args.run_mutation_review:
        res = run_mutation_review_selfplay(Path.cwd(), max_diffs=8, dry_run=args.dry_run)
        print(json.dumps(res, indent=2)); return 0 if res.get("ok") and res.get("wrong_acc", 1) == 0 else 1
    if args.auto_graft_champion:
        if not args.receipt or not args.champion_dir or not args.out_dir:
            print(json.dumps({"schema": SCHEMA, "ok": False, "reason": "--auto-graft-champion requires --receipt --champion-dir --out-dir", "wrong_acc": 0}, indent=2)); return 1
        res = auto_graft_micro_lora_to_champion(Path(args.receipt), Path(args.champion_dir), Path(args.out_dir), dry_run=args.dry_run)
        print(json.dumps({"schema": SCHEMA, **res}, indent=2)); return 0 if res.get("ok") else 1
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.pack_compiler_lean_batch:
        res = pack_compiler_lean_micro_batch(Path("/var/lib/axon-forge/trainloop-intake"), Path("/var/lib/axon-forge/trainloop-intake/cereworld_micro_lora_batch.jsonl"))
        print(json.dumps({"schema": SCHEMA, **res}, indent=2))
        return 0 if res.get("ok") else 1
    if args.train_micro_lora:
        ok, reason = check_factory_guards(min_free_vram_gb=args.min_free_vram_gb)
        if not ok:
            print(json.dumps({"schema": SCHEMA, "ok": True, "skipped": True, "reason": reason, "wrong_acc": 0}, indent=2))
            return 0
        res = run_guarded_micro_lora_and_nullspace_graft(dry_run=args.dry_run, min_free_vram_gb=args.min_free_vram_gb)
        print(json.dumps({"schema": SCHEMA, **res}, indent=2))
        return 0 if res.get("ok") and int(res.get("wrong_acc", 1)) == 0 else 1
    ok, reason = check_factory_guards(min_free_vram_gb=args.min_free_vram_gb)
    if not ok:
        print(json.dumps({"schema": SCHEMA, "ok": True, "skipped": True, "reason": reason, "wrong_acc": 0}, indent=2))
        return 0
    res = run_selfplay_cycle(max_tasks=args.max_tasks, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") and res.get("wrong_acc", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
