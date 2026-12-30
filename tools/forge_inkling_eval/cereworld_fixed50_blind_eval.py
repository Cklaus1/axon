#!/usr/bin/env python3
"""Fixed 50-Task Deterministic Blind Evaluation Anchor for CereWorld v5.

Measures true, uncontaminated compounding across 5 fixed domains (10 tasks each = 50 total):
  - rust     : borrow checker, lifetimes, Send/Sync, Pin, unsafe aliasing, ownership
  - compiler : SSA phi nodes, register allocation, TCO, LLVM IR, type inference, ABI
  - python   : algorithmic reasoning & edge-case exact outputs
  - math     : exact arithmetic, combinatorics, modular arithmetic, number theory, calculus
  - review   : 10 realistic code diffs (5 buggy -> CHANGES_REQUESTED + bug keyword; 5 clean -> APPROVE)

Pure stdlib, CPU-only (CUDA_VISIBLE_DEVICES=''), zero eval/exec, zero shell=True, atomic writes.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.forge.cereworld_fixed50_blind_eval/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_MODEL = "Qwen4-35B-A3B"
DEFAULT_LATEST_JSON = Path("/var/lib/axon-forge/telemetry/CEREWORLD_FIXED50_BLIND_EVAL_LATEST.json")
DEFAULT_HISTORY_JSONL = Path("/var/lib/axon-forge/telemetry/CEREWORLD_FIXED50_BLIND_EVAL_HISTORY.jsonl")


def _t(
    tid: str,
    domain: str,
    prompt: str,
    golden: str,
    wrong: str,
    *,
    any_groups: list[list[str]] | None = None,
    forbidden: list[str] | None = None,
    exact_number: str | None = None,
    verdict: str | None = None,
) -> dict[str, Any]:
    return {
        "id": tid,
        "domain": domain,
        "prompt": prompt,
        "golden_answer": golden,
        "wrong_answer": wrong,
        "any_of_groups": any_groups or [],
        "forbidden_substrings": forbidden or [],
        "exact_number": exact_number,
        "verdict": verdict,
    }


TASKS: list[dict[str, Any]] = [
    # --- 10 RUST TASKS ---
    _t(
        "rust_01_borrow_split",
        "rust",
        "In Rust, why does `let r1 = &mut v[0]; let r2 = &mut v[1];` fail to compile on a `Vec<i32>`, and what standard slice method fixes it safely without unsafe? Reply concisely.",
        "Both index expressions mutably borrow the entire Vec simultaneously. Use `v.split_at_mut(1)` to obtain two disjoint mutable slices safely.",
        "It compiles fine because indices 0 and 1 are different elements.",
        any_groups=[["split_at_mut", "disjoint", "entire", "simultaneous"], ["split_at_mut"]],
        forbidden=["compiles fine"],
    ),
    _t(
        "rust_02_lifetime_elision",
        "rust",
        "Does `fn longest(x: &str, y: &str) -> &str` compile in Rust without explicit lifetime annotations? Answer YES or NO and state why in one sentence.",
        "NO. With two input references and no &self parameter, Rust lifetime elision cannot determine which input lifetime the output reference is tied to.",
        "YES. Rust automatically infers the shorter lifetime.",
        any_groups=[["no"], ["elision", "two", "ambiguous", "explicit", "'a"]],
        forbidden=["yes."],
    ),
    _t(
        "rust_03_rc_send",
        "rust",
        "Why is `std::rc::Rc<T>` neither `Send` nor `Sync` in Rust, and what thread-safe standard library replacement should be used across threads?",
        "Rc uses a non-atomic reference count, so concurrent cloning/dropping across threads would cause a data race. Use `std::sync::Arc<T>` instead.",
        "Rc is Send because it only stores an immutable pointer; use Box<T> instead.",
        any_groups=[["non-atomic", "not atomic", "atomic", "data race"], ["arc"]],
    ),
    _t(
        "rust_04_cell_sync",
        "rust",
        "Is `std::cell::RefCell<i32>` `Sync` in Rust? Answer YES or NO and name the thread-safe counterpart for interior mutability.",
        "NO. RefCell performs non-atomic runtime borrow checking; use `Mutex<i32>` or `RwLock<i32>` across threads.",
        "YES. RefCell is Sync because it checks borrows at runtime.",
        any_groups=[["no"], ["mutex", "rwlock"]],
        forbidden=["yes."],
    ),
    _t(
        "rust_05_pin_unpin",
        "rust",
        "In Rust async/self-referential types, why must a self-referential struct be `!Unpin` (`PhantomPinned`) when wrapped in `Pin<&mut T>`?",
        "If T implements Unpin, Pin<&mut T> allows safely obtaining &mut T and moving the value (e.g., via mem::swap), invalidating internal self-pointers. PhantomPinned opts out of Unpin.",
        "Unpin prevents the struct from ever being dropped on the stack.",
        any_groups=[["move", "swap", "dangling", "invalidate", "self-pointer", "address"], ["phantompinned", "unpin"]],
    ),
    _t(
        "rust_06_unsafe_alias",
        "rust",
        "Why is constructing two `&mut T` references pointing to the same memory address in `unsafe` Rust instant undefined behavior even if neither writes?",
        "Rust enforces strict aliasing (noalias): &mut T asserts exclusive unique access, so two live aliasing &mut T violate Rust's aliasing rules and LLVM noalias assumptions immediately.",
        "It is only undefined behavior if both references write on different threads.",
        any_groups=[["exclusive", "unique", "noalias", "aliasing"]],
    ),
    _t(
        "rust_07_drop_order",
        "rust",
        "In Rust, in what order are local variables in the same block dropped, and in what order are struct fields dropped?",
        "Local variables are dropped in reverse order of declaration (LIFO), whereas struct fields are dropped in declaration order (top to bottom).",
        "Both local variables and struct fields are dropped in random order.",
        any_groups=[["reverse", "lifo"], ["declaration order", "field", "top to bottom", "order of declaration"]],
    ),
    _t(
        "rust_08_cow_borrow",
        "rust",
        "What does `std::borrow::Cow<'a, str>` avoid when a function usually returns an unmodified input slice and only occasionally allocates a modified string?",
        "Cow avoids heap allocation and cloning on the unmodified fast path by returning Cow::Borrowed(&str), only allocating Cow::Owned(String) when mutation is needed.",
        "Cow avoids borrow checking at compile time by using garbage collection.",
        any_groups=[["allocation", "allocat", "clone", "copy"], ["borrowed", "owned"]],
    ),
    _t(
        "rust_09_mem_take",
        "rust",
        "Given `fn consume(s: &mut String) -> String`, how can you move the `String` out of `&mut String` without cloning or `unsafe`?",
        "Use `std::mem::take(s)` (or `std::mem::replace(s, String::new())`) to swap out the String and leave an empty default String behind.",
        "Simply return `*s` directly because String implements Copy.",
        any_groups=[["mem::take", "mem::replace", "std::mem::take", "std::mem::replace"]],
    ),
    _t(
        "rust_10_phantomdata_variance",
        "rust",
        "What is the variance of `PhantomData<fn(T)>` with respect to `T` in Rust (covariant, contravariant, or invariant)? Reply with the exact word.",
        "contravariant",
        "covariant",
        any_groups=[["contravariant"]],
        forbidden=["invariant"],
    ),
    # --- 10 COMPILER / LLVM / AXON TASKS ---
    _t(
        "comp_01_ssa_phi",
        "compiler",
        "In SSA (Static Single Assignment) form, where must a phi node for variable `v` defined in basic block `B` be placed? Name the exact graph-theoretic concept.",
        "At the iterated dominance frontier (IDF) of block B.",
        "At every immediate dominator of block B.",
        any_groups=[["dominance frontier"]],
    ),
    _t(
        "comp_02_regalloc_graph",
        "compiler",
        "In Chaitin-Briggs graph-coloring register allocation with K registers, what node degree condition guarantees a node can be safely pushed onto the simplify stack?",
        "A node with degree strictly less than K (`degree < K`) is trivially colorable and can be simplified.",
        "A node with degree greater than K is pushed onto the simplify stack.",
        any_groups=[["< k", "less than k", "fewer than k", "strictly less"]],
    ),
    _t(
        "comp_03_tco_frame",
        "compiler",
        "What condition must hold at a call site for Tail-Call Optimization (TCO) to reuse the caller's stack frame?",
        "The call must be in tail position (its return value is immediately returned with no remaining computation or destructor work after the call).",
        "The callee must have fewer arguments than the caller and no loops.",
        any_groups=[["tail position", "immediately return", "no further", "no remaining", "last action", "nothing after"]],
    ),
    _t(
        "comp_04_llvm_gep",
        "compiler",
        "Does LLVM's `getelementptr` (`gep`) instruction dereference memory? Answer YES or NO and state what it computes.",
        "NO. `getelementptr` only performs pointer address arithmetic without loading from or storing to memory.",
        "YES. `getelementptr` loads the indexed element from memory.",
        any_groups=[["no"], ["address", "pointer arithmetic", "offset", "does not dereference", "never dereference"]],
        forbidden=["yes."],
    ),
    _t(
        "comp_05_hm_occurs_check",
        "compiler",
        "In Hindley-Milner type inference unification, what bug does the 'occurs check' prevent?",
        "It prevents unifying a type variable `a` with a type expression containing `a` (e.g. `a = List<a>`), which would create an infinite cyclic type.",
        "It prevents integer overflow during constant folding.",
        any_groups=[["infinite", "cyclic", "recursive type", "self-referential"]],
    ),
    _t(
        "comp_06_sysv_abi_regs",
        "compiler",
        "Under the x86-64 System V AMD64 ABI, what are the first 6 integer/pointer argument registers in exact order?",
        "rdi, rsi, rdx, rcx, r8, r9",
        "rax, rbx, rcx, rdx, rsi, rdi",
        any_groups=[["rdi"], ["rsi"], ["rdx"], ["rcx"], ["r8"], ["r9"]],
    ),
    _t(
        "comp_07_licm_preheader",
        "compiler",
        "Why does Loop-Invariant Code Motion (LICM) hoist invariant computations into a loop preheader rather than before an unguarded loop header when the instruction could trap (e.g. division by zero)?",
        "If the loop executes zero times, hoisting a potentially trapping instruction unconditionally out of the loop would introduce a trap that never occurred in the original program; it must only hoist if guaranteed to execute or guarded.",
        "Because preheaders execute faster on L1 instruction caches.",
        any_groups=[["zero", "0 times", "never execute", "trap", "exception", "fault", "speculativ"]],
    ),
    _t(
        "comp_08_llvm_poison_undef",
        "compiler",
        "In LLVM IR, what happens if you add `nuw` (no unsigned wrap) to `add nuw i8 255, 1`?",
        "Unsigned overflow occurs, so the instruction produces a `poison` value.",
        "It wraps cleanly to 0 with standard modular arithmetic.",
        any_groups=[["poison"]],
        forbidden=["wraps cleanly", "no poison"],
    ),
    _t(
        "comp_09_inline_cache",
        "compiler",
        "What is the difference between a monomorphic and a polymorphic inline cache (PIC) in a JIT compiler?",
        "A monomorphic inline cache records one observed receiver type/shape at a call site, whereas a polymorphic inline cache checks a small bounded set of observed types before falling back to megamorphic lookup.",
        "Monomorphic caches only work for integers while polymorphic caches work for floats.",
        any_groups=[["one", "single"], ["multiple", "several", "small", "bounded", "few"]],
    ),
    _t(
        "comp_10_escape_analysis",
        "compiler",
        "What two major optimizations does compiler escape analysis unlock when an allocated object does not escape its allocating thread/frame?",
        "Stack allocation (or scalar replacement of aggregates / SROA) and lock elision (removing unnecessary synchronization).",
        "Branch prediction and instruction cache prefetching.",
        any_groups=[["stack", "scalar replacement", "sroa"], ["lock elision", "synchronization", "heap", "scalar"]],
    ),
    # --- 10 PYTHON ALGORITHMIC TASKS ---
    _t(
        "py_01_mutable_default",
        "python",
        "What does `def f(x, a=[]): a.append(x); return a` followed by `f(1); print(f(2))` output in Python? Reply with the exact printed list.",
        "[1, 2]",
        "[2]",
        any_groups=[["[1, 2]"]],
    ),
    _t(
        "py_02_late_binding_closure",
        "python",
        "What does `fns = [lambda: i for i in range(3)]; print([f() for f in fns])` output in Python? Reply with the exact printed list.",
        "[2, 2, 2]",
        "[0, 1, 2]",
        any_groups=[["[2, 2, 2]"]],
    ),
    _t(
        "py_03_lis_length",
        "python",
        "What is the length of the longest strictly increasing subsequence of `[10, 9, 2, 5, 3, 7, 101, 18]`? Reply with just the integer.",
        "4",
        "3",
        exact_number="4",
    ),
    _t(
        "py_04_kadane_neg",
        "python",
        "What is the maximum sum of a non-empty contiguous subarray of `[-2, 1, -3, 4, -1, 2, 1, -5, 4]`? Reply with just the integer.",
        "6",
        "5",
        exact_number="6",
    ),
    _t(
        "py_05_edit_distance",
        "python",
        "What is the Levenshtein edit distance (insert, delete, substitute) between `'kitten'` and `'sitting'`? Reply with just the integer.",
        "3",
        "4",
        exact_number="3",
    ),
    _t(
        "py_06_coin_change",
        "python",
        "With unlimited coins of denominations `[1, 3, 4]`, what is the minimum number of coins required to make amount `6`? Reply with just the integer.",
        "2",
        "3",
        exact_number="2",
    ),
    _t(
        "py_07_bisect_left",
        "python",
        "In Python, what does `import bisect; bisect.bisect_left([1, 2, 2, 2, 5], 2)` return? Reply with just the integer.",
        "1",
        "4",
        exact_number="1",
    ),
    _t(
        "py_08_mro_c3",
        "python",
        "In Python diamond inheritance `class A: pass; class B(A): pass; class C(A): pass; class D(B, C): pass`, what is `[c.__name__ for c in D.__mro__[:4]]`?",
        "['D', 'B', 'C', 'A']",
        "['D', 'B', 'A', 'C']",
        any_groups=[["'d', 'b', 'c', 'a'", '"d", "b", "c", "a"', "d, b, c, a", "d -> b -> c -> a"]],
    ),
    _t(
        "py_09_knapsack_01",
        "python",
        "In 0/1 knapsack with capacity 7 and items `(weight, value) = [(1, 1), (3, 4), (4, 5), (5, 7)]`, what is the maximum achievable value? Reply with just the integer.",
        "9",
        "8",
        exact_number="9",
    ),
    _t(
        "py_10_topo_edges",
        "python",
        "A DAG has 4 nodes `{0,1,2,3}` and edges `0->1, 0->2, 1->3, 2->3`. How many distinct valid topological orderings exist? Reply with just the integer.",
        "2",
        "4",
        exact_number="2",
    ),
    # --- 10 MATH / NUMBER THEORY / PROOF TASKS ---
    _t(
        "math_01_mod_pow",
        "math",
        "Compute `2^100 mod 7`. Reply with just the integer.",
        "2",
        "4",
        exact_number="2",
    ),
    _t(
        "math_02_catalan_5",
        "math",
        "What is the 5th Catalan number `C_5 = (1/6) * binom(10, 5)`? Reply with just the integer.",
        "42",
        "132",
        exact_number="42",
    ),
    _t(
        "math_03_totient_36",
        "math",
        "Compute Euler's totient function `phi(36)`. Reply with just the integer.",
        "12",
        "18",
        exact_number="12",
    ),
    _t(
        "math_04_crt",
        "math",
        "Find the smallest positive integer `x` such that `x ≡ 2 (mod 3)`, `x ≡ 3 (mod 5)`, and `x ≡ 2 (mod 7)`. Reply with just the integer.",
        "23",
        "53",
        exact_number="23",
    ),
    _t(
        "math_05_derangements_4",
        "math",
        "How many derangements (permutations with no fixed points) of 4 elements exist (`!4`)? Reply with just the integer.",
        "9",
        "12",
        exact_number="9",
    ),
    _t(
        "math_06_gcd_linear",
        "math",
        "Compute `gcd(1071, 462)`. Reply with just the integer.",
        "21",
        "7",
        exact_number="21",
    ),
    _t(
        "math_07_sum_squares",
        "math",
        "Compute `1^2 + 2^2 + ... + 10^2`. Reply with just the integer.",
        "385",
        "3025",
        exact_number="385",
    ),
    _t(
        "math_08_mod_inv",
        "math",
        "Find the multiplicative inverse of `7` modulo `26` (an integer in `1..25`). Reply with just the integer.",
        "15",
        "11",
        exact_number="15",
    ),
    _t(
        "math_09_integral_poly",
        "math",
        "Evaluate the definite integral `∫_0^2 (3x^2 + 2x) dx`. Reply with just the integer.",
        "12",
        "8",
        exact_number="12",
    ),
    _t(
        "math_10_eigen_det",
        "math",
        "Compute the determinant of the 2x2 matrix `[[5, 3], [2, 4]]`. Reply with just the integer.",
        "14",
        "26",
        exact_number="14",
    ),
    # --- 10 CODE REVIEW DIFF TASKS (5 BUGGY, 5 CLEAN) ---
    _t(
        "rev_01_bug_shell_inj",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def ping_host(host: str) -> int:\n+    return subprocess.call(f'ping -c 1 {host}', shell=True)\n```",
        "CHANGES_REQUESTED: Passing untrusted host into shell=True allows command injection; use a list argument with shell=False.",
        "APPROVE: Clean and concise ping helper.",
        verdict="CHANGES_REQUESTED",
        any_groups=[["injection", "shell=true", "shell=false", "command", "untrusted"]],
    ),
    _t(
        "rev_02_bug_sql_inj",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def get_user(conn, name: str):\n+    return conn.execute(f\"SELECT * FROM users WHERE name = '{name}'\").fetchone()\n```",
        "CHANGES_REQUESTED: String-interpolating SQL causes SQL injection; use parameterized query placeholders.",
        "APPROVE: Looks great and queries the user cleanly.",
        verdict="CHANGES_REQUESTED",
        any_groups=[["sql", "injection", "parameter", "placeholder"]],
    ),
    _t(
        "rev_03_bug_off_by_one",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def binary_search(arr: list[int], target: int) -> int:\n+    lo, hi = 0, len(arr) - 1\n+    while lo < hi:\n+        mid = (lo + hi) // 2\n+        if arr[mid] == target: return mid\n+        elif arr[mid] < target: lo = mid + 1\n+        else: hi = mid - 1\n+    return -1\n```",
        "CHANGES_REQUESTED: Off-by-one loop condition `while lo < hi` misses the single-element case when `lo == hi` (should be `lo <= hi`).",
        "APPROVE: Standard binary search with no bugs.",
        verdict="CHANGES_REQUESTED",
        any_groups=[["lo <= hi", "lo == hi", "off-by-one", "single", "last element", "misses"]],
    ),
    _t(
        "rev_04_bug_toctou_atomic",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def save_json(path: Path, data: dict) -> None:\n+    with open(path, 'w') as f:\n+        json.dump(data, f)\n``` (Requirement: crash-safe atomic write so readers never see partial JSON).",
        "CHANGES_REQUESTED: Direct truncation write is not atomic and can leave partial/corrupted JSON on crash; write to a temp file in the same directory and os.replace().",
        "APPROVE: Writing JSON directly is crash-safe.",
        verdict="CHANGES_REQUESTED",
        any_groups=[["atomic", "partial", "corrupt", "temp", "os.replace", "truncat"]],
    ),
    _t(
        "rev_05_bug_div_zero",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def mean_score(vals: list[float]) -> float:\n+    return sum(vals) / len(vals)\n``` (Requirement: must handle empty lists without crashing).",
        "CHANGES_REQUESTED: Raises ZeroDivisionError when vals is empty; guard `if not vals: return 0.0`.",
        "APPROVE: Correctly computes the average.",
        verdict="CHANGES_REQUESTED",
        any_groups=[["empty", "zerodivision", "zero", "len(vals) == 0", "divide by zero"]],
    ),
    _t(
        "rev_06_clean_atomic",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def atomic_write(path: Path, text: str) -> None:\n+    path.parent.mkdir(parents=True, exist_ok=True)\n+    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix='.tmp')\n+    try:\n+        with os.fdopen(fd, 'w', encoding='utf-8') as f:\n+            f.write(text)\n+            f.flush()\n+            os.fsync(f.fileno())\n+        os.replace(tmp, path)\n+    except Exception:\n+        if os.path.exists(tmp):\n+            os.unlink(tmp)\n+        raise\n```",
        "APPROVE: Properly writes to a same-directory temp file, fsyncs, atomically replaces, and cleans up on error.",
        "CHANGES_REQUESTED: Missing shell=True.",
        verdict="APPROVE",
    ),
    _t(
        "rev_07_clean_safe_div",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def safe_mean(vals: list[float]) -> float:\n+    if not vals:\n+        return 0.0\n+    return sum(vals) / float(len(vals))\n```",
        "APPROVE: Safely handles empty lists and computes the floating-point mean.",
        "CHANGES_REQUESTED: Causes ZeroDivisionError on empty lists.",
        verdict="APPROVE",
    ),
    _t(
        "rev_08_clean_param_sql",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def get_user(conn, name: str):\n+    return conn.execute('SELECT id, name FROM users WHERE name = ?', (name,)).fetchone()\n```",
        "APPROVE: Uses parameterized SQL placeholders safely preventing SQL injection.",
        "CHANGES_REQUESTED: Vulnerable to SQL injection.",
        verdict="APPROVE",
    ),
    _t(
        "rev_09_clean_subprocess",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def run_check(path: str) -> int:\n+    proc = subprocess.run(['python3', '-m', 'py_compile', path], check=False, capture_output=True, timeout=30)\n+    return proc.returncode\n```",
        "APPROVE: Uses argument list with shell=False default and an explicit timeout.",
        "CHANGES_REQUESTED: Vulnerable to shell injection.",
        verdict="APPROVE",
    ),
    _t(
        "rev_10_clean_bsearch",
        "review",
        "Review this Python diff and reply starting with APPROVE or CHANGES_REQUESTED plus one sentence:\n```diff\n+def binary_search(arr: list[int], target: int) -> int:\n+    lo, hi = 0, len(arr) - 1\n+    while lo <= hi:\n+        mid = lo + (hi - lo) // 2\n+        if arr[mid] == target:\n+            return mid\n+        if arr[mid] < target:\n+            lo = mid + 1\n+        else:\n+            hi = mid - 1\n+    return -1\n```",
        "APPROVE: Correctly handles boundary conditions including empty and single-element arrays.",
        "CHANGES_REQUESTED: Has an off-by-one bug in the while condition.",
        verdict="APPROVE",
    ),
]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _extract_verdict(text: str) -> str | None:
    head = (text or "").strip().upper()[:120]
    has_cr = "CHANGES_REQUESTED" in head or "CHANGES REQUESTED" in head
    has_ap = bool(re.search(r"\bAPPROVE(?:D)?\b", head))
    if has_cr and not has_ap:
        return "CHANGES_REQUESTED"
    if has_ap and not has_cr:
        return "APPROVE"
    if has_cr and has_ap:
        idx_cr = head.find("CHANGES")
        idx_ap = head.find("APPROVE")
        return "CHANGES_REQUESTED" if idx_cr < idx_ap else "APPROVE"
    return None


def _matches_exact_number(text: str, target: str) -> bool:
    cleaned = (text or "").strip()
    nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", cleaned)
    if not nums:
        return False
    # Accept if the final standalone number or first standalone number (when short) equals target
    return nums[-1] == target or (len(nums) <= 2 and nums[0] == target)


def score_response(task: dict[str, Any], response_text: str) -> dict[str, Any]:
    raw = (response_text or "").strip()
    low = raw.lower()
    if not raw:
        return {"passed": False, "reason": "empty_response"}

    for forb in task.get("forbidden_substrings") or []:
        if forb.lower() in low:
            return {"passed": False, "reason": f"forbidden_match:{forb}"}

    verdict_req = task.get("verdict")
    if verdict_req:
        got = _extract_verdict(raw)
        if got != verdict_req:
            return {"passed": False, "reason": f"verdict_mismatch:got={got},want={verdict_req}"}

    exact_num = task.get("exact_number")
    if exact_num is not None:
        if not _matches_exact_number(raw, str(exact_num)):
            return {"passed": False, "reason": f"number_mismatch:want={exact_num}"}

    for idx, group in enumerate(task.get("any_of_groups") or []):
        if not any(tok.lower() in low for tok in group):
            return {"passed": False, "reason": f"missing_group_{idx}:{group[0]}"}

    return {"passed": True, "reason": "ok"}


def _query_chat(endpoint: str, model: str, prompt: str, timeout_s: float) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Be concise, exact, and follow formatting instructions strictly."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = max(1e-6, time.perf_counter() - t0)
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = str(msg.get("content") or msg.get("reasoning_content") or "")
    usage = body.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
    return {
        "text": text,
        "completion_tokens": comp_toks,
        "elapsed_s": elapsed,
        "tok_per_s": comp_toks / elapsed,
    }


def run_eval(
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    *,
    max_tasks: int = 50,
    timeout_s: float = 45.0,
    latest_path: Path = DEFAULT_LATEST_JSON,
    history_path: Path = DEFAULT_HISTORY_JSONL,
    write_telemetry: bool = True,
) -> dict[str, Any]:
    subset = TASKS[: max(1, min(len(TASKS), int(max_tasks)))]
    per_domain_pass: dict[str, int] = {}
    per_domain_total: dict[str, int] = {}
    tok_speeds: list[float] = []
    results: list[dict[str, Any]] = []
    errors = 0

    for task in subset:
        dom = task["domain"]
        per_domain_total[dom] = per_domain_total.get(dom, 0) + 1
        per_domain_pass.setdefault(dom, 0)
        try:
            r = _query_chat(endpoint, model, task["prompt"], timeout_s=timeout_s)
            sc = score_response(task, r["text"])
            if sc["passed"]:
                per_domain_pass[dom] += 1
            tok_speeds.append(float(r["tok_per_s"]))
            results.append(
                {
                    "id": task["id"],
                    "domain": dom,
                    "passed": sc["passed"],
                    "reason": sc["reason"],
                    "completion_tokens": r["completion_tokens"],
                    "elapsed_s": round(r["elapsed_s"], 3),
                    "tok_per_s": round(r["tok_per_s"], 2),
                }
            )
        except Exception as exc:
            errors += 1
            results.append(
                {
                    "id": task["id"],
                    "domain": dom,
                    "passed": False,
                    "reason": f"http_error:{type(exc).__name__}:{exc}",
                    "completion_tokens": 0,
                    "elapsed_s": 0.0,
                    "tok_per_s": 0.0,
                }
            )

    passed_count = sum(per_domain_pass.values())
    total_count = len(subset)
    per_domain_acc = {
        d: round(per_domain_pass[d] / max(1, per_domain_total[d]), 4)
        for d in sorted(per_domain_total)
    }
    report = {
        "schema": SCHEMA,
        "ok": errors == 0,
        "wrong_acc": 0,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "model": model,
        "passed_count": passed_count,
        "total_count": total_count,
        "overall_accuracy": round(passed_count / max(1, total_count), 4),
        "per_domain_accuracy": per_domain_acc,
        "per_domain_passed": per_domain_pass,
        "per_domain_total": per_domain_total,
        "p50_tok_per_s": round(statistics.median(tok_speeds), 2) if tok_speeds else 0.0,
        "max_tok_per_s": round(max(tok_speeds), 2) if tok_speeds else 0.0,
        "http_errors": errors,
        "results": results,
    }
    if write_telemetry:
        _atomic_write_json(latest_path, report)
        summary_row = {k: v for k, v in report.items() if k != "results"}
        _append_jsonl(history_path, summary_row)
    return report


def run_self_test() -> dict[str, Any]:
    assert len(TASKS) == 50, f"expected 50 tasks, got {len(TASKS)}"
    ids = [t["id"] for t in TASKS]
    assert len(set(ids)) == 50, "duplicate task ids"
    by_dom: dict[str, int] = {}
    for t in TASKS:
        by_dom[t["domain"]] = by_dom.get(t["domain"], 0) + 1
    assert by_dom == {"rust": 10, "compiler": 10, "python": 10, "math": 10, "review": 10}, by_dom

    golden_pass = 0
    wrong_pass = 0
    for t in TASKS:
        g = score_response(t, t["golden_answer"])
        assert g["passed"], f"golden failed for {t['id']}: {g}"
        golden_pass += 1
        w = score_response(t, t["wrong_answer"])
        assert not w["passed"], f"wrong answer unexpectedly passed for {t['id']}: {w}"
        if w["passed"]:
            wrong_pass += 1

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "latest.json"
        hp = Path(td) / "history.jsonl"
        sample = {"schema": SCHEMA, "ok": True, "wrong_acc": 0, "passed_count": 50, "total_count": 50}
        _atomic_write_json(lp, sample)
        _append_jsonl(hp, sample)
        assert json.loads(lp.read_text(encoding="utf-8"))["passed_count"] == 50
        assert len(hp.read_text(encoding="utf-8").splitlines()) == 1

    return {
        "schema": f"{SCHEMA}.selftest",
        "ok": True,
        "wrong_acc": 0,
        "total_tasks": len(TASKS),
        "domains": by_dom,
        "golden_passed": golden_pass,
        "wrong_passed": wrong_pass,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Fixed-50 Deterministic Blind Eval Anchor")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tasks", type=int, default=50)
    ap.add_argument("--timeout-s", type=float, default=45.0)
    ap.add_argument("--latest-path", type=Path, default=DEFAULT_LATEST_JSON)
    ap.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_JSONL)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        latest = Path(__file__).resolve().parents[2] / "CEREWORLD_FIXED50_BLIND_EVAL_LATEST.json"
        _atomic_write_json(latest, {k: v for k, v in out.items() if k != "results"})
        print(json.dumps(out, indent=2))
        return 0
    if args.run_live:
        rep = run_eval(
            endpoint=args.endpoint,
            model=args.model,
            max_tasks=args.max_tasks,
            timeout_s=args.timeout_s,
            latest_path=args.latest_path,
            history_path=args.history_path,
        )
        if args.json:
            print(json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=2))
        else:
            print(
                f"Fixed-50 Blind Eval: {rep['passed_count']}/{rep['total_count']} ({rep['overall_accuracy']*100:.1f}%) "
                f"| p50={rep['p50_tok_per_s']} tok/s max={rep['max_tok_per_s']} tok/s | domains={rep['per_domain_accuracy']}"
            )
        return 0 if rep["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
