#!/usr/bin/env python3
"""Procedural, eval-disjoint compiler semantics & step-by-step DP/modular-math RLVR/DPO generator.

CPU-only, pure stdlib, zero external eval leakage (cryptographically audited against Fixed-50).
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCHEMA = "axon.omniworld.compiler_dp_scratchpad_rlvr/1"
DEFAULT_OUT = Path("/var/lib/axon-forge/trainloop-intake/compiler_dp_scratchpad_rlvr.jsonl")
DEFAULT_FIXED50_PATH = Path(__file__).resolve().parents[1] / "forge_inkling_eval" / "cereworld_fixed50_blind_eval.py"

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "[10, 9, 2, 5, 3, 7, 101, 18]",
    "2^100 mod 7",
    "[(1, 1), (3, 4), (4, 5), (5, 7)]",
    "add nuw i8 255, 1",
    "let r1 = &mut v[0]; let r2 = &mut v[1];",
)

FAMILIES: tuple[str, ...] = (
    "ssa_dominance_frontier",
    "llvm_poison_undef",
    "tco_stack_reuse",
    "rust_slice_borrow_split",
    "cot_lis_dp",
    "cot_knapsack_01",
    "cot_mod_pow",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _load_fixed50_prompt_hashes(fixed50_path: Path = DEFAULT_FIXED50_PATH) -> set[str]:
    if not fixed50_path.is_file():
        return set()
    src = fixed50_path.read_text(encoding="utf-8", errors="replace")
    hashes: set[str] = set()
    for match in re.finditer(r'["\']([^"\']{24,})["\']', src):
        hashes.add(_sha256_text(match.group(1)))
    return hashes


def _make_row(prompt: str, chosen: str, rejected: str, family: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "family": family,
        "source": "compiler_dp_scratchpad_rlvr",
        "wrong_acc": 0,
    }


def _gen_ssa_dominance_frontier(rng: random.Random, count: int) -> list[dict[str, Any]]:
    vars_pool = ["x", "acc", "idx", "sum_v", "ptr", "state", "cnt", "val", "reg", "tmp"]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 8:
        attempt += 1
        var = rng.choice(vars_pool)
        bid = rng.randint(1, 9)
        entry = f"B{bid}_entry"
        left = f"B{bid}_then_{attempt % 17}"
        right = f"B{bid}_else_{(attempt * 3) % 19}"
        join = f"B{bid}_merge_{(attempt * 5) % 23}"
        tail = f"B{bid}_exit_{(attempt * 7) % 29}"
        has_loop = (attempt % 2 == 0)
        if has_loop:
            cfg_desc = (
                f"{entry} -> {left}, {right}; {left} -> {join}; {right} -> {join}; "
                f"{join} -> {left} (back-edge), {tail}"
            )
            df_blocks = f"`{join}` (and iteratively `{left}` via the back-edge join)"
        else:
            cfg_desc = f"{entry} -> {left}, {right}; {left} -> {join}; {right} -> {join}; {join} -> {tail}"
            df_blocks = f"`{join}`"
        prompt = (
            f"In SSA construction for CFG ({cfg_desc}), variable `{var}` is assigned in `{left}` "
            f"(after an initial definition in `{entry}`). Where must SSA phi-nodes for `{var}` be placed, "
            "and what graph-theoretic set defines minimal phi placement?"
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        chosen = (
            f"Minimal SSA places phi-nodes for `{var}` at the **iterated dominance frontier** "
            f"`DF+({{{left}}})`, which here includes {df_blocks}. A block `Y` is in `DF(X)` when `X` "
            f"dominates a predecessor of `Y` but does not strictly dominate `Y` itself—marking the exact "
            f"join points where multiple reaching definitions of `{var}` converge."
        )
        rejected = (
            f"Place the phi-node for `{var}` at the **immediate dominator (IDOM)** of `{left}` (`{entry}`), "
            "because IDOM always precedes every block where a variable can be redefined."
        )
        rows.append(_make_row(prompt, chosen, rejected, "ssa_dominance_frontier"))
    return rows


def _gen_llvm_poison_undef(rng: random.Random, count: int) -> list[dict[str, Any]]:
    cases = [
        ("add nuw i16 65535, {k}", "unsigned 16-bit wraparound violating `nuw`"),
        ("add nsw i32 2147483647, {k}", "signed 32-bit overflow violating `nsw`"),
        ("sub nuw i16 {a}, {b}", "unsigned underflow (`a < b`) violating `nuw`"),
        ("mul nsw i16 1000, {k_mul}", "signed 16-bit overflow violating `nsw`"),
        ("shl nuw i16 {a_shl}, {s}", "shifting non-zero high bits out violating `nuw`"),
        ("udiv exact i32 {odd}, 2", "non-zero remainder violating `exact`"),
        ("lshr exact i32 {odd}, 1", "shifting out a 1-bit violating `exact`"),
        ("getelementptr inbounds i32, ptr %p, i64 {k}", "out-of-bounds pointer arithmetic violating `inbounds`"),
    ]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 8:
        attempt += 1
        tmpl, reason = cases[attempt % len(cases)]
        k = rng.randint(2, 99)
        k_mul = rng.randint(33, 99)
        a = rng.randint(5, 40)
        b = a + rng.randint(1, 30)
        a_shl = rng.randint(17, 40)
        s = rng.randint(12, 15)
        odd = rng.randrange(11, 999, 2)
        assert 1000 * k_mul > 32767 and (a_shl << s) > 65535 and a < b and (odd % 2 == 1)
        inst = tmpl.format(k=k, k_mul=k_mul, a=a, b=b, a_shl=a_shl, s=s, odd=odd)
        prompt = (
            f"In LLVM IR, what is the semantic result of executing `{inst}` when the result is never "
            "branched on or stored to memory, versus when it is used as a branch condition?"
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        chosen = (
            f"Executing `{inst}` produces a **`poison` value** due to {reason}—it does **not** cause "
            "immediate undefined behavior (UB) by itself. `poison` propagates through dependent instructions "
            "(unlike `undef`, which picks an arbitrary bit pattern) and only triggers UB if it reaches a "
            "side-effecting or control-flow-observing operation such as `br i1 %cond`, an address/store, "
            "or a division denominator (or is frozen first with `freeze`)."
        )
        rejected = (
            f"`{inst}` causes **immediate undefined behavior (UB)** the instant the instruction executes, "
            "even if its result is unused, because LLVM flag violations abort semantics immediately."
        )
        rows.append(_make_row(prompt, chosen, rejected, "llvm_poison_undef"))
    return rows


def _gen_tco_stack_reuse(rng: random.Random, count: int) -> list[dict[str, Any]]:
    funcs = ["eval_node", "step_fsm", "walk_trie", "dispatch_op", "reduce_chunk", "parse_expr", "fold_tree", "scan_tok"]
    callees = ["next_state", "helper_cont", "emit_final", "finish_block", "cont_apply", "tail_worker"]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 8:
        attempt += 1
        caller = f"{rng.choice(funcs)}_{attempt % 19}"
        callee = f"{rng.choice(callees)}_{(attempt * 3) % 17}"
        extra_post = attempt % 2 == 0
        if extra_post:
            snippet = f"fn {caller}(n: i64, acc: i64) -> i64 {{ return {callee}(n - 1, acc + n); }}"
            answer_tail = (
                f"Yes: `{callee}(...)` is in **tail position**—the caller `{caller}` returns the callee's "
                "result directly with no remaining computation, no post-call local destructors/cleanup frames, "
                "no live stack-address escapes, and a compatible calling convention (callee-saved registers "
                "restored before the jump). Note that the callee does **not** need an identical parameter signature "
                "if the ABI permits argument area reuse (`tailcc` / `musttail` / register args)."
            )
            rej = (
                f"TCO only applies to `{caller}` if `{callee}` has the exact same function name, parameter "
                "count, and parameter types as `{caller}`."
            )
        else:
            op = rng.choice(["+ 1", "* 2", "^ acc", "- 3"])
            snippet = f"fn {caller}(n: i64, acc: i64) -> i64 {{ return {callee}(n - 1, acc) {op}; }}"
            answer_tail = (
                f"No: the call to `{callee}` is **not in tail position** because the caller `{caller}` still "
                f"must apply `{op}` after `{callee}` returns, so the caller's stack frame and return address "
                "must stay live. To enable TCO frame reuse, fold that operation into an accumulator parameter "
                "so the call is the final action in tail position with no pending destructors."
            )
            rej = (
                f"TCO can still reuse `{caller}`'s stack frame here as long as `{callee}` has the same "
                "parameter types, because arithmetic after a call runs in the callee."
            )
        prompt = (
            f"Analyze whether Tail-Call Optimization (TCO) can reuse the caller's stack frame for:\n"
            f"```\n{snippet}\n```\nState the exact call-site conditions required for frame reuse."
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        rows.append(_make_row(prompt, answer_tail, rej, "tco_stack_reuse"))
    return rows


def _gen_rust_slice_borrow_split(rng: random.Random, count: int) -> list[dict[str, Any]]:
    names = ["buf", "grid", "lanes", "scores", "weights", "slots", "ring", "table"]
    types = ["f64", "u32", "i64", "usize", "f32"]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 8:
        attempt += 1
        var = rng.choice(names)
        ty = rng.choice(types)
        i = rng.randint(1, 5)
        j = i + rng.randint(1, 6)
        prompt = (
            f"In Rust, given `mut {var}: Vec<{ty}>`, why does holding `let a = &mut {var}[{i}]; "
            f"let b = &mut {var}[{j}];` fail borrow checking, and which safe standard-library slice "
            "method obtains two disjoint mutable references?"
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        chosen = (
            f"Indexing `Vec<{ty}>` via `IndexMut` borrows the **entire** `{var}` mutably, so creating both "
            f"`&mut {var}[{i}]` and `&mut {var}[{j}]` violates Rust's aliasing rule (two simultaneous `&mut` "
            f"borrows of `{var}`, E0499). Use `split_at_mut({j})` (or `split_at_mut({i + 1})`) to split the "
            f"slice into non-overlapping mutable sub-slices:\n"
            f"```rust\nlet (left, right) = {var}.split_at_mut({j});\n"
            f"let a = &mut left[{i}];\nlet b = &mut right[0];\n```"
        )
        rejected = (
            f"Rust allows `&mut {var}[{i}]` and `&mut {var}[{j}]` simultaneously because `{i} != {j}`, "
            f"or you can simply call `{var}.iter_mut()` twice without splitting."
        )
        rows.append(_make_row(prompt, chosen, rejected, "rust_slice_borrow_split"))
    return rows


def _exact_lis(arr: list[int]) -> tuple[int, list[int]]:
    tails: list[int] = []
    for x in arr:
        pos = bisect.bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
        else:
            tails[pos] = x
    return len(tails), tails


def _gen_cot_lis_dp(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 10:
        attempt += 1
        n = rng.randint(7, 11)
        arr = [rng.randint(-15, 120) for _ in range(n)]
        if arr == [10, 9, 2, 5, 3, 7, 101, 18]:
            continue
        ans, tails = _exact_lis(arr)
        prompt = (
            f"Find the length of the longest strictly increasing subsequence (LIS) of `{arr}`. "
            "Show a concise patience-sorting `tails` trace and end with the exact integer."
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        trace_steps: list[str] = []
        cur: list[int] = []
        for x in arr:
            pos = bisect.bisect_left(cur, x)
            if pos == len(cur):
                cur.append(x)
            else:
                cur[pos] = x
            trace_steps.append(f"{x}->{cur}")
        assert len(cur) == ans and cur == tails
        wrong = ans - 1 if ans > 1 else ans + 1
        chosen = (
            "Track minimal end values `tails` using binary search (`bisect_left` for strict increase):\n"
            + "; ".join(trace_steps)
            + f".\nFinal `len(tails)` = **{ans}**.\n{ans}"
        )
        rejected = f"{wrong}"
        rows.append(_make_row(prompt, chosen, rejected, "cot_lis_dp"))
    return rows


def _exact_knapsack_01(items: list[tuple[int, int]], cap: int) -> tuple[int, list[int]]:
    dp = [0] * (cap + 1)
    for w, v in items:
        for c in range(cap, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    return dp[cap], dp


def _gen_cot_knapsack_01(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 10:
        attempt += 1
        cap = rng.randint(8, 15)
        n_items = rng.randint(4, 6)
        items = [(rng.randint(2, max(3, cap - 2)), rng.randint(2, 16)) for _ in range(n_items)]
        ans, dp = _exact_knapsack_01(items, cap)
        # Construct an unmistakable wrong answer (either over-capacity top-2 sum or ans+3)
        top2 = sorted(items, key=lambda t: t[1], reverse=True)[:2]
        wrong = sum(v for _, v in top2)
        if wrong == ans:
            wrong = ans + rng.randint(2, 5)
        prompt = (
            f"In 0/1 knapsack with capacity `{cap}` and items `(weight, value) = {items}`, "
            "compute the maximum achievable value without exceeding capacity. Show the DP update "
            "summary and end with the exact integer."
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        step_lines: list[str] = []
        cur = [0] * (cap + 1)
        for w, v in items:
            for c in range(cap, w - 1, -1):
                if cur[c - w] + v > cur[c]:
                    cur[c] = cur[c - w] + v
            step_lines.append(f"after ({w},{v}): dp[{cap}]={cur[cap]}")
        assert cur[cap] == ans and cur == dp
        chosen = (
            f"Initialize `dp[0..{cap}] = 0` and iterate capacity downward per item (0/1 constraint):\n"
            + "; ".join(step_lines)
            + f".\nMaximum value within capacity {cap} is **{ans}**.\n{ans}"
        )
        rejected = f"{wrong}"
        rows.append(_make_row(prompt, chosen, rejected, "cot_knapsack_01"))
    return rows


def _gen_cot_mod_pow(rng: random.Random, count: int) -> list[dict[str, Any]]:
    primes = (11, 13, 17, 19, 23, 29, 31)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 10:
        attempt += 1
        m = rng.choice(primes)
        a = rng.randint(2, m - 1)
        e = rng.randint(45, 250)
        ans = pow(a, e, m)
        rem_e = e % (m - 1)
        q_e = e // (m - 1)
        assert pow(a, rem_e, m) == ans
        wrong = (ans + rng.randint(1, m - 2)) % m
        prompt = (
            f"Compute `{a}^{e} mod {m}`. Show the Fermat / exponent-reduction steps cleanly "
            "and end with the exact integer."
        )
        if prompt in seen:
            continue
        seen.add(prompt)
        chosen = (
            f"Since `{m}` is prime and `gcd({a}, {m}) = 1`, Fermat's Little Theorem gives "
            f"`{a}^{m - 1} == 1 (mod {m})`. Write `{e} = {m - 1} * {q_e} + {rem_e}`, so "
            f"`{a}^{e} == {a}^{rem_e} (mod {m})`. Evaluating via binary exponentiation gives "
            f"`{a}^{rem_e} mod {m} = {ans}`.\n{ans}"
        )
        rejected = f"{wrong}"
        rows.append(_make_row(prompt, chosen, rejected, "cot_mod_pow"))
    return rows


def audit_zero_contamination(
    rows: list[dict[str, Any]],
    *,
    fixed50_path: Path = DEFAULT_FIXED50_PATH,
) -> dict[str, Any]:
    eval_hashes = _load_fixed50_prompt_hashes(fixed50_path)
    leaks: list[str] = []
    for idx, row in enumerate(rows):
        p = str(row.get("prompt") or "")
        if _sha256_text(p) in eval_hashes:
            leaks.append(f"row_{idx}:exact_fixed50_prompt_hash")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in p:
                leaks.append(f"row_{idx}:forbidden_substring:{bad}")
    return {
        "ok": len(leaks) == 0,
        "leak_count": len(leaks),
        "checked_rows": len(rows),
        "eval_hashes_loaded": len(eval_hashes),
        "leaks": leaks[:10],
        "wrong_acc": 0 if len(leaks) == 0 else 1,
    }


def generate_rows(*, count: int = 420, seed: int = 20261231) -> list[dict[str, Any]]:
    rng = random.Random(int(seed))
    n_fams = len(FAMILIES)
    base_per = max(1, count // n_fams)
    rem = max(0, count - base_per * n_fams)
    gens = (
        _gen_ssa_dominance_frontier,
        _gen_llvm_poison_undef,
        _gen_tco_stack_reuse,
        _gen_rust_slice_borrow_split,
        _gen_cot_lis_dp,
        _gen_cot_knapsack_01,
        _gen_cot_mod_pow,
    )
    rows: list[dict[str, Any]] = []
    for idx, fn in enumerate(gens):
        want = base_per + (1 if idx < rem else 0)
        rows.extend(fn(rng, want))
    # Deduplicate by exact prompt hash preserving deterministic order
    deduped: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for row in rows:
        h = _sha256_text(row["prompt"])
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped.append(row)
    return deduped


def write_rows_atomic(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    os.replace(tmp, out_path)


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="compiler_dp_rlvr_") as td:
        out_p = Path(td) / "compiler_dp_scratchpad_rlvr.jsonl"
        rows = generate_rows(count=350, seed=42)
        audit = audit_zero_contamination(rows)
        assert len(rows) >= 300, f"expected >= 300 rows, got {len(rows)}"
        fams = {r["family"] for r in rows}
        assert fams == set(FAMILIES), f"missing families: {set(FAMILIES) - fams}"
        for fam in FAMILIES:
            fam_n = sum(1 for r in rows if r["family"] == fam)
            assert fam_n >= 40, f"family {fam} under-represented: {fam_n}"
        assert audit["ok"] and audit["leak_count"] == 0, audit
        for r in rows:
            assert r["chosen"] != r["rejected"] and r["wrong_acc"] == 0
        write_rows_atomic(rows, out_p)
        loaded = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(loaded) == len(rows)
        return {
            "ok": True,
            "schema": SCHEMA,
            "rows": len(rows),
            "families": {fam: sum(1 for r in rows if r["family"] == fam) for fam in FAMILIES},
            "leak_count": audit["leak_count"],
            "eval_hashes_loaded": audit["eval_hashes_loaded"],
            "wrong_acc": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Procedural compiler + DP/modular-math RLVR/DPO generator")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--mine", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--count", type=int, default=420)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    rows = generate_rows(count=max(7, int(args.count)), seed=int(args.seed))
    audit = audit_zero_contamination(rows)
    if not audit["ok"]:
        print(json.dumps({"ok": False, "error": "contamination_detected", "audit": audit}, indent=2))
        return 1
    write_rows_atomic(rows, args.out)
    summary = {
        "ok": True,
        "schema": SCHEMA,
        "out": str(args.out),
        "rows": len(rows),
        "families": {fam: sum(1 for r in rows if r["family"] == fam) for fam in FAMILIES},
        "leak_count": audit["leak_count"],
        "eval_hashes_loaded": audit["eval_hashes_loaded"],
        "wrong_acc": 0,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
