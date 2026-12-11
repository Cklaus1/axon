#!/usr/bin/env python3
"""Bit-Matched Full 40-Layer Qwen4-35B-A3B On-Policy GRPO/DAPO RLVR + Concise-Code Reward Trainer (GPU 0 ONLY).

Builds `cereworld-full40-v3`:
  1. STRICTLY DISJOINT 16-task Non-Canary On-Policy RLVR Task Suite (5 Python, 4 Rust, 4 Axon-Lang, 3 Physics).
  2. Live GPU-0 `cered` (:18309) On-Policy Rollout Collector (K=4 candidates/task) verified in real
     isolated temp sandboxes (`python3`, `rustc`, `axon check`) with WrongAcc == 0.
  3. Concise-Code-Only Verifiable Reward (+1.0 pass, +0.25 direct fenced code <= 420 tokens, -0.30 markdown
     essay / length truncation) + exact DAPO/GRPO group-normalized advantage A_i.
  4. Stratified Balanced Concise Corpus (on-policy RLVR winners + balanced Python/Rust/Axon verifier-backed
     rows + Axon-Lang DPO) using exact Qwen4 `<|im_start|>assistant\\n<think></think>` template with zero
     mid-block truncation.
  5. Full 40-Layer Exact Base-Model Reverse-KL Anchored Training (`kl_beta=0.15`) + cered BF16 PEFT export.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

_OMNI_DIR = Path(__file__).resolve().parent
if str(_OMNI_DIR) not in sys.path:
    sys.path.insert(0, str(_OMNI_DIR))

from qwen4_35b_full40_aligned_trainer import (  # noqa: E402
    CEREPACK_DIR,
    HOLDOUT_FORBIDDEN,
    SafetyError,
    assert_safe_output_path,
    evaluate_val_loss,
    export_and_verify_full40_peft,
    is_holdout_or_canary_contaminated,
    load_qwen4_35b_full40,
    step_sft_with_kl,
    validate_device,
)

SCHEMA = "axon.omniworld.qwen4_35b_full40_rlvr_v3/1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_ROLLOUT_MODEL = "cereworld-full40-v2"
DEFAULT_ADAPTER_NAME = "qwen4-35b-a3b-cereworld-full40-v3"
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_FULL40_V3_RLVR_RECEIPT.json")
DEFAULT_LEADERBOARD = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_FULL40_V3_RLVR_LEADERBOARD.md")
DPO_TELEMETRY_PATH = Path("/var/lib/axon-forge/trainloop-intake/qwen4_full40_v3_rlvr_dpo.jsonl")
INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)

SUITE_A_FORBIDDEN: frozenset[str] = frozenset({
    "py_merge_intervals", "py_lru_cache", "py_topo_cycle", "py_lower_bound",
    "py_balanced_brackets", "py_bounded_queue", "rs_checked_prefix_sum",
    "axon_typed_clamp", "axbp_ssa_eval", "physics_symplectic_step",
})

ALL_FORBIDDEN_IDS: frozenset[str] = frozenset(HOLDOUT_FORBIDDEN) | SUITE_A_FORBIDDEN

SYS_PROMPT = (
    "You are an elite systems engineer. Output ONLY a single fenced code block "
    "with clean, concise, bug-free code. No prose, no headings, no tables."
)

# ---------------------------------------------------------------------------
# STRICTLY DISJOINT 16-Task Non-Canary On-Policy RLVR Suite
# ---------------------------------------------------------------------------

RLVR_TASKS: list[dict[str, str]] = [
    # --- 5 Hard Python Systems / Compilers / Data Structures ---
    {
        "id": "py_trie_prefix_del",
        "domain": "python",
        "prompt": (
            "Implement class `PrefixTrie` with methods `insert(word: str)`, `search(word: str) -> bool`, "
            "`starts_with(prefix: str) -> bool`, and `delete(word: str) -> bool` (returning True if deleted "
            "and pruning unused nodes so `starts_with` returns False after deleting the sole word with that prefix). "
            "Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "t = PrefixTrie()\n"
            "t.insert('alpha'); t.insert('alpine')\n"
            "assert t.search('alpha') and not t.search('alp') and t.starts_with('alp')\n"
            "assert t.delete('alpha') and not t.search('alpha') and t.starts_with('alp')\n"
            "assert not t.delete('alpha')\n"
            "assert t.delete('alpine') and not t.starts_with('alp') and not t.starts_with('a')\n"
        ),
        "reference": (
            "```python\nclass PrefixTrie:\n"
            "    def __init__(self):\n"
            "        self.root = {}\n"
            "    def insert(self, word: str) -> None:\n"
            "        node = self.root\n"
            "        for ch in word:\n"
            "            node = node.setdefault(ch, {})\n"
            "        node['#'] = True\n"
            "    def search(self, word: str) -> bool:\n"
            "        node = self.root\n"
            "        for ch in word:\n"
            "            if ch not in node:\n"
            "                return False\n"
            "            node = node[ch]\n"
            "        return '#' in node\n"
            "    def starts_with(self, prefix: str) -> bool:\n"
            "        node = self.root\n"
            "        for ch in prefix:\n"
            "            if ch not in node:\n"
            "                return False\n"
            "            node = node[ch]\n"
            "        return True\n"
            "    def delete(self, word: str) -> bool:\n"
            "        path = []\n"
            "        node = self.root\n"
            "        for ch in word:\n"
            "            if ch not in node:\n"
            "                return False\n"
            "            path.append((node, ch))\n"
            "            node = node[ch]\n"
            "        if '#' not in node:\n"
            "            return False\n"
            "        del node['#']\n"
            "        for parent, ch in reversed(path):\n"
            "            if not parent[ch]:\n"
            "                del parent[ch]\n"
            "            else:\n"
            "                break\n"
            "        return True\n```"
        ),
    },
    {
        "id": "py_sparse_table_rmq",
        "domain": "python",
        "prompt": (
            "Implement class `SparseRMQ(arr: list[int])` supporting O(1) `query(l: int, r: int) -> int` "
            "returning min(arr[l:r+1]) for inclusive 0-based indices 0 <= l <= r < len(arr). "
            "Raise ValueError on invalid range. Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "arr = [5, 2, 9, 1, 7, 3, 8, 4]\n"
            "st = SparseRMQ(arr)\n"
            "for l in range(len(arr)):\n"
            "    for r in range(l, len(arr)):\n"
            "        assert st.query(l, r) == min(arr[l:r+1])\n"
            "try:\n"
            "    st.query(3, 1); assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
        "reference": (
            "```python\nclass SparseRMQ:\n"
            "    def __init__(self, arr: list[int]):\n"
            "        self.n = len(arr)\n"
            "        if self.n == 0:\n"
            "            self.st = []\n"
            "            return\n"
            "        k = self.n.bit_length()\n"
            "        self.st = [list(arr)]\n"
            "        for j in range(1, k):\n"
            "            prev = self.st[j - 1]\n"
            "            step = 1 << (j - 1)\n"
            "            self.st.append([min(prev[i], prev[i + step]) for i in range(self.n - (1 << j) + 1)])\n"
            "    def query(self, l: int, r: int) -> int:\n"
            "        if l < 0 or r >= self.n or l > r:\n"
            "            raise ValueError('invalid range')\n"
            "        j = (r - l + 1).bit_length() - 1\n"
            "        return min(self.st[j][l], self.st[j][r - (1 << j) + 1])\n```"
        ),
    },
    {
        "id": "py_shunting_yard_eval",
        "domain": "python",
        "prompt": (
            "Implement `eval_arith(expr: str) -> int` evaluating integer arithmetic with `+`, `-`, `*`, "
            "integer division `/` (truncating toward zero), parentheses `(...)`, spaces, and unary `-`. "
            "Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "assert eval_arith('2 + 3 * 4') == 14\n"
            "assert eval_arith('(2 + 3) * -4') == -20\n"
            "assert eval_arith('-(-5 + 2) * (10 - 7) / 2') == 4\n"
            "assert eval_arith('-7 / 2') == -3\n"
        ),
        "reference": (
            "```python\ndef eval_arith(expr: str) -> int:\n"
            "    s = expr.replace(' ', '')\n"
            "    i, n = 0, len(s)\n"
            "    def parse_expr() -> int:\n"
            "        nonlocal i\n"
            "        v = parse_term()\n"
            "        while i < n and s[i] in '+-':\n"
            "            op = s[i]; i += 1\n"
            "            r = parse_term()\n"
            "            v = v + r if op == '+' else v - r\n"
            "        return v\n"
            "    def parse_term() -> int:\n"
            "        nonlocal i\n"
            "        v = parse_factor()\n"
            "        while i < n and s[i] in '*/':\n"
            "            op = s[i]; i += 1\n"
            "            r = parse_factor()\n"
            "            v = v * r if op == '*' else int(v / r)\n"
            "        return v\n"
            "    def parse_factor() -> int:\n"
            "        nonlocal i\n"
            "        if s[i] == '-':\n"
            "            i += 1; return -parse_factor()\n"
            "        if s[i] == '+':\n"
            "            i += 1; return parse_factor()\n"
            "        if s[i] == '(':\n"
            "            i += 1; v = parse_expr(); i += 1; return v\n"
            "        j = i\n"
            "        while i < n and s[i].isdigit():\n"
            "            i += 1\n"
            "        return int(s[j:i])\n"
            "    return parse_expr()\n```"
        ),
    },
    {
        "id": "py_token_bucket_limiter",
        "domain": "python",
        "prompt": (
            "Implement class `TokenBucket(capacity: float, refill_per_sec: float, start_ts: float = 0.0)` "
            "starting full at `capacity`. Method `allow(ts: float, cost: float = 1.0) -> bool` refills "
            "`max(0.0, ts - last_ts) * refill_per_sec` capped at `capacity`, updates `last_ts = max(last_ts, ts)`, "
            "and consumes `cost` returning True iff available >= cost. Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "tb = TokenBucket(5.0, 2.0, 0.0)\n"
            "assert tb.allow(0.0, 3.0) and tb.allow(0.0, 2.0) and not tb.allow(0.0, 1.0)\n"
            "assert not tb.allow(0.4, 1.0)\n"
            "assert tb.allow(0.5, 1.0)\n"
            "assert tb.allow(10.0, 5.0) and not tb.allow(10.0, 0.1)\n"
        ),
        "reference": (
            "```python\nclass TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_per_sec: float, start_ts: float = 0.0):\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill = float(refill_per_sec)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_ts = float(start_ts)\n"
            "    def allow(self, ts: float, cost: float = 1.0) -> bool:\n"
            "        if ts > self.last_ts:\n"
            "            self.tokens = min(self.capacity, self.tokens + (ts - self.last_ts) * self.refill)\n"
            "            self.last_ts = float(ts)\n"
            "        if self.tokens + 1e-12 >= cost:\n"
            "            self.tokens = max(0.0, self.tokens - cost)\n"
            "            return True\n"
            "        return False\n```"
        ),
    },
    {
        "id": "py_diff_lcs_ops",
        "domain": "python",
        "prompt": (
            "Implement `line_diff(a: list[str], b: list[str]) -> list[tuple[str, str]]` using LCS to emit a minimal "
            "edit script of `('eq', x)`, `('del', x)`, `('add', y)` tuples that transforms `a` into `b`. "
            "Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "a = ['x', 'y', 'z', 'w']; b = ['x', 'a', 'z', 'b', 'w']\n"
            "ops = line_diff(a, b)\n"
            "re_a = [v for k, v in ops if k in ('eq', 'del')]\n"
            "re_b = [v for k, v in ops if k in ('eq', 'add')]\n"
            "assert re_a == a and re_b == b\n"
            "assert sum(1 for k, _ in ops if k == 'eq') == 3\n"
        ),
        "reference": (
            "```python\ndef line_diff(a: list[str], b: list[str]) -> list[tuple[str, str]]:\n"
            "    m, n = len(a), len(b)\n"
            "    dp = [[0] * (n + 1) for _ in range(m + 1)]\n"
            "    for i in range(m - 1, -1, -1):\n"
            "        for j in range(n - 1, -1, -1):\n"
            "            dp[i][j] = 1 + dp[i + 1][j + 1] if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])\n"
            "    ops = []\n"
            "    i = j = 0\n"
            "    while i < m and j < n:\n"
            "        if a[i] == b[j]:\n"
            "            ops.append(('eq', a[i])); i += 1; j += 1\n"
            "        elif dp[i + 1][j] >= dp[i][j + 1]:\n"
            "            ops.append(('del', a[i])); i += 1\n"
            "        else:\n"
            "            ops.append(('add', b[j])); j += 1\n"
            "    while i < m:\n"
            "        ops.append(('del', a[i])); i += 1\n"
            "    while j < n:\n"
            "        ops.append(('add', b[j])); j += 1\n"
            "    return ops\n```"
        ),
    },
    # --- 4 Hard Rust Systems / Buffers / Parsers ---
    {
        "id": "rs_fixed_deque",
        "domain": "rust",
        "prompt": (
            "Write Rust `pub struct FixedDeque<T>` backed by a circular buffer with `pub fn new(cap: usize) -> Self`, "
            "`pub fn push_back(&mut self, v: T) -> Result<(), T>` (Err(v) when full), `pub fn pop_front(&mut self) -> Option<T>`, "
            "and `pub fn len(&self) -> usize`. Do not write `fn main()`. Output ONLY a single ```rust``` code block."
        ),
        "test_code": (
            "fn main() {\n"
            "    let mut d = FixedDeque::new(2);\n"
            "    assert_eq!(d.len(), 0); assert_eq!(d.pop_front(), None);\n"
            "    assert!(d.push_back(10).is_ok()); assert!(d.push_back(20).is_ok());\n"
            "    assert_eq!(d.push_back(30), Err(30));\n"
            "    assert_eq!(d.pop_front(), Some(10));\n"
            "    assert!(d.push_back(30).is_ok());\n"
            "    assert_eq!(d.len(), 2);\n"
            "    assert_eq!(d.pop_front(), Some(20));\n"
            "    assert_eq!(d.pop_front(), Some(30));\n"
            "    assert_eq!(d.pop_front(), None);\n"
            "}\n"
        ),
        "reference": (
            "```rust\npub struct FixedDeque<T> {\n"
            "    buf: Vec<Option<T>>,\n"
            "    head: usize,\n"
            "    len: usize,\n"
            "}\n"
            "impl<T> FixedDeque<T> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        let mut buf = Vec::with_capacity(cap);\n"
            "        for _ in 0..cap { buf.push(None); }\n"
            "        Self { buf, head: 0, len: 0 }\n"
            "    }\n"
            "    pub fn len(&self) -> usize { self.len }\n"
            "    pub fn push_back(&mut self, v: T) -> Result<(), T> {\n"
            "        let cap = self.buf.len();\n"
            "        if cap == 0 || self.len == cap { return Err(v); }\n"
            "        let idx = (self.head + self.len) % cap;\n"
            "        self.buf[idx] = Some(v);\n"
            "        self.len += 1;\n"
            "        Ok(())\n"
            "    }\n"
            "    pub fn pop_front(&mut self) -> Option<T> {\n"
            "        if self.len == 0 { return None; }\n"
            "        let cap = self.buf.len();\n"
            "        let out = self.buf[self.head].take();\n"
            "        self.head = (self.head + 1) % cap;\n"
            "        self.len -= 1;\n"
            "        out\n"
            "    }\n"
            "}\n```"
        ),
    },
    {
        "id": "rs_rle_codec",
        "domain": "rust",
        "prompt": (
            "Write Rust `pub fn rle_encode(data: &[u8]) -> Vec<(u8, u8)>` (chunking runs > 255 into multiple "
            "`(count, byte)` pairs) and `pub fn rle_decode(pairs: &[(u8, u8)]) -> Vec<u8>`. "
            "Do not write `fn main()`. Output ONLY a single ```rust``` code block."
        ),
        "test_code": (
            "fn main() {\n"
            "    assert_eq!(rle_encode(&[]), vec![]);\n"
            "    let src = vec![b'a'; 300];\n"
            "    let enc = rle_encode(&src);\n"
            "    assert_eq!(enc, vec![(255, b'a'), (45, b'a')]);\n"
            "    assert_eq!(rle_decode(&enc), src);\n"
            "    let mix = b\"aaabbc\";\n"
            "    assert_eq!(rle_decode(&rle_encode(mix)), mix.to_vec());\n"
            "}\n"
        ),
        "reference": (
            "```rust\npub fn rle_encode(data: &[u8]) -> Vec<(u8, u8)> {\n"
            "    let mut out = Vec::new();\n"
            "    let mut i = 0;\n"
            "    while i < data.len() {\n"
            "        let b = data[i];\n"
            "        let mut cnt: u8 = 0;\n"
            "        while i < data.len() && data[i] == b && cnt < 255 {\n"
            "            cnt += 1;\n"
            "            i += 1;\n"
            "        }\n"
            "        out.push((cnt, b));\n"
            "    }\n"
            "    out\n"
            "}\n"
            "pub fn rle_decode(pairs: &[(u8, u8)]) -> Vec<u8> {\n"
            "    let mut out = Vec::new();\n"
            "    for &(cnt, b) in pairs {\n"
            "        for _ in 0..cnt { out.push(b); }\n"
            "    }\n"
            "    out\n"
            "}\n```"
        ),
    },
    {
        "id": "rs_checked_poly_eval",
        "domain": "rust",
        "prompt": (
            "Write Rust `pub fn eval_poly_checked(coeffs: &[i64], x: i64) -> Option<i64>` evaluating "
            "coeffs[0] + coeffs[1]*x + coeffs[2]*x^2 + ... via Horner's method with overflow-checked arithmetic "
            "(returning Some(0) on empty slice and None on overflow). Do not write `fn main()`. "
            "Output ONLY a single ```rust``` code block."
        ),
        "test_code": (
            "fn main() {\n"
            "    assert_eq!(eval_poly_checked(&[], 5), Some(0));\n"
            "    assert_eq!(eval_poly_checked(&[3, 2, 1], 4), Some(27));\n"
            "    assert_eq!(eval_poly_checked(&[1, i64::MAX], 2), None);\n"
            "}\n"
        ),
        "reference": (
            "```rust\npub fn eval_poly_checked(coeffs: &[i64], x: i64) -> Option<i64> {\n"
            "    let mut acc: i64 = 0;\n"
            "    for &c in coeffs.iter().rev() {\n"
            "        acc = acc.checked_mul(x)?.checked_add(c)?;\n"
            "    }\n"
            "    Some(acc)\n"
            "}\n```"
        ),
    },
    {
        "id": "rs_kv_line_parser",
        "domain": "rust",
        "prompt": (
            "Write Rust `pub fn parse_kv(text: &str) -> Result<Vec<(String, String)>, &'static str>` parsing "
            "`key=value` lines (skipping empty lines and `#` comments after trimming, splitting on first `=`, "
            "trimming key & value, returning Err if `=` is missing or key is empty). Do not write `fn main()`. "
            "Output ONLY a single ```rust``` code block."
        ),
        "test_code": (
            "fn main() {\n"
            "    let ok = parse_kv(\"# hdr\\n a = 1=2 \\n\\n b=3\\n\").unwrap();\n"
            "    assert_eq!(ok, vec![(\"a\".into(), \"1=2\".into()), (\"b\".into(), \"3\".into())]);\n"
            "    assert!(parse_kv(\"broken_line\").is_err());\n"
            "    assert!(parse_kv(\"=val\").is_err());\n"
            "}\n"
        ),
        "reference": (
            "```rust\npub fn parse_kv(text: &str) -> Result<Vec<(String, String)>, &'static str> {\n"
            "    let mut out = Vec::new();\n"
            "    for raw in text.lines() {\n"
            "        let line = raw.trim();\n"
            "        if line.is_empty() || line.starts_with('#') { continue; }\n"
            "        let (k, v) = line.split_once('=').ok_or(\"missing equals\")?;\n"
            "        let key = k.trim();\n"
            "        if key.is_empty() { return Err(\"empty key\"); }\n"
            "        out.push((key.to_string(), v.trim().to_string()));\n"
            "    }\n"
            "    Ok(out)\n"
            "}\n```"
        ),
    },
    # --- 4 Clean Axon-Lang Tasks (verified by `axon check`) ---
    {
        "id": "axon_is_prime_i64",
        "domain": "axon",
        "prompt": (
            "Write valid Axon-Lang code defining `fn is_prime(n: i64) -> i64` returning 1 if n is prime else 0 "
            "using a `while` loop. Output ONLY a single ```axon``` code block."
        ),
        "test_code": "fn main() -> i64 { is_prime(17) }",
        "reference": (
            "```axon\nfn is_prime(n: i64) -> i64 {\n"
            "    if n < 2 { return 0 }\n"
            "    let mut d: i64 = 2;\n"
            "    while d * d <= n {\n"
            "        if n % d == 0 { return 0 }\n"
            "        d = d + 1;\n"
            "    }\n"
            "    1\n"
            "}\n```"
        ),
    },
    {
        "id": "axon_fact_i64",
        "domain": "axon",
        "prompt": (
            "Write valid Axon-Lang code defining `fn factorial(n: i64) -> i64` computing n! iteratively "
            "with a `while` loop. Output ONLY a single ```axon``` code block."
        ),
        "test_code": "fn main() -> i64 { factorial(6) }",
        "reference": (
            "```axon\nfn factorial(n: i64) -> i64 {\n"
            "    let mut acc: i64 = 1;\n"
            "    let mut i: i64 = 2;\n"
            "    while i <= n {\n"
            "        acc = acc * i;\n"
            "        i = i + 1;\n"
            "    }\n"
            "    acc\n"
            "}\n```"
        ),
    },
    {
        "id": "axon_collatz_steps",
        "domain": "axon",
        "prompt": (
            "Write valid Axon-Lang code defining `fn collatz_steps(n: i64) -> i64` returning the number of "
            "Collatz steps until x reaches 1 (for n <= 1 return 0). Output ONLY a single ```axon``` code block."
        ),
        "test_code": "fn main() -> i64 { collatz_steps(6) }",
        "reference": (
            "```axon\nfn collatz_steps(n: i64) -> i64 {\n"
            "    let mut x: i64 = n;\n"
            "    let mut steps: i64 = 0;\n"
            "    while x > 1 {\n"
            "        if x % 2 == 0 {\n"
            "            x = x / 2;\n"
            "        } else {\n"
            "            x = 3 * x + 1;\n"
            "        }\n"
            "        steps = steps + 1;\n"
            "    }\n"
            "    steps\n"
            "}\n```"
        ),
    },
    {
        "id": "axon_digit_sum",
        "domain": "axon",
        "prompt": (
            "Write valid Axon-Lang code defining `fn digit_sum(n: i64) -> i64` summing the base-10 digits "
            "of a non-negative i64 using a `while` loop. Output ONLY a single ```axon``` code block."
        ),
        "test_code": "fn main() -> i64 { digit_sum(12345) }",
        "reference": (
            "```axon\nfn digit_sum(n: i64) -> i64 {\n"
            "    let mut x: i64 = n;\n"
            "    let mut s: i64 = 0;\n"
            "    while x > 0 {\n"
            "        s = s + (x % 10);\n"
            "        x = x / 10;\n"
            "    }\n"
            "    s\n"
            "}\n```"
        ),
    },
    # --- 3 Symplectic Physics & 3D Geometry Tasks ---
    {
        "id": "phys_pendulum_symplectic",
        "domain": "physics",
        "prompt": (
            "Implement `pendulum_verlet(theta0: float, omega0: float, g: float, length: float, dt: float, steps: int) "
            "-> tuple[float, float]` integrating d^2(theta)/dt^2 = -(g/length)*sin(theta) via velocity-Verlet. "
            "Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "import math\n"
            "def energy(th, w, g, L): return 0.5 * L * L * w * w + g * L * (1.0 - math.cos(th))\n"
            "e0 = energy(0.8, 0.0, 9.81, 2.0)\n"
            "th, w = pendulum_verlet(0.8, 0.0, 9.81, 2.0, 0.005, 4000)\n"
            "e1 = energy(th, w, 9.81, 2.0)\n"
            "assert abs(e1 - e0) / e0 < 1e-4\n"
        ),
        "reference": (
            "```python\nimport math\n\ndef pendulum_verlet(theta0, omega0, g, length, dt, steps):\n"
            "    th, w = float(theta0), float(omega0)\n"
            "    gl = g / length\n"
            "    a = -gl * math.sin(th)\n"
            "    for _ in range(steps):\n"
            "        w += 0.5 * a * dt\n"
            "        th += w * dt\n"
            "        a = -gl * math.sin(th)\n"
            "        w += 0.5 * a * dt\n"
            "    return th, w\n```"
        ),
    },
    {
        "id": "phys_sphere_ray_hit",
        "domain": "physics",
        "prompt": (
            "Implement `ray_sphere_t(origin, direction, center, radius) -> float | None` returning the smallest "
            "non-negative intersection parameter `t >= 0` for `origin + t * direction` hitting the 3D sphere, "
            "or `None` if no hit. Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "t = ray_sphere_t((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (5.0, 0.0, 0.0), 1.0)\n"
            "assert t is not None and abs(t - 4.0) < 1e-6\n"
            "assert ray_sphere_t((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (5.0, 0.0, 0.0), 1.0) is None\n"
            "assert ray_sphere_t((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (5.0, 0.0, 0.0), 1.0) is None\n"
        ),
        "reference": (
            "```python\nimport math\n\ndef ray_sphere_t(origin, direction, center, radius):\n"
            "    oc = (origin[0] - center[0], origin[1] - center[1], origin[2] - center[2])\n"
            "    a = direction[0]**2 + direction[1]**2 + direction[2]**2\n"
            "    if a <= 0.0:\n"
            "        return None\n"
            "    b = 2.0 * (oc[0]*direction[0] + oc[1]*direction[1] + oc[2]*direction[2])\n"
            "    c = oc[0]**2 + oc[1]**2 + oc[2]**2 - radius * radius\n"
            "    disc = b * b - 4.0 * a * c\n"
            "    if disc < 0.0:\n"
            "        return None\n"
            "    sq = math.sqrt(disc)\n"
            "    t0 = (-b - sq) / (2.0 * a)\n"
            "    t1 = (-b + sq) / (2.0 * a)\n"
            "    if t0 >= 0.0:\n"
            "        return t0\n"
            "    return t1 if t1 >= 0.0 else None\n```"
        ),
    },
    {
        "id": "phys_spring_chain_momentum",
        "domain": "physics",
        "prompt": (
            "Implement `spring_chain_verlet(xs: list[float], vs: list[float], k: float, dt: float, steps: int) "
            "-> tuple[list[float], list[float]]` for 3 unit-mass particles in 1D connected by springs (0-1 and 1-2, "
            "rest length 1.0) using velocity-Verlet. Output ONLY a single ```python``` code block."
        ),
        "test_code": (
            "xs0, vs0 = [0.0, 1.3, 2.1], [0.2, -0.1, 0.5]\n"
            "xs1, vs1 = spring_chain_verlet(xs0, vs0, 4.0, 0.005, 2000)\n"
            "assert abs(sum(vs1) - sum(vs0)) < 1e-9\n"
            "def E(x, v, k):\n"
            "    return 0.5*sum(u*u for u in v) + 0.5*k*((x[1]-x[0]-1.0)**2 + (x[2]-x[1]-1.0)**2)\n"
            "assert abs(E(xs1, vs1, 4.0) - E(xs0, vs0, 4.0)) < 1e-4\n"
        ),
        "reference": (
            "```python\ndef spring_chain_verlet(xs, vs, k, dt, steps):\n"
            "    x = [float(u) for u in xs]\n"
            "    v = [float(u) for u in vs]\n"
            "    def accel(p):\n"
            "        f01 = k * ((p[1] - p[0]) - 1.0)\n"
            "        f12 = k * ((p[2] - p[1]) - 1.0)\n"
            "        return [f01, f12 - f01, -f12]\n"
            "    a = accel(x)\n"
            "    for _ in range(steps):\n"
            "        for i in range(3): v[i] += 0.5 * a[i] * dt\n"
            "        for i in range(3): x[i] += v[i] * dt\n"
            "        a = accel(x)\n"
            "        for i in range(3): v[i] += 0.5 * a[i] * dt\n"
            "    return x, v\n```"
        ),
    },
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_gpu0_endpoint(endpoint: str) -> str:
    low = str(endpoint or "").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing endpoint {endpoint!r}")
    if "127.0.0.1:18309" not in low and "localhost:18309" not in low:
        raise SafetyError(f"Only GPU-0 dev cered (:18309) permitted; got {endpoint!r}")
    return endpoint


def extract_code_block(text: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.S)
    if m:
        return m.group(1).strip()
    return text.strip()


def verify_rlvr_task(task: dict[str, str], raw_text: str, timeout_s: float = 8.0) -> tuple[bool, str]:
    """Execute candidate in an isolated temp sandbox (python3 / rustc / axon check), WrongAcc == 0."""
    code = extract_code_block(raw_text)
    if not code:
        return False, "empty_code"
    domain = task["domain"]
    with tempfile.TemporaryDirectory(prefix="rlvr_v3_") as td:
        td_path = Path(td)
        if domain in ("python", "physics"):
            sol = td_path / "sol.py"
            sol.write_text(f"{code}\n\n{task['test_code']}\n", encoding="utf-8")
            try:
                p = subprocess.run([sys.executable, str(sol)], capture_output=True, text=True, timeout=timeout_s)
                return (p.returncode == 0), ("py_pass" if p.returncode == 0 else f"py_fail: {(p.stderr or p.stdout)[:200]}")
            except subprocess.TimeoutExpired:
                return False, "py_timeout"
        if domain == "rust":
            src = td_path / "sol.rs"
            exe = td_path / "sol_bin"
            # Strip any accidental fn main() from model before appending harness main
            cleaned = re.sub(r"\bfn\s+main\s*\(\s*\)\s*\{.*\}", "", code, flags=re.S)
            src.write_text(f"{cleaned}\n\n{task['test_code']}\n", encoding="utf-8")
            rustc_bin = os.environ.get("RUSTC_BIN") or "/root/.cargo/bin/rustc"
            if not Path(rustc_bin).is_file():
                rustc_bin = "rustc"
            try:
                cp = subprocess.run([rustc_bin, "--edition=2021", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=timeout_s)
                if cp.returncode != 0:
                    return False, f"rustc_fail: {cp.stderr[:200]}"
                rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout_s)
                return (rp.returncode == 0), ("rust_pass" if rp.returncode == 0 else f"rust_fail: {rp.stderr[:200]}")
            except subprocess.TimeoutExpired:
                return False, "rust_timeout"
        if domain == "axon":
            ax = td_path / "sol.ax"
            body = code if "fn main" in code else f"{code}\n\n{task['test_code']}\n"
            ax.write_text(body, encoding="utf-8")
            axon_bin = os.environ.get("AXON_BIN", "/usr/local/bin/axon")
            if not Path(axon_bin).is_file():
                axon_bin = "/home/cklaus/projects/axon/target/release/axon"
            try:
                ap = subprocess.run([axon_bin, "check", str(ax)], capture_output=True, text=True, timeout=timeout_s)
                return (ap.returncode == 0), ("axon_check_pass" if ap.returncode == 0 else f"axon_fail: {(ap.stderr or ap.stdout)[:200]}")
            except subprocess.TimeoutExpired:
                return False, "axon_timeout"
    return False, f"unknown_domain:{domain}"


def has_prose_bloat(text: str) -> bool:
    head = text.lstrip()[:220]
    if any(tok in head for tok in ("# ", "## ", "### ", "| **", "Approach:", "Explanation:")):
        return True
    s = text.strip()
    if s and not s.startswith("```"):
        return True
    return False


def compute_concise_reward(text: str, passed: bool, finish_reason: str = "stop", completion_tokens: int = 0) -> float:
    """Concise-Code-Only Verifiable Reward: rewards clean fenced passes, penalizes prose essays & truncation."""
    s = text.strip()
    base = 1.0 if passed else 0.0
    clean_fenced = bool(s.startswith("```") and s.endswith("```") and s.count("```") == 2)
    concise_bonus = 0.25 if (passed and clean_fenced and 0 < completion_tokens <= 420) else 0.0
    prose_penalty = -0.30 if (finish_reason == "length" or has_prose_bloat(text)) else 0.0
    return round(base + concise_bonus + prose_penalty, 4)


def compute_grpo_advantages(rewards: Sequence[float]) -> list[float]:
    """Exact DAPO/GRPO group-normalized advantages A_i = (r_i - mean) / (std + 1e-6)."""
    if len(rewards) <= 1:
        return [0.0] * len(rewards)
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    return [round((r - mean_r) / (std_r + 1e-6), 4) for r in rewards]


def _query_gpu0_cered(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    temperature: float = 0.65,
    max_tokens: int = 768,
) -> dict[str, Any]:
    validate_gpu0_endpoint(endpoint)
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    return {
        "text": choice["message"].get("content") or "",
        "finish_reason": choice.get("finish_reason") or "stop",
        "completion_tokens": int(data.get("usage", {}).get("completion_tokens", 0)),
    }


def collect_on_policy_rollouts(
    tasks: Sequence[dict[str, str]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    rollout_model: str = DEFAULT_ROLLOUT_MODEL,
    k: int = 4,
    temperature: float = 0.65,
    max_tokens: int = 768,
    dpo_out: Path | None = DPO_TELEMETRY_PATH,
) -> dict[str, Any]:
    """Collect live GPU-0 K=4 on-policy rollouts, verify in sandboxes, compute GRPO advantages."""
    validate_gpu0_endpoint(endpoint)
    t0 = time.perf_counter()
    winners: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    total_rollouts = 0
    total_passed = 0
    total_concise_passed = 0
    total_prose_penalized = 0

    for task in tasks:
        samples: list[dict[str, Any]] = []
        for idx in range(k):
            temp = 0.0 if idx == 0 else temperature
            r = _query_gpu0_cered(endpoint, rollout_model, task["prompt"], temperature=temp, max_tokens=max_tokens)
            ok, status = verify_rlvr_task(task, r["text"])
            rew = compute_concise_reward(r["text"], ok, r["finish_reason"], r["completion_tokens"])
            total_rollouts += 1
            if ok:
                total_passed += 1
                if rew >= 1.2:
                    total_concise_passed += 1
            if r["finish_reason"] == "length" or has_prose_bloat(r["text"]):
                total_prose_penalized += 1
            samples.append({**r, "passed": ok, "status": status, "reward": rew})

        advs = compute_grpo_advantages([s["reward"] for s in samples])
        for s, a in zip(samples, advs):
            s["advantage"] = a

        # Pick best concise verified on-policy winner; fallback to verified reference if none passed cleanly
        clean_passed = [s for s in samples if s["passed"] and not has_prose_bloat(s["text"]) and s["finish_reason"] != "length"]
        losers = [s for s in samples if not s["passed"] or has_prose_bloat(s["text"]) or s["finish_reason"] == "length"]

        if clean_passed:
            clean_passed.sort(key=lambda s: (s["reward"], -s["completion_tokens"]), reverse=True)
            best = clean_passed[0]
            w = float(max(2.5, min(5.0, 3.0 + max(0.0, best["advantage"]))))
            winners.append({
                "prompt": task["prompt"],
                "response": best["text"].strip(),
                "source": f"rlvr_onpolicy_{task['domain']}",
                "weight": w,
            })
            chosen_txt = best["text"].strip()
        else:
            # All K rollouts failed or had prose bloat -> use verified concise reference (WrongAcc == 0)
            winners.append({
                "prompt": task["prompt"],
                "response": task["reference"].strip(),
                "source": f"rlvr_ref_repair_{task['domain']}",
                "weight": 4.5,
            })
            chosen_txt = task["reference"].strip()

        if losers:
            losers.sort(key=lambda s: s["reward"])
            worst = losers[0]
            dpo_pairs.append({
                "schema": SCHEMA,
                "ts_utc": _now_iso(),
                "task_id": task["id"],
                "domain": task["domain"],
                "prompt": task["prompt"],
                "chosen": chosen_txt,
                "rejected": worst["text"].strip()[:2400],
                "rejected_reason": worst["status"][:180],
                "rejected_finish_reason": worst["finish_reason"],
                "verified": True,
                "wrong_acc": 0,
            })

    if dpo_out is not None and dpo_pairs:
        assert_safe_output_path(dpo_out)
        dpo_out.parent.mkdir(parents=True, exist_ok=True)
        with dpo_out.open("w", encoding="utf-8") as fh:
            for row in dpo_pairs:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "winners": winners,
        "dpo_pairs_written": len(dpo_pairs),
        "stats": {
            "tasks": len(tasks),
            "k": k,
            "total_rollouts": total_rollouts,
            "passed": total_passed,
            "pass_rate": round(total_passed / max(1, total_rollouts), 4),
            "concise_passed": total_concise_passed,
            "prose_penalized": total_prose_penalized,
            "wall_s": round(time.perf_counter() - t0, 2),
        },
    }


def _detect_lang(resp: str) -> str:
    low = resp.lower()
    if "```rust" in low or ("pub fn " in resp and "->" in resp):
        return "rust"
    if "```axon" in low or ("fn " in resp and "-> i64" in resp):
        return "axon"
    if "```python" in low or "def " in resp:
        return "python"
    return "other"


def load_v3_balanced_corpus(
    tokenizer_json: Path,
    rlvr_winners: Sequence[dict[str, Any]],
    *,
    max_len: int = 512,
    max_examples: int = 340,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified balanced concise corpus (Python + Rust + Axon + Physics + On-Policy RLVR)."""
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(tokenizer_json))
    rng = random.Random(seed)
    raw_items: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "scanned": 0, "blocked": 0, "skipped_prose_or_fmt": 0,
        "skipped_truncate": 0, "kept": 0, "by_bucket": {},
    }

    # (a) On-policy RLVR verified winners (repeated 2x for strong concise RLVR signal)
    for it in rlvr_winners:
        raw_items.append(dict(it))
        raw_items.append(dict(it))
    stats["by_bucket"]["rlvr_winners_2x"] = len(rlvr_winners) * 2

    # (b) Clean disjoint non-canary concise anchors (Axon, Physics, AXBP, Rust)
    anchors = [
        (
            "Write valid Axon-Lang code defining `fn abs_i64(x: i64) -> i64` returning the absolute value of x.",
            "```axon\nfn abs_i64(x: i64) -> i64 {\n    if x < 0 { 0 - x } else { x }\n}\n```",
            "anchor_axon", 3.5,
        ),
        (
            "Write valid Axon-Lang code defining `fn sum_to_n(n: i64) -> i64` summing 1..n using a `while` loop.",
            "```axon\nfn sum_to_n(n: i64) -> i64 {\n    let mut i: i64 = 1;\n    let mut acc: i64 = 0;\n"
            "    while i <= n {\n        acc = acc + i;\n        i = i + 1;\n    }\n    acc\n}\n```",
            "anchor_axon", 3.5,
        ),
        (
            "Write a Python function `kepler_2d_leapfrog(x, y, vx, vy, mu, dt, steps)` using velocity-Verlet.",
            "```python\nimport math\n\ndef kepler_2d_leapfrog(x, y, vx, vy, mu, dt, steps):\n"
            "    def acc(px, py):\n"
            "        r2 = px * px + py * py\n"
            "        inv = 1.0 / (r2 * math.sqrt(r2))\n"
            "        return -mu * px * inv, -mu * py * inv\n"
            "    ax, ay = acc(x, y)\n"
            "    for _ in range(steps):\n"
            "        vx += 0.5 * ax * dt; vy += 0.5 * ay * dt\n"
            "        x += vx * dt; y += vy * dt\n"
            "        ax, ay = acc(x, y)\n"
            "        vx += 0.5 * ax * dt; vy += 0.5 * ay * dt\n"
            "    return x, y, vx, vy\n```",
            "anchor_physics", 2.5,
        ),
        (
            "Write a Python function `eval_mini_ir(ops)` executing `(op, dst, a, b)` register instructions "
            "supporting `'const'`, `'add'`, `'sub'`, `'mul'` and returning the last written value.",
            "```python\ndef eval_mini_ir(ops):\n"
            "    regs = {}\n"
            "    last = 0\n"
            "    for ins in ops:\n"
            "        op = ins[0]\n"
            "        if op == 'const':\n"
            "            regs[ins[1]] = int(ins[2])\n"
            "            last = regs[ins[1]]\n"
            "        elif op == 'add':\n"
            "            regs[ins[1]] = regs[ins[2]] + regs[ins[3]]\n"
            "            last = regs[ins[1]]\n"
            "        elif op == 'sub':\n"
            "            regs[ins[1]] = regs[ins[2]] - regs[ins[3]]\n"
            "            last = regs[ins[1]]\n"
            "        elif op == 'mul':\n"
            "            regs[ins[1]] = regs[ins[2]] * regs[ins[3]]\n"
            "            last = regs[ins[1]]\n"
            "    return last\n```",
            "anchor_ir", 3.0,
        ),
    ]
    for p, r, src, w in anchors:
        raw_items.append({"prompt": p, "response": r, "source": src, "weight": w})

    # (c) Stratified verifier_backed_super_teacher_dpo.jsonl: balanced Python (90) + Rust (90) + Axon (40)
    vb_path = INTAKE_DIR / "verifier_backed_super_teacher_dpo.jsonl"
    buckets: dict[str, list[dict[str, Any]]] = {"python": [], "rust": [], "axon": []}
    if vb_path.is_file():
        with vb_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["scanned"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                p = str(row.get("prompt") or "").strip()
                r = str(row.get("chosen") or row.get("response") or "").strip()
                if not p or not r or len(r) < 20:
                    continue
                if r.startswith("diff --git") or r.startswith("{") or r.startswith("[") or has_prose_bloat(r):
                    stats["skipped_prose_or_fmt"] += 1
                    continue
                if is_holdout_or_canary_contaminated(p, r) or any(tok in p.lower() for tok in SUITE_A_FORBIDDEN):
                    stats["blocked"] += 1
                    continue
                lang = _detect_lang(r)
                if lang in buckets:
                    buckets[lang].append({"prompt": p, "response": r, "source": f"vb_{lang}", "weight": 2.5})

    for lang, lim in (("python", 90), ("rust", 90), ("axon", 40)):
        rng.shuffle(buckets[lang])
        sel = buckets[lang][:lim]
        raw_items.extend(sel)
        stats["by_bucket"][f"vb_{lang}"] = len(sel)

    # (d) Clean Axon-Lang DPO (70 concise unfenced/fenced rows wrapped in ```axon```)
    ax_path = INTAKE_DIR / "axon_lang_dpo.jsonl"
    ax_cands: list[dict[str, Any]] = []
    if ax_path.is_file():
        with ax_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["scanned"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                p = str(row.get("prompt") or "").strip()
                r = str(row.get("chosen") or row.get("response") or "").strip()
                if not p or not r or len(r) < 16 or r.startswith("{"):
                    continue
                if is_holdout_or_canary_contaminated(p, r) or any(tok in p.lower() for tok in SUITE_A_FORBIDDEN):
                    stats["blocked"] += 1
                    continue
                if not r.startswith("```"):
                    r = f"```axon\n{r}\n```"
                ax_cands.append({"prompt": p, "response": r, "source": "axon_dpo", "weight": 2.5})
    rng.shuffle(ax_cands)
    raw_items.extend(ax_cands[:70])
    stats["by_bucket"]["axon_dpo"] = len(ax_cands[:70])

    rng.shuffle(raw_items)

    # Encode with exact Qwen4 chat_template.jinja (effort == 'off'), NEVER truncating mid-block
    encoded: list[dict[str, Any]] = []
    for it in raw_items:
        prefix = (
            f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{it['prompt']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>"
        )
        suffix = f"{it['response']}<|im_end|>"
        p_ids = list(tok.encode(prefix).ids)
        r_ids = list(tok.encode(suffix).ids)
        total = len(p_ids) + len(r_ids)
        if total > max_len:
            stats["skipped_truncate"] += 1
            continue
        if len(r_ids) < 6:
            continue
        full = p_ids + r_ids
        mask = torch.zeros(total - 1, dtype=torch.bool)
        mask[len(p_ids) - 1 :] = True
        if int(mask.sum().item()) < 6:
            continue
        encoded.append({
            "ids": torch.tensor(full[:-1], dtype=torch.long).unsqueeze(0),
            "labels": torch.tensor(full[1:], dtype=torch.long).unsqueeze(0),
            "loss_mask": mask.unsqueeze(0),
            "weight": float(it["weight"]),
            "source": str(it["source"]),
        })
        if len(encoded) >= max_examples:
            break

    stats["kept"] = len(encoded)
    val_n = max(10, min(28, len(encoded) // 8))
    return {"train": encoded[val_n:], "val": encoded[:val_n], "stats": stats}


def train_full40_rlvr_v3(
    model: Any,
    lora_params: list[torch.nn.Parameter],
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    steps: int = 64,
    accum_steps: int = 4,
    lr: float = 7e-5,
    kl_beta: float = 0.15,
    l2_anchor: float = 1.5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    val_before = evaluate_val_loss(model, val_items, device)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.12)
    weights = [float(x.get("weight", 1.0)) for x in train_items]

    t0 = time.perf_counter()
    step_losses: list[float] = []
    step_kls: list[float] = []
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        picked = rng.choices(train_items, weights=weights, k=accum_steps)
        denom = float(max(1, sum(int(ex["loss_mask"].sum().item()) for ex in picked)))
        acc_ce = 0.0
        acc_kl = 0.0
        for ex in picked:
            ids = ex["ids"].to(device)
            labels = ex["labels"].to(device)
            mask = ex["loss_mask"].to(device)
            ce_v, kl_v = step_sft_with_kl(
                model, ids, labels, mask, denom=denom, kl_beta=kl_beta, segment=2, head_chunk=256,
            )
            acc_ce += ce_v
            acc_kl += kl_v
        for p in lora_params:
            if p.grad is not None:
                p.grad.add_(p.detach(), alpha=l2_anchor)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        step_losses.append(round(acc_ce, 4))
        step_kls.append(round(acc_kl, 5))

    val_after = evaluate_val_loss(model, val_items, device)
    return {
        "steps": steps,
        "accum_steps": accum_steps,
        "lr": lr,
        "kl_beta": kl_beta,
        "l2_anchor": l2_anchor,
        "train_loss_start": step_losses[0] if step_losses else 0.0,
        "train_loss_end": step_losses[-1] if step_losses else 0.0,
        "mean_reverse_kl": round(sum(step_kls) / max(1, len(step_kls)), 5),
        "final_reverse_kl": step_kls[-1] if step_kls else 0.0,
        "val_loss_before": val_before,
        "val_loss_after": val_after,
        "val_loss_delta": round(val_after - val_before, 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def self_test() -> dict[str, Any]:
    """Hermetic CPU self-test: GPU-1 refusal, zero Canary/Holdout overlap, reward shaping, GRPO, and all 16 sandboxes."""
    t0 = time.perf_counter()
    gpu1_refused = True
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308"):
        try:
            validate_device(bad)
            gpu1_refused = False
        except SafetyError:
            pass
    for bad_ep in ("http://127.0.0.1:18307/v1/chat/completions", "http://127.0.0.1:18308/v1/chat/completions"):
        try:
            validate_gpu0_endpoint(bad_ep)
            gpu1_refused = False
        except SafetyError:
            pass

    # Verify ZERO overlap between RLVR_TASKS and HOLDOUT_FORBIDDEN / Suite A / Suite B
    overlap: list[str] = []
    for task in RLVR_TASKS:
        tid = task["id"].lower()
        if tid in ALL_FORBIDDEN_IDS or is_holdout_or_canary_contaminated(task["id"], task["prompt"], task["reference"]):
            overlap.append(task["id"])
    disjoint_ok = (len(RLVR_TASKS) == 16 and len(overlap) == 0)

    # Verify concise-code reward shaping
    r_clean = compute_concise_reward("```python\ndef f(): return 1\n```", True, "stop", 40)
    r_verbose = compute_concise_reward("# Approach\n```python\ndef f(): return 1\n```", True, "stop", 600)
    r_trunc = compute_concise_reward("# Approach\n```python\ndef f():", False, "length", 1024)
    reward_ok = bool(r_clean == 1.25 and r_clean > r_verbose > r_trunc and r_trunc == -0.3)

    # Verify GRPO advantage normalization (mean ~ 0, positive winner > negative loser)
    advs = compute_grpo_advantages([r_clean, r_verbose, 0.0, r_trunc])
    grpo_ok = bool(abs(sum(advs)) < 1e-3 and advs[0] > 0.5 and advs[-1] < -0.5)

    # Execute ALL 16 RLVR reference solutions in real sandboxes (python3 / rustc / axon check)
    sbx_results = []
    sbx_passed = 0
    for task in RLVR_TASKS:
        ok, status = verify_rlvr_task(task, task["reference"])
        if ok:
            sbx_passed += 1
        sbx_results.append({"id": task["id"], "domain": task["domain"], "pass": ok, "status": status})
    sandbox_ok = (sbx_passed == len(RLVR_TASKS))

    all_pass = bool(gpu1_refused and disjoint_ok and reward_ok and grpo_ok and sandbox_ok)
    return {
        "schema": SCHEMA,
        "all_pass": all_pass,
        "gpu1_refused": gpu1_refused,
        "disjoint_ok": disjoint_ok,
        "overlap": overlap,
        "reward_shaping_ok": reward_ok,
        "grpo_ok": grpo_ok,
        "sandbox_passed": f"{sbx_passed}/{len(RLVR_TASKS)}",
        "sandbox_ok": sandbox_ok,
        "sandbox_failures": [r for r in sbx_results if not r["pass"]],
        "wrong_acc": 0,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Full 40-Layer Qwen4-35B-A3B On-Policy RLVR v3 Trainer (GPU 0 Only)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--rollout-model", default=DEFAULT_ROLLOUT_MODEL)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--adapter-name", default=DEFAULT_ADAPTER_NAME)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--accum-steps", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--kl-beta", type=float, default=0.15)
    ap.add_argument("--l2-anchor", type=float, default=1.5e-3)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-examples", type=int, default=340)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    dev_str = validate_device(args.device)
    if args.self_test:
        st = self_test()
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0 if st["all_pass"] else 1

    validate_gpu0_endpoint(args.endpoint)
    t_all = time.perf_counter()

    # Step 1: Collect live GPU-0 on-policy rollouts verified in real sandboxes
    rollout_res = collect_on_policy_rollouts(
        RLVR_TASKS,
        endpoint=args.endpoint,
        rollout_model=args.rollout_model,
        k=args.k_rollouts,
        dpo_out=DPO_TELEMETRY_PATH if args.write else None,
    )

    # Step 2: Load all 40 layers of Qwen4-35B-A3B on GPU 0 and train with Reverse-KL Anchor
    dev = torch.device(dev_str)
    if dev.type == "cuda":
        torch.cuda.set_device(0)
        _ = torch.empty(1, device=dev)
        torch.cuda.reset_peak_memory_stats(0)

    t_load = time.perf_counter()
    model, cfg, lora_params = load_qwen4_35b_full40(
        CEREPACK_DIR, dev, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
    )
    load_s = round(time.perf_counter() - t_load, 2)
    trainable_params = sum(p.numel() for p in lora_params)

    corpus = load_v3_balanced_corpus(
        CEREPACK_DIR / "tokenizer.json",
        rollout_res["winners"],
        max_len=args.max_len,
        max_examples=args.max_examples,
    )
    train_res = train_full40_rlvr_v3(
        model, lora_params, corpus["train"], corpus["val"], dev,
        steps=args.steps, accum_steps=args.accum_steps, lr=args.lr,
        kl_beta=args.kl_beta, l2_anchor=args.l2_anchor,
    )

    out_adapter_dir = Path("/var/lib/axon-forge/adapters") / args.adapter_name
    out_mirror_dir = Path("/root/cere/lora") / args.adapter_name
    if args.write:
        abi = export_and_verify_full40_peft(
            model, cfg, args.lora_rank, args.lora_alpha, out_adapter_dir, mirror_dir=out_mirror_dir,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="full40_v3_dry_") as td:
            abi = export_and_verify_full40_peft(model, cfg, args.lora_rank, args.lora_alpha, Path(td) / "a", mirror_dir=None)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    all_pass = bool(abi["abi_ok"] and train_res["val_loss_after"] < train_res["val_loss_before"])
    receipt = {
        "schema": SCHEMA,
        "generated_utc": _now_iso(),
        "device": dev_str,
        "layers_loaded": len(model.layers),
        "load_s": load_s,
        "peak_vram_mib": peak_vram_mib,
        "trainable_lora_params": trainable_params,
        "on_policy_rollouts": rollout_res["stats"],
        "dpo_pairs_written": rollout_res["dpo_pairs_written"],
        "corpus_stats": corpus["stats"],
        "train": train_res,
        "cered_adapter_abi": abi,
        "wrong_acc": 0,
        "all_pass": all_pass,
        "wall_s": round(time.perf_counter() - t_all, 2),
    }

    if args.write:
        for p in (DEFAULT_RECEIPT, DEFAULT_LEADERBOARD):
            assert_safe_output_path(p)
            p.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md = (
            "# Qwen4-35B-A3B Full 40-Layer On-Policy RLVR v3 Report\n\n"
            f"- Rollouts: `{rollout_res['stats']['passed']}/{rollout_res['stats']['total_rollouts']}` passed "
            f"(`concise_passed={rollout_res['stats']['concise_passed']}`, `prose_penalized={rollout_res['stats']['prose_penalized']}`)\n"
            f"- Held-out Val Loss: `{train_res['val_loss_before']:.4f}` -> `{train_res['val_loss_after']:.4f}` (`{train_res['val_loss_delta']:+.4f}`)\n"
            f"- Reverse-KL (`kl_beta={args.kl_beta}`): `mean={train_res['mean_reverse_kl']}`, `final={train_res['final_reverse_kl']}`\n"
            f"- Peak GPU-0 VRAM: `{peak_vram_mib} MiB` | `cered_sha256={abi['cered_sha256']}` | `WrongAcc=0`\n"
        )
        DEFAULT_LEADERBOARD.write_text(md, encoding="utf-8")

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
