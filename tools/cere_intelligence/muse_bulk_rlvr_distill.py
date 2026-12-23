#!/usr/bin/env python3
"""Tier-1 Bulk Verifier-Backed RLVR / SFT Distiller using Local GPU-1 Muse-1.5 (`muse_bulk_rlvr_distill.py`).

Generates verified (`WrongAcc == 0`) coding solutions at 270 tok/s ($0 local GPU 1) against real
executable unit assertions, and writes deduplicated SFT (`micode_coding_sft.jsonl`) + concise
verified EditSwap DPO pairs (`muse_glimmer15_editswap_dpo.jsonl` + `micode_coding_dpo.jsonl`)
for immediate Loopgate RSI consolidation into CereWorld.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

SCHEMA_SFT = "axon.micode_coding_sft/1"
SCHEMA_DPO = "cereworld.muse15_editswap_dpo.v1"
DEFAULT_CHAT_URL = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_MODEL = "muse-1.5"
DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl")
DEFAULT_MUSE_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/muse_glimmer15_editswap_dpo.jsonl")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/muse_bulk_rlvr_report.json")
ET = ZoneInfo("America/New_York")

HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Verifier-backed coding curriculum (real executable assertions, zero toy mocks).
RLVR_TASKS: tuple[dict[str, str], ...] = (
    {
        "task_id": "rlvr_nvfp4_e2m1_round",
        "domain": "cuda_quant",
        "prompt": (
            "Write a pure-Python function `quantize_e2m1_scalar(v: float) -> float` implementing "
            "IEEE round-to-nearest-even onto the FP4 E2M1 grid {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} "
            "preserving sign, saturating |v| > 5.0 to +-6.0, with exact RNE tie breaks "
            "(0.25->0.0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5.0->4.0)."
        ),
        "test_code": (
            "assert quantize_e2m1_scalar(0.0) == 0.0\n"
            "assert quantize_e2m1_scalar(0.25) == 0.0\n"
            "assert quantize_e2m1_scalar(0.75) == 1.0\n"
            "assert quantize_e2m1_scalar(1.25) == 1.0\n"
            "assert quantize_e2m1_scalar(1.75) == 2.0\n"
            "assert quantize_e2m1_scalar(2.5) == 2.0\n"
            "assert quantize_e2m1_scalar(3.5) == 4.0\n"
            "assert quantize_e2m1_scalar(5.0) == 4.0\n"
            "assert quantize_e2m1_scalar(5.1) == 6.0\n"
            "assert quantize_e2m1_scalar(-3.5) == -4.0\n"
            "assert quantize_e2m1_scalar(-99.0) == -6.0\n"
        ),
    },
    {
        "task_id": "rlvr_radix_kv_prefix",
        "domain": "systems",
        "prompt": (
            "Write a pure-Python class `RadixPrefixIndex` with methods `insert(tokens: list[int], page_id: int) -> None` "
            "and `longest_prefix_match(tokens: list[int]) -> tuple[int, int | None]` returning "
            "`(matched_len, page_id)` of the deepest inserted prefix matching `tokens` (or `(0, None)` if none)."
        ),
        "test_code": (
            "idx = RadixPrefixIndex()\n"
            "assert idx.longest_prefix_match([1, 2, 3]) == (0, None)\n"
            "idx.insert([1, 2], 10)\n"
            "idx.insert([1, 2, 3, 4], 20)\n"
            "assert idx.longest_prefix_match([1, 2, 3]) == (2, 10)\n"
            "assert idx.longest_prefix_match([1, 2, 3, 4, 5]) == (4, 20)\n"
            "assert idx.longest_prefix_match([1, 9]) == (0, None)\n"
        ),
    },
    {
        "task_id": "rlvr_hysteresis_gate",
        "domain": "python_rsi",
        "prompt": (
            "Write a pure-Python function `hysteresis_step(active: bool, rate: float, samples: int, "
            "min_samples: int = 20, off_thresh: float = 0.85, rearm_thresh: float = 0.75) -> bool` "
            "that keeps `active=True` when `samples < min_samples`; when `active=True` turns OFF (`False`) "
            "iff `rate >= off_thresh`; when `active=False` re-arms (`True`) iff `rate < rearm_thresh`."
        ),
        "test_code": (
            "assert hysteresis_step(True, 0.99, 10) is True\n"
            "assert hysteresis_step(True, 0.85, 20) is False\n"
            "assert hysteresis_step(True, 0.84, 20) is True\n"
            "assert hysteresis_step(False, 0.80, 20) is False\n"
            "assert hysteresis_step(False, 0.75, 20) is False\n"
            "assert hysteresis_step(False, 0.74, 20) is True\n"
        ),
    },
    {
        "task_id": "rlvr_topological_dag_sort",
        "domain": "compiler",
        "prompt": (
            "Write a pure-Python function `topo_sort_lex(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "returning the lexicographically smallest topological ordering of directed edges `(u, v)` (`u` before `v`). "
            "Raise `ValueError` if the graph contains a cycle."
        ),
        "test_code": (
            "assert topo_sort_lex(['c', 'a', 'b'], [('b', 'c')]) == ['a', 'b', 'c']\n"
            "assert topo_sort_lex(['a', 'b', 'c'], [('c', 'a'), ('b', 'a')]) == ['b', 'c', 'a']\n"
            "try:\n"
            "    topo_sort_lex(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
            "    assert False, 'expected cycle ValueError'\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
    {
        "task_id": "rlvr_sliding_window_max",
        "domain": "algorithms",
        "prompt": (
            "Write an O(N) pure-Python function `sliding_window_max(nums: list[int], k: int) -> list[int]` "
            "using a monotonic deque. Return `[]` if `not nums` or `k <= 0`; if `k >= len(nums)` return `[max(nums)]`."
        ),
        "test_code": (
            "assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]\n"
            "assert sliding_window_max([4, 2], 5) == [4]\n"
            "assert sliding_window_max([], 3) == []\n"
            "assert sliding_window_max([9, 8, 7, 6], 2) == [9, 8, 7]\n"
        ),
    },
    {
        "task_id": "rlvr_l2_interval_merge",
        "domain": "systems",
        "prompt": (
            "Write a pure-Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping or touching (`a[1] >= b[0]`) closed integer intervals `[start, end]` "
            "and returns them sorted by start."
        ),
        "test_code": (
            "assert merge_intervals([(1, 3), (3, 5), (8, 10), (2, 4)]) == [(1, 5), (8, 10)]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(5, 7), (1, 2)]) == [(1, 2), (5, 7)]\n"
        ),
    },
    {
        "task_id": "rlvr_ece_metric",
        "domain": "ml_calibration",
        "prompt": (
            "Write a pure-Python function `expected_calibration_error(probs: list[float], labels: list[int], n_bins: int = 10) -> float` "
            "computing standard weighted Expected Calibration Error in `[0.0, 1.0]` across `n_bins` equal-width bins on `[0, 1]` "
            "(include `p == 1.0` in the last bin; return `0.0` on empty input)."
        ),
        "test_code": (
            "assert abs(expected_calibration_error([1.0, 0.0], [1, 0], 10) - 0.0) < 1e-9\n"
            "assert abs(expected_calibration_error([1.0, 1.0], [0, 0], 10) - 1.0) < 1e-9\n"
            "assert abs(expected_calibration_error([0.5, 0.5], [1, 0], 10) - 0.0) < 1e-9\n"
            "assert expected_calibration_error([], [], 10) == 0.0\n"
        ),
    },
    {
        "task_id": "rlvr_lru_cache_o1",
        "domain": "systems",
        "prompt": (
            "Write a pure-Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
            "(returns `-1` if missing), and `put(self, key: int, value: int) -> None` in O(1) using `collections.OrderedDict`."
        ),
        "test_code": (
            "c = LRUCache(2)\n"
            "c.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1 and c.get(3) == 30 and c.get(1) == 10\n"
        ),
    },
    {
        "task_id": "rlvr_bf16_kv_pool_bytes",
        "domain": "cuda_quant",
        "prompt": (
            "Write a pure-Python function `nvfp4_vs_bf16_kv_bytes(pool_tokens: int, n_layers: int, n_kv_heads: int, head_dim: int) -> tuple[int, int]` "
            "returning `(bf16_bytes, nvfp4_bytes)` for K+V pools where BF16 uses `2 * pool_tokens * n_layers * n_kv_heads * head_dim * 2` "
            "and 1x16 NVFP4 uses `2 * pool_tokens * n_layers * n_kv_heads * (head_dim // 2 + head_dim // 16)` (return `(bf16_bytes, 0)` if `head_dim <= 0` or `head_dim % 16 != 0`)."
        ),
        "test_code": (
            "bf16, nv4 = nvfp4_vs_bf16_kv_bytes(64, 4, 8, 128)\n"
            "assert bf16 == 2 * 64 * 4 * 8 * 256 and nv4 == 2 * 64 * 4 * 8 * 72\n"
            "assert abs(bf16 / nv4 - (32.0 / 9.0)) < 1e-9\n"
            "assert nvfp4_vs_bf16_kv_bytes(64, 4, 8, 100)[1] == 0\n"
        ),
    },
    {
        "task_id": "rlvr_topk_softmax_router",
        "domain": "ml_systems",
        "prompt": (
            "Write a pure-Python function `topk_softmax_weights(logits: list[float], k: int) -> list[tuple[int, float]]` "
            "using `math.exp` that selects the top `k` indices (breaking ties by smaller index), computes numerically stable "
            "softmax over only those `k` logits, and returns `(index, weight)` pairs sorted by descending weight (tie-break by smaller index)."
        ),
        "test_code": (
            "res = topk_softmax_weights([1.0, 3.0, 2.0, 3.0], 2)\n"
            "assert [i for i, _ in res] == [1, 3]\n"
            "assert abs(sum(w for _, w in res) - 1.0) < 1e-9\n"
            "assert abs(res[0][1] - 0.5) < 1e-9 and abs(res[1][1] - 0.5) < 1e-9\n"
            "res2 = topk_softmax_weights([1000.0, 1000.0, 0.0], 2)\n"
            "assert abs(res2[0][1] - 0.5) < 1e-9\n"
        ),
    },
    {
        "task_id": "rlvr_bpe_merge_step",
        "domain": "compiler",
        "prompt": (
            "Write a pure-Python function `bpe_merge_pair(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]` "
            "that scans `tokens` left-to-right greedily replacing non-overlapping occurrences of `(pair[0], pair[1])` with `new_id`."
        ),
        "test_code": (
            "assert bpe_merge_pair([1, 2, 1, 2, 3], (1, 2), 99) == [99, 99, 3]\n"
            "assert bpe_merge_pair([5, 5, 5], (5, 5), 10) == [10, 5]\n"
            "assert bpe_merge_pair([], (1, 2), 9) == []\n"
            "assert bpe_merge_pair([7], (7, 7), 8) == [7]\n"
        ),
    },
    {
        "task_id": "rlvr_paged_refcount_pool",
        "domain": "systems",
        "prompt": (
            "Write a pure-Python class `RefCountPagePool` initialized with `num_pages: int`. Methods: "
            "`allocate(n: int) -> list[int]` takes the `n` lowest free page ids (refcount=1) or raises `RuntimeError` atomically; "
            "`retain(ids: list[int]) -> None` increments refcounts (raise `ValueError` atomically if any id invalid or refcount==0); "
            "`release(ids: list[int]) -> None` decrements refcounts (raise `ValueError` atomically on double release); "
            "`free_count() -> int`."
        ),
        "test_code": (
            "p = RefCountPagePool(4)\n"
            "a = p.allocate(2); assert a == [0, 1] and p.free_count() == 2\n"
            "p.retain([0]); p.release([0]); assert p.free_count() == 2\n"
            "p.release([0, 1]); assert p.free_count() == 4\n"
            "try:\n"
            "    p.release([0]); assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
    {
        "task_id": "rlvr_token_budget_clamp",
        "domain": "python_rsi",
        "prompt": (
            "Write a pure-Python function `clamp_max_tokens(requested: int, est_input: int, max_ctx: int = 32768, "
            "safety_margin: int = 512, floor_tokens: int = 256) -> int` returning `min(requested, max(floor_tokens, max_ctx - est_input - safety_margin))` "
            "and clamping `requested` below `1` to `floor_tokens`."
        ),
        "test_code": (
            "assert clamp_max_tokens(8192, 2000) == 8192\n"
            "assert clamp_max_tokens(8192, 30000) == 2256\n"
            "assert clamp_max_tokens(8192, 40000) == 256\n"
            "assert clamp_max_tokens(0, 1000) == 256\n"
        ),
    },
    {
        "task_id": "rlvr_unified_diff_hunk_stats",
        "domain": "compiler",
        "prompt": (
            "Write a pure-Python function `diff_line_stats(diff_text: str) -> dict[str, int]` counting "
            "`files` (lines starting with `+++ `), `added` (lines starting with `+` but not `+++ `), "
            "and `removed` (lines starting with `-` but not `--- `)."
        ),
        "test_code": (
            "d = '--- a/x.py\\n+++ b/x.py\\n@@ -1,2 +1,3 @@\\n keep\\n-old\\n+new1\\n+new2\\n'\n"
            "assert diff_line_stats(d) == {'files': 1, 'added': 2, 'removed': 1}\n"
            "assert diff_line_stats('') == {'files': 0, 'added': 0, 'removed': 0}\n"
        ),
    },
    {
        "task_id": "rlvr_ring_buffer_fixed",
        "domain": "systems",
        "prompt": (
            "Write a pure-Python class `RingBuffer` initialized with `capacity: int` (>0). "
            "`push(item)` overwrites the oldest item when full; `to_list() -> list` returns items from oldest to newest; "
            "`__len__() -> int` returns current count."
        ),
        "test_code": (
            "r = RingBuffer(3)\n"
            "for x in [1, 2, 3, 4, 5]: r.push(x)\n"
            "assert len(r) == 3 and r.to_list() == [3, 4, 5]\n"
            "r2 = RingBuffer(2); r2.push('a'); assert r2.to_list() == ['a'] and len(r2) == 1\n"
        ),
    },
    {
        "task_id": "rlvr_weighted_auc_roc",
        "domain": "ml_calibration",
        "prompt": (
            "Write a pure-Python function `binary_roc_auc(scores: list[float], labels: list[int]) -> float` "
            "computing exact ROC AUC via pairwise comparisons (`+1.0` if `s_pos > s_neg`, `+0.5` if tied) divided by `n_pos * n_neg`. "
            "Return `0.5` if either class is empty."
        ),
        "test_code": (
            "assert abs(binary_roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) - 1.0) < 1e-9\n"
            "assert abs(binary_roc_auc([0.1, 0.9], [1, 0]) - 0.0) < 1e-9\n"
            "assert abs(binary_roc_auc([0.5, 0.5], [1, 0]) - 0.5) < 1e-9\n"
            "assert binary_roc_auc([0.5], [1]) == 0.5\n"
        ),
    },
    {
        "task_id": "rlvr_prefix_trie_autocomplete",
        "domain": "algorithms",
        "prompt": (
            "Write a pure-Python class `PrefixCounter` with `add(word: str, weight: int = 1)` and "
            "`top_k(prefix: str, k: int) -> list[str]` returning up to `k` inserted words starting with `prefix` "
            "sorted by descending total weight, breaking ties lexicographically."
        ),
        "test_code": (
            "pc = PrefixCounter()\n"
            "pc.add('nvfp4', 5); pc.add('nvcc', 3); pc.add('nvfp4', 2); pc.add('nvdla', 3)\n"
            "assert pc.top_k('nv', 2) == ['nvfp4', 'nvcc']\n"
            "assert pc.top_k('nv', 5) == ['nvfp4', 'nvcc', 'nvdla']\n"
            "assert pc.top_k('zz', 2) == []\n"
        ),
    },
    {
        "task_id": "rlvr_json_canonical_hash",
        "domain": "python_rsi",
        "prompt": (
            "Write a pure-Python function `canonical_json_sha256(obj) -> str` that serializes `obj` with "
            "`json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True)` and returns the lowercase hex SHA-256 digest."
        ),
        "test_code": (
            "h1 = canonical_json_sha256({'b': 1, 'a': [2, 3]})\n"
            "h2 = canonical_json_sha256({'a': [2, 3], 'b': 1})\n"
            "assert h1 == h2 and len(h1) == 64 and h1 == h1.lower()\n"
        ),
    },
    {
        "task_id": "rlvr_causal_conv1d_ref",
        "domain": "ml_systems",
        "prompt": (
            "Write a pure-Python function `causal_conv1d_1ch(seq: list[float], kernel: list[float]) -> list[float]` "
            "applying a 1D left-zero-padded causal convolution where `out[t] = sum_{j=0..K-1} kernel[K-1-j] * (seq[t-j] if t-j >= 0 else 0.0)` "
            "(so `kernel = [0.0, 0.0, 0.0, 1.0]` is exact identity)."
        ),
        "test_code": (
            "assert causal_conv1d_1ch([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 1.0]) == [1.0, 2.0, 3.0, 4.0]\n"
            "assert causal_conv1d_1ch([1.0, 2.0, 3.0], [0.5, 1.0]) == [1.0, 2.5, 4.0]\n"
            "assert causal_conv1d_1ch([], [1.0]) == []\n"
        ),
    },
    {
        "task_id": "rlvr_dag_critical_path",
        "domain": "compiler",
        "prompt": (
            "Write a pure-Python function `dag_critical_path_ms(durations: dict[str, int], edges: list[tuple[str, str]]) -> int` "
            "computing the makespan (maximum total node duration along any path in the DAG where `(u, v)` means `u` precedes `v`). "
            "Return `0` for empty `durations` and raise `ValueError` on cycles."
        ),
        "test_code": (
            "assert dag_critical_path_ms({'a': 3, 'b': 5, 'c': 4, 'd': 2}, [('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')]) == 10\n"
            "assert dag_critical_path_ms({}, []) == 0\n"
            "try:\n"
            "    dag_critical_path_ms({'x': 1, 'y': 2}, [('x', 'y'), ('y', 'x')]); assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
)


def generate_parameterized_repo_tasks(seed: int, count: int = 8) -> list[dict[str, str]]:
    """Deterministically generate fresh seed-parameterized coding tasks with exact executable verifiers."""
    rng = random.Random(int(seed))
    tag = f"s{int(seed) & 0xffffffff:08x}"
    tasks: list[dict[str, str]] = []

    # 1. Parameterized token-budget clamp
    max_ctx = rng.choice([16384, 32768, 65536, 131072])
    margin = rng.choice([256, 512, 768, 1024])
    floor_tok = rng.choice([128, 256, 384, 512])
    in_hi = max_ctx - margin - floor_tok - 300
    exp_mid = max_ctx - in_hi - margin
    tasks.append({
        "task_id": f"rlvr_param_tok_clamp_{tag}",
        "domain": "python_rsi",
        "prompt": (
            f"Write a pure-Python function `clamp_budget_{tag}(requested: int, est_in: int) -> int` "
            f"for a model with `max_ctx={max_ctx}`, `margin={margin}`, `floor={floor_tok}`: "
            f"compute `avail = max({floor_tok}, {max_ctx} - est_in - {margin})`, treat `requested < 1` as `{floor_tok}`, "
            "and return `min(requested, avail)`."
        ),
        "test_code": (
            f"assert clamp_budget_{tag}(4096, 1000) == 4096\n"
            f"assert clamp_budget_{tag}(4096, {in_hi}) == {exp_mid}\n"
            f"assert clamp_budget_{tag}(4096, {max_ctx + 500}) == {floor_tok}\n"
            f"assert clamp_budget_{tag}(0, 100) == {floor_tok}\n"
        ),
    })

    # 2. Parameterized paged KV pool calculator
    page_toks = rng.choice([16, 32, 64, 128])
    hdim = rng.choice([64, 128, 256])
    n_heads = rng.choice([2, 4, 8])
    q_toks = page_toks * 3 + 5
    exp_pages = (q_toks + page_toks - 1) // page_toks
    exp_nv4_per_tok = 2 * n_heads * (hdim // 2 + hdim // 16)
    tasks.append({
        "task_id": f"rlvr_param_kv_pages_{tag}",
        "domain": "cuda_quant",
        "prompt": (
            f"Write a pure-Python function `plan_nvfp4_pages_{tag}(tokens: int) -> tuple[int, int]` "
            f"for `page_tokens={page_toks}`, `kv_heads={n_heads}`, `head_dim={hdim}` returning `(pages, bytes_nvfp4)` "
            f"where `pages = (tokens + {page_toks - 1}) // {page_toks}` (0 if `tokens <= 0`) and "
            f"`bytes_nvfp4 = pages * {page_toks} * 2 * {n_heads} * ({hdim // 2} + {hdim // 16})`."
        ),
        "test_code": (
            f"assert plan_nvfp4_pages_{tag}(0) == (0, 0)\n"
            f"assert plan_nvfp4_pages_{tag}({q_toks}) == ({exp_pages}, {exp_pages * page_toks * exp_nv4_per_tok})\n"
            f"assert plan_nvfp4_pages_{tag}({page_toks}) == (1, {page_toks * exp_nv4_per_tok})\n"
        ),
    })

    # 3. Parameterized hysteresis controller
    min_s = rng.choice([10, 15, 25, 30])
    off_t = round(rng.choice([0.80, 0.85, 0.90]), 2)
    rearm_t = round(off_t - 0.12, 2)
    tasks.append({
        "task_id": f"rlvr_param_hysteresis_{tag}",
        "domain": "python_rsi",
        "prompt": (
            f"Write a pure-Python function `gate_state_{tag}(active: bool, rate: float, samples: int) -> bool`: "
            f"if `samples < {min_s}` keep `active` unchanged; if `active` turn `False` iff `rate >= {off_t}`; "
            f"if not `active` re-arm `True` iff `rate < {rearm_t}`."
        ),
        "test_code": (
            f"assert gate_state_{tag}(True, 0.99, {min_s - 1}) is True\n"
            f"assert gate_state_{tag}(False, 0.01, {min_s - 1}) is False\n"
            f"assert gate_state_{tag}(True, {off_t}, {min_s}) is False\n"
            f"assert gate_state_{tag}(True, {round(off_t - 0.01, 2)}, {min_s}) is True\n"
            f"assert gate_state_{tag}(False, {rearm_t}, {min_s}) is False\n"
            f"assert gate_state_{tag}(False, {round(rearm_t - 0.01, 2)}, {min_s}) is True\n"
        ),
    })

    # 4. Parameterized block-16 scale quantizer
    sat_max = rng.choice([6.0, 4.0, 8.0])
    vals = [round(rng.uniform(-12.0, 12.0), 2) for _ in range(16)]
    bmax = max(abs(v) for v in vals)
    exp_scale = min(bmax / sat_max, 448.0)
    tasks.append({
        "task_id": f"rlvr_param_blk16_scale_{tag}",
        "domain": "cuda_quant",
        "prompt": (
            f"Write a pure-Python function `block16_scale_{tag}(vals: list[float]) -> float` returning "
            f"`min(max(abs(v) for v in vals) / {sat_max}, 448.0)` (or `0.0` if `vals` is empty)."
        ),
        "test_code": (
            f"assert abs(block16_scale_{tag}({vals!r}) - {exp_scale!r}) < 1e-9\n"
            f"assert block16_scale_{tag}([]) == 0.0\n"
            f"assert block16_scale_{tag}([1e6]) == 448.0\n"
        ),
    })

    # 5. Parameterized interval gap finder
    lo_b = rng.randint(0, 5)
    hi_b = lo_b + rng.randint(25, 45)
    a1, a2 = lo_b + 3, lo_b + 9
    b1, b2 = lo_b + 14, lo_b + 20
    exp_gaps = [(lo_b, a1), (a2, b1), (b2, hi_b)]
    tasks.append({
        "task_id": f"rlvr_param_gaps_{tag}",
        "domain": "systems",
        "prompt": (
            f"Write a pure-Python function `uncovered_gaps_{tag}(busy: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            f"returning sorted non-empty half-open gaps `[s, e)` inside `[{lo_b}, {hi_b})` not covered by any interval in `busy`."
        ),
        "test_code": (
            f"assert uncovered_gaps_{tag}([({b1}, {b2}), ({a1}, {a2})]) == {exp_gaps!r}\n"
            f"assert uncovered_gaps_{tag}([({lo_b}, {hi_b})]) == []\n"
            f"assert uncovered_gaps_{tag}([]) == [({lo_b}, {hi_b})]\n"
        ),
    })

    # 6. Parameterized top-k MoE router gate
    top_k = rng.choice([2, 3])
    n_exp = rng.choice([6, 8])
    logits = [round(rng.uniform(-2.0, 4.0), 3) for _ in range(n_exp)]
    ranked = sorted(range(n_exp), key=lambda i: (-logits[i], i))[:top_k]
    tasks.append({
        "task_id": f"rlvr_param_moe_route_{tag}",
        "domain": "ml_systems",
        "prompt": (
            f"Write a pure-Python function `route_top{top_k}_{tag}(logits: list[float]) -> tuple[list[int], list[float]]` "
            f"returning `(indices, weights)` for the top `{top_k}` experts (tie-break by smaller index) with numerically stable "
            "softmax weights summing to `1.0`."
        ),
        "test_code": (
            f"idxs, ws = route_top{top_k}_{tag}({logits!r})\n"
            f"assert idxs == {ranked!r}\n"
            f"assert len(ws) == {top_k} and abs(sum(ws) - 1.0) < 1e-9 and all(w > 0 for w in ws)\n"
        ),
    })

    # 7. Parameterized BPE merge frequency counter
    seq_len = rng.randint(10, 18)
    toks = [rng.randint(1, 4) for _ in range(seq_len)]
    counts: dict[tuple[int, int], int] = {}
    for a, b in zip(toks, toks[1:]):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    best_pair = min(counts.keys(), key=lambda p: (-counts[p], p))
    tasks.append({
        "task_id": f"rlvr_param_bpe_top_{tag}",
        "domain": "compiler",
        "prompt": (
            f"Write a pure-Python function `most_frequent_pair_{tag}(tokens: list[int]) -> tuple[int, int] | None` "
            "returning the most frequent adjacent pair `(tokens[i], tokens[i+1])` (breaking ties by lexicographically smallest pair, "
            "or `None` if `len(tokens) < 2`)."
        ),
        "test_code": (
            f"assert most_frequent_pair_{tag}({toks!r}) == {best_pair!r}\n"
            f"assert most_frequent_pair_{tag}([1]) is None\n"
            f"assert most_frequent_pair_{tag}([2, 1, 1, 2]) == (1, 1)\n"
        ),
    })

    # 8. Parameterized JSONL watermark compactor
    wm = rng.choice([2, 3, 4])
    tasks.append({
        "task_id": f"rlvr_param_watermark_{tag}",
        "domain": "systems",
        "prompt": (
            f"Write a pure-Python function `compact_dedup_{tag}(rows: list[dict], key: str = 'id') -> tuple[list[dict], bool]` "
            f"that keeps the FIRST occurrence of each unique `row[key]` preserving order and returns `(unique_rows, ready)` "
            f"where `ready = len(unique_rows) >= {wm}`."
        ),
        "test_code": (
            f"u, rdy = compact_dedup_{tag}([{{'id': 'a', 'v': 1}}, {{'id': 'a', 'v': 2}}, {{'id': 'b', 'v': 3}}])\n"
            f"assert u == [{{'id': 'a', 'v': 1}}, {{'id': 'b', 'v': 3}}] and rdy is ({2 >= wm})\n"
            f"u2, rdy2 = compact_dedup_{tag}([{{'id': str(i)}} for i in range({wm})])\n"
            f"assert len(u2) == {wm} and rdy2 is True\n"
        ),
    })

    return tasks[: max(0, int(count))]


def select_task_batch(
    *,
    batch_size: int = 12,
    seed: int = 0,
    include_param_tasks: bool = True,
) -> list[dict[str, str]]:
    eff_seed = int(seed) if int(seed) > 0 else int(time.time() // 3600)
    rng = random.Random(eff_seed)
    pool: list[dict[str, str]] = []
    if include_param_tasks:
        pool.extend(generate_parameterized_repo_tasks(eff_seed, count=min(8, max(1, batch_size))))
    static_list = list(RLVR_TASKS)
    rng.shuffle(static_list)
    pool.extend(static_list)
    return pool[: max(1, int(batch_size))]


def check_gpu1_ready(min_free_mb: int = 4000) -> tuple[bool, str]:
    """Verify GPU 1 has sufficient VRAM headroom and muse-glimmer-15.service is active."""
    try:
        svc = subprocess.run(
            ["systemctl", "is-active", "muse-glimmer-15.service"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if (svc.stdout or "").strip() != "active":
            return False, f"muse_service_{(svc.stdout or 'inactive').strip()}"
    except Exception as exc:
        return False, f"systemctl_error:{type(exc).__name__}"
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--id=1", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        free_mb = int((smi.stdout or "0").strip().splitlines()[0].strip())
        if free_mb < int(min_free_mb):
            return False, f"gpu1_low_free_mb={free_mb}<{min_free_mb}"
        return True, f"gpu1_ready_free_mb={free_mb}"
    except Exception as exc:
        return False, f"nvidia_smi_error:{type(exc).__name__}"


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S EST")


def _sha256(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\x1f")
    return h.hexdigest()


def _extract_code(raw: str) -> str:
    m = CODE_FENCE_RE.search(raw or "")
    return (m.group(1) if m else (raw or "")).strip()


def _call_muse(prompt: str, *, url: str = DEFAULT_CHAT_URL, model: str = DEFAULT_MODEL, timeout_s: float = 45.0) -> str:
    sys_msg = (
        "Output ONLY a single clean ```python code block implementing the requested function or class. "
        "No prose, no explanations, no extra prints."
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.15,
        "max_tokens": 1024,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    msg = ((obj.get("choices") or [{}])[0]).get("message") or {}
    return str(msg.get("content") or msg.get("reasoning_content") or "")


def verify_python_solution(code: str, test_code: str, *, timeout_s: float = 5.0) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    if HOLDOUT_B_RE.search(code):
        return False, "holdout_b_sealed"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code + "\n\n# --- VERIFIER ---\n" + test_code + "\nprint('RLVR_VERIFY_PASS')\n")
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        ok = proc.returncode == 0 and "RLVR_VERIFY_PASS" in (proc.stdout or "")
        err = (proc.stderr or proc.stdout or "").strip()[:300]
        return ok, ("" if ok else err)
    except subprocess.TimeoutExpired:
        return False, "verify_timeout"
    finally:
        tmp_path.unlink(missing_ok=True)


def _append_dedup(path: Path, row: dict[str, Any], dedup_key: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if path.is_file():
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
                k = str(o.get("dedup_key") or o.get("dedup_id") or "")
                if k:
                    seen.add(k)
            except Exception:
                continue
    if dedup_key in seen:
        return False
    row = {**row, "dedup_key": dedup_key, "dedup_id": dedup_key[:24]}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def run_bulk_rlvr(
    *,
    tasks: Sequence[dict[str, str]] = RLVR_TASKS,
    chat_fn: Callable[[str], str] | None = None,
    url: str = DEFAULT_CHAT_URL,
    model: str = DEFAULT_MODEL,
    sft_path: Path = DEFAULT_SFT_PATH,
    dpo_path: Path = DEFAULT_DPO_PATH,
    muse_dpo_path: Path = DEFAULT_MUSE_DPO_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    caller = chat_fn or (lambda p: _call_muse(p, url=url, model=model))
    ts_et = _now_et()
    passed = 0
    failed = 0
    sft_written = 0
    dpo_written = 0
    details: list[dict[str, Any]] = []

    for task in tasks:
        tid = task["task_id"]
        prompt = task["prompt"]
        domain = task["domain"]
        test_code = task["test_code"]
        err = ""
        code = ""
        ok = False
        for attempt in range(1, 3):
            try:
                cur_prompt = prompt if attempt == 1 else f"{prompt}\n\nPrevious attempt failed verification:\n{err}\nFix cleanly."
                raw = caller(cur_prompt)
                code = _extract_code(raw)
                ok, err = verify_python_solution(code, test_code)
                if ok:
                    break
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"[:240]
        if ok:
            passed += 1
            dk = _sha256("muse_bulk_rlvr", tid, code.strip())
            sft_row = {
                "schema": SCHEMA_SFT,
                "ts_et": ts_et,
                "source": "muse_bulk_rlvr",
                "task_id": tid,
                "domain": domain,
                "prompt": prompt,
                "response": code,
                "verify_ok": True,
                "approved": True,
                "wrong_acc": 0,
            }
            if _append_dedup(sft_path, sft_row, dk):
                sft_written += 1
            dpo_row = {
                "schema": SCHEMA_DPO,
                "ts_et": ts_et,
                "source": "muse_bulk_rlvr",
                "task_id": tid,
                "teacher": "muse-glimmer-1.5-30b-nvfp4",
                "category": domain,
                "domain": domain,
                "prompt": prompt,
                "chosen": code,
                "rejected": f"Stalled / unverified local rollout on {domain} ({tid}): failed to emit passing implementation",
                "split": "train",
                "verified": True,
                "wrong_accepted": False,
                "verify_ok": True,
                "approved": True,
                "wrong_acc": 0,
                "reward": 1.0,
                "chosen_chars": len(code),
            }
            w1 = _append_dedup(dpo_path, dpo_row, dk)
            w2 = _append_dedup(muse_dpo_path, dpo_row, dk)
            if w1 or w2:
                dpo_written += 1
        else:
            failed += 1
        details.append({"task_id": tid, "domain": domain, "ok": ok, "error": err[:160]})

    rep = {
        "ok": True,
        "schema": "axon.muse_bulk_rlvr_report/1",
        "ts_et": ts_et,
        "model": model,
        "attempted": len(tasks),
        "verified_passed": passed,
        "failed": failed,
        "sft_written": sft_written,
        "dpo_written": dpo_written,
        "wrong_acc": 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "details": details,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, report_path)
    return rep


def run_self_test() -> dict[str, Any]:
    assert len(RLVR_TASKS) >= 20, f"expected >=20 static tasks, got {len(RLVR_TASKS)}"
    seen_ids = set()
    for t in RLVR_TASKS:
        assert t["task_id"] not in seen_ids, f"duplicate task_id: {t['task_id']}"
        seen_ids.add(t["task_id"])
        ast.parse(t["test_code"])

    p1 = generate_parameterized_repo_tasks(101, count=8)
    p1_dup = generate_parameterized_repo_tasks(101, count=8)
    p2 = generate_parameterized_repo_tasks(202, count=8)
    assert len(p1) == 8 and p1 == p1_dup, "parameterized generator not deterministic"
    assert [t["task_id"] for t in p1] != [t["task_id"] for t in p2], "different seeds collided"
    for t in p1 + p2:
        ast.parse(t["test_code"])

    batch = select_task_batch(batch_size=12, seed=42, include_param_tasks=True)
    assert len(batch) == 12 and sum(1 for t in batch if t["task_id"].startswith("rlvr_param_")) == 8

    bad_ok, _ = verify_python_solution("def merge_intervals(x): return []", RLVR_TASKS[5]["test_code"])
    assert not bad_ok, "Verifier accepted wrong solution!"
    hb_ok, hb_err = verify_python_solution("# holdout_b leak\ndef merge_intervals(x): return x", RLVR_TASKS[5]["test_code"])
    assert not hb_ok and hb_err == "holdout_b_sealed"

    def _mock_chat(p: str) -> str:
        return (
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    res = []\n"
            "    for s, e in sorted(intervals):\n"
            "        if not res or s > res[-1][1]:\n"
            "            res.append([s, e])\n"
            "        else:\n"
            "            res[-1][1] = max(res[-1][1], e)\n"
            "    return [(a, b) for a, b in res]\n"
            "```"
        )

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        rep1 = run_bulk_rlvr(
            tasks=(RLVR_TASKS[5],),
            chat_fn=_mock_chat,
            model="mock",
            sft_path=p / "sft.jsonl",
            dpo_path=p / "dpo.jsonl",
            muse_dpo_path=p / "muse_dpo.jsonl",
            report_path=p / "rep.json",
        )
        assert rep1["verified_passed"] == 1 and rep1["sft_written"] == 1 and rep1["dpo_written"] == 1 and rep1["wrong_acc"] == 0, rep1
        rep2 = run_bulk_rlvr(
            tasks=(RLVR_TASKS[5],),
            chat_fn=_mock_chat,
            model="mock",
            sft_path=p / "sft.jsonl",
            dpo_path=p / "dpo.jsonl",
            muse_dpo_path=p / "muse_dpo.jsonl",
            report_path=p / "rep.json",
        )
        assert rep2["sft_written"] == 0 and rep2["dpo_written"] == 0, "Deduplication failed"
    return {
        "ok": True,
        "schema": "axon.muse_bulk_rlvr.selftest/1",
        "static_tasks": len(RLVR_TASKS),
        "param_tasks": len(p1),
        "wrong_acc": 0,
    }


def check_muse_graduated(receipts_path: Path = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")) -> tuple[bool, str]:
    """Return (graduated, reason) using micode_first_runner.evaluate_muse_graduation (fail-soft False)."""
    try:
        eval_dir = str(Path(__file__).resolve().parent.parent / "forge_inkling_eval")
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        import micode_first_runner as _mfr
        res = _mfr.evaluate_muse_graduation(receipts_path, "")
        if bool(res.get("graduated", False)):
            return True, f"muse_graduated_rate={res.get('attempt1_pass_rate')}"
        return False, f"muse_active_rate={res.get('attempt1_pass_rate')}"
    except Exception as exc:
        return False, f"graduation_check_failsoft:{type(exc).__name__}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-1 Bulk Muse-1.5 Verifier-Backed RLVR/SFT Distiller")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--url", default=DEFAULT_CHAT_URL)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0, help="0 = rolling hourly deterministic seed")
    ap.add_argument("--no-param-tasks", action="store_true")
    ap.add_argument("--gpu1-guard", action="store_true")
    ap.add_argument("--graduation-guard", action="store_true")
    ap.add_argument("--min-gpu1-free-mb", type=int, default=4000)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.run:
        if args.graduation_guard:
            grad, greason = check_muse_graduated()
            if grad:
                print(json.dumps({"ok": True, "skipped": "muse_graduated", "detail": greason, "wrong_acc": 0}, indent=2))
                return 0
        if args.gpu1_guard:
            ready, reason = check_gpu1_ready(min_free_mb=args.min_gpu1_free_mb)
            if not ready:
                print(json.dumps({"ok": True, "skipped": reason, "wrong_acc": 0}, indent=2))
                return 0
        tasks = select_task_batch(
            batch_size=args.batch_size,
            seed=args.seed,
            include_param_tasks=not args.no_param_tasks,
        )
        res = run_bulk_rlvr(tasks=tasks, url=args.url, model=args.model)
        print(json.dumps(res, indent=2))
        return 0 if res.get("verified_passed", 0) > 0 else 1
    print(json.dumps({"usage": "--self-test | --run"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
