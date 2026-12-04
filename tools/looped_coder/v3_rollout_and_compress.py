#!/usr/bin/env python3
"""Pillar 1 — Stage A (Live CERE Rollout) & Stage B (Latent-Thought Compression) for Coder-v3.

Stage A (`rollout`):
  Queries a live CERE endpoint (`--port`, `--gear 2|3`, `--budget 16384`,
  `--system-effort medium|high`) across `hard_frontier_tasks.json` plus built-in
  synthetic algorithmic/systems coding problems, executes real Python
  `visible_tests + hidden_tests` in isolated subprocesses, and writes verified
  passing vs failing/truncated rollouts to:
    /var/lib/axon-forge/looped_coder_data/v3_rollouts.jsonl

Stage B (`compress`):
  Converts verified passing verbose traces into Latent-Thought Compressed
  training pairs (`chosen` = concise 1.5K–3.5K invariant-preserving `<think>` +
  verified passing code; `rejected` = truncated/over-long/failing rollout) with
  explicit GRPO/DAPO reward weights:
    +1.0  all-tests-pass (visible + hidden)
    -0.3  truncation penalty (finish_reason == "length")
    +0.2  concise-think length bonus (passing, non-truncated, concise `<think>`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

FRONTIER_JSON = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/hard_frontier_tasks.json")
DEFAULT_ROLLOUTS_OUT = Path("/var/lib/axon-forge/looped_coder_data/v3_rollouts.jsonl")
DEFAULT_COMPRESSED_OUT = Path("/var/lib/axon-forge/looped_coder_data/v3_compressed_pairs.jsonl")

# Explicit GRPO/DAPO reward constants
REWARD_ALL_PASS = 1.0
PENALTY_TRUNCATION = -0.3
BONUS_CONCISE_THINK = 0.2

# Default target window for Latent-Thought Compressed `<think>` traces (characters)
DEFAULT_MIN_THINK_CHARS = 1500
DEFAULT_MAX_THINK_CHARS = 3500
DEFAULT_CONCISE_MIN_CHARS = 1
DEFAULT_CONCISE_MAX_CHARS = 3500

SYSTEM_PROMPTS: dict[str, str] = {
    "medium": (
        "You are an expert systems and algorithms engineer. Think concisely inside <think> "
        "(focus on core data structures, loop invariants, edge cases, and complexity; avoid "
        "repetitive backtracking), then output ONLY the complete, bug-free Python implementation "
        "inside a single ```python code block."
    ),
    "high": (
        "You are a principal systems and algorithms engineer solving a frontier verification task. "
        "Carefully verify all boundary conditions, invariants, error cases, and asymptotic complexity "
        "in <think> without circular repetition, then emit ONLY the complete Python implementation "
        "inside a single ```python code block."
    ),
}


# ---------------------------------------------------------------------------
# Built-in Synthetic Algorithmic / Systems Coding Tasks (with executable tests)
# ---------------------------------------------------------------------------

SYNTHETIC_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "synth_lru_ttl_cache",
        "bucket": "systems",
        "split": "train",
        "entry_fn": "run_lru_ttl",
        "prompt": (
            "Write `def run_lru_ttl(capacity: int, ops: list[tuple]) -> list:` implementing an O(1) "
            "LRU cache with per-entry TTL expiration (timestamps are non-decreasing integers).\n"
            "Operations:\n"
            "- `('put', key, val, now, ttl)`: insert/update `key -> val` expiring at `now + ttl` "
            "(expired when `t >= expire_at`). Evict expired entries first if needed before evicting LRU. "
            "If `ttl <= 0` or `capacity <= 0`, do not store (and delete existing key if present).\n"
            "- `('get', key, now)`: append value (and mark MRU) if present and `now < expire_at`, else append `None` (deleting expired entry).\n"
            "- `('size', now)`: purge expired entries at `now` and append current live entry count."
        ),
        "visible_tests": (
            "ops = [('put','a',1,0,10),('put','b',2,1,5),('get','a',2),('put','c',3,6,10),('get','b',6),('get','a',6),('size',6)]\n"
            "assert run_lru_ttl(2, ops) == [1, None, 1, 2]\n"
        ),
        "hidden_tests": (
            "ops = [('put','a',1,0,100),('put','b',2,1,100),('get','a',2),('put','c',3,3,100),('get','b',4),('get','a',4),('get','c',4),('size',100),('size',103)]\n"
            "assert run_lru_ttl(2, ops) == [1, None, 1, 3, 1, 0]\n"
            "ops2 = [('put','x',9,0,5),('put','x',10,4,5),('get','x',8),('put','x',11,8,0),('get','x',8),('size',8)]\n"
            "assert run_lru_ttl(1, ops2) == [10, None, 0]\n"
        ),
        "reference_solution": (
            "from collections import OrderedDict\n\n"
            "def run_lru_ttl(capacity: int, ops: list[tuple]) -> list:\n"
            "    cache: OrderedDict = OrderedDict()\n"
            "    out = []\n"
            "    def purge(now: int) -> None:\n"
            "        dead = [k for k, (_, exp) in cache.items() if now >= exp]\n"
            "        for k in dead:\n"
            "            del cache[k]\n"
            "    for op in ops:\n"
            "        kind = op[0]\n"
            "        if kind == 'put':\n"
            "            _, k, v, now, ttl = op\n"
            "            if capacity <= 0 or ttl <= 0:\n"
            "                cache.pop(k, None)\n"
            "                continue\n"
            "            if k in cache:\n"
            "                cache[k] = (v, now + ttl)\n"
            "                cache.move_to_end(k)\n"
            "            else:\n"
            "                if len(cache) >= capacity:\n"
            "                    purge(now)\n"
            "                while len(cache) >= capacity:\n"
            "                    cache.popitem(last=False)\n"
            "                cache[k] = (v, now + ttl)\n"
            "        elif kind == 'get':\n"
            "            _, k, now = op\n"
            "            item = cache.get(k)\n"
            "            if item is None or now >= item[1]:\n"
            "                cache.pop(k, None)\n"
            "                out.append(None)\n"
            "            else:\n"
            "                cache.move_to_end(k)\n"
            "                out.append(item[0])\n"
            "        elif kind == 'size':\n"
            "            purge(op[1])\n"
            "            out.append(len(cache))\n"
            "    return out\n"
        ),
    },
    {
        "task_id": "synth_lex_topo_or_cycle",
        "bucket": "algorithms",
        "split": "train",
        "entry_fn": "topo_or_cycle",
        "prompt": (
            "Write `def topo_or_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> tuple[str, list[str]]:`\n"
            "- Directed graph with vertex list `nodes` and directed edges `(u, v)` meaning `u` precedes `v` (ignore duplicate edges).\n"
            "- If the graph is a DAG, return `('dag', order)` where `order` is the lexicographically smallest topological ordering.\n"
            "- If the graph contains a cycle, return `('cycle', cyc)` where `cyc` is a valid simple directed cycle "
            "`[v0, v1, ..., vk, v0]` (each `(cyc[i], cyc[i+1])` is an edge, `len(cyc) >= 2`, all `cyc[:-1]` distinct)."
        ),
        "visible_tests": (
            "assert topo_or_cycle(['c','b','a'], [('c','a'),('b','a')]) == ('dag', ['b','c','a'])\n"
            "kind, cyc = topo_or_cycle(['a','b','c'], [('a','b'),('b','c'),('c','a')])\n"
            "assert kind == 'cycle' and cyc[0] == cyc[-1] and len(set(cyc[:-1])) == len(cyc) - 1\n"
        ),
        "hidden_tests": (
            "assert topo_or_cycle(['d','c','b','a'], [('d','b'),('d','c'),('b','a'),('c','a')]) == ('dag', ['d','b','c','a'])\n"
            "edges = [('x','y'),('y','z'),('z','y'),('w','x')]\n"
            "k, c = topo_or_cycle(['w','x','y','z'], edges)\n"
            "assert k == 'cycle' and c[0] == c[-1] and all((c[i], c[i+1]) in set(edges) for i in range(len(c)-1))\n"
            "k2, c2 = topo_or_cycle(['a'], [('a','a')])\n"
            "assert k2 == 'cycle' and c2 == ['a', 'a']\n"
        ),
        "reference_solution": (
            "import heapq\n\n"
            "def topo_or_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> tuple[str, list[str]]:\n"
            "    adj = {u: set() for u in nodes}\n"
            "    indeg = {u: 0 for u in nodes}\n"
            "    for u, v in edges:\n"
            "        if v not in adj[u]:\n"
            "            adj[u].add(v)\n"
            "            indeg[v] += 1\n"
            "    heap = [u for u in nodes if indeg[u] == 0]\n"
            "    heapq.heapify(heap)\n"
            "    order = []\n"
            "    while heap:\n"
            "        u = heapq.heappop(heap)\n"
            "        order.append(u)\n"
            "        for v in sorted(adj[u]):\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(heap, v)\n"
            "    if len(order) == len(nodes):\n"
            "        return ('dag', order)\n"
            "    state = {u: 0 for u in nodes}\n"
            "    stack = []\n"
            "    pos = {}\n"
            "    for start in sorted(nodes):\n"
            "        if state[start] != 0:\n"
            "            continue\n"
            "        dfs = [(start, iter(sorted(adj[start])))]\n"
            "        state[start] = 1\n"
            "        pos[start] = len(stack)\n"
            "        stack.append(start)\n"
            "        while dfs:\n"
            "            u, it = dfs[-1]\n"
            "            try:\n"
            "                v = next(it)\n"
            "                if state[v] == 1:\n"
            "                    return ('cycle', stack[pos[v]:] + [v])\n"
            "                if state[v] == 0:\n"
            "                    state[v] = 1\n"
            "                    pos[v] = len(stack)\n"
            "                    stack.append(v)\n"
            "                    dfs.append((v, iter(sorted(adj[v]))))\n"
            "            except StopIteration:\n"
            "                state[u] = 2\n"
            "                stack.pop()\n"
            "                del pos[u]\n"
            "                dfs.pop()\n"
            "    raise RuntimeError('unreachable')\n"
        ),
    },
    {
        "task_id": "synth_interval_coalescing_alloc",
        "bucket": "systems",
        "split": "train",
        "entry_fn": "run_allocator",
        "prompt": (
            "Write `def run_allocator(total_bytes: int, ops: list[tuple]) -> list:` implementing a deterministic "
            "best-fit free-list memory allocator over `[0, total_bytes)` with immediate bidirectional coalescing.\n"
            "Operations:\n"
            "- `('alloc', tag, size)`: allocate `size > 0` bytes from the smallest free block with `len >= size` "
            "(tie-break by lowest start address). Return allocated start offset (or `-1` if no block fits).\n"
            "- `('free', tag)`: free the block owned by `tag`, immediately coalescing adjacent free intervals, "
            "and append `True` (or `False` if `tag` not currently allocated).\n"
            "- `('free_blocks',)`: append sorted list of `(start, length)` free intervals."
        ),
        "visible_tests": (
            "ops = [('alloc','a',10),('alloc','b',20),('alloc','c',10),('free','b'),('alloc','d',15),('free','a'),('free','d'),('free_blocks',)]\n"
            "res = run_allocator(40, ops)\n"
            "assert res[:6] == [0, 10, 30, True, 10, True] and res[6] is True and res[7] == [(0, 30)]\n"
        ),
        "hidden_tests": (
            "ops = [('alloc','a',10),('alloc','b',5),('alloc','c',15),('alloc','d',10),('free','a'),('free','c'),('alloc','e',8),('free_blocks',),('alloc','f',20)]\n"
            "res = run_allocator(40, ops)\n"
            "assert res[6] == 0 and res[7] == [(8, 2), (15, 15)] and res[8] == -1\n"
            "ops2 = [('free','missing'),('alloc','x',10),('free','x'),('free','x'),('free_blocks',)]\n"
            "assert run_allocator(10, ops2) == [False, 0, True, False, [(0, 10)]]\n"
        ),
        "reference_solution": (
            "def run_allocator(total_bytes: int, ops: list[tuple]) -> list:\n"
            "    free_list = [(0, total_bytes)] if total_bytes > 0 else []\n"
            "    allocs: dict[str, tuple[int, int]] = {}\n"
            "    out = []\n"
            "    def coalesce():\n"
            "        free_list.sort()\n"
            "        merged = []\n"
            "        for s, ln in free_list:\n"
            "            if ln <= 0:\n"
            "                continue\n"
            "            if merged and merged[-1][0] + merged[-1][1] == s:\n"
            "                merged[-1] = (merged[-1][0], merged[-1][1] + ln)\n"
            "            else:\n"
            "                merged.append((s, ln))\n"
            "        free_list[:] = merged\n"
            "    for op in ops:\n"
            "        kind = op[0]\n"
            "        if kind == 'alloc':\n"
            "            _, tag, sz = op\n"
            "            best_i = -1\n"
            "            for i, (s, ln) in enumerate(free_list):\n"
            "                if ln >= sz:\n"
            "                    if best_i == -1 or (ln, s) < (free_list[best_i][1], free_list[best_i][0]):\n"
            "                        best_i = i\n"
            "            if best_i == -1:\n"
            "                out.append(-1)\n"
            "            else:\n"
            "                s, ln = free_list.pop(best_i)\n"
            "                allocs[tag] = (s, sz)\n"
            "                if ln > sz:\n"
            "                    free_list.append((s + sz, ln - sz))\n"
            "                    free_list.sort()\n"
            "                out.append(s)\n"
            "        elif kind == 'free':\n"
            "            tag = op[1]\n"
            "            blk = allocs.pop(tag, None)\n"
            "            if blk is None:\n"
            "                out.append(False)\n"
            "            else:\n"
            "                free_list.append(blk)\n"
            "                coalesce()\n"
            "                out.append(True)\n"
            "        elif kind == 'free_blocks':\n"
            "            out.append(list(free_list))\n"
            "    return out\n"
        ),
    },
    {
        "task_id": "synth_tarjan_scc_longest_dag",
        "bucket": "algorithms",
        "split": "train",
        "entry_fn": "scc_max_weight_path",
        "prompt": (
            "Write `def scc_max_weight_path(weights: dict[str, int], edges: list[tuple[str, str]]) -> tuple[int, int]:`\n"
            "Given a directed graph where each node `u` has non-negative integer weight `weights[u]` and directed edges `(u, v)`:\n"
            "1. Compute strongly connected components (Tarjan's algorithm).\n"
            "2. Condense each SCC into a single supernode whose weight is the sum of weights of its member nodes.\n"
            "3. Return `(num_sccs, max_path_weight)` where `max_path_weight` is the maximum total weight of any path "
            "in the condensation DAG (0 if graph is empty)."
        ),
        "visible_tests": (
            "w = {'a': 3, 'b': 4, 'c': 5, 'd': 2}\n"
            "e = [('a','b'),('b','a'),('b','c'),('a','d')]\n"
            "assert scc_max_weight_path(w, e) == (3, 12)\n"
        ),
        "hidden_tests": (
            "assert scc_max_weight_path({}, []) == (0, 0)\n"
            "w = {'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5}\n"
            "e = [('a','b'),('b','c'),('c','a'),('c','d'),('d','e'),('e','d')]\n"
            "assert scc_max_weight_path(w, e) == (2, 15)\n"
            "w2 = {'a': 10, 'b': 1, 'c': 20}\n"
            "assert scc_max_weight_path(w2, [('a','b')]) == (3, 20)\n"
        ),
        "reference_solution": (
            "def scc_max_weight_path(weights: dict[str, int], edges: list[tuple[str, str]]) -> tuple[int, int]:\n"
            "    if not weights:\n"
            "        return (0, 0)\n"
            "    adj = {u: [] for u in weights}\n"
            "    for u, v in edges:\n"
            "        if u in adj and v in adj:\n"
            "            adj[u].append(v)\n"
            "    idx_counter = [0]\n"
            "    index, low, on_stack, st = {}, {}, set(), []\n"
            "    sccs = []\n"
            "    def strong(v):\n"
            "        index[v] = low[v] = idx_counter[0]\n"
            "        idx_counter[0] += 1\n"
            "        st.append(v)\n"
            "        on_stack.add(v)\n"
            "        for w in adj[v]:\n"
            "            if w not in index:\n"
            "                strong(w)\n"
            "                low[v] = min(low[v], low[w])\n"
            "            elif w in on_stack:\n"
            "                low[v] = min(low[v], index[w])\n"
            "        if low[v] == index[v]:\n"
            "            comp = []\n"
            "            while True:\n"
            "                w = st.pop()\n"
            "                on_stack.remove(w)\n"
            "                comp.append(w)\n"
            "                if w == v:\n"
            "                    break\n"
            "            sccs.append(comp)\n"
            "    for v in weights:\n"
            "        if v not in index:\n"
            "            strong(v)\n"
            "    comp_id = {}\n"
            "    comp_w = []\n"
            "    for i, comp in enumerate(sccs):\n"
            "        comp_w.append(sum(weights[u] for u in comp))\n"
            "        for u in comp:\n"
            "            comp_id[u] = i\n"
            "    cadj = [set() for _ in range(len(sccs))]\n"
            "    for u, v in edges:\n"
            "        if u in comp_id and v in comp_id and comp_id[u] != comp_id[v]:\n"
            "            cadj[comp_id[u]].add(comp_id[v])\n"
            "    # Tarjan emits SCCs in reverse topological order!\n"
            "    dp = list(comp_w)\n"
            "    for i in range(len(sccs)):\n"
            "        if cadj[i]:\n"
            "            dp[i] = comp_w[i] + max(dp[j] for j in cadj[i])\n"
            "    return (len(sccs), max(dp))\n"
        ),
    },
    {
        "task_id": "synth_lsm_mvcc_compaction",
        "bucket": "databases",
        "split": "train",
        "entry_fn": "run_lsm_ops",
        "prompt": (
            "Write `def run_lsm_ops(ops: list[tuple]) -> list:` implementing an LSM-tree with sequence-numbered MVCC "
            "snapshots, tombstones, and explicit compaction.\n"
            "Operations (each write increments global `seq` starting from 1):\n"
            "- `('put', key, val)`: write `(key, seq, val)` to memtable.\n"
            "- `('del', key)`: write tombstone `(key, seq, None)` to memtable.\n"
            "- `('snap', name)`: record snapshot `name -> current_seq`.\n"
            "- `('get', key, snap_name_or_None)`: append latest value for `key` with `entry_seq <= limit_seq` "
            "(current seq if `None`), returning `None` if absent or tombstone.\n"
            "- `('compact',)`: merge memtable into sorted SSTable retaining only entries visible to the live state or "
            "any active snapshot (dropping shadowed superseded versions and obsolete tombstones not needed by any snapshot); "
            "append count of retained SSTable entries.\n"
            "- `('scan', lo, hi, snap_name_or_None)`: append sorted `[(key, val), ...]` for live keys with `lo <= key <= hi` at that snapshot."
        ),
        "visible_tests": (
            "ops = [('put','a',1),('snap','s1'),('put','a',2),('del','a'),('get','a','s1'),('get','a',None),('compact',),('get','a','s1'),('get','a',None)]\n"
            "res = run_lsm_ops(ops)\n"
            "assert res == [1, None, 2, 1, None]\n"
        ),
        "hidden_tests": (
            "ops = [('put','a',1),('put','b',2),('put','a',3),('del','b'),('compact',),('scan','a','z',None)]\n"
            "assert run_lsm_ops(ops) == [1, [('a', 3)]]\n"
            "ops2 = [('put','k1',10),('put','k2',20),('snap','s1'),('put','k1',11),('del','k2'),('put','k3',30),('compact',),('scan','k1','k3','s1'),('scan','k1','k3',None)]\n"
            "r2 = run_lsm_ops(ops2)\n"
            "assert r2[1] == [('k1', 10), ('k2', 20)] and r2[2] == [('k1', 11), ('k3', 30)]\n"
        ),
        "reference_solution": (
            "def run_lsm_ops(ops: list[tuple]) -> list:\n"
            "    seq = 0\n"
            "    snaps: dict[str, int] = {}\n"
            "    entries: dict[str, list[tuple[int, Any]]] = {}\n"
            "    out = []\n"
            "    def get_at(k: str, lim: int):\n"
            "        hist = entries.get(k)\n"
            "        if not hist:\n"
            "            return None\n"
            "        for eseq, val in reversed(hist):\n"
            "            if eseq <= lim:\n"
            "                return val\n"
            "        return None\n"
            "    for op in ops:\n"
            "        kind = op[0]\n"
            "        if kind == 'put':\n"
            "            seq += 1\n"
            "            entries.setdefault(op[1], []).append((seq, op[2]))\n"
            "        elif kind == 'del':\n"
            "            seq += 1\n"
            "            entries.setdefault(op[1], []).append((seq, None))\n"
            "        elif kind == 'snap':\n"
            "            snaps[op[1]] = seq\n"
            "        elif kind == 'get':\n"
            "            lim = seq if op[2] is None else snaps[op[2]]\n"
            "            out.append(get_at(op[1], lim))\n"
            "        elif kind == 'scan':\n"
            "            _, lo, hi, sname = op\n"
            "            lim = seq if sname is None else snaps[sname]\n"
            "            res = []\n"
            "            for k in sorted(entries.keys()):\n"
            "                if lo <= k <= hi:\n"
            "                    v = get_at(k, lim)\n"
            "                    if v is not None:\n"
            "                        res.append((k, v))\n"
            "            out.append(res)\n"
            "        elif kind == 'compact':\n"
            "            lims = sorted(set(snaps.values()) | {seq})\n"
            "            total = 0\n"
            "            for k in list(entries.keys()):\n"
            "                hist = entries[k]\n"
            "                keep_seqs = set()\n"
            "                kept_live_seqs = set()\n"
            "                for lim in lims:\n"
            "                    for eseq, val in reversed(hist):\n"
            "                        if eseq <= lim:\n"
            "                            if val is not None:\n"
            "                                keep_seqs.add(eseq)\n"
            "                                kept_live_seqs.add(eseq)\n"
            "                            elif any(ls < eseq for ls in kept_live_seqs):\n"
            "                                keep_seqs.add(eseq)\n"
            "                            break\n"
            "                new_h = [(es, v) for es, v in hist if es in keep_seqs]\n"
            "                if new_h:\n"
            "                    entries[k] = new_h\n"
            "                    total += len(new_h)\n"
            "                else:\n"
            "                    del entries[k]\n"
            "            out.append(total)\n"
            "    return out\n"
        ),
    },
    {
        "task_id": "synth_consistent_hash_ring",
        "bucket": "distributed",
        "split": "train",
        "entry_fn": "simulate_hash_ring",
        "prompt": (
            "Write `def simulate_hash_ring(nodes: list[str], vnodes: int, rf: int, keys: list[str], remove_node: str) -> dict:`\n"
            "- Map each virtual node `f'{node}#{i}'` (`0 <= i < vnodes`) and each key to a 64-bit integer via "
            "`int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], 'big')`.\n"
            "- For any key, walk clockwise on the ring (wrapping around) collecting up to `min(rf, len(active_nodes))` "
            "DISTINCT physical nodes as its replica list.\n"
            "- Return `{'before': {k: replicas}, 'after': {k: replicas_without_remove_node}, 'moved_primary': count}` "
            "where `moved_primary` is the number of keys whose primary (`replicas[0]`) changed after removing `remove_node`."
        ),
        "visible_tests": (
            "r = simulate_hash_ring(['n1','n2','n3'], 8, 2, ['k1','k2','k3','k4'], 'n2')\n"
            "assert all(len(v) == 2 and len(set(v)) == 2 for v in r['before'].values())\n"
            "assert all('n2' not in v and len(v) == 2 for v in r['after'].values())\n"
        ),
        "hidden_tests": (
            "keys = [f'key_{i}' for i in range(50)]\n"
            "r = simulate_hash_ring(['a','b','c','d'], 16, 3, keys, 'c')\n"
            "for k in keys:\n"
            "    if r['before'][k][0] != 'c':\n"
            "        assert r['after'][k][0] == r['before'][k][0]\n"
            "expected_moved = sum(1 for k in keys if r['before'][k][0] == 'c')\n"
            "assert r['moved_primary'] == expected_moved\n"
        ),
        "reference_solution": (
            "import bisect\nimport hashlib\n\n"
            "def simulate_hash_ring(nodes: list[str], vnodes: int, rf: int, keys: list[str], remove_node: str) -> dict:\n"
            "    def h64(s: str) -> int:\n"
            "        return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], 'big')\n"
            "    def build(active: list[str]):\n"
            "        ring = sorted((h64(f'{n}#{i}'), n) for n in active for i in range(vnodes))\n"
            "        hashes = [x[0] for x in ring]\n"
            "        return ring, hashes\n"
            "    def assign(ring, hashes, n_phys, k):\n"
            "        want = min(rf, n_phys)\n"
            "        if want <= 0 or not ring:\n"
            "            return []\n"
            "        idx = bisect.bisect_left(hashes, h64(k)) % len(ring)\n"
            "        reps, seen = [], set()\n"
            "        for off in range(len(ring)):\n"
            "            node = ring[(idx + off) % len(ring)][1]\n"
            "            if node not in seen:\n"
            "                seen.add(node)\n"
            "                reps.append(node)\n"
            "                if len(reps) == want:\n"
            "                    break\n"
            "        return reps\n"
            "    r1, h1 = build(nodes)\n"
            "    rem = [n for n in nodes if n != remove_node]\n"
            "    r2, h2 = build(rem)\n"
            "    before = {k: assign(r1, h1, len(set(nodes)), k) for k in keys}\n"
            "    after = {k: assign(r2, h2, len(set(rem)), k) for k in keys}\n"
            "    moved = sum(1 for k in keys if (before[k][:1] != after[k][:1]))\n"
            "    return {'before': before, 'after': after, 'moved_primary': moved}\n"
        ),
    },
]


# ---------------------------------------------------------------------------
# Code Extraction & Isolated Subprocess Test Execution
# ---------------------------------------------------------------------------

def extract_python_code(text: str, entry_fn: str) -> str:
    """Extract the most relevant Python implementation block from a completion."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        for b in reversed(blocks):
            if entry_fn and f"def {entry_fn}" in b:
                return b.strip()
        return blocks[-1].strip()
    if entry_fn:
        idx = text.find(f"def {entry_fn}")
        if idx >= 0:
            return text[idx:].strip()
    return text.strip()


def run_python_tests_isolated(code: str, tests: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Execute Python candidate code + assertions in an isolated CPU subprocess."""
    if not code.strip():
        return False, "EMPTY_CODE"
    script = (
        "from typing import Any\n"
        + code
        + "\n\n"
        + tests
        + "\nprint('__ALL_TESTS_PASS__')\n"
    )
    with tempfile.TemporaryDirectory(prefix="looped_v3_test_") as tmpdir:
        tmp_path = Path(tmpdir) / "test_run.py"
        tmp_path.write_text(script, encoding="utf-8")
        # Minimal isolated environment: no GPU access, no user site pollution
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=env,
            )
            ok = proc.returncode == 0 and "__ALL_TESTS_PASS__" in proc.stdout
            err = (proc.stderr or proc.stdout)[-400:].strip() if not ok else ""
            return ok, err
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT ({timeout_s}s)"
        except Exception as exc:
            return False, f"EXEC_ERR: {exc}"


# ---------------------------------------------------------------------------
# Explicit GRPO / DAPO Reward Scoring
# ---------------------------------------------------------------------------

def compute_grpo_dapo_reward(
    *,
    all_ok: bool,
    truncated: bool,
    think_chars: int,
    concise_min_chars: int = DEFAULT_CONCISE_MIN_CHARS,
    concise_max_chars: int = DEFAULT_CONCISE_MAX_CHARS,
) -> dict[str, Any]:
    """Compute explicit GRPO/DAPO scalar reward with breakdown.

    Components:
      +1.0  all-tests-pass (visible + hidden)
      -0.3  truncation penalty
      +0.2  concise-think length bonus (passing, non-truncated, concise `<think>`)
    """
    pass_term = REWARD_ALL_PASS if all_ok else 0.0
    trunc_term = PENALTY_TRUNCATION if truncated else 0.0
    concise_eligible = (
        bool(all_ok)
        and (not truncated)
        and (concise_min_chars <= int(think_chars) <= concise_max_chars)
    )
    concise_term = BONUS_CONCISE_THINK if concise_eligible else 0.0
    total = round(pass_term + trunc_term + concise_term, 4)
    return {
        "reward": total,
        "pass_term": pass_term,
        "trunc_term": trunc_term,
        "concise_term": concise_term,
        "concise_eligible": concise_eligible,
    }


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """GRPO group-relative normalized advantages `(r_i - mean) / (std + eps)`."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards]
    return [round((r - mean_r) / (std + eps), 6) for r in rewards]


# ---------------------------------------------------------------------------
# Latent-Thought Compression (Stage B)
# ---------------------------------------------------------------------------

_BACKTRACK_RE = re.compile(
    r"^(?:wait\b|hmm+\b|hold on\b|let me re-?read\b|let me double[- ]?check\b|"
    r"actually,?\s+wait\b|oops\b|oh wait\b|let's think again\b|let me check again\b|"
    r"scratch that\b|no,\s+wait\b|never\s*mind\b)",
    re.I,
)

_INVARIANT_KEYWORDS = (
    "invariant",
    "edge case",
    "corner case",
    "boundary",
    "complexity",
    "o(",
    "must ",
    "guarantee",
    "constraint",
    "tie-break",
    "tie break",
    "short-circuit",
    "coalesc",
    "truncat",
    "precedence",
    "associativ",
    "conflict",
    "cycle",
    "deadlock",
    "overflow",
    "underflow",
    "empty",
    "negative",
    "zero",
    "leap",
    "tombstone",
    "snapshot",
    "occurs",
    "unify",
    "raise ",
    "valueerror",
    "keyerror",
    "zerodivisionerror",
    "assert",
    "return ",
    "dp[",
    "heap",
    "stack",
    "queue",
    "b-tree",
    "raft",
    "mvcc",
    "ssi",
    "cdcl",
    "pratt",
)


def _strip_code_fences_in_think(text: str) -> str:
    """Remove bulky duplicate code drafts embedded inside <think> traces."""
    return re.sub(r"```[a-zA-Z0-9_-]*\n.*?```", "[draft code omitted]", text, flags=re.S)


def _split_thought_units(text: str) -> list[str]:
    """Split a raw reasoning trace into ordered logical units (paragraphs/sentences)."""
    cleaned = _strip_code_fences_in_think(text.strip())
    units: list[str] = []
    for para in re.split(r"\n{2,}", cleaned):
        para = para.strip()
        if not para:
            continue
        if len(para) <= 280:
            units.append(para)
        else:
            # Break long paragraph into sentences / bullet lines
            for line in para.splitlines():
                line = line.strip()
                if not line:
                    continue
                if len(line) <= 240:
                    units.append(line)
                else:
                    sents = re.split(r"(?<=[.!?])\s+", line)
                    for s in sents:
                        s = s.strip()
                        if s:
                            units.append(s)
    return units


def _score_thought_unit(unit: str, idx: int, total: int) -> float:
    """Score a reasoning unit for algorithmic invariant density vs redundant chatter."""
    low = unit.lower()
    if _BACKTRACK_RE.search(unit):
        return -2.0
    if unit == "[draft code omitted]":
        return -5.0
    score = 0.0
    # Positional anchors: opening problem decomposition + core invariants + closing verification
    if idx < 3:
        score += 4.0
    elif idx < max(4, int(total * 0.12)):
        score += 1.8
    if idx >= int(total * 0.85):
        score += 1.2
    # Invariant / spec / complexity signals
    kw_hits = sum(1 for kw in _INVARIANT_KEYWORDS if kw in low)
    score += min(6.0, kw_hits * 1.4)
    # Structured bullets / numbered steps carry compact high signal
    if re.match(r"^(?:[-*]|\d+[.)])\s+", unit):
        score += 1.0
    # Mild penalty for overly chatty rhetorical filler
    filler_hits = sum(
        1
        for f in ("let's see", "i think maybe", "probably", "just to be sure", "let me trace")
        if f in low
    )
    score -= filler_hits * 0.8
    # Prefer compact information-dense units over sprawling run-ons
    if 30 <= len(unit) <= 220:
        score += 0.6
    elif len(unit) > 360:
        score -= 0.7
    return score


def _extract_code_invariants(code: str, entry_fn: str) -> list[str]:
    """Extract compact structural invariants from verified code to anchor short traces."""
    invariants: list[str] = []
    if entry_fn:
        invariants.append(f"- Entrypoint `{entry_fn}` preserves exact signature and return schema.")
    defs = re.findall(r"^\s*def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)", code, flags=re.M)
    if len(defs) > 1:
        helpers = ", ".join(name for name, _ in defs[1:6])
        invariants.append(f"- Helper decomposition: {helpers}.")
    raises = sorted(set(re.findall(r"raise\s+([A-Za-z_][A-Za-z0-9_]*)", code)))
    if raises:
        invariants.append(f"- Explicit error guards: raises {', '.join(raises)} on invalid inputs.")
    return invariants


def compress_reasoning_trace(
    raw_reasoning: str,
    *,
    verified_code: str = "",
    entry_fn: str = "",
    min_chars: int = DEFAULT_MIN_THINK_CHARS,
    max_chars: int = DEFAULT_MAX_THINK_CHARS,
) -> dict[str, Any]:
    """Compress a verbose passing reasoning trace into a concise 1.5K–3.5K invariant-preserving `<think>`.

    Guarantees:
      - Never exceeds `max_chars` (hard cap).
      - Deduplicates repeated sentences and strips backtracking filler.
      - Preserves original logical ordering of selected invariant-bearing units.
      - Computes exact compression statistics (`raw_chars`, `compressed_chars`, `compression_ratio`).
    """
    raw_reasoning = (raw_reasoning or "").strip()
    raw_chars = len(raw_reasoning)

    units = _split_thought_units(raw_reasoning)
    # Deduplicate near-identical lines while preserving order
    deduped: list[str] = []
    seen_norm: set[str] = set()
    for u in units:
        norm = re.sub(r"\s+", " ", u.lower()).strip()
        if len(norm) < 4 or norm in seen_norm:
            continue
        seen_norm.add(norm)
        deduped.append(u)

    if not deduped:
        # Synthesize compact invariant plan from verified code when reasoning was empty
        inv_lines = _extract_code_invariants(verified_code, entry_fn)
        compressed = "\n".join(inv_lines) if inv_lines else "Plan: implement specification directly and verify invariants."
        compressed = compressed[:max_chars]
        return {
            "compressed_think": compressed,
            "raw_chars": raw_chars,
            "compressed_chars": len(compressed),
            "compression_ratio": round(len(compressed) / max(1, raw_chars), 4),
            "kept_units": len(inv_lines),
            "total_units": 0,
        }

    # Filter out explicit backtracking units unless needed
    non_backtrack = [u for u in deduped if not _BACKTRACK_RE.search(u) and u != "[draft code omitted]"]
    candidates = non_backtrack if non_backtrack else deduped

    joined_clean = "\n".join(candidates)
    if len(joined_clean) <= max_chars:
        compressed = joined_clean
        kept_count = len(candidates)
    else:
        # Score units and greedily select top invariant-bearing units up to target budget
        target_chars = min(max_chars, max(min_chars, int(max_chars * 0.85)))
        scored = [
            (_score_thought_unit(u, i, len(candidates)), i, u)
            for i, u in enumerate(candidates)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        picked_indices: list[int] = []
        acc_len = 0
        for sc, idx, u in scored:
            if sc <= -1.5 and acc_len >= min_chars:
                continue
            add_len = len(u) + (1 if picked_indices else 0)
            if acc_len + add_len <= target_chars:
                picked_indices.append(idx)
                acc_len += add_len
            elif acc_len < min_chars and acc_len + add_len <= max_chars:
                picked_indices.append(idx)
                acc_len += add_len
            if acc_len >= max_chars:
                break
        picked_indices.sort()
        compressed = "\n".join(candidates[i] for i in picked_indices)
        if len(compressed) > max_chars:
            compressed = compressed[: max_chars - 3].rstrip() + "..."
        kept_count = len(picked_indices)

    return {
        "compressed_think": compressed,
        "raw_chars": raw_chars,
        "compressed_chars": len(compressed),
        "compression_ratio": round(len(compressed) / max(1, raw_chars), 4),
        "kept_units": kept_count,
        "total_units": len(deduped),
    }


def format_think_and_code(think: str, code: str) -> str:
    """Format canonical `<think>...</think>` + Python code block response."""
    think_clean = (think or "").strip()
    code_clean = (code or "").strip()
    if think_clean:
        return f"<think>\n{think_clean}\n</think>\n\n```python\n{code_clean}\n```"
    return f"```python\n{code_clean}\n```"


def build_compressed_pairs(
    rollouts: list[dict[str, Any]],
    *,
    min_think_chars: int = DEFAULT_MIN_THINK_CHARS,
    max_think_chars: int = DEFAULT_MAX_THINK_CHARS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage B: Convert Stage A rollouts into Latent-Thought Compressed GRPO/DAPO pairs.

    For each task_id:
      - Groups all rollouts and computes GRPO group-relative advantages.
      - Compresses every verified passing (`all_ok=True`) rollout's reasoning trace into
        a concise 1.5K–3.5K invariant-preserving `<think>` + verified passing code (`chosen`).
      - Pairs with failing, truncated, or over-long verbose rollouts (`rejected`).
      - If a task only has passing verbose rollouts (`raw_think > max_think_chars`), creates a
        self-compression pair (`chosen`=compressed concise, `rejected`=uncompressed verbose)
        with exact GRPO/DAPO concise-bonus margin (`+0.2`).
    """
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        tid = str(r.get("task_id") or "")
        if not tid:
            continue
        by_task.setdefault(tid, []).append(r)

    pairs: list[dict[str, Any]] = []
    seen_pair_keys: set[str] = set()
    n_pass_rollouts = 0
    n_fail_rollouts = 0
    n_trunc_rollouts = 0
    compression_ratios: list[float] = []

    for tid, group in sorted(by_task.items()):
        # Ensure every rollout has explicit GRPO/DAPO reward populated
        scored_group: list[dict[str, Any]] = []
        for r in group:
            raw_think = str(r.get("reasoning") or "")
            all_ok = bool(r.get("all_ok"))
            truncated = bool(r.get("truncated"))
            n_pass_rollouts += int(all_ok)
            n_fail_rollouts += int(not all_ok)
            n_trunc_rollouts += int(truncated)
            rw = compute_grpo_dapo_reward(
                all_ok=all_ok,
                truncated=truncated,
                think_chars=len(raw_think),
                concise_min_chars=DEFAULT_CONCISE_MIN_CHARS,
                concise_max_chars=max_think_chars,
            )
            scored_group.append({**r, "_raw_reward_info": rw})

        raw_rewards = [g["_raw_reward_info"]["reward"] for g in scored_group]
        group_advs = compute_group_advantages(raw_rewards)
        for g, adv in zip(scored_group, group_advs):
            g["_group_adv"] = adv

        passing = [g for g in scored_group if g.get("all_ok")]
        if not passing:
            continue
        failing_or_trunc = [g for g in scored_group if (not g.get("all_ok")) or g.get("truncated")]
        # Prefer truncated/failing rollouts sorted by lowest reward first
        failing_or_trunc.sort(key=lambda x: (x["_raw_reward_info"]["reward"], -len(str(x.get("reasoning") or ""))))

        for p_item in passing:
            code = str(p_item.get("extracted_code") or "").strip()
            if not code:
                code = extract_python_code(str(p_item.get("content") or ""), str(p_item.get("entry_fn") or ""))
            if not code:
                continue
            comp = compress_reasoning_trace(
                str(p_item.get("reasoning") or ""),
                verified_code=code,
                entry_fn=str(p_item.get("entry_fn") or ""),
                min_chars=min_think_chars,
                max_chars=max_think_chars,
            )
            compression_ratios.append(comp["compression_ratio"])
            chosen_text = format_think_and_code(comp["compressed_think"], code)
            chosen_rw = compute_grpo_dapo_reward(
                all_ok=True,
                truncated=False,
                think_chars=comp["compressed_chars"],
                concise_min_chars=DEFAULT_CONCISE_MIN_CHARS,
                concise_max_chars=max_think_chars,
            )

            # Build rejected candidates: failing/truncated rollouts, OR over-long verbose version of self
            rejected_candidates: list[tuple[str, dict[str, Any], str]] = []
            for rej in failing_or_trunc[:2]:
                rej_think = str(rej.get("reasoning") or "")
                rej_code = str(rej.get("extracted_code") or rej.get("content") or "")
                rej_text = format_think_and_code(rej_think, rej_code) if rej_think else rej_code
                rej_kind = "truncated" if rej.get("truncated") else "failed_tests"
                rejected_candidates.append((rej_text, rej["_raw_reward_info"], rej_kind))

            raw_think = str(p_item.get("reasoning") or "")
            if len(raw_think) > max_think_chars:
                verbose_text = format_think_and_code(raw_think, code)
                rejected_candidates.append((verbose_text, p_item["_raw_reward_info"], "overlong_verbose"))

            for rej_text, rej_rw, rej_kind in rejected_candidates:
                if not rej_text.strip() or rej_text.strip() == chosen_text.strip():
                    continue
                margin = round(chosen_rw["reward"] - rej_rw["reward"], 4)
                if margin <= 0.0:
                    continue
                pair_hash = hashlib.sha256(
                    f"{tid}||{chosen_text[:256]}||{rej_text[:256]}".encode("utf-8", "replace")
                ).hexdigest()[:16]
                if pair_hash in seen_pair_keys:
                    continue
                seen_pair_keys.add(pair_hash)
                # Bounded positive training weight combining reward margin + concise bonus
                reward_weight = round(max(0.25, min(2.0, margin)), 4)
                pairs.append(
                    {
                        "pair_id": f"v3_{tid}_{pair_hash}",
                        "task_id": tid,
                        "source": str(p_item.get("source") or "v3_rollout"),
                        "bucket": str(p_item.get("bucket") or "coding"),
                        "entry_fn": str(p_item.get("entry_fn") or ""),
                        "gear": int(p_item.get("gear") or 2),
                        "rejected_kind": rej_kind,
                        "prompt": str(p_item.get("prompt") or ""),
                        "chosen": chosen_text,
                        "rejected": rej_text,
                        "chosen_reward": chosen_rw["reward"],
                        "rejected_reward": rej_rw["reward"],
                        "reward_margin": margin,
                        "reward_weight": reward_weight,
                        "grpo_advantage": p_item["_group_adv"],
                        "raw_think_chars": comp["raw_chars"],
                        "compressed_think_chars": comp["compressed_chars"],
                        "compression_ratio": comp["compression_ratio"],
                        "verified": True,
                        "wrong_accepted": False,
                    }
                )

    summary = {
        "tasks_seen": len(by_task),
        "rollouts_total": len(rollouts),
        "rollouts_pass": n_pass_rollouts,
        "rollouts_fail": n_fail_rollouts,
        "rollouts_truncated": n_trunc_rollouts,
        "pairs_generated": len(pairs),
        "mean_compression_ratio": round(
            sum(compression_ratios) / max(1, len(compression_ratios)), 4
        ),
    }
    return pairs, summary


# ---------------------------------------------------------------------------
# Stage A: Live CERE Rollout Driver
# ---------------------------------------------------------------------------

def load_task_suite(
    tasks_file: Path = FRONTIER_JSON,
    include_synthetic: bool = True,
) -> list[dict[str, Any]]:
    """Load hard_frontier_tasks.json plus optional synthetic algorithmic/systems tasks."""
    tasks: list[dict[str, Any]] = []
    if tasks_file.is_file():
        raw = json.loads(tasks_file.read_text(encoding="utf-8"))
        items = raw.get("tasks", []) if isinstance(raw, dict) else raw
        for t in items:
            if isinstance(t, dict) and t.get("task_id") and t.get("prompt"):
                tasks.append({**t, "source": "hard_frontier"})
    if include_synthetic:
        for st in SYNTHETIC_TASKS:
            tasks.append({**st, "source": "synthetic_systems"})
    return tasks


def query_cere_rollout(
    *,
    host: str,
    port: int,
    prompt: str,
    gear: int,
    budget: int,
    system_effort: str,
    temperature: float = 0.2,
    timeout_s: float = 360.0,
) -> dict[str, Any]:
    """Query a live CERE OpenAI-compatible endpoint with `X-Cere-Loop-Gear` header."""
    sys_msg = SYSTEM_PROMPTS.get(system_effort, SYSTEM_PROMPTS["medium"])
    body = {
        "model": "Qwen3.8-Flash-Next",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": int(budget),
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Cere-Loop-Gear": str(int(gear)),
            "X-Cere-System-Effort": system_effort,
        },
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    # Handle inline <think>...</think> if server didn't split reasoning_content
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.S)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2).strip()
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": round(wall_s, 3),
    }


def run_stage_a_rollout(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage A live CERE rollouts + isolated Python test verification."""
    tasks = load_task_suite(args.tasks_file, include_synthetic=not args.no_synthetic)
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rollouts: list[dict[str, Any]] = []
    passed = 0
    truncated_cnt = 0

    print(
        f"[stage-a rollout] endpoint=http://{args.host}:{args.port} gear={args.gear} "
        f"budget={args.budget} effort={args.system_effort} tasks={len(tasks)} "
        f"samples={args.samples_per_task}",
        flush=True,
    )
    with args.out.open("a" if args.append else "w", encoding="utf-8") as fout:
        for ti, task in enumerate(tasks):
            user_prompt = (
                str(task["prompt"]).strip()
                + "\n\nProvide ONLY the complete Python implementation in a single ```python code block."
            )
            entry_fn = str(task.get("entry_fn") or "")
            vis_tests = str(task.get("visible_tests") or "")
            hid_tests = str(task.get("hidden_tests") or "")
            for s_idx in range(args.samples_per_task):
                temp = args.temperature if s_idx > 0 else args.first_sample_temp
                try:
                    res = query_cere_rollout(
                        host=args.host,
                        port=args.port,
                        prompt=user_prompt,
                        gear=args.gear,
                        budget=args.budget,
                        system_effort=args.system_effort,
                        temperature=temp,
                    )
                except Exception as exc:
                    res = {
                        "content": "",
                        "reasoning": "",
                        "finish_reason": "error",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "wall_s": 0.0,
                        "error": str(exc)[:300],
                    }
                code = extract_python_code(res["content"], entry_fn)
                vis_ok, vis_err = (
                    run_python_tests_isolated(code, vis_tests, timeout_s=args.test_timeout)
                    if code
                    else (False, res.get("error", "EMPTY_CONTENT"))
                )
                all_ok, hid_err = (
                    run_python_tests_isolated(code, vis_tests + "\n" + hid_tests, timeout_s=args.test_timeout)
                    if vis_ok
                    else (False, vis_err)
                )
                truncated = res["finish_reason"] == "length"
                rw = compute_grpo_dapo_reward(
                    all_ok=all_ok,
                    truncated=truncated,
                    think_chars=len(res["reasoning"]),
                    concise_min_chars=DEFAULT_CONCISE_MIN_CHARS,
                    concise_max_chars=args.max_think_chars,
                )
                outcome_label = "pass" if all_ok else ("vis_only" if vis_ok else ("trunc" if truncated else "fail"))
                rec = {
                    "task_id": task["task_id"],
                    "source": task.get("source", "unknown"),
                    "bucket": task.get("bucket", "coding"),
                    "entry_fn": entry_fn,
                    "sample_idx": s_idx,
                    "gear": int(args.gear),
                    "budget": int(args.budget),
                    "system_effort": args.system_effort,
                    "temperature": temp,
                    "prompt": user_prompt,
                    "content": res["content"],
                    "reasoning": res["reasoning"],
                    "extracted_code": code,
                    "vis_ok": vis_ok,
                    "all_ok": all_ok,
                    "truncated": truncated,
                    "finish_reason": res["finish_reason"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "think_chars": len(res["reasoning"]),
                    "wall_s": res["wall_s"],
                    "outcome_label": outcome_label,
                    "err": "" if all_ok else hid_err[:300],
                    **rw,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                rollouts.append(rec)
                passed += int(all_ok)
                truncated_cnt += int(truncated)
                print(
                    f"  [{ti+1:02d}/{len(tasks)} s={s_idx}] {task['task_id']:30s} {outcome_label:8s} "
                    f"r={rw['reward']:+.2f} tok={res['completion_tokens']:5d} think={len(res['reasoning']):5d}c "
                    f"wall={res['wall_s']:5.1f}s",
                    flush=True,
                )
    return {
        "stage": "rollout",
        "out": str(args.out),
        "total_rollouts": len(rollouts),
        "passed": passed,
        "truncated": truncated_cnt,
    }


def run_stage_b_compress(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage B Latent-Thought Compression & GRPO/DAPO pair construction."""
    rollouts: list[dict[str, Any]] = []
    if args.out.is_file():
        with args.out.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rollouts.append(json.loads(line))
                except Exception:
                    continue
    pairs, summary = build_compressed_pairs(
        rollouts,
        min_think_chars=args.min_think_chars,
        max_think_chars=args.max_think_chars,
    )
    args.compressed_out.parent.mkdir(parents=True, exist_ok=True)
    with args.compressed_out.open("w", encoding="utf-8") as fout:
        for p in pairs:
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary["stage"] = "compress"
    summary["rollouts_in"] = str(args.out)
    summary["compressed_out"] = str(args.compressed_out)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pillar 1: Stage A (CERE Rollout) & Stage B (Latent-Thought Compression) for Coder-v3"
    )
    ap.add_argument("--stage", choices=["rollout", "compress", "all"], default="all")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18319)
    ap.add_argument("--gear", type=int, choices=[2, 3], default=2)
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--system-effort", choices=["medium", "high"], default="medium")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--first-sample-temp", type=float, default=0.0)
    ap.add_argument("--samples-per-task", type=int, default=2)
    ap.add_argument("--test-timeout", type=float, default=10.0)
    ap.add_argument("--tasks-file", type=Path, default=FRONTIER_JSON)
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_ROLLOUTS_OUT)
    ap.add_argument("--compressed-out", type=Path, default=DEFAULT_COMPRESSED_OUT)
    ap.add_argument("--min-think-chars", type=int, default=DEFAULT_MIN_THINK_CHARS)
    ap.add_argument("--max-think-chars", type=int, default=DEFAULT_MAX_THINK_CHARS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.stage in ("rollout", "all"):
        res_a = run_stage_a_rollout(args)
        print(json.dumps(res_a, indent=2), flush=True)
    if args.stage in ("compress", "all"):
        run_stage_b_compress(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
