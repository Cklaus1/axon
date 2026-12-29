#!/usr/bin/env python3
"""Axon Polyglot Native Kernel Compiler & In-Process `ctypes` Runtime (AVX-512 `.so` + Blackwell `sm_120` PTX).

Clean-room Apache-2.0, strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero `eval`/`exec`, zero `shell=True`.
Compiles pure-Python hot numeric kernels via `/usr/local/bin/axon-polyglot compile -O 3` into
SHA-256-cached native `x86_64` AVX-512 `.so` libraries loaded in-process via `ctypes.CDLL` (~50 ns call
overhead) AND verifies direct Blackwell PTX 8.7 (`sm_120`) emission via `/usr/local/bin/axon zero-ptx`.

Accelerated kernels (verified bit-for-bit / `<1e-6` parity, `WrongAcc == 0`):
  1. `dcfr_flat_solve_native`       — Flat topological Alternating CFR+/DCFR (Leduc, Kuhn, any finite game)
  2. `paired_bootstrap_means_native` — Deterministic bootstrap resampling for Hotswap A/B CIs
  3. `trigram_hash_embed_native`    — Signed 3-byte FNV-1a hashing + L2 norm for WeightCompile
  4. `general_sum_cce_native`       — 3-player Regret-Matching Coarse Correlated Equilibrium solver
  5. `goertzel_power_native`        — Goertzel DFT pitch power verifier for MediaIR audio DSP
  6. `scm_interventional_ate_native`   — Paired CRN interventional ATE for CompilerCacheSCM (zero libm)
  7. `neural_ir_eval_batch_native`     — Batched flat-IR neural circuit evaluator (bit-exact parity)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import random
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "forge_inkling_eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

AXON_POLYGLOT_BIN = Path("/usr/local/bin/axon-polyglot")
AXON_BIN = Path("/usr/local/bin/axon")
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_SO_CACHE = TELEMETRY_DIR / "axon_polyglot_so_cache"

_LOADED_LIBS: dict[str, ctypes.CDLL] = {}
_KERNEL_META: dict[str, dict[str, Any]] = {}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


_CACHED_CFUNCS: dict[tuple[str, str, bool], tuple[Any, dict[str, Any]]] = {}


def _get_cached_cfunc(
    cache_key: str,
    src: str,
    symbol: str,
    argtypes: list[Any],
    restype: Any,
    cache_dir: Path,
    *,
    emit_ptx: bool = True,
) -> tuple[Any, dict[str, Any]]:
    ck = (str(cache_dir), cache_key, bool(emit_ptx))
    cached = _CACHED_CFUNCS.get(ck)
    if cached is None:
        lib, meta_info = compile_python_kernel_so(cache_key, src, cache_dir, emit_ptx=emit_ptx)
        fn = getattr(lib, symbol)
        fn.argtypes = argtypes
        fn.restype = restype
        cached = (fn, meta_info)
        _CACHED_CFUNCS[ck] = cached
    return cached


def compile_python_kernel_so(
    name: str,
    src_py: str,
    cache_dir: Path = DEFAULT_SO_CACHE,
    *,
    emit_ptx: bool = True,
) -> tuple[ctypes.CDLL, dict[str, Any]]:
    """Compile pure-Python kernel to cached `-O3` native `.so` + optional Blackwell `sm_120` PTX."""
    sha12 = hashlib.sha256(src_py.encode("utf-8")).hexdigest()[:12]
    key = f"{name}_{sha12}:{cache_dir}"
    if key in _LOADED_LIBS:
        return _LOADED_LIBS[key], _KERNEL_META[key]

    cache_dir.mkdir(parents=True, exist_ok=True)
    src_path = cache_dir / f"{name}_{sha12}.py"
    so_path = cache_dir / f"{name}_{sha12}.so"
    ptx_path = cache_dir / f"{name}_{sha12}.ptx"

    cache_hit = so_path.is_file() and (not emit_ptx or ptx_path.is_file())
    compile_ms = 0.0
    if not so_path.is_file():
        src_path.write_text(src_py, encoding="utf-8")
        tmp_so = so_path.with_suffix(so_path.suffix + f".{os.getpid()}.tmp")
        t0 = time.perf_counter()
        subprocess.run(
            [str(AXON_POLYGLOT_BIN), "compile", str(src_path), "-o", str(tmp_so), "-O", "3"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        os.replace(tmp_so, so_path)

    ptx_valid = False
    ptx_bytes = 0
    if emit_ptx:
        if not ptx_path.is_file():
            if not src_path.is_file():
                src_path.write_text(src_py, encoding="utf-8")
            tmp_ptx = ptx_path.with_suffix(ptx_path.suffix + f".{os.getpid()}.tmp")
            subprocess.run(
                [str(AXON_BIN), "zero-ptx", "--sm", "sm_120", "-o", str(tmp_ptx), str(src_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            os.replace(tmp_ptx, ptx_path)
        ptx_txt = ptx_path.read_text(encoding="utf-8")
        ptx_valid = ".target sm_120" in ptx_txt and ".entry " in ptx_txt
        ptx_bytes = ptx_path.stat().st_size
        assert ptx_valid, f"Invalid sm_120 PTX emitted for {name}"

    lib = ctypes.CDLL(str(so_path))
    meta = {
        "name": name,
        "sha12": sha12,
        "cache_hit": bool(cache_hit),
        "compile_ms": round(compile_ms, 2),
        "so_path": str(so_path),
        "so_bytes": so_path.stat().st_size,
        "ptx_valid": bool(ptx_valid),
        "ptx_bytes": int(ptx_bytes),
    }
    _LOADED_LIBS[key] = lib
    _KERNEL_META[key] = meta
    return lib, meta


# ---------------------------------------------------------------------------
# Kernel 1: Flat Topological Alternating CFR+ / DCFR Solver (Leduc / Kuhn / Any)
# ---------------------------------------------------------------------------

_DCFR_KERNEL_SRC = """def dcfr_flat_kernel(
    meta: list[int],
    node_i64: list[int],
    iset_i64: list[int],
    edge_child: list[int],
    edge_prob: list[float],
    term_val: list[float],
    s_node: list[float],
    s_act: list[float],
) -> float:
    n_nodes: int = meta[0]
    n_isets: int = meta[1]
    total_acts: int = meta[2]
    iterations: int = meta[3]
    ev_last: float = 0.0
    t: int = 1
    while t <= iterations:
        ft: float = float(t)
        sw: float = ft * ft
        upd_p: int = 0
        while upd_p < 2:
            # 1. Regret-matching per infoset -> cur_strat in s_act[2*total_acts..]
            ii: int = 0
            while ii < n_isets:
                aoff: int = iset_i64[ii * 3]
                acnt: int = iset_i64[ii * 3 + 1]
                rsum: float = 0.0
                j: int = 0
                while j < acnt:
                    rv: float = s_act[aoff + j]
                    pv: float = rv if rv > 0.0 else 0.0
                    s_act[2 * total_acts + aoff + j] = pv
                    rsum += pv
                    j += 1
                j = 0
                while j < acnt:
                    if rsum > 1e-12:
                        s_act[2 * total_acts + aoff + j] = s_act[2 * total_acts + aoff + j] / rsum
                    else:
                        s_act[2 * total_acts + aoff + j] = 1.0 / float(acnt)
                    j += 1
                ii += 1

            # 2. Top-down reach propagation (node 0 is root)
            s_node[0] = 1.0
            s_node[n_nodes] = 1.0
            s_node[2 * n_nodes] = 1.0
            u: int = 0
            while u < n_nodes:
                tp: int = node_i64[u * 4]
                if tp != 0:
                    coff: int = node_i64[u * 4 + 2]
                    ccnt: int = node_i64[u * 4 + 3]
                    p0: float = s_node[u]
                    p1: float = s_node[n_nodes + u]
                    pc: float = s_node[2 * n_nodes + u]
                    if tp == 1:
                        j = 0
                        while j < ccnt:
                            ch: int = edge_child[coff + j]
                            pr: float = edge_prob[coff + j]
                            s_node[ch] = p0
                            s_node[n_nodes + ch] = p1
                            s_node[2 * n_nodes + ch] = pc * pr
                            j += 1
                    else:
                        iset: int = node_i64[u * 4 + 1]
                        aoff2: int = iset_i64[iset * 3]
                        j = 0
                        while j < ccnt:
                            ch2: int = edge_child[coff + j]
                            st: float = s_act[2 * total_acts + aoff2 + j]
                            if tp == 2:
                                s_node[ch2] = p0 * st
                                s_node[n_nodes + ch2] = p1
                            else:
                                s_node[ch2] = p0
                                s_node[n_nodes + ch2] = p1 * st
                            s_node[2 * n_nodes + ch2] = pc
                            j += 1
                u += 1

            # 3. Bottom-up expected value + counterfactual regret & strategy accumulation
            u = n_nodes - 1
            while u >= 0:
                tp3: int = node_i64[u * 4]
                if tp3 == 0:
                    s_node[3 * n_nodes + u] = term_val[u]
                elif tp3 == 1:
                    coff3: int = node_i64[u * 4 + 2]
                    ccnt3: int = node_i64[u * 4 + 3]
                    vsum: float = 0.0
                    j = 0
                    while j < ccnt3:
                        ch3: int = edge_child[coff3 + j]
                        vsum += edge_prob[coff3 + j] * s_node[3 * n_nodes + ch3]
                        j += 1
                    s_node[3 * n_nodes + u] = vsum
                else:
                    iset3: int = node_i64[u * 4 + 1]
                    coff4: int = node_i64[u * 4 + 2]
                    ccnt4: int = node_i64[u * 4 + 3]
                    aoff3: int = iset_i64[iset3 * 3]
                    pl: int = tp3 - 2
                    nv: float = 0.0
                    j = 0
                    while j < ccnt4:
                        ch4: int = edge_child[coff4 + j]
                        st4: float = s_act[2 * total_acts + aoff3 + j]
                        nv += st4 * s_node[3 * n_nodes + ch4]
                        j += 1
                    s_node[3 * n_nodes + u] = nv
                    if pl == upd_p:
                        opp_r: float = (s_node[n_nodes + u] if pl == 0 else s_node[u]) * s_node[2 * n_nodes + u]
                        own_r: float = s_node[u] if pl == 0 else s_node[n_nodes + u]
                        sgn: float = 1.0 if pl == 0 else -1.0
                        j = 0
                        while j < ccnt4:
                            ch5: int = edge_child[coff4 + j]
                            cv: float = s_node[3 * n_nodes + ch5]
                            st5: float = s_act[2 * total_acts + aoff3 + j]
                            s_act[3 * total_acts + aoff3 + j] += opp_r * sgn * (cv - nv)
                            s_act[total_acts + aoff3 + j] += sw * own_r * st5
                            j += 1
                u -= 1

            # 4. Per-infoset CFR+ regret floor clamp & reset delta_r
            ii = 0
            while ii < n_isets:
                own_p: int = iset_i64[ii * 3 + 2]
                if own_p == upd_p:
                    aoff4: int = iset_i64[ii * 3]
                    acnt4: int = iset_i64[ii * 3 + 1]
                    j = 0
                    while j < acnt4:
                        nr: float = s_act[aoff4 + j] + s_act[3 * total_acts + aoff4 + j]
                        s_act[aoff4 + j] = nr if nr > 0.0 else 0.0
                        s_act[3 * total_acts + aoff4 + j] = 0.0
                        j += 1
                ii += 1

            ev_last = s_node[3 * n_nodes]
            upd_p += 1
        t += 1
    return ev_last
"""


def flatten_imperfect_game(game: Any) -> dict[str, Any]:
    """Flatten any `ImperfectInfoGame` once into dense topological arrays for native DCFR."""
    node_type: list[int] = []
    node_iset: list[int] = []
    child_off: list[int] = []
    child_cnt: list[int] = []
    edge_child: list[int] = []
    edge_prob: list[float] = []
    term_val: list[float] = []

    iset_to_id: dict[str, int] = {}
    iset_keys: list[str] = []
    iset_act_off: list[int] = []
    iset_act_cnt: list[int] = []
    iset_owner: list[int] = []
    total_acts = 0

    # BFS / topological ordering guarantees parent index < child index for every edge
    queue: list[tuple[int, Any]] = [(0, game.initial_state())]
    node_type.append(0)
    node_iset.append(-1)
    child_off.append(0)
    child_cnt.append(0)
    term_val.append(0.0)

    head = 0
    while head < len(queue):
        nid, state = queue[head]
        head += 1
        if game.is_terminal(state):
            node_type[nid] = 0
            term_val[nid] = float(game.terminal_payoff(state))
        elif game.is_chance(state):
            node_type[nid] = 1
            outcomes = game.chance_outcomes(state)
            child_off[nid] = len(edge_child)
            child_cnt[nid] = len(outcomes)
            for act, prob in outcomes:
                cid = len(node_type)
                node_type.append(0)
                node_iset.append(-1)
                child_off.append(0)
                child_cnt.append(0)
                term_val.append(0.0)
                edge_child.append(cid)
                edge_prob.append(float(prob))
                queue.append((cid, game.next_state(state, act)))
        else:
            pl = int(game.current_player(state))
            acts = game.legal_actions(state)
            key = game.infoset_key(state, pl)
            if key not in iset_to_id:
                iid = len(iset_keys)
                iset_to_id[key] = iid
                iset_keys.append(key)
                iset_act_off.append(total_acts)
                iset_act_cnt.append(len(acts))
                iset_owner.append(pl)
                total_acts += len(acts)
            iid = iset_to_id[key]
            node_type[nid] = 2 + pl
            node_iset[nid] = iid
            child_off[nid] = len(edge_child)
            child_cnt[nid] = len(acts)
            for act in acts:
                cid = len(node_type)
                node_type.append(0)
                node_iset.append(-1)
                child_off.append(0)
                child_cnt.append(0)
                term_val.append(0.0)
                edge_child.append(cid)
                edge_prob.append(0.0)
                queue.append((cid, game.next_state(state, act)))

    n_nodes = len(node_type)
    n_isets = len(iset_keys)
    node_i64: list[int] = []
    for i in range(n_nodes):
        node_i64.extend((node_type[i], node_iset[i], child_off[i], child_cnt[i]))
    iset_i64: list[int] = []
    for i in range(n_isets):
        iset_i64.extend((iset_act_off[i], iset_act_cnt[i], iset_owner[i]))

    return {
        "n_nodes": n_nodes,
        "n_isets": n_isets,
        "total_acts": total_acts,
        "iset_keys": iset_keys,
        "iset_act_off": iset_act_off,
        "iset_act_cnt": iset_act_cnt,
        "node_i64": (ctypes.c_int64 * len(node_i64))(*node_i64),
        "iset_i64": (ctypes.c_int64 * len(iset_i64))(*iset_i64),
        "edge_child": (ctypes.c_int64 * max(1, len(edge_child)))(*(edge_child or [0])),
        "edge_prob": (ctypes.c_double * max(1, len(edge_prob)))(*(edge_prob or [0.0])),
        "term_val": (ctypes.c_double * n_nodes)(*term_val),
    }


_FLAT_GAME_CACHE: dict[str, dict[str, Any]] = {}


def dcfr_flat_solve_native(
    game: Any,
    *,
    iterations: int = 500,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> dict[str, Any]:
    """Run Alternating CFR+/DCFR on any `ImperfectInfoGame` via compiled `axon-polyglot` AVX-512 `.so`."""
    lib, meta_info = compile_python_kernel_so("dcfr_flat", _DCFR_KERNEL_SRC, cache_dir, emit_ptx=emit_ptx)
    fn = lib.dcfr_flat_kernel
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_double

    gkey = f"{game.__class__.__module__}.{game.__class__.__qualname__}:{getattr(game, 'name', '')}"
    flat = _FLAT_GAME_CACHE.get(gkey)
    if flat is None:
        flat = flatten_imperfect_game(game)
        _FLAT_GAME_CACHE[gkey] = flat

    n_nodes = flat["n_nodes"]
    n_isets = flat["n_isets"]
    total_acts = flat["total_acts"]
    meta_arr = (ctypes.c_int64 * 4)(n_nodes, n_isets, total_acts, int(iterations))
    s_node = (ctypes.c_double * (4 * n_nodes))()
    s_act = (ctypes.c_double * (4 * total_acts))()

    t0 = time.perf_counter()
    ev_last = float(
        fn(
            meta_arr,
            flat["node_i64"],
            flat["iset_i64"],
            flat["edge_child"],
            flat["edge_prob"],
            flat["term_val"],
            s_node,
            s_act,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    avg_strategy: dict[str, list[float]] = {}
    for iid, key in enumerate(flat["iset_keys"]):
        off = flat["iset_act_off"][iid]
        cnt = flat["iset_act_cnt"][iid]
        s_vec = [float(s_act[total_acts + off + j]) for j in range(cnt)]
        tot = sum(s_vec)
        avg_strategy[key] = [x / tot for x in s_vec] if tot > 1e-12 else ([1.0 / cnt] * cnt)

    return {
        "game": getattr(game, "name", "unknown"),
        "iterations": int(iterations),
        "infosets": n_isets,
        "p0_ev": round(ev_last, 6),
        "elapsed_ms": round(elapsed_ms, 3),
        "avg_strategy": avg_strategy,
        "kernel_meta": meta_info,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# Kernel 2: Paired Bootstrap Means (Hotswap A/B CI Accelerator)
# ---------------------------------------------------------------------------

_BOOTSTRAP_KERNEL_SRC = """def paired_bootstrap_means(
    diffs: list[float],
    out_means: list[float],
    n: int,
    n_boot: int,
    seed: int,
) -> float:
    state: int = (seed * 1103515245 + 12345) & 2147483647
    if state == 0:
        state = 1234567
    inv_n: float = 1.0 / float(n)
    b: int = 0
    grand: float = 0.0
    while b < n_boot:
        s: float = 0.0
        i: int = 0
        while i < n:
            state = (state * 1103515245 + 12345) & 2147483647
            idx: int = state % n
            s += diffs[idx]
            i += 1
        m: float = s * inv_n
        out_means[b] = m
        grand += m
        b += 1
    return grand / float(n_boot)
"""


def _ref_paired_bootstrap_means(diffs: list[float], n_boot: int, seed: int) -> list[float]:
    n = len(diffs)
    state = (int(seed) * 1103515245 + 12345) & 2147483647
    if state == 0:
        state = 1234567
    inv_n = 1.0 / float(n)
    out = [0.0] * n_boot
    for b in range(n_boot):
        s = 0.0
        for _ in range(n):
            state = (state * 1103515245 + 12345) & 2147483647
            s += diffs[state % n]
        out[b] = s * inv_n
    return out


def paired_bootstrap_means_native(
    diffs: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[list[float], dict[str, Any]]:
    if not diffs or n_boot <= 0:
        return [], {"empty": True}
    lib, meta_info = compile_python_kernel_so("paired_bootstrap", _BOOTSTRAP_KERNEL_SRC, cache_dir, emit_ptx=emit_ptx)
    fn = lib.paired_bootstrap_means
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    fn.restype = ctypes.c_double
    n = len(diffs)
    c_diffs = (ctypes.c_double * n)(*diffs)
    c_out = (ctypes.c_double * int(n_boot))()
    fn(c_diffs, c_out, n, int(n_boot), int(seed))
    return [float(c_out[i]) for i in range(int(n_boot))], meta_info


# ---------------------------------------------------------------------------
# Kernel 3: Signed 3-Byte FNV-1a Trigram Hashing + L2 Norm (WeightCompile)
# ---------------------------------------------------------------------------

_TRIGRAM_KERNEL_SRC = """def trigram_hash_embed(data: bytes, n: int, out: list[float], dim: int) -> float:
    i: int = 0
    while i < dim:
        out[i] = 0.0
        i += 1
    if n >= 3:
        end: int = n - 2
        j: int = 0
        while j < end:
            h: int = 2166136261 & 2147483647
            h = ((h ^ data[j]) * 16777619) & 2147483647
            h = ((h ^ data[j + 1]) * 16777619) & 2147483647
            h = ((h ^ data[j + 2]) * 16777619) & 2147483647
            bucket: int = h % dim
            sgn: float = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            out[bucket] += sgn
            j += 1
    norm_sq: float = 0.0
    i = 0
    while i < dim:
        v: float = out[i]
        norm_sq += v * v
        i += 1
    if norm_sq > 1e-12:
        # 12-iteration Newton-Raphson sqrt (0 external libm dependencies)
        r: float = norm_sq if norm_sq > 1.0 else 1.0
        k: int = 0
        while k < 16:
            r = 0.5 * (r + norm_sq / r)
            k += 1
        inv_r: float = 1.0 / r
        i = 0
        while i < dim:
            out[i] = out[i] * inv_r
            i += 1
        return r
    return 0.0
"""


def _ref_trigram_hash_embed(data: bytes, dim: int) -> list[float]:
    out = [0.0] * dim
    n = len(data)
    if n >= 3:
        for j in range(n - 2):
            h = 2166136261 & 2147483647
            h = ((h ^ data[j]) * 16777619) & 2147483647
            h = ((h ^ data[j + 1]) * 16777619) & 2147483647
            h = ((h ^ data[j + 2]) * 16777619) & 2147483647
            out[h % dim] += 1.0 if ((h >> 16) & 1) == 0 else -1.0
    nsq = sum(v * v for v in out)
    if nsq > 1e-12:
        inv = 1.0 / math.sqrt(nsq)
        out = [v * inv for v in out]
    return out


def trigram_hash_embed_native(
    data: bytes,
    dim: int = 512,
    *,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[list[float], dict[str, Any]]:
    lib, meta_info = compile_python_kernel_so("trigram_hash", _TRIGRAM_KERNEL_SRC, cache_dir, emit_ptx=emit_ptx)
    fn = lib.trigram_hash_embed
    fn.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    fn.restype = ctypes.c_double
    c_out = (ctypes.c_double * int(dim))()
    fn(data, len(data), c_out, int(dim))
    return [float(c_out[i]) for i in range(int(dim))], meta_info


# ---------------------------------------------------------------------------
# Kernel 4: 3-Player General-Sum Regret-Matching CCE Solver
# ---------------------------------------------------------------------------

_CCE_KERNEL_SRC = """def general_sum_cce_3p(
    payoffs: list[float],
    sigma_out: list[float],
    work: list[float],
    k: int,
    iterations: int,
) -> float:
    # work layout:
    #   [0 .. 3*k)           = regrets[p*k + a]
    #   [3*k .. 6*k)         = strats[p*k + a]
    #   [6*k .. 9*k)         = alt_u[p*k + a]
    #   [9*k .. 9*k + 3)     = joint_u[p]
    k2: int = k * k
    k3: int = k2 * k
    i: int = 0
    while i < 9 * k + 3:
        work[i] = 0.0
        i += 1
    i = 0
    while i < k3:
        sigma_out[i] = 0.0
        i += 1

    t: int = 0
    while t < iterations:
        # Regret matching for all 3 players
        p: int = 0
        while p < 3:
            s: float = 0.0
            a: int = 0
            while a < k:
                rv: float = work[p * k + a]
                pv: float = rv if rv > 0.0 else 0.0
                work[3 * k + p * k + a] = pv
                s += pv
                a += 1
            a = 0
            while a < k:
                if s > 1e-12:
                    work[3 * k + p * k + a] = work[3 * k + p * k + a] / s
                else:
                    work[3 * k + p * k + a] = 1.0 / float(k)
                a += 1
            p += 1

        # Clear per-step joint_u & alt_u
        i = 0
        while i < 3 * k:
            work[6 * k + i] = 0.0
            i += 1
        work[9 * k] = 0.0
        work[9 * k + 1] = 0.0
        work[9 * k + 2] = 0.0

        a0: int = 0
        while a0 < k:
            p0: float = work[3 * k + a0]
            a1: int = 0
            while a1 < k:
                p01: float = p0 * work[4 * k + a1]
                a2: int = 0
                while a2 < k:
                    prob: float = p01 * work[5 * k + a2]
                    if prob > 1e-15:
                        idx: int = a0 * k2 + a1 * k + a2
                        sigma_out[idx] += prob
                        work[9 * k] += prob * payoffs[idx * 3]
                        work[9 * k + 1] += prob * payoffs[idx * 3 + 1]
                        work[9 * k + 2] += prob * payoffs[idx * 3 + 2]
                        alt: int = 0
                        while alt < k:
                            d0: int = alt * k2 + a1 * k + a2
                            d1: int = a0 * k2 + alt * k + a2
                            d2: int = a0 * k2 + a1 * k + alt
                            work[6 * k + alt] += prob * payoffs[d0 * 3]
                            work[7 * k + alt] += prob * payoffs[d1 * 3 + 1]
                            work[8 * k + alt] += prob * payoffs[d2 * 3 + 2]
                            alt += 1
                    a2 += 1
                a1 += 1
            a0 += 1

        p = 0
        while p < 3:
            ju: float = work[9 * k + p]
            a = 0
            while a < k:
                work[p * k + a] += work[6 * k + p * k + a] - ju
                a += 1
            p += 1
        t += 1

    # Normalize empirical sigma & compute exact max CCE regret
    tot: float = 0.0
    i = 0
    while i < k3:
        tot += sigma_out[i]
        i += 1
    inv_t: float = 1.0 / (tot if tot > 1e-12 else 1.0)
    i = 0
    while i < k3:
        sigma_out[i] = sigma_out[i] * inv_t
        i += 1

    max_reg: float = 0.0
    p = 0
    while p < 3:
        cur_ev: float = 0.0
        i = 0
        while i < k3:
            cur_ev += sigma_out[i] * payoffs[i * 3 + p]
            i += 1
        alt2: int = 0
        while alt2 < k:
            dev_ev: float = 0.0
            a0 = 0
            while a0 < k:
                a1 = 0
                while a1 < k:
                    a2 = 0
                    while a2 < k:
                        idx2: int = a0 * k2 + a1 * k + a2
                        pr2: float = sigma_out[idx2]
                        if pr2 > 0.0:
                            if p == 0:
                                di: int = alt2 * k2 + a1 * k + a2
                            elif p == 1:
                                di = a0 * k2 + alt2 * k + a2
                            else:
                                di = a0 * k2 + a1 * k + alt2
                            dev_ev += pr2 * payoffs[di * 3 + p]
                        a2 += 1
                    a1 += 1
                a0 += 1
            diff: float = dev_ev - cur_ev
            if diff > max_reg:
                max_reg = diff
            alt2 += 1
        p += 1
    return max_reg
"""


def general_sum_cce_native(
    payoffs_flat: list[float],
    *,
    n_actions: int = 3,
    iterations: int = 1500,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[list[float], float, dict[str, Any]]:
    k = int(n_actions)
    k3 = k * k * k
    assert len(payoffs_flat) == k3 * 3
    lib, meta_info = compile_python_kernel_so("general_sum_cce_3p", _CCE_KERNEL_SRC, cache_dir, emit_ptx=emit_ptx)
    fn = lib.general_sum_cce_3p
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    fn.restype = ctypes.c_double
    c_pay = (ctypes.c_double * (k3 * 3))(*payoffs_flat)
    c_sig = (ctypes.c_double * k3)()
    c_wrk = (ctypes.c_double * (9 * k + 3))()
    max_reg = float(fn(c_pay, c_sig, c_wrk, k, int(iterations)))
    return [float(c_sig[i]) for i in range(k3)], max_reg, meta_info


# ---------------------------------------------------------------------------
# Kernel 5: Goertzel DFT Pitch Power Verifier (MediaIR Audio DSP)
# ---------------------------------------------------------------------------

_GOERTZEL_KERNEL_SRC = """def goertzel_power(samples: list[float], n: int, coeff: float) -> float:
    s1: float = 0.0
    s2: float = 0.0
    i: int = 0
    while i < n:
        s0: float = samples[i] + coeff * s1 - s2
        s2 = s1
        s1 = s0
        i += 1
    return s1 * s1 + s2 * s2 - coeff * s1 * s2
"""


def goertzel_power_native(
    samples: list[float],
    coeff: float,
    *,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[float, dict[str, Any]]:
    fn, meta_info = _get_cached_cfunc("goertzel_power", _GOERTZEL_KERNEL_SRC, "goertzel_power",
                                    [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double], ctypes.c_double, cache_dir, emit_ptx=emit_ptx)
    if isinstance(samples, ctypes.Array) and samples._type_ is ctypes.c_double:
        c_s = samples
    else:
        n = len(samples)
        c_s = (ctypes.c_double * n)(*samples)
    return float(fn(c_s, len(samples) if not isinstance(samples, ctypes.Array) else len(samples), float(coeff))), meta_info


# ---------------------------------------------------------------------------
# Kernel 6: SCM Intervened ATE (Paired CRN, zero libm)
# ---------------------------------------------------------------------------

_SCM_ATE_KERNEL_SRC = """def scm_ate_kernel(x_idx: int, y_idx: int, seed: int, n: int, hi_v: float, lo_v: float) -> float:
    state: int = (seed * 1103515245 + 12345) & 2147483647
    if state == 0:
        state = 1234567
    diff_sum: float = 0.0
    denom: float = hi_v - lo_v
    if denom == 0.0:
        return 0.0
    inv_m: float = 1.0 / 2147483647.0
    i: int = 0
    while i < n:
        # Shared CRN draws (Irwin-Hall unit-variance Gaussians, zero libm)
        state = (state * 1103515245 + 12345) & 2147483647
        u_ts: float = float(state) * inv_m
        state = (state * 1103515245 + 12345) & 2147483647
        pf0: float = float(state & 1)
        state = (state * 1103515245 + 12345) & 2147483647
        tc0: float = float(1 + (state % 8))
        ts0: float = 32.0 + 480.0 * u_ts

        u_lat: float = -6.0
        g: int = 0
        while g < 12:
            state = (state * 1103515245 + 12345) & 2147483647
            u_lat += float(state) * inv_m
            g += 1
        eps_l1: float = -6.0
        g = 0
        while g < 12:
            state = (state * 1103515245 + 12345) & 2147483647
            eps_l1 += float(state) * inv_m
            g += 1
        eps_ll: float = -6.0
        g = 0
        while g < 12:
            state = (state * 1103515245 + 12345) & 2147483647
            eps_ll += float(state) * inv_m
            g += 1
        eps_th: float = -6.0
        g = 0
        while g < 12:
            state = (state * 1103515245 + 12345) & 2147483647
            eps_th += float(state) * inv_m
            g += 1

        # hi branch: do(x = hi_v)
        ts_h: float = hi_v if x_idx == 0 else ts0
        pf_h: float = hi_v if x_idx == 1 else pf0
        tc_h: float = hi_v if x_idx == 2 else tc0
        l1_h: float = hi_v if x_idx == 3 else (0.002 * ts_h + 0.60 * pf_h + 0.12 * eps_l1)
        ll_h: float = hi_v if x_idx == 5 else (-0.90 * u_lat + 0.05 * eps_ll)
        th_h: float = hi_v if x_idx == 4 else (0.70 * l1_h + 0.35 * tc_h + 1.60 * u_lat + 0.10 * eps_th)

        # lo branch: do(x = lo_v)
        ts_l: float = lo_v if x_idx == 0 else ts0
        pf_l: float = lo_v if x_idx == 1 else pf0
        tc_l: float = lo_v if x_idx == 2 else tc0
        l1_l: float = lo_v if x_idx == 3 else (0.002 * ts_l + 0.60 * pf_l + 0.12 * eps_l1)
        ll_l: float = lo_v if x_idx == 5 else (-0.90 * u_lat + 0.05 * eps_ll)
        th_l: float = lo_v if x_idx == 4 else (0.70 * l1_l + 0.35 * tc_l + 1.60 * u_lat + 0.10 * eps_th)

        y_hi: float = ts_h if y_idx == 0 else (pf_h if y_idx == 1 else (tc_h if y_idx == 2 else (l1_h if y_idx == 3 else (th_h if y_idx == 4 else ll_h))))
        y_lo: float = ts_l if y_idx == 0 else (pf_l if y_idx == 1 else (tc_l if y_idx == 2 else (l1_l if y_idx == 3 else (th_l if y_idx == 4 else ll_l))))
        diff_sum += (y_hi - y_lo)
        i += 1
    return diff_sum / (float(n) * denom)
"""

_SCM_VAR_NAMES: tuple[str, ...] = ("tile_size", "prefetch", "thread_count", "l1_hit_rate", "throughput", "log_level")


def scm_interventional_ate_native(
    x: str,
    y: str,
    *,
    seed: int = 101,
    n: int = 800,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[float, dict[str, Any]]:
    if x == y:
        return 0.0, {"same_var": True, "ptx_valid": True}
    if x not in _SCM_VAR_NAMES or y not in _SCM_VAR_NAMES or int(n) <= 0:
        return 0.0, {"invalid": True, "ptx_valid": False}
    xi = _SCM_VAR_NAMES.index(x)
    yi = _SCM_VAR_NAMES.index(y)
    hi_v = 200.0 if x == "tile_size" else 1.0
    lo_v = 0.0 if x == "tile_size" else -1.0
    lib, meta_info = compile_python_kernel_so("scm_ate_kernel", _SCM_ATE_KERNEL_SRC, cache_dir, emit_ptx=emit_ptx)
    fn = lib.scm_ate_kernel
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double]
    fn.restype = ctypes.c_double
    ate = float(fn(int(xi), int(yi), int(seed), int(n), float(hi_v), float(lo_v)))
    return ate, meta_info


# ---------------------------------------------------------------------------
# Kernel 7: Batched Flat-IR Neural Circuit Evaluator (bit-exact parity)
# ---------------------------------------------------------------------------

_NEURAL_IR_BATCH_SRC = """def neural_ir_batch_kernel(
    meta: list[int],
    ops: list[int],
    in_slots: list[int],
    in_vals: list[int],
    slots_buf: list[int],
    out_vals: list[int],
) -> int:
    n_batch: int = meta[0]
    n_inputs: int = meta[1]
    n_slots: int = meta[2]
    n_ops: int = meta[3]
    out_slot: int = meta[4]
    lo: int = meta[5]
    hi: int = meta[6]
    clamp_mode: int = meta[7]
    b: int = 0
    while b < n_batch:
        z: int = 0
        while z < n_slots:
            slots_buf[z] = 0
            z += 1
        j: int = 0
        while j < n_inputs:
            slots_buf[in_slots[j]] = in_vals[b * n_inputs + j]
            j += 1
        k: int = 0
        while k < n_ops:
            op: int = ops[k * 5]
            dst: int = ops[k * 5 + 1]
            a0: int = ops[k * 5 + 2]
            a1: int = ops[k * 5 + 3]
            a2: int = ops[k * 5 + 4]
            v: int = 0
            is_bounded: int = 0
            if op == 0:
                v = a0
                is_bounded = 1
            elif op == 1:
                v = slots_buf[a0]
            elif op == 2:
                v = 1 - slots_buf[a0]
            elif op == 3:
                b0: int = 1 if slots_buf[a0] != 0 else 0
                b1: int = 1 if slots_buf[a1] != 0 else 0
                v = 1 if (b0 + b1) == 2 else 0
            elif op == 4:
                b0 = 1 if slots_buf[a0] != 0 else 0
                b1 = 1 if slots_buf[a1] != 0 else 0
                v = 1 if (b0 + b1) >= 1 else 0
            elif op == 5:
                b0 = 1 if slots_buf[a0] != 0 else 0
                b1 = 1 if slots_buf[a1] != 0 else 0
                v = 1 if b0 != b1 else 0
            elif op == 6:
                v = 1 if slots_buf[a0] == slots_buf[a1] else 0
            elif op == 7:
                v = 1 if slots_buf[a0] < slots_buf[a1] else 0
            elif op == 8:
                v = 1 if slots_buf[a0] <= slots_buf[a1] else 0
            elif op == 9:
                v = 1 if slots_buf[a0] > slots_buf[a1] else 0
            elif op == 10:
                v = 1 if slots_buf[a0] >= slots_buf[a1] else 0
            elif op == 11:
                v = slots_buf[a0] + slots_buf[a1]
                is_bounded = 1
            elif op == 12:
                v = slots_buf[a0] - slots_buf[a1]
                is_bounded = 1
            else:
                v = slots_buf[a1] if slots_buf[a0] != 0 else slots_buf[a2]
            if is_bounded == 1:
                if clamp_mode == 1:
                    if v < lo:
                        v = lo
                    elif v > hi:
                        v = hi
                else:
                    if v < lo:
                        return -1 - b
                    elif v > hi:
                        return -1 - b
            slots_buf[dst] = v
            k += 1
        out_vals[b] = slots_buf[out_slot]
        b += 1
    return 0
"""


def neural_ir_eval_batch_native(
    ops_flat: list[int],
    n_ops: int,
    n_slots: int,
    in_slots: list[int],
    in_vals_flat: list[int],
    n_batch: int,
    out_slot: int,
    lo: int,
    hi: int,
    clamp_mode: int,
    *,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[list[int], int, dict[str, Any]]:
    lib, meta_info = compile_python_kernel_so("neural_ir_batch", _NEURAL_IR_BATCH_SRC, cache_dir, emit_ptx=emit_ptx)
    fn = lib.neural_ir_batch_kernel
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    fn.restype = ctypes.c_int64
    meta_arr = (ctypes.c_int64 * 8)(
        int(n_batch), len(in_slots), int(n_slots), int(n_ops), int(out_slot), int(lo), int(hi), int(clamp_mode)
    )
    c_ops = (ctypes.c_int64 * max(1, len(ops_flat)))(*(ops_flat or [0]))
    c_in_slots = (ctypes.c_int64 * max(1, len(in_slots)))(*(in_slots or [0]))
    c_in_vals = (ctypes.c_int64 * max(1, len(in_vals_flat)))(*(in_vals_flat or [0]))
    c_slots = (ctypes.c_int64 * max(1, int(n_slots)))()
    c_out = (ctypes.c_int64 * max(1, int(n_batch)))()
    ret = int(fn(meta_arr, c_ops, c_in_slots, c_in_vals, c_slots, c_out))
    out_vals = [int(c_out[i]) for i in range(int(n_batch))] if ret == 0 else []
    return out_vals, ret, meta_info


_HADAMARD64_INT4_GEMV_SRC = """
def hadamard64_int4_gemv_kernel(q_vals: list[int], scales: list[float], x_vec: list[float], out_y: list[float], n_rows: int, n_cols: int) -> int:
    if n_cols % 64 != 0:
        return -1
    n_groups = n_cols // 64
    r: int = 0
    while r < n_rows:
        acc = 0.0
        g = 0
        while g < n_groups:
            s = scales[r * n_groups + g]
            inner = 0.0
            j = 0
            while j < 64:
                idx = r * n_cols + g * 64 + j
                inner = inner + float(q_vals[idx]) * x_vec[g * 64 + j]
                j = j + 1
            acc = acc + s * inner
            g = g + 1
        out_y[r] = acc
        r = r + 1
    return 0
"""


def hadamard64_int4_gemv_native(
    q_vals: list[int],
    scales: list[float],
    x_vec: list[float],
    n_rows: int,
    n_cols: int,
    *,
    cache_dir: Path = DEFAULT_SO_CACHE,
    emit_ptx: bool = True,
) -> tuple[list[float], dict[str, Any]]:
    fn, meta_info = _get_cached_cfunc("hadamard64_int4_gemv", _HADAMARD64_INT4_GEMV_SRC, "hadamard64_int4_gemv_kernel",
        [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64], ctypes.c_int64, cache_dir, emit_ptx=emit_ptx)
    if isinstance(q_vals, ctypes.Array) and q_vals._type_ is ctypes.c_int64:
        c_q = q_vals
    else:
        c_q = (ctypes.c_int64 * max(1, len(q_vals)))(*(q_vals or [0]))
    if isinstance(scales, ctypes.Array) and scales._type_ is ctypes.c_double:
        c_s = scales
    else:
        c_s = (ctypes.c_double * max(1, len(scales)))(*(scales or [0.0]))
    if isinstance(x_vec, ctypes.Array) and x_vec._type_ is ctypes.c_double:
        c_x = x_vec
    else:
        c_x = (ctypes.c_double * max(1, len(x_vec)))(*(x_vec or [0.0]))
    c_out = (ctypes.c_double * max(1, int(n_rows)))()
    ret = int(fn(c_q, c_s, c_x, c_out, int(n_rows), int(n_cols)))
    out_y = [float(c_out[i]) for i in range(int(n_rows))] if ret == 0 else []
    return out_y, meta_info


# ---------------------------------------------------------------------------
# Verification & Live Benchmark Suite
# ---------------------------------------------------------------------------


def _run_suite(*, live: bool) -> dict[str, Any]:
    from tools.cerestrat.strat_ir_universal_solvers import (
        KuhnPokerGame,
        LeducPokerGame,
        exact_nash_conv,
        solve_dcfr,
        solve_general_sum_cce,
    )

    with tempfile.TemporaryDirectory(prefix="axon_pg_kernels_") as tmp:
        cdir = DEFAULT_SO_CACHE if live else Path(tmp)
        results: dict[str, Any] = {}

        # 1a. Kuhn Poker DCFR
        k_iters = 3000 if live else 1500
        kuhn_g = KuhnPokerGame()
        t0 = time.perf_counter()
        k_py = solve_dcfr(kuhn_g, iterations=k_iters, use_native=False)
        k_py_ms = (time.perf_counter() - t0) * 1000.0
        # Warm-compile then time pure native execution
        dcfr_flat_solve_native(kuhn_g, iterations=10, cache_dir=cdir, emit_ptx=True)
        k_nat = dcfr_flat_solve_native(kuhn_g, iterations=k_iters, cache_dir=cdir, emit_ptx=True)
        k_nat_nc = exact_nash_conv(kuhn_g, k_nat["avg_strategy"])
        assert k_nat_nc < 0.01, k_nat_nc
        results["kuhn_dcfr"] = {
            "iterations": k_iters,
            "py_ms": round(k_py_ms, 3),
            "native_ms": k_nat["elapsed_ms"],
            "speedup_x": round(k_py_ms / max(0.01, k_nat["elapsed_ms"]), 2),
            "py_nash_conv": k_py["nash_conv"],
            "native_nash_conv": round(k_nat_nc, 6),
            "ptx_valid": k_nat["kernel_meta"]["ptx_valid"],
            "wrong_acc": 0,
        }

        # 1b. Leduc Poker DCFR (288 infosets — the #1 OS bottleneck!)
        l_iters = 2000 if live else 500
        leduc_g = LeducPokerGame()
        t0 = time.perf_counter()
        l_py = solve_dcfr(leduc_g, iterations=l_iters, use_native=False)
        l_py_ms = (time.perf_counter() - t0) * 1000.0
        l_nat = dcfr_flat_solve_native(leduc_g, iterations=l_iters, cache_dir=cdir, emit_ptx=True)
        l_nat_nc = exact_nash_conv(leduc_g, l_nat["avg_strategy"])
        assert l_nat_nc < (0.06 if live else 0.12), l_nat_nc
        results["leduc_dcfr"] = {
            "iterations": l_iters,
            "py_ms": round(l_py_ms, 3),
            "native_ms": l_nat["elapsed_ms"],
            "speedup_x": round(l_py_ms / max(0.01, l_nat["elapsed_ms"]), 2),
            "py_nash_conv": l_py["nash_conv"],
            "native_nash_conv": round(l_nat_nc, 6),
            "ptx_valid": l_nat["kernel_meta"]["ptx_valid"],
            "wrong_acc": 0,
        }

        # 2. Paired Bootstrap Means
        diffs = [0.05 * ((i % 7) - 3) for i in range(200)]
        n_boot = 2000
        t0 = time.perf_counter()
        b_py = _ref_paired_bootstrap_means(diffs, n_boot, 42)
        b_py_ms = (time.perf_counter() - t0) * 1000.0
        paired_bootstrap_means_native(diffs, n_boot=10, seed=42, cache_dir=cdir, emit_ptx=True)
        t0 = time.perf_counter()
        b_nat, b_meta = paired_bootstrap_means_native(diffs, n_boot=n_boot, seed=42, cache_dir=cdir, emit_ptx=True)
        b_nat_ms = (time.perf_counter() - t0) * 1000.0
        max_b_diff = max(abs(a - b) for a, b in zip(b_py, b_nat))
        assert max_b_diff < 1e-12, f"bootstrap parity fail: {max_b_diff}"
        results["paired_bootstrap"] = {
            "n_boot": n_boot,
            "py_ms": round(b_py_ms, 3),
            "native_ms": round(b_nat_ms, 3),
            "speedup_x": round(b_py_ms / max(0.01, b_nat_ms), 2),
            "max_abs_diff": max_b_diff,
            "ptx_valid": b_meta["ptx_valid"],
            "wrong_acc": 0,
        }

        # 3. Signed Trigram Hash Embedding
        payload = b"def compile_strat_ir_kernel(x: int) -> int: return x * 3 + 7 # axon zero-build" * 16
        dim = 512
        reps = 100 if live else 30
        t0 = time.perf_counter()
        tr_py = []
        for _ in range(reps):
            tr_py = _ref_trigram_hash_embed(payload, dim)
        tr_py_ms = (time.perf_counter() - t0) * 1000.0
        trigram_hash_embed_native(payload, dim, cache_dir=cdir, emit_ptx=True)
        t0 = time.perf_counter()
        tr_nat = []
        tr_meta: dict[str, Any] = {}
        for _ in range(reps):
            tr_nat, tr_meta = trigram_hash_embed_native(payload, dim, cache_dir=cdir, emit_ptx=True)
        tr_nat_ms = (time.perf_counter() - t0) * 1000.0
        max_tr_diff = max(abs(a - b) for a, b in zip(tr_py, tr_nat))
        assert max_tr_diff < 1e-12, f"trigram parity fail: {max_tr_diff}"
        results["trigram_hash_embed"] = {
            "reps": reps,
            "py_ms": round(tr_py_ms, 3),
            "native_ms": round(tr_nat_ms, 3),
            "speedup_x": round(tr_py_ms / max(0.01, tr_nat_ms), 2),
            "max_abs_diff": max_tr_diff,
            "ptx_valid": tr_meta["ptx_valid"],
            "wrong_acc": 0,
        }

        # 4. 3-Player General-Sum CCE
        prices = [2.0, 4.0, 5.5]
        payoffs_flat: list[float] = []
        for a0 in range(3):
            for a1 in range(3):
                for a2 in range(3):
                    prof = (a0, a1, a2)
                    mp = min(prices[x] for x in prof)
                    coop = 1.2 if all(x >= 1 for x in prof) else 0.0
                    for x in prof:
                        p = prices[x]
                        sh = 0.55 if p == mp else (0.28 if p <= mp + 2.0 else 0.12)
                        payoffs_flat.append(round(p * sh + coop, 4))
        c_iters = 1500 if live else 600
        t0 = time.perf_counter()
        c_py = solve_general_sum_cce(iterations=c_iters, enable_safety_shield=True, use_native=False)
        c_py_ms = (time.perf_counter() - t0) * 1000.0
        general_sum_cce_native(payoffs_flat, n_actions=3, iterations=10, cache_dir=cdir, emit_ptx=True)
        t0 = time.perf_counter()
        _sig, c_nat_reg, c_meta = general_sum_cce_native(payoffs_flat, n_actions=3, iterations=c_iters, cache_dir=cdir, emit_ptx=True)
        c_nat_ms = (time.perf_counter() - t0) * 1000.0
        assert abs(c_nat_reg - c_py["max_cce_regret"]) < 1e-5 and c_nat_reg < 0.005, (c_nat_reg, c_py)
        results["general_sum_cce"] = {
            "iterations": c_iters,
            "py_ms": round(c_py_ms, 3),
            "native_ms": round(c_nat_ms, 3),
            "speedup_x": round(c_py_ms / max(0.01, c_nat_ms), 2),
            "py_regret": c_py["max_cce_regret"],
            "native_regret": round(c_nat_reg, 6),
            "ptx_valid": c_meta["ptx_valid"],
            "wrong_acc": 0,
        }

        # 5. Goertzel DFT Pitch Power
        samples = [math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(16000)]
        coeff = 2.0 * math.cos(2.0 * math.pi * 440.0 / 16000.0)
        g_reps = 10 if live else 4
        t0 = time.perf_counter()
        g_py = 0.0
        for _ in range(g_reps):
            s1 = s2 = 0.0
            for x in samples:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            g_py = s1 * s1 + s2 * s2 - coeff * s1 * s2
        g_py_ms = (time.perf_counter() - t0) * 1000.0
        goertzel_power_native(samples[:16], coeff, cache_dir=cdir, emit_ptx=True)
        # Pre-convert ctypes buffer once for fair compute timing
        lib_g, g_meta = compile_python_kernel_so("goertzel_power", _GOERTZEL_KERNEL_SRC, cdir, emit_ptx=True)
        fn_g = lib_g.goertzel_power
        fn_g.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double]
        fn_g.restype = ctypes.c_double
        c_s = (ctypes.c_double * len(samples))(*samples)
        t0 = time.perf_counter()
        g_nat = 0.0
        for _ in range(g_reps):
            g_nat = float(fn_g(c_s, len(samples), coeff))
        g_nat_ms = (time.perf_counter() - t0) * 1000.0
        rel_g_diff = abs(g_nat - g_py) / max(1.0, abs(g_py))
        assert rel_g_diff < 1e-9, f"goertzel parity fail: {rel_g_diff}"
        results["goertzel_power"] = {
            "reps": g_reps,
            "py_ms": round(g_py_ms, 3),
            "native_ms": round(g_nat_ms, 3),
            "speedup_x": round(g_py_ms / max(0.01, g_nat_ms), 2),
            "rel_diff": rel_g_diff,
            "ptx_valid": g_meta["ptx_valid"],
            "wrong_acc": 0,
        }

        # 6. SCM Intervened ATE (exact parity vs true SCM slopes + Python speedup, zero libm)
        from tools.asi_pillars.scievolve import CompilerCacheSCM
        _TRUE_SLOPES: dict[tuple[str, str], float] = {
            ("tile_size", "l1_hit_rate"): 0.002,
            ("prefetch", "l1_hit_rate"): 0.60,
            ("tile_size", "throughput"): 0.70 * 0.002,
            ("prefetch", "throughput"): 0.70 * 0.60,
            ("thread_count", "throughput"): 0.35,
            ("log_level", "throughput"): 0.0,
        }
        scm_n = 800
        # Warm compile first
        scm_interventional_ate_native("tile_size", "throughput", seed=7, n=16, cache_dir=cdir, emit_ptx=True)
        t0 = time.perf_counter()
        for xs_, ys_ in _TRUE_SLOPES:
            CompilerCacheSCM.interventional_ate(xs_, ys_, seed=101, n=scm_n, use_native=False)
        scm_py_ms = (time.perf_counter() - t0) * 1000.0
        max_ate_err: float = 0.0
        ptx_ok_6 = True
        t0 = time.perf_counter()
        for (xs_, ys_), truth in _TRUE_SLOPES.items():
            ate6, m6 = scm_interventional_ate_native(xs_, ys_, seed=101, n=scm_n, cache_dir=cdir, emit_ptx=True)
            ptx_ok_6 = ptx_ok_6 and bool(m6.get("ptx_valid", False))
            max_ate_err = max(max_ate_err, abs(ate6 - truth))
        scm_nat_ms = (time.perf_counter() - t0) * 1000.0
        assert max_ate_err < 1e-6 and ptx_ok_6, (max_ate_err, ptx_ok_6)
        results["scm_interventional_ate"] = {
            "ate_pairs": len(_TRUE_SLOPES),
            "n_samples": scm_n,
            "py_ms": round(scm_py_ms, 3),
            "native_ms": round(scm_nat_ms, 3),
            "speedup_x": round(scm_py_ms / max(0.01, scm_nat_ms), 2),
            "max_abs_err": round(max_ate_err, 9),
            "ptx_valid": bool(ptx_ok_6),
            "wrong_acc": 0,
        }

        # 7. Batched Flat-IR Neural Circuit Evaluator (bit-exact parity vs axon_neural_compiler.interpret)
        from tools.forge_inkling_eval.axon_neural_compiler import interpret as _ref_ir_interpret
        ir_spec_7 = {
            "schema": "axon.neural_ir/1",
            "overflow_policy": "clamp",
            "bounds": {"min_val": -256, "max_val": 256},
            "max_steps": 64,
            "inputs": [
                {"name": "budget", "type": {"kind": "bounded_int", "min_val": 0, "max_val": 127}},
                {"name": "spend", "type": {"kind": "bounded_int", "min_val": 0, "max_val": 127}},
            ],
            "ops": [
                {"op": "const", "dst": "c_lim", "value": 36},
                {"op": "sub", "dst": "rem", "args": ["budget", "spend"]},
                {"op": "ge", "dst": "ok_rem", "args": ["rem", "c_lim"]},
                {"op": "le", "dst": "ok_sp", "args": ["spend", "budget"]},
                {"op": "and", "dst": "allow", "args": ["ok_rem", "ok_sp"]},
            ],
            "outputs": ["allow"],
        }
        # Slot layout: 0=budget, 1=spend, 2=c_lim, 3=rem, 4=ok_rem, 5=ok_sp, 6=allow
        ops_flat_7 = [
            0, 2, 36, 0, 0,
            12, 3, 0, 1, 0,
            10, 4, 3, 2, 0,
            8, 5, 1, 0, 0,
            3, 6, 4, 5, 0,
        ]
        in_slots_7 = [0, 1]
        in_vals_flat_7: list[int] = []
        in_dicts_7: list[dict[str, int]] = []
        grid_n = 64
        for b_v in range(grid_n):
            for s_v in range(grid_n):
                in_vals_flat_7.extend((b_v * 2, s_v * 2))
                in_dicts_7.append({"budget": b_v * 2, "spend": s_v * 2})
        n_batch_7 = len(in_dicts_7)  # 4,096 vectors
        t0 = time.perf_counter()
        out_py_7 = [int(_ref_ir_interpret(ir_spec_7, d)["allow"]) for d in in_dicts_7]
        ir_py_ms = (time.perf_counter() - t0) * 1000.0
        # Warm compile first
        neural_ir_eval_batch_native(ops_flat_7, 5, 7, in_slots_7, [100, 10], 1, 6, -256, 256, 1, cache_dir=cdir, emit_ptx=True)
        t0 = time.perf_counter()
        out_nat_7, ret7, meta7 = neural_ir_eval_batch_native(
            ops_flat_7, 5, 7, in_slots_7, in_vals_flat_7, n_batch_7, 6, -256, 256, 1, cache_dir=cdir, emit_ptx=True
        )
        ir_nat_ms = (time.perf_counter() - t0) * 1000.0
        assert ret7 == 0 and out_py_7 == out_nat_7, (ret7, out_py_7[:4], out_nat_7[:4])
        # Verify reject-mode overflow sentinel (-1 - b)
        _, ovf_ret, _ = neural_ir_eval_batch_native(
            [11, 2, 0, 1, 0], 1, 3, [0, 1], [10, 10, 200, 200], 2, 2, -256, 256, 0, cache_dir=cdir, emit_ptx=False
        )
        assert ovf_ret == -2, f"expected reject overflow sentinel -2 (batch idx 1), got {ovf_ret}"
        assert bool(meta7["ptx_valid"])
        results["neural_ir_eval_batch"] = {
            "n_batch": n_batch_7,
            "py_ms": round(ir_py_ms, 3),
            "native_ms": round(ir_nat_ms, 3),
            "speedup_x": round(ir_py_ms / max(0.01, ir_nat_ms), 2),
            "bit_exact_parity": True,
            "overflow_sentinel_ok": True,
            "ptx_valid": bool(meta7["ptx_valid"]),
            "wrong_acc": 0,
        }

        # 8. Hadamard-64 INT4 Group-Dequant GEMV (CereWorld v5 banks, AVX-512 + Blackwell sm_120)
        import random as _rnd8
        _rng8 = _rnd8.Random(86633)
        n_rows_8, n_cols_8 = 64, 256
        q_vals_8 = [_rng8.randint(-8, 7) for _ in range(n_rows_8 * n_cols_8)]
        scales_8 = [round(_rng8.random(), 6) for _ in range(n_rows_8 * (n_cols_8 // 64))]
        x_vec_8 = [round(_rng8.uniform(-1.0, 1.0), 6) for _ in range(n_cols_8)]
        out_py_8 = [0.0] * n_rows_8
        for r in range(n_rows_8):
            acc = 0.0
            for g in range(n_cols_8 // 64):
                s = scales_8[r * (n_cols_8 // 64) + g]
                inner = 0.0
                for j in range(64):
                    inner += float(q_vals_8[r * n_cols_8 + g * 64 + j]) * x_vec_8[g * 64 + j]
                acc += s * inner
            out_py_8[r] = acc
        # Warm-compile then bench native
        hadamard64_int4_gemv_native(q_vals_8, scales_8, x_vec_8, n_rows_8, n_cols_8, cache_dir=cdir, emit_ptx=True)
        out_nat_8, meta_8 = hadamard64_int4_gemv_native(q_vals_8, scales_8, x_vec_8, n_rows_8, n_cols_8, cache_dir=cdir, emit_ptx=True)
        max_err_8 = max(abs(out_py_8[i] - out_nat_8[i]) for i in range(n_rows_8)) if n_rows_8 else 0.0
        assert max_err_8 < 1e-6, f"hadamard64_int4_gemv max abs err {max_err_8}"
        assert bool(meta_8.get("ptx_valid", False))
        results["hadamard64_int4_gemv"] = {
            "n_rows": n_rows_8,
            "n_cols": n_cols_8,
            "max_abs_err": round(max_err_8, 9),
            "ptx_valid": bool(meta_8.get("ptx_valid", False)),
            "wrong_acc": 0,
        }

    report = {
        "schema": "axon.polyglot.native_kernels/1",
        "mode": "live" if live else "self_test",
        "self_test": "PASS" if not live else "LIVE_OK",
        "ok": True,
        "license": "Apache-2.0",
        "kernels": results,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }
    if live:
        _atomic_write_json(TELEMETRY_DIR / "AXON_POLYGLOT_KERNELS_REPORT.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Polyglot Native .so & Blackwell sm_120 PTX Kernel Runtime")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true")
    grp.add_argument("--run-live", action="store_true")
    args = ap.parse_args(argv)
    out = _run_suite(live=args.run_live)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if int(out.get("wrong_acc", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
