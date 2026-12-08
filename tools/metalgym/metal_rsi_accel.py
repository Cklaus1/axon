#!/usr/bin/env python3
"""
Wave-2 #2: Live Python `ctypes` Bridge to Zero-LLVM `@metal` AVX2+FMA / V15 RSI Kernels (`libaxon_metal.so`).

Accelerates hot CPU RSI loops with ZERO GPU 1 load and exact `WrongAcc == 0` numerical parity:
  - `spec_decode_accept_ct(u, q, p)`     : V15 constant-time branchless spec-decode acceptance
  - `decision_head_sigmoid(w, h, bias)`  : 2x-unrolled AVX2+FMA binary latent decision head
  - `linear_logits(w_rows, bias, h)`     : AVX2+FMA multi-class linear head (`axon-small-reviewer`/`router`)
  - `batch_cosine(query, corpus)`        : AVX2+FMA batch cosine similarity (TKG / KG retrieval)
  - `topk_sae_encode(x, w_enc, b_enc, k)`: AVX2+FMA TopK-SAE encoder (`canonical_activation_sae_engine`)
  - `q4_0_gemv(packed, scales, act)`     : Q4_0 nibble unpack + AVX2+FMA dot product

Gracefully falls back to pure-Python reference implementations when `libaxon_metal.so` is not present.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import time
from typing import Any, Sequence


DEFAULT_LIB_CANDIDATES = (
    "/home/cklaus/projects/axon/target/release/libaxon_metal.so",
    "/usr/local/lib/libaxon_metal.so",
    "/home/cklaus/projects/axon/target/debug/libaxon_metal.so",
)


def _load_metal_cdll(lib_path: str | None = None) -> tuple[ctypes.CDLL | None, str | None]:
    cands = [lib_path] if lib_path else list(DEFAULT_LIB_CANDIDATES)
    for p in cands:
        if not p or not os.path.isfile(p):
            continue
        try:
            lib = ctypes.CDLL(p)
            lib.axon_metal_rsi_ready.restype = ctypes.c_int32
            if lib.axon_metal_rsi_ready() != 1:
                continue
            lib.axon_metal_spec_decode_accept_ct.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            lib.axon_metal_spec_decode_accept_ct.restype = ctypes.c_int64

            lib.axon_metal_decision_head_sigmoid_f64.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_double,
            ]
            lib.axon_metal_decision_head_sigmoid_f64.restype = ctypes.c_double

            lib.axon_metal_linear_logits_f64.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.axon_metal_linear_logits_f64.restype = ctypes.c_int32

            lib.axon_metal_batch_cosine_f64.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.axon_metal_batch_cosine_f64.restype = ctypes.c_int32

            lib.axon_metal_topk_sae_encode_f64.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.axon_metal_topk_sae_encode_f64.restype = ctypes.c_int32

            lib.axon_metal_q4_0_gemv_f64.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
            ]
            lib.axon_metal_q4_0_gemv_f64.restype = ctypes.c_double
            return lib, p
        except OSError:
            continue
    return None, None


class MetalRsiAccel:
    def __init__(self, lib_path: str | None = None):
        self._lib, self.lib_path = _load_metal_cdll(lib_path)

    @property
    def available(self) -> bool:
        return self._lib is not None

    def spec_decode_accept_ct(self, u_scaled: int, q_scaled: int, p_scaled: int) -> int:
        if self._lib is not None:
            res = int(self._lib.axon_metal_spec_decode_accept_ct(int(u_scaled), int(q_scaled), int(p_scaled)))
            if res >= 0:
                return res
        return 1 if int(u_scaled) * int(q_scaled) <= int(p_scaled) else 0

    def decision_head_sigmoid(self, w: Sequence[float], h: Sequence[float], bias: float = 0.0) -> float:
        n = min(len(w), len(h))
        if self._lib is not None and n > 0:
            arr_t = ctypes.c_double * n
            cw = arr_t(*w[:n])
            ch = arr_t(*h[:n])
            val = float(self._lib.axon_metal_decision_head_sigmoid_f64(cw, ch, n, float(bias)))
            if math.isfinite(val):
                return val
        dot = sum(float(w[i]) * float(h[i]) for i in range(n)) + float(bias)
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, dot))))

    def linear_logits(
        self,
        w_rows: Sequence[Sequence[float]],
        h: Sequence[float],
        bias: Sequence[float] | None = None,
    ) -> list[float]:
        n_classes = len(w_rows)
        if n_classes == 0:
            return []
        dim = len(h)
        if self._lib is not None and dim > 0:
            flat_w = [float(v) for row in w_rows for v in row[:dim]]
            if len(flat_w) == n_classes * dim:
                cw = (ctypes.c_double * (n_classes * dim))(*flat_w)
                ch = (ctypes.c_double * dim)(*[float(v) for v in h])
                cb = (ctypes.c_double * n_classes)(*[float(v) for v in bias]) if bias is not None else None
                out = (ctypes.c_double * n_classes)()
                rc = int(self._lib.axon_metal_linear_logits_f64(cw, cb, ch, n_classes, dim, out))
                if rc == 0:
                    return [float(out[i]) for i in range(n_classes)]
        res = []
        for c, row in enumerate(w_rows):
            b = float(bias[c]) if bias is not None else 0.0
            res.append(sum(float(row[i]) * float(h[i]) for i in range(dim)) + b)
        return res

    def batch_cosine(self, query: Sequence[float], corpus: Sequence[Sequence[float]]) -> list[float]:
        rows = len(corpus)
        if rows == 0:
            return []
        dim = len(query)
        if self._lib is not None and dim > 0:
            flat_c = [float(v) for row in corpus for v in row[:dim]]
            if len(flat_c) == rows * dim:
                cq = (ctypes.c_double * dim)(*[float(v) for v in query])
                cc = (ctypes.c_double * (rows * dim))(*flat_c)
                out = (ctypes.c_double * rows)()
                rc = int(self._lib.axon_metal_batch_cosine_f64(cq, cc, rows, dim, out))
                if rc == 0:
                    return [float(out[i]) for i in range(rows)]
        q_norm = math.sqrt(sum(float(v) * float(v) for v in query))
        scores: list[float] = []
        for row in corpus:
            r_norm = math.sqrt(sum(float(v) * float(v) for v in row[:dim]))
            if q_norm == 0.0 or r_norm == 0.0:
                scores.append(0.0)
            else:
                dot = sum(float(query[i]) * float(row[i]) for i in range(dim))
                scores.append(dot / (q_norm * r_norm))
        return scores

    def topk_sae_encode(
        self,
        x: Sequence[float],
        w_enc: Sequence[Sequence[float]],
        k: int,
        b_enc: Sequence[float] | None = None,
    ) -> list[tuple[int, float]]:
        n_latents = len(w_enc)
        if n_latents == 0 or k <= 0:
            return []
        in_dim = len(x)
        if self._lib is not None and in_dim > 0:
            flat_w = [float(v) for row in w_enc for v in row[:in_dim]]
            if len(flat_w) == n_latents * in_dim:
                cx = (ctypes.c_double * in_dim)(*[float(v) for v in x])
                cw = (ctypes.c_double * (n_latents * in_dim))(*flat_w)
                cb = (ctypes.c_double * n_latents)(*[float(v) for v in b_enc]) if b_enc is not None else None
                out_idx = (ctypes.c_uint32 * k)()
                out_val = (ctypes.c_double * k)()
                cnt = int(
                    self._lib.axon_metal_topk_sae_encode_f64(
                        cx, cw, cb, in_dim, n_latents, k, out_idx, out_val
                    )
                )
                if cnt >= 0:
                    return [(int(out_idx[i]), float(out_val[i])) for i in range(cnt)]
        acts: list[tuple[int, float]] = []
        for l, row in enumerate(w_enc):
            b = float(b_enc[l]) if b_enc is not None else 0.0
            v = max(0.0, sum(float(row[i]) * float(x[i]) for i in range(in_dim)) + b)
            if v > 0.0:
                acts.append((l, v))
        acts.sort(key=lambda t: (-t[1], t[0]))
        return acts[:k]

    def q4_0_gemv(self, packed: bytes | bytearray, scales: Sequence[float], act: Sequence[float]) -> float:
        n_blocks = len(scales)
        if n_blocks == 0:
            return 0.0
        if self._lib is not None and len(packed) >= n_blocks * 16 and len(act) >= n_blocks * 32:
            cp = (ctypes.c_uint8 * (n_blocks * 16)).from_buffer_copy(bytes(packed[: n_blocks * 16]))
            cs = (ctypes.c_double * n_blocks)(*[float(v) for v in scales])
            ca = (ctypes.c_double * (n_blocks * 32))(*[float(v) for v in act[: n_blocks * 32]])
            val = float(self._lib.axon_metal_q4_0_gemv_f64(cp, cs, ca, n_blocks))
            if math.isfinite(val):
                return val
        acc = 0.0
        for b in range(n_blocks):
            sc = float(scales[b])
            base_p = b * 16
            base_a = b * 32
            for j in range(16):
                byte = packed[base_p + j]
                lo = (byte & 0x0F) - 8
                hi = ((byte >> 4) & 0x0F) - 8
                acc += (lo * sc) * float(act[base_a + 2 * j])
                acc += (hi * sc) * float(act[base_a + 2 * j + 1])
        return acc


_DEFAULT_ACCEL: MetalRsiAccel | None = None


def get_metal_rsi_accel() -> MetalRsiAccel:
    global _DEFAULT_ACCEL
    if _DEFAULT_ACCEL is None:
        _DEFAULT_ACCEL = MetalRsiAccel()
    return _DEFAULT_ACCEL


def self_test(lib_path: str | None = None) -> dict[str, Any]:
    accel = MetalRsiAccel(lib_path)
    py_ref = MetalRsiAccel("/nonexistent/libaxon_metal.so")
    wrong = 0

    # 1. V15 constant-time spec-decode acceptance
    for u, q, p in [(100, 500, 50_000), (101, 500, 50_000), (0, 999, 0), (999, 999, 1_000_000)]:
        if accel.spec_decode_accept_ct(u, q, p) != py_ref.spec_decode_accept_ct(u, q, p):
            wrong += 1

    # 2. Decision head sigmoid + multi-class linear logits
    dim = 128
    w = [((i % 17) - 8) * 0.02 for i in range(dim)]
    h = [((i % 19) - 9) * 0.03 for i in range(dim)]
    if abs(accel.decision_head_sigmoid(w, h, 0.15) - py_ref.decision_head_sigmoid(w, h, 0.15)) > 1e-9:
        wrong += 1
    w_rows = [w, [-v for v in w]]
    got_l = accel.linear_logits(w_rows, h, [0.1, -0.2])
    ref_l = py_ref.linear_logits(w_rows, h, [0.1, -0.2])
    if any(abs(a - b) > 1e-9 for a, b in zip(got_l, ref_l)):
        wrong += 1

    # 3. Batch cosine (TKG retrieval)
    corpus = [[((r * 7 + i) % 23 - 11) * 0.05 for i in range(dim)] for r in range(64)]
    t0 = time.perf_counter()
    got_cos = accel.batch_cosine(h, corpus)
    metal_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    ref_cos = py_ref.batch_cosine(h, corpus)
    py_ms = (time.perf_counter() - t1) * 1000.0
    if any(abs(a - b) > 1e-9 for a, b in zip(got_cos, ref_cos)):
        wrong += 1

    # 4. TopK-SAE encoder
    b_enc = [(r % 5 - 2) * 0.1 for r in range(len(corpus))]
    got_sae = accel.topk_sae_encode(h, corpus, k=8, b_enc=b_enc)
    ref_sae = py_ref.topk_sae_encode(h, corpus, k=8, b_enc=b_enc)
    if len(got_sae) != len(ref_sae) or any(
        gi != ri or abs(gv - rv) > 1e-9 for (gi, gv), (ri, rv) in zip(got_sae, ref_sae)
    ):
        wrong += 1

    # 5. Q4_0 GEMV
    n_blocks = 8
    packed = bytes((i * 37 + 11) & 0xFF for i in range(n_blocks * 16))
    scales = [0.02 + 0.001 * b for b in range(n_blocks)]
    act = [((i % 29) - 14) * 0.04 for i in range(n_blocks * 32)]
    if abs(accel.q4_0_gemv(packed, scales, act) - py_ref.q4_0_gemv(packed, scales, act)) > 1e-8:
        wrong += 1

    return {
        "schema": "axon.metal.rsi_accel.self_test/1",
        "native_cdylib_loaded": accel.available,
        "lib_path": accel.lib_path,
        "wrong_acc": wrong,
        "batch_cosine_64x128_metal_ms": round(metal_ms, 4),
        "batch_cosine_64x128_py_ms": round(py_ms, 4),
        "status": "PASS" if (wrong == 0 and accel.available) else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Python ctypes bridge to zero-LLVM @metal RSI kernels")
    ap.add_argument("--lib", default=None, help="Path to libaxon_metal.so")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        rep = self_test(args.lib)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
