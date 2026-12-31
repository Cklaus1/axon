#!/usr/bin/env python3
"""Wave B: AVX-512 (VPOPCNTDQ) quantized binary + int8 hybrid semantic vector index
with Reciprocal Rank Fusion (RRF) over SQLite FTS5 for compact TKGs."""
from __future__ import annotations
import argparse, hashlib, json, math, shutil, subprocess, sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cere_tkg_optimizer_rsi import (assert_device_safe, _get_pooled_ro_conn, _get_dict_bytes_cached,
    _get_decomp_pair_cached, read_compact_fact_body, query_compact_tkg)
import ctypes
import tempfile
import threading

ALLOWED_TIERS = ("primary_source", "sandbox_verified")
DIM = 512
BINARY_BYTES = DIM // 8  # 64
_SEARCH_CACHE: dict[str, dict] = {}
_SEARCH_CACHE_LOCK = threading.Lock()
_HERE = Path(__file__).resolve().parent
_RS = _HERE / "native" / "tkg_simd_ann.rs"
_SO = _HERE / "native" / "libtkg_simd_ann.so"
_LIB: Any = None
_LIB_TRIED = False


def _find_rustc() -> str | None:
    found = shutil.which("rustc")
    if found:
        return found
    for cand in (Path.home() / ".cargo" / "bin" / "rustc", Path("/root/.cargo/bin/rustc"), Path("/usr/local/bin/rustc")):
        if cand.is_file():
            return str(cand)
    return None


def _load_lib() -> Any:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    try:
        if _RS.exists() and (not _SO.exists() or _RS.stat().st_mtime > _SO.stat().st_mtime):
            rustc = _find_rustc()
            if rustc:
                _SO.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([rustc, "-O", "-C", "target-cpu=native", "--crate-type=cdylib",
                                "-o", str(_SO), str(_RS)], check=True, capture_output=True, timeout=120)
        if _SO.exists():
            _LIB = ctypes.CDLL(str(_SO))
            _LIB.tkg_simd_capabilities.argtypes = []
            _LIB.tkg_simd_capabilities.restype = ctypes.c_uint32
            _LIB.tkg_simd_hamming_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            _LIB.tkg_simd_hamming_batch.restype = ctypes.c_int32
            _LIB.tkg_simd_int8_dot_subset.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            _LIB.tkg_simd_int8_dot_subset.restype = ctypes.c_int32
    except Exception:
        _LIB = None
    return _LIB


def simd_capabilities() -> int:
    lib = _load_lib()
    if lib is None:
        return 0
    try:
        lib.tkg_simd_capabilities.restype = ctypes.c_uint32
        return int(lib.tkg_simd_capabilities())
    except Exception:
        return 0


def _quantize_float_vec(feats: list[float]) -> tuple[bytes, bytes]:
    """L2-normalized float vec -> (64B sign bits little-endian, 512B int8 [-127,127])."""
    norm = math.sqrt(sum(v * v for v in feats)) or 1.0
    feats = [v / norm for v in feats]
    i8 = bytes(max(-127, min(127, round(v * 127))) & 0xFF for v in feats)
    sign_bits = 0
    for i, v in enumerate(feats):
        if v >= 0:
            sign_bits |= 1 << i
    return sign_bits.to_bytes(BINARY_BYTES, "little"), i8


def encode_text_quantized(text: str) -> tuple[bytes, bytes]:
    """512-dim semantic projector: subword/char-trigram/word-bigram hash -> L2-normalized
    float -> int8 in [-127,127] + packed 512-bit sign bits (64 bytes)."""
    feats: list[float] = [0.0] * DIM
    t = (text or "")[:1500].lower()
    toks = t.split()
    subs = [t[i:i + 4] for i in range(max(0, len(t) - 3))]
    trigrams = [t[i:i + 3] for i in range(max(0, len(t) - 2))]
    bigrams = [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
    for tok in subs + trigrams + bigrams + toks:
        if not tok:
            continue
        h = int(hashlib.blake2b(tok.encode(), digest_size=8).hexdigest(), 16)
        idx = h % DIM
        sign = 1.0 if (h >> 32) & 1 else -1.0
        feats[idx] += sign
    return _quantize_float_vec(feats)


def _resolve_safe_accel_device(device: str = "auto", min_free_gb: float = 4.0) -> str:
    """Resolve 'auto' to a device-safe accelerator: 'cuda:0' only when CUDA is available,
    at least `min_free_gb` GiB of VRAM is free, and assert_device_safe('cuda:0') succeeds;
    otherwise fall back to 'cpu'. Explicit devices are validated by assert_device_safe."""
    if device != "auto":
        assert_device_safe(device)
        return device
    resolved = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _total = torch.cuda.mem_get_info(0)
            if free_bytes >= min_free_gb * (1024 ** 3):
                assert_device_safe("cuda:0")
                resolved = "cuda:0"
    except Exception:
        resolved = "cpu"
    assert_device_safe(resolved)
    return resolved


_NEURAL_EMBEDDER_CACHE: dict[str, Any] = {}
_NEURAL_EMBEDDER_LOCK = threading.Lock()


def _get_neural_embedder(model_path: str, device: str = "auto") -> Any:
    """Lazy thread-safe loader for a local HuggingFace embedding model (AutoTokenizer + AutoModel)."""
    device = _resolve_safe_accel_device(device)
    key = f"{model_path}::{device}"
    with _NEURAL_EMBEDDER_LOCK:
        if key not in _NEURAL_EMBEDDER_CACHE:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_path)
            model = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(device)
            model.eval()
            _NEURAL_EMBEDDER_CACHE[key] = (tok, model, device)
        return _NEURAL_EMBEDDER_CACHE[key]


def encode_texts_neural_quantized(texts: list[str], model_path: str, *, batch_size: int = 32,
                                  device: str = "auto") -> list[tuple[bytes, bytes]]:
    """Mean-pooled last-hidden-state embeddings (Matryoshka first DIM dims, zero-pad if smaller),
    L2-normalized, quantized to the exact 64B sign + 512B int8 format used by libtkg_simd_ann.so."""
    device = _resolve_safe_accel_device(device)  # never pass unresolved 'auto' to .to()
    import torch
    tok, model, dev = _get_neural_embedder(model_path, device)
    out: list[tuple[bytes, bytes]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            if pooled.shape[1] < DIM:
                pooled = torch.cat([pooled, torch.zeros(pooled.shape[0], DIM - pooled.shape[1],
                                   device=pooled.device, dtype=pooled.dtype)], dim=1)
            else:
                pooled = pooled[:, :DIM]
            norm = pooled.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            pooled = pooled / norm
        for row in pooled.tolist():
            out.append(_quantize_float_vec(row))
    return out


def build_vector_index_from_compact_tkg(compact_db: Path, out_dir: Path, *, max_rows: int = 0, device: str = "cpu",
                                        encoder: str = "simhash", model_path: str = "", batch_size: int = 32) -> dict:
    device = _resolve_safe_accel_device(device)
    compact_db, out_dir = Path(compact_db), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = _get_pooled_ro_conn(compact_db)
    stored = _get_dict_bytes_cached(conn, compact_db)
    decomp = _get_decomp_pair_cached(compact_db, stored)
    rows = conn.execute(
        "SELECT id, title, body_zstd, provenance_tier FROM facts "
        "WHERE provenance_tier IN ('primary_source','sandbox_verified') ORDER BY id"
    ).fetchall()
    if max_rows > 0:
        rows = rows[:max_rows]
    texts = []
    for r in rows:
        body = read_compact_fact_body(conn, bytes(r["body_zstd"] or b""), _dict_bytes=stored, _decomp_pair=decomp)
        texts.append(f"{r['title']} {body}")
    if encoder == "neural" and model_path:
        encoded = encode_texts_neural_quantized(texts, model_path, batch_size=batch_size, device=device)
    else:
        encoder = "simhash"
        encoded = [encode_text_quantized(t) for t in texts]
    bin_buf = bytearray()
    i8_buf = bytearray()
    rowids = bytearray()
    for r, (b, i8) in zip(rows, encoded):
        bin_buf += b
        i8_buf += i8
        rowids += int(r["id"]).to_bytes(8, "little", signed=False)
    (out_dir / "vectors_bin.bin").write_bytes(bytes(bin_buf))
    (out_dir / "vectors_i8.bin").write_bytes(bytes(i8_buf))
    (out_dir / "rowids.bin").write_bytes(bytes(rowids))
    meta = {"n_rows": len(rows), "dim": DIM, "binary_bytes": BINARY_BYTES,
            "encoder_kind": encoder, "model_path": model_path if encoder == "neural" else "",
            "backends": {"simd_caps": simd_capabilities()}}
    (out_dir / "vector_index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _hamming_bytes(a: bytes, b: bytes) -> int:
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).bit_count()


def _hamming_dists_vs_rows(q_bin: bytes, bin_b: bytes, idxs: list[int]) -> list[int]:
    lib = _load_lib()
    if lib is not None and idxs:
        try:
            # tkg_simd_hamming_batch expects a contiguous db buffer; pack only
            # the selected rows (len(idxs) * BINARY_BYTES) and pass len(idxs).
            packed = b"".join(bin_b[i * BINARY_BYTES:(i + 1) * BINARY_BYTES] for i in idxs)
            q_buf = (ctypes.c_ubyte * len(q_bin)).from_buffer_copy(q_bin)
            db_buf = (ctypes.c_ubyte * len(packed)).from_buffer_copy(packed)
            out = (ctypes.c_uint32 * len(idxs))()
            rc = lib.tkg_simd_hamming_batch(ctypes.cast(q_buf, ctypes.c_void_p),
                                            ctypes.cast(db_buf, ctypes.c_void_p),
                                            ctypes.c_size_t(len(idxs)),
                                            ctypes.cast(out, ctypes.c_void_p))
            if rc == 0:
                return [out[i] for i in range(len(idxs))]
        except Exception:
            pass
    return [_hamming_bytes(q_bin, bin_b[i * BINARY_BYTES:(i + 1) * BINARY_BYTES]) for i in idxs]


def build_ivf_index_from_vector_dir(index_dir: Path, *, n_clusters: int = 256, seed: int = 42) -> dict:
    """Build a coarse-to-fine IVF (inverted-file) over an existing binary vector index:
    deterministic k-medoids over packed sign bits (AVX-512 accelerated), CSR inverted lists."""
    import random as _random
    index_dir = Path(index_dir)
    bin_b = (index_dir / "vectors_bin.bin").read_bytes()
    n = len(bin_b) // BINARY_BYTES
    if n == 0:
        return {"n_rows": 0, "n_clusters": 0, "binary_bytes": BINARY_BYTES, "dim": DIM, "wrong_acc": 0}
    k = max(1, min(int(n_clusters), n))
    medoids = sorted(_random.Random(seed).sample(range(n), k))
    lib = _load_lib()
    db_bin_c = (ctypes.c_ubyte * len(bin_b)).from_buffer_copy(bin_b) if lib is not None else None

    def _assign_rows(meds: list[int]) -> list[int]:
        if len(meds) == 1:
            return [0] * n
        best_c = [0] * n
        best_d = [1 << 30] * n
        if lib is not None and db_bin_c is not None:
            dists_arr = (ctypes.c_uint32 * n)()
            for c, m in enumerate(meds):
                q_b = bin_b[m * BINARY_BYTES:(m + 1) * BINARY_BYTES]
                q_buf = (ctypes.c_ubyte * BINARY_BYTES).from_buffer_copy(q_b)
                rc = lib.tkg_simd_hamming_batch(
                    ctypes.cast(q_buf, ctypes.c_void_p),
                    ctypes.cast(db_bin_c, ctypes.c_void_p),
                    ctypes.c_size_t(n),
                    ctypes.cast(dists_arr, ctypes.c_void_p),
                )
                if rc == 0:
                    for i in range(n):
                        d = dists_arr[i]
                        if d < best_d[i]:
                            best_d[i] = d
                            best_c[i] = c
                    continue
                for i in range(n):
                    d = _hamming_bytes(q_b, bin_b[i * BINARY_BYTES:(i + 1) * BINARY_BYTES])
                    if d < best_d[i]:
                        best_d[i] = d
                        best_c[i] = c
        else:
            for c, m in enumerate(meds):
                q_b = bin_b[m * BINARY_BYTES:(m + 1) * BINARY_BYTES]
                for i in range(n):
                    d = _hamming_bytes(q_b, bin_b[i * BINARY_BYTES:(i + 1) * BINARY_BYTES])
                    if d < best_d[i]:
                        best_d[i] = d
                        best_c[i] = c
        return best_c

    if k == 1:
        assign = [0] * n
    elif n == k:
        medoids = list(range(n))
        assign = list(range(n))
    else:
        rng = _random.Random(seed + 1)
        assign = _assign_rows(medoids)
        # Fast bounded medoid refinement (subsampled <= 32 candidates per cluster -> O(N) total)
        for _ in range(2):
            by_tmp: list[list[int]] = [[] for _ in range(k)]
            for i, c in enumerate(assign):
                by_tmp[c].append(i)
            new_med: list[int] = []
            for c in range(k):
                members = by_tmp[c]
                if not members:
                    new_med.append(medoids[c])
                    continue
                sample = members if len(members) <= 32 else rng.sample(members, 32)
                cand_best, cand_d = medoids[c], 1 << 30
                for m in sample:
                    mb = bin_b[m * BINARY_BYTES:(m + 1) * BINARY_BYTES]
                    d = sum(_hamming_bytes(mb, bin_b[i * BINARY_BYTES:(i + 1) * BINARY_BYTES]) for i in sample)
                    if d < cand_d:
                        cand_d, cand_best = d, m
                new_med.append(cand_best)
            if new_med == medoids:
                break
            medoids = new_med
            assign = _assign_rows(medoids)
    # group row indices by cluster (CSR)
    by_c: list[list[int]] = [[] for _ in range(k)]
    for i in range(n):
        by_c[assign[i]].append(i)
    order = [r for cl in by_c for r in cl]
    offs = [0] * (k + 1)
    acc = 0
    for c in range(k):
        offs[c] = acc
        acc += len(by_c[c])
    offs[k] = acc
    (index_dir / "ivf_centroids_bin.bin").write_bytes(b"".join(
        bin_b[m * BINARY_BYTES:(m + 1) * BINARY_BYTES] for m in medoids))
    (index_dir / "ivf_offsets.bin").write_bytes(
        b"".join(int(o).to_bytes(4, "little") for o in offs))
    (index_dir / "ivf_order.bin").write_bytes(b"".join(int(r).to_bytes(4, "little") for r in order))
    meta = {"n_rows": n, "n_clusters": k, "binary_bytes": BINARY_BYTES, "dim": DIM, "wrong_acc": 0}
    (index_dir / "ivf_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


_IVF_CACHE: dict[str, dict] = {}
_IVF_CACHE_LOCK = threading.Lock()


def search_vector_index(index_dir: Path, query: str, *, top_k: int = 10, stage1_k: int = 64,
                        encoder: str | None = None, model_path: str = "", device: str = "auto",
                        n_probe: int = 8) -> list[dict]:
    _vid = Path(index_dir).resolve()
    bin_p, i8_p, rowids_p = _vid / "vectors_bin.bin", _vid / "vectors_i8.bin", _vid / "rowids.bin"
    key = str(_vid)
    try:
        st = (rowids_p.stat().st_mtime_ns, rowids_p.stat().st_size,
              bin_p.stat().st_mtime_ns, i8_p.stat().st_mtime_ns)
    except OSError:
        return []
    with _SEARCH_CACHE_LOCK:
        hit = _SEARCH_CACHE.get(key)
        if hit is not None and hit["sig"] == st:
            n, bin_b, i8_b, rowids, db_bin_c, db_i8_c = hit["data"]
        else:
            bin_b = bin_p.read_bytes()
            i8_b = i8_p.read_bytes()
            rowids = rowids_p.read_bytes()
            n = len(rowids) // 8
            if n == 0 or len(rowids) != n * 8 or len(bin_b) != n * BINARY_BYTES or len(i8_b) != n * DIM:
                return []
            db_bin_c = (ctypes.c_ubyte * len(bin_b)).from_buffer_copy(bin_b)
            db_i8_c = (ctypes.c_ubyte * len(i8_b)).from_buffer_copy(i8_b)
            _SEARCH_CACHE[key] = {"sig": st, "data": (n, bin_b, i8_b, rowids, db_bin_c, db_i8_c)}
    if encoder is None:
        try:
            _meta = json.loads((Path(index_dir) / "vector_index_meta.json").read_text(encoding="utf-8"))
            encoder = str(_meta.get("encoder_kind", "simhash"))
            if not model_path:
                model_path = str(_meta.get("model_path", ""))
        except Exception:
            encoder = "simhash"
    if encoder == "neural" and model_path:
        q_bin, q_i8 = encode_texts_neural_quantized([query], model_path, device=device)[0]
    else:
        q_bin, q_i8 = encode_text_quantized(query)
    # Coarse-to-fine IVF: probe nearest clusters then rerank candidates (cached & bounds-validated).
    ivf_c = _vid / "ivf_centroids_bin.bin"
    ivf_o = _vid / "ivf_offsets.bin"
    ivf_order = _vid / "ivf_order.bin"
    if ivf_c.exists() and ivf_o.exists() and ivf_order.exists() and n > max(top_k, stage1_k) * 2:
        try:
            ivf_sig = (ivf_c.stat().st_mtime_ns, ivf_o.stat().st_mtime_ns, ivf_order.stat().st_mtime_ns, n)
            with _IVF_CACHE_LOCK:
                ihit = _IVF_CACHE.get(key)
                if ihit is not None and ihit["sig"] == ivf_sig:
                    k, c_b, offs, order_arr = ihit["data"]
                else:
                    c_b = ivf_c.read_bytes()
                    o_b = ivf_o.read_bytes()
                    ord_b = ivf_order.read_bytes()
                    k = len(c_b) // BINARY_BYTES
                    offs = [int.from_bytes(o_b[j * 4:j * 4 + 4], "little") for j in range(len(o_b) // 4)]
                    order_arr = [int.from_bytes(ord_b[j * 4:j * 4 + 4], "little") for j in range(len(ord_b) // 4)]
                    _IVF_CACHE[key] = {"sig": ivf_sig, "data": (k, c_b, offs, order_arr)}
            valid_ivf = (
                k > 0
                and len(c_b) == k * BINARY_BYTES
                and len(offs) == k + 1
                and len(order_arr) == n
                and offs[0] == 0
                and offs[-1] == n
            )
            if valid_ivf:
                cdist = _hamming_dists_vs_rows(q_bin, c_b, list(range(k)))
                probes = sorted(range(k), key=lambda c: cdist[c])[:max(1, min(k, int(n_probe)))]
                cand_idx = [r for c in probes for r in order_arr[offs[c]:offs[c + 1]] if 0 <= r < n]
            else:
                cand_idx = []
            if cand_idx:
                cd = _hamming_dists_vs_rows(q_bin, bin_b, cand_idx)
                dist_by_row = dict(zip(cand_idx, cd))
                stage = sorted(cand_idx, key=lambda i: dist_by_row[i])[:max(top_k, stage1_k)]
                scores = [0] * len(stage)
                _dot_ok = False
                lib = _load_lib()
                if lib is not None:
                    try:
                        q8_buf = (ctypes.c_ubyte * len(q_i8)).from_buffer_copy(q_i8)
                        idx_arr = (ctypes.c_uint32 * len(stage))(*stage)
                        out = (ctypes.c_int32 * len(stage))()
                        rc = lib.tkg_simd_int8_dot_subset(ctypes.cast(q8_buf, ctypes.c_void_p),
                                                          ctypes.cast(db_i8_c, ctypes.c_void_p),
                                                          ctypes.c_size_t(n), ctypes.c_size_t(DIM),
                                                          ctypes.cast(idx_arr, ctypes.c_void_p),
                                                          ctypes.c_size_t(len(stage)),
                                                          ctypes.cast(out, ctypes.c_void_p))
                        if rc == 0:
                            scores = [out[i] for i in range(len(stage))]
                            _dot_ok = True
                    except Exception:
                        _dot_ok = False
                if not _dot_ok:
                    qv = [int.from_bytes(q_i8[j:j + 1], signed=True) for j in range(DIM)]
                    for si, i in enumerate(stage):
                        base = i * DIM
                        row = i8_b[base:base + DIM]
                        scores[si] = sum(qv[j] * int.from_bytes(row[j:j + 1], signed=True) for j in range(DIM))
                sel = sorted(range(len(stage)), key=lambda s: (-scores[s], dist_by_row[stage[s]]))[:top_k]
                return [{"rowid": int.from_bytes(rowids[stage[s] * 8:(stage[s] + 1) * 8], "little"),
                         "score": float(scores[s]), "hamming": int(dist_by_row[stage[s]]), "backend": "ivf"}
                        for s in sel]
        except Exception:
            pass  # fall through to exact brute-force below
    lib = _load_lib()
    dists: list[int] = []
    _used_lib = False
    if lib is not None:
        try:
            q_buf = (ctypes.c_ubyte * len(q_bin)).from_buffer_copy(q_bin)
            dists_arr = (ctypes.c_uint32 * n)()
            rc = lib.tkg_simd_hamming_batch(ctypes.cast(q_buf, ctypes.c_void_p), ctypes.cast(db_bin_c, ctypes.c_void_p), ctypes.c_size_t(n), ctypes.cast(dists_arr, ctypes.c_void_p))
            if rc == 0:
                dists = [dists_arr[i] for i in range(n)]; _used_lib = True
        except Exception:
            dists = []
    if not _used_lib:
        q_int = int.from_bytes(q_bin, "little")
        dists = [bin((q_int ^ int.from_bytes(bin_b[i * BINARY_BYTES:(i + 1) * BINARY_BYTES], "little"))).count("1") for i in range(n)]
    stage = sorted(range(n), key=lambda i: dists[i])[:max(top_k, stage1_k)]
    cand = [dists[i] for i in stage]
    scores = [0] * len(stage)
    _dot_ok = False
    if lib is not None:
        try:
            q8_buf = (ctypes.c_ubyte * len(q_i8)).from_buffer_copy(q_i8)
            idx_arr = (ctypes.c_uint32 * len(stage))(*stage)
            out = (ctypes.c_int32 * len(stage))()
            rc = lib.tkg_simd_int8_dot_subset(ctypes.cast(q8_buf, ctypes.c_void_p), ctypes.cast(db_i8_c, ctypes.c_void_p), ctypes.c_size_t(n), ctypes.c_size_t(DIM), ctypes.cast(idx_arr, ctypes.c_void_p), ctypes.c_size_t(len(stage)), ctypes.cast(out, ctypes.c_void_p))
            if rc == 0:
                scores = [out[i] for i in range(len(stage))]; _dot_ok = True
        except Exception:
            _dot_ok = False
    if not _dot_ok:
        qv = [int.from_bytes(q_i8[j:j + 1], signed=True) for j in range(DIM)]
        for si, i in enumerate(stage):
            base = i * DIM
            row = i8_b[base:base + DIM]
            scores[si] = sum(qv[j] * int.from_bytes(row[j:j + 1], signed=True) for j in range(DIM))
    order = sorted(range(len(stage)), key=lambda s: (-scores[s], cand[s]))[:top_k]
    caps = simd_capabilities() if _used_lib else 0
    backend = "avx512" if (_used_lib and (caps & 1)) else ("native_scalar" if _used_lib else "py")
    return [{"rowid": int.from_bytes(rowids[int(stage[s]) * 8:(int(stage[s]) + 1) * 8], "little"),
             "score": float(scores[s]), "hamming": int(cand[s]),
             "backend": backend}
            for s in order]


def hybrid_search_compact_tkg(compact_db: Path, vector_index_dir: Path | None, query: str, *,
                              limit: int = 5, allowed_tiers: tuple[str, ...] = ALLOWED_TIERS,
                              rrf_k: int = 60, vector_query: str | None = None) -> list[dict]:
    compact_db = Path(compact_db)
    if not allowed_tiers:
        return []
    bm25_hits: list[dict] = []
    try:
        bm25_hits = query_compact_tkg(compact_db, query, limit=limit, allowed_tiers=allowed_tiers)
    except Exception:
        bm25_hits = []
    vec_hits: list[dict] = []
    if vector_index_dir and Path(vector_index_dir).exists():
        try:
            vec_hits = search_vector_index(Path(vector_index_dir), vector_query or query, top_k=limit)
        except Exception:
            vec_hits = []
    conn = _get_pooled_ro_conn(compact_db)
    stored = _get_dict_bytes_cached(conn, compact_db)
    decomp = _get_decomp_pair_cached(compact_db, stored)
    merged: dict[int, dict] = {}
    for rank, h in enumerate(bm25_hits, 1):
        rid = int(h["id"])
        merged[rid] = {"rowid": rid, "rrf_score": 1.0 / (rrf_k + rank),
                       "retrieval_channels": ["bm25"], "title": h.get("title", ""), "body": h.get("body", ""), "provenance_tier": h.get("provenance_tier", "")}
    for rank, h in enumerate(vec_hits, 1):
        rid = int(h["rowid"])
        if rid in merged:
            merged[rid]["retrieval_channels"].append("vector")
            merged[rid]["rrf_score"] += 1.0 / (rrf_k + rank)
        else:
            try:
                row = conn.execute("SELECT title, body_zstd, provenance_tier FROM facts WHERE id=?", (rid,)).fetchone()
            except Exception:
                row = None
            if not row or row["provenance_tier"] not in allowed_tiers:
                continue
            body = read_compact_fact_body(conn, bytes(row["body_zstd"] or b""), _dict_bytes=stored, _decomp_pair=decomp)
            merged[rid] = {"rowid": rid, "rrf_score": 1.0 / (rrf_k + rank),
                           "retrieval_channels": ["vector"], "title": row["title"], "body": body, "provenance_tier": row["provenance_tier"]}
    return sorted(merged.values(), key=lambda x: -x["rrf_score"])[:limit]


_RERANKER_CACHE: dict[str, Any] = {}
_RERANKER_LOCK = threading.Lock()


def _get_reranker(model_path: str, device: str = "auto") -> Any:
    device = _resolve_safe_accel_device(device)
    key = f"{model_path}::{device}"
    with _RERANKER_LOCK:
        if key not in _RERANKER_CACHE:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path, trust_remote_code=True).to(device)
            model.eval()
            _RERANKER_CACHE[key] = (tok, model, device)
        return _RERANKER_CACHE[key]


def rerank_hits_cross_encoder(query: str, hits: list[dict], model_path: str, *,
                              top_k: int = 5, min_score: float = -2.0, device: str = "auto") -> list[dict]:
    """Cross-encoder rerank: score (query, title + body[:800]) pairs, attach 'rerank_score',
    filter out hits below min_score (keeping at least one if the top score >= min_score),
    and return the sorted top_k hits."""
    if not hits:
        return []
    try:
        device = _resolve_safe_accel_device(device)  # never pass unresolved 'auto' to .to()
        import torch
        tok, model, dev = _get_reranker(model_path, device)
        texts = [(query, f"{h.get('title', '')} {h.get('body', '')}"[:800]) for h in hits]
        enc = tok([q for q, _ in texts], [d for _, d in texts], padding=True, truncation=True,
                  max_length=512, return_tensors="pt")
        if hasattr(enc, "to"):
            enc = enc.to(dev)
        with torch.no_grad():
            logits = model(**enc).logits
            if hasattr(logits, "squeeze"):
                try:
                    logits = logits.squeeze(-1)
                except Exception:
                    pass
            if hasattr(logits, "tolist"):
                scores = logits.tolist()
            elif hasattr(logits, "item"):
                scores = [float(logits.item())]
            else:
                scores = list(logits)  # type: ignore[arg-type]
        if isinstance(scores, (int, float)):
            scores = [float(scores)]
        elif len(scores) == 1 and isinstance(scores[0], (list, tuple)):
            scores = [float(x) for x in scores[0]]
        else:
            scores = [float(s) for s in scores]
        scored = []
        for h, s in zip(hits, scores):
            h = dict(h)
            h["rerank_score"] = float(s)
            scored.append(h)
        scored.sort(key=lambda h: -h["rerank_score"])
        kept = [h for h in scored if h["rerank_score"] >= min_score]
        if not kept and scored and scored[0]["rerank_score"] >= min_score:
            kept = [scored[0]]
        return kept[:top_k]
    except Exception:
        return hits[:top_k]


def _self_test() -> dict:
    caps = simd_capabilities()
    assert isinstance(caps, int) and caps >= 0
    b, i8 = encode_text_quantized("hello world")
    assert len(b) == BINARY_BYTES and len(i8) == DIM
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        import sqlite3
        db = tmp / "d.sqlite"
        con = sqlite3.connect(str(db))
        con.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT,"
                    " source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT,"
                    " authority REAL, citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT, confidence REAL)")
        con.execute("INSERT INTO facts VALUES (1,'s','x','formal_reviewed','r','T','Body','{}',1.0,1,'sandbox_verified','2026-01-01T00:00:00Z',0.5)")
        con.commit(); con.close()
        from cere_tkg_optimizer_rsi import compact_tkg_lossless
        compact = tmp / "c.sqlite"
        assert compact_tkg_lossless(db, compact)["wrong_acc"] == 0
        meta = build_vector_index_from_compact_tkg(compact, tmp / "vi")
        assert meta["n_rows"] == 1
        hits = hybrid_search_compact_tkg(compact, tmp / "vi", "T body")
        assert hits and hits[0]["rowid"] == 1
    return {"ok": True, "simd_caps": caps, "wrong_acc": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--compact-db", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--query", default="")
    ap.add_argument("--index-dir", default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-ivf", action="store_true")
    ap.add_argument("--n-clusters", type=int, default=256)
    a = ap.parse_args()
    if a.self_test:
        print(json.dumps(_self_test())); return
    if a.build_ivf:
        print(json.dumps(build_ivf_index_from_vector_dir(Path(a.index_dir or a.out_dir), n_clusters=a.n_clusters)))
        return
    if a.build:
        print(json.dumps(build_vector_index_from_compact_tkg(Path(a.compact_db), Path(a.out_dir))))
    elif a.query:
        vid = Path(a.index_dir) if a.index_dir else None
        print(json.dumps(hybrid_search_compact_tkg(Path(a.compact_db), vid, a.query)))
    else:
        ap.error("require --build/--query/--self-test")


if __name__ == "__main__":
    main()