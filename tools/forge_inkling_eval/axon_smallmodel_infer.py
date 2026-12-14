#!/usr/bin/env python3
"""In-Process Small-Model Inference, Shadow Scoring & Candidate Ranking Engine (`axon_smallmodel_infer.py`).

Runtime bridge connecting Axon's served first-class small models (`/var/lib/axon-forge/smallmodel_served/`)
to live Axon/Fusen subsystems:
  - `shadow_prescreen_diff`   : `axon-small-reviewer` shadow risk/novelty scorer for `dual_code_reviewer.py`
  - `shadow_route_hint`       : `axon-small-router` sub-5ms route hint for `fusen_router.py`
  - `rank_superopt_candidates`: `axon-small-superopt` pre-compile pass/candidate ranker for `axon_superopt_worker.py`
  - `draft_tokens`            : `axon-small-drafter` speculative token drafter (byte or BPE tokenizer)

Gracefully degrades (`available=False`) when `torch` is not installed or a model type has no
served checkpoint yet, so pure-Python callers never fail.

STRICT SAFETY: CPU or GPU 0 ONLY. Unconditionally refuses GPU 1 (`cuda:1` / `cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import re
import signal
import socket
import string
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as axon_sm  # noqa: E402

_METAL_ACCEL_DIR = Path(__file__).resolve().parent.parent / "metalgym"
if _METAL_ACCEL_DIR.is_dir() and str(_METAL_ACCEL_DIR) not in sys.path:
    sys.path.insert(0, str(_METAL_ACCEL_DIR))
try:
    import metal_rsi_accel as _metal_rsi_accel  # noqa: E402
except Exception:
    _metal_rsi_accel = None  # type: ignore[assignment]


def metal_score_latent_head(
    hidden: list[float],
    weight_rows: list[list[float]],
    bias: list[float] | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Zero-LLVM `@metal` AVX2+FMA fast-path for scoring a latent decision head on CPU (zero GPU 1 load)."""
    t0 = time.perf_counter()
    if _metal_rsi_accel is not None:
        accel = _metal_rsi_accel.get_metal_rsi_accel()
        logits = accel.linear_logits(weight_rows, hidden, bias=bias)
        backend = "axon_metal_avx2_cdylib" if accel.available else "python_fallback"
    else:
        logits = [
            sum(float(r[i]) * float(hidden[i]) for i in range(len(hidden)))
            + (float(bias[c]) if bias is not None else 0.0)
            for c, r in enumerate(weight_rows)
        ]
        backend = "python_fallback"
    max_l = max(logits) if logits else 0.0
    exps = [math.exp(max(-60.0, min(60.0, v - max_l))) for v in logits]
    denom = sum(exps) or 1.0
    probs = [e / denom for e in exps]
    lbls = list(labels) if labels else [f"class_{i}" for i in range(len(probs))]
    best_idx = max(range(len(probs)), key=lambda i: probs[i]) if probs else 0
    return {
        "available": True,
        "backend": backend,
        "decision": lbls[best_idx] if best_idx < len(lbls) else f"class_{best_idx}",
        "confidence": round(float(probs[best_idx]), 5) if probs else 0.0,
        "probs": {lbls[i] if i < len(lbls) else f"class_{i}": round(float(p), 5) for i, p in enumerate(probs)},
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }

DEFAULT_SERVED_DIR = Path("/var/lib/axon-forge/smallmodel_served")
DEFAULT_TORCH_VENV_PYTHON = Path("/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python")
DEFAULT_UNIX_SOCKET = Path("/run/axon-smallmodel.sock")
_MODEL_CACHE: dict[tuple[str, str], tuple[str, Any, axon_sm.AxonSmallModelConfig, str]] = {}
_TOKENIZER_CACHE: dict[str, Any] = {}
_NATIVE_CFG_CACHE: dict[str, dict[str, Any]] = {}
_NATIVE_LIB_CANDIDATES: tuple[str, ...] = (
    "/home/cklaus/projects/axon/target/release/libaxon_metal.so",
    "/usr/local/lib/libaxon_metal.so",
)
_NATIVE_LIB: Any = None
_NATIVE_LIB_TRIED = False


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _get_native_smallmodel_lib() -> Any:
    """Lazily load the zero-PyTorch AVX-512F/AVX2 native small-model engine (`libaxon_metal.so`).

    Returns the bound `ctypes.CDLL` (with `axon_metal_smallmodel_ready() == 1` and the
    `axon_metal_smallmodel_*` surface bound), or `None` when the library is absent, unloadable,
    or reports not-ready. Same candidate priority as `metal_rsi_accel.py`.
    """
    global _NATIVE_LIB, _NATIVE_LIB_TRIED
    if _NATIVE_LIB_TRIED:
        return _NATIVE_LIB
    _NATIVE_LIB_TRIED = True
    for path in _NATIVE_LIB_CANDIDATES:
        if not path or not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
        except Exception:
            continue
        try:
            lib.axon_metal_smallmodel_ready.restype = ctypes.c_int32
            lib.axon_metal_smallmodel_ready.argtypes = []
            if int(lib.axon_metal_smallmodel_ready()) != 1:
                continue

            lib.axon_metal_smallmodel_clear_cache.restype = ctypes.c_int32
            lib.axon_metal_smallmodel_clear_cache.argtypes = []

            lib.axon_metal_smallmodel_classify_bytes.restype = ctypes.c_int32
            lib.axon_metal_smallmodel_classify_bytes.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
        except Exception:
            continue
        _NATIVE_LIB = lib
        return _NATIVE_LIB
    return None


def load_jev_calibration(served_dir: Path = DEFAULT_SERVED_DIR) -> dict[str, Any] | None:
    """Load persisted RLCD `(temperature, label_bias)` calibration if present in `served_dir`."""
    p = served_dir / "jev_calibration.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return None
        temp = doc.get("temperature")
        bias = doc.get("label_bias")
        if (
            isinstance(temp, bool)
            or not isinstance(temp, (int, float))
            or not math.isfinite(float(temp))
            or float(temp) <= 0.0
            or not isinstance(bias, list)
            or not all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
                for v in bias
            )
        ):
            return None
        return doc
    except Exception:
        return None


def _run_via_unix_socket(
    payload: dict[str, Any],
    *,
    socket_path: Path = DEFAULT_UNIX_SOCKET,
    timeout_s: float = 0.75,
) -> dict[str, Any] | None:
    """Fast <5ms IPC to persistent `axon-smallmodel-worker` Unix socket when running."""
    if not socket_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s)
            sock.connect(str(socket_path))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                buf = sock.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
                if b"\n" in buf:
                    break
            raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
            if raw:
                return json.loads(raw.splitlines()[0])
    except Exception:
        return None
    return None


def _run_via_torch_venv(payload: dict[str, Any], *, timeout_s: float = 8.0) -> dict[str, Any] | None:
    """Delegate decision from system Python: tries persistent Unix socket (<5ms) first, then venv subprocess."""
    if _torch_available():
        return None
    fast = _run_via_unix_socket(payload)
    if fast is not None:
        return fast
    if not DEFAULT_TORCH_VENV_PYTHON.is_file():
        return None
    try:
        p = subprocess.run(
            [str(DEFAULT_TORCH_VENV_PYTHON), str(Path(__file__).resolve()), "--decide-json", json.dumps(payload)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    return None


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()
    _TOKENIZER_CACHE.clear()
    _NATIVE_CFG_CACHE.clear()
    lib = _get_native_smallmodel_lib()
    if lib is not None:
        try:
            lib.axon_metal_smallmodel_clear_cache()
        except Exception:
            pass


def _resolve_served_model(
    model_type: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> tuple[Any, axon_sm.AxonSmallModelConfig, str] | None:
    """Load & cache a served small model from `served_dir / model_type`, evicting superseded versions."""
    axon_sm.assert_gpu0_only(device)
    if not _torch_available():
        return None
    link = served_dir / model_type
    if not link.is_dir():
        return None
    resolved_path = link.resolve()
    resolved = str(resolved_path)
    cache_key = (str(link), device)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None and cached[0] == resolved:
        return cached[1], cached[2], cached[3]
    model, cfg = axon_sm.load_smallmodel_checkpoint(resolved_path, device=device)
    model.eval()
    version = resolved_path.name
    _MODEL_CACHE[cache_key] = (resolved, model, cfg, version)
    return model, cfg, version


def encode_text_tokens(text: str, cfg: axon_sm.AxonSmallModelConfig, max_tokens: int | None = None) -> list[int]:
    """Encode text using cached BPE tokenizer (if present) or deterministic UTF-8 byte stream."""
    limit = min(cfg.max_seq_len, max_tokens) if max_tokens is not None else cfg.max_seq_len
    tok_path = getattr(cfg, "tokenizer_path", None)
    if tok_path and Path(tok_path).is_file():
        try:
            tok = _TOKENIZER_CACHE.get(str(tok_path))
            if tok is None:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_file(str(tok_path))
                _TOKENIZER_CACHE[str(tok_path)] = tok
            ids = [int(i) % cfg.vocab_size for i in tok.encode(text).ids]
            return ids[:limit]
        except Exception:
            pass
    raw = text.encode("utf-8", errors="replace")[:limit]
    return [b % cfg.vocab_size for b in raw]


def _native_can_serve(cfg_doc: dict[str, Any]) -> bool:
    """True when `config.json` describes a model the native AVX-512F/AVX2 engine implements exactly."""
    try:
        n_classes = int(cfg_doc.get("num_decision_classes") or 0)
    except (TypeError, ValueError):
        return False
    if n_classes <= 0:
        return False
    if cfg_doc.get("tokenizer_path"):
        return False
    if bool(cfg_doc.get("use_gated_deltanet")):
        return False
    if bool(cfg_doc.get("use_swiglu")):
        return False
    try:
        eagle_dim = int(cfg_doc.get("eagle_hidden_dim") or 0)
    except (TypeError, ValueError):
        return False
    if eagle_dim > 0:
        return False
    # Parity guard: native engine cannot serve the Mish damped residual refiner yet
    try:
        drd = float(cfg_doc.get("decision_resid_damp") or 0.0)
    except (TypeError, ValueError):
        return False
    if drd > 0.0:
        return False
    return True


def _try_native_classify_content_decision(
    model_type: str,
    text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    max_tokens: int = 256,
) -> dict[str, Any] | None:
    """Zero-PyTorch native classification via `libaxon_metal.so` when the served model is a plain
    decision-head checkpoint. Returns `None` for a clean, transparent fallback to PyTorch.
    """
    lib = _get_native_smallmodel_lib()
    if lib is None:
        return None
    link = served_dir / model_type
    if not link.is_dir():
        return None
    try:
        resolved_path = link.resolve()
    except OSError:
        return None
    cfg_path = resolved_path / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        mtime_ns = cfg_path.stat().st_mtime_ns
    except OSError:
        return None
    cache_key = f"{resolved_path}:{mtime_ns}"
    cached = _NATIVE_CFG_CACHE.get(cache_key)
    if cached is not None:
        cfg_doc = cached
    else:
        try:
            cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(cfg_doc, dict):
            return None
        if len(_NATIVE_CFG_CACHE) >= 32:
            for stale in list(_NATIVE_CFG_CACHE)[:-31]:
                _NATIVE_CFG_CACHE.pop(stale, None)
        _NATIVE_CFG_CACHE[cache_key] = cfg_doc
    if not _native_can_serve(cfg_doc):
        return None

    labels = cfg_doc.get("decision_labels")
    if isinstance(labels, list) and labels and all(isinstance(x, str) for x in labels):
        label_list = list(labels)
    else:
        label_list = []
    max_classes = max(len(label_list), int(cfg_doc.get("num_decision_classes") or 0))
    if max_classes <= 0:
        return None

    t0 = time.perf_counter()
    try:
        mdir_bytes = str(resolved_path).encode("utf-8")
        text_bytes = text.encode("utf-8", errors="replace")
        out_probs = (ctypes.c_float * max_classes)()
        out_nc = ctypes.c_size_t(0)
        rc = int(
            lib.axon_metal_smallmodel_classify_bytes(
                mdir_bytes,
                len(mdir_bytes),
                text_bytes,
                len(text_bytes),
                int(max_tokens),
                out_probs,
                max_classes,
                ctypes.byref(out_nc),
            )
        )
    except Exception:
        return None
    if rc != 0 or int(out_nc.value) == 0:
        return None
    n = int(out_nc.value)
    probs = [float(out_probs[i]) for i in range(n)]
    best_idx = int(max(range(n), key=lambda i: probs[i]))
    labels_out = (
        label_list[:n]
        + [f"class_{i}" for i in range(len(label_list), n)]
        if len(label_list) >= n
        else [f"class_{i}" for i in range(n)]
    )
    best_label = labels_out[best_idx] if best_idx < len(labels_out) else f"class_{best_idx}"
    return {
        "available": True,
        "backend": "axon_metal_avx512_native",
        "mode": "latent_decision_head",
        "model_type": model_type,
        "version": resolved_path.name,
        "decision": best_label,
        "confidence": round(float(probs[best_idx]), 5),
        "probs": {
            labels_out[i] if i < len(labels_out) else f"class_{i}": round(float(p), 5) for i, p in enumerate(probs)
        },
        "generated_tokens": 0,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def score_text_nll(
    model_type: str,
    text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Compute token mean NLL, perplexity, and latency for `text` under served `model_type`."""
    axon_sm.assert_gpu0_only(device)
    t0 = time.perf_counter()
    loaded = _resolve_served_model(model_type, served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": model_type,
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    import torch

    model, cfg, version = loaded
    ids_list = encode_text_tokens(text, cfg, max_tokens=max_tokens)
    if len(ids_list) < 2:
        return {"available": False, "model_type": model_type, "version": version, "reason": "text_too_short"}

    dev = torch.device(device)
    t = torch.tensor(ids_list, dtype=torch.long, device=dev)
    x = t[:-1].unsqueeze(0)
    y = t[1:].unsqueeze(0)
    with torch.no_grad():
        _, loss = model(x, y)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    nll = float(loss.detach())
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "available": True,
        "model_type": model_type,
        "version": version,
        "tokens": len(ids_list) - 1,
        "nll": round(nll, 5),
        "perplexity": round(math.exp(min(nll, 20.0)), 3),
        "familiarity": round(math.exp(-max(nll, 0.0)), 5),
        "latency_ms": latency_ms,
    }


def classify_content_decision(
    model_type: str,
    text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Zero-token JEPA/latent-head classification (skips `lm_head` when `decision_head` is present)."""
    axon_sm.assert_gpu0_only(device)
    if device == "cpu" and os.environ.get("AXON_SMALLMODEL_DISABLE_NATIVE", "0") != "1":
        native = _try_native_classify_content_decision(
            model_type, text, served_dir=served_dir, max_tokens=max_tokens
        )
        if native is not None:
            return native
    t0 = time.perf_counter()
    loaded = _resolve_served_model(model_type, served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": model_type,
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    model, cfg, version = loaded
    if getattr(model, "decision_head", None) is None:
        # Graceful fallback to single-pass NLL scoring when served model has no explicit decision_head
        nll_res = score_text_nll(model_type, text, served_dir=served_dir, device=device, max_tokens=max_tokens)
        nll_res["mode"] = "nll_fallback"
        return nll_res

    import torch
    import torch.nn.functional as F

    temp = 1.0
    bias_list: list[float] | None = None
    n_classes = int(getattr(model.decision_head, "out_features", None) or (len(cfg.decision_labels) if cfg.decision_labels else 0))
    try:
        mpath = (served_dir / model_type).resolve() / "metrics.json"
        if mpath.is_file():
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
            t_raw = mdata.get("calibration_temperature")
            if isinstance(t_raw, (int, float)) and not isinstance(t_raw, bool) and 0.25 <= float(t_raw) <= 10.0:
                temp = float(t_raw)
            b_raw = mdata.get("calibration_bias")
            if (
                isinstance(b_raw, list)
                and (n_classes <= 0 or len(b_raw) == n_classes)
                and all(
                    isinstance(b, (int, float))
                    and not isinstance(b, bool)
                    and math.isfinite(float(b))
                    and -10.0 <= float(b) <= 10.0
                    for b in b_raw
                )
            ):
                bias_list = [float(b) for b in b_raw]
    except Exception:
        temp = 1.0
        bias_list = None

    ids_list = encode_text_tokens(text, cfg, max_tokens=max_tokens) or [10]
    dev = torch.device(device)
    x = torch.tensor([ids_list], dtype=torch.long, device=dev)
    with torch.no_grad():
        logits = model.forward_decision(x)
        if bias_list is not None and len(bias_list) == logits.shape[-1]:
            bias_tensor = torch.tensor(bias_list, dtype=torch.float32, device=dev)
        else:
            bias_tensor = torch.zeros(int(logits.shape[-1]), dtype=torch.float32, device=dev)
        probs = F.softmax((logits.float() + bias_tensor) / temp, dim=-1)[0].tolist()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    labels = list(cfg.decision_labels) if cfg.decision_labels else [f"class_{i}" for i in range(len(probs))]
    best_label = labels[best_idx] if best_idx < len(labels) else f"class_{best_idx}"
    return {
        "available": True,
        "mode": "latent_decision_head",
        "model_type": model_type,
        "version": version,
        "decision": best_label,
        "confidence": round(float(probs[best_idx]), 5),
        "probs": {labels[i] if i < len(labels) else f"class_{i}": round(float(p), 5) for i, p in enumerate(probs)},
        "generated_tokens": 0,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def jev_decide_sliced(
    model_type: str,
    prompt: str,
    candidate_labels: list[str],
    *,
    temperature: float | None = None,
    label_bias: list[float] | None = None,
    abstain_threshold: float = 0.0,
    use_calibration: bool = False,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Jev-style single-forward-pass 1-token constrained logit decision slicing ONLY candidate rows of `lm_head`."""
    res = jev_decide_batch(
        model_type,
        [prompt],
        candidate_labels,
        temperature=temperature,
        label_bias=label_bias,
        abstain_threshold=abstain_threshold,
        use_calibration=use_calibration,
        served_dir=served_dir,
        device=device,
        max_tokens=max_tokens,
    )
    if not res.get("available"):
        return res
    item = res["results"][0]
    return {
        "available": True,
        "mode": "jev_sliced_lm_head",
        "model_type": model_type,
        "version": res["version"],
        "decision": item["decision"],
        "confidence": item["confidence"],
        "abstain": item["abstain"],
        "probs": item["probs"],
        "sliced_rows": res["sliced_rows"],
        "generated_tokens": 0,
        "latency_ms": res["latency_ms"],
    }


def jev_decide_batch(
    model_type: str,
    prompts: list[str],
    candidate_labels: list[str],
    *,
    temperature: float | None = None,
    label_bias: list[float] | None = None,
    abstain_threshold: float = 0.0,
    use_calibration: bool = False,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Batched Jev sliced-`lm_head` decision for `B` prompts in ONE single forward pass (0 generated tokens)."""
    axon_sm.assert_gpu0_only(device)
    if not candidate_labels:
        raise ValueError("candidate_labels must be non-empty")
    if use_calibration and (temperature is None or label_bias is None):
        cal = load_jev_calibration(served_dir)
        if cal is not None and len(cal.get("label_bias") or []) == len(candidate_labels):
            if temperature is None:
                temperature = float(cal["temperature"])
            if label_bias is None:
                label_bias = [float(v) for v in cal["label_bias"]]
    eff_temp = 1.0 if temperature is None else float(temperature)
    if not prompts:
        return {
            "available": True,
            "mode": "jev_sliced_lm_head_batch",
            "model_type": model_type,
            "batch_size": 0,
            "sliced_rows": len(candidate_labels),
            "generated_tokens": 0,
            "latency_ms": 0.0,
            "results": [],
        }
    if label_bias is not None and len(label_bias) != len(candidate_labels):
        raise ValueError(f"label_bias length ({len(label_bias)}) must match candidate_labels ({len(candidate_labels)})")
    t0 = time.perf_counter()
    loaded = _resolve_served_model(model_type, served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": model_type,
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    import torch
    import torch.nn.functional as F

    model, cfg, version = loaded
    cand_tok_ids: list[int] = []
    seen_tok_ids: dict[int, str] = {}
    for lbl in candidate_labels:
        toks = encode_text_tokens(lbl, cfg, max_tokens=2)
        if not toks:
            raise ValueError(f"candidate label {lbl!r} encoded to empty token sequence")
        tid = int(toks[0])
        if tid in seen_tok_ids:
            raise ValueError(
                f"candidate label {lbl!r} collides on first token id {tid} with {seen_tok_ids[tid]!r}; "
                "use labels with distinct leading tokens"
            )
        seen_tok_ids[tid] = lbl
        cand_tok_ids.append(tid)

    encoded = [encode_text_tokens(p, cfg, max_tokens=max_tokens) or [10] for p in prompts]
    max_len = max(len(e) for e in encoded)
    lengths = [len(e) - 1 for e in encoded]
    padded = [e + [0] * (max_len - len(e)) for e in encoded]

    dev = torch.device(device)
    x = torch.tensor(padded, dtype=torch.long, device=dev)
    idx_t = torch.tensor(cand_tok_ids, dtype=torch.long, device=dev)
    pos_t = torch.tensor(lengths, dtype=torch.long, device=dev)
    bias_t = torch.tensor(label_bias, dtype=torch.float32, device=dev) if label_bias is not None else None
    with torch.no_grad():
        h_all = model.forward_hidden(x)
        b_idx = torch.arange(len(prompts), device=dev)
        h_last = h_all[b_idx, pos_t, :]
        w_slice = model.lm_head.weight.index_select(0, idx_t)
        b_slice = model.lm_head.bias.index_select(0, idx_t) if model.lm_head.bias is not None else None
        logits = F.linear(h_last, w_slice, b_slice).float()
        if cfg.logit_softcap is not None and float(cfg.logit_softcap) > 0:
            cap = float(cfg.logit_softcap)
            logits = cap * torch.tanh(logits / cap)
        if bias_t is not None:
            logits = logits + bias_t.unsqueeze(0)
        probs_all = F.softmax(logits / max(eff_temp, 1e-4), dim=-1).tolist()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    out_rows: list[dict[str, Any]] = []
    for probs in probs_all:
        best_i = int(max(range(len(probs)), key=lambda i: probs[i]))
        conf = round(float(probs[best_i]), 5)
        abstain = conf < float(abstain_threshold)
        out_rows.append(
            {
                "decision": "ABSTAIN" if abstain else candidate_labels[best_i],
                "raw_decision": candidate_labels[best_i],
                "confidence": conf,
                "abstain": abstain,
                "probs": {candidate_labels[i]: round(float(probs[i]), 5) for i in range(len(candidate_labels))},
            }
        )
    return {
        "available": True,
        "mode": "jev_sliced_lm_head_batch",
        "model_type": model_type,
        "version": version,
        "batch_size": len(prompts),
        "sliced_rows": len(candidate_labels),
        "generated_tokens": 0,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": out_rows,
    }


def decide_cascade(
    model_type: str,
    text: str,
    candidate_labels: list[str] | None = None,
    *,
    jepa_confidence_threshold: float = 0.90,
    jev_confidence_threshold: float = 0.70,
    temperature: float | None = None,
    label_bias: list[float] | None = None,
    use_calibration: bool = False,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    max_tokens: int = 256,
    allow_venv_bridge: bool = True,
) -> dict[str, Any]:
    """2-stage JEPA -> Jev -> Escalate cascade (0 generated tokens on both fast stages)."""
    axon_sm.assert_gpu0_only(device)
    if device == "cpu" and os.environ.get("AXON_SMALLMODEL_DISABLE_NATIVE", "0") != "1":
        native = _try_native_classify_content_decision(
            model_type, text, served_dir=served_dir, max_tokens=max_tokens
        )
        if native is not None:
            native_conf = float(native["confidence"])
            native_lbl = str(native["decision"])
            if candidate_labels:
                native_lbl = next((l for l in candidate_labels if l.lower() == native_lbl.lower()), native_lbl)
                native_conf = float(native["probs"].get(native_lbl, native_conf))
            if native_conf >= jepa_confidence_threshold:
                native["cascade_stage"] = "stage1_jepa_fast"
                native["escalate"] = False
                native["decision"] = native_lbl
                native["confidence"] = round(native_conf, 5)
                return native
            native["cascade_stage"] = "stage3_escalate"
            native["escalate"] = True
            return native
    if not _torch_available() and allow_venv_bridge and (served_dir / model_type).exists():
        bridged = _run_via_torch_venv(
            {
                "op": "cascade",
                "model_type": model_type,
                "text": text[:2048],
                "candidate_labels": candidate_labels,
                "jepa_confidence_threshold": jepa_confidence_threshold,
                "jev_confidence_threshold": jev_confidence_threshold,
                "temperature": temperature,
                "label_bias": label_bias,
                "use_calibration": use_calibration,
                "served_dir": str(served_dir),
                "device": device,
                "max_tokens": max_tokens,
            }
        )
        if bridged is not None:
            return bridged
    t0 = time.perf_counter()
    s1 = classify_content_decision(model_type, text, served_dir=served_dir, device=device, max_tokens=max_tokens)
    if not s1.get("available"):
        return s1
    if s1.get("mode") == "latent_decision_head" and float(s1.get("confidence", 0.0)) >= jepa_confidence_threshold:
        return {
            **s1,
            "cascade_stage": "stage1_jepa",
            "escalate": False,
            "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    labels = candidate_labels or ["Yes", "No"]
    s2 = jev_decide_sliced(
        model_type,
        text,
        labels,
        temperature=temperature,
        label_bias=label_bias,
        abstain_threshold=jev_confidence_threshold,
        use_calibration=use_calibration,
        served_dir=served_dir,
        device=device,
        max_tokens=max_tokens,
    )
    if not s2.get("available"):
        return {
            **s1,
            "cascade_stage": "stage1_fallback",
            "escalate": True,
            "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    return {
        **s2,
        "cascade_stage": "stage3_escalate" if s2.get("abstain") else "stage2_jev",
        "escalate": bool(s2.get("abstain")),
        "stage1_jepa_confidence": s1.get("confidence"),
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def format_reviewer_diff_features(diff_text: str, summary: str = "") -> str:
    """Format a compact structured header (size, language, verification, and risk markers) for the diff.

    Inspects the ENTIRE diff_text (before any truncation) and prepends a compact summary header
    (approx. 120 chars) so that decision heads can generalize across large multi-file and Rust diffs
    while remaining compatible with max_seq_len truncation.
    """
    diff_bytes = len(diff_text.encode("utf-8", errors="replace"))

    # Size bucketing
    if diff_bytes < 1000:
        size_bucket = "xs"
    elif diff_bytes < 4000:
        size_bucket = "sm"
    elif diff_bytes < 12000:
        size_bucket = "md"
    elif diff_bytes < 30000:
        size_bucket = "lg"
    else:
        size_bucket = "xl"

    # Parse paths and stats
    files = set()
    hunks = 0
    added_lines = 0
    removed_lines = 0
    added_blob: list[str] = []

    for line in diff_text.splitlines():
        if line.startswith("@@ "):
            hunks += 1
        elif line.startswith("diff --git "):
            # Try to parse b/ path from the diff header
            parts = line.split(" b/")
            if len(parts) >= 2:
                files.add(parts[-1].strip())
        elif line.startswith("+++ "):
            path = line[4:].strip()
            if not path.startswith("/dev/null"):
                files.add(path)
        elif line.startswith("+") and not line.startswith("+++"):
            added_lines += 1
            added_blob.append(line)
        elif line.startswith("-") and not line.startswith("---"):
            removed_lines += 1

    file_count = len(files)

    # Short language tags
    lang_tags = set()
    for path in files:
        if path.endswith(".rs"):
            lang_tags.add("rs")
        elif path.endswith(".py"):
            lang_tags.add("py")
        elif path.endswith(".ts") or path.endswith(".tsx"):
            lang_tags.add("ts")
        elif path.endswith(".js") or path.endswith(".jsx"):
            lang_tags.add("js")
        elif path.endswith(".c") or path.endswith(".h"):
            lang_tags.add("c")
        elif path.endswith(".cpp") or path.endswith(".cc") or path.endswith(".hpp"):
            lang_tags.add("cpp")
        elif path.endswith(".sh"):
            lang_tags.add("sh")
        elif path.endswith((".json", ".toml", ".yaml", ".yml")):
            lang_tags.add("cfg")
        elif path.endswith(".md"):
            lang_tags.add("md")
        else:
            lang_tags.add("other")

    if not lang_tags:
        lang_str = "unk"
    else:
        # Sort so "rs" and "py" and other short tags are prioritized/consistent
        sorted_tags = sorted(list(lang_tags))
        lang_str = "+".join(sorted_tags[:3])

    # Tests flag
    tests_flag = "1" if any(("test" in p or "_test" in p or "spec" in p) for p in files) else "0"

    # Verification status from summary (explicit structured tokens BEFORE generic substrings,
    # so `failed_count=0` is never misclassified by substring `"failed"`!)
    low_sum = summary.lower()
    if (
        "verify_ok=false" in low_sum
        or re.search(r"\bfailed_count=[1-9]\d*\b", low_sum)
        or re.search(r"\brc=[1-9]\d*\b", low_sum)
    ):
        verify_status = "fail"
    elif "verify_ok=true" in low_sum or "failed_count=0" in low_sum:
        verify_status = "pass"
    elif "failed" in low_sum or "fail" in low_sum:
        verify_status = "fail"
    elif "pass" in low_sum or "ok" in low_sum:
        verify_status = "pass"
    else:
        verify_status = "unk"

    # Risk markers count in added lines
    risky_markers = (
        "unsafe",
        "transmute",
        "unwrap(",
        "panic!",
        "eval(",
        "exec(",
        "shell=True",
        "TODO",
        "FIXME",
        "as *",
    )
    risk_count = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            if any(marker in line for marker in risky_markers):
                risk_count += 1

    # Structural high-signal flags
    added_blob_joined = "\n".join(added_blob)
    newfile_flag = "1" if ("--- /dev/null" in diff_text or "new file mode" in diff_text) else "0"
    selftest_flag = "1" if any(
        m in added_blob_joined
        for m in ("def test_", "--self-test", "#[test]", "unittest.TestCase")
    ) else "0"
    trunc_flag = "1" if (diff_bytes > 24000 or "truncated" in diff_text.lower()) else "0"

    # Compact structured header (~120 chars)
    header = (
        f"[size={size_bucket} bytes={diff_bytes} files={file_count} add={added_lines} del={removed_lines} "
        f"hunks={hunks} lang={lang_str} tests={tests_flag} verify={verify_status} risk={risk_count} "
        f"newfile={newfile_flag} selftest={selftest_flag} trunc={trunc_flag}]\n"
    )

    # Compact summary (first 240 chars)
    sum_clean = summary.strip()[:240]
    sum_str = f"summary: {sum_clean}\n" if sum_clean else "summary: \n"

    # Prioritized diff snippet
    changed_lines = []
    total_snippet_len = 0
    for line in diff_text.splitlines():
        if line.startswith("@@ ") or line.startswith("+++ ") or line.startswith("+") or line.startswith("-"):
            changed_lines.append(line)

    snippet_lines = []
    snippet_len = 0
    for line in changed_lines:
        line_len = len(line) + 1
        if snippet_len + line_len <= 1200:
            snippet_lines.append(line)
            snippet_len += line_len
        else:
            break

    if not snippet_lines:
        snippet = diff_text[:1200]
    else:
        snippet = "\n".join(snippet_lines)

    return f"{header}{sum_str}diff:\n{snippet}"


def _annotate_prescreen_native(res: dict[str, Any]) -> dict[str, Any]:
    """Attach `shadow_risk_tier` to a native `latent_decision_head` result (identical to the PyTorch branch)."""
    dec = str(res.get("decision", "")).lower()
    res["shadow_risk_tier"] = (
        "high_novelty_escalate"
        if any(k in dec for k in ("high", "escalate", "reject", "changes", "warn"))
        else "familiar_low_risk"
    )
    return res


def _annotate_route_native(res: dict[str, Any]) -> dict[str, Any]:
    """Attach `shadow_route` to a native `latent_decision_head` result (identical to the PyTorch branch)."""
    dec = str(res.get("decision", "")).lower()
    res["shadow_route"] = "deep_escalation" if any(k in dec for k in ("deep", "escalate", "neon")) else "fast_local"
    return res


def shadow_prescreen_diff(
    diff_text: str,
    summary: str = "",
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    novelty_threshold_nll: float = 3.2,
    allow_venv_bridge: bool = True,
) -> dict[str, Any]:
    """Shadow diff pre-screener backed by `axon-small-reviewer` JEPA decision head (never blocks verdicts)."""
    axon_sm.assert_gpu0_only(device)
    sample = format_reviewer_diff_features(diff_text, summary)
    if device == "cpu" and os.environ.get("AXON_SMALLMODEL_DISABLE_NATIVE", "0") != "1":
        native = _try_native_classify_content_decision(
            "axon-small-reviewer", sample, served_dir=served_dir, max_tokens=384
        )
        if native is not None:
            return _annotate_prescreen_native(native)
    if not _torch_available() and allow_venv_bridge and (served_dir / "axon-small-reviewer").exists():
        bridged = _run_via_torch_venv(
            {
                "op": "prescreen",
                "diff_text": diff_text[:1500],
                "summary": summary[:400],
                "formatted_sample": sample,
                "served_dir": str(served_dir),
                "device": device,
                "novelty_threshold_nll": novelty_threshold_nll,
            }
        )
        if bridged is not None:
            return bridged
    res = classify_content_decision("axon-small-reviewer", sample, served_dir=served_dir, device=device, max_tokens=384)
    if not res.get("available"):
        return res
    if res.get("mode") == "latent_decision_head":
        dec = str(res.get("decision", "")).lower()
        res["shadow_risk_tier"] = (
            "high_novelty_escalate"
            if any(k in dec for k in ("high", "escalate", "reject", "changes", "warn"))
            else "familiar_low_risk"
        )
        return res
    nll = float(res["nll"])
    res["shadow_risk_tier"] = "high_novelty_escalate" if nll >= novelty_threshold_nll else "familiar_low_risk"
    return res


def shadow_route_hint(
    prompt_text: str,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
    complex_threshold_nll: float = 2.8,
    allow_venv_bridge: bool = True,
) -> dict[str, Any]:
    """Shadow route hint backed by `axon-small-router` JEPA/Jev cascade (`fast_local` vs `deep_escalation`)."""
    axon_sm.assert_gpu0_only(device)
    if device == "cpu" and os.environ.get("AXON_SMALLMODEL_DISABLE_NATIVE", "0") != "1":
        native = _try_native_classify_content_decision(
            "axon-small-router", prompt_text[:1024], served_dir=served_dir, max_tokens=128
        )
        if native is not None:
            return _annotate_route_native(native)
    if not _torch_available() and allow_venv_bridge and (served_dir / "axon-small-router").exists():
        bridged = _run_via_torch_venv(
            {
                "op": "route",
                "prompt_text": prompt_text[:1024],
                "served_dir": str(served_dir),
                "device": device,
                "complex_threshold_nll": complex_threshold_nll,
            }
        )
        if bridged is not None:
            return bridged
    res = classify_content_decision("axon-small-router", prompt_text[:1024], served_dir=served_dir, device=device, max_tokens=128)
    if not res.get("available"):
        return res
    if res.get("mode") == "latent_decision_head":
        dec = str(res.get("decision", "")).lower()
        res["shadow_route"] = "deep_escalation" if any(k in dec for k in ("deep", "escalate", "neon")) else "fast_local"
        return res
    nll = float(res["nll"])
    res["shadow_route"] = "deep_escalation" if nll >= complex_threshold_nll else "fast_local"
    return res


def rank_superopt_candidates(
    context: str,
    candidates: list[str],
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> dict[str, Any]:
    """Rank superopt/compiler pass-order candidates by `axon-small-superopt` NLL (lowest NLL first)."""
    axon_sm.assert_gpu0_only(device)
    if not candidates:
        return {"available": True, "ranked": [], "model_type": "axon-small-superopt"}
    loaded = _resolve_served_model("axon-small-superopt", served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": "axon-small-superopt",
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
            "ranked": [{"index": i, "candidate": c, "nll": None} for i, c in enumerate(candidates)],
        }
    t0 = time.perf_counter()
    scored: list[dict[str, Any]] = []
    for i, cand in enumerate(candidates):
        s = score_text_nll(
            "axon-small-superopt",
            f"{context[:256]}\nCANDIDATE:\n{cand[:256]}",
            served_dir=served_dir,
            device=device,
            max_tokens=128,
        )
        scored.append({"index": i, "candidate": cand, "nll": s.get("nll"), "available": s.get("available", False)})
    scored.sort(key=lambda r: float(r["nll"]) if isinstance(r.get("nll"), (int, float)) else 1e9)
    return {
        "available": True,
        "model_type": "axon-small-superopt",
        "version": loaded[2],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "ranked": scored,
    }


def draft_tokens(
    prompt_text: str,
    *,
    max_new_tokens: int = 8,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> dict[str, Any]:
    """Greedy speculative token drafting using served `axon-small-drafter`."""
    axon_sm.assert_gpu0_only(device)
    t0 = time.perf_counter()
    loaded = _resolve_served_model("axon-small-drafter", served_dir=served_dir, device=device)
    if loaded is None:
        return {
            "available": False,
            "model_type": "axon-small-drafter",
            "reason": "torch_unavailable" if not _torch_available() else "model_not_served",
        }
    import torch

    model, cfg, version = loaded
    ids = encode_text_tokens(prompt_text, cfg, max_tokens=max(1, cfg.max_seq_len - max_new_tokens))
    if not ids:
        ids = [10]
    dev = torch.device(device)
    seq = torch.tensor([ids], dtype=torch.long, device=dev)
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if seq.shape[1] >= cfg.max_seq_len:
                break
            logits, _ = model(seq, return_logits=True)
            nxt = int(torch.argmax(logits[0, -1]).item())
            generated.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "available": True,
        "model_type": "axon-small-drafter",
        "version": version,
        "prompt_tokens": len(ids),
        "draft_token_ids": generated,
        "latency_ms": ms,
        "ms_per_tok": round(ms / max(len(generated), 1), 3),
    }


class _SelfTest(unittest.TestCase):
    def test_format_reviewer_diff_features(self) -> None:
        # Large (>32KB) Rust diff with unsafe/unwrap and verify_ok=false
        large_diff_lines = ["diff --git a/src/lib.rs b/src/lib.rs"]
        large_diff_lines.append("index 1234567..89abcde 100644")
        large_diff_lines.append("--- a/src/lib.rs")
        large_diff_lines.append("+++ b/src/lib.rs")
        large_diff_lines.append("@@ -10,6 +10,12 @@ pub fn do_work() -> Result<()> {")
        large_diff_lines.append("     // existing code")
        large_diff_lines.append("+    let val = unsafe { transmute(x) };")
        large_diff_lines.append("+    let y = data.unwrap();")
        large_diff_lines.append("+    // TODO: handle error properly")
        large_diff_lines.append("-    let old = 1;")
        for i in range(2000):
            large_diff_lines.append(f"+    let line_{i} = {i};")
        large_diff_str = "\n".join(large_diff_lines)
        self.assertGreater(len(large_diff_str.encode("utf-8")), 32000)

        features_large = format_reviewer_diff_features(large_diff_str, "verify_ok=false")
        self.assertIn("size=xl", features_large)
        self.assertIn("lang=rs", features_large)
        self.assertIn("verify=fail", features_large)
        self.assertIn("risk=3", features_large)  # unsafe, unwrap, TODO

        # Small clean Python diff with verify_ok=true
        small_diff_str = (
            "diff --git a/test_script.py b/test_script.py\n"
            "--- a/test_script.py\n"
            "+++ b/test_script.py\n"
            "@@ -1,3 +1,4 @@\n"
            " def hello():\n"
            "+    print('hello')\n"
            "     return True\n"
        )
        features_small = format_reviewer_diff_features(small_diff_str, "verify_ok=true")
        self.assertIn("size=xs", features_small)
        self.assertIn("lang=py", features_small)
        self.assertIn("verify=pass", features_small)
        self.assertIn("risk=0", features_small)

        # Distinct prefixes within the first 120 chars
        prefix_large = features_large[:120]
        prefix_small = features_small[:120]
        self.assertNotEqual(prefix_large, prefix_small)

    def test_gpu1_refusal_and_missing_graceful(self) -> None:
        with self.assertRaises(ValueError):
            score_text_nll("axon-small-router", "hello world", device="cuda:1")
        with tempfile.TemporaryDirectory() as td:
            res = shadow_route_hint("def add(a, b): return a + b", served_dir=Path(td))
            self.assertFalse(res["available"])
            self.assertIsNone(load_jev_calibration(Path(td)))
            (Path(td) / "jev_calibration.json").write_text(
                json.dumps({"temperature": 1.25, "label_bias": [0.4, -0.4]}), encoding="utf-8"
            )
            cal = load_jev_calibration(Path(td))
            self.assertIsNotNone(cal)
            self.assertAlmostEqual(float(cal["temperature"]), 1.25)
            # Reject bool / non-positive / non-finite calibration values fail-closed
            for bad in (
                {"temperature": True, "label_bias": [0.1, -0.1]},
                {"temperature": -1.0, "label_bias": [0.1, -0.1]},
                {"temperature": 1.0, "label_bias": [False, 0.1]},
            ):
                (Path(td) / "jev_calibration.json").write_text(json.dumps(bad), encoding="utf-8")
                self.assertIsNone(load_jev_calibration(Path(td)))
            ping = _handle_rpc_payload({"op": "ping"}, default_served_dir=Path(td))
            self.assertTrue(ping.get("ok"))

    def test_calibration_bias_affects_classify_content_decision(self) -> None:
        if not _torch_available():
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            served = root / "served"
            ckpt = root / "run1"
            synthetic = b"def fast_loop(n):\n    return sum(range(n))\n" * 120
            axon_sm.train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=4,
                batch_size=4,
                seq_len=64,
                raw_bytes=synthetic,
                save_dir=ckpt,
                trace_path=root / "trace.jsonl",
                use_compile=False,
            )
            served.mkdir(parents=True, exist_ok=True)
            mtype = "axon-small-router"
            (served / mtype).symlink_to(ckpt)
            # Train a 2-class decision head onto the smoke checkpoint and save it
            ex = (
                [(f"simple local print hello {i}", 0) for i in range(16)]
                + [(f"CRITICAL SEGFAULT CUDA OOM KERNEL {i}", 1) for i in range(16)]
            )
            dckpt = root / "decision_ckpt"
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import axon_train_decision_heads as axon_dh  # noqa: E402

            tRes = axon_dh.train_decision_head_model(
                model_type=mtype,
                examples=ex,
                labels=("fast_local", "deep_escalation"),
                device="cpu",
                preset="smoke",
                epochs=8,
                max_seq_len=64,
                save_dir=dckpt,
            )
            self.assertIn("calibration_bias", tRes)
            (served / mtype).unlink()
            (served / mtype).symlink_to(dckpt)
            text = "CRITICAL SEGFAULT CUDA OOM KERNEL 99"

            # Zero the decision head and persist it to the checkpoint weights so that every
            # cache reload keeps logits at 0 for both classes (deterministic, non-saturating):
            # p = softmax((logit + bias) / temp) with logit == 0.
            _model_loaded, _cfg_loaded = axon_sm.load_smallmodel_checkpoint(dckpt, device="cpu")
            self.assertEqual(int(_cfg_loaded.num_decision_classes), 2)
            with torch.no_grad():
                for p_ in _model_loaded.decision_head.parameters():
                    p_.zero_()
            _wpath = dckpt / "model.safetensors"
            if _wpath.is_file():
                from safetensors.torch import save_file  # type: ignore

                save_file(_model_loaded.state_dict(), str(_wpath), metadata={"format": "axon-smallmodel-v1", "tied": str(_cfg_loaded.tie_embeddings)})
            else:
                torch.save(_model_loaded.state_dict(), str(dckpt / "model.pt"))
            clear_model_cache()

            def _probs_with_bias(bias_json: object) -> dict[str, float]:
                mpath = dckpt / "metrics.json"
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                mdata["calibration_temperature"] = 1.0  # isolate the bias effect from trained temp
                if bias_json is None:
                    mdata.pop("calibration_bias", None)
                else:
                    mdata["calibration_bias"] = bias_json
                mpath.write_text(json.dumps(mdata), encoding="utf-8")
                clear_model_cache()
                res = classify_content_decision(mtype, text, served_dir=served, device="cpu")
                self.assertTrue(res["available"])
                return res["probs"]

            # Baseline: logits 0, temp 1 -> uniform probs
            base = _probs_with_bias(None)
            self.assertAlmostEqual(base["fast_local"], 0.5, places=5)
            self.assertAlmostEqual(base["deep_escalation"], 0.5, places=5)

            # Valid bias [0, 2.0]: p1 = softmax([0, 2]) -> expect exact values
            shifted = _probs_with_bias([0.0, 2.0])
            import math as _math

            z0, z1 = 0.0, 2.0
            m_ = max(z0, z1)
            e0, e1 = _math.exp(z0 - m_), _math.exp(z1 - m_)
            self.assertAlmostEqual(shifted["fast_local"], e0 / (e0 + e1), places=5)
            self.assertAlmostEqual(shifted["deep_escalation"], e1 / (e0 + e1), places=5)
            self.assertGreater(shifted["deep_escalation"], base["deep_escalation"])
            self.assertLess(shifted["fast_local"], base["fast_local"])

            # Invalid bias values are safely ignored (identical to no-bias baseline)
            for bad in (
                [0.0],  # wrong length
                [0.0, 2.0, 4.0],  # wrong length (too many)
                [False, 2.0],  # bool element
                [0.0, float("nan")],  # non-finite
                [0.0, float("inf")],  # non-finite
                [0.0, 11.0],  # out-of-range
                [0.0, -11.0],  # out-of-range
                "nonsense",  # not a list
            ):
                ignored = _probs_with_bias(bad)
                self.assertEqual(ignored, base, f"bad bias {bad!r} should be ignored")

    def test_live_scoring_ranking_and_drafting_cpu(self) -> None:
        if not _torch_available():
            self.skipTest("torch not installed in this Python interpreter")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            served = root / "served"
            ckpt = root / "run1"
            synthetic = b"def fast_loop(n):\n    return sum(range(n))\n" * 120
            axon_sm.train_axon_smallmodel(
                preset="smoke",
                device="cpu",
                steps=4,
                batch_size=4,
                seq_len=64,
                raw_bytes=synthetic,
                save_dir=ckpt,
                trace_path=root / "trace.jsonl",
                use_compile=False,
            )
            served.mkdir(parents=True, exist_ok=True)
            for name in ("axon-small-drafter", "axon-small-router", "axon-small-reviewer", "axon-small-superopt"):
                (served / name).symlink_to(ckpt)
            clear_model_cache()
            r_rev = shadow_prescreen_diff("+def fast_loop(n): return n", "ok", served_dir=served)
            self.assertTrue(r_rev["available"])
            self.assertIn(r_rev["shadow_risk_tier"], ("high_novelty_escalate", "familiar_low_risk"))

            r_rt = shadow_route_hint("def fast_loop(n): return n", served_dir=served)
            self.assertTrue(r_rt["available"])
            self.assertIn(r_rt["shadow_route"], ("fast_local", "deep_escalation"))

            r_sup = rank_superopt_candidates("hotloop", ["-O3 -funroll-loops", "-O2"], served_dir=served)
            self.assertTrue(r_sup["available"])
            self.assertEqual(len(r_sup["ranked"]), 2)

            r_dr = draft_tokens("def fast_loop(", max_new_tokens=4, served_dir=served)
            self.assertTrue(r_dr["available"])
            self.assertEqual(len(r_dr["draft_token_ids"]), 4)

            r_jev = jev_decide_sliced("axon-small-drafter", "def fast_loop(n): return n", ["Yes", "No"], served_dir=served)
            self.assertTrue(r_jev["available"])
            self.assertEqual(r_jev["mode"], "jev_sliced_lm_head")
            self.assertEqual(r_jev["sliced_rows"], 2)
            self.assertEqual(r_jev["generated_tokens"], 0)
            self.assertIn(r_jev["decision"], ("Yes", "No"))

            r_jb = jev_decide_batch(
                "axon-small-drafter",
                ["def a(): return 1", "def b(x, y): return x + y"],
                ["Yes", "No"],
                label_bias=[2.5, -2.5],
                abstain_threshold=0.5,
                served_dir=served,
            )
            self.assertTrue(r_jb["available"])
            self.assertEqual(r_jb["batch_size"], 2)
            self.assertEqual(len(r_jb["results"]), 2)
            self.assertEqual(r_jb["results"][0]["decision"], "Yes")

            r_cas = decide_cascade(
                "axon-small-router",
                "def fast_loop(n): return n",
                ["Yes", "No"],
                jepa_confidence_threshold=0.99,
                jev_confidence_threshold=0.99,
                served_dir=served,
            )
            self.assertTrue(r_cas["available"])
            self.assertEqual(r_cas["cascade_stage"], "stage3_escalate")
            self.assertTrue(r_cas["escalate"])

    def test_native_shadow_parity_with_torch(self) -> None:
        """Zero-PyTorch AVX-512F/AVX2 native path: parity with PyTorch on served decision-head models."""
        if _get_native_smallmodel_lib() is None:
            self.skipTest("libaxon_metal.so (zero-PyTorch smallmodel engine) not available")
        for mtype in ("axon-small-reviewer", "axon-small-router"):
            if not (DEFAULT_SERVED_DIR / mtype).is_dir():
                self.skipTest(f"{mtype} not served in {DEFAULT_SERVED_DIR}")

        diff_text = "+def fast_loop(n):\n+    return n\n"
        prompt_text = "def fast_loop(n): return n"
        native_rev = shadow_prescreen_diff(diff_text, "ok")
        self.assertTrue(native_rev["available"])
        self.assertIn(native_rev["shadow_risk_tier"], ("high_novelty_escalate", "familiar_low_risk"))
        native_rt = shadow_route_hint(prompt_text)
        self.assertTrue(native_rt["available"])
        self.assertIn(native_rt["shadow_route"], ("fast_local", "deep_escalation"))
        if not _torch_available():
            return

        old = os.environ.get("AXON_SMALLMODEL_DISABLE_NATIVE")
        try:
            os.environ["AXON_SMALLMODEL_DISABLE_NATIVE"] = "1"
            torch_rev = shadow_prescreen_diff(diff_text, "ok")
            torch_rt = shadow_route_hint(prompt_text)
        finally:
            if old is None:
                os.environ.pop("AXON_SMALLMODEL_DISABLE_NATIVE", None)
            else:
                os.environ["AXON_SMALLMODEL_DISABLE_NATIVE"] = old

        self.assertTrue(torch_rev["available"])
        self.assertTrue(torch_rt["available"])
        self.assertNotEqual(torch_rev.get("backend"), "axon_metal_avx512_native")
        self.assertNotEqual(torch_rt.get("backend"), "axon_metal_avx512_native")
        for native, torch_res, key in ((native_rev, torch_rev, "shadow_risk_tier"), (native_rt, torch_rt, "shadow_route")):
            self.assertEqual(native.get("backend"), "axon_metal_avx512_native")
            self.assertEqual(native["mode"], "latent_decision_head")
            self.assertEqual(native["decision"], torch_res["decision"])
            self.assertEqual(native[key], torch_res[key])
            self.assertEqual(len(native["probs"]), len(torch_res["probs"]))
            wrong = sum(1 for lbl, p in native["probs"].items() if abs(p - torch_res["probs"].get(lbl, 0.0)) >= 1e-3)
            max_abs_diff = max(
                abs(p - torch_res["probs"].get(lbl, 0.0)) for lbl, p in native["probs"].items()
            )
            self.assertEqual(wrong, 0, f"WrongAcc={wrong} for {key}")
            self.assertLess(max_abs_diff, 1e-3, f"max_abs_diff={max_abs_diff} for {key}")


def _handle_rpc_payload(req: dict[str, Any], *, default_served_dir: Path = DEFAULT_SERVED_DIR, default_device: str = "cpu") -> dict[str, Any]:
    """Dispatch a single JSON RPC payload (used by both `--decide-json` and `--serve-unix`)."""
    op = req.get("op")
    sdir = Path(req.get("served_dir") or str(default_served_dir))
    dev = str(req.get("device") or default_device)
    if op == "prescreen":
        formatted_sample = req.get("formatted_sample")
        if formatted_sample is not None:
            res = classify_content_decision(
                "axon-small-reviewer",
                str(formatted_sample),
                served_dir=sdir,
                device=dev,
                max_tokens=384,
            )
            if res.get("available") and res.get("mode") == "latent_decision_head":
                dec = str(res.get("decision", "")).lower()
                res["shadow_risk_tier"] = (
                    "high_novelty_escalate"
                    if any(k in dec for k in ("high", "escalate", "reject", "changes", "warn"))
                    else "familiar_low_risk"
                )
            return res
        return shadow_prescreen_diff(
            str(req.get("diff_text", "")),
            str(req.get("summary", "")),
            served_dir=sdir,
            device=dev,
            novelty_threshold_nll=float(req.get("novelty_threshold_nll", 3.2)),
            allow_venv_bridge=False,
        )
    if op == "route":
        return shadow_route_hint(
            str(req.get("prompt_text", "")),
            served_dir=sdir,
            device=dev,
            complex_threshold_nll=float(req.get("complex_threshold_nll", 2.8)),
            allow_venv_bridge=False,
        )
    if op == "cascade":
        cands = req.get("candidate_labels")
        return decide_cascade(
            str(req.get("model_type") or "axon-small-router"),
            str(req.get("text", "")),
            [str(x) for x in cands] if isinstance(cands, list) else None,
            jepa_confidence_threshold=float(req.get("jepa_confidence_threshold", 0.90)),
            jev_confidence_threshold=float(req.get("jev_confidence_threshold", 0.70)),
            temperature=req.get("temperature"),
            label_bias=req.get("label_bias"),
            use_calibration=bool(req.get("use_calibration", False)),
            served_dir=sdir,
            device=dev,
            max_tokens=int(req.get("max_tokens", 256)),
            allow_venv_bridge=False,
        )
    if op == "rank_superopt":
        cands = req.get("candidates")
        return rank_superopt_candidates(
            str(req.get("context", "")),
            [str(x) for x in cands] if isinstance(cands, list) else [],
            served_dir=sdir,
            device=dev,
        )
    if op == "ping":
        return {"ok": True, "cached_models": len(_MODEL_CACHE), "device": dev}
    return {"available": False, "reason": f"unknown_op:{op}"}


def serve_unix_socket(
    socket_path: Path = DEFAULT_UNIX_SOCKET,
    *,
    served_dir: Path = DEFAULT_SERVED_DIR,
    device: str = "cpu",
) -> int:
    """Run persistent newline-JSON Unix socket server keeping JEPA/Jev small models warm (<5ms IPC)."""
    axon_sm.assert_gpu0_only(device)
    # Pre-warm reviewer and router models before accepting connections
    for mtype in ("axon-small-reviewer", "axon-small-router"):
        _resolve_served_model(mtype, served_dir=served_dir, device=device)

    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        socket_path.unlink()

    stop_flag = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        srv.bind(str(socket_path))
    finally:
        os.umask(old_umask)
    os.chmod(socket_path, 0o600)
    srv.listen(32)
    srv.settimeout(0.5)
    try:
        while not stop_flag:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                continue
            with conn:
                conn.settimeout(2.0)
                try:
                    chunks: list[bytes] = []
                    while True:
                        buf = conn.recv(65536)
                        if not buf:
                            break
                        chunks.append(buf)
                        if b"\n" in buf or sum(len(c) for c in chunks) > 262144:
                            break
                    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
                    if not raw:
                        continue
                    req = json.loads(raw.splitlines()[0])
                    resp = _handle_rpc_payload(req, default_served_dir=served_dir, default_device=device)
                except Exception as exc:
                    resp = {"available": False, "reason": f"worker_error:{type(exc).__name__}"}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    pass
    finally:
        srv.close()
        if socket_path.exists():
            socket_path.unlink()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Small-Model Inference & Shadow Scoring Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--score", choices=("axon-small-drafter", "axon-small-router", "axon-small-reviewer", "axon-small-superopt"), default=None)
    ap.add_argument("--decide-json", default=None, help="Internal JSON RPC payload for venv-bridged shadow decisions")
    ap.add_argument("--serve-unix", type=Path, default=None, help="Run persistent Unix-socket decision worker (e.g. /run/axon-smallmodel.sock)")
    ap.add_argument("--served-dir", type=Path, default=DEFAULT_SERVED_DIR)
    ap.add_argument("--text", default="")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.serve_unix is not None:
        return serve_unix_socket(args.serve_unix, served_dir=args.served_dir, device=args.device)
    if args.decide_json:
        req = json.loads(args.decide_json)
        print(json.dumps(_handle_rpc_payload(req, default_served_dir=args.served_dir, default_device=args.device)))
        return 0
    if args.score:
        print(json.dumps(score_text_nll(args.score, args.text or "def f(x): return x", device=args.device), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
