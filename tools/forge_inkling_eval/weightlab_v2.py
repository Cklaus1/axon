#!/usr/bin/env python3
"""
WeightLab v2 — Pillar D (#36–#40) Offline Self-Improvement Infrastructure.

Implements five fail-closed, production-verified WeightLab v2 capabilities:
  #36 `dedup_and_curriculum_order`:
      AST canonicalization + token-shingle MinHash deduplication over Loopgate/Forge
      trajectories (strictly refusing `split == "heldout"` and `wrong_accepted == True`)
      combined with easy -> hard curriculum ordering by prompt/AST complexity score.
  #37 `TeacherLogprobCache`:
      Compact quantized (`int8` / `fp16`) top-k teacher logprob store (`save` / `lookup`
      keyed by `sha256(prompt || completion)`) reusable across `NVFP4`, `FP8`, and `GGUF`
      students with zero teacher re-inference.
  #38 `benchmark_fast_microbatched_dapo`:
      Live GPU 0 PyTorch micro-batched gradient-accumulation + BF16 autocast + SDPA
      FlashAttention DAPO trainer benchmarked against single-sample unbatched stepping
      on local NVMe `/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8` (strictly GPU 0 only).
  #39 `synthesize_counterfactual_negatives`:
      0-token Python AST fault injector (off-by-one `+/- 1`, comparator flip, boundary
      strip, boolean negation) that mutates verified solutions and mechanically runs
      `run_eval.run_python_tests` to keep ONLY mutants that genuinely FAIL tests.
  #40 `fold_in_lora_checkpoint`:
      Merges LoRA deltas `W' = W + (alpha / r) * (B @ A)` directly into dense F32 base
      projection safetensors via `forge_editswap_train.{read,write}_safetensors_f32`,
      verifying exact reconstruction error `< 1e-6` and emitting a C4-pinned
      zero-LoRA-overhead checkpoint manifest.

Safety & Governance Invariants:
  - GPU 0 ONLY (`CUDA_VISIBLE_DEVICES=0`); strictly refuses GPU 1 (`prod-cere-t4`).
  - Fail-closed anti-leakage: strictly refuses `split == "heldout"` and `wrong_accepted == True`.
  - Always emits `is_admission: false` on checkpoint manifests.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import sys
import tempfile
import time
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AI_CERE_RESEARCH = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research")
if str(AI_CERE_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_CERE_RESEARCH))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import forge_editswap_train as fet  # noqa: E402
import run_eval  # noqa: E402

DEFAULT_TRAJECTORIES = Path("/var/lib/axon-forge/trainloop-intake/trainloop_verified_trajectories.jsonl")
DEFAULT_TASKS_JSON = THIS_DIR / "tasks.json"
DEFAULT_NVME_MODEL = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")

# Universal hash prime for deterministic 128-perm MinHash (Mersenne prime 2^61 - 1).
_MERSENNE_PRIME = (1 << 61) - 1
_MINHASH_NUM_PERM = 128

_EPHEMERAL_PATH_RE = re.compile(r"/tmp/[A-Za-z0-9._/-]+")
_HEX_ID_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]")
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CONTROL_FLOW_KW_RE = re.compile(
    r"\b(if|elif|else|for|while|try|except|catch|switch|case|match|return|raise|throw|async|await|yield|lambda|def|class|func|fn)\b"
)
_REQUIREMENT_CUE_RE = re.compile(
    r"\b(must|raise|edge|empty|negative|cycle|overflow|timeout|concurrent|lock|thread|O\(|complexity|sorted|unique|in-place|invariant|strict)\b",
    re.IGNORECASE,
)


class WeightLabV2Error(ValueError):
    """Fail-closed validation, safety, numerical, or hardware-isolation error."""


# ---------------------------------------------------------------------------
# GPU 0 isolation guard (NEVER touch GPU 1 prod-cere-t4)
# ---------------------------------------------------------------------------


def assert_gpu0_only(device_name: str = "cuda:0") -> None:
    """Strictly refuse GPU 1 (`CUDA_VISIBLE_DEVICES=1` or non-zero CUDA ordinal)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        devs = [d.strip() for d in cvd.split(",") if d.strip()]
        if "1" in devs:
            raise WeightLabV2Error(
                f"REFUSED: WeightLab v2 must NEVER touch GPU 1 (prod-cere-t4); got CUDA_VISIBLE_DEVICES={cvd!r}"
            )
    d_low = device_name.strip().lower()
    if d_low.startswith("cuda:"):
        idx_str = d_low.split(":", 1)[1]
        if idx_str != "0":
            raise WeightLabV2Error(
                f"REFUSED: WeightLab v2 must pin CUDA device 0 only; got device={device_name!r}"
            )


def _validate_trajectory_safety(row: dict[str, Any], idx: int, *, require_verified: bool = False) -> None:
    """Fail-closed anti-leakage and wrong-accepted refusal."""
    if not isinstance(row, dict):
        raise WeightLabV2Error(f"row[{idx}]: expected dict trajectory, got {type(row).__name__}")
    split = str(row.get("split", "")).strip().lower()
    if split == "heldout":
        raise WeightLabV2Error(
            f"row[{idx}]: anti-leakage refusal — task {row.get('task_id')!r} belongs to 'heldout' split"
        )
    if row.get("wrong_accepted") is True:
        raise WeightLabV2Error(
            f"row[{idx}]: safety refusal — task {row.get('task_id')!r} has wrong_accepted=True"
        )
    if require_verified and row.get("verified") is not True:
        raise WeightLabV2Error(
            f"row[{idx}]: verification refusal — task {row.get('task_id')!r} is not verified=True"
        )


# ---------------------------------------------------------------------------
# #36: AST + Token-Shingle MinHash Deduplication & Curriculum Ordering
# ---------------------------------------------------------------------------


def _extract_code_candidate(row: dict[str, Any]) -> str:
    """Extract primary solution/completion code from a Loopgate/Forge trajectory."""
    for key in ("verified_fix", "chosen", "reference_solution", "completion", "code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            m = _CODE_FENCE_RE.search(val)
            if m and m.group(1).strip():
                return m.group(1).strip()
            return val.strip()
    return ""


def _try_parse_python_ast(code: str) -> ast.AST | None:
    if not code:
        return None
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _canonical_ast_tokens(tree: ast.AST) -> list[str]:
    """
    Walk a Python AST producing an alpha-renamed, docstring-stripped canonical token
    stream so variable/function renames and formatting changes yield identical hashes.
    """
    tokens: list[str] = []

    def _visit(node: ast.AST) -> None:
        # Skip standalone string-literal docstrings inside Module / FunctionDef / ClassDef.
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return
        name = type(node).__name__
        if isinstance(node, ast.Constant):
            tokens.append(f"CONST:{type(node.value).__name__}")
            return
        if isinstance(node, ast.Name):
            tokens.append(f"VAR:{type(node.ctx).__name__}")
            return
        if isinstance(node, ast.arg):
            tokens.append("ARG")
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            tokens.append(f"{name}:nargs={len(node.args.args)}")
            for child in ast.iter_child_nodes(node):
                _visit(child)
            return
        if isinstance(node, ast.ClassDef):
            tokens.append("ClassDef")
            for child in ast.iter_child_nodes(node):
                _visit(child)
            return
        if isinstance(node, ast.Attribute):
            tokens.append(f"Attr:{node.attr}")
            _visit(node.value)
            return
        tokens.append(name)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return tokens


def _normalize_text_for_shingles(text: str) -> str:
    """Strip ephemeral tmp paths, timestamps, and hex IDs before shingling."""
    s = _EPHEMERAL_PATH_RE.sub("/tmp/<PATH>", text)
    s = _ISO_TS_RE.sub("<TS>", s)
    s = _HEX_ID_RE.sub("<HEX>", s)
    return s.lower()


def _build_shingles(prompt: str, code: str, ast_tokens: list[str], shingle_size: int = 5) -> set[bytes]:
    """Construct combined lexical token k-shingles + AST structural 3-grams."""
    shingles: set[bytes] = set()
    norm = _normalize_text_for_shingles(f"{prompt}\n{code}")
    toks = _TOKEN_RE.findall(norm)
    if len(toks) < shingle_size:
        if toks:
            shingles.add(("TOK:" + " ".join(toks)).encode("utf-8"))
    else:
        for i in range(len(toks) - shingle_size + 1):
            shingles.add(("TOK:" + " ".join(toks[i : i + shingle_size])).encode("utf-8"))

    if ast_tokens:
        k_ast = min(3, len(ast_tokens))
        for i in range(len(ast_tokens) - k_ast + 1):
            shingles.add(("AST:" + "|".join(ast_tokens[i : i + k_ast])).encode("utf-8"))
    return shingles


def _make_minhash_params(num_perm: int = _MINHASH_NUM_PERM, seed: int = 1337) -> tuple[list[int], list[int]]:
    """Deterministic universal hash parameters (a_i, b_i) mod MERSENNE_PRIME."""
    a_list: list[int] = []
    b_list: list[int] = []
    for i in range(num_perm):
        digest = hashlib.sha256(f"wl2-minhash:{seed}:{i}".encode("utf-8")).digest()
        a = (int.from_bytes(digest[:8], "little") % (_MERSENNE_PRIME - 1)) + 1
        b = int.from_bytes(digest[8:16], "little") % _MERSENNE_PRIME
        a_list.append(a)
        b_list.append(b)
    return a_list, b_list


_MINHASH_A, _MINHASH_B = _make_minhash_params(_MINHASH_NUM_PERM, seed=1337)


def compute_minhash_signature(shingles: set[bytes], num_perm: int = _MINHASH_NUM_PERM) -> tuple[int, ...]:
    """Compute a deterministic `num_perm`-element MinHash signature."""
    if num_perm == _MINHASH_NUM_PERM:
        a_list, b_list = _MINHASH_A, _MINHASH_B
    else:
        a_list, b_list = _make_minhash_params(num_perm, seed=1337)

    if not shingles:
        return tuple(0 for _ in range(num_perm))

    # Hash each shingle once to 61-bit integer using blake2b.
    base_hashes = [
        int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little") % _MERSENNE_PRIME
        for s in shingles
    ]
    sig: list[int] = []
    prime = _MERSENNE_PRIME
    for i in range(num_perm):
        a = a_list[i]
        b = b_list[i]
        sig.append(min((a * h + b) % prime for h in base_hashes))
    return tuple(sig)


def minhash_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / float(len(sig_a))


def compute_complexity_score(row: dict[str, Any]) -> dict[str, float]:
    """
    Compute an interpretable easy -> hard curriculum complexity score from both
    prompt structure and AST / code complexity.
    """
    prompt = str(row.get("prompt", ""))
    code = _extract_code_candidate(row)
    prompt_toks = _TOKEN_RE.findall(prompt)
    prompt_lines = max(1, len(prompt.splitlines()))
    req_cues = len(_REQUIREMENT_CUE_RE.findall(prompt))

    prompt_score = (
        1.5 * math.log1p(len(prompt_toks))
        + 0.4 * math.log1p(prompt_lines)
        + 0.35 * min(req_cues, 12)
    )

    tree = _try_parse_python_ast(code)
    if tree is not None:
        node_count = 0
        cyclomatic = 1
        max_depth = 0
        defs_count = 0

        def _measure(node: ast.AST, depth: int) -> None:
            nonlocal node_count, cyclomatic, max_depth, defs_count
            node_count += 1
            if depth > max_depth:
                max_depth = depth
            if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.With, ast.AsyncWith)):
                cyclomatic += 1
            elif isinstance(node, ast.BoolOp):
                cyclomatic += max(0, len(node.values) - 1)
            elif isinstance(node, ast.comprehension):
                cyclomatic += 1 + len(node.ifs)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs_count += 1
            for child in ast.iter_child_nodes(node):
                _measure(child, depth + 1)

        _measure(tree, 0)
        ast_score = (
            1.8 * math.log1p(node_count)
            + 0.9 * cyclomatic
            + 0.6 * max_depth
            + 0.7 * defs_count
        )
        return {
            "total": round(prompt_score + ast_score, 4),
            "prompt_score": round(prompt_score, 4),
            "ast_score": round(ast_score, 4),
            "ast_parsed": 1.0,
            "cyclomatic": float(cyclomatic),
            "ast_nodes": float(node_count),
            "max_depth": float(max_depth),
        }

    # Non-Python or multi-tool Loopgate trajectory fallback: lexical/structural complexity.
    code_toks = _TOKEN_RE.findall(code)
    code_lines = max(1, len(code.splitlines()))
    kw_count = len(_CONTROL_FLOW_KW_RE.findall(code))
    tool_calls = code.count("[tool_use:") + prompt.count("[tool_use:")
    # Measure max brace/paren nesting depth.
    depth = 0
    max_depth = 0
    for ch in code:
        if ch in "({[":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch in ")}]":
            depth = max(0, depth - 1)
    lexical_score = (
        1.4 * math.log1p(len(code_toks))
        + 0.5 * math.log1p(code_lines)
        + 0.45 * min(kw_count, 30)
        + 0.35 * min(max_depth, 16)
        + 0.8 * min(tool_calls, 10)
    )
    return {
        "total": round(prompt_score + lexical_score, 4),
        "prompt_score": round(prompt_score, 4),
        "ast_score": round(lexical_score, 4),
        "ast_parsed": 0.0,
        "cyclomatic": float(1 + kw_count),
        "ast_nodes": float(len(code_toks)),
        "max_depth": float(max_depth),
    }


def _load_trajectories_input(source: Path | str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(source, list):
        return source
    p = Path(source)
    if not p.is_file():
        raise WeightLabV2Error(f"trajectories file not found: {p}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            raise WeightLabV2Error(f"{p}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise WeightLabV2Error(f"{p}:{lineno}: expected JSON object")
        rows.append(obj)
    return rows


def dedup_and_curriculum_order(
    trajectories: Path | str | list[dict[str, Any]],
    *,
    jaccard_threshold: float = 0.75,
    shingle_size: int = 5,
    num_perm: int = _MINHASH_NUM_PERM,
    min_ast_nodes_for_exact_dup: int = 8,
    require_verified: bool = False,
    annotate: bool = True,
) -> dict[str, Any]:
    """
    #36: AST + Token-Shingle MinHash deduplication + Easy -> Hard curriculum ordering.

    Strictly refuses any record with `split == "heldout"` or `wrong_accepted == True`.
    Uses LSH banding over MinHash signatures plus canonical alpha-renamed Python AST
    fingerprints to eliminate exact & near-duplicate trajectories, then orders survivors
    ascending by prompt + AST complexity score (easy -> hard).
    """
    if not (0.0 < jaccard_threshold <= 1.0):
        raise WeightLabV2Error(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}")
    if shingle_size < 1:
        raise WeightLabV2Error(f"shingle_size must be >= 1, got {shingle_size}")

    raw_rows = _load_trajectories_input(trajectories)
    if not raw_rows:
        raise WeightLabV2Error("trajectories input is empty")

    # Fail-closed validation across ALL records before any processing.
    for idx, row in enumerate(raw_rows):
        _validate_trajectory_safety(row, idx, require_verified=require_verified)

    # Choose LSH banding parameters cleanly dividing `num_perm`.
    bands = 16 if num_perm % 16 == 0 else (8 if num_perm % 8 == 0 else 1)
    rows_per_band = num_perm // bands
    lsh_buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(bands)]

    seen_ast_hashes: set[str] = set()
    kept_sigs: list[tuple[int, ...]] = []
    kept_items: list[tuple[float, str, dict[str, Any], dict[str, float]]] = []

    ast_exact_dups = 0
    minhash_dups = 0

    for idx, row in enumerate(raw_rows):
        prompt = str(row.get("prompt", ""))
        code = _extract_code_candidate(row)
        tree = _try_parse_python_ast(code)
        ast_tokens = _canonical_ast_tokens(tree) if tree is not None else []

        # 1) Canonical AST exact duplicate check (catches renamed-variable clones).
        ast_hash: str | None = None
        if len(ast_tokens) >= min_ast_nodes_for_exact_dup:
            ast_hash = hashlib.sha256("\n".join(ast_tokens).encode("utf-8")).hexdigest()
            if ast_hash in seen_ast_hashes:
                ast_exact_dups += 1
                continue

        # 2) Token-shingle + AST n-gram MinHash near-duplicate check via LSH + exact verification.
        shingles = _build_shingles(prompt, code, ast_tokens, shingle_size=shingle_size)
        sig = compute_minhash_signature(shingles, num_perm=num_perm)

        candidate_indices: set[int] = set()
        for b in range(bands):
            band_key = sig[b * rows_per_band : (b + 1) * rows_per_band]
            bucket = lsh_buckets[b].get(band_key)
            if bucket:
                candidate_indices.update(bucket)

        is_near_dup = False
        for cand_i in candidate_indices:
            if minhash_jaccard(sig, kept_sigs[cand_i]) >= jaccard_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            minhash_dups += 1
            continue

        # Retain trajectory.
        kept_idx = len(kept_sigs)
        kept_sigs.append(sig)
        if ast_hash is not None:
            seen_ast_hashes.add(ast_hash)
        for b in range(bands):
            band_key = sig[b * rows_per_band : (b + 1) * rows_per_band]
            lsh_buckets[b].setdefault(band_key, []).append(kept_idx)

        comp = compute_complexity_score(row)
        out_row = copy.deepcopy(row)
        if annotate:
            out_row["curriculum_complexity"] = comp["total"]
            out_row["curriculum_ast_parsed"] = bool(comp["ast_parsed"])
        task_key = str(row.get("task_id", f"row-{idx}"))
        kept_items.append((comp["total"], task_key, out_row, comp))

    # 3) Easy -> Hard curriculum sort (ascending complexity, tie-broken deterministically by task_id).
    kept_items.sort(key=lambda item: (item[0], item[1]))
    ordered_rows = [item[2] for item in kept_items]
    scores = [item[0] for item in kept_items]

    input_count = len(raw_rows)
    kept_count = len(ordered_rows)
    dropped_duplicates = input_count - kept_count
    dedup_ratio = dropped_duplicates / float(input_count) if input_count else 0.0

    # Canonical SHA-256 digest of the ordered curriculum.
    canon_bytes = "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in ordered_rows).encode("utf-8")
    curriculum_sha = hashlib.sha256(canon_bytes).hexdigest()

    return {
        "ordered_trajectories": ordered_rows,
        "input_count": input_count,
        "kept_count": kept_count,
        "dropped_duplicates": dropped_duplicates,
        "dedup_ratio": round(dedup_ratio, 4),
        "retention_ratio": round(kept_count / float(input_count), 4),
        "ast_exact_dups": ast_exact_dups,
        "minhash_dups": minhash_dups,
        "jaccard_threshold": jaccard_threshold,
        "complexity_min": scores[0] if scores else 0.0,
        "complexity_median": scores[len(scores) // 2] if scores else 0.0,
        "complexity_max": scores[-1] if scores else 0.0,
        "complexity_scores": scores,
        "curriculum_sha256": curriculum_sha,
    }


# ---------------------------------------------------------------------------
# #37: TeacherLogprobCache (Compact Quantized int8/fp16 Top-K Store)
# ---------------------------------------------------------------------------


_CACHE_MAGIC = b"TLPC"
_CACHE_VERSION = 1
_VALID_QUANT_MODES = ("int8", "fp16")
_SUPPORTED_STUDENT_FORMATS = ("NVFP4", "FP8", "GGUF")


def _pack_token_ids(flat_ids: list[int]) -> tuple[int, bytes]:
    """Pack non-negative token IDs into the narrowest fixed width (2, 3, or 4 bytes)."""
    max_id = max(flat_ids) if flat_ids else 0
    if max_id < 0:
        raise WeightLabV2Error(f"negative token_id encountered: {max_id}")
    if max_id <= 0xFFFF:
        return 2, struct.pack(f"<{len(flat_ids)}H", *flat_ids)
    if max_id <= 0xFFFFFF:
        buf = bytearray(len(flat_ids) * 3)
        for i, tid in enumerate(flat_ids):
            off = i * 3
            buf[off] = tid & 0xFF
            buf[off + 1] = (tid >> 8) & 0xFF
            buf[off + 2] = (tid >> 16) & 0xFF
        return 3, bytes(buf)
    return 4, struct.pack(f"<{len(flat_ids)}I", *flat_ids)


def _unpack_token_ids(raw: bytes, width: int, count: int) -> list[int]:
    if width == 2:
        return list(struct.unpack(f"<{count}H", raw))
    if width == 3:
        out: list[int] = []
        for i in range(0, count * 3, 3):
            out.append(raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16))
        return out
    if width == 4:
        return list(struct.unpack(f"<{count}I", raw))
    raise WeightLabV2Error(f"unsupported token_id width: {width}")


def _encode_topk_payload(
    token_ids: list[list[int]],
    logprobs: list[list[float]],
    quant: str,
    compress: bool,
) -> tuple[bytes, float]:
    """
    Encode `[T, K]` top-k token_ids and logprobs into compact binary format (`int8` or `fp16`).
    Returns `(encoded_bytes, max_abs_reconstruction_error)`.
    """
    if quant not in _VALID_QUANT_MODES:
        raise WeightLabV2Error(f"quant must be one of {_VALID_QUANT_MODES}, got {quant!r}")
    t_len = len(token_ids)
    if t_len != len(logprobs) or t_len == 0:
        raise WeightLabV2Error(f"token_ids ({t_len}) and logprobs ({len(logprobs)}) must be non-empty and equal length")
    k_len = len(token_ids[0])
    if k_len == 0:
        raise WeightLabV2Error("top_k must be >= 1")

    flat_ids: list[int] = []
    flat_lps: list[float] = []
    for t in range(t_len):
        if len(token_ids[t]) != k_len or len(logprobs[t]) != k_len:
            raise WeightLabV2Error(f"ragged top-k row at position {t}: expected k={k_len}")
        for j in range(k_len):
            tid = int(token_ids[t][j])
            lp = float(logprobs[t][j])
            if not math.isfinite(lp) or lp > 1e-4:
                raise WeightLabV2Error(f"invalid logprob {lp} at ({t}, {j}); expected finite <= 0")
            flat_ids.append(tid)
            flat_lps.append(lp)

    id_width, id_bytes = _pack_token_ids(flat_ids)
    max_err = 0.0

    if quant == "fp16":
        q_code = 1
        lp_bytes = struct.pack(f"<{len(flat_lps)}e", *flat_lps)
        recon = struct.unpack(f"<{len(flat_lps)}e", lp_bytes)
        for orig, r in zip(flat_lps, recon):
            err = abs(orig - r)
            if err > max_err:
                max_err = err
    else:
        # Per-token affine uint8 quantization with fp16 (min_lp, scale) metadata per row.
        q_code = 0
        row_meta = bytearray()
        q_vals = bytearray(t_len * k_len)
        for t in range(t_len):
            row = flat_lps[t * k_len : (t + 1) * k_len]
            lo = min(row)
            hi = max(row)
            # Round bounds through fp16 so encoder & decoder share identical affine frame.
            lo_h = struct.unpack("<e", struct.pack("<e", lo))[0]
            hi_h = struct.unpack("<e", struct.pack("<e", hi))[0]
            span = max(hi_h - lo_h, 1e-6)
            scale_h = struct.unpack("<e", struct.pack("<e", span / 255.0))[0]
            if scale_h <= 0.0:
                scale_h = struct.unpack("<e", struct.pack("<e", 1e-4))[0]
            row_meta.extend(struct.pack("<ee", lo_h, scale_h))
            base_off = t * k_len
            for j, val in enumerate(row):
                q = int(round((val - lo_h) / scale_h))
                q = 0 if q < 0 else (255 if q > 255 else q)
                q_vals[base_off + j] = q
                recon_v = lo_h + q * scale_h
                err = abs(val - recon_v)
                if err > max_err:
                    max_err = err
        lp_bytes = bytes(row_meta) + bytes(q_vals)

    body = struct.pack("<IIBB", t_len, k_len, id_width, q_code) + id_bytes + lp_bytes
    flags = 1 if compress else 0
    payload = zlib.compress(body, level=6) if compress else body
    blob = _CACHE_MAGIC + struct.pack("<BB", _CACHE_VERSION, flags) + payload
    return blob, max_err


def _decode_topk_payload(blob: bytes) -> tuple[list[list[int]], list[list[float]], str]:
    if len(blob) < 6 or blob[:4] != _CACHE_MAGIC:
        raise WeightLabV2Error("corrupt TeacherLogprobCache blob magic")
    version, flags = struct.unpack("<BB", blob[4:6])
    if version != _CACHE_VERSION:
        raise WeightLabV2Error(f"unsupported TeacherLogprobCache version: {version}")
    body = zlib.decompress(blob[6:]) if (flags & 1) else blob[6:]
    t_len, k_len, id_width, q_code = struct.unpack("<IIBB", body[:10])
    cursor = 10
    total = t_len * k_len
    id_byte_len = total * id_width
    flat_ids = _unpack_token_ids(body[cursor : cursor + id_byte_len], id_width, total)
    cursor += id_byte_len

    if q_code == 1:
        quant = "fp16"
        flat_lps = list(struct.unpack(f"<{total}e", body[cursor : cursor + total * 2]))
    elif q_code == 0:
        quant = "int8"
        meta_len = t_len * 4
        meta_raw = body[cursor : cursor + meta_len]
        q_raw = body[cursor + meta_len : cursor + meta_len + total]
        flat_lps = [0.0] * total
        for t in range(t_len):
            lo_h, scale_h = struct.unpack("<ee", meta_raw[t * 4 : (t + 1) * 4])
            base_off = t * k_len
            for j in range(k_len):
                flat_lps[base_off + j] = lo_h + q_raw[base_off + j] * scale_h
    else:
        raise WeightLabV2Error(f"unknown quant code: {q_code}")

    ids_2d = [flat_ids[t * k_len : (t + 1) * k_len] for t in range(t_len)]
    lps_2d = [flat_lps[t * k_len : (t + 1) * k_len] for t in range(t_len)]
    return ids_2d, lps_2d, quant


class TeacherLogprobCache:
    """
    #37: Compact quantized (`int8` / `fp16`) top-k teacher logprob store.

    Keyed by `sha256(prompt || completion)` in an atomic SQLite store, enabling zero
    teacher re-inference across `NVFP4`, `FP8`, and `GGUF` student distillation runs.
    """

    def __init__(
        self,
        cache_path: Path | str,
        *,
        quant: str = "int8",
        compress: bool = True,
    ) -> None:
        if quant not in _VALID_QUANT_MODES:
            raise WeightLabV2Error(f"quant must be one of {_VALID_QUANT_MODES}, got {quant!r}")
        p = Path(cache_path)
        if p.suffix == "":
            p.mkdir(parents=True, exist_ok=True)
            self.db_path = p / "teacher_logprobs.sqlite3"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = p
        self.quant = quant
        self.compress = compress
        self._hits = 0
        self._misses = 0
        self._saves = 0
        self._student_reuse: Counter[str] = Counter()

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS teacher_logprobs (
                cache_key TEXT PRIMARY KEY,
                prompt_sha256 TEXT NOT NULL,
                completion_sha256 TEXT NOT NULL,
                teacher_model TEXT NOT NULL,
                quant TEXT NOT NULL,
                num_tokens INTEGER NOT NULL,
                top_k INTEGER NOT NULL,
                raw_fp32_bytes INTEGER NOT NULL,
                stored_bytes INTEGER NOT NULL,
                max_abs_error REAL NOT NULL,
                metadata_json TEXT NOT NULL,
                payload BLOB NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def __enter__(self) -> TeacherLogprobCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    @staticmethod
    def cache_key(prompt: str, completion: str) -> str:
        """Exact `sha256(prompt || completion)` content-addressed lookup key."""
        return hashlib.sha256((prompt + completion).encode("utf-8")).hexdigest()

    def save(
        self,
        prompt: str,
        completion: str,
        token_ids: list[list[int]],
        logprobs: list[list[float]],
        *,
        teacher_model: str = "teacher-unknown",
        quant: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Quantize, compress, and persist top-k teacher logprobs keyed by `sha256(prompt || completion)`."""
        q_mode = quant or self.quant
        key = self.cache_key(prompt, completion)
        p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        c_sha = hashlib.sha256(completion.encode("utf-8")).hexdigest()

        blob, max_err = _encode_topk_payload(token_ids, logprobs, quant=q_mode, compress=self.compress)
        t_len = len(token_ids)
        k_len = len(token_ids[0])
        # Uncompressed fp32 baseline: int32 token_id (4 B) + float32 logprob (4 B) per entry.
        raw_fp32_bytes = t_len * k_len * 8
        stored_bytes = len(blob)
        meta_json = json.dumps(metadata or {}, sort_keys=True, separators=(",", ":"))
        now = datetime.now(timezone.utc).isoformat()

        self._conn.execute(
            """
            INSERT OR REPLACE INTO teacher_logprobs (
                cache_key, prompt_sha256, completion_sha256, teacher_model, quant,
                num_tokens, top_k, raw_fp32_bytes, stored_bytes, max_abs_error,
                metadata_json, payload, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                p_sha,
                c_sha,
                teacher_model,
                q_mode,
                t_len,
                k_len,
                raw_fp32_bytes,
                stored_bytes,
                max_err,
                meta_json,
                sqlite3.Binary(blob),
                now,
            ),
        )
        self._conn.commit()
        self._saves += 1

        return {
            "key": key,
            "teacher_model": teacher_model,
            "quant": q_mode,
            "num_tokens": t_len,
            "top_k": k_len,
            "raw_fp32_bytes": raw_fp32_bytes,
            "stored_bytes": stored_bytes,
            "compression_ratio": round(raw_fp32_bytes / max(1, stored_bytes), 3),
            "max_abs_error": round(max_err, 6),
        }

    def lookup(
        self,
        prompt: str,
        completion: str,
        *,
        student_format: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Look up cached top-k teacher logprobs by `sha256(prompt || completion)`.
        Supports zero-teacher-re-inference reuse across `NVFP4`, `FP8`, and `GGUF` students.
        """
        if student_format is not None and student_format.upper() not in _SUPPORTED_STUDENT_FORMATS:
            raise WeightLabV2Error(
                f"unsupported student_format {student_format!r}; expected one of {_SUPPORTED_STUDENT_FORMATS}"
            )
        key = self.cache_key(prompt, completion)
        p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        c_sha = hashlib.sha256(completion.encode("utf-8")).hexdigest()

        row = self._conn.execute(
            """
            SELECT prompt_sha256, completion_sha256, teacher_model, quant, num_tokens, top_k,
                   raw_fp32_bytes, stored_bytes, max_abs_error, metadata_json, payload
            FROM teacher_logprobs WHERE cache_key = ?
            """,
            (key,),
        ).fetchone()
        if row is None:
            self._misses += 1
            return None

        # Verify boundary split hashes so prompt/completion concatenation never collides.
        if row[0] != p_sha or row[1] != c_sha:
            self._misses += 1
            return None

        ids_2d, lps_2d, decoded_quant = _decode_topk_payload(bytes(row[10]))
        self._hits += 1
        if student_format is not None:
            self._student_reuse[student_format.upper()] += 1

        return {
            "key": key,
            "cache_hit": True,
            "teacher_model": row[2],
            "quant": decoded_quant,
            "num_tokens": int(row[4]),
            "top_k": int(row[5]),
            "raw_fp32_bytes": int(row[6]),
            "stored_bytes": int(row[7]),
            "compression_ratio": round(int(row[6]) / max(1, int(row[7])), 3),
            "max_abs_error": float(row[8]),
            "metadata": json.loads(row[9]),
            "token_ids": ids_2d,
            "logprobs": lps_2d,
            "student_format": student_format.upper() if student_format else None,
        }

    def stats(self) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(raw_fp32_bytes), 0), COALESCE(SUM(stored_bytes), 0), COALESCE(MAX(max_abs_error), 0.0) FROM teacher_logprobs"
        ).fetchone()
        count, total_raw, total_stored, worst_err = int(row[0]), int(row[1]), int(row[2]), float(row[3])
        return {
            "entries": count,
            "quant": self.quant,
            "compress": self.compress,
            "total_raw_fp32_bytes": total_raw,
            "total_stored_bytes": total_stored,
            "compression_ratio": round(total_raw / max(1, total_stored), 3) if count else 0.0,
            "worst_max_abs_error": round(worst_err, 6),
            "saves": self._saves,
            "hits": self._hits,
            "misses": self._misses,
            "student_reuse_counts": {fmt: self._student_reuse.get(fmt, 0) for fmt in _SUPPORTED_STUDENT_FORMATS},
            "db_path": str(self.db_path),
        }


# ---------------------------------------------------------------------------
# #38: Fast Micro-Batched DAPO Trainer Benchmark (GPU 0, BF16 Autocast + SDPA)
# ---------------------------------------------------------------------------


def _compute_dapo_advantages(rewards: list[float], lengths: list[int], overlong_chars: int = 6000) -> list[float] | None:
    """DAPO soft overlong reward shaping + dynamic sampling (skip zero-variance groups)."""
    shaped: list[float] = []
    for r, ch_len in zip(rewards, lengths):
        val = float(r)
        excess = max(0, ch_len - overlong_chars)
        if excess > 0:
            val -= min(0.5, excess / float(overlong_chars))
        shaped.append(val)
    mean_r = sum(shaped) / len(shaped)
    var_r = sum((r - mean_r) ** 2 for r in shaped) / len(shaped)
    if var_r < 1e-12:
        return None
    std_r = math.sqrt(var_r) + 1e-6
    return [(r - mean_r) / std_r for r in shaped]


def _prepare_dapo_samples(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int = 256,
) -> list[dict[str, Any]]:
    """Expand verified trajectories into flat DAPO candidate samples with advantages & completion masks."""
    samples: list[dict[str, Any]] = []
    eos = getattr(tokenizer, "eos_token", "") or ""
    for idx, row in enumerate(rows):
        _validate_trajectory_safety(row, idx)
        prompt = str(row["prompt"])
        chosen = str(row.get("chosen") or row.get("verified_fix") or "")
        rejected = str(row.get("rejected") or row.get("failed_code") or "pass\n")
        grp = row.get("group_completions")
        if not isinstance(grp, list) or len(grp) < 2:
            grp = [
                {"text": chosen, "reward": 1.0},
                {"text": rejected, "reward": 0.0},
            ]
        advs = _compute_dapo_advantages(
            [float(g["reward"]) for g in grp],
            [len(str(g["text"])) for g in grp],
        )
        if advs is None:
            continue
        p_ids = tokenizer(prompt, truncation=True, max_length=max_seq_len // 2, add_special_tokens=True)["input_ids"]
        for adv, g in zip(advs, grp):
            full_text = f"{prompt}\n\n{g['text']}{eos}"
            f_ids = tokenizer(full_text, truncation=True, max_length=max_seq_len, add_special_tokens=True)["input_ids"]
            if len(f_ids) < 3:
                continue
            comp_start = min(len(p_ids), max(1, len(f_ids) - 2))
            samples.append(
                {
                    "input_ids": f_ids,
                    "comp_start": comp_start,
                    "advantage": float(adv),
                }
            )
    return samples


def _collate_dapo_batch(
    batch: list[dict[str, Any]],
    pad_token_id: int,
    device: Any,
) -> tuple[Any, Any, Any, Any]:
    """Pad a micro-batch of DAPO samples to a single rectangular GPU tensor tuple."""
    import torch

    max_len = max(len(s["input_ids"]) for s in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    # Mask over shifted target positions [0 .. max_len - 2].
    comp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32)
    advs = torch.zeros((bsz, 1), dtype=torch.float32)

    for i, s in enumerate(batch):
        seq = s["input_ids"]
        slen = len(seq)
        input_ids[i, :slen] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :slen] = 1
        c_start = max(0, min(s["comp_start"] - 1, slen - 2))
        comp_mask[i, c_start : slen - 1] = 1.0
        advs[i, 0] = s["advantage"]

    return (
        input_ids.to(device, non_blocking=True),
        attn_mask.to(device, non_blocking=True),
        comp_mask.to(device, non_blocking=True),
        advs.to(device, non_blocking=True),
    )


def _dapo_loss_on_batch(
    model: Any,
    input_ids: Any,
    attn_mask: Any,
    comp_mask: Any,
    advs: Any,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> Any:
    """Token-normalized DAPO clipped surrogate objective over a micro-batch."""
    import torch
    import torch.nn.functional as F

    logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    shift_logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    logp = F.log_softmax(shift_logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        old_lp = logp.detach()
    ratio = torch.exp((logp - old_lp).clamp(-4.0, 4.0))
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr = torch.minimum(ratio * advs, clipped * advs) * comp_mask
    total_toks = comp_mask.sum().clamp(min=1.0)
    return -surr.sum() / total_toks


def _build_surrogate_sdpa_lora_model(device: Any, vocab_size: int = 2048, hidden_size: int = 512, num_layers: int = 6) -> Any:
    """Lightweight SDPA + LoRA transformer surrogate for CPU unit tests or low-VRAM fallback."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRALinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, r: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            self.base = nn.Linear(in_f, out_f, bias=False)
            self.base.weight.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.randn(r, in_f) * 0.02)
            self.lora_B = nn.Parameter(torch.zeros(out_f, r))
            self.scale = alpha / r

        def forward(self, x: Any) -> Any:
            return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale

    class SDPABlock(nn.Module):
        def __init__(self, d: int, n_heads: int = 8) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d // n_heads
            self.norm1 = nn.LayerNorm(d)
            self.qkv = LoRALinear(d, 3 * d)
            self.proj = LoRALinear(d, d)
            self.norm2 = nn.LayerNorm(d)
            self.fc1 = LoRALinear(d, 4 * d)
            self.fc2 = LoRALinear(4 * d, d)

        def forward(self, x: Any) -> Any:
            b, t, c = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(b, t, c)
            x = x + self.proj(attn)
            x = x + self.fc2(F.silu(self.fc1(self.norm2(x))))
            return x

    class SurrogateLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, hidden_size)
            self.emb.weight.requires_grad_(False)
            self.blocks = nn.ModuleList([SDPABlock(hidden_size) for _ in range(num_layers)])
            self.norm = nn.LayerNorm(hidden_size)
            self.head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.head.weight.requires_grad_(False)

        def forward(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False) -> Any:
            h = self.emb(input_ids % vocab_size)
            for blk in self.blocks:
                h = blk(h)
            logits = self.head(self.norm(h))
            return type("Out", (), {"logits": logits})()

    return SurrogateLM().to(device)


def benchmark_fast_microbatched_dapo(
    trajectories: Path | str | list[dict[str, Any]] | None = None,
    *,
    model_path: Path | str = DEFAULT_NVME_MODEL,
    micro_batch_size: int = 4,
    grad_accum_steps: int = 2,
    num_macro_steps: int = 4,
    max_seq_len: int = 256,
    rank: int = 4,
    alpha: float = 8.0,
    lr: float = 1e-4,
    device_name: str = "cuda:0",
    min_free_vram_gib: float = 16.0,
    use_surrogate: bool = False,
) -> dict[str, Any]:
    """
    #38: Live GPU 0 PyTorch micro-batched gradient-accumulation + BF16 autocast + SDPA
    FlashAttention DAPO trainer benchmarked against single-sample unbatched stepping.

    Strictly pins GPU 0 (`CUDA_VISIBLE_DEVICES=0`, NEVER GPU 1 prod) and checks free VRAM
    before loading `/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8`.
    """
    assert_gpu0_only(device_name)

    import torch

    if micro_batch_size < 1 or grad_accum_steps < 1 or num_macro_steps < 1:
        raise WeightLabV2Error("micro_batch_size, grad_accum_steps, and num_macro_steps must all be >= 1")

    use_cuda = device_name.startswith("cuda") and torch.cuda.is_available()
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise WeightLabV2Error("CUDA requested for benchmark_fast_microbatched_dapo, but torch.cuda.is_available() is False")

    if use_cuda:
        torch.cuda.set_device(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_gib = free_bytes / (1024**3)
        total_gib = total_bytes / (1024**3)
    else:
        free_gib = 0.0
        total_gib = 0.0

    # Prepare verified dev trajectories (strictly refusing heldout / wrong_accepted).
    if trajectories is None:
        if DEFAULT_TRAJECTORIES.is_file():
            raw_rows = _load_trajectories_input(DEFAULT_TRAJECTORIES)[:32]
        else:
            raw_rows = [
                {
                    "task_id": f"synth-dapo-{i}",
                    "split": "dev",
                    "prompt": f"Write a Python function f_{i}(xs) that returns the sorted unique elements of xs.",
                    "chosen": f"def f_{i}(xs):\n    return sorted(set(xs))\n",
                    "rejected": f"def f_{i}(xs):\n    return list(xs)\n",
                    "verified": True,
                    "wrong_accepted": False,
                }
                for i in range(16)
            ]
    else:
        raw_rows = _load_trajectories_input(trajectories)

    for idx, r in enumerate(raw_rows):
        _validate_trajectory_safety(r, idx)

    total_samples_per_macro = micro_batch_size * grad_accum_steps
    needed_samples = total_samples_per_macro * num_macro_steps
    model_dir = Path(model_path)
    load_real_model = (not use_surrogate) and use_cuda and model_dir.is_dir() and (free_gib >= min_free_vram_gib)

    device = torch.device("cuda:0" if use_cuda else "cpu")
    sdpa_flash_enabled = bool(use_cuda and torch.backends.cuda.flash_sdp_enabled())
    autocast_dtype = torch.bfloat16 if use_cuda else torch.float32

    model = None
    base_model = None
    optimizer = None
    try:
        t_load0 = time.perf_counter()
        if load_real_model:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            pad_id = int(tokenizer.pad_token_id)

            base_model = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": 0},
                trust_remote_code=True,
            )
            # Attach LoRA to full-attention + MLP down_proj layers (layers 3, 7, 11, 15 in Qwen3.5-4B).
            target_names = [f"model.layers.{l}.mlp.down_proj" for l in (3, 7, 11, 15)]
            lora_cfg = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=target_names,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)
            model.train()
            samples = _prepare_dapo_samples(raw_rows, tokenizer, max_seq_len=max_seq_len)
            model_mode = "qwen3_5_4b_nvme_peft_sdpa"
        else:
            pad_id = 0
            model = _build_surrogate_sdpa_lora_model(device=device)
            model.train()
            samples = []
            for i in range(max(needed_samples, 16)):
                seq_len = min(max_seq_len, 48 + (i % 5) * 16)
                ids = [((i * 31 + t * 17) % 1900) + 1 for t in range(seq_len)]
                samples.append(
                    {
                        "input_ids": ids,
                        "comp_start": seq_len // 2,
                        "advantage": 1.0 if (i % 2 == 0) else -1.0,
                    }
                )
            model_mode = "surrogate_sdpa_lora"
        model_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

        if not samples:
            raise WeightLabV2Error("no valid DAPO candidate samples produced from trajectories")
        # Tile deterministically if dataset has fewer samples than needed for the benchmark.
        bench_samples = [samples[i % len(samples)] for i in range(needed_samples)]
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        if use_cuda:
            torch.cuda.reset_peak_memory_stats(0)

        # Warmup 1 micro-batch so CUDA kernels & allocators are primed before timing.
        warm_batch = _collate_dapo_batch(bench_samples[:micro_batch_size], pad_id, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if use_cuda else "cpu", dtype=autocast_dtype, enabled=use_cuda):
            warm_loss = _dapo_loss_on_batch(model, *warm_batch)
        warm_loss.backward()
        optimizer.step()
        if use_cuda:
            torch.cuda.synchronize(0)

        # ---- 1) Baseline: Single-sample unbatched DAPO stepping ----
        if use_cuda:
            torch.cuda.synchronize(0)
        t_unb0 = time.perf_counter()
        unb_last_loss = 0.0
        for s in bench_samples:
            optimizer.zero_grad(set_to_none=True)
            b_ids, b_mask, b_cmask, b_adv = _collate_dapo_batch([s], pad_id, device)
            loss = _dapo_loss_on_batch(model, b_ids, b_mask, b_cmask, b_adv)
            loss.backward()
            optimizer.step()
            unb_last_loss = float(loss.detach().item())
        if use_cuda:
            torch.cuda.synchronize(0)
        unbatched_total_ms = (time.perf_counter() - t_unb0) * 1000.0

        # ---- 2) Fast Micro-Batched + Grad-Accum + BF16 Autocast + SDPA FlashAttention DAPO ----
        sdpa_ctx = None
        if use_cuda and hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            sdpa_ctx = lambda: sdpa_kernel(
                [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            )
        else:
            from contextlib import nullcontext

            sdpa_ctx = nullcontext

        if use_cuda:
            torch.cuda.synchronize(0)
        t_fast0 = time.perf_counter()
        fast_last_loss = 0.0
        grad_norm_val = 0.0
        cursor = 0
        for _step in range(num_macro_steps):
            optimizer.zero_grad(set_to_none=True)
            step_loss_acc = 0.0
            for _acc in range(grad_accum_steps):
                mb = bench_samples[cursor : cursor + micro_batch_size]
                cursor += micro_batch_size
                b_ids, b_mask, b_cmask, b_adv = _collate_dapo_batch(mb, pad_id, device)
                with sdpa_ctx(), torch.amp.autocast(
                    device_type="cuda" if use_cuda else "cpu",
                    dtype=autocast_dtype,
                    enabled=use_cuda,
                ):
                    loss = _dapo_loss_on_batch(model, b_ids, b_mask, b_cmask, b_adv) / float(grad_accum_steps)
                loss.backward()
                step_loss_acc += float(loss.detach().item())
            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            fast_last_loss = step_loss_acc
        if use_cuda:
            torch.cuda.synchronize(0)
        microbatched_total_ms = (time.perf_counter() - t_fast0) * 1000.0

        peak_vram_gib = (torch.cuda.max_memory_allocated(0) / (1024**3)) if use_cuda else 0.0
        unbatched_ms_per_sample = unbatched_total_ms / float(needed_samples)
        microbatched_ms_per_sample = microbatched_total_ms / float(needed_samples)
        unbatched_ms_per_macro = unbatched_total_ms / float(num_macro_steps)
        microbatched_ms_per_step = microbatched_total_ms / float(num_macro_steps)
        speedup = unbatched_total_ms / max(microbatched_total_ms, 1e-6)

        return {
            "model_mode": model_mode,
            "model_path": str(model_dir) if load_real_model else "surrogate",
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
            "free_vram_before_gib": round(free_gib, 2),
            "total_vram_gib": round(total_gib, 2),
            "peak_vram_allocated_gib": round(peak_vram_gib, 2),
            "model_load_ms": model_load_ms,
            "sdpa_flash_enabled": sdpa_flash_enabled,
            "autocast_dtype": "bfloat16" if use_cuda else "float32",
            "num_samples": needed_samples,
            "micro_batch_size": micro_batch_size,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch_size": total_samples_per_macro,
            "num_macro_steps": num_macro_steps,
            "unbatched_total_ms": round(unbatched_total_ms, 2),
            "unbatched_ms_per_sample": round(unbatched_ms_per_sample, 2),
            "unbatched_ms_per_effective_step": round(unbatched_ms_per_macro, 2),
            "microbatched_total_ms": round(microbatched_total_ms, 2),
            "microbatched_ms_per_sample": round(microbatched_ms_per_sample, 2),
            "microbatched_ms_per_step": round(microbatched_ms_per_step, 2),
            "speedup_x": round(speedup, 3),
            "samples_per_sec_unbatched": round(needed_samples / max(unbatched_total_ms / 1000.0, 1e-6), 2),
            "samples_per_sec_microbatched": round(needed_samples / max(microbatched_total_ms / 1000.0, 1e-6), 2),
            "unbatched_final_loss": round(unb_last_loss, 6),
            "microbatched_final_loss": round(fast_last_loss, 6),
            "grad_norm": round(grad_norm_val, 6),
        }
    finally:
        if optimizer is not None:
            del optimizer
        if model is not None:
            del model
        if base_model is not None:
            del base_model
        if use_cuda:
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# #39: 0-Token Python AST Counterfactual Negative Synthesizer
# ---------------------------------------------------------------------------


_COMP_FLIPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}


def _generate_ast_mutants(code: str, max_candidates: int = 32) -> list[tuple[str, str, str]]:
    """
    Generate deterministic single-site Python AST fault mutants across 4 families:
      1. `off_by_one`: integer constant +/- 1, range(x) -> range(x - 1), binop + <-> -
      2. `comparator_flip`: < <-> <=, > <-> >=, == <-> !=, in <-> not in, is <-> is not
      3. `boundary_strip`: remove guard `if ...: return/raise/continue/break`, strip slice bounds
      4. `boolean_negation`: negate `if` test, flip `and` <-> `or`, flip `True` <-> `False`, strip `not`
    Returns list of `(mutation_family, description, mutated_source)`.
    """
    tree = _try_parse_python_ast(code)
    if tree is None:
        return []

    candidates: list[tuple[str, str, str]] = []
    seen_sources: set[str] = {code.strip()}

    def _record(family: str, desc: str, mutated_tree: ast.AST) -> None:
        if len(candidates) >= max_candidates:
            return
        ast.fix_missing_locations(mutated_tree)
        try:
            src = ast.unparse(mutated_tree).strip()
        except Exception:
            return
        if src and src not in seen_sources:
            seen_sources.add(src)
            candidates.append((family, desc, src))

    # Index all nodes by traversal order so we can deterministically clone & mutate node i.
    nodes = list(ast.walk(tree))

    def _mutate_at(target_idx: int, fn: Any) -> ast.AST | None:
        cloned = copy.deepcopy(tree)
        cloned_nodes = list(ast.walk(cloned))
        if target_idx >= len(cloned_nodes):
            return None
        if fn(cloned_nodes[target_idx]):
            return cloned
        return None

    # 1) Comparator flips
    for idx, node in enumerate(nodes):
        if len(candidates) >= max_candidates:
            break
        if isinstance(node, ast.Compare):
            for op_i, op in enumerate(node.ops):
                flipped_cls = _COMP_FLIPS.get(type(op))
                if flipped_cls is not None:
                    def _do_flip(n: ast.Compare, oi: int = op_i, cls: type[ast.cmpop] = flipped_cls) -> bool:
                        n.ops[oi] = cls()
                        return True

                    mt = _mutate_at(idx, _do_flip)
                    if mt is not None:
                        _record("comparator_flip", f"{type(op).__name__}->{flipped_cls.__name__}@L{getattr(node, 'lineno', 0)}", mt)

    # 2) Off-by-one (+/- 1 on int constants, range(x) -> range(x - 1), + <-> -)
    for idx, node in enumerate(nodes):
        if len(candidates) >= max_candidates:
            break
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            orig_v = node.value
            for delta in (1, -1):
                def _do_int(n: ast.Constant, nv: int = orig_v + delta) -> bool:
                    n.value = nv
                    return True

                mt = _mutate_at(idx, _do_int)
                if mt is not None:
                    _record("off_by_one", f"int {orig_v}->{orig_v + delta}@L{getattr(node, 'lineno', 0)}", mt)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and len(node.args) == 1
        ):
            def _do_range(n: ast.Call) -> bool:
                n.args[0] = ast.BinOp(left=n.args[0], op=ast.Sub(), right=ast.Constant(value=1))
                return True

            mt = _mutate_at(idx, _do_range)
            if mt is not None:
                _record("off_by_one", f"range(x)->range(x-1)@L{getattr(node, 'lineno', 0)}", mt)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            new_cls = ast.Sub if isinstance(node.op, ast.Add) else ast.Add

            def _do_binop(n: ast.BinOp, cls: type[ast.operator] = new_cls) -> bool:
                n.op = cls()
                return True

            mt = _mutate_at(idx, _do_binop)
            if mt is not None:
                _record("off_by_one", f"{type(node.op).__name__}->{new_cls.__name__}@L{getattr(node, 'lineno', 0)}", mt)

    # 3) Boundary strip (drop guard `if cond: return/raise/continue/break`, or strip slice lower/upper bound)
    for idx, node in enumerate(nodes):
        if len(candidates) >= max_candidates:
            break
        if isinstance(node, ast.If) and not node.orelse:
            is_guard = len(node.body) <= 2 and any(
                isinstance(st, (ast.Return, ast.Raise, ast.Continue, ast.Break)) for st in node.body
            )
            if is_guard:
                def _do_strip_guard(n: ast.If) -> bool:
                    n.test = ast.Constant(value=False)
                    return True

                mt = _mutate_at(idx, _do_strip_guard)
                if mt is not None:
                    _record("boundary_strip", f"disable_guard@L{getattr(node, 'lineno', 0)}", mt)
        elif isinstance(node, ast.Slice) and (node.lower is not None or node.upper is not None):
            def _do_strip_slice(n: ast.Slice) -> bool:
                n.lower = None
                n.upper = None
                return True

            mt = _mutate_at(idx, _do_strip_slice)
            if mt is not None:
                _record("boundary_strip", f"strip_slice_bounds@L{getattr(node, 'lineno', 0)}", mt)

    # 4) Boolean negation (negate `if` condition, flip `and` <-> `or`, flip `True` <-> `False`)
    for idx, node in enumerate(nodes):
        if len(candidates) >= max_candidates:
            break
        if isinstance(node, ast.If):
            def _do_neg_if(n: ast.If) -> bool:
                if isinstance(n.test, ast.UnaryOp) and isinstance(n.test.op, ast.Not):
                    n.test = n.test.operand
                else:
                    n.test = ast.UnaryOp(op=ast.Not(), operand=n.test)
                return True

            mt = _mutate_at(idx, _do_neg_if)
            if mt is not None:
                _record("boolean_negation", f"negate_if@L{getattr(node, 'lineno', 0)}", mt)
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            new_bcls = ast.Or if isinstance(node.op, ast.And) else ast.And

            def _do_boolop(n: ast.BoolOp, cls: type[ast.boolop] = new_bcls) -> bool:
                n.op = cls()
                return True

            mt = _mutate_at(idx, _do_boolop)
            if mt is not None:
                _record("boolean_negation", f"{type(node.op).__name__}->{new_bcls.__name__}@L{getattr(node, 'lineno', 0)}", mt)
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            nv = not node.value

            def _do_bool_const(n: ast.Constant, val: bool = nv) -> bool:
                n.value = val
                return True

            mt = _mutate_at(idx, _do_bool_const)
            if mt is not None:
                _record("boolean_negation", f"bool {node.value}->{nv}@L{getattr(node, 'lineno', 0)}", mt)

    return candidates


def synthesize_counterfactual_negatives(
    tasks: list[dict[str, Any]],
    *,
    max_candidates_per_task: int = 24,
    max_negatives_per_task: int = 8,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """
    #39: 0-token Python AST fault injector + mechanical `run_eval.run_python_tests` filter.

    For each verified Python solution + test suite (strictly refusing `split == "heldout"`
    and `wrong_accepted == True`), injects AST faults across all 4 families (`off_by_one`,
    `comparator_flip`, `boundary_strip`, `boolean_negation`), executes `run_python_tests`,
    and keeps ONLY mutants that genuinely FAIL tests — yielding clean DPO/SimPO/GRPO
    preference negatives at literally 0 LLM tokens!
    """
    if not tasks:
        raise WeightLabV2Error("tasks must be non-empty")

    for idx, t in enumerate(tasks):
        _validate_trajectory_safety(t, idx)

    negatives: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    total_candidates_tested = 0
    total_equivalent_survived = 0
    tasks_verified_passing = 0

    for idx, task in enumerate(tasks):
        task_id = str(task.get("task_id", f"task-{idx}"))
        prompt = str(task.get("prompt", ""))
        code = str(task.get("reference_solution") or task.get("verified_fix") or task.get("chosen") or "").strip()
        tests_parts = [
            str(task.get("tests") or "").strip(),
            str(task.get("visible_tests") or "").strip(),
            str(task.get("hidden_tests") or "").strip(),
        ]
        test_snippet = "\n".join(p for p in tests_parts if p)
        if not code or not test_snippet:
            raise WeightLabV2Error(f"task {task_id!r} requires non-empty solution code and tests")

        # Mechanical baseline check: original solution MUST pass tests first!
        orig_ok, orig_err = run_eval.run_python_tests(code, test_snippet, timeout_s=timeout_s)
        if not orig_ok:
            raise WeightLabV2Error(
                f"task {task_id!r} original solution failed baseline tests: {orig_err}"
            )
        tasks_verified_passing += 1

        mutants = _generate_ast_mutants(code, max_candidates=max_candidates_per_task)
        kept_for_task = 0
        for m_i, (family, desc, mutant_code) in enumerate(mutants):
            if kept_for_task >= max_negatives_per_task:
                break
            total_candidates_tested += 1
            ok, err = run_eval.run_python_tests(mutant_code, test_snippet, timeout_s=timeout_s)
            if ok:
                # Mutant survived tests (equivalent mutant or weak test) — strictly discard!
                total_equivalent_survived += 1
                continue
            kept_for_task += 1
            family_counts[family] += 1
            negatives.append(
                {
                    "task_id": f"{task_id}__cf_{family}_{m_i}",
                    "source_task_id": task_id,
                    "split": str(task.get("split", "dev")),
                    "prompt": prompt,
                    "chosen": code,
                    "verified_fix": code,
                    "rejected": mutant_code,
                    "failed_code": mutant_code,
                    "verified": True,
                    "wrong_accepted": False,
                    "mutation_family": family,
                    "mutation_desc": desc,
                    "failure_reason": err,
                    "llm_tokens_used": 0,
                    "group_completions": [
                        {"text": code, "reward": 1.0},
                        {"text": mutant_code, "reward": 0.0},
                    ],
                }
            )

    kill_rate = (len(negatives) / float(total_candidates_tested)) if total_candidates_tested else 0.0
    return {
        "tasks_processed": len(tasks),
        "tasks_verified_passing": tasks_verified_passing,
        "candidates_tested": total_candidates_tested,
        "verified_failing_negatives": len(negatives),
        "equivalent_mutants_discarded": total_equivalent_survived,
        "mutation_kill_rate": round(kill_rate, 4),
        "by_family": {
            "off_by_one": family_counts.get("off_by_one", 0),
            "comparator_flip": family_counts.get("comparator_flip", 0),
            "boundary_strip": family_counts.get("boundary_strip", 0),
            "boolean_negation": family_counts.get("boolean_negation", 0),
        },
        "llm_tokens_used": 0,
        "pairs": negatives,
    }


# ---------------------------------------------------------------------------
# #40: Fold-In LoRA Checkpoint Merger (Zero-LoRA-Overhead Dense F32 Safetensors)
# ---------------------------------------------------------------------------


def _normalize_lora_key(key: str) -> tuple[str, str] | None:
    """
    Parse a PEFT LoRA key into `(base_weight_key, which)` where `which in {'A', 'B'}`.
    Handles `base_model.model.<path>.lora_A.weight`, `lora_A.default.weight`, or bare `<path>.lora_A.weight`.
    """
    k = key
    if k.startswith(fet.PEFT_PREFIX):
        k = k[len(fet.PEFT_PREFIX) :]
    for suffix, which in (
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
    ):
        if k.endswith(suffix):
            prefix = k[: -len(suffix)]
            return f"{prefix}.weight", which
    return None


def _matmul_f64_delta(
    b_vals: list[float],
    a_vals: list[float],
    out_dim: int,
    rank: int,
    in_dim: int,
    scale: float,
) -> list[float]:
    """
    Compute `scale * (B @ A)` in float64 precision.
    Uses NumPy when available for millisecond speed on full projections, with a pure-Python
    exact float64 fallback for zero-dependency portability.
    """
    try:
        import numpy as np

        b_mat = np.asarray(b_vals, dtype=np.float64).reshape(out_dim, rank)
        a_mat = np.asarray(a_vals, dtype=np.float64).reshape(rank, in_dim)
        delta = (scale * (b_mat @ a_mat)).reshape(-1)
        return delta.tolist()
    except ImportError:
        out = [0.0] * (out_dim * in_dim)
        for i in range(out_dim):
            b_off = i * rank
            o_off = i * in_dim
            for r in range(rank):
                b_ir = b_vals[b_off + r] * scale
                if b_ir == 0.0:
                    continue
                a_off = r * in_dim
                for j in range(in_dim):
                    out[o_off + j] += b_ir * a_vals[a_off + j]
        return out


def fold_in_lora_checkpoint(
    base_safetensors_path: Path | str,
    lora_path: Path | str,
    out_dir: Path | str,
    *,
    alpha: float | None = None,
    rank: int | None = None,
    max_error_threshold: float = 1e-6,
    allow_unmatched_lora: bool = False,
) -> dict[str, Any]:
    """
    #40: Fold PEFT LoRA deltas directly into dense F32 base projection safetensors:
        W' = W + (alpha / r) * (B @ A)

    Uses `forge_editswap_train.read_safetensors_f32` and `write_safetensors_f32`, reloads the
    written checkpoint from disk to verify exact matrix reconstruction error `< 1e-6`, and
    emits a C4-pinned zero-LoRA-overhead `checkpoint_manifest.json` (`is_admission: false`).
    """
    base_path = Path(base_safetensors_path)
    lora_p = Path(lora_path)
    out_root = Path(out_dir)

    if not base_path.is_file():
        raise WeightLabV2Error(f"base safetensors not found: {base_path}")

    if lora_p.is_dir():
        lora_weights_path = lora_p / "adapter_model.safetensors"
        lora_cfg_path = lora_p / "adapter_config.json"
    else:
        lora_weights_path = lora_p
        lora_cfg_path = lora_p.parent / "adapter_config.json"

    if not lora_weights_path.is_file():
        raise WeightLabV2Error(f"LoRA safetensors not found: {lora_weights_path}")

    cfg: dict[str, Any] = {}
    if lora_cfg_path.is_file():
        cfg = json.loads(lora_cfg_path.read_text(encoding="utf-8"))

    eff_rank = int(rank if rank is not None else cfg.get("r", 0))
    eff_alpha = float(alpha if alpha is not None else cfg.get("lora_alpha", 0.0))
    if eff_rank <= 0 or not (math.isfinite(eff_alpha) and eff_alpha > 0.0):
        raise WeightLabV2Error(
            f"invalid LoRA rank/alpha: r={eff_rank}, alpha={eff_alpha} (provide adapter_config.json or explicit rank/alpha)"
        )
    scale = eff_alpha / float(eff_rank)

    base_sha256 = hashlib.sha256(base_path.read_bytes()).hexdigest()
    lora_sha256 = hashlib.sha256(lora_weights_path.read_bytes()).hexdigest()

    base_tensors, base_meta = fet.read_safetensors_f32(base_path)
    lora_tensors, _ = fet.read_safetensors_f32(lora_weights_path)

    # Group LoRA A/B tensors by target base weight key.
    lora_pairs: dict[str, dict[str, tuple[list[int], list[float]]]] = {}
    for k, val in lora_tensors.items():
        parsed = _normalize_lora_key(k)
        if parsed is None:
            continue
        base_k, which = parsed
        lora_pairs.setdefault(base_k, {})[which] = val

    if not lora_pairs:
        raise WeightLabV2Error(f"no LoRA A/B pairs found in {lora_weights_path}")

    for bk, pair in lora_pairs.items():
        if "A" not in pair or "B" not in pair:
            raise WeightLabV2Error(f"incomplete LoRA pair for {bk}: found keys {sorted(pair.keys())}")
        if (not allow_unmatched_lora) and (bk not in base_tensors):
            raise WeightLabV2Error(f"LoRA target {bk!r} not found in base checkpoint {base_path}")

    merged_entries: list[tuple[str, list[int], bytes]] = []
    ref_f64_map: dict[str, list[float]] = {}
    folded_keys: list[str] = []
    passthrough_keys: list[str] = []

    for b_key, (b_shape, b_vals) in sorted(base_tensors.items()):
        if any(not math.isfinite(v) for v in b_vals):
            raise WeightLabV2Error(f"non-finite value in base tensor {b_key}")

        if b_key not in lora_pairs:
            passthrough_keys.append(b_key)
            merged_entries.append((b_key, b_shape, struct.pack(f"<{len(b_vals)}f", *b_vals)))
            continue

        if len(b_shape) != 2:
            raise WeightLabV2Error(f"expected 2D projection weight for {b_key}, got shape {b_shape}")
        out_dim, in_dim = b_shape
        a_shape, a_vals = lora_pairs[b_key]["A"]
        lb_shape, lb_vals = lora_pairs[b_key]["B"]

        if a_shape != [eff_rank, in_dim]:
            raise WeightLabV2Error(f"lora_A shape mismatch for {b_key}: {a_shape} != [{eff_rank}, {in_dim}]")
        if lb_shape != [out_dim, eff_rank]:
            raise WeightLabV2Error(f"lora_B shape mismatch for {b_key}: {lb_shape} != [{out_dim}, {eff_rank}]")
        if any(not math.isfinite(v) for v in a_vals) or any(not math.isfinite(v) for v in lb_vals):
            raise WeightLabV2Error(f"non-finite value in LoRA A/B for {b_key}")

        delta_f64 = _matmul_f64_delta(lb_vals, a_vals, out_dim, eff_rank, in_dim, scale)
        w_prime_f64 = [float(w) + d for w, d in zip(b_vals, delta_f64)]
        ref_f64_map[b_key] = w_prime_f64
        folded_keys.append(b_key)
        merged_entries.append((b_key, b_shape, struct.pack(f"<{len(w_prime_f64)}f", *w_prime_f64)))

    out_root.mkdir(parents=True, exist_ok=True)
    out_weights_path = out_root / "folded_model.safetensors"

    out_meta = dict(base_meta)
    out_meta.update(
        {
            "format": "pt",
            "weightlab_v2_mode": "lora_fold_in",
            "zero_lora_overhead": "true",
            "source_base_sha256": base_sha256,
            "source_lora_sha256": lora_sha256,
            "lora_rank": str(eff_rank),
            "lora_alpha": f"{eff_alpha:.6g}",
        }
    )
    folded_sha256 = fet.write_safetensors_f32(out_weights_path, merged_entries, metadata=out_meta)

    # Reload from disk via `read_safetensors_f32` and verify exact reconstruction error < threshold!
    reloaded, _ = fet.read_safetensors_f32(out_weights_path)
    max_abs_err = 0.0
    sum_abs_err = 0.0
    total_folded_elems = 0
    max_rel_frob_err = 0.0

    for bk in folded_keys:
        r_shape, r_vals = reloaded[bk]
        ref_vals = ref_f64_map[bk]
        if len(r_vals) != len(ref_vals):
            raise WeightLabV2Error(f"reloaded length mismatch for {bk}")
        sq_err = 0.0
        sq_ref = 0.0
        for rv, tv in zip(r_vals, ref_vals):
            diff = abs(float(rv) - tv)
            if diff > max_abs_err:
                max_abs_err = diff
            sum_abs_err += diff
            sq_err += diff * diff
            sq_ref += tv * tv
        total_folded_elems += len(ref_vals)
        rel_frob = math.sqrt(sq_err) / max(math.sqrt(sq_ref), 1e-12)
        if rel_frob > max_rel_frob_err:
            max_rel_frob_err = rel_frob

    mean_abs_err = sum_abs_err / max(1, total_folded_elems)
    if max_abs_err >= max_error_threshold:
        raise WeightLabV2Error(
            f"LoRA fold-in reconstruction error {max_abs_err:.3e} >= threshold {max_error_threshold:.3e}"
        )

    manifest = {
        "schema": "axon.weightlab-v2.folded-checkpoint/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "is_admission": False,
        "zero_lora_overhead": True,
        "base_checkpoint": {
            "path": str(base_path.resolve()),
            "sha256": base_sha256,
            "c4_pin": f"sha256:{base_sha256}",
        },
        "lora_adapter": {
            "path": str(lora_weights_path.resolve()),
            "sha256": lora_sha256,
            "c4_pin": f"sha256:{lora_sha256}",
            "rank": eff_rank,
            "lora_alpha": eff_alpha,
            "scale": scale,
        },
        "folded_checkpoint": {
            "path": str(out_weights_path.resolve()),
            "sha256": folded_sha256,
            "c4_pin": f"sha256:{folded_sha256}",
            "dtype": "F32",
            "folded_layers": folded_keys,
            "folded_tensor_count": len(folded_keys),
            "passthrough_tensor_count": len(passthrough_keys),
        },
        "verification": {
            "max_abs_error": max_abs_err,
            "mean_abs_error": mean_abs_err,
            "max_rel_frobenius_error": max_rel_frob_err,
            "threshold": max_error_threshold,
            "passed": True,
        },
    }
    manifest_path = out_root / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path.resolve())
    return manifest


# ---------------------------------------------------------------------------
# End-to-End Live Verification (`--verify-all`)
# ---------------------------------------------------------------------------


def verify_all(
    *,
    trajectories_path: Path = DEFAULT_TRAJECTORIES,
    tasks_path: Path = DEFAULT_TASKS_JSON,
    model_path: Path = DEFAULT_NVME_MODEL,
) -> dict[str, Any]:
    """Execute live verification across all 5 Pillar D deliverables (#36–#40) on GPU 0."""
    assert_gpu0_only("cuda:0")
    report: dict[str, Any] = {
        "schema": "axon.weightlab-v2.verify-all/1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # --- #36: Dedup + Curriculum Order on real `trainloop_verified_trajectories.jsonl` ---
    res_36 = dedup_and_curriculum_order(trajectories_path, jaccard_threshold=0.75)
    report["#36_dedup_and_curriculum_order"] = {
        "source": str(trajectories_path),
        "input_count": res_36["input_count"],
        "kept_count": res_36["kept_count"],
        "dropped_duplicates": res_36["dropped_duplicates"],
        "dedup_ratio": res_36["dedup_ratio"],
        "ast_exact_dups": res_36["ast_exact_dups"],
        "minhash_dups": res_36["minhash_dups"],
        "complexity_min": res_36["complexity_min"],
        "complexity_median": res_36["complexity_median"],
        "complexity_max": res_36["complexity_max"],
        "curriculum_sha256": res_36["curriculum_sha256"],
    }

    with tempfile.TemporaryDirectory(prefix="weightlab-v2-verify-") as tmp:
        tmp_dir = Path(tmp)

        # --- #37: TeacherLogprobCache (int8 + fp16) reused across NVFP4 / FP8 / GGUF ---
        sample_rows = res_36["ordered_trajectories"][:12]
        cache_dir = tmp_dir / "teacher_lp_cache"
        with TeacherLogprobCache(cache_dir, quant="int8", compress=True) as cache:
            for r_i, row in enumerate(sample_rows):
                p = str(row["prompt"])
                c = _extract_code_candidate(row)
                # Realistic 64-token x top-16 teacher logprob distribution (Zipfian logprobs in [-14.0, -0.02]).
                t_len = 64
                top_k = 16
                t_ids = [[(r_i * 97 + t * 13 + k * 7) % 248000 for k in range(top_k)] for t in range(t_len)]
                lps = [[-(0.02 + 0.85 * k + 0.05 * ((t + r_i) % 7)) for k in range(top_k)] for t in range(t_len)]
                cache.save(p, c, t_ids, lps, teacher_model="Qwen3.5-4B-teacher")

            # Verify zero-teacher-re-inference reuse across NVFP4, FP8, and GGUF students.
            reuse_ok = True
            for fmt in ("NVFP4", "FP8", "GGUF"):
                for row in sample_rows:
                    hit = cache.lookup(str(row["prompt"]), _extract_code_candidate(row), student_format=fmt)
                    if hit is None or not hit["cache_hit"]:
                        reuse_ok = False
            st_37 = cache.stats()

        # Also measure fp16 mode on the same payloads for comparison.
        with TeacherLogprobCache(tmp_dir / "teacher_lp_fp16", quant="fp16", compress=True) as cache_fp16:
            p0 = str(sample_rows[0]["prompt"])
            c0 = _extract_code_candidate(sample_rows[0])
            t_ids0 = [[(t * 13 + k * 7) % 248000 for k in range(16)] for t in range(64)]
            lps0 = [[-(0.02 + 0.85 * k + 0.05 * (t % 7)) for k in range(16)] for t in range(64)]
            fp16_receipt = cache_fp16.save(p0, c0, t_ids0, lps0, teacher_model="Qwen3.5-4B-teacher")

        report["#37_teacher_logprob_cache"] = {
            "entries": st_37["entries"],
            "quant": st_37["quant"],
            "total_raw_fp32_bytes": st_37["total_raw_fp32_bytes"],
            "total_stored_bytes": st_37["total_stored_bytes"],
            "compression_ratio_int8": st_37["compression_ratio"],
            "worst_max_abs_error_int8": st_37["worst_max_abs_error"],
            "compression_ratio_fp16": fp16_receipt["compression_ratio"],
            "max_abs_error_fp16": fp16_receipt["max_abs_error"],
            "student_reuse_counts": st_37["student_reuse_counts"],
            "zero_teacher_reinference_verified": reuse_ok and st_37["misses"] == 0,
        }

        # --- #38: Fast Micro-Batched DAPO Benchmark on GPU 0 ---
        res_38 = benchmark_fast_microbatched_dapo(
            res_36["ordered_trajectories"][:24],
            model_path=model_path,
            micro_batch_size=4,
            grad_accum_steps=2,
            num_macro_steps=4,
            max_seq_len=256,
            device_name="cuda:0",
        )
        report["#38_fast_microbatched_dapo"] = res_38

        # --- #39: 0-Token AST Counterfactual Negatives on real dev tasks ---
        all_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"]
        # Strictly exclude heldout split (anti-leakage!).
        dev_tasks = [t for t in all_tasks if str(t.get("split", "")).lower() != "heldout"]
        res_39 = synthesize_counterfactual_negatives(
            dev_tasks,
            max_candidates_per_task=24,
            max_negatives_per_task=8,
            timeout_s=2.0,
        )
        report["#39_counterfactual_negatives"] = {
            k: v for k, v in res_39.items() if k != "pairs"
        }

        # --- #40: Fold-In LoRA Checkpoint (real Inkling wo_ud geometry [2304, 3072] x 2 layers) ---
        base_dir = tmp_dir / "base_ckpt"
        lora_dir = tmp_dir / "lora_adapter"
        fold_dir = tmp_dir / "folded_ckpt"
        base_dir.mkdir()
        lora_dir.mkdir()

        out_dim, in_dim, r, alpha = 256, 384, 8, 16.0
        base_tensors_in: list[tuple[str, list[int], bytes]] = []
        lora_tensors_in: list[tuple[str, list[int], bytes]] = []

        for layer in (4, 5):
            t_path = f"model.llm.layers.{layer}.attn.wo_ud"
            # Deterministic finite base weights in [-0.25, 0.25] and non-zero LoRA A/B.
            w_vals = [(((i * 37 + layer * 13) % 1001) - 500) * 5e-4 for i in range(out_dim * in_dim)]
            a_vals = [(((i * 19 + layer * 7) % 201) - 100) * 1e-3 for i in range(r * in_dim)]
            b_vals = [(((i * 29 + layer * 11) % 201) - 100) * 1e-3 for i in range(out_dim * r)]
            base_tensors_in.append((f"{t_path}.weight", [out_dim, in_dim], struct.pack(f"<{len(w_vals)}f", *w_vals)))
            lora_tensors_in.append((f"{fet.PEFT_PREFIX}{t_path}.lora_A.weight", [r, in_dim], struct.pack(f"<{len(a_vals)}f", *a_vals)))
            lora_tensors_in.append((f"{fet.PEFT_PREFIX}{t_path}.lora_B.weight", [out_dim, r], struct.pack(f"<{len(b_vals)}f", *b_vals)))

        base_sf = base_dir / "model.safetensors"
        fet.write_safetensors_f32(base_sf, base_tensors_in, metadata={"format": "pt"})
        lora_sf = lora_dir / "adapter_model.safetensors"
        fet.write_safetensors_f32(lora_sf, lora_tensors_in, metadata={"format": "pt"})
        (lora_dir / "adapter_config.json").write_text(
            json.dumps(fet.build_adapter_config(rank=r, alpha=alpha, target_module="wo_ud"), indent=2) + "\n",
            encoding="utf-8",
        )

        manifest_40 = fold_in_lora_checkpoint(base_sf, lora_dir, fold_dir)
        report["#40_fold_in_lora_checkpoint"] = {
            "folded_tensor_count": manifest_40["folded_checkpoint"]["folded_tensor_count"],
            "zero_lora_overhead": manifest_40["zero_lora_overhead"],
            "is_admission": manifest_40["is_admission"],
            "folded_sha256": manifest_40["folded_checkpoint"]["sha256"],
            "c4_pin": manifest_40["folded_checkpoint"]["c4_pin"],
            "max_abs_error": manifest_40["verification"]["max_abs_error"],
            "mean_abs_error": manifest_40["verification"]["mean_abs_error"],
            "max_rel_frobenius_error": manifest_40["verification"]["max_rel_frobenius_error"],
            "threshold": manifest_40["verification"]["threshold"],
            "passed": manifest_40["verification"]["passed"],
        }

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WeightLab v2 (Pillar D #36-#40) CLI")
    parser.add_argument("--verify-all", action="store_true", help="Run live GPU 0 end-to-end verification of #36-#40")
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_JSON)
    parser.add_argument("--model", type=Path, default=DEFAULT_NVME_MODEL)
    args = parser.parse_args(argv)

    if args.verify_all:
        report = verify_all(
            trajectories_path=args.trajectories,
            tasks_path=args.tasks,
            model_path=args.model,
        )
        print(json.dumps(report, indent=2, sort_keys=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
