#!/usr/bin/env python3
"""Top-K Teacher Logit KL Distillation & Speculative Acceptance Benchmarker for `axon-small-drafter`.

Harvests live coding continuations + sparse top-K teacher logprobs from GPU 0 Fusen/CERE
(`http://127.0.0.1:18496/v1/chat/completions`, strictly refusing GPU 1 `:18307` / `cere-t4`),
fine-tunes `axon-small-drafter` with `alpha * KL_topK(p_teacher || p_student) + (1 - alpha) * CE`,
exports the updated bundle, and measures live multi-token speculative acceptance (`k=4`) BEFORE
vs AFTER KL distillation.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_drafter_export as ade  # noqa: E402
import axon_train_smallmodel as asm  # noqa: E402

DEFAULT_TEACHER_ENDPOINT = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_TEACHER_MODEL = "claude-fusen-local"
DEFAULT_LOCAL_TEACHER_DIR = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8")
DEFAULT_HARVEST_PATH = Path("/var/lib/axon-forge/distill/drafter_topk_kl.jsonl")
DEFAULT_BASE_DRAFTER = Path("/var/lib/axon-forge/smallmodel_runs/axon-small-drafter-code-1200s")
DEFAULT_OUT_DRAFTER = Path("/var/lib/axon-forge/smallmodel_runs/axon-small-drafter-kl-distilled")
DEFAULT_BUNDLE_DIR = Path("/var/lib/axon-forge/smallmodel_served/axon-drafter-cere-bundle")
DEFAULT_SERVED_LINK = Path("/var/lib/axon-forge/smallmodel_served/axon-small-drafter")

SEED_CODE_PROMPTS: tuple[str, ...] = (
    "Write only valid Python code completing this function:\ndef binary_search(arr: list[int], target: int) -> int:\n",
    "Write only valid Python code completing this function:\ndef flatten_matrix(mat: list[list[float]]) -> list[float]:\n",
    "Write only valid Python code completing this function:\nfrom pathlib import Path\ndef read_jsonl(path: Path) -> list[dict]:\n",
    "Write only valid Python code completing this function:\ndef compute_geomean(values: list[float]) -> float:\n",
    "Write only valid Python code completing this function:\nclass RingBuffer:\n    def __init__(self, cap: int) -> None:\n",
    "Write only valid Python code completing this function:\ndef top_k_indices(scores: list[float], k: int) -> list[int]:\n",
    "Write only valid Python code completing this function:\nimport hashlib\ndef sha256_file(path: str) -> str:\n",
    "Write only valid Python code completing this function:\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n",
    "Write only valid Rust code completing this function:\npub fn dot_product(a: &[f64], b: &[f64]) -> f64 {\n",
    "Write only valid Rust code completing this function:\npub fn parse_u64_hex(s: &str) -> Option<u64> {\n",
    "Write only valid Rust code completing this function:\nuse std::collections::HashMap;\npub fn word_counts(text: &str) -> HashMap<String, usize> {\n",
    "Write only valid Rust code completing this function:\npub fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\nint64_t sum_array(const int64_t *a, size_t n) {\n",
    "Write only valid TypeScript code completing this function:\nexport function debounce<T extends (...args: any[]) => void>(fn: T, ms: number) {\n",
    "Write only valid Python code completing this PyTorch module:\nimport torch\nimport torch.nn as nn\nclass RMSNorm(nn.Module):\n",
    "Write only valid Python code completing this function:\ndef softmax(xs: list[float]) -> list[float]:\n",
    "Write only valid Python code completing this function:\ndef lru_cache_get(cache: dict, order: list, key: str):\n",
    "Write only valid Python code completing this function:\ndef topological_sort(graph: dict[str, list[str]]) -> list[str]:\n",
    "Write only valid Python code completing this function:\ndef chunk_list(items: list, size: int) -> list[list]:\n",
    "Write only valid Python code completing this function:\ndef levenshtein(a: str, b: str) -> int:\n",
    "Write only valid Python code completing this function:\ndef running_mean(xs: list[float], window: int) -> list[float]:\n",
    "Write only valid Python code completing this function:\ndef cosine_similarity(a: list[float], b: list[float]) -> float:\n",
    "Write only valid Python code completing this function:\ndef parse_csv_line(line: str) -> list[str]:\n",
    "Write only valid Python code completing this function:\ndef matrix_transpose(mat: list[list[float]]) -> list[list[float]]:\n",
    "Write only valid Python code completing this function:\nimport json\ndef atomic_write_json(path: Path, data: dict) -> None:\n",
    "Write only valid Python code completing this function:\ndef exponential_backoff(attempt: int, base: float = 0.5, cap: float = 30.0) -> float:\n",
    "Write only valid Rust code completing this function:\npub fn binary_search_i64(a: &[i64], target: i64) -> Option<usize> {\n",
    "Write only valid Rust code completing this function:\npub fn prefix_sums(xs: &[i64]) -> Vec<i64> {\n",
    "Write only valid Rust code completing this function:\npub fn reverse_words(s: &str) -> String {\n",
    "Write only valid Rust code completing this function:\npub fn gcd(mut a: u64, mut b: u64) -> u64 {\n",
    "Write only valid Rust code completing this function:\npub fn is_prime(n: u64) -> bool {\n",
    "Write only valid Rust code completing this function:\npub fn l2_norm(v: &[f64]) -> f64 {\n",
    "Write only valid Rust code completing this function:\npub fn dedup_sorted(xs: &mut Vec<i64>) {\n",
    "Write only valid Rust code completing this function:\npub fn argmax_f32(xs: &[f32]) -> Option<usize> {\n",
    "Write only valid Rust code completing this function:\npub fn hex_encode(bytes: &[u8]) -> String {\n",
    "Write only valid Rust code completing this function:\npub fn sliding_max(xs: &[i64], k: usize) -> Vec<i64> {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\n#include <stddef.h>\ndouble dot_f64(const double *a, const double *b, size_t n) {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\nint64_t popcount64(uint64_t x) {\n",
    "Write only valid C code completing this function:\n#include <stddef.h>\nvoid reverse_i64(int64_t *a, size_t n) {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\nuint64_t fnv1a_64(const uint8_t *data, size_t len) {\n",
    "Write only valid C++ code completing this function:\n#include <vector>\ndouble mean_vec(const std::vector<double>& v) {\n",
    "Write only valid C++ code completing this function:\n#include <vector>\n#include <algorithm>\ndouble median_vec(std::vector<double> v) {\n",
    "Write only valid TypeScript code completing this function:\nexport function chunkArray<T>(arr: T[], size: number): T[][] {\n",
    "Write only valid TypeScript code completing this function:\nexport function groupBy<T>(items: T[], keyFn: (x: T) => string): Record<string, T[]> {\n",
    "Write only valid TypeScript code completing this function:\nexport function binarySearch(arr: number[], target: number): number {\n",
    "Write only valid TypeScript code completing this function:\nexport function clamp(x: number, lo: number, hi: number): number {\n",
    "Write only valid TypeScript code completing this function:\nexport function throttle<T extends (...args: any[]) => void>(fn: T, waitMs: number) {\n",
    "Write only valid TypeScript code completing this function:\nexport function deepEqual(a: unknown, b: unknown): boolean {\n",
    "Write only valid TypeScript code completing this function:\nexport function uniqBy<T>(items: T[], keyFn: (item: T) => string): T[] {\n",
    "Write only valid TypeScript code completing this function:\nexport function mergeIntervals(intervals: [number, number][]): [number, number][] {\n",
    "Write only valid TypeScript code completing this function:\nexport function flattenDeep<T>(arr: any[]): T[] {\n",
    "Write only valid TypeScript code completing this function:\nexport function parseQueryString(qs: string): Record<string, string> {\n",
    "Write only valid TypeScript code completing this function:\nexport function memoize<A, R>(fn: (arg: A) => R): (arg: A) => R {\n",
    "Write only valid TypeScript code completing this function:\nexport function range(start: number, end: number, step = 1): number[] {\n",
    "Write only valid TypeScript code completing this function:\nexport function partition<T>(items: T[], pred: (x: T) => boolean): [T[], T[]] {\n",
    "Write only valid TypeScript code completing this function:\nexport function retryAsync<T>(fn: () => Promise<T>, attempts: number): Promise<T> {\n",
    "Write only valid Python code completing this function:\ndef quickselect(nums: list[int], k: int) -> int:\n",
    "Write only valid Python code completing this function:\ndef dijkstra(graph: dict[str, list[tuple[str, float]]], start: str) -> dict[str, float]:\n",
    "Write only valid Python code completing this function:\ndef run_length_encode(s: str) -> list[tuple[str, int]]:\n",
    "Write only valid Python code completing this function:\ndef is_balanced_parens(s: str) -> bool:\n",
    "Write only valid Python code completing this function:\ndef sliding_window_max(nums: list[int], k: int) -> list[int]:\n",
    "Write only valid Python code completing this function:\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n",
    "Write only valid Python code completing this function:\ndef moving_median(xs: list[float], window: int) -> list[float]:\n",
    "Write only valid Python code completing this function:\ndef parse_kv_pairs(text: str) -> dict[str, str]:\n",
    "Write only valid Python code completing this function:\ndef normalize_weights(ws: list[float]) -> list[float]:\n",
    "Write only valid Python code completing this function:\ndef longest_common_prefix(words: list[str]) -> str:\n",
    "Write only valid Python code completing this function:\ndef invert_dict(d: dict[str, int]) -> dict[int, list[str]]:\n",
    "Write only valid Python code completing this function:\ndef rle_decode(pairs: list[tuple[str, int]]) -> str:\n",
    "Write only valid Python code completing this function:\ndef bfs_shortest_path(graph: dict[str, list[str]], src: str, dst: str) -> list[str]:\n",
    "Write only valid Python code completing this function:\ndef quantile(xs: list[float], q: float) -> float:\n",
    "Write only valid Python code completing this function:\ndef camel_to_snake(name: str) -> str:\n",
    "Write only valid Python code completing this function:\ndef matrix_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:\n",
    "Write only valid Python code completing this function:\ndef stable_unique(items: list[str]) -> list[str]:\n",
    "Write only valid Python code completing this function:\ndef safe_divide(num: float, den: float, default: float = 0.0) -> float:\n",
    "Write only valid Python code completing this function:\ndef histogram_bins(xs: list[float], bins: int) -> list[int]:\n",
    "Write only valid Python code completing this function:\ndef flatten_dict(d: dict[str, object], prefix: str = '') -> dict[str, object]:\n",
    "Write only valid Rust code completing this function:\npub fn lower_bound_i64(xs: &[i64], target: i64) -> usize {\n",
    "Write only valid Rust code completing this function:\npub fn is_sorted_asc(xs: &[i64]) -> bool {\n",
    "Write only valid Rust code completing this function:\npub fn rotate_left_slice(xs: &mut [i64], k: usize) {\n",
    "Write only valid Rust code completing this function:\npub fn sum_squares_f64(xs: &[f64]) -> f64 {\n",
    "Write only valid Rust code completing this function:\npub fn trim_ascii_bytes(b: &[u8]) -> &[u8] {\n",
    "Write only valid Rust code completing this function:\npub fn fib_iter(n: u32) -> u64 {\n",
    "Write only valid Rust code completing this function:\npub fn mean_f64(xs: &[f64]) -> Option<f64> {\n",
    "Write only valid Rust code completing this function:\npub fn find_min_max(xs: &[i64]) -> Option<(i64, i64)> {\n",
    "Write only valid Rust code completing this function:\npub fn xor_checksum(bytes: &[u8]) -> u8 {\n",
    "Write only valid Rust code completing this function:\npub fn count_char(s: &str, ch: char) -> usize {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\n#include <stddef.h>\nint64_t find_first_i64(const int64_t *a, size_t n, int64_t key) {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\n#include <stddef.h>\ndouble variance_f64(const double *a, size_t n) {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\nuint64_t next_pow2_u64(uint64_t x) {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\n#include <stddef.h>\nvoid copy_u8(uint8_t *dst, const uint8_t *src, size_t n) {\n",
    "Write only valid C code completing this function:\n#include <stdint.h>\nint64_t gcd_i64(int64_t a, int64_t b) {\n",
    "Write only valid C++ code completing this function:\n#include <vector>\n#include <cstdint>\nint64_t dot_i64(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {\n",
    "Write only valid C++ code completing this function:\n#include <string>\nstd::string trim_spaces(const std::string& s) {\n",
    "Write only valid C++ code completing this function:\n#include <vector>\nstd::vector<int> prefix_max(const std::vector<int>& xs) {\n",
    "Write only valid C++ code completing this function:\n#include <vector>\ndouble l1_norm(const std::vector<double>& xs) {\n",
    "Write only valid C++ code completing this function:\n#include <vector>\nbool contains_sorted(const std::vector<int>& xs, int key) {\n",
    "Write only valid TypeScript code completing this function:\nexport function sumBy<T>(items: T[], fn: (x: T) => number): number {\n",
    "Write only valid TypeScript code completing this function:\nexport function pickKeys<T extends object, K extends keyof T>(obj: T, keys: K[]): Pick<T, K> {\n",
    "Write only valid TypeScript code completing this function:\nexport function omitKeys<T extends object, K extends keyof T>(obj: T, keys: K[]): Omit<T, K> {\n",
    "Write only valid TypeScript code completing this function:\nexport function mapValues<V, R>(rec: Record<string, V>, fn: (v: V, k: string) => R): Record<string, R> {\n",
    "Write only valid TypeScript code completing this function:\nexport function slidingWindows<T>(arr: T[], size: number): T[][] {\n",
    "Write only valid TypeScript code completing this function:\nexport function intersectNumbers(a: number[], b: number[]): number[] {\n",
    "Write only valid TypeScript code completing this function:\nexport function formatBytes(bytes: number): string {\n",
    "Write only valid TypeScript code completing this function:\nexport function sleepMs(ms: number): Promise<void> {\n",
    "Write only valid TypeScript code completing this function:\nexport function sortByNumber<T>(items: T[], keyFn: (x: T) => number): T[] {\n",
    "Write only valid TypeScript code completing this function:\nexport function dedupStrings(items: string[]): string[] {\n",
    "Write only valid Python code completing this PyTorch module:\nimport torch\nimport torch.nn.functional as F\ndef swiglu(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:\n",
    "Write only valid Python code completing this PyTorch function:\nimport torch\ndef apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:\n",
)


def assert_gpu0_teacher(endpoint: str) -> None:
    low = (endpoint or "").lower()
    if "18307" in low or "18308" in low or "cere-t4" in low:
        raise ValueError(f"Refusing GPU 1 / prod-tee endpoint for drafter distillation: {endpoint}")


def harvest_teacher_topk(
    prompts: list[str] | tuple[str, ...] = SEED_CODE_PROMPTS,
    *,
    endpoint: str = DEFAULT_TEACHER_ENDPOINT,
    model: str = DEFAULT_TEACHER_MODEL,
    max_tokens: int = 48,
    top_k: int = 8,
    out_path: Path = DEFAULT_HARVEST_PATH,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Query GPU 0 teacher endpoint for coding completions + sparse top-K logprobs."""
    assert_gpu0_teacher(endpoint)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    hidden_sidecar: dict[int, Any] = {}
    failed_requests = 0
    for idx, prompt in enumerate(prompts):
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": top_k,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": "/no_think\nOutput only concise code continuation, no markdown prose."},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer any-key",
                "x-trainloop-think": "off",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            failed_requests += 1
            continue
        cere_meta = doc.get("cere") or {}
        worker_id = str(cere_meta.get("worker_id") or "")
        if "gpu1" in worker_id.lower():
            raise RuntimeError(f"Aborted: teacher unexpectedly routed to {worker_id}")
        choice = (doc.get("choices") or [{}])[0]
        content = str((choice.get("message") or {}).get("content") or "")
        lp_items = ((choice.get("logprobs") or {}).get("content") or [])
        if not content or not lp_items:
            continue
        steps_lp = []
        for item in lp_items:
            top_list = []
            for tl in item.get("top_logprobs") or []:
                tok_s = str(tl.get("token") or "")
                lp_v = float(tl.get("logprob", -20.0))
                top_list.append({"token": tok_s, "logprob": round(lp_v, 5)})
            steps_lp.append(
                {
                    "token": str(item.get("token") or ""),
                    "logprob": round(float(item.get("logprob", -20.0)), 5),
                    "top_logprobs": top_list,
                }
            )
        rows.append(
            {
                "id": idx,
                "prompt": prompt,
                "completion": content,
                "worker_id": worker_id,
                "steps": steps_lp,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    return {
        "schema": "axon.drafter_kl_harvest/1",
        "out_path": str(out_path),
        "prompts_requested": len(prompts),
        "samples_harvested": len(rows),
        "failed_requests": failed_requests,
        "total_teacher_tokens": sum(len(r["steps"]) for r in rows),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _load_prompts_json(path: Path) -> list[str]:
    """Load prompt strings from a JSON file with Holdout-B sealing and deduplication.

    Sealed markers (skipped): 'holdout_b', 'holdout-b', 'blind_holdout'.
    Deduplication: exact prompt text, first occurrence kept.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(s, str) for s in raw):
        raise ValueError(f"Expected a JSON list of strings in {path}")
    seen: set[str] = set()
    result: list[str] = []
    for p in raw:
        low = p.lower()
        if "holdout_b" in low or "holdout-b" in low or "blind_holdout" in low:
            continue
        if p in seen:
            continue
        seen.add(p)
        result.append(p)
    return result


def _merge_harvest_with_existing(
    new_path: Path,
    merge_path: Path,
) -> dict[str, Any]:
    """Merge new harvest JSONL + .eagle.pt sidecar with an existing one.

    - Loads both JSONL files and both sidecars.
    - Deduplicates by prompt text (keeps first occurrence: existing wins).
    - Re-indexes all rows with contiguous unique integer ids starting at 0.
    - Writes merged JSONL + merged .eagle.pt sidecar to new_path.

    Returns a summary dict.
    """
    import torch

    def _load_jsonl(p: Path) -> list[dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    existing_rows = _load_jsonl(merge_path)
    new_rows = _load_jsonl(new_path)

    existing_sidecar_path = merge_path.with_suffix(".eagle.pt")
    new_sidecar_path = new_path.with_suffix(".eagle.pt")
    existing_hidden: dict[int, Any] = {}
    existing_dim = 0
    if existing_sidecar_path.is_file():
        blob = torch.load(str(existing_sidecar_path), map_location="cpu", weights_only=False)
        existing_hidden = {int(k): v for k, v in blob.get("hidden_by_id", {}).items()}
        existing_dim = int(blob.get("teacher_hidden_dim", 0))

    new_hidden: dict[int, Any] = {}
    new_dim = 0
    if new_sidecar_path.is_file():
        blob = torch.load(str(new_sidecar_path), map_location="cpu", weights_only=False)
        new_hidden = {int(k): v for k, v in blob.get("hidden_by_id", {}).items()}
        new_dim = int(blob.get("teacher_hidden_dim", 0))

    # Deduplicate by prompt text: existing rows win, then new rows that add novel prompts.
    seen_prompts: set[str] = set()
    merged_rows: list[dict[str, Any]] = []
    merged_hidden: dict[int, Any] = {}
    next_id = 0

    # Map old id -> new id for re-indexing hidden state dicts
    def _add_row(row: dict[str, Any], hidden_map: dict[int, Any], old_id: int) -> None:
        nonlocal next_id
        prompt = row.get("prompt", "")
        if prompt in seen_prompts:
            return
        seen_prompts.add(prompt)
        new_row = dict(row)
        new_row["id"] = next_id
        if old_id in hidden_map:
            merged_hidden[next_id] = hidden_map[old_id]
        merged_rows.append(new_row)
        next_id += 1

    # Process existing rows first (they win on conflict)
    for row in existing_rows:
        old_id = int(row.get("id", 0))
        _add_row(row, existing_hidden, old_id)

    # Then new rows
    for row in new_rows:
        old_id = int(row.get("id", 0))
        _add_row(row, new_hidden, old_id)

    # Write merged JSONL
    new_path.parent.mkdir(parents=True, exist_ok=True)
    new_path.write_text("\n".join(json.dumps(r) for r in merged_rows) + ("\n" if merged_rows else ""), encoding="utf-8")

    # Write merged sidecar if any hidden states exist
    merged_dim = existing_dim or new_dim
    if merged_hidden and merged_dim > 0:
        torch.save(
            {
                "teacher_hidden_dim": merged_dim,
                "hidden_by_id": merged_hidden,
            },
            str(new_sidecar_path),
        )

    return {
        "existing_rows": len(existing_rows),
        "new_rows": len(new_rows),
        "merged_rows": len(merged_rows),
        "dedup_removed": (len(existing_rows) + len(new_rows)) - len(merged_rows),
        "hidden_states": len(merged_hidden),
        "output_path": str(new_path),
    }


def harvest_local_teacher_topk(
    prompts: list[str] | tuple[str, ...] = SEED_CODE_PROMPTS,
    *,
    teacher_dir: Path = DEFAULT_LOCAL_TEACHER_DIR,
    device: str = "cuda:0",
    max_new_tokens: int = 40,
    top_k: int = 16,
    out_path: Path = DEFAULT_HARVEST_PATH,
    capture_hidden: bool = False,
    hidden_dim: int = 0,
    merge_from_harvest: Path | None = None,
) -> dict[str, Any]:
    """Generate exact-vocab (`248320`) greedy trajectories + exact top-K teacher logprobs on GPU 0.

    When `capture_hidden` is set, also records the teacher's last-layer hidden states per completion position
    under `teacher_hidden` (token-aligned: `teacher_hidden[t]` conditions draft of `full_ids[t]`). If
    `hidden_dim > 0` and differs from the teacher hidden size, states are mean-pooled/truncated to `hidden_dim`
    so the harvest is directly consumable by an EAGLE/DFlash drafter with `eagle_hidden_dim == hidden_dim`.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    asm.assert_gpu0_only(device)
    t0 = time.perf_counter()
    dev = torch.device(device)
    tok = AutoTokenizer.from_pretrained(str(teacher_dir), trust_remote_code=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_dir),
        torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(dev)
    teacher.eval()

    rows: list[dict[str, Any]] = []
    hidden_sidecar: dict[int, Any] = {}
    with torch.no_grad():
        for idx, raw_prompt in enumerate(prompts):
            # Extract pure code prefix (after the first newline instruction line) for exact BPE continuation
            code_pfx = raw_prompt.split("\n", 1)[1] if "\n" in raw_prompt else raw_prompt
            pfx_ids = tok.encode(code_pfx, add_special_tokens=False)
            if not pfx_ids:
                continue
            x = torch.tensor([pfx_ids], dtype=torch.long, device=dev)
            gen_out = teacher.generate(
                x,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            full_ids = gen_out[0].tolist()
            comp_ids = full_ids[len(pfx_ids) :]
            if len(comp_ids) < 6:
                continue
            # Single forward pass over full sequence to extract exact top-K teacher logprobs at every completion position
            fwd = teacher(input_ids=gen_out[:, :-1], output_hidden_states=capture_hidden)
            logits = fwd.logits[0]  # [T-1, V]
            # Teacher hidden states (last layer) for Hidden-State-Conditioned (EAGLE/DFlash) distillation.
            # Token-aligned with `gen_out[:, :-1]`: hidden[t] conditions prediction of `gen_out[:, t+1]`.
            h_tensor = None
            if capture_hidden:
                h_last = fwd.hidden_states[-1][0]  # [T-1, H]
                if hidden_dim > 0 and hidden_dim != h_last.shape[-1]:
                    if hidden_dim < h_last.shape[-1]:
                        h_last = h_last[:, :hidden_dim]
                    else:
                        h_last = F.pad(h_last, (0, hidden_dim - h_last.shape[-1]))
                h_tensor = h_last.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            start_pos = len(pfx_ids) - 1
            comp_logits = logits[start_pos : start_pos + len(comp_ids), :].float()
            log_probs = F.log_softmax(comp_logits, dim=-1)
            top_vals, top_idx = torch.topk(log_probs, k=top_k, dim=-1)
            steps_lp = []
            for s_i in range(len(comp_ids)):
                steps_lp.append(
                    {
                        "token_id": int(comp_ids[s_i]),
                        "top_ids": [int(v) for v in top_idx[s_i].tolist()],
                        "top_logprobs": [round(float(v), 5) for v in top_vals[s_i].tolist()],
                    }
                )
            row: dict[str, Any] = {
                "id": idx,
                "prompt": code_pfx,
                "completion": tok.decode(comp_ids),
                "pfx_ids": [int(v) for v in pfx_ids],
                "comp_ids": [int(v) for v in comp_ids],
                "worker_id": "local_gpu0_qwen35_4b",
                "steps": steps_lp,
            }
            if capture_hidden and h_tensor is not None:
                hidden_sidecar[int(idx)] = h_tensor
                row["teacher_hidden_dim"] = int(h_tensor.shape[-1])
            rows.append(row)
    del teacher
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    sidecar_path = out_path.with_suffix(".eagle.pt")
    if capture_hidden and hidden_sidecar:
        torch.save(
            {
                "teacher_hidden_dim": int(next(iter(hidden_sidecar.values())).shape[-1]),
                "hidden_by_id": hidden_sidecar,
            },
            str(sidecar_path),
        )

    # Optionally merge with an existing harvest
    merge_stats: dict[str, Any] | None = None
    if merge_from_harvest is not None:
        merge_stats = _merge_harvest_with_existing(out_path, merge_from_harvest)

    return {
        "schema": "axon.drafter_kl_harvest/1",
        "teacher": str(teacher_dir),
        "out_path": str(out_path),
        "eagle_sidecar_path": str(sidecar_path) if (capture_hidden and hidden_sidecar) else None,
        "teacher_hidden_dim": int(next(iter(hidden_sidecar.values())).shape[-1]) if hidden_sidecar else 0,
        "prompts_requested": len(prompts),
        "samples_harvested": len(rows),
        "failed_requests": len(prompts) - len(rows),
        "total_teacher_tokens": sum(len(r["steps"]) for r in rows),
        "wall_s": round(time.perf_counter() - t0, 2),
        **({"merge": merge_stats} if merge_stats else {}),
    }


def evaluate_speculative_acceptance(
    model,
    tokenizer,
    samples: list[dict[str, Any]],
    *,
    device: str = "cuda:0",
    draft_k: int = 4,
    hidden_store: dict[int, Any] | None = None,
) -> dict[str, Any]:
    """Measure greedy speculative acceptance (`k=draft_k`) against harvested GPU 0 teacher trajectories."""
    import torch

    asm.assert_gpu0_only(device)
    dev = torch.device(device)
    model.eval()
    eagle_active = bool(getattr(model, "eagle_proj", None) is not None)
    total_positions = 0
    top1_hits = 0
    top5_hits = 0
    total_draft_blocks = 0
    total_accepted_in_blocks = 0
    draft_ms_samples: list[float] = []

    with torch.no_grad():
        for rec in samples:
            pfx_ids = rec.get("pfx_ids") or tokenizer.encode(rec["prompt"]).ids
            comp_ids = rec.get("comp_ids") or tokenizer.encode(rec["completion"]).ids
            if not pfx_ids or len(comp_ids) < draft_k + 1:
                continue
            full_ids = pfx_ids + comp_ids
            # Limit context to model max_seq_len
            max_len = int(model.cfg.max_seq_len)
            trim = 0
            if len(full_ids) > max_len:
                trim = len(full_ids) - max_len
                if trim >= len(pfx_ids):
                    continue
                pfx_ids = pfx_ids[trim:]
                full_ids = pfx_ids + comp_ids
            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=dev)
            # Hidden-State-Conditioned (EAGLE/DFlash) drafter: RAW sidecar states shifted by the exact 1-token
            # EAGLE pairing at read time, honoring the left-trim offset `trim`.
            th_arg = None
            if eagle_active:
                th_arg = _record_teacher_hidden_tensor(
                    rec,
                    seq_len=len(full_ids) - 1,
                    hidden_dim=int(model.cfg.eagle_hidden_dim),
                    trim=trim,
                    hidden_store=hidden_store,
                    device=dev,
                    eagle_shift=True,
                )
            t0 = time.perf_counter()
            logits, _ = model(x, return_logits=True, teacher_hidden=th_arg)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            draft_ms_samples.append((time.perf_counter() - t0) * 1000.0)

            start_pos = len(pfx_ids) - 1
            comp_logits = logits[0, start_pos : start_pos + len(comp_ids), :]  # [L, V]
            top5 = torch.topk(comp_logits, k=min(5, comp_logits.shape[-1]), dim=-1).indices.tolist()
            pred1 = [row[0] for row in top5]

            for pos, tgt_id in enumerate(comp_ids):
                total_positions += 1
                if pred1[pos] == tgt_id:
                    top1_hits += 1
                if tgt_id in top5[pos]:
                    top5_hits += 1

            # Block speculative acceptance (greedy k-step match on consecutive teacher tokens)
            for b0 in range(0, len(comp_ids) - draft_k + 1, draft_k):
                total_draft_blocks += 1
                acc = 0
                for j in range(draft_k):
                    if pred1[b0 + j] == comp_ids[b0 + j]:
                        acc += 1
                    else:
                        break
                total_accepted_in_blocks += acc

    top1_rate = top1_hits / max(total_positions, 1)
    top5_rate = top5_hits / max(total_positions, 1)
    mean_acc = total_accepted_in_blocks / max(total_draft_blocks, 1)
    # Standard speculative decoding effective tokens/verify-step = 1 + E[accepted_draft_tokens]
    return {
        "positions": total_positions,
        "top1_acceptance": round(top1_rate, 4),
        "top5_hit_rate": round(top5_rate, 4),
        "draft_k": draft_k,
        "mean_accepted_per_block": round(mean_acc, 3),
        "effective_tokens_per_verify_step": round(1.0 + mean_acc, 3),
        "median_forward_ms": round(sorted(draft_ms_samples)[len(draft_ms_samples) // 2], 2) if draft_ms_samples else 0.0,
    }


def _record_teacher_hidden(
    rec: dict[str, Any],
    *,
    seq_len: int,
    hidden_dim: int,
    trim: int = 0,
    eagle_shift: bool = False,
) -> list[list[float]] | None:
    """Token-aligned teacher hidden states `[seq_len, hidden_dim]` from an inline harvest record (or None).

    `teacher_hidden[t]` corresponds to `full_ids[t]` (predicting `full_ids[t+1]`). When a long prefix is
    left-trimmed by `trim` tokens, slicing starts at `trim` so alignment with `full_ids` is preserved.

    With `eagle_shift=True`, the exact 1-token EAGLE/DFlash shift is applied at READ time:
    `h_shifted[t] = h_raw[t + trim - 1]` (zeros for `t + trim - 1 < 0`), so at every completion position
    `t` predicting `t+1` the drafter receives `(emb(token_t), h_raw[t - 1])` — the pairing that is 100%
    available for the bonus token during live speculative decoding. Harvest rows stay raw (harvest and
    consumption can be version-mixed: a new reader can read an old harvest; an old reader would silently
    ignore the flag, hence the `False` default here).
    """
    th = rec.get("teacher_hidden")
    if not th:
        return None
    dim = int(rec.get("teacher_hidden_dim") or (len(th[0]) if th else 0))
    if dim <= 0 or dim != hidden_dim:
        return None
    t0 = max(0, int(trim))
    if eagle_shift:
        # Exact 1-token EAGLE shift: `h_shifted[t] = h_raw[t + trim - 1]`, zeros where `t + trim - 1 < 0`.
        raw = [row[:] for row in th]
        shifted: list[list[float]] = []
        for t in range(seq_len):
            idx = t + t0 - 1
            if idx >= 0 and idx < len(raw):
                shifted.append(raw[idx][:])
            else:
                shifted.append([0.0] * dim)
        return shifted[:seq_len]
    sliced = [row[:] for row in th[t0 : t0 + seq_len]]
    if len(sliced) < seq_len:
        sliced.extend([[0.0] * dim for _ in range(seq_len - len(sliced))])
    return sliced[:seq_len]


def _record_teacher_hidden_tensor(
    rec: dict[str, Any],
    *,
    seq_len: int,
    hidden_dim: int,
    trim: int = 0,
    hidden_store: dict[int, Any] | None = None,
    device: Any = None,
    eagle_shift: bool = True,
) -> Any:
    """Return `[1, seq_len, hidden_dim]` float32 tensor from compact `.eagle.pt` sidecar OR inline list.

    `.eagle.pt` sidecar tensors store RAW per-position teacher hidden states, so the exact 1-token EAGLE
    shift (`h_shifted[t] = h_raw[t - 1]`, zeros at `t == 0`; honors `trim` as `idx = t + trim - 1` with
    `idx < 0 -> zeros`) defaults to `eagle_shift=True` here.
    """
    import torch

    sid = rec.get("id")
    if hidden_store is not None and sid is not None and int(sid) in hidden_store:
        h_raw = hidden_store[int(sid)]  # [T_h, H] (RAW per-position states)
        if int(h_raw.shape[-1]) != int(hidden_dim):
            return None
        t0 = max(0, int(trim))
        if eagle_shift:
            # Exact 1-token EAGLE shift: `h_shifted[t] = h_raw[t + trim - 1]`, zeros where `t + trim - 1 < 0`.
            h_sl = torch.zeros((seq_len, int(hidden_dim)), dtype=torch.float32)
            for t in range(seq_len):
                idx = t + t0 - 1
                if 0 <= idx < int(h_raw.shape[0]):
                    h_sl[t] = h_raw[idx]
        else:
            h_sl = h_raw[t0 : t0 + seq_len].to(dtype=torch.float32)
            if h_sl.shape[0] < seq_len:
                pad = torch.zeros((seq_len - h_sl.shape[0], int(hidden_dim)), dtype=torch.float32)
                h_sl = torch.cat([h_sl, pad], dim=0)
            h_sl = h_sl[:seq_len]
        t_out = h_sl.unsqueeze(0)
        return t_out.to(device=device) if device is not None else t_out
    rows = _record_teacher_hidden(rec, seq_len=seq_len, hidden_dim=hidden_dim, trim=trim, eagle_shift=eagle_shift)
    if rows is None:
        return None
    return torch.tensor([rows], dtype=torch.float32, device=device)


def _prune_model_layers(model: Any, cfg: Any, target_layers: int) -> tuple[Any, Any]:
    """Prune a model to `target_layers` blocks, preserving matching-shape weights.

    When ``0 < target_layers < cfg.n_layer``, builds a fresh ``AxonSmallModelConfig``
    with ``n_layer=target_layers``, instantiates a new model, then copies every
    matching-shape tensor from the old state dict.  1-D per-layer tensors like
    ``skip_weights`` whose length differs are sliced to the new length when the old
    tensor is large enough; otherwise the freshly-initialised value is kept.
    """
    import dataclasses as _dc
    import torch

    if target_layers <= 0 or target_layers >= cfg.n_layer:
        return model, cfg

    new_cfg = _dc.replace(cfg, n_layer=target_layers)
    pruned_model = asm.build_axon_smallmodel(new_cfg)

    old_sd = {k: v for k, v in model.state_dict().items()}
    new_sd = pruned_model.state_dict()

    # Determine which keys to copy
    # - wte, lm_head, ve_emb, eagle_proj: always copy (same shape regardless of n_layer)
    # - blocks.{i}.* for i < target_layers: copy if shape matches
    # - skip_weights: slice if 1-D and old is long enough, otherwise keep fresh init
    keep_keys = set()
    for k in old_sd:
        if k.startswith(("wte.", "lm_head.", "ve_emb.", "eagle_proj.")):
            keep_keys.add(k)
        elif k.startswith("blocks.") and not k.startswith("blocks.skip_weights"):
            # extract block index
            parts = k.split(".")
            if parts[0] == "blocks" and parts[1].isdigit():
                idx = int(parts[1])
                if idx < target_layers:
                    keep_keys.add(k)
        elif k == "skip_weights":
            pass  # handled specially below

    new_sd_filtered = {k: v for k, v in new_sd.items() if k in keep_keys}
    copy_sd = {}
    for k in keep_keys:
        old_v = old_sd[k]
        if k in new_sd:
            new_v = new_sd[k]
            if old_v.shape == new_v.shape:
                copy_sd[k] = old_v.clone()
            # shape mismatch for 2D+ -> leave fresh init

    # Special: skip_weights (1-D per-half gate)
    if "skip_weights" in old_sd and "skip_weights" in new_sd:
        old_sw = old_sd["skip_weights"]
        new_sw = new_sd["skip_weights"]
        if old_sw.ndim == 1 and new_sw.ndim == 1 and old_sw.numel() >= new_sw.numel():
            copy_sd["skip_weights"] = old_sw[:new_sw.numel()].clone()
        # else keep fresh init

    pruned_model.load_state_dict(copy_sd, strict=False)
    return pruned_model, new_cfg


def distill_drafter_topk_kl(
    *,
    base_dir: Path = DEFAULT_BASE_DRAFTER,
    harvest_path: Path = DEFAULT_HARVEST_PATH,
    out_dir: Path = DEFAULT_OUT_DRAFTER,
    device: str = "cuda:0",
    epochs: int = 8,
    lr: float = 2e-4,
    kl_alpha: float = 0.7,
    temperature: float = 1.5,
    promote: bool = False,
    eagle_hidden_dim: int = 0,
    prune_layers: int = 0,
) -> dict[str, Any]:
    """Fine-tune `axon-small-drafter` with sparse top-K teacher KL + CE on GPU 0 and measure before/after acceptance.

    When `eagle_hidden_dim > 0`, rebuilds the drafter with a zero-initialized Hidden-State-Conditioned
    (EAGLE/DFlash) projection `eagle_proj` and feeds harvested teacher hidden states (`teacher_hidden` in the
    harvest records) into `forward_hidden` as the conditioning residual. Records without hidden states fall
    back to a zero residual (token-only behavior) so the run degrades gracefully.
    """
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer  # type: ignore

    asm.assert_gpu0_only(device)
    samples = [json.loads(l) for l in harvest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(samples) < 4:
        raise ValueError(f"Need at least 4 harvested teacher samples, got {len(samples)}")

    # 75% train / 25% held-out eval split (deterministic by sample id)
    split = max(2, int(len(samples) * 0.75))
    train_samples = samples[:split]
    val_samples = samples[split:]

    # Load compact bf16 `.eagle.pt` sidecar if present alongside `harvest_path`
    hidden_store: dict[int, Any] | None = None
    sidecar_path = Path(harvest_path).with_suffix(".eagle.pt")
    if sidecar_path.is_file():
        blob = torch.load(str(sidecar_path), map_location="cpu", weights_only=False)
        hidden_store = blob.get("hidden_by_id")
        if eagle_hidden_dim <= 0 and int(blob.get("teacher_hidden_dim", 0)) > 0:
            eagle_hidden_dim = int(blob["teacher_hidden_dim"])

    model, cfg = asm.load_smallmodel_checkpoint(base_dir, device=device)
    if eagle_hidden_dim > 0 and int(getattr(cfg, "eagle_hidden_dim", 0)) != int(eagle_hidden_dim):
        # Preserve ALL loaded pretrained drafter weights while attaching a fresh zero-init `eagle_proj`!
        old_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k != "eagle_proj.weight"}
        cfg = dataclasses.replace(cfg, eagle_hidden_dim=int(eagle_hidden_dim))
        model = asm.build_axon_smallmodel(cfg)
        model.load_state_dict(old_sd, strict=False)
        if getattr(model, "eagle_proj", None) is not None:
            torch.nn.init.zeros_(model.eagle_proj.weight)
        model = model.to(device)
    if prune_layers > 0:
        model, cfg = _prune_model_layers(model, cfg, prune_layers)
        model = model.to(device)
    tok_path = Path(cfg.tokenizer_path) if cfg.tokenizer_path else (DEFAULT_BUNDLE_DIR / "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tok_path))

    before_val = evaluate_speculative_acceptance(model, tokenizer, val_samples, device=device, hidden_store=hidden_store)
    before_train = evaluate_speculative_acceptance(model, tokenizer, train_samples, device=device, hidden_store=hidden_store)

    dev = torch.device(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0

    # Pre-encode train examples with aligned sparse top-K teacher token IDs & probabilities
    # (+ token-aligned teacher hidden states for Hidden-State-Conditioned (EAGLE/DFlash) distillation)
    encoded_train: list[tuple[torch.Tensor, int, list[tuple[int, torch.Tensor, torch.Tensor]], torch.Tensor | None]] = []
    eagle_active = bool(getattr(model, "eagle_proj", None) is not None)
    for rec in train_samples:
        pfx_ids = rec.get("pfx_ids") or tokenizer.encode(rec["prompt"]).ids
        comp_ids = rec.get("comp_ids") or tokenizer.encode(rec["completion"]).ids
        if not pfx_ids or len(comp_ids) < 2:
            continue
        full_ids = (pfx_ids + comp_ids)[: cfg.max_seq_len]
        start_pos = len(pfx_ids) - 1
        if start_pos >= len(full_ids) - 1:
            continue
        # Map step-level top-K tokens (supports exact token IDs from local teacher or token strings from HTTP teacher)
        kl_targets: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for s_idx, step_rec in enumerate(rec.get("steps") or []):
            pos = start_pos + s_idx
            if pos >= len(full_ids) - 1:
                break
            t_ids: list[int] = []
            t_lps: list[float] = []
            if "top_ids" in step_rec and isinstance(step_rec["top_ids"], list):
                for tid, lp in zip(step_rec["top_ids"], step_rec.get("top_logprobs") or []):
                    if 0 <= int(tid) < cfg.vocab_size:
                        t_ids.append(int(tid))
                        t_lps.append(float(lp))
            else:
                for tl in step_rec.get("top_logprobs") or []:
                    ids_tl = tokenizer.encode(tl["token"]).ids
                    if len(ids_tl) == 1 and 0 <= ids_tl[0] < cfg.vocab_size:
                        t_ids.append(int(ids_tl[0]))
                        t_lps.append(float(tl["logprob"]))
            if len(t_ids) >= 2:
                lp_t = torch.tensor(t_lps, dtype=torch.float32, device=dev) / temperature
                p_t = F.softmax(lp_t, dim=-1)
                kl_targets.append((pos, torch.tensor(t_ids, dtype=torch.long, device=dev), p_t))
        # Teacher hidden conditioning from `.eagle.pt` sidecar (RAW states) or inline list, with the exact
        # 1-token EAGLE shift applied at read time (`h_shifted[t] = h_raw[t - 1]`, zeros at t == 0) so every
        # completion position `t` predicting `t+1` receives `(emb(token_t), h_raw[t - 1])`.
        th_t = (
            _record_teacher_hidden_tensor(
                rec,
                seq_len=len(full_ids) - 1,
                hidden_dim=int(cfg.eagle_hidden_dim),
                trim=0,
                hidden_store=hidden_store,
                device=dev,
                eagle_shift=True,
            )
            if eagle_active
            else None
        )
        encoded_train.append((torch.tensor([full_ids], dtype=torch.long, device=dev), start_pos, kl_targets, th_t))

    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if dev.type == "cuda" else (lambda: _NullCtx())
    for ep in range(epochs):
        # Cosine LR decay across distillation epochs to prevent late-epoch overfitting
        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_scale
        ep_loss = 0.0
        for seq, start_pos, kl_targets, th_t in encoded_train:
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                # 30% position-wise hidden-dropout during EAGLE training keeps speculative sub-steps 2..k
                # (where teacher_hidden is unavailable) and bonus tokens sharp!
                th_in = None
                if th_t is not None:
                    keep_mask = (torch.rand((1, th_t.shape[1], 1), device=dev) >= 0.30).to(dtype=th_t.dtype)
                    th_in = th_t * keep_mask
                h = model.forward_hidden(seq[:, :-1], teacher_hidden=th_in)  # [1, T-1, C]
                # Completion positions only
                h_comp = h[0, start_pos:, :]  # [L, C]
                tgt_comp = seq[0, start_pos + 1 :]  # [L]
                logits_comp = F.linear(h_comp, model.lm_head.weight)
                if cfg.logit_softcap is not None and float(cfg.logit_softcap) > 0:
                    cap = float(cfg.logit_softcap)
                    logits_comp = cap * torch.tanh(logits_comp / cap)
                ce_loss = F.cross_entropy(logits_comp.float(), tgt_comp)
                kl_loss = ce_loss.new_zeros(())
                kl_cnt = 0
                for pos, k_ids, p_teacher in kl_targets:
                    rel = pos - start_pos
                    if 0 <= rel < logits_comp.shape[0]:
                        s_logits = logits_comp[rel, k_ids].float() / temperature
                        log_p_s = F.log_softmax(s_logits, dim=-1)
                        kl_loss = kl_loss + F.kl_div(log_p_s, p_teacher, reduction="sum") * (temperature * temperature)
                        kl_cnt += 1
                if kl_cnt > 0:
                    kl_loss = kl_loss / kl_cnt
                    loss = kl_alpha * kl_loss + (1.0 - kl_alpha) * ce_loss
                else:
                    loss = ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach())
        last_loss = ep_loss / max(len(encoded_train), 1)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = round(time.perf_counter() - t0, 2)

    after_val = evaluate_speculative_acceptance(model, tokenizer, val_samples, device=device, hidden_store=hidden_store)
    after_train = evaluate_speculative_acceptance(model, tokenizer, train_samples, device=device, hidden_store=hidden_store)

    strictly_improved = (
        (after_val["top1_acceptance"], after_val["mean_accepted_per_block"])
        > (before_val["top1_acceptance"], before_val["mean_accepted_per_block"])
    )
    metrics = {
        "schema": "axon.drafter_kl_distill/1",
        "base_dir": str(base_dir),
        "out_dir": str(out_dir),
        "device": device,
        "epochs": epochs,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "final_loss": round(last_loss, 5),
        "wall_s": wall_s,
        "before_val": before_val,
        "after_val": after_val,
        "before_train": before_train,
        "after_train": after_train,
        "val_improved": strictly_improved,
    }
    asm.save_smallmodel_checkpoint(model, cfg, metrics, out_dir)
    if promote and strictly_improved and out_dir.is_dir():
        resolved_out = out_dir.resolve()
        # Fully atomic staged bundle promotion (stage -> verify -> swap)
        staging_dir = DEFAULT_BUNDLE_DIR.with_name(DEFAULT_BUNDLE_DIR.name + ".staging")
        backup_dir = DEFAULT_BUNDLE_DIR.with_name(DEFAULT_BUNDLE_DIR.name + ".prev")
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        ade.export_drafter_bundle(resolved_out, staging_dir)
        if not ((staging_dir / "config.json").is_file() and (staging_dir / "model.safetensors").is_file()):
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise RuntimeError(f"Staged drafter bundle incomplete in {staging_dir}")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if DEFAULT_BUNDLE_DIR.exists():
            DEFAULT_BUNDLE_DIR.rename(backup_dir)
        try:
            staging_dir.rename(DEFAULT_BUNDLE_DIR)
        except Exception:
            if backup_dir.exists() and not DEFAULT_BUNDLE_DIR.exists():
                backup_dir.rename(DEFAULT_BUNDLE_DIR)
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
        tmp_link = DEFAULT_SERVED_LINK.with_name(DEFAULT_SERVED_LINK.name + ".tmp")
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(resolved_out)
        tmp_link.replace(DEFAULT_SERVED_LINK)
        metrics["promoted"] = True
    else:
        metrics["promoted"] = False
    return metrics


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


class _SelfTest(unittest.TestCase):
    def test_gpu1_refusal_guard(self) -> None:
        with self.assertRaises(ValueError):
            assert_gpu0_teacher("http://127.0.0.1:18307/v1/chat/completions")
        with self.assertRaises(ValueError):
            assert_gpu0_teacher("http://127.0.0.1:18308/v1/chat/completions")
        assert_gpu0_teacher(DEFAULT_TEACHER_ENDPOINT)
        self.assertGreaterEqual(len(SEED_CODE_PROMPTS), 48)

    def test_eagle_teacher_hidden_record_and_forward_cpu(self) -> None:
        """Hidden-State-Conditioned (EAGLE/DFlash) KD wiring: `_record_teacher_hidden` padding/dim gating and
        a hermetic CPU forward+backward through the zero-init `eagle_proj` (no GPU / HF teacher needed)."""
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        # --- _record_teacher_hidden: dim gating, padding, truncation ---
        rec = {"teacher_hidden": [[1.0, 2.0], [3.0, 4.0]], "teacher_hidden_dim": 2}
        out = _record_teacher_hidden(rec, seq_len=4, hidden_dim=2)
        self.assertEqual(len(out), 4)
        self.assertEqual(out[0], [1.0, 2.0])
        self.assertEqual(out[2], [0.0, 0.0])  # zero-padded tail
        # dim mismatch -> None (token-only fallback)
        self.assertIsNone(_record_teacher_hidden(rec, seq_len=4, hidden_dim=3))
        # absent -> None
        self.assertIsNone(_record_teacher_hidden({}, seq_len=4, hidden_dim=2))

        # --- exact 1-token EAGLE shift in `_record_teacher_hidden` (eagle_shift=True, trim=0) ---
        # h_shifted[t] = h_raw[t - 1]; zeros at t == 0; zero-padded beyond the raw tail.
        shifted = _record_teacher_hidden(rec, seq_len=4, hidden_dim=2, eagle_shift=True)
        self.assertEqual(len(shifted), 4)
        self.assertEqual(shifted[0], [0.0, 0.0])  # t == 0 -> zeros
        self.assertEqual(shifted[1], [1.0, 2.0])  # h_raw[0]
        self.assertEqual(shifted[2], [3.0, 4.0])  # h_raw[1]
        self.assertEqual(shifted[3], [0.0, 0.0])  # idx 3 >= len(raw) -> zeros
        # trim honored as idx = t + trim - 1 (idx < 0 -> zeros): trim=1 pairs shifted[t] with h_raw[t]
        shifted_trim = _record_teacher_hidden(rec, seq_len=4, hidden_dim=2, trim=1, eagle_shift=True)
        self.assertEqual(shifted_trim[0], [1.0, 2.0])  # idx = 0
        self.assertEqual(shifted_trim[1], [3.0, 4.0])  # idx = 1
        self.assertEqual(shifted_trim[2], [0.0, 0.0])  # idx = 2 out of range -> zeros
        # --- exact 1-token EAGLE shift on the `.eagle.pt` sidecar path (eagle_shift=True default) ---
        store = {7: torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)}
        t_shift = _record_teacher_hidden_tensor(
            {"id": 7}, seq_len=4, hidden_dim=2, hidden_store=store, eagle_shift=True
        )
        self.assertEqual(tuple(t_shift.shape), (1, 4, 2))
        self.assertEqual(t_shift[0, 0].tolist(), [0.0, 0.0])  # t == 0 -> zeros
        self.assertEqual(t_shift[0, 1].tolist(), [1.0, 2.0])  # h_raw[0]
        self.assertEqual(t_shift[0, 2].tolist(), [3.0, 4.0])  # h_raw[1]
        self.assertEqual(t_shift[0, 3].tolist(), [0.0, 0.0])  # idx 3 out of range -> zeros
        t_plain = _record_teacher_hidden_tensor(
            {"id": 7}, seq_len=4, hidden_dim=2, hidden_store=store, eagle_shift=False
        )
        self.assertEqual(t_plain[0, 0].tolist(), [1.0, 2.0])  # unshifted passthrough preserved
        self.assertEqual(t_plain[0, 1].tolist(), [3.0, 4.0])
        self.assertEqual(t_plain[0, 2].tolist(), [0.0, 0.0])

        # --- Hermetic forward+backward through eagle_proj on CPU ---
        cfg = asm.AxonSmallModelConfig(
            vocab_size=256, n_layer=2, n_head=4, n_embd=64, max_seq_len=64, ve_rank=16, chunk_ce_size=64, eagle_hidden_dim=2
        )
        torch.manual_seed(0)
        model = asm.build_axon_smallmodel(cfg)
        self.assertIsNotNone(model.eagle_proj)
        self.assertTrue(torch.equal(model.eagle_proj.weight, torch.zeros_like(model.eagle_proj.weight)))
        seq = torch.randint(0, 256, (1, 16))
        th = torch.randn(1, 16, 2)
        with torch.no_grad():
            model.lm_head.weight.normal_(0.0, 0.02)
            model.eagle_proj.weight.normal_(0.0, 0.02)
        # zero-init residual parity: conditioning with a zero projection == token-only
        with torch.no_grad():
            model.eagle_proj.weight.zero_()
        with torch.no_grad():
            l0 = model.forward_last_logits(seq, teacher_hidden=th)
            l_none = model.forward_last_logits(seq, teacher_hidden=None)
        self.assertTrue(torch.equal(l0, l_none))
        # gradient flows through the projection
        model.zero_grad(set_to_none=True)
        _none, loss = model(seq, seq, teacher_hidden=th)
        self.assertIsNotNone(loss)
        loss.backward()
        g = model.eagle_proj.weight.grad
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all().item())
        self.assertGreater(float(g.abs().sum()), 0.0)

    def test_prompts_json_and_merge_from_harvest_cpu(self) -> None:
        """Holdout-B prompt filtering, dedup, harvest merge with re-indexing, and sidecar merge (CPU-only)."""
        import tempfile

        import torch

        # --- _load_prompts_json: Holdout-B sealing + deduplication ---
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([
                "prompt_a",
                "holdout_b_secret",
                "prompt_b",
                "prompt_a",          # duplicate
                "pre-blind_holdout-123",
                "prompt_c",
                "HOLDOUT-B-upper",
                "prompt_d",
            ], f)
            prompts_path = Path(f.name)
        try:
            result = _load_prompts_json(prompts_path)
            self.assertEqual(result, ["prompt_a", "prompt_b", "prompt_c", "prompt_d"])
        finally:
            prompts_path.unlink()

        # --- _load_prompts_json: invalid input raises ---
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write('{"not": "a list"}')
            bad_path = Path(f.name)
        try:
            with self.assertRaises(ValueError):
                _load_prompts_json(bad_path)
        finally:
            bad_path.unlink()

        # --- _merge_harvest_with_existing: two synthetic JSONL + .eagle.pt pairs ---
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            existing_path = tmp / "existing.jsonl"
            new_path = tmp / "new.jsonl"

            # Existing harvest: 3 rows with ids 0,1,2 and a sidecar
            existing_rows = [
                {"id": 0, "prompt": "def alpha():", "completion": "  pass", "steps": [{"token_id": 42, "top_ids": [1,2,3], "top_logprobs": [-0.1, -1.0, -2.0]}]},
                {"id": 1, "prompt": "def beta():", "completion": "  return 1", "steps": []},
                {"id": 2, "prompt": "def gamma():", "completion": "  yield 2", "steps": []},
            ]
            existing_path.write_text("\n".join(json.dumps(r) for r in existing_rows) + "\n", encoding="utf-8")
            existing_sidecar = tmp / "existing.eagle.pt"
            torch.save({
                "teacher_hidden_dim": 4,
                "hidden_by_id": {
                    0: torch.ones(5, 4),
                    1: torch.zeros(3, 4),
                    2: torch.full((6, 4), 2.0),
                },
            }, str(existing_sidecar))

            # New harvest: 3 rows with ids 0,1,2 — one prompt collides with existing ("def beta()"),
            # one is new ("def delta()"), one is another new ("def epsilon():")
            new_rows = [
                {"id": 0, "prompt": "def delta():", "completion": "  return 0", "steps": []},
                {"id": 1, "prompt": "def beta():", "completion": "  COLLISION", "steps": []},  # dup prompt
                {"id": 2, "prompt": "def epsilon():", "completion": "  pass", "steps": []},
            ]
            new_path.write_text("\n".join(json.dumps(r) for r in new_rows) + "\n", encoding="utf-8")
            new_sidecar = tmp / "new.eagle.pt"
            torch.save({
                "teacher_hidden_dim": 4,
                "hidden_by_id": {
                    0: torch.full((4, 4), 3.0),
                    1: torch.full((2, 4), 4.0),  # will be dropped (dup prompt)
                    2: torch.full((7, 4), 5.0),
                },
            }, str(new_sidecar))

            stats = _merge_harvest_with_existing(new_path, existing_path)

            # Verify stats
            self.assertEqual(stats["existing_rows"], 3)
            self.assertEqual(stats["new_rows"], 3)
            self.assertEqual(stats["merged_rows"], 5)  # 3 existing + 2 new (1 dup removed)
            self.assertEqual(stats["dedup_removed"], 1)
            self.assertEqual(stats["hidden_states"], 5)  # all 5 unique rows have hidden

            # Verify merged JSONL
            merged_rows = [json.loads(l) for l in new_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(merged_rows), 5)

            # Verify contiguous unique ids starting at 0
            ids = [r["id"] for r in merged_rows]
            self.assertEqual(ids, list(range(5)))

            # Verify dedup: "def beta()" appears only once (the existing version)
            beta_rows = [r for r in merged_rows if r["prompt"] == "def beta():"]
            self.assertEqual(len(beta_rows), 1)
            self.assertEqual(beta_rows[0]["completion"], "  return 1")  # existing wins

            # Verify prompt ordering: existing rows first, then new
            self.assertEqual(merged_rows[0]["prompt"], "def alpha():")
            self.assertEqual(merged_rows[1]["prompt"], "def beta():")
            self.assertEqual(merged_rows[2]["prompt"], "def gamma():")
            self.assertEqual(merged_rows[3]["prompt"], "def delta():")
            self.assertEqual(merged_rows[4]["prompt"], "def epsilon():")

            # Verify merged sidecar
            merged_sidecar_path = new_path.with_suffix(".eagle.pt")
            self.assertTrue(merged_sidecar_path.is_file())
            blob = torch.load(str(merged_sidecar_path), map_location="cpu", weights_only=False)
            self.assertEqual(int(blob["teacher_hidden_dim"]), 4)
            merged_hidden = blob["hidden_by_id"]
            self.assertEqual(set(merged_hidden.keys()), {0, 1, 2, 3, 4})
            # Existing row 0 (alpha) keeps its tensor at new id 0
            self.assertTrue(torch.equal(merged_hidden[0], torch.ones(5, 4)))
            # Existing row 1 (beta) at new id 1
            self.assertTrue(torch.equal(merged_hidden[1], torch.zeros(3, 4)))
            # Existing row 2 (gamma) at new id 2
            self.assertTrue(torch.equal(merged_hidden[2], torch.full((6, 4), 2.0)))
            # New row 0 (delta) -> new id 3
            self.assertTrue(torch.equal(merged_hidden[3], torch.full((4, 4), 3.0)))
            # New row 2 (epsilon) -> new id 4
            self.assertTrue(torch.equal(merged_hidden[4], torch.full((7, 4), 5.0)))

    def test_prune_model_layers_cpu(self) -> None:
        """Verify _prune_model_layers: 8L -> 4L with eagle_hidden_dim=4 on CPU."""
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in this Python interpreter")
        import torch

        # Build an 8L model with eagle_hidden_dim=4
        cfg8 = asm.AxonSmallModelConfig(
            vocab_size=256, n_layer=8, n_head=4, n_embd=64, max_seq_len=64,
            ve_rank=16, chunk_ce_size=64, eagle_hidden_dim=4,
        )
        torch.manual_seed(42)
        model8 = asm.build_axon_smallmodel(cfg8)

        # Snapshot reference tensors before pruning
        wte_ref = model8.wte.weight.detach().clone()
        eagle_proj_ref = model8.eagle_proj.weight.detach().clone()
        blk0_qkv_ref = model8.blocks[0].attn.qkv.weight.detach().clone()

        # Prune to 4 layers
        pruned, cfg4 = _prune_model_layers(model8, cfg8, target_layers=4)

        # --- structural checks ---
        self.assertEqual(cfg4.n_layer, 4)
        self.assertEqual(len(pruned.blocks), 4)

        # --- exact weight preservation ---
        self.assertTrue(torch.equal(pruned.wte.weight, wte_ref),
                        "wte.weight must be preserved exactly")
        self.assertTrue(torch.equal(pruned.eagle_proj.weight, eagle_proj_ref),
                        "eagle_proj.weight must be preserved exactly")
        self.assertTrue(torch.equal(pruned.blocks[0].attn.qkv.weight, blk0_qkv_ref),
                        "blocks[0].attn.qkv.weight must be preserved exactly")

        # --- forward pass on CPU ---
        seq = torch.randint(0, 256, (1, 16))
        th = torch.randn(1, 16, 4)
        with torch.no_grad():
            logits = pruned.forward_last_logits(seq, teacher_hidden=th)
        self.assertEqual(logits.shape[0], 1)
        self.assertEqual(logits.shape[1], 1)  # last-token decode
        self.assertTrue(torch.isfinite(logits).all().item(),
                        "forward pass produced finite logits")

        # --- prune with target_layers=0 is a no-op ---
        same_model, same_cfg = _prune_model_layers(model8, cfg8, target_layers=0)
        self.assertIs(same_model, model8)
        self.assertIs(same_cfg, cfg8)

        # --- prune with target_layers >= n_layer is a no-op ---
        same_model2, same_cfg2 = _prune_model_layers(model8, cfg8, target_layers=8)
        self.assertIs(same_model2, model8)
        self.assertIs(same_cfg2, cfg8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Top-K Teacher KL Distillation for axon-small-drafter (GPU 0 only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--harvest", action="store_true")
    ap.add_argument("--harvest-local-teacher", action="store_true", help="Harvest exact-vocab top-16 logprobs from local GPU 0 Qwen3.5-4B")
    ap.add_argument("--distill", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--harvest-path", type=Path, default=DEFAULT_HARVEST_PATH)
    ap.add_argument("--local-teacher-dir", type=Path, default=DEFAULT_LOCAL_TEACHER_DIR)
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DRAFTER)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DRAFTER)
    ap.add_argument("--promote", action="store_true", help="Export and atomically promote to smallmodel_served only on strict val improvement")
    ap.add_argument("--prune-layers", type=int, default=0, help="Prune model to N layers (0 = keep base model layers unchanged; e.g. 2 or 4 for ultra-low-latency drafters)")
    ap.add_argument("--eagle-hidden-dim", type=int, default=0, help="Hidden-State-Conditioned (EAGLE/DFlash) drafter: teacher hidden dim; >0 rebuilds the drafter with a zero-init eagle_proj and feeds harvested teacher_hidden as the conditioning residual (0 = token-only, default)")
    ap.add_argument("--capture-hidden", action="store_true", help="With --harvest-local-teacher: also record teacher last-layer hidden states per completion position")
    ap.add_argument("--prompts-json", type=Path, default=None, help="With --harvest-local-teacher: load prompt strings from a JSON list file (Holdout-B sealed, deduplicated)")
    ap.add_argument("--merge-from-harvest", type=Path, default=None, help="With --harvest-local-teacher: merge new harvest with an existing JSONL + .eagle.pt sidecar (dedup by prompt, re-index ids)")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    out: dict[str, Any] = {}
    if args.harvest_local_teacher:
        _prompts = SEED_CODE_PROMPTS
        if args.prompts_json is not None:
            _prompts = _load_prompts_json(args.prompts_json)
        out["harvest"] = harvest_local_teacher_topk(
            prompts=_prompts,
            teacher_dir=args.local_teacher_dir, device=args.device, out_path=args.harvest_path,
            capture_hidden=args.capture_hidden, hidden_dim=args.eagle_hidden_dim,
            merge_from_harvest=args.merge_from_harvest,
        )
    elif args.harvest:
        out["harvest"] = harvest_teacher_topk(out_path=args.harvest_path)
    if args.distill:
        out["distill"] = distill_drafter_topk_kl(
            base_dir=args.base_dir,
            harvest_path=args.harvest_path,
            out_dir=args.out_dir,
            device=args.device,
            epochs=args.epochs,
            lr=args.lr,
            promote=args.promote,
            eagle_hidden_dim=args.eagle_hidden_dim,
            prune_layers=args.prune_layers,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
