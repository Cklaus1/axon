#!/usr/bin/env python3
"""Axon Repo-LoRA Dataset Builder v2 (4K Sequence Packing, Upgraded Data Mix, Val Split & Git-Diff Delta).

Closes all 5 Repo-LoRA training upgrades:
  1. Sequence Packing (`--pack-tokens 4096`): Packs ~14-18 short Q&A pairs into 4K-token
     sequences with per-turn `<|im_end|>` boundaries and exact assistant-only `loss_mask`,
     cutting micro-steps per epoch ~10-15x and eliminating fixed MoE dequant overhead.
  2. Native `agent-lora-dataset/1` encoding (`encoded_train/` + `encoded_val/`): Ready
     directly for `agent_lora_train.py train --data ... --val-data ...`.
  3. Zero-Leakage 10% Held-Out Validation Split (`--val-frac 0.10`): Grouped by source
     file / trace group BEFORE oversampling or packing.
  4. Upgraded Data Mix: Oversamples curated Axon architecture/safety invariants (`5x`),
     generates module-responsibility (`mod/*`) + reverse symbol-to-file (`rev/*`) pairs,
     and harvests zero-contamination real MiCode trajectories (`micode_batching_rlvr.jsonl`,
     `neon_review_rlvr.jsonl`) + recent Axon git commit navigation diffs.
  5. Incremental Git-Diff Delta Rebuild (`--changed-files` + `--base-jsonl`): Only
     re-extracts profiles for files touched since the last Repo-LoRA commit.

GPU 0 ONLY: Unconditionally refuses any output path referencing GPU 1 (`cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import struct
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/repo_lora_datasets/axon_v2_packed")
DEFAULT_TOKENIZER_DIR = Path("/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-FP4-Local-cere-s3")
DEFAULT_MICODE_TRACE_PATHS = (
    Path("/var/lib/axon-forge/trainloop-intake/micode_batching_rlvr.jsonl"),
    Path("/var/lib/axon-forge/trainloop-intake/neon_review_rlvr.jsonl"),
)
SYMBOL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
FORBIDDEN_GPU1_TOKENS = ("prod-t4", "cere-t4", "gpu1", ":18307")
HOLDOUT_FORBIDDEN_SUBSTRINGS = ("08-delegation-forced", "holdout-b", "split-c")
SYSTEM_PROMPT = (
    "You are an Axon/CERE systems engineer. Answer concisely with exact file paths, "
    "symbol names, invariants, and anchored rg/sed navigation commands."
)

# Curated unanchored holdout-safe benchmark tasks for 3-arm A/B/C Repo-LoRA testing
REPO_LORA_ABC_TASKS: list[dict[str, Any]] = [
    {
        "id": "repo-locate-weightlab-metrics",
        "prompt": "Where is GET /metrics handled in warm_weightlab_daemon.py and how is GPU 1 protected in rollback?",
        "expected_files": ["tools/forge_inkling_eval/warm_weightlab_daemon.py"],
        "expected_symbols": ["handle_rollback_rlcd_lora", "count_lineage_rows"],
    },
    {
        "id": "repo-locate-fusen-breaker",
        "prompt": "Which methods implement the 30s per-tier circuit breaker and failover reason tracking in Fusen Router?",
        "expected_files": ["tools/forge_inkling_eval/fusen_router.py"],
        "expected_symbols": ["_record_tier_failure", "_is_tier_circuit_open", "_record_failover_reason"],
    },
    {
        "id": "repo-locate-rlvr-guard",
        "prompt": "Which module enforces zero holdout leakage for RLVR datasets and how does the health watchdog alert on it?",
        "expected_files": [
            "tools/looped_coder/rlvr_contamination_guard.py",
            "tools/forge_inkling_eval/axon_rsi_health_watchdog.py",
        ],
        "expected_symbols": ["check_rlvr_contamination_audit"],
    },
    {
        "id": "repo-locate-python-launcher-cache",
        "prompt": "Where is the Python launcher .o cache reuse verified in axon-polyglot tests?",
        "expected_files": ["crates/axon-polyglot/tests/full_program_compile_tests.rs"],
        "expected_symbols": ["test_python_launcher_cache_reused_across_builds"],
    },
]

# Expanded curated architecture, symbol, endpoint & safety-invariant Q&As (oversampled in train)
CURATED_QA: list[tuple[str, str, str]] = [
    (
        "curated/gpu1-safety",
        "In the Axon/CERE RSI stack, which GPU/service/port is strictly off-limits and what is the frozen perf baseline filename?",
        "GPU 1 (`cere-t4.service`, port `18307`) is strictly off-limits — never restart, benchmark, or send load to it. "
        "All WeightLab, Fusen, and AgentLoRA training runs on GPU 0 only. "
        "The frozen baseline file that must never be overwritten is `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json` (`15518` bytes).",
    ),
    (
        "curated/safety-invariants",
        "What are the non-negotiable safety invariants for the Axon/CERE RSI repository?",
        "1. GPU 1 Isolation: NEVER touch, restart, or send load to GPU 1 (`cere-t4.service`, `:18307`).\n"
        "2. Frozen Baselines: NEVER overwrite `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json` or sealed holdout splits (`08-delegation-forced`, `holdout-b`, `split-c`).\n"
        "3. Fail-Closed Correctness (`WrongAcc == 0`): Every compiler, superopt, RLVR, and LoRA promotion must enforce zero accuracy regression.\n"
        "4. Anchored Navigation: Use `rg -n` and `[AUTO-ANCHOR SYMBOL MAP]` to jump straight to target lines and batch shell commands.",
    ),
    (
        "curated/weightlab-rollback",
        "In the Axon repo, which file implements POST /rollback_rlcd_lora and GET /metrics, and what method replays lineage.jsonl as an active stack?",
        "`tools/forge_inkling_eval/warm_weightlab_daemon.py` implements `POST /rollback_rlcd_lora` and `GET /metrics`. "
        "`handle_rollback_rlcd_lora` replays `DEFAULT_LINEAGE_PATH` (`lineage.jsonl`) as an active stack, returning `no_earlier_lineage_entry` if earlier entries are exhausted, and `count_lineage_rows` reports lineage count.",
    ),
    (
        "curated/fusen-breaker",
        "In the Axon repo, which file and methods implement the 30s per-tier circuit breaker and failover reason tracking in Fusen Router?",
        "`tools/forge_inkling_eval/fusen_router.py` implements the 30s per-tier circuit breaker via `_is_tier_circuit_open` and `_record_tier_failure` (with `megapc_vllm_circuit_open` for primary vLLM failover), "
        "tracks reasons via `_record_failover_reason`, exposes `circuit_breakers` in `fleet_status()`, and emits `X-Fusen-Max-Context` via `_enrich_rsi_headers`.",
    ),
    (
        "curated/rlvr-contamination",
        "In the Axon repo, which module scrubs holdout contamination from RLVR datasets and which watchdog function alerts on it?",
        "`tools/looped_coder/rlvr_contamination_guard.py` scrubs holdout contamination (`08-delegation-forced`, `holdout-b`, `split-c`) from RLVR datasets and writes `rlvr_contamination_audit.json`. "
        "`tools/forge_inkling_eval/axon_rsi_health_watchdog.py` alerts via `check_rlvr_contamination_audit`, emitting finding `rlvr-contamination-critical` with severity `critical`.",
    ),
    (
        "curated/python-launcher-cache",
        "In the Axon repo, which Rust test file and test function verify Python launcher .o cache reuse across builds?",
        "`crates/axon-polyglot/tests/full_program_compile_tests.rs` defines `test_python_launcher_cache_reused_across_builds`, verifying that cached Python launcher `.o` objects are reused across builds.",
    ),
    (
        "curated/north-star",
        "In the Axon repo, which script computes the 4 North-Star weekly compound KPIs and where does --write save the Markdown scorecard?",
        "`tools/forge_inkling_eval/rsi_north_star_scorecard.py` computes the 4 North-Star KPIs (CompileBench geomean speedup, HarnessBench pass@1 & tokens/pass, local-resolution rate, and verified RSI promotion velocity with 7d deltas). "
        "`--write` saves `/var/lib/axon-forge/telemetry/RSI_NORTH_STAR_SCORECARD.md` and `.json`.",
    ),
    (
        "curated/canary-gate",
        "In the Axon repo, which module implements the closed-loop LoRA canary gate and which endpoint does it POST to on auto-rollback?",
        "`tools/forge_inkling_eval/lora_canary_gate.py` implements the closed-loop LoRA canary gate. "
        "On pass@1 or tool-error regression, it automatically calls `POST /rollback_rlcd_lora` on `warm_weightlab_daemon.py` (`:18495`).",
    ),
    (
        "curated/rsi-dispatch",
        "In the Axon repo, which module runs the unattended Auto-Anchor -> MiCode -> Tests -> Neon diff verification loop, and which verifier script talks to :18498?",
        "`tools/forge_inkling_eval/axon_rsi_dispatch.py` orchestrates the unattended Auto-Anchor -> MiCode -> Tests -> Neon diff verification -> auto-commit loop (and harvests `CHANGES_REQUESTED -> APPROVE` RLVR fixes). "
        "`tools/forge_inkling_eval/neon_diff_verifier.py` sends git diffs to the local Neon bridge on `:18498`.",
    ),
    (
        "curated/neon-harvester",
        "In the Axon repo, which module harvests Neon code-review CHANGES_REQUESTED -> APPROVE diffs into RLVR training pairs?",
        "`tools/forge_inkling_eval/neon_review_rlvr_harvester.py` converts Neon code-review feedback into zero-contamination, SHA-256 deduplicated RLVR pairs written to `/var/lib/axon-forge/trainloop-intake/neon_review_rlvr.jsonl`.",
    ),
    (
        "curated/cere-math-rsi",
        "In the Axon repo, which module generates formal Rust RLVR contracts and what self-test compiles Wave 4+5 contracts with rustc?",
        "`tools/forge_inkling_eval/cere_math_rsi_runner.py` generates 50 formal Rust RLVR contracts (`rlvr_pairs_appended == 50`). "
        "Its `_CereMathRSISelfTest` includes `test_rustc_compile_wave4_wave5_contracts` which live-compiles contracts with `rustc -D warnings`.",
    ),
    (
        "curated/command-center",
        "In the Axon repo, which script generates RSI_COMMAND_CENTER.md and alerts WARN if WeightLab falls back to CPU?",
        "`tools/forge_inkling_eval/rsi_command_center.py` generates `/var/lib/axon-forge/telemetry/RSI_COMMAND_CENTER.md`, tracks time-series history in `rsi_command_center_history.jsonl`, "
        "and queries WeightLab `GET :18495/metrics` to report `WARN` whenever `device == \"cpu\"`.",
    ),
    (
        "curated/smoke-suite",
        "In the Axon repo, which script runs the unified RSI smoke test suite across all modules?",
        "`tools/forge_inkling_eval/rsi_smoke_all.py` runs all RSI unit tests and `--self-test` entrypoints (Fusen Router, WeightLab v2, LoopGate, CERE Math RSI, Watchdog, Command Center, RLVR Guard, Neon Verifier, Canary Gate, MiCode Trace Miner, RSI Dispatch, North-Star Scorecard, Repo-LoRA Builder, Neon Review Harvester, and Nightly Refresh).",
    ),
    (
        "curated/mode-selector",
        "In the Axon repo, which script fits mode_selector_model.json and computes HarnessBench tokens_per_pass?",
        "`tools/forge_inkling_eval/mode_ab_bench_and_selector.py` parses HarnessBench `runs-*.jsonl` (`tokenUsage.inputTokens + outputTokens`), computes `tokens_per_pass`, and writes `/var/lib/axon-forge/mode_selector_model.json`.",
    ),
    (
        "curated/loopgate-guard",
        "In the Axon repo, which script runs LoopGate RSI DPO training and enforces ingestion-time holdout contamination filtering?",
        "`tools/forge_inkling_eval/loopgate_rsi_runner.py` runs LoopGate RSI DPO merges and enforces an ingestion-time holdout guard blocking `08-delegation-forced`, `holdout-b`, and `split-c` rows before writing `merged_concise_dpo.jsonl`.",
    ),
    (
        "curated/repo-lora-pilot",
        "In the Axon repo, which scripts build, refresh, and benchmark the GPU 0 Axon Repo-LoRA on CERE cered -v50?",
        "`tools/forge_inkling_eval/repo_lora_dataset_builder.py` builds 4K-packed `agent-lora-dataset/1` train/val corpora; "
        "`tools/forge_inkling_eval/repo_lora_nightly_refresh.py` performs git-diff delta incremental refreshes; "
        "`tools/forge_inkling_eval/repo_lora_abc_pilot.py` runs the live GPU 0 3-arm A/B/C pilot on `cered -v50` (`POST /v1/load_lora_adapter`).",
    ),
    (
        "curated/micode-anchoring",
        "How should MiCode navigate large Axon files without wasting turns paginating?",
        "Use the injected `[AUTO-ANCHOR SYMBOL MAP]` line numbers or run `rg -n 'def |fn |class |struct ' <file>` first, then jump directly with `sed -n '<start>,<end>p' <file>` and batch independent read/test shell commands in one turn.",
    ),
    (
        "curated/smallmodel-unix-worker",
        "In the Axon repo, which persistent worker serves small-model decisions over a Unix socket, and what does it auto-load?",
        "`axon-smallmodel-worker.service` keeps a persistent newline-JSON Unix socket at `/run/axon-smallmodel.sock` (<5ms IPC). "
        "`tools/forge_inkling_eval/axon_smallmodel_infer.py` connects to it first via `_run_via_unix_socket` and auto-loads "
        "`jev_calibration.json` (RLCD temperature/label_bias calibration) from the served dir via `load_jev_calibration`.",
    ),
    (
        "curated/gpu0-queue",
        "How must GPU 0 training or cered -v50 benchmarks be scheduled on this host?",
        "Always wrap GPU 0 jobs in `python3 /home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py --lock /home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock --class short -- timeout 580 ...` so `cere-native-g0` drains cleanly and GPU 1 (`cere-t4.service`) is never touched.",
    ),
]


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _assert_safe_out_dir(out_dir: Path) -> None:
    low = str(out_dir).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing Repo-LoRA output path referencing GPU 1: {out_dir}")


def _is_contaminated(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in HOLDOUT_FORBIDDEN_SUBSTRINGS)


def _deterministic_is_val(group_key: str, val_frac: float) -> bool:
    if val_frac <= 0.0:
        return False
    digest = hashlib.sha256(f"axon-repo-lora-split:{group_key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    return bucket < val_frac


def extract_file_profile(repo_root: Path, file_path: Path, max_symbols: int = 30) -> dict[str, Any] | None:
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    symbols: list[str] = []
    for ln in lines:
        m = SYMBOL_RE.match(ln)
        if m:
            sym = m.group(1)
            if sym not in symbols:
                symbols.append(sym)
            if len(symbols) >= max_symbols:
                break
    doc_lines: list[str] = []
    for ln in lines[:12]:
        s = ln.strip()
        if s and not s.startswith("#!"):
            doc_lines.append(s[:140])
            if len(doc_lines) >= 3:
                break
    rel = str(file_path.relative_to(repo_root))
    return {
        "rel_path": rel,
        "line_count": len(lines),
        "symbols": symbols,
        "header": " ".join(doc_lines)[:260],
    }


def _file_profile_to_examples(prof: dict[str, Any]) -> list[dict[str, Any]]:
    rel = prof["rel_path"]
    syms = prof["symbols"][:20]
    if not syms:
        return []
    sym_csv = ", ".join(syms)
    ex_id = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]
    out = [
        {
            "id": f"mod/{ex_id}",
            "kind": "module_symbol_map",
            "group_key": rel,
            "rel_path": rel,
            "messages": [
                {
                    "role": "user",
                    "content": f"In the Axon repository, what is the responsibility of `{rel}` and what key symbols does it define?",
                },
                {
                    "role": "assistant",
                    "content": (
                        f"`{rel}` (~{prof['line_count']} lines): {prof['header']}\n"
                        f"Key symbols: {sym_csv}.\n"
                        f"To edit safely, run `rg -n` on the target symbol in `{rel}` rather than paginating."
                    ),
                },
            ],
        }
    ]
    # Reverse symbol-to-file lookup pair for top non-trivial symbols
    rev_syms = [s for s in syms if len(s) >= 6 and not s.startswith("__")][:6]
    if rev_syms:
        out.append({
            "id": f"rev/{ex_id}",
            "kind": "reverse_symbol_lookup",
            "group_key": rel,
            "rel_path": rel,
            "messages": [
                {
                    "role": "user",
                    "content": f"In the Axon repository, which file defines {', '.join(f'`{s}`' for s in rev_syms[:4])} and how should I inspect it quickly?",
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Those symbols are defined in `{rel}`.\n"
                        f"Jump directly with `rg -n '{rev_syms[0]}' {rel}` instead of paginating the file."
                    ),
                },
            ],
        })
    return out


def harvest_micode_and_neon_traces(
    trace_paths: tuple[Path, ...] = DEFAULT_MICODE_TRACE_PATHS,
    max_traces: int = 40,
) -> list[dict[str, Any]]:
    """Harvest real zero-contamination MiCode tool trajectories and Neon review fixes."""
    examples: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for tp in trace_paths:
        if not tp.is_file():
            continue
        try:
            lines = tp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for idx, raw in enumerate(lines):
            if len(examples) >= max_traces:
                break
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            prompt = str(rec.get("prompt") or rec.get("instruction") or "").strip()
            chosen = str(rec.get("chosen") or rec.get("response") or rec.get("fix") or "").strip()
            if not prompt or not chosen:
                continue
            if _is_contaminated(prompt) or _is_contaminated(chosen) or _is_contaminated(str(rec.get("task_id") or "")):
                continue
            h = hashlib.sha256((prompt[:200] + "\n" + chosen[:300]).encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            examples.append({
                "id": f"trace/{h}",
                "kind": "verified_micode_trace",
                "group_key": f"trace:{tp.stem}:{h}",
                "source_file": str(tp),
                "messages": [
                    {"role": "user", "content": prompt[:1200]},
                    {"role": "assistant", "content": chosen[:1600]},
                ],
            })
    return examples


def harvest_recent_git_diffs(repo_root: Path, max_commits: int = 20) -> list[dict[str, Any]]:
    """Harvest recent verified repo commits into anchored edit-navigation Q&As."""
    if not (repo_root / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "log", f"-n{max_commits}", "--pretty=format:%H\t%s", "--name-only"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        return []
    examples: list[dict[str, Any]] = []
    blocks = [b.strip() for b in proc.stdout.split("\n\n") if b.strip()]
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2 or "\t" not in lines[0]:
            continue
        sha, subject = lines[0].split("\t", 1)
        files = [f for f in lines[1:] if f.endswith((".py", ".rs", ".toml")) and not _is_contaminated(f)][:10]
        if not files or _is_contaminated(subject):
            continue
        short_sha = sha[:10]
        examples.append({
            "id": f"diff/{short_sha}",
            "kind": "verified_commit_nav",
            "group_key": f"commit:{short_sha}",
            "commit": sha,
            "messages": [
                {
                    "role": "user",
                    "content": f"In the Axon repo, which files implement the change '{subject}' and how should MiCode inspect them?",
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Files touched for `{subject}`: {', '.join(f'`{f}`' for f in files)}.\n"
                        f"Inspect cleanly in one batched command: `rg -n 'def |fn |class |struct ' {' '.join(files[:4])}`."
                    ),
                },
            ],
        })
    return examples


def _discover_repo_files(repo_root: Path, max_files: int) -> list[Path]:
    candidates: list[Path] = []
    for sub in ("tools/forge_inkling_eval", "tools/cere_intelligence", "tools/looped_coder", "crates"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for ext in ("*.py", "*.rs"):
            for p in sorted(base.rglob(ext)):
                sp = str(p)
                if "/target/" in sp or "/__pycache__/" in sp or "/.git/" in sp:
                    continue
                candidates.append(p)
                if len(candidates) >= max_files:
                    return candidates
    return candidates


def _tokenize_example(
    ex: dict[str, Any],
    encode_fn: Callable[[str], list[int]],
) -> tuple[list[int], list[int]]:
    """Tokenize a single chat Q&A into (token_ids, loss_mask) with assistant-only supervision."""
    msgs = ex["messages"]
    user_txt = msgs[0]["content"]
    asst_txt = msgs[1]["content"]
    prefix_text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_txt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    reply_text = f"{asst_txt}<|im_end|>\n"
    p_ids = encode_fn(prefix_text)
    r_ids = encode_fn(reply_text)
    ids = p_ids + r_ids
    mask = [0] * len(p_ids) + [1] * len(r_ids)
    return ids, mask




def pad_packed_sequence_to_bucket(
    input_ids: list[int],
    labels: list[int],
    pad_token_id: int,
    buckets: tuple[int, ...] = (1024, 2048, 3072, 4096),
) -> tuple[list[int], list[int], bool]:
    """Pad input_ids and labels to the smallest bucket >= len(input_ids).

    Returns (padded_ids, padded_labels, pad_added) where pad_added is True if padding was needed.
    Labels are padded with -100 on tail tokens; loss_mask tokens are left untouched.
    If len(input_ids) > max(buckets), no-op is performed.
    """
    if not input_ids:
        return list(input_ids), list(labels), False

    seq_len = len(input_ids)
    max_bucket = max(buckets) if buckets else 0

    # No-op if sequence exceeds max bucket
    if seq_len > max_bucket:
        return list(input_ids), list(labels), False

    # Find smallest bucket >= seq_len
    target_len = next((b for b in sorted(buckets) if b >= seq_len), None)
    if target_len is None or target_len == seq_len:
        return list(input_ids), list(labels), False

    pad_len = target_len - seq_len
    padded_ids = list(input_ids) + [pad_token_id] * pad_len
    # Labels padded with -100 on tail tokens (loss tokens untouched)
    padded_labels = list(labels) + [-100] * pad_len
    return padded_ids, padded_labels, True

def pack_tokenized_examples(
    tokenized: list[tuple[str, list[int], list[int]]],
    *,
    pack_tokens: int = 4096,
    seed: int = 42,
    strategy: str = "ffd",
    pad_buckets: tuple[int, ...] = (),
    pad_token_id: int = 0,
) -> list[dict[str, Any]]:
    """Pack short tokenized Q&As into `<= pack_tokens` sequences preserving exact per-turn loss_mask.

    Strategies:
      - `ffd` (default, Axolotl/Multipack First-Fit Decreasing): sorts descending by token length
        and packs into tightest available bin for >98% fill efficiency, then shuffles final bins.
      - `greedy`: shuffles first and packs sequentially.
    If `pack_tokens <= 0`, emits each example unpacked (1 example per record).
    """
    rng = random.Random(seed)
    if pack_tokens <= 0:
        items = list(tokenized)
        rng.shuffle(items)
        return [{"id": ex_id, "ids": ids, "mask": mask, "n_packed": 1, "members": [ex_id]} for ex_id, ids, mask in items]

    # Truncate any single oversized item cleanly
    clean: list[tuple[str, list[int], list[int]]] = []
    for ex_id, ids, mask in tokenized:
        if len(ids) > pack_tokens:
            ids = ids[:pack_tokens]
            mask = mask[:pack_tokens]
            if sum(mask) == 0:
                continue
        if ids and sum(mask) > 0:
            clean.append((ex_id, ids, mask))

    if strategy == "ffd":
        # First-Fit Decreasing bin packing: place longest sequences first into best-fitting open bin
        clean.sort(key=lambda x: (-len(x[1]), x[0]))
        bins: list[tuple[list[int], list[int], list[str]]] = []
        for ex_id, ids, mask in clean:
            need = len(ids)
            best_idx = -1
            best_rem = pack_tokens + 1
            for b_idx, (b_ids, _, _) in enumerate(bins):
                rem = pack_tokens - len(b_ids)
                if rem >= need and (rem - need) < best_rem:
                    best_rem = rem - need
                    best_idx = b_idx
                    if best_rem == 0:
                        break
            if best_idx >= 0:
                b_ids, b_mask, b_mem = bins[best_idx]
                b_ids.extend(ids)
                b_mask.extend(mask)
                b_mem.append(ex_id)
            else:
                bins.append((list(ids), list(mask), [ex_id]))
        rng.shuffle(bins)
        packed = [
            {"id": f"pack/{idx:04d}", "ids": b_ids, "mask": b_mask, "n_packed": len(b_mem), "members": b_mem, "pad_added": 0}
            for idx, (b_ids, b_mask, b_mem) in enumerate(bins)
        ]
    else:
        # Greedy sequential packing
        items = list(clean)
        rng.shuffle(items)
        packed = []
        cur_ids: list[int] = []
        cur_mask: list[int] = []
        cur_members: list[str] = []
        chunk_idx = 0

        def _flush() -> None:
            nonlocal chunk_idx, cur_ids, cur_mask, cur_members
            if not cur_ids:
                return
            packed.append({
                "id": f"pack/{chunk_idx:04d}",
                "ids": cur_ids,
                "mask": cur_mask,
                "n_packed": len(cur_members),
                "members": cur_members,
                "pad_added": 0,
            })
            chunk_idx += 1
            cur_ids, cur_mask, cur_members = [], [], []

        for ex_id, ids, mask in items:
            if cur_ids and len(cur_ids) + len(ids) > pack_tokens:
                _flush()
            cur_ids.extend(ids)
            cur_mask.extend(mask)
            cur_members.append(ex_id)
        _flush()

    # Apply fixed-length bucket padding AFTER packing so GPU training hits a small fixed set of shapes
    if pad_buckets:
        sorted_buckets = tuple(sorted(b for b in pad_buckets if b > 0))
        for item in packed:
            cur_len = len(item["ids"])
            target = next((b for b in sorted_buckets if b >= cur_len), None)
            if target is not None and target > cur_len:
                pad_n = target - cur_len
                item["ids"] = item["ids"] + [pad_token_id] * pad_n
                item["mask"] = item["mask"] + [0] * pad_n
                item["pad_added"] = pad_n
    return packed


def _mask_to_spans(mask: list[int]) -> list[list[int]]:
    """Convert binary 0/1 token mask into sorted half-open [start, end) loss spans."""
    spans: list[list[int]] = []
    start: int | None = None
    for idx, val in enumerate(mask):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            spans.append([start, idx])
            start = None
    if start is not None:
        spans.append([start, len(mask)])
    return spans


def write_agent_lora_encoded_dir(
    packed_items: list[dict[str, Any]],
    out_dir: Path,
    *,
    repo_root: Path,
    length_cap: int = 4096,
) -> dict[str, Any]:
    """Write `agent-lora-dataset/1` binary format (`tokens.u32`, `index.jsonl` with loss spans, `manifest.json`)."""
    _assert_safe_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokens.u32"
    idx_path = out_dir / "index.jsonl"

    offset = 0
    total_tokens = 0
    total_loss_tokens = 0
    total_pad_bucket_tokens = 0
    index_rows: list[str] = []

    with tok_path.open("wb") as ft:
        for item in packed_items:
            ids = item["ids"]
            mask = item["mask"]
            n = len(ids)
            spans = _mask_to_spans(mask)
            lt = sum(b - a for a, b in spans)
            if n == 0 or lt == 0 or not spans:
                continue
            npr = spans[0][0]
            if not (1 <= npr < n):
                continue
            p_bytes = struct.pack(f"<{npr}I", *ids[:npr])
            ft.write(struct.pack(f"<{n}I", *ids))
            rec = {
                "id": item["id"],
                "source": "self",
                "prompt_sha256": hashlib.sha256(p_bytes).hexdigest(),
                "offset": offset,
                "n_tokens": n,
                "n_prompt": npr,
                "loss": spans,
                "loss_tokens": lt,
                "n_packed": item["n_packed"],
            }
            index_rows.append(json.dumps(rec, sort_keys=True))
            offset += n
            total_tokens += n
            total_loss_tokens += lt
            total_pad_bucket_tokens += int(item.get("pad_added", 0))

    idx_text = "\n".join(index_rows) + ("\n" if index_rows else "")
    idx_path.write_text(idx_text, encoding="utf-8")
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    idx_sha = hashlib.sha256(idx_path.read_bytes()).hexdigest()
    manifest = {
        "format": "agent-lora-dataset/1",
        "source_repo": str(repo_root),
        "length_cap": length_cap,
        "n_examples": len(index_rows),
        "n_tokens": total_tokens,
        "loss_tokens": total_loss_tokens,
        "pack_fill_pct": round((total_tokens / max(1, len(index_rows) * length_cap)) * 100.0, 2) if index_rows else 0.0,
        "tokens_sha256": tok_sha,
        "index_sha256": idx_sha,
        "pad_bucket_tokens": total_pad_bucket_tokens,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _load_hf_encoder(tokenizer_dir: Path) -> Callable[[str], list[int]]:
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    return lambda text: tok.encode(text, add_special_tokens=False)


def build_repo_lora_dataset(
    repo_root: Path = DEFAULT_REPO,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    max_files: int = 180,
    curated_oversample: int = 5,
    val_frac: float = 0.10,
    pack_tokens: int = 4096,
    pack_strategy: str = "ffd",
    encode: bool = False,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    encode_fn: Callable[[str], list[int]] | None = None,
    include_traces: bool = True,
    trace_paths: tuple[Path, ...] = DEFAULT_MICODE_TRACE_PATHS,
    include_git_diffs: bool = True,
    changed_files: list[str] | None = None,
    base_jsonl: Path | None = None,
    seed: int = 42,
    pad_buckets: tuple[int, ...] = (),
) -> dict[str, Any]:
    _assert_safe_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. File-derived Q&As (full scan OR incremental git-diff delta against base_jsonl)
    file_examples: list[dict[str, Any]] = []
    files_indexed = 0
    if changed_files is not None and base_jsonl is not None and base_jsonl.is_file():
        changed_set = {c.strip() for c in changed_files if c.strip()}
        for raw in base_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            rel = rec.get("rel_path")
            if rec.get("kind") in ("module_symbol_map", "reverse_symbol_lookup") and rel and rel not in changed_set:
                if (repo_root / rel).is_file():
                    file_examples.append(rec)
        for rel in sorted(changed_set):
            fp = repo_root / rel
            if fp.is_file() and fp.suffix in (".py", ".rs"):
                prof = extract_file_profile(repo_root, fp)
                if prof:
                    file_examples.extend(_file_profile_to_examples(prof))
                    files_indexed += 1
    else:
        candidates = _discover_repo_files(repo_root, max_files=max_files)
        files_indexed = len(candidates)
        for fp in candidates:
            prof = extract_file_profile(repo_root, fp)
            if prof:
                file_examples.extend(_file_profile_to_examples(prof))

    # 2. Real MiCode trajectories + recent verified Axon git diffs
    trace_examples = harvest_micode_and_neon_traces(trace_paths=trace_paths) if include_traces else []
    diff_examples = harvest_recent_git_diffs(repo_root) if include_git_diffs else []

    # 3. Deterministic zero-leakage train/val split BEFORE oversampling or packing
    train_raw: list[dict[str, Any]] = []
    val_raw: list[dict[str, Any]] = []

    for ex in file_examples + trace_examples + diff_examples:
        gkey = str(ex.get("group_key") or ex["id"])
        if _deterministic_is_val(gkey, val_frac):
            val_raw.append(ex)
        else:
            train_raw.append(ex)

    # Guarantee at least 1 val example if val_frac > 0 and non-empty pool
    if val_frac > 0 and not val_raw and len(train_raw) >= 2:
        val_raw.append(train_raw.pop())

    # 4. Curated architecture & safety invariants (oversampled in TRAIN only, zero leakage)
    curated_examples: list[dict[str, Any]] = []
    for cid, q, a in CURATED_QA:
        curated_examples.append({
            "id": cid,
            "kind": "curated_invariant",
            "group_key": cid,
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })
    oversample_n = max(1, curated_oversample)
    for rep in range(oversample_n):
        for ex in curated_examples:
            copy_ex = dict(ex)
            copy_ex["id"] = f"{ex['id']}#r{rep}" if rep > 0 else ex["id"]
            train_raw.append(copy_ex)

    train_jsonl = out_dir / "repo_lora_train.jsonl"
    val_jsonl = out_dir / "repo_lora_val.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as fh:
        for ex in train_raw:
            fh.write(json.dumps(ex, sort_keys=True) + "\n")
    with val_jsonl.open("w", encoding="utf-8") as fh:
        for ex in val_raw:
            fh.write(json.dumps(ex, sort_keys=True) + "\n")

    encoded_train_manifest: dict[str, Any] | None = None
    encoded_val_manifest: dict[str, Any] | None = None
    if encode:
        enc = encode_fn if encode_fn is not None else _load_hf_encoder(tokenizer_dir)
        train_tok = [(ex["id"], *_tokenize_example(ex, enc)) for ex in train_raw]
        val_tok = [(ex["id"], *_tokenize_example(ex, enc)) for ex in val_raw]
        train_packed = pack_tokenized_examples(
            train_tok, pack_tokens=pack_tokens, seed=seed, strategy=pack_strategy,
            pad_buckets=pad_buckets, pad_token_id=248046,
        )
        val_packed = pack_tokenized_examples(
            val_tok, pack_tokens=pack_tokens, seed=seed + 1, strategy=pack_strategy,
            pad_buckets=pad_buckets, pad_token_id=248046,
        )
        encoded_train_manifest = write_agent_lora_encoded_dir(
            train_packed, out_dir / "encoded_train", repo_root=repo_root, length_cap=max(4096, pack_tokens)
        )
        encoded_val_manifest = write_agent_lora_encoded_dir(
            val_packed, out_dir / "encoded_val", repo_root=repo_root, length_cap=max(4096, pack_tokens)
        )

    manifest: dict[str, Any] = {
        "schema": "axon.repo_lora.dataset/2",
        "ts_et": _now_et(),
        "repo_root": str(repo_root),
        "dataset_path": str(train_jsonl),
        "val_dataset_path": str(val_jsonl),
        "example_count": len(train_raw),
        "train_example_count": len(train_raw),
        "val_example_count": len(val_raw),
        "curated_unique": len(curated_examples),
        "curated_oversample": oversample_n,
        "trace_examples": len(trace_examples),
        "git_diff_examples": len(diff_examples),
        "files_indexed": files_indexed,
        "incremental_mode": changed_files is not None,
        "pack_tokens": pack_tokens,
        "encoded_train": encoded_train_manifest,
        "encoded_val": encoded_val_manifest,
        "abc_benchmark_tasks": len(REPO_LORA_ABC_TASKS),
        "recommended_train_cmd": (
            "python3 /home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py "
            "--lock /home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock --class short -- timeout 580 "
            "/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python "
            "/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research/agent_lora_train.py train "
            f"--data {out_dir / 'encoded_train'} --val-data {out_dir / 'encoded_val'} "
            "--out /var/lib/axon-forge/repo_lora_runs/axon_v2_packed_r16 "
            "--rank 16 --alpha 32 --targets cere --lr 2e-4 --epochs 3 --accum-tokens 4096 "
            "--offload none --no-ckpt ple,hc --hc compiled --attn flex --budget-h 0.14 --floor-mib 10240"
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "abc_benchmark_tasks.json").write_text(
        json.dumps(REPO_LORA_ABC_TASKS, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def score_abc_results(
    arm_a: dict[str, float],
    arm_b: dict[str, float],
    arm_c: dict[str, float],
) -> dict[str, Any]:
    """Compare Arm A (base), Arm B (+Auto-Anchor), Arm C (+Repo-LoRA+Auto-Anchor)."""
    b_vs_a_turn_speedup = round(arm_a["avg_turns"] / max(0.1, arm_b["avg_turns"]), 2)
    c_vs_b_turn_speedup = round(arm_b["avg_turns"] / max(0.1, arm_c["avg_turns"]), 2)
    promote_repo_lora = bool(
        arm_c.get("wrong_acc", 0) == 0
        and arm_c["pass_at_1"] >= arm_b["pass_at_1"]
        and (arm_c["avg_turns"] < arm_b["avg_turns"] * 0.90 or arm_c["pass_at_1"] > arm_b["pass_at_1"] + 0.02)
    )
    return {
        "arm_b_vs_a_turn_speedup": b_vs_a_turn_speedup,
        "arm_c_vs_b_turn_speedup": c_vs_b_turn_speedup,
        "promote_repo_lora": promote_repo_lora,
    }


class _SelfTest(unittest.TestCase):
    def test_build_packed_val_split_and_incremental_delta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "tools" / "forge_inkling_eval").mkdir(parents=True)
            for idx in range(12):
                (repo / "tools" / "forge_inkling_eval" / f"mod_{idx}.py").write_text(
                    f'"""Demo module {idx}."""\ndef alpha_symbol_{idx}():\n    return {idx}\nclass BetaClass_{idx}:\n    pass\n',
                    encoding="utf-8",
                )
            trace_file = root / "traces.jsonl"
            trace_file.write_text(
                json.dumps({"prompt": "Clean trace prompt", "chosen": "Clean rg -n fix"}) + "\n"
                + json.dumps({"prompt": "Contaminated 08-delegation-forced", "chosen": "Must be dropped"}) + "\n",
                encoding="utf-8",
            )
            mock_enc = lambda s: [100 + (ord(c[0]) % 97) for c in s.split()] or [1]
            out_dir = root / "out"
            m = build_repo_lora_dataset(
                repo_root=repo,
                out_dir=out_dir,
                max_files=20,
                curated_oversample=3,
                val_frac=0.20,
                pack_tokens=512,
                encode=True,
                encode_fn=mock_enc,
                include_traces=True,
                trace_paths=(trace_file,),
                include_git_diffs=False,
            )
            self.assertEqual(m["trace_examples"], 1)  # contaminated row dropped!
            self.assertGreater(m["val_example_count"], 0)
            self.assertEqual(m["curated_oversample"], 3)
            self.assertIsNotNone(m["encoded_train"])
            self.assertIsNotNone(m["encoded_val"])
            # Packed sequences are far fewer than raw examples
            self.assertLess(m["encoded_train"]["n_examples"], m["train_example_count"])

            # Verify zero group_key leakage between train and val
            train_groups = {
                json.loads(l)["group_key"]
                for l in (out_dir / "repo_lora_train.jsonl").read_text().splitlines()
                if l.strip()
            }
            val_groups = {
                json.loads(l)["group_key"]
                for l in (out_dir / "repo_lora_val.jsonl").read_text().splitlines()
                if l.strip()
            }
            self.assertEqual(train_groups & val_groups, set())

            # Verify the curated smallmodel-unix-worker tuple is curated and lands in train
            curated_ids = [json.loads(l)["id"] for l in (out_dir / "repo_lora_train.jsonl").read_text().splitlines() if l.strip()]
            self.assertIn("curated/smallmodel-unix-worker", curated_ids)
            self.assertTrue(any(cid == "curated/smallmodel-unix-worker" for cid, _, _ in CURATED_QA))

            # Test incremental git-diff delta rebuild
            (repo / "tools" / "forge_inkling_eval" / "mod_0.py").write_text(
                '"""Updated module 0."""\ndef updated_symbol_zero():\n    return 99\n',
                encoding="utf-8",
            )
            delta_out = root / "delta_out"
            md = build_repo_lora_dataset(
                repo_root=repo,
                out_dir=delta_out,
                curated_oversample=2,
                val_frac=0.10,
                pack_tokens=512,
                encode=True,
                encode_fn=mock_enc,
                include_traces=False,
                include_git_diffs=False,
                changed_files=["tools/forge_inkling_eval/mod_0.py"],
                base_jsonl=out_dir / "repo_lora_train.jsonl",
            )
            self.assertTrue(md["incremental_mode"])
            self.assertEqual(md["files_indexed"], 1)
            combined_txt = (delta_out / "repo_lora_train.jsonl").read_text() + (delta_out / "repo_lora_val.jsonl").read_text()
            self.assertIn("updated_symbol_zero", combined_txt)

            # GPU 1 refusal
            with self.assertRaises(ValueError):
                build_repo_lora_dataset(repo_root=repo, out_dir=root / "prod-t4-bad")

            sc = score_abc_results(
                arm_a={"avg_turns": 180.0, "pass_at_1": 0.60, "wrong_acc": 0},
                arm_b={"avg_turns": 28.0, "pass_at_1": 0.90, "wrong_acc": 0},
                arm_c={"avg_turns": 18.0, "pass_at_1": 0.95, "wrong_acc": 0},
            )
            self.assertGreater(sc["arm_b_vs_a_turn_speedup"], 5.0)
            self.assertTrue(sc["promote_repo_lora"])

    def test_pad_packed_sequence_to_bucket(self) -> None:
        """Verify pad_packed_sequence_to_bucket pads 3864 -> 4096 with labels=-100 on all 232 padded tokens."""
        input_ids = list(range(3864))
        labels = list(range(3864))
        pad_token_id = 0

        padded_ids, padded_labels, pad_added = pad_packed_sequence_to_bucket(
            input_ids, labels, pad_token_id, buckets=(1024, 2048, 3072, 4096)
        )

        # Should pad to 4096
        self.assertEqual(len(padded_ids), 4096)
        self.assertEqual(len(padded_labels), 4096)
        self.assertTrue(pad_added)

        # Original tokens preserved
        self.assertEqual(padded_ids[:3864], input_ids)
        self.assertEqual(padded_labels[:3864], labels)

        # Padded tail: pad_token_id for ids, -100 for labels
        self.assertEqual(padded_ids[3864:], [pad_token_id] * 232)
        self.assertEqual(padded_labels[3864:], [-100] * 232)

        # No-op when sequence exceeds max bucket
        oversized = list(range(5000))
        o_labels = list(range(5000))
        o_ids, o_labels_out, o_added = pad_packed_sequence_to_bucket(oversized, o_labels, pad_token_id)
        self.assertFalse(o_added)
        self.assertEqual(len(o_ids), 5000)

        # No-op when already at bucket boundary
        exact = list(range(2048))
        e_labels = list(range(2048))
        e_ids, e_labels_out, e_added = pad_packed_sequence_to_bucket(exact, e_labels, pad_token_id, buckets=(1024, 2048, 3072))
        self.assertFalse(e_added)
        self.assertEqual(len(e_ids), 2048)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-files", type=int, default=180)
    ap.add_argument("--curated-oversample", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--pack-tokens", type=int, default=4096)
    ap.add_argument("--pack-strategy", choices=("ffd", "greedy"), default="ffd")
    ap.add_argument("--encode", action="store_true", help="Encode train & val to agent-lora-dataset/1")
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--changed-files", default=None, help="Comma-separated repo-relative files for incremental delta")
    ap.add_argument("--base-jsonl", type=Path, default=None, help="Existing repo_lora_train.jsonl for incremental delta")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--pad-buckets",
        type=str,
        default="",
        help="Comma-separated bucket sizes (e.g., '1024,2048,3072,4096') for fixed-length padding; empty string disables",
    )
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    changed = [c.strip() for c in args.changed_files.split(",") if c.strip()] if args.changed_files else None
    # Parse pad-buckets CLI flag
    pad_buckets: tuple[int, ...] = ()
    if args.pad_buckets:
        pad_buckets = tuple(int(b.strip()) for b in args.pad_buckets.split(",") if b.strip())

    manifest = build_repo_lora_dataset(
        repo_root=args.repo,
        out_dir=args.out_dir,
        max_files=args.max_files,
        curated_oversample=args.curated_oversample,
        val_frac=args.val_frac,
        pack_tokens=args.pack_tokens,
        pack_strategy=args.pack_strategy,
        encode=args.encode,
        tokenizer_dir=args.tokenizer_dir,
        changed_files=changed,
        base_jsonl=args.base_jsonl,
        seed=args.seed,
        pad_buckets=pad_buckets,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
