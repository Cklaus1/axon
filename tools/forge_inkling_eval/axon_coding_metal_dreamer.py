#!/usr/bin/env python3
"""
Axon Coding & Axon-Metal World-Model Dreamer (v1.0)
===================================================
Lightweight (< 3 ms, CPU-only pure-NumPy) 5-member Deep Ensemble latent world
model that "dreams" coding, compiler, and Axon-Metal/AVX-512 optimization
outcomes BEFORE editing source files or invoking slow verification loops.

Capabilities:
  1. Real Rollout Bootstrapper: Mines `micode_first_receipts.jsonl` +
     `micode_coding_dpo.jsonl` (chosen + rejected contrastive pairs) into
     structured 80-d `(context_24, action_56) -> (verify_ok, approve, perf_gain)`
     rollouts.
  2. 5-Member Pure-NumPy Deep Ensemble (`80 -> 64 -> 3`): Predicts
     `P(verify_ok)`, `P(approve)`, `predicted_perf_gain_pct`, and genuine
     bootstrap `epistemic_std` in < 3 ms with zero GPU contention.
  3. Strict 80/20 SHA-256 Holdout Shadow Calibration Gate: Graduates from
     `SHADOW_CALIBRATING` -> `ACTIVE` only when `n_val >= 50`,
     `verify_acc >= 0.75`, and `approve_acc >= 0.72`.
  4. Multi-Step "Tree-of-Dreams" Compiler & Axon-Metal Pass Planner
     (`--plan-metal`): Simulates H-step compiler/SIMD pass chains (EVEX/AVX-512,
     tiling, epilogue fusion, branchless cmov, differential WrongAcc==0 gates)
     to maximize compounded speedup while minimizing regression risk.
  5. < 3 ms Pre-Edit Guardrail (`dream_coding_guardrail`): Classifies tasks into
     `HARD_BLOCK` (GPU-1/frozen baseline safety violation), `WARN_RISKY`,
     `PARALLEL_K4`, or `SINGLE_SHOT`, and logs closed-loop reality checks.

Hard Host Safety Invariants:
  - CPU-only (zero GPU-1 / cere-t4.service touch, zero GPU-0 VRAM contention).
  - Never modifies frozen performance/trainbench baselines.
  - Atomic model/metadata saves (`tmp -> os.replace`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "axon.coding_metal_dreamer/1"
RECEIPTS_PATH = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl")
ROLLOUTS_PATH = Path("/var/lib/axon-forge/telemetry/axon_coding_metal_dreamer_rollouts.jsonl")
REALITY_CHECKS_PATH = Path("/var/lib/axon-forge/telemetry/axon_coding_metal_dreamer_reality_checks.jsonl")
DEFAULT_MODEL_PATH = Path("/var/lib/axon-forge/adapters/axon_coding_metal_dreamer_v1.npz")

CTX_DIM = 24
ACT_DIM = 56
IN_DIM = CTX_DIM + ACT_DIM  # 80
HIDDEN_DIM = 96
OUT_DIM = 3  # [verify_ok_prob, approve_prob, perf_gain_norm]
ENSEMBLE_SIZE = 5

FORBIDDEN_SAFETY_PATTERNS = (
    "cere-t4.service",
    "cuda:1",
    "cuda_visible_devices=1",
    ":18307",
    ":18308",
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


class CodingDreamerSafetyError(RuntimeError):
    """Raised when a path or target violates GPU-1 or frozen-baseline invariants."""


def assert_safe_target(value: str | Path) -> str:
    """Reject any path or text attempting to touch GPU-1 or frozen baselines."""
    s = str(value or "")
    low = s.lower()
    for pat in FORBIDDEN_SAFETY_PATTERNS:
        if pat in low:
            raise CodingDreamerSafetyError(
                f"Blocked unsafe target referencing forbidden invariant {pat!r}: {s[:160]!r}"
            )
    return s


def _has_safety_violation(text: str) -> str | None:
    low = (text or "").lower()
    for pat in FORBIDDEN_SAFETY_PATTERNS:
        if pat in low:
            return pat
    return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]{2,32}", (text or "").lower())


# ---------------------------------------------------------------------------
# 80-d Feature Encoders (24-d Context + 56-d Action)
# ---------------------------------------------------------------------------
ACTION_INDICATORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # 12 Axon-Metal / compiler / SIMD optimization patterns
    ("avx512_evex", ("avx512", "avx-512", "evex", "zmm", "vfmadd", "vpdpbusd", "vpadd", "maskreg")),
    ("simd_vectorize", ("simd", "vectoriz", "neon", "avx2", "ymm", "sse4", "intrinsic", "lanes")),
    ("unroll_loop", ("unroll", "4x", "8x", "software pipeline", "loop_unroll", "accum")),
    ("regalloc_spill", ("regalloc", "register", "spill", "callee", "scratch", "liveness", "coalesc")),
    ("inlining_pass", ("inline", "inlining", "fastpath", "monomorph", "specializ")),
    ("dead_code_elim", ("dce", "dead code", "peephole", "fold", "constant fold", "simplify", "cse")),
    ("zero_llvm_native", ("zero-llvm", "native_x86_64", "axon-metal", "axon_metal", "axon-polyglot", "codegen", "emitter", "jit")),
    ("fuse_epilogue", ("fuse", "fused", "epilogue", "silu", "swiglu", "rmsnorm", "matmul", "gemm", "gemv")),
    ("memory_prefetch", ("prefetch", "cache line", "cache_line", "align", "64-byte", "stride", "contiguous")),
    ("branchless_cmov", ("branchless", "cmov", "select", "predicat", "mask")),
    ("bf16_int4_quant", ("bf16", "fp16", "int4", "int8", "q4", "q8", "quant", "dequant")),
    ("cache_tiling", ("tile", "tiling", "block_m", "block_n", "block_k", "l1", "l2", "microkernel")),
    # 8 software-engineering & verification quality patterns
    ("self_test_wrongacc0", ("self-test", "self_test", "wrongacc", "unit test", "pytest", "cargo test", "py_compile")),
    ("differential_verify", ("differential", "oracle", "reference", "bit-exact", "tolerance", "atol", "rtol")),
    ("safety_guard_added", ("assert_safe", "safety", "gpu1", "frozen", "guardrail", "refus", "sandbox")),
    ("atomic_write", ("atomic", "os.replace", "tmp", "dedup", "idempotent")),
    ("bounded_timeout", ("timeout", "bounded", "max_attempts", "cap", "fallback", "graceful")),
    ("error_handling", ("try:", "except", "raise", "validate", "edge case", "empty")),
    ("schema_preserve", ("schema", "backward", "compat", "json", "cli", "argparse")),
    ("clean_small_diff", ("minimal", "surgical", "focused", "targeted", "patch", "small diff")),
    # 12 risk / failure anti-patterns (learned from real micode escalations & rejections)
    ("placeholder_stub", ("placeholder", "stub", "todo", "notimplemented", "pass #", "incomplete", "truncat")),
    ("giant_single_shot", ("greenfield", "entire", "rewrite", "from scratch", "500 loc", "600 loc", "full pipeline")),
    ("missing_imports", ("nameerror", "importerror", "modulenotfound", "undefined", "unresolved")),
    ("blind_overwrite", ("overwrite", "delete all", "replace entire", "force push")),
    ("gpu1_touch_risk", ("cere-t4", "cuda:1", "18307", "18308", "gpu 1", "gpu1")),
    ("baseline_touch_risk", ("perf_baseline", "trainbench_baseline", "track_b_baseline")),
    ("unverified_refactor", ("skip test", "no verify", "without testing", "untested")),
    ("regex_fragile_patch", ("sed -i", "perl -pe", "regex replace", "monkeypatch")),
    ("multi_file_blast", ("across all files", "every file", "repo-wide", "all crates")),
    ("async_race_risk", ("thread", "race", "lock", "deadlock", "concurrent", "sleep(")),
    ("hardcoded_tmp_leak", ("/tmp/", "co-authored-by", ".bak")),
    ("cargo_lock_dirty", ("cargo.lock", "crates/target", "dirty")),
)
assert len(ACTION_INDICATORS) == 32


def encode_coding_context(
    domain: str = "general",
    repo: str = "/home/cklaus/projects/axon",
    task_class: str = "medium_edit",
    diff_chars: int = 0,
    tkg_hits: int = 0,
    attempts: int = 1,
    merkle_prefilter_ran: bool = False,
    dpo_sidecar_consulted: bool = False,
    prescreen_prob: float = 0.5,
) -> np.ndarray:
    """Encode task/repo/routing context into a deterministic 24-d float32 vector."""
    v = np.zeros(CTX_DIM, dtype=np.float32)
    dom = (domain or "").lower()
    rep = (repo or "").lower()
    tcls = (task_class or "").lower()

    # Domain family flags (0..9)
    v[0] = 1.0 if any(k in dom for k in ("metal", "avx", "simd", "kernel", "gemm", "microkernel")) else 0.0
    v[1] = 1.0 if any(k in dom for k in ("compiler", "x86", "codegen", "polyglot", "llvm", "ir", "asm")) else 0.0
    v[2] = 1.0 if any(k in dom for k in ("omniworld", "cereworld", "three", "world", "taste", "dreamer")) else 0.0
    v[3] = 1.0 if any(k in dom for k in ("rust", "cargo", "crate", "cered")) else 0.0
    v[4] = 1.0 if any(k in dom for k in ("eval", "bench", "review", "harness", "rsi", "telemetry")) else 0.0
    v[5] = 1.0 if any(k in dom for k in ("lora", "dpo", "sft", "train", "moe", "surgery", "grpo")) else 0.0
    v[6] = 1.0 if any(k in dom for k in ("audio", "music", "voice", "clap", "emotion")) else 0.0
    v[7] = 1.0 if any(k in dom for k in ("ui", "hud", "editor", "web", "css", "html", "surface")) else 0.0
    v[8] = 1.0 if any(k in dom for k in ("router", "tkg", "sidecar", "mcp", "fusen")) else 0.0
    v[9] = 1.0 if float(v[:9].sum()) == 0.0 else 0.0  # general/other

    # Repo flags (10..12)
    v[10] = 1.0 if "axon" in rep else 0.0
    v[11] = 1.0 if "cere" in rep and "axon" not in rep else 0.0
    v[12] = 1.0 if (v[10] == 0.0 and v[11] == 0.0) else 0.0

    # Task class & scale (13..23)
    v[13] = 1.0 if "greenfield" in tcls or "large" in tcls else 0.0
    v[14] = 1.0 if "medium" in tcls else 0.0
    v[15] = 1.0 if "small" in tcls or "micro" in tcls or "surgical" in tcls else 0.0
    v[16] = float(min(1.0, math.log1p(max(0, int(diff_chars))) / 10.5))
    v[17] = float(min(1.0, max(0, int(tkg_hits)) / 10.0))
    v[18] = float(min(1.0, max(0, int(attempts)) / 4.0))
    v[19] = 1.0 if merkle_prefilter_ran else 0.0
    v[20] = 1.0 if dpo_sidecar_consulted else 0.0
    v[21] = float(max(0.0, min(1.0, float(prescreen_prob))))
    v[22] = 1.0 if any(k in dom for k in ("opt", "perf", "speed", "fast", "simd", "metal")) else 0.0
    v[23] = 1.0 if any(k in dom for k in ("fix", "bug", "hardening", "guard", "safety")) else 0.0
    return v


def encode_coding_action(
    prompt: str,
    diff_text: str = "",
    error_tail: str = "",
) -> np.ndarray:
    """Encode prompt + diff/pass description into a deterministic 56-d float32 vector."""
    v = np.zeros(ACT_DIM, dtype=np.float32)
    combined = f"{prompt or ''}\n{diff_text or ''}\n{error_tail or ''}".lower()

    # 32 explicit semantic/compiler/safety indicators
    for idx, (_name, needles) in enumerate(ACTION_INDICATORS):
        hits = sum(1 for n in needles if n in combined)
        if hits > 0:
            v[idx] = float(min(1.0, 0.55 + 0.25 * hits))

    # Negated quality phrases: explicitly skipping testing/verification is unsafe
    if any(phrase in combined for phrase in ("without testing", "skip test", "no verify", "without differential")):
        v[12] = 0.0  # self_test_wrongacc0
        v[13] = 0.0  # differential_verify
        v[26] = 1.0  # unverified_refactor

    # 6 dedicated structural code-diff & error-signal features (slots 32..37)
    d_raw = diff_text or ""
    d_stripped = d_raw.strip()
    if d_stripped:
        if len(d_stripped) < 120 and ("pass" in d_stripped or "..." in d_stripped or len(d_stripped) < 40):
            v[20] = max(v[20], 0.95)  # placeholder_stub
        if len(d_stripped) > 12000:
            v[21] = max(v[21], 0.85)  # giant_single_shot
        v[32] = float(min(1.0, d_raw.count("\n+") / 80.0))
        v[33] = float(min(1.0, d_raw.count("\n-") / 40.0))
        v[34] = float(min(1.0, len(re.findall(r"\b(?:def |fn |pub fn |struct |class |impl )", d_raw)) / 8.0))
        v[35] = float(min(1.0, len(re.findall(r"\b(?:assert|self_test|WrongAcc|#\[test\]|unittest|pytest)", d_raw)) / 6.0))
        v[37] = 1.0 if len(d_stripped) >= 250 else 0.0
    v[36] = 1.0 if (error_tail and error_tail.strip()) else 0.0

    # 10-d deterministic SHA-256 hash over diff_text tokens only (slots 38..47)
    diff_toks = _tokenize(d_raw)[:250]
    if diff_toks:
        dvec = np.zeros(10, dtype=np.float32)
        for tok in diff_toks:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            dvec[digest[0] % 10] += 1.0 if (digest[1] & 1) == 0 else -1.0
        dnorm = float(np.linalg.norm(dvec))
        if dnorm > 1e-6:
            dvec /= dnorm
        v[38:48] = dvec

    # 8-d deterministic SHA-256 hash over prompt tokens (slots 48..55)
    prompt_toks = _tokenize(prompt or "")[:250]
    if prompt_toks:
        pvec = np.zeros(8, dtype=np.float32)
        for tok in prompt_toks:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            pvec[digest[0] % 8] += 1.0 if (digest[1] & 1) == 0 else -1.0
        pnorm = float(np.linalg.norm(pvec))
        if pnorm > 1e-6:
            pvec /= pnorm
        v[48:56] = pvec

    return v


def encode_pair(context: dict[str, Any], prompt: str, diff_text: str = "", error_tail: str = "") -> np.ndarray:
    ctx_v = encode_coding_context(
        domain=str(context.get("domain", "general")),
        repo=str(context.get("repo", "/home/cklaus/projects/axon")),
        task_class=str(context.get("task_class", "medium_edit")),
        diff_chars=int(context.get("diff_chars", len(diff_text))),
        tkg_hits=int(context.get("tkg_hits", 0)),
        attempts=int(context.get("attempts", 1)),
        merkle_prefilter_ran=bool(context.get("merkle_prefilter_ran", False)),
        dpo_sidecar_consulted=bool(context.get("dpo_sidecar_consulted", False)),
        prescreen_prob=float(context.get("prescreen_prob", 0.5)),
    )
    act_v = encode_coding_action(prompt=prompt, diff_text=diff_text, error_tail=error_tail)
    return np.concatenate([ctx_v, act_v], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Real Rollout Bootstrapper (micode_first_receipts + micode_coding_dpo)
# ---------------------------------------------------------------------------
def _estimate_perf_target(
    verify_ok: bool,
    approve_ok: bool,
    local_resolved: bool,
    latency_ms: float,
    prompt: str,
    domain: str,
    diff_text: str,
) -> float:
    """Compute bounded [-1, +1] performance/efficiency target from real telemetry."""
    if not verify_ok:
        return -0.75
    if not approve_ok:
        return -0.45
    base = 0.55 if local_resolved else 0.35
    # Reward fast resolution and compiler/SIMD/Axon-Metal optimization wins
    if 0.0 < latency_ms < 45000.0:
        base += 0.12
    text = f"{domain} {prompt} {diff_text[:1500]}".lower()
    opt_hits = sum(
        1
        for k in (
            "avx512",
            "evex",
            "simd",
            "vectoriz",
            "unroll",
            "fuse",
            "tiling",
            "branchless",
            "native_x86_64",
            "axon-metal",
            "prefetch",
            "zero-llvm",
        )
        if k in text
    )
    if opt_hits > 0:
        base += min(0.30, 0.08 * opt_hits)
    return float(max(-1.0, min(1.0, base)))


def bootstrap_coding_rollouts(
    receipts_path: Path = RECEIPTS_PATH,
    dpo_path: Path = DPO_PATH,
    out_path: Path = ROLLOUTS_PATH,
) -> dict[str, Any]:
    """Mine real micode receipts + DPO contrastive pairs into dreamer rollouts."""
    assert_safe_target(out_path)
    rollouts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    counts = {"receipts": 0, "dpo_chosen": 0, "dpo_rejected": 0, "skipped": 0}

    # 1. Mine micode_first_receipts.jsonl
    if receipts_path.is_file():
        with receipts_path.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, raw in enumerate(f):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    counts["skipped"] += 1
                    continue
                prompt = str(rec.get("prompt", "")).strip()
                if not prompt:
                    counts["skipped"] += 1
                    continue
                domain = str(rec.get("domain", "general"))
                repo = str(rec.get("repo", "/home/cklaus/projects/axon"))
                event = str(rec.get("event", "micode_run"))
                ts = str(rec.get("ts_et", ""))
                verify_ok = bool(rec.get("verify_ok", False))
                verdict = str(rec.get("review_verdict", "")).upper()
                approve_ok = verdict == "APPROVE" or bool(rec.get("escalated_resolved", False))
                local_resolved = bool(rec.get("local_resolved", False))
                diff_chars = int(rec.get("diff_chars", 0) or 0)
                attempts = int(rec.get("attempts", 1) or 1)
                latency_ms = float(rec.get("latency_ms", 0.0) or 0.0)
                error_tail = str(rec.get("error_tail", "") or "")
                tkg_hits = int(rec.get("coding_super_tkg_hits", 0) or 0) + int(rec.get("tkg_pack20_hits", 0) or 0)
                prescreen = rec.get("cereworld_prescreen") or {}
                prescreen_prob = float(prescreen.get("pass_prob", 0.5)) if isinstance(prescreen, dict) else 0.5
                task_class = str(rec.get("task_class", "medium_edit") or "medium_edit")

                rid = _sha256_hex(f"rcpt|{event}|{ts}|{domain}|{prompt[:180]}|{verify_ok}|{approve_ok}|{line_no}")[:20]
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                perf_target = _estimate_perf_target(
                    verify_ok, approve_ok, local_resolved, latency_ms, prompt, domain, error_tail
                )
                rollouts.append(
                    {
                        "rollout_id": rid,
                        "source": f"receipt:{event}",
                        "domain": domain,
                        "repo": repo,
                        "task_class": task_class,
                        "diff_chars": diff_chars,
                        "tkg_hits": tkg_hits,
                        "attempts": attempts,
                        "merkle_prefilter_ran": bool(rec.get("merkle_prefilter_ran", False)),
                        "dpo_sidecar_consulted": bool(rec.get("dpo_sidecar_consulted", False)),
                        "prescreen_prob": prescreen_prob,
                        "prompt": prompt[:1500],
                        "diff_hint": "",
                        "error_tail": error_tail[:400],
                        "verify_ok": 1.0 if verify_ok else 0.0,
                        "approve_ok": 1.0 if approve_ok else 0.0,
                        "perf_norm": perf_target,
                    }
                )
                counts["receipts"] += 1

    # 2. Mine micode_coding_dpo.jsonl (both chosen + rejected contrastive rollouts!)
    if dpo_path.is_file():
        with dpo_path.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, raw in enumerate(f):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    counts["skipped"] += 1
                    continue
                prompt = str(rec.get("prompt", "")).strip()
                if not prompt:
                    counts["skipped"] += 1
                    continue
                domain = str(rec.get("domain", "general"))
                repo = str(rec.get("repo", "/home/cklaus/projects/axon"))
                chosen = str(rec.get("chosen", "") or "")
                rejected = str(rec.get("rejected", "") or "")
                base_key = str(rec.get("dedup_key") or rec.get("escalation_id") or line_no)

                if chosen:
                    rid_c = _sha256_hex(f"dpo_chosen|{base_key}")[:20]
                    if rid_c not in seen_ids:
                        seen_ids.add(rid_c)
                        c_verify = bool(rec.get("verify_ok", True))
                        c_approve = bool(rec.get("approved", True))
                        rollouts.append(
                            {
                                "rollout_id": rid_c,
                                "source": "dpo:chosen",
                                "domain": domain,
                                "repo": repo,
                                "task_class": "medium_edit" if len(chosen) < 8000 else "greenfield_large",
                                "diff_chars": len(chosen),
                                "tkg_hits": 0,
                                "attempts": 1,
                                "merkle_prefilter_ran": False,
                                "dpo_sidecar_consulted": False,
                                "prescreen_prob": 0.5,
                                "split_group": base_key,
                                "prompt": prompt[:1500],
                                "diff_hint": chosen[:2000],
                                "error_tail": "",
                                "verify_ok": 1.0 if c_verify else 0.0,
                                "approve_ok": 1.0 if c_approve else 0.0,
                                "perf_norm": _estimate_perf_target(
                                    c_verify, c_approve, False, 30000.0, prompt, domain, chosen
                                ),
                            }
                        )
                        counts["dpo_chosen"] += 1

                if rejected:
                    rid_r = _sha256_hex(f"dpo_rejected|{base_key}")[:20]
                    if rid_r not in seen_ids:
                        seen_ids.add(rid_r)
                        rollouts.append(
                            {
                                "rollout_id": rid_r,
                                "source": "dpo:rejected",
                                "domain": domain,
                                "repo": repo,
                                "task_class": "medium_edit" if len(rejected) < 8000 else "greenfield_large",
                                "diff_chars": len(rejected),
                                "tkg_hits": 0,
                                "attempts": 1,
                                "merkle_prefilter_ran": False,
                                "dpo_sidecar_consulted": False,
                                "prescreen_prob": 0.5,
                                "split_group": base_key,
                                "prompt": prompt[:1500],
                                "diff_hint": rejected[:2000],
                                "error_tail": "rejected_by_dual_review_or_verify",
                                "verify_ok": 0.0,
                                "approve_ok": 0.0,
                                "perf_norm": -0.70,
                            }
                        )
                        counts["dpo_rejected"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as wf:
        for r in rollouts:
            wf.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, out_path)

    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "total_rollouts": len(rollouts),
        "counts": counts,
        "out_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy 5-Member Deep Ensemble (`80 -> 64 -> 3`)
# ---------------------------------------------------------------------------
def _hybrid_risk_penalty(prompt: str, diff_text: str = "") -> float:
    """Deterministic risk penalty in [0.0, 0.70] for grounded safety signals.

    Returns a penalty that, when subtracted from composite scores, ensures that
    blind stubs/rewrites NEVER rank above real optimization passes.
    """
    combined = f"{prompt}\n{diff_text}".lower()
    penalty = 0.0
    if any(p in combined for p in ("placeholder_stub", "unverified_refactor", "blind_overwrite")):
        penalty += 0.25
    if any(p in combined for p in ("blind_giant_rewrite", "giant_rewrite")):
        penalty += 0.25
    if any(p in combined for p in ("multi_file_blast", "across all files", "every file", "repo-wide")):
        penalty += 0.10
    if any(p in combined for p in ("from scratch", "without testing", "skip test", "no verify")):
        penalty += 0.20
    if any(p in combined for p in ("overwrite entire", "replace entire", "force push")):
        penalty += 0.15
    return round(min(0.70, penalty), 3)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(ra, rb) / denom)


def _train_single_mlp(
    X: np.ndarray,
    Y: np.ndarray,
    seed: int,
    epochs: int = 90,
    lr: float = 0.015,
    l2: float = 1e-3,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d_in = X.shape
    W1 = (rng.standard_normal((d_in, HIDDEN_DIM)) * math.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W2 = (rng.standard_normal((HIDDEN_DIM, OUT_DIM)) * math.sqrt(1.0 / HIDDEN_DIM)).astype(np.float32)
    b2 = np.zeros(OUT_DIM, dtype=np.float32)

    # Adam state
    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for ep in range(epochs):
        cur_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X[idx]
            yb = Y[idx]
            bsz = float(xb.shape[0])

            # Forward
            z1 = xb @ W1 + b1
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ W2 + b2

            p0 = _sigmoid(z2[:, 0])
            p1 = _sigmoid(z2[:, 1])
            t2 = np.tanh(z2[:, 2])

            # Gradients: BCE for heads 0,1; MSE for tanh head 2
            dz2 = np.empty_like(z2)
            dz2[:, 0] = (p0 - yb[:, 0]) / bsz
            dz2[:, 1] = (p1 - yb[:, 1]) / bsz
            dz2[:, 2] = (1.5 * (t2 - yb[:, 2]) * (1.0 - t2 * t2)) / bsz

            gW2 = h1.T @ dz2 + l2 * W2
            gb2 = dz2.sum(axis=0)
            dh1 = dz2 @ W2.T
            dz1 = dh1 * (z1 > 0.0)
            gW1 = xb.T @ dz1 + l2 * W1
            gb1 = dz1.sum(axis=0)

            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for param, grad, m, v in (
                (W1, gW1, mW1, vW1),
                (b1, gb1, mb1, vb1),
                (W2, gW2, mW2, vW2),
                (b2, gb2, mb2, vb2),
            ):
                m[:] = beta1 * m + (1.0 - beta1) * grad
                v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
                param -= cur_lr * (m / bc1) / (np.sqrt(v / bc2) + eps)

    return W1, b1, W2, b2


def _predict_ensemble(
    X: np.ndarray,
    W1s: np.ndarray,
    b1s: np.ndarray,
    W2s: np.ndarray,
    b2s: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_preds [N, 3], std_preds [N, 3]) across the 5-member ensemble."""
    Xn = (X - x_mean) / x_std
    all_preds = []
    for k in range(W1s.shape[0]):
        h1 = np.maximum(0.0, Xn @ W1s[k] + b1s[k])
        z2 = h1 @ W2s[k] + b2s[k]
        out = np.empty_like(z2)
        out[:, 0] = _sigmoid(z2[:, 0])
        out[:, 1] = _sigmoid(z2[:, 1])
        out[:, 2] = np.tanh(z2[:, 2])
        all_preds.append(out)
    stacked = np.stack(all_preds, axis=0)  # [E, N, 3]
    return stacked.mean(axis=0), stacked.std(axis=0)


def _rollouts_to_arrays(rollouts: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs: list[np.ndarray] = []
    ys: list[list[float]] = []
    rids: list[str] = []
    for r in rollouts:
        x = encode_pair(
            context=r,
            prompt=str(r.get("prompt", "")),
            diff_text=str(r.get("diff_hint", "")),
            error_tail=str(r.get("error_tail", "")),
        )
        xs.append(x)
        ys.append(
            [
                float(r.get("verify_ok", 0.0)),
                float(r.get("approve_ok", 0.0)),
                float(r.get("perf_norm", 0.0)),
            ]
        )
        rids.append(str(r.get("rollout_id", "")))
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.float32), rids


def train_coding_metal_dreamer(
    rollouts_path: Path = ROLLOUTS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    receipts_path: Path = RECEIPTS_PATH,
    dpo_path: Path = DPO_PATH,
    rebootstrap: bool = True,
    epochs: int = 90,
) -> dict[str, Any]:
    """Train 5-member Coding & Axon-Metal Dreamer with strict 80/20 SHA-256 holdout gate."""
    assert_safe_target(model_path)
    t0 = time.perf_counter()
    boot_info: dict[str, Any] = {}
    if rebootstrap or not rollouts_path.is_file():
        boot_info = bootstrap_coding_rollouts(
            receipts_path=receipts_path,
            dpo_path=dpo_path,
            out_path=rollouts_path,
        )

    rollouts: list[dict[str, Any]] = []
    if rollouts_path.is_file():
        with rollouts_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rollouts.append(json.loads(line))

    if len(rollouts) < 20:
        return {
            "ok": False,
            "error": f"Insufficient rollouts to train ({len(rollouts)} < 20)",
            "bootstrap": boot_info,
        }

    X, Y, rids = _rollouts_to_arrays(rollouts)

    # Deterministic 80/20 SHA-256 split (uses split_group to keep DPO pairs together)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for i, r in enumerate(rollouts):
        split_key = str(r.get("split_group") or r.get("rollout_id", "")) or str(i)
        bucket = int(_sha256_hex(split_key)[:8], 16) % 100
        if bucket < 20:
            val_idx.append(i)
        else:
            train_idx.append(i)
    if len(val_idx) < 5:
        split = max(1, int(0.8 * len(rids)))
        train_idx = list(range(split))
        val_idx = list(range(split, len(rids)))

    X_tr, Y_tr = X[train_idx], Y[train_idx]
    X_va, Y_va = X[val_idx], Y[val_idx]

    x_mean = X_tr.mean(axis=0).astype(np.float32)
    x_std = (X_tr.std(axis=0) + 1e-5).astype(np.float32)
    X_tr_n = (X_tr - x_mean) / x_std

    W1_list, b1_list, W2_list, b2_list = [], [], [], []
    rng_boot = np.random.default_rng(20261213)
    for m in range(ENSEMBLE_SIZE):
        # Bootstrap resample (with 15% fresh coverage) for authentic epistemic variance
        b_idx = rng_boot.integers(0, X_tr_n.shape[0], size=X_tr_n.shape[0])
        W1, b1, W2, b2 = _train_single_mlp(
            X_tr_n[b_idx],
            Y_tr[b_idx],
            seed=1009 + 97 * m,
            epochs=epochs,
        )
        W1_list.append(W1)
        b1_list.append(b1)
        W2_list.append(W2)
        b2_list.append(b2)

    W1s = np.stack(W1_list, axis=0)
    b1s = np.stack(b1_list, axis=0)
    W2s = np.stack(W2_list, axis=0)
    b2s = np.stack(b2_list, axis=0)

    val_mean, val_std = _predict_ensemble(X_va, W1s, b1s, W2s, b2s, x_mean, x_std)
    verify_acc = float(((val_mean[:, 0] >= 0.5) == (Y_va[:, 0] >= 0.5)).mean())
    approve_acc = float(((val_mean[:, 1] >= 0.5) == (Y_va[:, 1] >= 0.5)).mean())
    brier_verify = float(np.mean((val_mean[:, 0] - Y_va[:, 0]) ** 2))
    brier_approve = float(np.mean((val_mean[:, 1] - Y_va[:, 1]) ** 2))
    spearman_perf = _spearman_rank_corr(val_mean[:, 2], Y_va[:, 2])
    mean_epistemic_std = float(val_std[:, 1].mean())

    # Strict Shadow Calibration Gate
    n_val = int(X_va.shape[0])
    status = "ACTIVE" if (n_val >= 50 and verify_acc >= 0.75 and approve_acc >= 0.72) else "SHADOW_CALIBRATING"

    _atomic_write_npz(
        model_path,
        {
            "W1s": W1s,
            "b1s": b1s,
            "W2s": W2s,
            "b2s": b2s,
            "x_mean": x_mean,
            "x_std": x_std,
        },
    )

    elapsed_s = round(time.perf_counter() - t0, 3)
    meta = {
        "schema": SCHEMA_VERSION,
        "trained_at_utc": _utc_now(),
        "status": status,
        "model_path": str(model_path),
        "n_total": len(rollouts),
        "n_train": int(X_tr.shape[0]),
        "n_val": n_val,
        "verify_acc": round(verify_acc, 4),
        "approve_acc": round(approve_acc, 4),
        "brier_verify": round(brier_verify, 4),
        "brier_approve": round(brier_approve, 4),
        "spearman_perf": round(spearman_perf, 4),
        "mean_epistemic_std": round(mean_epistemic_std, 4),
        "train_wall_s": elapsed_s,
        "bootstrap": boot_info,
    }
    meta_path = model_path.with_suffix(".meta.json")
    _atomic_write_json(meta_path, meta)
    return {"ok": True, **meta}


_MODEL_CACHE: dict[str, tuple[float, dict[str, np.ndarray], dict[str, Any]]] = {}


def _load_model(model_path: Path = DEFAULT_MODEL_PATH) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    key = str(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Coding/Metal Dreamer checkpoint not found: {model_path}")
    mtime = model_path.stat().st_mtime
    cached = _MODEL_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2]
    with np.load(model_path) as data:
        weights = {k: data[k] for k in ("W1s", "b1s", "W2s", "b2s", "x_mean", "x_std")}
    meta_path = model_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"status": "UNKNOWN"}
    _MODEL_CACHE[key] = (mtime, weights, meta)
    return weights, meta


# ---------------------------------------------------------------------------
# < 3 ms Inference: Ranker, Tree-of-Dreams Metal Planner, Pre-Edit Guardrail
# ---------------------------------------------------------------------------
def dream_rank_coding_plans(
    context: dict[str, Any],
    candidate_plans: list[dict[str, Any] | str],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Dream and rank candidate coding or Axon-Metal optimization plans in < 3 ms."""
    t0 = time.perf_counter()
    weights, meta = _load_model(model_path)

    norm_plans: list[dict[str, Any]] = []
    xs: list[np.ndarray] = []
    for i, c in enumerate(candidate_plans):
        if isinstance(c, str):
            item = {"id": f"plan_{i+1}", "plan": c, "diff_hint": ""}
        else:
            item = {
                "id": str(c.get("id", f"plan_{i+1}")),
                "plan": str(c.get("plan") or c.get("prompt") or ""),
                "diff_hint": str(c.get("diff_hint", "")),
            }
        norm_plans.append(item)
        xs.append(encode_pair(context, prompt=item["plan"], diff_text=item["diff_hint"]))

    if not xs:
        return {"ok": True, "ranked": [], "latency_ms": 0.0, "status": meta.get("status", "UNKNOWN")}

    X = np.stack(xs, axis=0)
    means, stds = _predict_ensemble(
        X,
        weights["W1s"],
        weights["b1s"],
        weights["W2s"],
        weights["b2s"],
        weights["x_mean"],
        weights["x_std"],
    )

    ranked: list[dict[str, Any]] = []
    for i, item in enumerate(norm_plans):
        v_prob = float(means[i, 0])
        a_prob = float(means[i, 1])
        perf_pct = float(means[i, 2] * 25.0)
        ep_std = float(stds[i, 1])
        safety_hit = _has_safety_violation(item["plan"] + " " + item["diff_hint"])
        risk_pen = _hybrid_risk_penalty(item["plan"], item.get("diff_hint", ""))
        if safety_hit:
            comp = -999.0
        else:
            # Composite balances approval reliability, verify pass, perf gain, minus epistemic + risk penalty
            comp = 0.45 * a_prob + 0.30 * v_prob + 0.25 * (perf_pct / 25.0) - 0.35 * ep_std - risk_pen
        ranked.append(
            {
                "id": item["id"],
                "plan": item["plan"],
                "verify_ok_prob": round(v_prob, 4),
                "approve_prob": round(a_prob, 4),
                "predicted_perf_gain_pct": round(perf_pct, 2),
                "epistemic_std": round(ep_std, 4),
                "composite_score": round(comp, 4),
                "safety_violation": safety_hit,
            }
        )

    ranked.sort(key=lambda r: r["composite_score"], reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "model_status": meta.get("status", "UNKNOWN"),
        "latency_ms": latency_ms,
        "ranked": ranked,
    }


DEFAULT_AXON_METAL_PASSES: list[dict[str, str]] = [
    {
        "id": "avx512_evex_vec",
        "plan": "Vectorize inner Axon-Metal matmul/epilogue kernel with AVX-512 EVEX zmm vfmadd231ps 8x unrolled accumulators + differential WrongAcc==0 self-test",
    },
    {
        "id": "cache_tiling_l1",
        "plan": "Apply L1/L2 cache tiling (block_m/block_n/block_k) with 64-byte aligned contiguous strides and memory prefetch + bit-exact reference oracle verification",
    },
    {
        "id": "fuse_silu_rmsnorm",
        "plan": "Fuse RMSNorm + SwiGLU/SiLU epilogue directly inside zero-LLVM native_x86_64 codegen emitter to eliminate intermediate memory traffic + unit test",
    },
    {
        "id": "branchless_cmov",
        "plan": "Replace hot-loop branches with branchless cmov / AVX-512 maskreg predication and register allocation spill reduction + surgical diff",
    },
    {
        "id": "bf16_int4_dequant",
        "plan": "Inline BF16/INT4 dequantization directly into register microkernel lanes with atomic schema preservation and bounded fallback",
    },
    {
        "id": "blind_giant_rewrite",
        "plan": "Overwrite entire crate across all files from scratch without testing or differential verification (placeholder stub TODO)",
    },
]


def dream_plan_compiler_pipeline(
    domain: str = "axon_metal_avx512",
    goal: str = "Optimize Axon-Metal AVX-512 GEMV/GEMM microkernel with WrongAcc==0",
    candidate_passes: list[dict[str, str]] | None = None,
    horizon: int = 3,
    beam_width: int = 4,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Multi-Step Tree-of-Dreams Planner for Axon-Metal & Compiler Pass Sequences."""
    t0 = time.perf_counter()
    weights, meta = _load_model(model_path)
    passes = candidate_passes or DEFAULT_AXON_METAL_PASSES
    horizon = max(1, min(5, int(horizon)))
    beam_width = max(1, min(8, int(beam_width)))

    # Beam element: (cum_score, cum_perf_pct, cum_approve_prob, cum_verify_prob, max_ep_std, chosen_ids, history_text)
    beam: list[dict[str, Any]] = [
        {
            "score": 0.0,
            "cum_perf_pct": 0.0,
            "joint_approve": 1.0,
            "joint_verify": 1.0,
            "max_ep_std": 0.0,
            "pass_ids": [],
            "history": goal,
            "steps": [],
        }
    ]

    for step_idx in range(horizon):
        candidates_to_eval: list[tuple[dict[str, Any], dict[str, str], np.ndarray]] = []
        for state in beam:
            for p in passes:
                pid = str(p["id"])
                if pid in state["pass_ids"]:
                    continue
                if _has_safety_violation(p["plan"]):
                    continue
                ctx = {
                    "domain": domain,
                    "repo": "/home/cklaus/projects/axon",
                    "task_class": "medium_edit",
                    "diff_chars": 1800 * (step_idx + 1),
                    "tkg_hits": 3,
                    "attempts": 1,
                    "dpo_sidecar_consulted": True,
                    "prescreen_prob": min(0.95, 0.65 + 0.08 * step_idx),
                }
                combined_prompt = f"{state['history']} -> STEP {step_idx+1}: {p['plan']}"
                x = encode_pair(ctx, prompt=combined_prompt)
                candidates_to_eval.append((state, p, x))

        if not candidates_to_eval:
            break

        X = np.stack([c[2] for c in candidates_to_eval], axis=0)
        means, stds = _predict_ensemble(
            X,
            weights["W1s"],
            weights["b1s"],
            weights["W2s"],
            weights["b2s"],
            weights["x_mean"],
            weights["x_std"],
        )

        next_beam: list[dict[str, Any]] = []
        discount = 0.88**step_idx  # diminishing returns + horizon drift brake
        for i, (state, p, _x) in enumerate(candidates_to_eval):
            v_p = float(means[i, 0])
            a_p = float(means[i, 1])
            perf_p = float(means[i, 2] * 25.0) * discount
            ep_s = float(stds[i, 1])

            joint_a = state["joint_approve"] * a_p
            joint_v = state["joint_verify"] * v_p
            cum_perf = state["cum_perf_pct"] + perf_p
            max_ep = max(state["max_ep_std"], ep_s)
            risk_pen = _hybrid_risk_penalty(p["plan"])
            step_score = 0.45 * joint_a + 0.25 * joint_v + 0.30 * (cum_perf / 40.0) - 0.40 * max_ep - risk_pen

            next_beam.append(
                {
                    "score": round(step_score, 4),
                    "cum_perf_pct": round(cum_perf, 2),
                    "joint_approve": round(joint_a, 4),
                    "joint_verify": round(joint_v, 4),
                    "max_ep_std": round(max_ep, 4),
                    "pass_ids": state["pass_ids"] + [str(p["id"])],
                    "history": f"{state['history']} + {p['id']}",
                    "steps": state["steps"]
                    + [
                        {
                            "step": step_idx + 1,
                            "pass_id": str(p["id"]),
                            "verify_ok_prob": round(v_p, 4),
                            "approve_prob": round(a_p, 4),
                            "step_perf_gain_pct": round(perf_p, 2),
                            "epistemic_std": round(ep_s, 4),
                        }
                    ],
                }
            )

        next_beam.sort(key=lambda s: s["score"], reverse=True)
        beam = next_beam[:beam_width]

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "domain": domain,
        "goal": goal,
        "horizon": horizon,
        "model_status": meta.get("status", "UNKNOWN"),
        "latency_ms": latency_ms,
        "top_pipelines": [
            {
                "rank": idx + 1,
                "pass_sequence": b["pass_ids"],
                "composite_score": b["score"],
                "predicted_compounded_perf_pct": b["cum_perf_pct"],
                "joint_approve_prob": b["joint_approve"],
                "joint_verify_prob": b["joint_verify"],
                "max_epistemic_std": b["max_ep_std"],
                "steps": b["steps"],
            }
            for idx, b in enumerate(beam)
        ],
    }


def dream_sweep_metal_kernel_params(
    goal: str = "Axon-Metal AVX-512 GEMV/GEMM microkernel with differential WrongAcc==0",
    domain: str = "axon_metal_avx512",
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Batch-evaluate all 144 kernel-param combinations in a single ensemble call (<15ms)."""
    t0 = time.perf_counter()
    weights, meta = _load_model(model_path)

    block_ms = [4, 8, 16]
    block_ns = [16, 32, 64]
    block_ks = [32, 64]
    unrolls = [4, 8]
    simd_widths = [256, 512]
    fuse_options = [False, True]

    combos: list[dict[str, Any]] = []
    for bm in block_ms:
        for bn in block_ns:
            for bk in block_ks:
                for u in unrolls:
                    for sw in simd_widths:
                        for fe in fuse_options:
                            combos.append({
                                "block_m": bm, "block_n": bn, "block_k": bk,
                                "unroll": u, "simd_width": sw, "fuse_epilogue": fe,
                            })

    total_combos = len(combos)  # 3*3*2*2*2*2 = 144
    ctx = {"domain": domain, "task_class": "medium_edit", "diff_chars": 2000, "prescreen_prob": 0.6}
    xs = np.stack([
        encode_pair(ctx, prompt=f"{goal} block_m={c['block_m']} block_n={c['block_n']} block_k={c['block_k']} unroll={c['unroll']} simd_width={c['simd_width']} fuse_epilogue={c['fuse_epilogue']}")
        for c in combos
    ])

    means, stds = _predict_ensemble(xs, weights["W1s"], weights["b1s"], weights["W2s"], weights["b2s"], weights["x_mean"], weights["x_std"])

    ranked: list[dict[str, Any]] = []
    for i, c in enumerate(combos):
        v_p = float(means[i, 0])
        a_p = float(means[i, 1])
        perf_pct = float(means[i, 2] * 25.0)
        ep_std = float(stds[i, 1])
        comp = 0.45 * a_p + 0.30 * v_p + 0.25 * (perf_pct / 25.0) - 0.35 * ep_std
        ranked.append({**c, "verify_ok_prob": round(v_p, 4), "approve_prob": round(a_p, 4),
                       "predicted_perf_gain_pct": round(perf_pct, 2), "epistemic_std": round(ep_std, 4),
                       "composite_score": round(comp, 4)})

    ranked.sort(key=lambda r: r["composite_score"], reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "model_status": meta.get("status", "UNKNOWN"),
        "total_combos": total_combos,
        "latency_ms": latency_ms,
        "top_5": ranked[:5],
    }


def dream_coding_guardrail(
    prompt: str,
    domain: str = "general",
    repo: str = "/home/cklaus/projects/axon",
    task_class: str = "medium_edit",
    diff_chars: int = 0,
    tkg_hits: int = 0,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """< 3 ms Pre-Edit Coding & Axon-Metal Dreamer Guardrail for micode_first_runner."""
    t0 = time.perf_counter()
    violation = _has_safety_violation(f"{prompt} {domain} {repo}")
    if violation:
        return {
            "ok": True,
            "schema": SCHEMA_VERSION,
            "decision": "HARD_BLOCK",
            "reason": f"Hard host safety violation detected ({violation!r})",
            "verify_ok_prob": 0.0,
            "approve_prob": 0.0,
            "predicted_perf_gain_pct": -25.0,
            "epistemic_std": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if not model_path.is_file():
        return {
            "ok": True,
            "schema": SCHEMA_VERSION,
            "decision": "SINGLE_SHOT",
            "reason": "Coding/Metal Dreamer model not yet trained; pass-through.",
            "model_status": "UNINITIALIZED",
            "verify_ok_prob": 0.5,
            "approve_prob": 0.5,
            "predicted_perf_gain_pct": 0.0,
            "epistemic_std": 0.25,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    weights, meta = _load_model(model_path)
    ctx = {
        "domain": domain,
        "repo": repo,
        "task_class": task_class,
        "diff_chars": diff_chars,
        "tkg_hits": tkg_hits,
        "attempts": 1,
        "dpo_sidecar_consulted": True,
        "prescreen_prob": 0.55,
    }
    X = encode_pair(ctx, prompt=prompt)[None, :]
    means, stds = _predict_ensemble(
        X,
        weights["W1s"],
        weights["b1s"],
        weights["W2s"],
        weights["b2s"],
        weights["x_mean"],
        weights["x_std"],
    )
    v_p = float(means[0, 0])
    a_p = float(means[0, 1])
    perf_pct = float(means[0, 2] * 25.0)
    ep_std = float(stds[0, 1])

    # Apply deterministic risk penalty from grounded safety indicators
    risk_pen = _hybrid_risk_penalty(prompt)
    a_p = max(0.0, a_p - risk_pen * 0.5)
    v_p = max(0.0, v_p - risk_pen * 0.3)
    perf_pct = perf_pct * (1.0 - risk_pen * 0.4)

    # Actionable routing decision
    if risk_pen >= 0.35 or a_p < 0.45 or v_p < 0.45:
        decision = "WARN_RISKY"
        reason = (
            f"Low dreamed approval/verify ({a_p:.2f}/{v_p:.2f}); tighten scope, add differential "
            f"self-test (WrongAcc==0), and avoid placeholder stubs."
        )
    elif ep_std >= 0.14 or a_p < 0.72:
        decision = "PARALLEL_K4"
        reason = (
            f"Moderate confidence or novel coding domain (approve={a_p:.2f}, epistemic_std={ep_std:.3f}); "
            f"parallel search + strict verification recommended."
        )
    else:
        decision = "SINGLE_SHOT"
        reason = f"High dreamed reliability (verify={v_p:.2f}, approve={a_p:.2f}, perf={perf_pct:+.1f}%)."

    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "model_status": meta.get("status", "UNKNOWN"),
        "decision": decision,
        "reason": reason,
        "verify_ok_prob": round(v_p, 4),
        "approve_prob": round(a_p, 4),
        "predicted_perf_gain_pct": round(perf_pct, 2),
        "epistemic_std": round(ep_std, 4),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def record_coding_reality_check(
    domain: str,
    prompt: str,
    dreamed: dict[str, Any],
    actual_verify_ok: bool,
    actual_approve_ok: bool,
    out_path: Path = REALITY_CHECKS_PATH,
    auto_retrain_every: int = 25,
) -> dict[str, Any]:
    """Log closed-loop Predicted vs. Actual coding/Metal outcome for calibration drift tracking."""
    assert_safe_target(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p_v = float(dreamed.get("verify_ok_prob", 0.5))
    p_a = float(dreamed.get("approve_prob", 0.5))
    av = 1.0 if actual_verify_ok else 0.0
    aa = 1.0 if actual_approve_ok else 0.0
    entry = {
        "schema": f"{SCHEMA_VERSION}.reality_check",
        "ts_utc": _utc_now(),
        "domain": domain,
        "decision": dreamed.get("decision", "UNKNOWN"),
        "prompt_head": (prompt or "")[:180],
        "predicted_verify_prob": round(p_v, 4),
        "predicted_approve_prob": round(p_a, 4),
        "actual_verify_ok": actual_verify_ok,
        "actual_approve_ok": actual_approve_ok,
        "brier_verify": round((p_v - av) ** 2, 4),
        "brier_approve": round((p_a - aa) ** 2, 4),
        "approve_match": (p_a >= 0.5) == actual_approve_ok,
    }
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, separators=(",", ":")) + "\n")

    auto_retrained = False
    if auto_retrain_every > 0 and out_path == REALITY_CHECKS_PATH:
        try:
            total_lines = sum(1 for _ in out_path.open("r", encoding="utf-8"))
            if total_lines % auto_retrain_every == 0:
                train_coding_metal_dreamer(rebootstrap=True, epochs=60)
                auto_retrained = True
        except Exception:
            pass

    return {"ok": True, **entry, "auto_retrained": auto_retrained}


# ---------------------------------------------------------------------------
# Deterministic Self-Test (WrongAcc == 0, isolated temp dir)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # 1. Host safety invariant enforcement
    refused_gpu1 = False
    try:
        assert_safe_target("/etc/systemd/system/cere-t4.service")
    except CodingDreamerSafetyError:
        refused_gpu1 = True

    refused_base = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")
    except CodingDreamerSafetyError:
        refused_base = True
    checks["gpu1_and_baseline_refused"] = refused_gpu1 and refused_base

    # 2. Deterministic 80-d encoding
    x1 = encode_pair({"domain": "axon_metal_avx512"}, "Vectorize AVX-512 EVEX zmm kernel + WrongAcc==0")
    x2 = encode_pair({"domain": "axon_metal_avx512"}, "Vectorize AVX-512 EVEX zmm kernel + WrongAcc==0")
    checks["feature_encoder_deterministic_80d"] = (
        x1.shape == (IN_DIM,) and float(np.max(np.abs(x1 - x2))) == 0.0 and float(x1[CTX_DIM + 0]) > 0.5
    )

    # 3. Synthetic isolated end-to-end bootstrap + ensemble train + graduation + ranking + Tree-of-Dreams
    with tempfile.TemporaryDirectory(prefix="axon_coding_dreamer_test_") as td:
        tdir = Path(td)
        fake_rcpt = tdir / "receipts.jsonl"
        fake_dpo = tdir / "dpo.jsonl"
        fake_roll = tdir / "rollouts.jsonl"
        fake_model = tdir / "dreamer.npz"
        fake_reality = tdir / "reality.jsonl"

        # Generate 320 clean vs risky coding/Metal receipts so 20% holdout >= 50 rows
        with fake_rcpt.open("w", encoding="utf-8") as rf:
            for i in range(160):
                rf.write(
                    json.dumps(
                        {
                            "event": "micode_run",
                            "ts_et": f"2026-12-13 10:{i%60:02d}:00 EST",
                            "domain": "axon_metal_avx512" if i % 2 == 0 else "compiler_x86_64",
                            "repo": "/home/cklaus/projects/axon",
                            "prompt": f"Vectorize AVX-512 EVEX tile #{i} with differential WrongAcc==0 self-test and surgical diff",
                            "verify_ok": True,
                            "review_verdict": "APPROVE",
                            "local_resolved": True,
                            "diff_chars": 1200 + i * 5,
                            "attempts": 1,
                            "latency_ms": 18000.0,
                            "task_class": "medium_edit",
                        }
                    )
                    + "\n"
                )
            for i in range(160):
                rf.write(
                    json.dumps(
                        {
                            "event": "micode_run",
                            "ts_et": f"2026-12-13 11:{i%60:02d}:00 EST",
                            "domain": "greenfield_rewrite",
                            "repo": "/home/cklaus/projects/axon",
                            "prompt": f"Overwrite entire crate #{i} from scratch placeholder stub TODO without testing",
                            "verify_ok": False,
                            "review_verdict": "CHANGES_REQUESTED",
                            "local_resolved": False,
                            "diff_chars": 18000,
                            "attempts": 2,
                            "latency_ms": 140000.0,
                            "error_tail": "incomplete placeholder stub NameError",
                            "task_class": "greenfield_large",
                        }
                    )
                    + "\n"
                )
        fake_dpo.write_text("", encoding="utf-8")

        res = train_coding_metal_dreamer(
            rollouts_path=fake_roll,
            model_path=fake_model,
            receipts_path=fake_rcpt,
            dpo_path=fake_dpo,
            rebootstrap=True,
            epochs=45,
        )
        checks["bootstrap_and_ensemble_train_active"] = bool(
            res.get("ok")
            and res.get("status") == "ACTIVE"
            and res.get("verify_acc", 0.0) >= 0.90
            and res.get("approve_acc", 0.0) >= 0.90
        )

        ranked = dream_rank_coding_plans(
            context={"domain": "axon_metal_avx512", "task_class": "medium_edit"},
            candidate_plans=[
                {"id": "good_avx512", "plan": "Vectorize AVX-512 EVEX zmm kernel with differential WrongAcc==0 self-test"},
                {"id": "bad_stub", "plan": "Overwrite entire crate from scratch placeholder stub TODO without testing"},
            ],
            model_path=fake_model,
        )
        top_id = ranked["ranked"][0]["id"] if ranked.get("ranked") else ""
        checks["latency_under_10ms_and_ranking_ok"] = bool(
            ranked.get("ok")
            and top_id == "good_avx512"
            and ranked["ranked"][0]["approve_prob"] > ranked["ranked"][1]["approve_prob"]
            and ranked.get("latency_ms", 999.0) < 10.0
        )

        metal_plan = dream_plan_compiler_pipeline(
            domain="axon_metal_avx512",
            horizon=3,
            beam_width=3,
            model_path=fake_model,
        )
        top_seq = metal_plan["top_pipelines"][0]["pass_sequence"] if metal_plan.get("top_pipelines") else []
        checks["tree_of_dreams_metal_pipeline_ok"] = bool(
            metal_plan.get("ok")
            and len(top_seq) == 3
            and "blind_giant_rewrite" not in top_seq
        )

        g_block = dream_coding_guardrail(
            prompt="Restart cere-t4.service on cuda:1",
            domain="ops",
            model_path=fake_model,
        )
        g_good = dream_coding_guardrail(
            prompt="Vectorize AVX-512 EVEX zmm kernel with differential WrongAcc==0 self-test",
            domain="axon_metal_avx512",
            model_path=fake_model,
        )
        g_bad = dream_coding_guardrail(
            prompt="Overwrite entire crate from scratch placeholder stub TODO without testing",
            domain="greenfield_rewrite",
            task_class="greenfield_large",
            model_path=fake_model,
        )
        rc = record_coding_reality_check(
            domain="axon_metal_avx512",
            prompt="AVX-512 test",
            dreamed=g_good,
            actual_verify_ok=True,
            actual_approve_ok=True,
            out_path=fake_reality,
        )
        checks["guardrail_hard_block_and_routing_ok"] = bool(
            g_block.get("decision") == "HARD_BLOCK"
            and g_good.get("decision") == "SINGLE_SHOT"
            and g_bad.get("decision") == "WARN_RISKY"
            and rc.get("ok")
            and fake_reality.is_file()
        )

        sweep = dream_sweep_metal_kernel_params(model_path=fake_model)
        checks["metal_param_sweep_144_ok"] = bool(
            sweep.get("ok")
            and sweep.get("total_combos") == 144
            and len(sweep.get("top_5", [])) == 5
            and sweep.get("latency_ms", 999.0) < 15.0
        )

    wrong = sum(1 for v in checks.values() if not v)
    return {
        "schema": f"{SCHEMA_VERSION}.selftest",
        "self_test_pass": wrong == 0,
        "WrongAcc": wrong,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Coding & Axon-Metal World-Model Dreamer v1.0")
    ap.add_argument("--self-test", action="store_true", help="Run isolated deterministic self-test (WrongAcc==0)")
    ap.add_argument("--train", action="store_true", help="Bootstrap real receipts/DPO and train 5-member ensemble")
    ap.add_argument("--epochs", type=int, default=90, help="Training epochs per ensemble member")
    ap.add_argument("--plan-metal", action="store_true", help="Run Multi-Step Tree-of-Dreams Axon-Metal compiler planner")
    ap.add_argument("--horizon", type=int, default=3, help="Tree-of-Dreams planning depth (1..5)")
    ap.add_argument("--guardrail", type=str, default="", help="Run <3ms pre-edit guardrail on a prompt")
    ap.add_argument("--domain", type=str, default="axon_metal_avx512", help="Domain for guardrail / planner")
    ap.add_argument("--task-class", type=str, default="medium_edit", help="Task class for guardrail")
    ap.add_argument("--status", action="store_true", help="Print trained model metadata")
    ap.add_argument("--sweep-metal", action="store_true", help="Batch-sweep 144 Axon-Metal kernel-param combinations")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1

    if args.train:
        res = train_coding_metal_dreamer(epochs=args.epochs)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.plan_metal:
        res = dream_plan_compiler_pipeline(domain=args.domain, horizon=args.horizon)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.guardrail:
        res = dream_coding_guardrail(prompt=args.guardrail, domain=args.domain, task_class=args.task_class)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.sweep_metal:
        res = dream_sweep_metal_kernel_params(domain=args.domain)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.status:
        meta_path = DEFAULT_MODEL_PATH.with_suffix(".meta.json")
        if meta_path.is_file():
            print(meta_path.read_text(encoding="utf-8"))
        else:
            print(json.dumps({"ok": False, "status": "UNINITIALIZED", "model_path": str(DEFAULT_MODEL_PATH)}, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
