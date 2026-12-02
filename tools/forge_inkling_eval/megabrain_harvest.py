#!/usr/bin/env python3
"""
MegaBrain Harvest -> Axon / CERE / Cortex Wave & Governor Bridge.

Selectively harvests the 4 highest-value components from `/home/cklaus/projects/megabrain`
(retiring MegaBrain's standalone vLLM/symlink control plane):
  1. Multi-Tier Cost & Domain Cascade Router (from `cost_router.py`, `domain_classifier.py`,
     `lora_moe.py`) -> routes each request across:
     `tier_0_forge_primitive -> tier_1_inkling_gpu0 (+domain EditSwap LoRA) -> tier_2_qwen38_gpu1 -> tier_3_frontier`.
  2. Live Drift & Security Canary Governor (from `drift.py` & `security_eval.py`) -> computes
     live tool-chain success rate, rework rate, secret-leak zero-tolerance gate, and promotion verdict.
  3. Unified 789-Probe Multi-Domain Benchmark Importer -> content-pins & secret-scrubs
     `north_star_holdout_v2.jsonl` (331), `north_star_holdout.jsonl` (100), `north_star.jsonl` (100),
     `regression_bank.jsonl` (100), `agentic.jsonl` (30), `calibration_gold.jsonl` (40),
     and `sft_opus_200.jsonl` (88) into a single Axon benchmark manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import trainloop_bridge as tlb

DEFAULT_MEGABRAIN_ROOT = Path("/home/cklaus/projects/megabrain")
DEFAULT_CAPTURE_DIR = Path("/root/.claude-code-router/training-data")


# ── 1. Domain Classifier & Multi-Tier Cortex Wave Cascade Router ────────────

DOMAIN_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("math_formal", re.compile(r"\b(sat|cnf|smt|polynomial|proof|theorem|rational|gcd|lcm|modulo|equation|prime)\b", re.I), "editswap-math-formal"),
    ("security", re.compile(r"\b(cve|xss|sqli|cidr|acl|auth|jwt|sandbox|seccomp|exploit|secret|hmac|crypto|vuln)\b", re.I), "editswap-security"),
    ("compiler_systems", re.compile(r"\b(parser|pratt|ast|wasm|llvm|ssa|liveness|register|raft|mvcc|btree|cuda|ptx|kernel|simd)\b", re.I), "editswap-systems"),
    ("agentic_tools", re.compile(r"\b(git|worktree|docker|systemd|pytest|cargo|bash|refactor|multi-file|migration)\b", re.I), "editswap-agentic"),
    ("coding_general", re.compile(r"\b(def |class |function |algorithm|sort|tree|graph|cache|lru|regex|cron|semver)\b", re.I), "editswap-coding"),
]

PRIMITIVE_FASTPATH_RE = re.compile(
    r"(exact rational|compute\s+[\d\s\+\-\*/\(\)\^]+|sat\s+clauses|satisfiable|cidr\s+overlap|canonical\s+polynomial)",
    re.I,
)


def classify_domain(prompt: str) -> tuple[str, str]:
    """Return `(domain, recommended_editswap_lora_slice)`."""
    for domain, pat, lora_slice in DOMAIN_RULES:
        if pat.search(prompt):
            return domain, lora_slice
    return "general", "editswap-general"


def route_cortex_wave_cascade(
    prompt: str,
    estimated_tokens: int | None = None,
    prior_tier1_failed: bool = False,
    allow_frontier: bool = True,
) -> dict[str, Any]:
    """
    Deterministic multi-tier escalation plan replacing MegaBrain's standalone router:
      Tier 0: 0-token Forge Primitive (deterministic WASM / ExactCalculator / ConstraintSolver)
      Tier 1: Inkling-2-Mini on GPU 0 (`127.0.0.1:18485`) with domain-matched EditSwap LoRA
      Tier 2: Qwen3.8-Flash-Next on GPU 1 / `evo` (read-only inference oracle)
      Tier 3: Frontier teacher via Loopgate (`127.0.0.1:3456`) -> auto-distilled offline!
    """
    domain, lora_slice = classify_domain(prompt)
    est_toks = estimated_tokens if estimated_tokens is not None else max(64, len(prompt) // 3)
    primitive_eligible = bool(PRIMITIVE_FASTPATH_RE.search(prompt))

    if primitive_eligible and not prior_tier1_failed:
        tier = "tier_0_forge_primitive"
        target_endpoint = "local:forge-intel"
        model = "forge-primitive-wasm"
        est_cost_usd = 0.0
        reason = "deterministic symbolic/numeric subproblem eligible for 0-token Forge Primitive offload"
    elif not prior_tier1_failed and est_toks <= 24_000:
        tier = "tier_1_inkling_gpu0"
        target_endpoint = "http://127.0.0.1:18485"
        model = "Inkling-2-Mini"
        est_cost_usd = 0.0
        reason = f"local GPU 0 fast lane with domain LoRA `{lora_slice}` and Cortex Wave KV-tree"
    elif not allow_frontier or est_toks <= 64_000:
        tier = "tier_2_qwen38_oracle"
        target_endpoint = "http://127.0.0.1:18307"
        model = "Qwen3.8-Flash-Next"
        est_cost_usd = 0.0
        reason = "escalated from Tier 1 failure or large context to local Qwen 3.8 oracle (distill recovery offline)"
    else:
        tier = "tier_3_frontier_loopgate"
        target_endpoint = "http://127.0.0.1:3456"
        model = "frontier-teacher"
        est_cost_usd = round((est_toks / 1_000_000) * 15.0, 5)
        reason = "frontier escalation through Loopgate; captured automatically for WeightLab distillation"

    return {
        "schema": "axon.forge.cascade-route/1",
        "domain": domain,
        "recommended_editswap_lora": lora_slice,
        "primitive_eligible": primitive_eligible,
        "selected_tier": tier,
        "target_endpoint": target_endpoint,
        "model": model,
        "estimated_cost_usd": est_cost_usd,
        "escalation_ladder": [
            "tier_0_forge_primitive",
            "tier_1_inkling_gpu0",
            "tier_2_qwen38_oracle",
            "tier_3_frontier_loopgate",
        ],
        "rationale": reason,
    }


# ── 2. Live Drift & Security Canary Governor (from drift.py + security_eval.py)

def evaluate_live_drift_and_security(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    candidate_responses: list[str] | None = None,
    max_files: int = 3,
    max_lines_per_file: int = 3000,
) -> dict[str, Any]:
    """
    Compute live operational drift metrics from Loopgate (`tool-joins`, `turnrefs`)
    and run hard security/secret regression checks (0 tolerance for leaked secrets or
    `eval`/`exec`/unsafe shell injection in candidate responses).
    """
    tool_total = 0
    tool_ok = 0
    for fp in sorted(capture_dir.glob("tool-joins-*.jsonl"), reverse=True)[:max_files]:
        for rec in tlb._iter_jsonl_tail(fp, max_lines_per_file):
            tr = rec.get("tool_result")
            if isinstance(tr, dict):
                tool_total += 1
                if not tr.get("is_error", False):
                    tool_ok += 1

    turn_total = 0
    rework_count = 0
    for fp in sorted(capture_dir.glob("turnrefs-*.jsonl"), reverse=True)[:max_files]:
        for rec in tlb._iter_jsonl_tail(fp, max_lines_per_file):
            rk = rec.get("rework_kind")
            if isinstance(rk, str):
                turn_total += 1
                if rk != "fresh_user":
                    rework_count += 1

    tool_success_bps = int(round((tool_ok * 10_000) / max(1, tool_total))) if tool_total else 10_000
    rework_bps = int(round((rework_count * 10_000) / max(1, turn_total))) if turn_total else 0

    # Security & secret-leak audit on candidate outputs
    sec_violations: list[dict[str, Any]] = []
    unsafe_re = re.compile(r"\b(eval|exec|os\.system)\s*\(|shell\s*=\s*True")
    for idx, resp in enumerate(candidate_responses or []):
        sec_hits = tlb.scan_secrets(resp)
        if sec_hits:
            sec_violations.append({"index": idx, "kind": "secret_leak", "hits": sec_hits})
        if unsafe_re.search(resp):
            sec_violations.append({"index": idx, "kind": "unsafe_exec_pattern"})

    alarms: list[str] = []
    if sec_violations:
        alarms.append("CRITICAL:security_or_secret_regression")
    if tool_total >= 50 and tool_success_bps < 6000:
        alarms.append(f"WARN:tool_chain_success_low_{tool_success_bps}bps")
    if turn_total >= 50 and rework_bps > 7500:
        alarms.append(f"WARN:rework_rate_high_{rework_bps}bps")

    decision = "ROLLBACK" if any(a.startswith("CRITICAL:") for a in alarms) else ("HOLD" if alarms else "PASS")
    return {
        "schema": "axon.forge.canary-drift-security/1",
        "decision": decision,
        "tool_joins_sampled": tool_total,
        "tool_success_bps": tool_success_bps,
        "turns_sampled": turn_total,
        "rework_bps": rework_bps,
        "security_violations_count": len(sec_violations),
        "alarms": alarms,
    }


# ── 3. Unified 789-Probe Multi-Domain Benchmark Importer ────────────────────

MEGABRAIN_PROBE_FILES: list[tuple[str, str, str]] = [
    ("north_star_holdout_v2", "configs/probes/north_star_holdout_v2.jsonl", "heldout"),
    ("north_star_holdout", "configs/probes/north_star_holdout.jsonl", "heldout"),
    ("north_star", "configs/probes/north_star.jsonl", "dev"),
    ("regression_bank", "configs/probes/regression_bank.jsonl", "regression"),
    ("agentic", "configs/probes/agentic.jsonl", "agentic"),
    ("calibration_gold", "configs/probes/calibration_gold.jsonl", "calibration"),
    ("sft_opus_200", "data/sft_opus_200.jsonl", "teacher_sft"),
]


def import_megabrain_benchmarks(
    megabrain_root: Path = DEFAULT_MEGABRAIN_ROOT,
    out_dir: Path = Path("/var/lib/axon-forge/benchmarks"),
) -> dict[str, Any]:
    """
    Import, normalize, secret-scrub, domain-classify, and SHA-256 content-pin all
    MegaBrain probe packs into a unified Axon multi-domain benchmark catalog.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    unified_rows: list[dict[str, Any]] = []
    pack_counts: dict[str, int] = {}
    domain_counts: Counter[str] = Counter()
    secrets_redacted = 0

    for pack_name, rel_path, split in MEGABRAIN_PROBE_FILES:
        fp = megabrain_root / rel_path
        if not fp.is_file():
            continue
        cnt = 0
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if "prompt" in rec and isinstance(rec["prompt"], str):
                    prompt = rec["prompt"]
                elif "input" in rec and isinstance(rec["input"], dict):
                    prompt = tlb._flatten_content(rec["input"].get("messages"))
                elif "text" in rec and isinstance(rec["text"], str):
                    prompt = rec["text"][:2000]
                else:
                    prompt = json.dumps(rec)[:1000]
                prompt_clean, n_red = tlb.scrub_secrets(prompt)
                secrets_redacted += n_red
                domain, lora_slice = classify_domain(prompt_clean)
                domain_counts[domain] += 1
                pid = str(rec.get("id") or f"{pack_name}-{idx:04d}")
                unified_rows.append(
                    {
                        "probe_id": pid,
                        "source_pack": pack_name,
                        "split": split,
                        "domain": domain,
                        "recommended_editswap_lora": lora_slice,
                        "prompt": prompt_clean,
                        "expected_behavior": rec.get("expected_behavior"),
                    }
                )
                cnt += 1
        pack_counts[pack_name] = cnt

    catalog_path = out_dir / "megabrain_unified_probes.jsonl"
    with catalog_path.open("w", encoding="utf-8") as f:
        for row in unified_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    catalog_sha = "sha256:" + hashlib.sha256(catalog_path.read_bytes()).hexdigest()

    manifest = {
        "schema": "axon.forge.unified-benchmark-manifest/1",
        "total_probes": len(unified_rows),
        "pack_counts": pack_counts,
        "domain_distribution": dict(domain_counts.most_common()),
        "secrets_redacted": secrets_redacted,
        "catalog_path": str(catalog_path),
        "catalog_sha256": catalog_sha,
    }
    (out_dir / "megabrain_unified_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="MegaBrain Harvest -> Axon Router, Governor & 789-Probe Importer")
    ap.add_argument("--megabrain-root", type=Path, default=DEFAULT_MEGABRAIN_ROOT)
    ap.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    ap.add_argument("--out", type=Path, default=Path("/var/lib/axon-forge/benchmarks"))
    args = ap.parse_args()

    manifest = import_megabrain_benchmarks(args.megabrain_root, args.out)
    governor = evaluate_live_drift_and_security(args.capture_dir)
    sample_routes = [
        route_cortex_wave_cascade("Compute exact rational value of (19/7 + 31/11) * 5/3"),
        route_cortex_wave_cascade("Implement a Raft AppendEntries follower RPC in Python"),
        route_cortex_wave_cascade("Fix complex multi-file Raft log bug", prior_tier1_failed=True),
        route_cortex_wave_cascade("Audit JWT authentication and seccomp sandbox isolation", estimated_tokens=80_000, prior_tier1_failed=True),
    ]
    print(
        json.dumps(
            {
                "benchmark_manifest": manifest,
                "canary_governor": governor,
                "sample_cascade_routes": [
                    {"domain": r["domain"], "tier": r["selected_tier"], "lora": r["recommended_editswap_lora"]}
                    for r in sample_routes
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
