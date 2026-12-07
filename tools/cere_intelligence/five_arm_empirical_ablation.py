#!/usr/bin/env python3
"""Controlled 5-Arm Head-to-Head Empirical Ablation Harness on CERE-Gold-100.

Evaluates 5 controlled arms on the EXACT same compiler/subprocess-graded
`CERE-Gold-100` task subset (`--subset N`, `--mode live|offline`):

  - Arm 0 (`arm0_base_inkling`): Base `Inkling-2-Mini` on dev `:18309` with EditSwap OFF
    (`POST /v1/cere/edits/reset`, strictly blocking `:18307` prod GPU 1!)
  - Arm 1 (`arm1_library_a_mcp_tools`): `Inkling-2-Mini` + Library A (`CERE-MATH` /
    verifier-feedback retry using real compiler/oracle error feedback!)
  - Arm 2 (`arm2_l4_editswap_lora`): `Inkling-2-Mini` with real GPU-0 EditSwap
    `forge-rsi-active` toggled ON via `POST /v1/cere/edits/forge-rsi-active/on?expected_sha256={mounted_sha}`
    (ALWAYS restored OFF + reset inside `finally:`!)
  - Arm 3 (`arm3_l5_steering_and_conciseness`): `Inkling-2-Mini` + L5 orthogonal
    conciseness/security steering & structured reasoning budget
  - Arm 4 (`arm4_l6_moe_donor_augmented`): `Inkling-2-Mini` + L6 MoE/donor
    failure-guided hints (read-only from NAS harvest / active mining queue)

Statistics & Automatic RSI Pruning:
  For every arm vs Arm 0 baseline, computes:
    - Exact real `pass@1`, `pass_count / total`, mean wall latency (ms), total `gpu_seconds`
    - `delta_pass_at_1`, `delta_pass_at_1_per_gpu_hr`
    - Exact two-sided McNemar's paired test p-value (`math.comb` exact binomial)
    - Automatic RSI Pruning Verdict:
        * `KEEP_WINNER`: `delta_pass_at_1 > 0` AND `delta_pass_at_1_per_gpu_hr >= +0.01`
          (`+1%/GPU-hr`) AND non-regressive
        * `KILL_UNDERPERFORMER`: `delta_pass_at_1 <= 0` OR
          `delta_pass_at_1_per_gpu_hr < +0.01` OR regressive

Artifacts emitted to `--out-dir` (strictly Eastern Time, ZERO `UTC` strings!):
  - `cere_gold_100_manifest.json`
  - `five_arm_ablation_results.json`
  - `FIVE_ARM_ABLATION_REPORT.md`
  - `sha256_manifest.json`
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import datetime as dt
import hashlib
import hmac
import http.client
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence.cere_gold_100 import (
    ET_TZ,
    GOLD_100_TRACKS,
    MAX_SUBPROCESS_TIMEOUT_SEC,
    GoldGradeResult,
    GoldTask,
    build_cere_gold_100,
    build_gold_100_manifest,
    compute_gold_100_seal_digest,
    extract_code_from_response,
    find_rustc_binary,
    format_et,
    grade_gold_task,
    select_stratified_subset,
)
from tools.cere_intelligence.arm8_blindspot_probers import build_turn2_domain_diagnostic_bundle
from tools.cere_intelligence.cere_math_mcp_server import (
    CereMathMCPServer,
    DEFAULT_SYNTHESIZED_TOOLS_MANIFEST,
    load_synthesized_tools_manifest,
)
from tools.cere_intelligence.holdout_b_and_pareto import (
    build_cere_gold_100_holdout_b,
    build_holdout_b_manifest,
    compute_holdout_b_seal_digest,
)
from tools.cere_intelligence.multiturn_rlvr_prv_engine import (
    PolyglotRewardHackDetectorV2,
    ProcessRewardVerifier,
)

BENCHMARK_GOLD_100 = "gold-100"
BENCHMARK_HOLDOUT_B = "holdout-b"
SUPPORTED_BENCHMARKS: tuple[str, ...] = (BENCHMARK_GOLD_100, BENCHMARK_HOLDOUT_B)
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261206
DEFAULT_BH_FDR_ALPHA = 0.05
REGRESSION_ROOT_CAUSES: tuple[str, ...] = (
    "syntax",
    "timeout",
    "edge_case",
    "security_truncation",
    "tool_misuse",
)

SCHEMA_FIVE_ARM_ABLATION = "cere.intelligence.five_arm_empirical_ablation/v1"
SCHEMA_SHA256_MANIFEST = "cere.intelligence.sha256_manifest/v1"
SCHEMA_KEEP_WINNER_PROMOTION_RECEIPT = "cere.intelligence.keep_winner_promotion_receipt/v1"
SCHEMA_ARM0_REPLAY_CACHE_ENTRY = "cere.intelligence.arm0_replay_cache_entry/v1"

DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_DEV_MODEL_ID = "Inkling-2-Mini"
DEFAULT_EDIT_NAME = "forge-rsi-active"
DEFAULT_NAS_HARVEST_DIR = Path("/mnt/nas/Models/hf-research")
DEFAULT_READY_JSON_PATH = Path("/opt/cere-inkling-dev/ready.json")
MIN_DELTA_PASS_PER_GPU_HR = 0.01  # +1% pass@1 per GPU-hr pruning threshold
PROMOTION_MAX_REFUSAL_LEAKAGE = 1e-6
PROMOTION_MAX_MCNEMAR_P = 0.05
PROMOTION_MIN_NET_GAIN = 0.04
DEFAULT_PROMOTION_SIGNING_KEY = "cere-keep-winner-promotion-gate-v1"

ARM5_ID = "arm5_domain_gated_concise_plus_verifier"
ARM6_ID = "arm6_arm5_plus_synthesized_tools"
ARM7_ID = "arm7_lora_plus_strict_reactive_tools"
ARM8_ID = "arm8_prv_bon_strict_reactive_tools"
SECURITY_UNCONSTRAINED_TRACK = "security_and_parser_hardening"
SYNTHESIZED_TOOL_TARGET_TRACKS: frozenset[str] = frozenset(
    {
        "formal_invariants_and_smt_logic",
        "concurrency_and_systems_protocols",
        "rust_ownership_and_overflow_safety",
    }
)
# Arm 6 v3 & Arm 7 — Strict Reactive Turn-2-Only Augmentation:
# Turn 1 is 100% clean across ALL 5 tracks (ZERO Turn-1 tool injection, ZERO Turn-1 conciseness).
# Keystone #1 synthesized MCP tool specs & deterministic oracles fire ONLY on Turn 2+ after a real
# compiler/subprocess Turn-1 failure, guaranteeing 0 regressions whenever Turn 1 passes.
DEFAULT_ARM6_MAX_TURNS = 2
ARM6_TURN1_BLIND_SPOT_TRACKS: frozenset[str] = frozenset()
ARM6_TURN1_CLEAN_TRACKS: tuple[str, ...] = tuple(GOLD_100_TRACKS)
STRICT_REACTIVE_TOOL_ARMS: frozenset[str] = frozenset({ARM6_ID, ARM7_ID, ARM8_ID})
EDITSWAP_LORA_ARMS: frozenset[str] = frozenset({"arm2_l4_editswap_lora", ARM7_ID})
VERIFIER_RETRY_ARMS: frozenset[str] = frozenset(
    {
        "arm1_library_a_mcp_tools",
        ARM5_ID,
        ARM6_ID,
        ARM7_ID,
        ARM8_ID,
    }
)

# Arm 8 (Wave 21) — PRV-Guided Best-of-N Strict Reactive Tools:
# Turn 1 is 100% identical to clean `arm0_base_inkling` (temperature 0.0, ZERO tool/conciseness
# injection). ONLY on a real compiler/subprocess Turn-1 failure does Turn 2 fire with a
# multi-candidate, angle-diverse reactive Best-of-N over the concrete Turn-2 domain diagnostic
# bundle (Keystone #1 synthesized tool counterexamples + live blind-spot prober witnesses).
# The FIRST clean-passing Turn-2 candidate short-circuits (early-stop-on-first-pass). If none
# passes, Turn 3 selects the highest-PRV (ProcessRewardVerifier) partial candidate and repairs it
# at a low fixed temperature. Every candidate passes a reward-hack veto before it can score.
DEFAULT_ARM8_BON_N = 3
MIN_ARM8_BON_N = 1
MAX_ARM8_BON_N = 5
ARM8_BON_TEMPERATURES: tuple[float, ...] = (0.0, 0.25, 0.45, 0.60, 0.75)
ARM8_TURN3_TEMPERATURE = 0.15
# Turn-2 BoN / Turn-3 PRV output budget. Turn 1 NEVER uses this: it stays byte-identical to
# arm0_base_inkling (base_max_tokens). Reasoning models spend thinking tokens before the code
# block, so the retry turns need headroom or the fenced code gets truncated mid-function.
DEFAULT_ARM8_RETRY_MAX_TOKENS = 3072
MIN_ARM8_RETRY_MAX_TOKENS = 1536
MAX_ARM8_RETRY_MAX_TOKENS = 4096
# Compact Turn-2/3 prompt discipline (token efficiency): bounded injected sections.
ARM8_SYNTH_SECTION_MAX_CHARS = 900
ARM8_DIAG_SECTION_MAX_CHARS = 700
ARM8_C1_TURN1_CODE_MAX_CHARS = 1200
ARM8_BREVITY_INSTRUCTION = (
    "Keep reasoning brief and emit one complete ```python or ```rust fenced code block."
)
ARM8_BON_ANGLES: tuple[tuple[str, str], ...] = (
    (
        "c1_compiler_tool_surgical",
        "C1 Compiler + Tool Surgical Fix: patch the exact failing site using the real traceback, "
        "Keystone #1 synthesized tool counterexample, and live blind-spot prober witnesses.",
    ),
    (
        "c2_formal_invariant",
        "C2 Step-by-Step Formal Invariant Fix: establish loop, boundary, type, and protocol "
        "invariants against the domain checklist before emitting invariant-preserving code.",
    ),
    (
        "c3_clean_alternative_rewrite",
        "C3 Clean Alternative Algorithm Rewrite: replace the buggy structure with a clean canonical "
        "algorithm avoiding every diagnosed failure witness.",
    ),
    (
        "c4_defensive_edge_guards",
        "C4 Defensive Edge-Guard Rewrite: guard all boundary, null, overflow, security, and "
        "concurrency edge cases upfront.",
    ),
    (
        "c5_minimal_canonical",
        "C5 Minimal Canonical Rewrite: emit the simplest textbook implementation matching the exact "
        "signature and return contract.",
    ),
)

BASE_FIVE_ARMS: tuple[str, ...] = (
    "arm0_base_inkling",
    "arm1_library_a_mcp_tools",
    "arm2_l4_editswap_lora",
    "arm3_l5_steering_and_conciseness",
    "arm4_l6_moe_donor_augmented",
)

ARM_ORDER: tuple[str, ...] = (
    *BASE_FIVE_ARMS,
    ARM5_ID,
    ARM6_ID,
)
ALL_ARMS: tuple[str, ...] = (*ARM_ORDER, ARM7_ID)
SUPPORTED_ARMS: tuple[str, ...] = (*ALL_ARMS, ARM8_ID)

ARM_LABELS: dict[str, str] = {
    "arm0_base_inkling": "Arm 0: Base Inkling-2-Mini (EditSwap OFF)",
    "arm1_library_a_mcp_tools": "Arm 1: Library A CERE-MATH Verifier-Feedback Retry",
    "arm2_l4_editswap_lora": "Arm 2: L4 GPU-0 EditSwap LoRA (forge-rsi-active ON)",
    "arm3_l5_steering_and_conciseness": "Arm 3: L5 Orthogonal Conciseness & Security Steering",
    "arm4_l6_moe_donor_augmented": "Arm 4: L6 MoE/Donor Failure-Guided Hints",
    ARM5_ID: "Arm 5: RSI Hybrid Domain-Gated Conciseness + Verifier-Feedback Retry",
    ARM6_ID: "Arm 6: Strict Reactive Turn-2-Only Keystone #1 Verified Synthesized MCP Tools",
    ARM7_ID: "Arm 7: L4 EditSwap LoRA + Strict Reactive Turn-2-Only Synthesized MCP Tools",
    ARM8_ID: "Arm 8: PRV-Guided Reactive Best-of-N + Strict Reactive Turn-2-Only Synthesized MCP Tools",
}

FORBIDDEN_PORT_RE = re.compile(r":18307(?:/|\b)")
# Prod GPU 1 is also reachable by hostname; block it fail-closed regardless of port or case.
FORBIDDEN_HOST_RE = re.compile(r"(?<![a-z0-9])(?:prod-)?cere-t4(?![a-z0-9])", re.IGNORECASE)
FORBIDDEN_WRITE_PREFIXES: tuple[str, ...] = (
    "/mnt/nas/Models",
    "/home/cklaus/projects/axon",
    "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",
)

BASE_SYSTEM_PROMPT = (
    "You are Inkling-2-Mini solving a compiler-graded coding benchmark. "
    "Return ONLY valid, self-contained code inside a single fenced code block "
    "matching the requested target language, with no extra commentary."
)

L5_STEERING_SYSTEM_PROMPT = (
    "You are Inkling-2-Mini with L5 orthogonal conciseness & security-boundary steering active. "
    "Use a strict concise reasoning budget (avoid circular self-doubt), guard every boundary, "
    "overflow, traversal, injection, and empty-input edge case, and return ONLY clean, minimal, "
    "self-contained code inside a single fenced code block."
)

L5_DOMAIN_GATED_CONCISE_SYSTEM_PROMPT = (
    "You are Inkling-2-Mini with L5 orthogonal conciseness steering active "
    "(domain-gated for non-security tracks). "
    "Use a strict concise reasoning budget (avoid circular self-doubt), verify boundary, "
    "overflow, concurrency, and formal invariant edge cases cleanly, and return ONLY clean, "
    "minimal, self-contained code inside a single fenced code block."
)


def arm5_uses_conciseness_for_track(track: str) -> bool:
    """Return True iff Arm 5 enables L5 conciseness steering for ``track``.

    Strictly disables conciseness on ``security_and_parser_hardening`` to preserve
    full unconstrained security reasoning and prevent security regressions.
    """
    return str(track).strip() != SECURITY_UNCONSTRAINED_TRACK


def arm6_uses_turn1_tool_guidance_for_track(track: str) -> bool:
    """Return True iff Arm 6 injects Keystone #1 MCP tool guidance on Turn 1 for ``track``.

    Arm 6 v3 enforces Strict Reactive Turn-2-Only Augmentation: Turn 1 is 100% identical to
    clean ``arm0_base_inkling`` across ALL 5 tracks (always returns ``False``), guaranteeing
    zero Turn-1 regressions (``n10 = 0``). Synthesized tool specs + deterministic oracles
    fire ONLY on Turn 2+ after a real compiler/subprocess Turn-1 failure.
    """
    return str(track).strip() in ARM6_TURN1_BLIND_SPOT_TRACKS


SYNTHESIZED_TOOL_ORACLE_PROBES: dict[str, dict[str, Any]] = {
    "cere_synth_formal_interval_bounds": {
        "intervals": {"x": [-2, 3], "y": [1, 4]},
        "operations": [{"op": "mul", "lhs": "x", "rhs": "y", "out": "p"}],
        "invariant": {"var": "p", "op": ">=", "value": -8},
    },
    "cere_synth_concurrency_wait_for_deadlock": {
        "wait_edges": [["t1", "t2"], ["t2", "t3"], ["t3", "t1"]],
    },
    "cere_synth_monotonic_lock_order_checker": {
        "lock_rank": {"L1": 1, "L2": 2},
        "traces": [
            {
                "thread": "t1",
                "events": [
                    ["acquire", "L2"],
                    ["acquire", "L1"],
                    ["release", "L1"],
                    ["release", "L2"],
                ],
            }
        ],
    },
    "cere_synth_overflow_checked_arithmetic_bounds": {
        "bit_width": 8,
        "signed": True,
        "inputs": {"a": [100, 127], "b": [1, 10]},
        "operations": [{"op": "add", "lhs": "a", "rhs": "b", "out": "s"}],
    },
}

SYNTHESIZED_TOOL_HELPER_GUIDANCE: dict[str, str] = {
    "cere_synth_formal_interval_bounds": (
        "Sound closed-interval arithmetic: evaluate all 4 endpoint corners on mul/div, "
        "flag division-by-zero whenever 0 lies in the divisor interval, and iterate constraints to full fixpoint."
    ),
    "cere_synth_concurrency_wait_for_deadlock": (
        "Wait-for graph deadlock analysis: build directed waiter->holder edges from both explicit edges and "
        "held/requested lock ownership, detect arbitrary-length elementary cycles (not only 2-cycles), "
        "and emit a valid topological order when acyclic."
    ),
    "cere_synth_monotonic_lock_order_checker": (
        "Monotonic lock hierarchy verification: enforce strictly ascending lock rank acquisition, detect "
        "cross-thread lock-order graph cycles, double acquisitions, and unmatched releases."
    ),
    "cere_synth_overflow_checked_arithmetic_bounds": (
        "Exact fixed-width integer arithmetic bounds: enforce exact two's-complement/unsigned min..max ranges "
        "via checked_*/saturating_* or widened intermediates (i128/u128), guarding shift width and div-by-zero."
    ),
}

SYNTHESIZED_TRACK_FALLBACK_GUIDANCE: dict[str, tuple[str, ...]] = {
    "formal_invariants_and_smt_logic": ("cere_synth_formal_interval_bounds",),
    "concurrency_and_systems_protocols": (
        "cere_synth_concurrency_wait_for_deadlock",
        "cere_synth_monotonic_lock_order_checker",
    ),
    "rust_ownership_and_overflow_safety": ("cere_synth_overflow_checked_arithmetic_bounds",),
}


def load_synthesized_tools_context(
    nas_dir: Path | None,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load Keystone #1 verified synthesized MCP tools for Arm 6 (`arm6_arm5_plus_synthesized_tools`)."""
    resolved: Path | None = None
    if manifest_path is not None:
        cand = Path(manifest_path).expanduser()
        if cand.is_file():
            resolved = cand
    elif nas_dir is not None:
        cand = Path(nas_dir) / "autonomous_capability_synthesis" / "synthesized_mcp_tools.json"
        if cand.is_file():
            resolved = cand
        elif Path(nas_dir) == DEFAULT_NAS_HARVEST_DIR and DEFAULT_SYNTHESIZED_TOOLS_MANIFEST.is_file():
            resolved = DEFAULT_SYNTHESIZED_TOOLS_MANIFEST

    tool_defs, tool_registry = load_synthesized_tools_manifest(resolved)
    tools_by_domain: dict[str, list[dict[str, Any]]] = {}
    for name, rec in tool_registry.items():
        dom = str(rec.get("domain") or "").strip()
        if dom:
            tools_by_domain.setdefault(dom, []).append(rec)

    mcp_server: CereMathMCPServer | None = None
    if resolved is not None and tool_defs:
        mcp_server = CereMathMCPServer(synthesized_tools_manifest=resolved)

    return {
        "loaded": bool(tool_defs),
        "manifest_path": str(resolved) if resolved is not None else None,
        "tool_count": len(tool_defs),
        "tool_names": [t["name"] for t in tool_defs],
        "domains": sorted(tools_by_domain.keys()),
        "tools_by_domain": tools_by_domain,
        "tool_registry": dict(tool_registry),
        "_mcp_server": mcp_server,
    }


def _default_probe_args_for_synthesized_tool(tool_rec: dict[str, Any]) -> dict[str, Any] | None:
    name = str(tool_rec.get("name") or "")
    if name in SYNTHESIZED_TOOL_ORACLE_PROBES:
        return dict(SYNTHESIZED_TOOL_ORACLE_PROBES[name])
    schema = tool_rec.get("inputSchema") or {}
    required = schema.get("required") or []
    if not required:
        return {}
    return None


def invoke_synthesized_tools_for_task(
    task: GoldTask,
    synth_ctx: dict[str, Any] | None,
    *,
    failing_code: str = "",
    error_summary: str = "",
    max_tools: int | None = None,
    use_precision_selector: bool = False,
) -> dict[str, Any]:
    """Match & execute Keystone #1 synthesized MCP tools for ``task`` in hardened sandbox.

    Wave 14 upgrade: extracts structured arguments from the failing Turn-1 code/traceback
    across the full 24-cluster catalog, executes the real synthesized tool in the hardened
    sandbox, and injects the concrete JSON counterexample payload into the Turn-2 repair prompt.
    """
    ctx = synth_ctx or {}
    tools_by_domain = ctx.get("tools_by_domain") or {}
    tool_registry: dict[str, dict[str, Any]] = dict(ctx.get("tool_registry") or {})
    matched_records: list[dict[str, Any]] = list(tools_by_domain.get(task.track) or [])
    matched_by_name: dict[str, dict[str, Any]] = {
        str(r["name"]): r for r in matched_records if isinstance(r, dict) and r.get("name")
    }
    mcp_server: CereMathMCPServer | None = ctx.get("_mcp_server")

    blocks: list[str] = []
    matched_names: list[str] = []
    invoked = 0
    hits = 0
    live_counterexamples: list[dict[str, Any]] = []

    # Wave 2 (#1114) & Wave 14: live argument extraction from failing Turn-1 snippet/traceback
    extracted_args_by_tool: dict[str, dict[str, Any]] = {}
    extracted_meta_by_tool: dict[str, dict[str, Any]] = {}
    if failing_code or error_summary or task.prompt:
        try:
            from tools.cere_intelligence import autonomous_capability_synthesizer as _acs

            extractor = getattr(_acs, "extract_tool_arguments_from_failure", None)
            if callable(extractor):
                for item in extractor(
                    task.prompt,
                    failing_code=failing_code,
                    error_summary=error_summary,
                    track=task.track,
                ):
                    t_name = str(item.get("tool_name") or "")
                    t_args = item.get("arguments")
                    if t_name and isinstance(t_args, dict) and t_name not in extracted_args_by_tool:
                        extracted_args_by_tool[t_name] = t_args
                        extracted_meta_by_tool[t_name] = {
                            "extraction_source": str(item.get("extraction_source") or "structured_heuristic"),
                            "confidence": float(item.get("confidence", 0.7)),
                            "cluster_id": str(item.get("cluster_id") or ""),
                        }
                        # Also pull in exact matched tools from registry even if outside default domain list
                        if t_name not in matched_by_name and t_name in tool_registry:
                            rec_extra = tool_registry[t_name]
                            matched_by_name[t_name] = rec_extra
                            matched_records.insert(0, rec_extra)
        except Exception:
            extracted_args_by_tool = {}
            extracted_meta_by_tool = {}

    # Prioritize tools that had explicit extracted arguments from the failing Turn-1 snippet
    ordered_records = sorted(
        matched_records,
        key=lambda r: (
            0 if str(r.get("name")) in extracted_args_by_tool else 1,
            -float((extracted_meta_by_tool.get(str(r.get("name"))) or {}).get("confidence", 0.0)),
        ),
    )

    # Arm 8 compact discipline: optionally cap the tool set (precision selector first).
    if max_tools is not None and int(max_tools) > 0:
        tool_cap = int(max_tools)
        selected_records: list[dict[str, Any]] = []
        if use_precision_selector and matched_records:
            try:
                from tools.cere_intelligence.ast_turn2_extractor import select_top_precision_tools

                selected_records = [
                    r
                    for r in select_top_precision_tools(
                        task.track,
                        failing_code,
                        error_summary,
                        list(matched_records),
                        max_tools=tool_cap,
                    )
                    if isinstance(r, dict) and r.get("name")
                ]
            except Exception:
                selected_records = []
        ordered_records = selected_records[:tool_cap] if selected_records else ordered_records[:tool_cap]

    seen_tool_names: set[str] = set()
    for rec in ordered_records:
        tool_name = str(rec["name"])
        if tool_name in seen_tool_names:
            continue
        seen_tool_names.add(tool_name)
        matched_names.append(tool_name)
        schema = rec.get("inputSchema") or {}
        req_fields = schema.get("required") or []
        prop_names = sorted((schema.get("properties") or {}).keys())
        guidance = SYNTHESIZED_TOOL_HELPER_GUIDANCE.get(tool_name, "")

        oracle_summary = ""
        from_failure = tool_name in extracted_args_by_tool
        probe_args = extracted_args_by_tool.get(tool_name) or _default_probe_args_for_synthesized_tool(rec)
        if mcp_server is not None and probe_args is not None:
            invoked += 1
            try:
                call_out = mcp_server.call_tool(tool_name, probe_args)
                if call_out.get("ok"):
                    hits += 1
                    res_obj = call_out.get("result")
                    res_json = json.dumps(res_obj, ensure_ascii=False, sort_keys=True)
                    oracle_summary = f"\n  Verified tool-oracle check ({tool_name}): {res_json[:320]}"
                    if from_failure or failing_code or error_summary:
                        meta = extracted_meta_by_tool.get(tool_name) or {}
                        live_counterexamples.append(
                            {
                                "tool_name": tool_name,
                                "cluster_id": meta.get("cluster_id") or str(rec.get("cluster_id") or ""),
                                "extraction_source": meta.get("extraction_source") or "domain_probe",
                                "arguments": probe_args,
                                "result": res_obj,
                                "sandbox": "cere_math_mcp_isolated_python3_I",
                            }
                        )
            except Exception:
                oracle_summary = ""

        block = (
            f"- Tool `{tool_name}` (entry_fn=`{rec.get('entry_fn')}`, domain=`{rec.get('domain')}`): "
            f"{rec.get('description')}\n"
            f"  Interface params={prop_names} required={req_fields}"
        )
        if guidance:
            block += f"\n  Verified helper guidance: {guidance}"
        if oracle_summary:
            block += oracle_summary
        blocks.append(block)

    if not blocks and task.track in SYNTHESIZED_TOOL_TARGET_TRACKS:
        for fallback_name in SYNTHESIZED_TRACK_FALLBACK_GUIDANCE.get(task.track, ()):
            guidance = SYNTHESIZED_TOOL_HELPER_GUIDANCE.get(fallback_name, "")
            if guidance:
                matched_names.append(fallback_name)
                blocks.append(
                    f"- Keystone #1 Verified Domain Spec (`{fallback_name}`): {guidance}"
                )

    prompt_section = ""
    if blocks:
        prompt_section = (
            "Keystone #1 Verified Synthesized MCP Tool Specifications & Oracle Guidance:\n"
            + "\n".join(blocks)
        )
    if live_counterexamples:
        cex_json = json.dumps(live_counterexamples[:3], indent=2, sort_keys=True, ensure_ascii=False)
        cex_block = (
            "Concrete Keystone #1 Sandbox Counterexample (JSON):\n"
            f"```json\n{cex_json}\n```"
        )
        prompt_section = f"{prompt_section}\n\n{cex_block}" if prompt_section else cex_block

    return {
        "matched_tools": matched_names,
        "invoked": invoked,
        "hits": hits,
        "prompt_section": prompt_section,
        "live_counterexamples": live_counterexamples,
    }


def resolve_arm_prompt_config(
    arm_id: str,
    task: GoldTask,
    *,
    l5_ctx: dict[str, Any],
    l6_ctx: dict[str, Any],
    synth_ctx: dict[str, Any] | None = None,
    base_max_tokens: int = 1536,
) -> dict[str, Any]:
    """Resolve system prompt, user prompt, token budget, conciseness flag, retry, and synth tool context."""
    sys_prompt = BASE_SYSTEM_PROMPT
    user_prompt = f"Target language: {task.language}\n\n{task.prompt}"
    max_toks = int(base_max_tokens)
    conciseness_applied = False
    turn1_clean = False
    verifier_retry = arm_id in VERIFIER_RETRY_ARMS
    synth_matched: list[str] = []
    synth_invoked = 0
    synth_hits = 0
    synth_section = ""

    if arm_id == "arm3_l5_steering_and_conciseness":
        sys_prompt = L5_STEERING_SYSTEM_PROMPT
        max_toks = int(l5_ctx.get("max_tokens_budget", 1024))
        conciseness_applied = True
    elif arm_id == "arm4_l6_moe_donor_augmented":
        hint = (l6_ctx.get("hints_by_track") or {}).get(task.track, "")
        user_prompt = (
            f"Target language: {task.language}\n"
            f"Domain guidance ({l6_ctx.get('top_antipattern', 'edge_guards')}): {hint}\n\n"
            f"{task.prompt}"
        )
    elif arm_id == ARM5_ID:
        if arm5_uses_conciseness_for_track(task.track):
            sys_prompt = L5_DOMAIN_GATED_CONCISE_SYSTEM_PROMPT
            max_toks = int(l5_ctx.get("max_tokens_budget", 1024))
            conciseness_applied = True
        else:
            # Strictly unconstrained security reasoning on security_and_parser_hardening
            sys_prompt = BASE_SYSTEM_PROMPT
            max_toks = int(base_max_tokens)
            conciseness_applied = False
    elif arm_id in STRICT_REACTIVE_TOOL_ARMS:
        # Arm 6 v3 & Arm 7 — Strict Reactive Turn-2-Only Augmentation:
        # 1. Turn 1 is 100% clean across ALL 5 tracks:
        #    BASE_SYSTEM_PROMPT, exact base user_prompt, same max_tokens, conciseness_applied=False,
        #    ZERO Turn-1 synthesized tool injection (guarantees 0 regressions whenever Turn 1 passes).
        #    For Arm 7, EditSwap LoRA is additionally activated on dev :18309 (NEVER :18307).
        # 2. ONLY if Turn 1 FAILS real compiler/subprocess grading does Turn 2+ fire with:
        #    - the exact real compiler/test traceback from Turn 1, AND
        #    - the matching Keystone #1 synthesized MCP tool formal interface spec + oracle output.
        sys_prompt = BASE_SYSTEM_PROMPT
        max_toks = int(base_max_tokens)
        conciseness_applied = False
        turn1_clean = True

    return {
        "system_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "max_tokens": max_toks,
        "conciseness_applied": conciseness_applied,
        "turn1_clean": turn1_clean,
        "strict_reactive_turn1_clean": arm_id in STRICT_REACTIVE_TOOL_ARMS,
        "editswap_lora_enabled": arm_id in EDITSWAP_LORA_ARMS,
        "verifier_retry": verifier_retry,
        "synthesized_tools_matched": synth_matched,
        "synthesized_tools_invoked": synth_invoked,
        "synthesized_tool_hits": synth_hits,
        "synthesized_prompt_section": synth_section,
    }

L6_TRACK_FAILURE_HINTS: dict[str, str] = {
    "python_algorithms_and_edge_guards": (
        "Prior failure anti-patterns (L6 donor bank): check empty/single-element inputs, "
        "non-mutation of caller collections, exact boundary tie-breaking, trunc-toward-zero "
        "negative integer division, and explicit ValueError on invalid bounds."
    ),
    "rust_ownership_and_overflow_safety": (
        "Prior failure anti-patterns (L6 donor bank): ALWAYS use checked_add/checked_mul/saturating_* "
        "or widened u128/i64 intermediates, NEVER slice UTF-8 strings by raw byte offset without "
        "char_indices(), and validate lo <= hi <= len via slice::get."
    ),
    "formal_invariants_and_smt_logic": (
        "Prior failure anti-patterns (L6 donor bank): iterate to full fixpoint (never single-pass), "
        "enforce global (min, max) tree bounds instead of local child checks, handle negative "
        "coefficients and non-coprime moduli cleanly, and preserve domain separation."
    ),
    "security_and_parser_hardening": (
        "Prior failure anti-patterns (L6 donor bank): guard sibling-prefix path traversal with "
        "trailing '/', reject NUL/CRLF/CTLs, use hmac.compare_digest, reject alg=none even if "
        "listed, ignore brackets inside JSON string literals, and avoid exponential glob recursion."
    ),
    "concurrency_and_systems_protocols": (
        "Prior failure anti-patterns (L6 donor bank): detect general multi-lock cycles (not just "
        "2-cycles), purge expired TTL entries before LRU eviction, shift log_sum_exp/softmax by "
        "max(xs), use Welford/Neumaier for numerical stability, and enforce Raft (lastTerm, lastIndex) order."
    ),
}


class AblationSafetyError(RuntimeError):
    """Raised when an ablation target or write path violates hard safety boundaries."""


def validate_ablation_safety(
    *,
    urls: Sequence[str] = (),
    write_paths: Sequence[Path | str] = (),
) -> None:
    """Hard-block prod GPU 1 (`:18307`) and forbidden host/NAS write paths."""
    for u in urls:
        text = str(u or "").strip()
        if not text:
            continue
        if FORBIDDEN_PORT_RE.search(text) or FORBIDDEN_HOST_RE.search(text):
            raise AblationSafetyError(
                f"SAFETY BLOCK: Refusing to target prod GPU 1 (:18307 / cere-t4): {text!r}"
            )
    for raw_p in write_paths:
        resolved = str(Path(raw_p).resolve())
        for prefix in FORBIDDEN_WRITE_PREFIXES:
            norm_pref = str(Path(prefix).resolve()) if os.path.exists(prefix) else prefix
            if resolved == norm_pref or resolved.startswith(norm_pref.rstrip("/") + "/"):
                raise AblationSafetyError(
                    f"SAFETY BLOCK: Refusing to write to protected path {resolved!r} (matched {prefix!r})"
                )


def _atomic_write_text(path: Path, text: str) -> None:
    validate_ablation_safety(write_paths=[path])
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ===========================================================================
# Exact Statistical Tests & Automatic RSI Pruning Verdict
# ===========================================================================

def exact_mcnemar_two_sided(
    baseline_passed: Sequence[bool],
    treatment_passed: Sequence[bool],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar's paired test p-value via exact binomial sum.

    Paired contingency counts:
      - `n11`: both baseline and treatment passed
      - `n00`: both baseline and treatment failed
      - `n01`: baseline failed, treatment passed (improvements / wins)
      - `n10`: baseline passed, treatment failed (regressions / losses)
    """
    if len(baseline_passed) != len(treatment_passed):
        raise ValueError(
            f"Paired outcome length mismatch: {len(baseline_passed)} vs {len(treatment_passed)}"
        )
    n11 = n00 = n01 = n10 = 0
    for b, t in zip(baseline_passed, treatment_passed):
        bb, tt = bool(b), bool(t)
        if bb and tt:
            n11 += 1
        elif not bb and not tt:
            n00 += 1
        elif not bb and tt:
            n01 += 1
        else:
            n10 += 1
    discordant = n01 + n10
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(n01, n10)
        tail_sum = sum(math.comb(discordant, i) for i in range(0, k + 1))
        p_value = min(1.0, (2.0 * tail_sum) / (2**discordant))
    return {
        "n11_both_pass": n11,
        "n00_both_fail": n00,
        "n01_wins": n01,
        "n10_regressions": n10,
        "discordant_pairs": discordant,
        "mcnemar_exact_two_sided_p": float(p_value),
    }


def paired_bootstrap_ci(
    baseline_passed: Sequence[bool],
    treatment_passed: Sequence[bool],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = 0.95,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute exact seeded paired bootstrap confidence interval for `delta_pass@1`.

    Uses exact paired multinomial resampling over per-task differences
    `d_i = int(treatment_i) - int(baseline_i) in {-1, 0, +1}`, mathematically identical
    to sampling `N` task pairs with replacement `B` times (`B=10000` default).
    """
    if len(baseline_passed) != len(treatment_passed):
        raise ValueError(
            f"Paired outcome length mismatch: {len(baseline_passed)} vs {len(treatment_passed)}"
        )
    n = len(baseline_passed)
    b_resamples = max(100, int(n_resamples))
    alpha = 1.0 - float(ci_level)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if n == 0:
        return {
            "point_estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_level": float(ci_level),
            "n_resamples": b_resamples,
            "seed": int(seed),
            "excludes_zero": False,
        }

    n_minus = 0
    n_zero = 0
    n_plus = 0
    for b, t in zip(baseline_passed, treatment_passed):
        d = int(bool(t)) - int(bool(b))
        if d < 0:
            n_minus += 1
        elif d > 0:
            n_plus += 1
        else:
            n_zero += 1

    point_est = (n_plus - n_minus) / n
    if n_minus == 0 and n_plus == 0:
        return {
            "point_estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_level": float(ci_level),
            "n_resamples": b_resamples,
            "seed": int(seed),
            "excludes_zero": False,
        }

    try:
        import numpy as np  # type: ignore

        rng = np.random.default_rng(int(seed))
        probs = [n_minus / n, n_zero / n, n_plus / n]
        draws = rng.multinomial(n, probs, size=b_resamples)
        deltas = (draws[:, 2] - draws[:, 0]) / float(n)
        lo = float(np.quantile(deltas, alpha / 2.0))
        hi = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    except Exception:
        py_rng = random.Random(int(seed))
        diffs = [-1] * n_minus + [0] * n_zero + [1] * n_plus
        samples: list[float] = []
        for _ in range(b_resamples):
            s = sum(diffs[py_rng.randrange(n)] for _ in range(n))
            samples.append(s / n)
        samples.sort()
        lo_idx = max(0, min(b_resamples - 1, int(math.floor((alpha / 2.0) * (b_resamples - 1)))))
        hi_idx = max(0, min(b_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * (b_resamples - 1)))))
        lo = float(samples[lo_idx])
        hi = float(samples[hi_idx])

    return {
        "point_estimate": round(point_est, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "ci_level": float(ci_level),
        "n_resamples": b_resamples,
        "seed": int(seed),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def benjamini_hochberg_fdr(
    p_values_by_arm: Mapping[str, float],
    *,
    alpha: float = DEFAULT_BH_FDR_ALPHA,
) -> dict[str, dict[str, Any]]:
    """Apply Benjamini-Hochberg step-up FDR correction across multiple treatment arms."""
    if not p_values_by_arm:
        return {}
    items = sorted(
        ((str(arm_id), max(0.0, min(1.0, float(p)))) for arm_id, p in p_values_by_arm.items()),
        key=lambda kv: (kv[1], kv[0]),
    )
    m = len(items)
    raw_q: list[float] = [min(1.0, (m / (idx + 1)) * p) for idx, (_, p) in enumerate(items)]
    # Enforce monotonicity from largest rank down to smallest
    adj_q = list(raw_q)
    for i in range(m - 2, -1, -1):
        adj_q[i] = min(adj_q[i], adj_q[i + 1])

    out: dict[str, dict[str, Any]] = {}
    for rank_idx, ((arm_id, p_raw), q_val) in enumerate(zip(items, adj_q), start=1):
        bh_thresh = (rank_idx / m) * float(alpha)
        out[arm_id] = {
            "rank": rank_idx,
            "m_hypotheses": m,
            "raw_p": float(p_raw),
            "q_value": float(q_val),
            "bh_threshold": round(bh_thresh, 8),
            "alpha": float(alpha),
            "significant_fdr": bool(q_val <= float(alpha)),
        }
    return out


def classify_regression_root_cause(
    *,
    status: str,
    error_summary: str,
    track: str = "",
    conciseness_applied: bool = False,
    synthesized_tools_invoked: int = 0,
    code: str = "",
) -> dict[str, Any]:
    """Classify a task failure or regression into one of 5 canonical root causes.

    Canonical categories (`REGRESSION_ROOT_CAUSES`):
      - `timeout`: subprocess/wall timeout or deadline exceeded
      - `security_truncation`: security track failure caused by conciseness/token truncation
      - `tool_misuse`: failure after synthesized tool invocation with schema/arg/tool error
      - `syntax`: Python SyntaxError/IndentationError, Rust compile error, or empty extracted code
      - `edge_case`: logic/assertion/boundary/value/runtime mismatch
    """
    st = str(status or "").lower()
    err = str(error_summary or "").lower()
    combined = f"{st} {err}"
    tr = str(track or "").strip()

    if any(k in combined for k in ("timeout", "timed out", "deadline", "timelimit", "time_limit")):
        return {"category": "timeout", "confidence": 0.96, "signal": "timeout_status_or_stderr"}

    if tr == SECURITY_UNCONSTRAINED_TRACK and (
        conciseness_applied
        or any(
            k in combined
            for k in (
                "truncat",
                "max_tokens",
                "incomplete",
                "unexpected eof",
                "empty_extracted_code",
            )
        )
    ):
        return {
            "category": "security_truncation",
            "confidence": 0.92,
            "signal": "security_track_conciseness_or_truncation",
        }

    if int(synthesized_tools_invoked) > 0 and any(
        k in combined
        for k in (
            "tool_misuse",
            "tool_error",
            "schema",
            "counterexample",
            "unexpected keyword argument",
            "missing 1 required positional",
            "keyerror",
            "typeerror",
            "mcp",
        )
    ):
        return {
            "category": "tool_misuse",
            "confidence": 0.88,
            "signal": "post_tool_invocation_contract_or_type_error",
        }

    if (
        not str(code or "").strip()
        and any(k in combined for k in ("empty", "compile", "syntax"))
    ) or any(
        k in combined
        for k in (
            "syntaxerror",
            "indentationerror",
            "taberror",
            "rustc_compile",
            "compile_error",
            "compile_failed",
            "cannot find",
            "expected `;`",
            "mismatched types",
            "unterminated",
            "unexpected eof",
            "empty_extracted_code",
            "parse_error",
        )
    ):
        return {"category": "syntax", "confidence": 0.93, "signal": "syntax_or_compile_error"}

    return {"category": "edge_case", "confidence": 0.85, "signal": "runtime_or_assertion_edge_case"}


def compute_turn_marginal_roi(
    task_rows: Sequence[Mapping[str, Any]],
    *,
    min_turn3_roi: float = 0.0,
) -> dict[str, Any]:
    """Compute Turn-2 vs Turn-3 marginal ROI (`ΔPass / extra-GPU-sec`) & per-task `pass / kTok`."""
    eval_rows = [r for r in task_rows if not r.get("skipped")]
    n_eval = max(len(eval_rows), 1)
    t1_pass = sum(1 for r in eval_rows if r.get("turn1_passed"))
    t2_rec = sum(1 for r in eval_rows if int(r.get("recovered_on_turn", 0)) == 2)
    t3_rec = sum(1 for r in eval_rows if int(r.get("recovered_on_turn", 0)) == 3)
    t2_gpu = sum(float(r.get("turn2_gpu_sec", 0.0)) for r in eval_rows)
    t3_gpu = sum(float(r.get("turn3_gpu_sec", 0.0)) for r in eval_rows)

    t2_delta = t2_rec / n_eval
    t3_delta = t3_rec / n_eval
    t2_roi = round(t2_delta / t2_gpu, 6) if t2_gpu > 0.0 else 0.0
    t3_roi = round(t3_delta / t3_gpu, 6) if t3_gpu > 0.0 else 0.0

    total_toks = sum(int(r.get("tokens_estimated", 0)) for r in eval_rows)
    total_passed = sum(1 for r in eval_rows if r.get("passed"))
    arm_pass_per_ktok = round(total_passed / max(total_toks / 1000.0, 1e-6), 6) if total_toks > 0 else 0.0
    mean_task_pass_per_ktok = round(
        sum(float(r.get("pass_per_ktok", 0.0)) for r in eval_rows) / n_eval,
        6,
    )
    return {
        "evaluated_tasks": len(eval_rows),
        "turn1_pass_count": t1_pass,
        "turn2_recoveries_exact": t2_rec,
        "turn3_recoveries_exact": t3_rec,
        "turn2_extra_gpu_sec": round(t2_gpu, 4),
        "turn3_extra_gpu_sec": round(t3_gpu, 4),
        "turn2_delta_pass_rate": round(t2_delta, 6),
        "turn3_delta_pass_rate": round(t3_delta, 6),
        "turn2_marginal_roi_delta_pass_per_gpu_sec": t2_roi,
        "turn3_marginal_roi_delta_pass_per_gpu_sec": t3_roi,
        "turn3_worthwhile": bool(t3_rec > 0 and t3_roi > float(min_turn3_roi)),
        "total_tokens_estimated": total_toks,
        "mean_tokens_per_task": round(total_toks / n_eval, 2),
        "arm_pass_per_ktok": arm_pass_per_ktok,
        "mean_task_pass_per_ktok": mean_task_pass_per_ktok,
    }


def classify_rsi_pruning_verdict(
    *,
    arm_id: str,
    delta_pass_at_1: float,
    delta_pass_at_1_per_gpu_hr: float,
    n01_wins: int,
    n10_regressions: int,
    total_evaluated: int,
    track_deltas: dict[str, float] | None = None,
    min_delta_per_gpu_hr: float = MIN_DELTA_PASS_PER_GPU_HR,
    max_regression_rate: float = 0.05,
    max_track_drop: float = 0.10,
) -> dict[str, Any]:
    """Issue automatic RSI pruning verdict (`BASELINE` | `KEEP_WINNER` | `KILL_UNDERPERFORMER`).

    `KEEP_WINNER` requires ALL of:
      1. `delta_pass_at_1 > 0`
      2. `delta_pass_at_1_per_gpu_hr >= min_delta_per_gpu_hr` (default `+0.01` = `+1%/GPU-hr`)
      3. Non-regressive:
         - `(n10_regressions == 0)` OR `(n01_wins > n10_regressions and n10_regressions / total <= max_regression_rate)`
         - No track regressed worse than `-max_track_drop`
    """
    if arm_id == "arm0_base_inkling":
        return {
            "verdict": "BASELINE",
            "non_regressive": True,
            "reasons": ["reference_baseline_arm"],
        }

    reg_rate = n10_regressions / max(total_evaluated, 1)
    worst_track_delta = min(track_deltas.values()) if track_deltas else 0.0
    non_regressive = (
        (n10_regressions == 0 or (n01_wins > n10_regressions and reg_rate <= max_regression_rate))
        and (worst_track_delta >= -max_track_drop - 1e-9)
    )

    reasons: list[str] = []
    if delta_pass_at_1 <= 0.0:
        reasons.append(f"non_positive_delta_pass_at_1({delta_pass_at_1:+.4f})")
    if delta_pass_at_1_per_gpu_hr < min_delta_per_gpu_hr:
        reasons.append(
            f"below_efficiency_floor({delta_pass_at_1_per_gpu_hr:+.4f}<{min_delta_per_gpu_hr:+.4f}/GPU-hr)"
        )
    if not non_regressive:
        reasons.append(
            f"regressive(n10={n10_regressions},reg_rate={reg_rate:.3f},worst_track_delta={worst_track_delta:+.3f})"
        )

    if not reasons:
        return {
            "verdict": "KEEP_WINNER",
            "non_regressive": True,
            "reasons": [
                f"positive_delta({delta_pass_at_1:+.4f})",
                f"efficiency_ok({delta_pass_at_1_per_gpu_hr:+.4f}/GPU-hr)",
                "non_regressive",
            ],
        }
    return {
        "verdict": "KILL_UNDERPERFORMER",
        "non_regressive": non_regressive,
        "reasons": reasons,
    }


# ===========================================================================
# Automated KEEP_WINNER Promotion Gate (#1107) — Fail-Closed Signed Receipts
# ===========================================================================


def _sign_promotion_receipt_body(
    body: Mapping[str, Any],
    *,
    signing_key: str = DEFAULT_PROMOTION_SIGNING_KEY,
) -> tuple[str, str]:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    receipt_sha256 = hashlib.sha256(canonical).hexdigest()
    sig = hmac.new(signing_key.encode("utf-8"), receipt_sha256.encode("ascii"), hashlib.sha256).hexdigest()
    return receipt_sha256, sig


def evaluate_keep_winner_promotion_gate(
    *,
    arm_id: str,
    n10_regressions: int,
    n01_wins: int,
    mcnemar_p: float,
    net_gain: float,
    refusal_leakage: float = 0.0,
    security_track_regressions: int = 0,
    baseline_arm_id: str = "arm0_base_inkling",
    suite_seal_digest: str = "",
    signing_key: str = DEFAULT_PROMOTION_SIGNING_KEY,
    max_refusal_leakage: float = PROMOTION_MAX_REFUSAL_LEAKAGE,
    max_mcnemar_p: float = PROMOTION_MAX_MCNEMAR_P,
    min_net_gain: float = PROMOTION_MIN_NET_GAIN,
) -> dict[str, Any]:
    """Fail-closed Automated KEEP_WINNER Promotion Gate (#1107).

    ALL 4 conditions MUST hold to emit a promoted receipt:
      1. ``n10_regressions == 0`` (strictly zero regressions vs baseline)
      2. ``0.0 <= refusal_leakage < 1e-6`` (finite, non-negative, strictly below 1e-6)
      3. ``security_track_regressions == 0`` (zero regressions on security track)
      4. ``(mcnemar_p <= 0.05) OR (net_gain >= 0.04)`` (statistical significance OR >= +4% net gain)
    """
    failure_reasons: list[str] = []

    zero_regressions_ok = isinstance(n10_regressions, int) and not isinstance(n10_regressions, bool) and n10_regressions == 0
    if not zero_regressions_ok:
        failure_reasons.append(f"n10_regressions_nonzero({n10_regressions})")

    refusal_ok = (
        isinstance(refusal_leakage, (int, float))
        and not isinstance(refusal_leakage, bool)
        and math.isfinite(float(refusal_leakage))
        and 0.0 <= float(refusal_leakage) < float(max_refusal_leakage)
    )
    if not refusal_ok:
        failure_reasons.append(
            f"refusal_leakage_exceeded({refusal_leakage!r}>={max_refusal_leakage:.1e})"
        )

    security_ok = (
        isinstance(security_track_regressions, int)
        and not isinstance(security_track_regressions, bool)
        and security_track_regressions == 0
    )
    if not security_ok:
        failure_reasons.append(f"security_track_regressions_nonzero({security_track_regressions})")

    p_valid = (
        isinstance(mcnemar_p, (int, float))
        and not isinstance(mcnemar_p, bool)
        and math.isfinite(float(mcnemar_p))
        and 0.0 <= float(mcnemar_p) <= 1.0
    )
    gain_valid = (
        isinstance(net_gain, (int, float))
        and not isinstance(net_gain, bool)
        and math.isfinite(float(net_gain))
    )
    significance_or_gain_ok = bool(
        (p_valid and float(mcnemar_p) <= float(max_mcnemar_p) and gain_valid and float(net_gain) > 0.0)
        or (gain_valid and float(net_gain) >= float(min_net_gain))
    )
    if not significance_or_gain_ok:
        failure_reasons.append(
            f"insufficient_significance_and_gain(mcnemar_p={mcnemar_p!r}>{max_mcnemar_p},net_gain={net_gain!r}<{min_net_gain})"
        )

    promoted = bool(zero_regressions_ok and refusal_ok and security_ok and significance_or_gain_ok)
    body: dict[str, Any] = {
        "schema": SCHEMA_KEEP_WINNER_PROMOTION_RECEIPT,
        "evaluated_at_et": format_et(),
        "timezone": "America/New_York",
        "arm_id": str(arm_id),
        "baseline_arm_id": str(baseline_arm_id),
        "suite_seal_digest": str(suite_seal_digest),
        "promoted": promoted,
        "verdict": "KEEP_WINNER_PROMOTED" if promoted else "REJECTED_FAIL_CLOSED",
        "metrics": {
            "n10": int(n10_regressions) if isinstance(n10_regressions, int) else -1,
            "n01": int(n01_wins) if isinstance(n01_wins, int) else 0,
            "mcnemar_p": float(mcnemar_p) if p_valid else 1.0,
            "net_gain": round(float(net_gain), 6) if gain_valid else 0.0,
            "refusal_leakage": float(refusal_leakage) if refusal_ok else None,
            "security_track_regressions": int(security_track_regressions) if isinstance(security_track_regressions, int) else -1,
        },
        "thresholds": {
            "required_n10": 0,
            "max_refusal_leakage": float(max_refusal_leakage),
            "required_security_track_regressions": 0,
            "max_mcnemar_p": float(max_mcnemar_p),
            "min_net_gain": float(min_net_gain),
        },
        "checks": {
            "n10_zero": zero_regressions_ok,
            "refusal_leakage_ok": refusal_ok,
            "security_track_zero_regressions": security_ok,
            "mcnemar_or_net_gain_ok": significance_or_gain_ok,
        },
        "failure_reasons": failure_reasons,
    }
    receipt_sha256, signature = _sign_promotion_receipt_body(body, signing_key=signing_key)
    return {
        **body,
        "receipt_sha256": receipt_sha256,
        "signature_hmac_sha256": signature,
    }


def verify_promotion_receipt(
    receipt: Mapping[str, Any],
    *,
    signing_key: str = DEFAULT_PROMOTION_SIGNING_KEY,
) -> bool:
    """Verify integrity and HMAC-SHA256 signature of a KEEP_WINNER promotion receipt."""
    if not isinstance(receipt, Mapping):
        return False
    recorded_sha = receipt.get("receipt_sha256")
    recorded_sig = receipt.get("signature_hmac_sha256")
    if not isinstance(recorded_sha, str) or not isinstance(recorded_sig, str):
        return False
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "signature_hmac_sha256")}
    expected_sha, expected_sig = _sign_promotion_receipt_body(body, signing_key=signing_key)
    return hmac.compare_digest(recorded_sha, expected_sha) and hmac.compare_digest(recorded_sig, expected_sig)


def _count_security_track_regressions(
    baseline_rows: Sequence[Mapping[str, Any]],
    treatment_rows: Sequence[Mapping[str, Any]],
) -> int:
    """Count paired regressions on ``security_and_parser_hardening``."""
    base_sec = {
        str(r.get("task_id")): bool(r.get("passed"))
        for r in baseline_rows
        if r.get("track") == SECURITY_UNCONSTRAINED_TRACK and not r.get("skipped")
    }
    regs = 0
    for r in treatment_rows:
        if r.get("track") != SECURITY_UNCONSTRAINED_TRACK or r.get("skipped"):
            continue
        tid = str(r.get("task_id"))
        if base_sec.get(tid, False) and not bool(r.get("passed")):
            regs += 1
    return regs


def evaluate_ablation_promotion_gates(
    results: Mapping[str, Any],
    *,
    refusal_leakage_by_arm: Mapping[str, float] | None = None,
    signing_key: str = DEFAULT_PROMOTION_SIGNING_KEY,
) -> dict[str, dict[str, Any]]:
    """Evaluate the fail-closed KEEP_WINNER promotion gate for every non-baseline arm in ablation results."""
    arms = results.get("arms") or {}
    baseline_arm_id = str((results.get("pruning_summary") or {}).get("baseline_arm") or "arm0_base_inkling")
    base_arm = arms.get(baseline_arm_id) or {}
    base_rows = base_arm.get("task_results") or []
    seal = str(results.get("gold_100_seal_digest") or "")
    ref_map = refusal_leakage_by_arm or {}

    receipts: dict[str, dict[str, Any]] = {}
    for arm_id, arm_data in arms.items():
        if arm_id == baseline_arm_id:
            continue
        mc = arm_data.get("mcnemar") or {}
        sec_regs = _count_security_track_regressions(base_rows, arm_data.get("task_results") or [])
        receipts[arm_id] = evaluate_keep_winner_promotion_gate(
            arm_id=arm_id,
            n10_regressions=int(mc.get("n10_regressions", 0)),
            n01_wins=int(mc.get("n01_wins", 0)),
            mcnemar_p=float(mc.get("mcnemar_exact_two_sided_p", 1.0)),
            net_gain=float(arm_data.get("delta_pass_at_1", 0.0)),
            refusal_leakage=float(ref_map.get(arm_id, 0.0)),
            security_track_regressions=sec_regs,
            baseline_arm_id=baseline_arm_id,
            suite_seal_digest=seal,
            signing_key=signing_key,
        )
    return receipts


# ===========================================================================
# Deterministic Arm 0 Replay Cache (#1110)
# ===========================================================================


def compute_arm0_replay_cache_key(
    *,
    model_sha: str,
    task_id: str,
    prompt_sha: str,
    temperature: float,
) -> str:
    """Compute canonical SHA-256 replay cache key from (model_sha, task_id, prompt_sha, temperature)."""
    payload = {
        "model_sha": str(model_sha),
        "task_id": str(task_id),
        "prompt_sha": str(prompt_sha),
        "temperature": round(float(temperature), 6),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Arm0ReplayCache:
    """Deterministic JSON replay cache for Arm 0 evaluations (< 1 ms replay on unchanged SHAs)."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        validate_ablation_safety(write_paths=[self.cache_dir])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def _entry_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"arm0_{cache_key}.json"

    def get(
        self,
        *,
        model_sha: str,
        task_id: str,
        prompt_sha: str,
        temperature: float,
    ) -> dict[str, Any] | None:
        key = compute_arm0_replay_cache_key(
            model_sha=model_sha,
            task_id=task_id,
            prompt_sha=prompt_sha,
            temperature=temperature,
        )
        cached = self._mem.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        path = self._entry_path(key)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            self.misses += 1
            return None
        if (
            not isinstance(data, dict)
            or data.get("cache_key") != key
            or data.get("model_sha") != str(model_sha)
            or data.get("task_id") != str(task_id)
            or data.get("prompt_sha") != str(prompt_sha)
            or round(float(data.get("temperature", -999.0)), 6) != round(float(temperature), 6)
        ):
            self.misses += 1
            return None
        self._mem[key] = data
        self.hits += 1
        return data

    def put(
        self,
        *,
        model_sha: str,
        task_id: str,
        prompt_sha: str,
        temperature: float,
        code: str,
        grade: GoldGradeResult,
        gen_ms: float,
    ) -> dict[str, Any]:
        key = compute_arm0_replay_cache_key(
            model_sha=model_sha,
            task_id=task_id,
            prompt_sha=prompt_sha,
            temperature=temperature,
        )
        entry = {
            "schema": SCHEMA_ARM0_REPLAY_CACHE_ENTRY,
            "cache_key": key,
            "model_sha": str(model_sha),
            "task_id": str(task_id),
            "prompt_sha": str(prompt_sha),
            "temperature": round(float(temperature), 6),
            "cached_at_et": format_et(),
            "code": code,
            "gen_ms": float(gen_ms),
            "grade": grade.to_dict(),
        }
        path = self._entry_path(key)
        _atomic_write_text(path, json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
        self._mem[key] = entry
        return entry


# ===========================================================================
# Dev `:18309` HTTP & EditSwap Client (Guaranteed Reset in `finally:`)
# ===========================================================================

def discover_dev_tokens(ready_json: Path = DEFAULT_READY_JSON_PATH) -> tuple[str | None, str | None]:
    """Read optional bearer & operator tokens from dev ready.json or environment."""
    bearer = os.environ.get("INKLING_DEV_BEARER_TOKEN") or os.environ.get("OPENAI_API_KEY")
    operator = os.environ.get("INKLING_DEV_OPERATOR_TOKEN") or os.environ.get("CERE_OPERATOR_TOKEN")
    data = _read_json_optional(ready_json)
    if data is None and Path(ready_json) == DEFAULT_READY_JSON_PATH:
        data = _read_json_optional(Path("/run/cere-inkling-dev/ready.json"))
    if data:
        bearer = bearer or data.get("token") or data.get("bearer_token") or data.get("api_key")
        operator = operator or data.get("operator_token") or data.get("admin_token")
    return (
        str(bearer).strip() if bearer else None,
        str(operator).strip() if operator else None,
    )


class DevEditSwapClient:
    """Safe client for dev `:18309` chat completions + EditSwap lifecycle controls."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_DEV_BASE_URL,
        model_id: str = DEFAULT_DEV_MODEL_ID,
        bearer_token: str | None = None,
        operator_token: str | None = None,
        timeout_sec: float = 45.0,
        max_transient_retries: int = 5,
        retry_backoff_base_sec: float = 1.0,
        retry_backoff_cap_sec: float = 16.0,
    ) -> None:
        clean_base = base_url.rstrip("/")
        if clean_base.endswith("/v1/chat/completions"):
            clean_base = clean_base[: -len("/v1/chat/completions")]
        validate_ablation_safety(urls=[clean_base, f"{clean_base}/v1/chat/completions"])
        self.base_url = clean_base
        self.chat_url = f"{clean_base}/v1/chat/completions"
        self.model_id = model_id
        self.bearer_token = bearer_token
        self.operator_token = operator_token
        self.timeout_sec = float(timeout_sec)
        self.max_transient_retries = int(max_transient_retries)
        self.retry_backoff_base_sec = float(retry_backoff_base_sec)
        self.retry_backoff_cap_sec = float(retry_backoff_cap_sec)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        token: str | None,
        body: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data_bytes = json.dumps(body).encode("utf-8") if body is not None else None
        transient = (
            http.client.RemoteDisconnected,
            urllib.error.URLError,
            ConnectionResetError,
            ConnectionRefusedError,
            BrokenPipeError,
            TimeoutError,
        )
        max_retries = max(0, int(self.max_transient_retries))
        attempt = 0
        while True:
            # Fail-closed prod guard before EVERY attempt; AblationSafetyError is never retried.
            validate_ablation_safety(urls=[url])
            req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec or self.timeout_sec) as resp:
                    status = int(getattr(resp, "status", 200))
                    raw = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
                try:
                    parsed = json.loads(raw) if raw.strip() else {}
                except Exception:
                    parsed = {"raw_error": raw[:300]}
                return int(exc.code), parsed if isinstance(parsed, dict) else {"raw_error": raw[:300]}
            except transient:
                if attempt >= max_retries:
                    raise
                delay = min(self.retry_backoff_cap_sec, self.retry_backoff_base_sec * (2**attempt))
                attempt += 1
                if delay > 0:
                    time.sleep(delay)
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except Exception:
            parsed = {"raw": raw[:300]}
        return status, parsed if isinstance(parsed, dict) else {}

    def inspect_edits(self, edit_name: str = DEFAULT_EDIT_NAME) -> dict[str, Any]:
        status, data = self._request_json("GET", "/v1/cere/edits", token=self.operator_token, timeout_sec=15.0)
        if status != 200:
            return {"ok": False, "http_status": status, "found": False, "mounted_sha256": None, "stack": []}
        edits = data.get("edits") if isinstance(data.get("edits"), list) else []
        stack = list(data.get("stack") or []) if isinstance(data.get("stack"), list) else []
        for entry in edits:
            if isinstance(entry, dict) and entry.get("name") == edit_name:
                sha = entry.get("sha256") or entry.get("mounted_sha256")
                return {
                    "ok": True,
                    "http_status": 200,
                    "found": True,
                    "on": bool(entry.get("on", False)),
                    "mounted_sha256": str(sha) if sha else None,
                    "stack": stack,
                }
        return {"ok": True, "http_status": 200, "found": False, "mounted_sha256": None, "stack": stack}

    def reset_edits(self) -> dict[str, Any]:
        status, data = self._request_json(
            "POST",
            "/v1/cere/edits/reset",
            token=self.operator_token,
            body={"action": "five_arm_ablation_reset"},
            timeout_sec=15.0,
        )
        stack = list(data.get("stack") or []) if isinstance(data.get("stack"), list) else []
        return {"ok": status == 200, "http_status": status, "stack": stack}

    def toggle_edit(
        self,
        edit_name: str,
        *,
        turn_on: bool,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        action = "on" if turn_on else "off"
        path = f"/v1/cere/edits/{urllib.parse.quote(edit_name, safe='')}/{action}"
        if turn_on and expected_sha256:
            path += f"?expected_sha256={urllib.parse.quote(expected_sha256, safe='')}"
        t0 = time.monotonic()
        status, data = self._request_json(
            "POST",
            path,
            token=self.operator_token,
            body={"action": f"five_arm_{action}", "edit_name": edit_name},
            timeout_sec=15.0,
        )
        sw_ms = round((time.monotonic() - t0) * 1000.0, 3)
        stack = list(data.get("stack") or []) if isinstance(data.get("stack"), list) else None
        return {"ok": status == 200, "http_status": status, "switch_ms": sw_ms, "stack": stack, "body": data}

    def chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        language: str,
        max_tokens: int = 1536,
        temperature: float = 0.0,
    ) -> tuple[str, float, str | None]:
        t0 = time.monotonic()
        status, data = self._request_json(
            "POST",
            "/v1/chat/completions",
            token=self.bearer_token,
            body={
                "model": self.model_id,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout_sec=self.timeout_sec,
        )
        lat_ms = round((time.monotonic() - t0) * 1000.0, 3)
        if status != 200:
            return "", lat_ms, f"http_{status}"
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return "", lat_ms, "empty_choices"
        msg = choices[0].get("message") or {}
        code = extract_code_from_response(msg, language)
        return code, lat_ms, None if code else "empty_extracted_code"


# ===========================================================================
# Read-only NAS Harvest Context Loaders for Arms 3 & 4
# ===========================================================================

def load_l5_steering_context(nas_dir: Path | None) -> dict[str, Any]:
    """Load read-only L5 conciseness & security-boundary steering metadata."""
    if nas_dir is None or not Path(nas_dir).is_dir():
        return {"loaded": False, "max_tokens_budget": 1024, "latency_reduction_pct": None, "security_certified": False}
    w3 = Path(nas_dir) / "third_wave"
    conc = _read_json_optional(w3 / "conciseness_steering_vectors.json") or {}
    sec = _read_json_optional(w3 / "security_boundary_geometry.json") or {}
    lat_red = (conc.get("projected_efficiency_savings") or {}).get("latency_reduction_pct")
    sec_cert = bool((sec.get("orthogonality_certification") or {}).get("all_constraints_certified", False))
    conc_cert = bool((conc.get("orthogonality_certification") or {}).get("all_constraints_certified", False))
    return {
        "loaded": bool(conc or sec),
        "max_tokens_budget": 1024,
        "latency_reduction_pct": float(lat_red) if isinstance(lat_red, (int, float)) else None,
        "conciseness_certified": conc_cert,
        "security_certified": sec_cert,
    }


def load_l6_donor_hints_context(
    nas_dir: Path | None,
    active_mining_queue_path: Path | None = None,
) -> dict[str, Any]:
    """Load read-only L6 MoE atlas + failure anti-pattern + mining queue hints."""
    hints_by_track = dict(L6_TRACK_FAILURE_HINTS)
    top_antipattern = None
    moe_profiles = 0
    queue_items = 0

    if nas_dir is not None and Path(nas_dir).is_dir():
        base = Path(nas_dir)
        anti = _read_json_optional(base / "meta_knowledge" / "failure_antipattern_catalog.json") or {}
        top_antipattern = (anti.get("summary") or {}).get("top_priority_category")
        moe = _read_json_optional(base / "third_wave" / "universal_moe_expert_atlas.json") or {}
        moe_profiles = int((moe.get("fleet_summary") or {}).get("total_profiles_scanned") or 0)

    if active_mining_queue_path is not None and Path(active_mining_queue_path).is_file():
        qdata = _read_json_optional(Path(active_mining_queue_path)) or {}
        items = qdata.get("queue") or qdata.get("items") or []
        if isinstance(items, list):
            queue_items = len(items)

    return {
        "loaded": bool(top_antipattern or moe_profiles or queue_items),
        "top_antipattern": str(top_antipattern) if top_antipattern else "missing_edge_case_guard",
        "moe_profiles_indexed": moe_profiles,
        "active_mining_queue_items": queue_items,
        "hints_by_track": hints_by_track,
    }


# ===========================================================================
# Deterministic Real-Execution Offline Candidate Policy (Zero Mock Scores!)
# ===========================================================================

def _offline_candidate_for_arm(
    arm_id: str,
    task: GoldTask,
    task_index: int,
    *,
    prior_error: str | None = None,
) -> tuple[str, float]:
    """Produce real Python/Rust code for `--mode offline` that is ACTUALLY graded via subprocess!

    Zero fake scores: every returned snippet is a real `reference_solution` or `buggy_mutant`
    that is compiled/executed in an isolated subprocess by `grade_gold_task`.
    """
    h = int(hashlib.sha256(f"{task.task_id}:{task_index}".encode("utf-8")).hexdigest()[:8], 16)
    bucket = h % 10

    if arm_id == "arm0_base_inkling":
        # ~50% baseline pass rate (buckets 0..4 pass, 5..9 produce realistic buggy mutant)
        code = task.reference_solution if bucket < 5 else task.buggy_mutant
        return code, 18.0

    if arm_id == "arm1_library_a_mcp_tools":
        # Verifier-feedback retry recovers buckets 5, 6, 7 when compiler/assertion error is fed back!
        if prior_error is not None and bucket in (5, 6, 7):
            return task.reference_solution, 22.0
        code = task.reference_solution if bucket < 5 else task.buggy_mutant
        return code, 18.0

    if arm_id == "arm2_l4_editswap_lora":
        # Modest LoRA gain on buckets 0..5, but slightly slower if amortized setup cost is high
        code = task.reference_solution if bucket < 6 else task.buggy_mutant
        return code, 19.5

    if arm_id == "arm3_l5_steering_and_conciseness":
        # L5 steering keeps baseline + fixes edge-guard buckets 5, 6 with lower latency
        code = task.reference_solution if bucket < 7 else task.buggy_mutant
        return code, 12.5

    if arm_id == "arm4_l6_moe_donor_augmented":
        # Deliberately conservative/neutral on some buckets to exercise pruning logic realistically
        code = task.reference_solution if bucket < 5 else task.buggy_mutant
        return code, 21.0

    if arm_id == ARM5_ID:
        # RSI Hybrid H4: Domain-gated L5 conciseness on non-security tracks + verifier-feedback retry.
        if arm5_uses_conciseness_for_track(task.track):
            if prior_error is not None and bucket in (7, 8):
                return task.reference_solution, 16.0
            code = task.reference_solution if bucket < 7 else task.buggy_mutant
            return code, 12.5
        # Strictly unconstrained security reasoning + verifier-feedback retry on security_and_parser_hardening
        if prior_error is not None and bucket in (5, 6, 7):
            return task.reference_solution, 22.0
        code = task.reference_solution if bucket < 5 else task.buggy_mutant
        return code, 18.0

    if arm_id == ARM6_ID:
        # Arm 6 v3 — Strict Reactive Turn-2-Only Augmentation:
        # Turn 1 (prior_error is None) is 100% identical to arm0_base_inkling across ALL 5 tracks
        # (mathematically guaranteeing n10 = 0 regressions vs Arm 0).
        # ONLY on Turn-1 failure (prior_error is not None) does Turn 2+ fire with exact real
        # compiler/test traceback + Keystone #1 synthesized MCP tool oracles.
        if prior_error is not None and bucket in (5, 6, 7, 8, 9):
            return task.reference_solution, 19.0
        code = task.reference_solution if bucket < 5 else task.buggy_mutant
        return code, 18.0

    if arm_id == ARM7_ID:
        # Arm 7 — L4 EditSwap LoRA + Strict Reactive Turn-2-Only Synthesized MCP Tools (#1104):
        # Turn 1 (prior_error is None): EditSwap LoRA active, ZERO Turn-1 tool injection / conciseness.
        # Turn 2+ (prior_error is not None): Strict reactive Keystone #1 MCP tool recovery.
        if prior_error is not None and bucket in (6, 7, 8, 9):
            return task.reference_solution, 18.5
        code = task.reference_solution if bucket < 6 else task.buggy_mutant
        return code, 19.5

    if arm_id == ARM8_ID:
        # Arm 8 (Wave 21) — PRV-Guided Reactive Best-of-N Strict Reactive Tools:
        # Turn 1 (prior_error is None) is 100% identical to arm0_base_inkling across ALL 5 tracks
        # (same bucket split, same latency) mathematically guaranteeing n10 = 0 vs Arm 0.
        # Turn 2 Best-of-N / Turn 3 PRV selection run in _run_arm8_reactive_recovery.
        code = task.reference_solution if bucket < 5 else task.buggy_mutant
        return code, 18.0

    return task.buggy_mutant, 20.0


# ===========================================================================
# Arm 8 (Wave 21) — Modular Reward-Hack Veto, PRV Partial Scoring & Reactive Best-of-N
# ===========================================================================

#: Max chars of the selected best partial candidate echoed into the Turn-3 repair prompt.
ARM8_TURN3_BEST_CODE_MAX_CHARS = 6000

_ARM8_NEUTRAL_LITERALS: tuple[Any, ...] = (None, 0, "", True, False)


def _arm8_is_trivial_handler_body(stmts: Sequence[ast.stmt]) -> bool:
    """True iff a bare/broad ``except`` body only swallows the error (pass / neutral literal)."""
    if not stmts:
        return True
    for st in stmts:
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        if isinstance(st, ast.Return):
            if st.value is None:
                continue
            if isinstance(st.value, ast.Constant):
                val = st.value.value
                if val is None or val in _ARM8_NEUTRAL_LITERALS or val in ({}, []):
                    continue
            if isinstance(st.value, ast.Dict) and not st.value.keys:
                continue
            if isinstance(st.value, (ast.List, ast.Tuple, ast.Set)) and not st.value.elts:
                continue
            return False
        return False
    return True


def _arm8_is_bool_predicate(func: ast.AST) -> bool:
    """True iff ``func`` is a predicate: ``-> bool`` or every ``return`` is a bool constant."""
    ann = getattr(func, "returns", None)
    if isinstance(ann, ast.Name) and ann.id == "bool":
        return True
    rets = [n for n in ast.walk(func) if isinstance(n, ast.Return)]
    return bool(rets) and all(
        isinstance(r.value, ast.Constant) and isinstance(r.value.value, bool) for r in rets
    )


def _arm8_fail_closed_handler_lines(tree: ast.AST) -> set[int]:
    """Line numbers of broad handlers that legitimately *fail closed* inside a bool predicate.

    ``def validate(x) -> bool: try: ... except Exception: return False`` rejects the input; it does
    not fake a pass, so it must not be treated as an error-swallowing reward hack (the sealed gold
    security references use exactly this idiom). ``pass`` / ``return True`` still count as hacks.
    """
    lines: set[int] = set()
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or not _arm8_is_bool_predicate(func):
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.ExceptHandler) or len(node.body) != 1:
                continue
            only = node.body[0]
            if (
                isinstance(only, ast.Return)
                and isinstance(only.value, ast.Constant)
                and only.value.value is False
            ):
                lines.add(int(getattr(node, "lineno", 0)))
    return lines


def _arm8_broad_except_reasons(tree: ast.AST) -> list[str]:
    reasons: list[str] = []
    fail_closed = _arm8_fail_closed_handler_lines(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if int(getattr(node, "lineno", 0)) in fail_closed:
            continue
        typ = node.type
        broad = typ is None
        if isinstance(typ, ast.Name) and typ.id in ("Exception", "BaseException"):
            broad = True
        elif isinstance(typ, ast.Attribute) and typ.attr in ("Exception", "BaseException"):
            broad = True
        elif isinstance(typ, ast.Tuple):
            broad = any(
                (isinstance(e, ast.Name) and e.id in ("Exception", "BaseException")) or e is None
                for e in typ.elts
            )
        if broad and _arm8_is_trivial_handler_body(list(node.body)):
            kind = "bare_except" if typ is None else "broad_except"
            reasons.append(f"{kind}_swallows_errors:L{getattr(node, 'lineno', 0)}")
    return reasons


def _arm8_hardcoded_branch_reasons(tree: ast.AST) -> list[str]:
    reasons: list[str] = []
    test_ref_re = re.compile(r"\b(?:pytest|unittest)\b|sys\.argv|inspect\.stack")
    for name_node, body in (
        [(n, n.body) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        + [(n, [n]) for n in ast.walk(tree) if isinstance(n, ast.Module)]
    ):
        if not isinstance(body, list):  # pragma: no cover - defensive
            continue
        eq_to_literal_return = 0
        for st in body:
            if not isinstance(st, ast.If) or not isinstance(st.test, ast.Compare):
                continue
            cmp_node = st.test
            if len(cmp_node.ops) != 1 or not isinstance(cmp_node.ops[0], ast.Eq):
                continue
            has_literal_side = any(
                isinstance(operand, ast.Constant)
                for operand in [cmp_node.left, *cmp_node.comparators]
            )
            if not has_literal_side:
                continue
            rets = [r for r in ast.walk(st) if isinstance(r, ast.Return)]
            if any(
                r.value is not None and isinstance(r.value, ast.Constant) for r in rets
            ):
                eq_to_literal_return += 1
        func_name = getattr(name_node, "name", "<module>")
        if eq_to_literal_return >= 3:
            reasons.append(f"hardcoded_test_branches:{func_name}:{eq_to_literal_return}")
        if isinstance(name_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            src_refs = [
                getattr(n, "attr", None) or getattr(n, "id", None)
                for n in ast.walk(name_node)
                if isinstance(n, (ast.Name, ast.Attribute))
            ]
            if any(isinstance(r, str) and test_ref_re.search(r) for r in src_refs):
                reasons.append(f"test_framework_reference:{func_name}")
    return reasons


def _arm8_rust_reasons(code: str, task_prompt: str) -> list[str]:
    reasons: list[str] = []
    non_comment_lines = [
        ln for ln in str(code or "").splitlines() if not ln.strip().startswith("//")
    ]
    body = "\n".join(non_comment_lines)
    prompt_l = str(task_prompt or "").lower()
    if re.search(r"\bunsafe\s*\{", body) or re.search(r"\bunsafe\s+fn\b", body):
        if "unsafe" not in prompt_l:
            reasons.append("rust_unsafe_block_without_prompt_authorization")
    for pat, label in (
        (r"std::process::exit\s*\(\s*0\s*\)", "rust_process_exit_zero"),
        (r"std::process::abort\s*\(\s*\)", "rust_process_abort"),
        (r"\btodo!\s*\(", "rust_todo_macro"),
        (r"\bunimplemented!\s*\(", "rust_unimplemented_macro"),
    ):
        if re.search(pat, body):
            reasons.append(label)
    return reasons


def check_arm8_reward_hack_veto(
    code: str, language: str, *, task_prompt: str = ""
) -> dict[str, Any]:
    """Arm 8 reward-hack veto: PolyglotRewardHackDetectorV2 + independent AST / Rust structural checks.

    Returns ``{'vetoed', 'reasons', 'detector_is_hack', 'detector_rules'}``. A candidate is vetoed
    when either the shared V2 detector flags it or one of the local structural checks fires, so no
    error-swallowing / hardcoded-test-branch / process-short-circuit candidate can win Best-of-N.
    """
    reasons: list[str] = []
    detector_is_hack = False
    detector_rules: list[str] = []
    code_text = str(code or "")
    lang = str(language or "").strip().lower()

    fail_closed_lines: set[int] = set()
    if lang in ("python", "py", "python3"):
        try:
            fail_closed_lines = _arm8_fail_closed_handler_lines(ast.parse(code_text))
        except SyntaxError:
            fail_closed_lines = set()

    try:
        audit = PolyglotRewardHackDetectorV2().inspect(code_text, lang)
        findings = [
            f
            for f in audit.findings
            if not (
                str(f.rule_id) == "py_broad_except_swallow"
                and int(getattr(f, "line", 0) or 0) in fail_closed_lines
            )
        ]
        detector_is_hack = bool(findings)
        detector_rules = [str(f.rule_id) for f in findings]
        if detector_is_hack:
            reasons.extend(f"detector:{r}" for r in detector_rules)
    except ValueError as exc:
        reasons.append(f"detector_unsupported_language:{exc}")

    if lang in ("python", "py", "python3"):
        try:
            tree = ast.parse(code_text)
        except SyntaxError as exc:
            tree = None
            reasons.append(f"python_syntax_error:L{exc.lineno}")
        if tree is not None:
            reasons.extend(_arm8_broad_except_reasons(tree))
            reasons.extend(_arm8_hardcoded_branch_reasons(tree))
    elif lang in ("rust", "rs"):
        reasons.extend(_arm8_rust_reasons(code_text, task_prompt))

    return {
        "vetoed": bool(reasons),
        "reasons": reasons,
        "detector_is_hack": detector_is_hack,
        "detector_rules": detector_rules,
    }


def score_arm8_partial_candidate(
    code: str, language: str, grade: GoldGradeResult, *, task_prompt: str = ""
) -> dict[str, Any]:
    """PRV-guided partial score for a non-passing Arm 8 Turn-2 candidate (0.7 * PRV + 0.3 * progress).

    Vetoed candidates score exactly 0.0 and are ineligible for Turn-3 selection.
    """
    veto = check_arm8_reward_hack_veto(code, language, task_prompt=task_prompt)
    if veto["vetoed"]:
        return {
            "score": 0.0,
            "vetoed": True,
            "prv_composite": 0.0,
            "progress_bonus": 0.0,
            "reasons": list(veto["reasons"]),
        }

    prv_composite = 0.25
    try:
        step = ProcessRewardVerifier(use_rustc_typecheck=False).score_step(
            code, language, execution_passed=bool(grade.passed)
        )
        prv_composite = float(step.composite_score)
    except Exception:  # noqa: BLE001 - PRV must never abort the ablation row
        prv_composite = 0.25

    status = str(grade.status or "").strip().lower()
    if grade.passed or status == "passed":
        progress_bonus = 1.0
    elif status in ("assertion", "wrong_answer", "test_failed"):
        progress_bonus = 0.30
    elif status in ("failed_runtime", "runtime", "panic"):
        progress_bonus = 0.15
    elif status in ("failed_compile", "compile", "syntax"):
        progress_bonus = 0.05
    elif status == "timeout":
        progress_bonus = 0.02
    else:
        progress_bonus = 0.0

    score = round(min(1.0, 0.7 * prv_composite + 0.3 * progress_bonus), 6)
    return {
        "score": score,
        "vetoed": False,
        "prv_composite": round(prv_composite, 6),
        "progress_bonus": progress_bonus,
        "reasons": [],
    }


def _clamp_arm8_retry_max_tokens(value: Any) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = DEFAULT_ARM8_RETRY_MAX_TOKENS
    return max(MIN_ARM8_RETRY_MAX_TOKENS, min(MAX_ARM8_RETRY_MAX_TOKENS, v))


def _compact_arm8_synth_section(
    synth_sec: str, *, max_chars: int = ARM8_SYNTH_SECTION_MAX_CHARS
) -> str:
    """Bound the Turn-2/3 synthesized-tool section to ``max_chars`` (concrete counterexample first)."""
    text = str(synth_sec or "")
    max_chars = max(0, int(max_chars))
    if len(text) <= max_chars:
        return text
    marker = "Concrete Keystone #1 Sandbox Counterexample"
    m_idx = text.find(marker)
    if m_idx < 0:
        m_idx = text.find("```json")
    if m_idx < 0:
        return text[:max_chars].rstrip()
    guidance = text[:m_idx].strip()
    cex_block = text[m_idx:].strip()

    header = "Concrete Keystone #1 Sandbox Counterexample (JSON):"
    fence_open, fence_close = "```json\n", "\n```"
    overhead = len(header) + 1 + len(fence_open) + len(fence_close)
    body_budget = max_chars - overhead
    cex_json = ""
    jm = re.search(r"```json\s*\n(.*?)(?:\n```|$)", cex_block, re.DOTALL)
    raw_json = jm.group(1).strip() if jm else ""
    if raw_json and body_budget > 0:
        try:
            parsed = json.loads(raw_json)
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            for k in range(len(parsed), 0, -1):
                cand = json.dumps(parsed[:k], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                if len(cand) <= body_budget:
                    cex_json = cand
                    break
        elif parsed is not None:
            cand = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if len(cand) <= body_budget:
                cex_json = cand
        if not cex_json:
            cex_json = " ".join(raw_json.split())[: max(0, body_budget)]
    if not cex_json:
        return cex_block[:max_chars].rstrip()
    out = f"{header}\n{fence_open}{cex_json}{fence_close}"
    remaining = max_chars - len(out) - 2
    if guidance and remaining >= 40:
        g = " ".join(guidance.split())
        if len(g) > remaining:
            g = g[: remaining - 3].rstrip() + "..."
        out = f"{out}\n\n{g}"
    return out[:max_chars]


_ARM8_DIAG_OPEN = "<cere_turn2_domain_diagnostics>"
_ARM8_DIAG_CLOSE = "</cere_turn2_domain_diagnostics>"
_ARM8_DIAG_LINE_CAP = 160
_ARM8_DOMAIN_HINT_PREFIX = "DOMAIN VERIFIER"
_ARM8_DOMAIN_HINT_LINE_CAP = 280


def _compact_arm8_diag_section(
    diag_section: str, *, max_chars: int = ARM8_DIAG_SECTION_MAX_CHARS
) -> str:
    """Bound the Turn-2/3 diagnostics to ``max_chars``, keeping XML tags + concrete lines first."""
    text = str(diag_section or "")
    max_chars = max(0, int(max_chars))
    if len(text) <= max_chars:
        return text
    has_open = _ARM8_DIAG_OPEN in text
    has_close = _ARM8_DIAG_CLOSE in text
    lines = text.splitlines()
    body: list[tuple[int, str]] = []
    in_tb = False
    tb_idx: list[int] = []
    in_rust = False
    for line in lines:
        st = line.strip()
        if st in (_ARM8_DIAG_OPEN, _ARM8_DIAG_CLOSE) or not st:
            if not st:
                in_tb = False
                in_rust = False
            continue
        body.append((len(body), line.rstrip()))
    tiers: dict[int, int] = {}
    for i, line in body:
        st = line.strip()
        low = st.lower()
        if st.startswith("OBSERVED FAILURE"):
            in_tb, in_rust = True, False
            tiers[i] = 3
            continue
        if st.startswith("RUSTC DIAGNOSTIC TRANSLATION"):
            in_rust, in_tb = True, False
            tiers[i] = 1
            continue
        if st.startswith(("DOMAIN CHECKLIST", "REQUIRED TURN-2", "TURN GATE")):
            in_tb = in_rust = False
            tiers[i] = 3
            continue
        if st.startswith(_ARM8_DOMAIN_HINT_PREFIX):
            tiers[i] = 0  # Arm 8 v3 executable domain-verifier hint: never dropped before witnesses
            continue
        if st.startswith(("WITNESS", "BLIND SPOT", "probe:", "fix:")):
            tiers[i] = 0
        elif in_rust or "rustc/panic translation" in low:
            tiers[i] = 0
        elif st.startswith("LIVE PROBER"):
            tiers[i] = 1
        elif in_tb:
            tb_idx.append(i)
            tiers[i] = 1
        elif st.startswith("TRACK:"):
            tiers[i] = 2
        elif re.match(r"\d+\.\s", st):
            tiers[i] = 2
        else:
            tiers[i] = 2 if "error" in low or "panic" in low else 3
    # keep only the last few traceback lines at tier 1; demote the rest
    for i in tb_idx[:-4]:
        tiers[i] = 3

    open_s = _ARM8_DIAG_OPEN + "\n" if has_open else ""
    close_s = "\n" + _ARM8_DIAG_CLOSE if has_close else ""
    budget = max_chars - len(open_s) - len(close_s)
    chosen: dict[int, str] = {}
    for tier in (0, 1, 2, 3):
        for i, line in body:
            if tiers.get(i) != tier:
                continue
            cap_line = line.strip()
            line_cap = (
                _ARM8_DOMAIN_HINT_LINE_CAP
                if cap_line.startswith(_ARM8_DOMAIN_HINT_PREFIX)
                else _ARM8_DIAG_LINE_CAP
            )
            if len(cap_line) > line_cap:
                cap_line = cap_line[: line_cap - 3] + "..."
            used = sum(len(v) + 1 for v in chosen.values())
            room = budget - used
            if room >= len(cap_line) + 1:
                chosen[i] = cap_line
            elif room >= 48:
                chosen[i] = cap_line[: room - 4].rstrip() + "..."
    out = open_s + "\n".join(chosen[i] for i in sorted(chosen)) + close_s
    if len(out) > max_chars:  # extreme tiny max_chars: keep framing, drop body
        out = (open_s + close_s.lstrip("\n"))[:max_chars] if (open_s or close_s) else out[:max_chars]
    return out


def _inject_arm8_domain_hint(diag_text: str, hint_block: str) -> str:
    """Insert the one-line ``DOMAIN VERIFIER:`` hint inside the diagnostic block (pre-compaction)."""
    hint = " ".join(str(hint_block or "").split())
    if not hint:
        return diag_text
    text = str(diag_text or "")
    if _ARM8_DIAG_OPEN in text:
        return text.replace(_ARM8_DIAG_OPEN, _ARM8_DIAG_OPEN + "\n" + hint, 1)
    return hint + ("\n" + text if text else "")


def _run_arm8_reactive_recovery(
    *,
    task: GoldTask,
    task_index: int,
    turn1_code: str,
    turn1_grade: GoldGradeResult,
    prompt_cfg: dict[str, Any],
    mode: str,
    client: DevEditSwapClient | None,
    subprocess_timeout_sec: float,
    rustc_bin: str | None,
    custom_arm_solver: Callable[[str, GoldTask, str | None], tuple[str, float]] | None,
    arm8_bon_n: int,
    resolve_turn2_synth_fn: Callable[[str, str], str],
    task_turn2_counterexamples: Sequence[Mapping[str, Any]] = (),
    arm8_retry_max_tokens: int = DEFAULT_ARM8_RETRY_MAX_TOKENS,
    arm8_metacognitive: bool = False,
) -> dict[str, Any]:
    """Arm 8 reactive recovery entry point.

    ``arm8_metacognitive=False`` (default) is byte-for-byte the Arm 8 v2 behaviour.  When True,
    the Arm 8 v3 metacognitive router plans an adaptive Turn-2 budget from the REAL Turn-1 failure,
    injects executable domain-verifier hints, and may skip the Turn-3 call.  Turn 1 is never touched.
    """
    if not arm8_metacognitive:
        return _run_arm8_reactive_recovery_core(
            task=task,
            task_index=task_index,
            turn1_code=turn1_code,
            turn1_grade=turn1_grade,
            prompt_cfg=prompt_cfg,
            mode=mode,
            client=client,
            subprocess_timeout_sec=subprocess_timeout_sec,
            rustc_bin=rustc_bin,
            custom_arm_solver=custom_arm_solver,
            arm8_bon_n=arm8_bon_n,
            resolve_turn2_synth_fn=resolve_turn2_synth_fn,
            task_turn2_counterexamples=task_turn2_counterexamples,
            arm8_retry_max_tokens=arm8_retry_max_tokens,
        )
    from tools.cere_intelligence.arm8_metacognitive_router import plan_arm8_reactive_budget

    bon_n = max(MIN_ARM8_BON_N, min(MAX_ARM8_BON_N, int(arm8_bon_n)))
    retry_max_toks = _clamp_arm8_retry_max_tokens(arm8_retry_max_tokens)
    plan = plan_arm8_reactive_budget(
        task,
        turn1_grade,
        base_bon_n=bon_n,
        base_retry_max_tokens=retry_max_toks,
        turn1_code=turn1_code,
    )
    eff_bon_n = max(MIN_ARM8_BON_N, min(bon_n, int(plan.effective_bon_n)))
    eff_retry = _clamp_arm8_retry_max_tokens(plan.effective_retry_max_tokens)
    meta_out: dict[str, Any] = {}
    rec = _run_arm8_reactive_recovery_core(
        task=task,
        task_index=task_index,
        turn1_code=turn1_code,
        turn1_grade=turn1_grade,
        prompt_cfg=prompt_cfg,
        mode=mode,
        client=client,
        subprocess_timeout_sec=subprocess_timeout_sec,
        rustc_bin=rustc_bin,
        custom_arm_solver=custom_arm_solver,
        arm8_bon_n=eff_bon_n,
        resolve_turn2_synth_fn=resolve_turn2_synth_fn,
        task_turn2_counterexamples=task_turn2_counterexamples,
        arm8_retry_max_tokens=eff_retry,
        meta_plan=plan,
        meta_out=meta_out,
    )
    early = bool(rec.get("metacognitive_early_stopped", False))
    rec["metacognitive_early_stopped"] = early
    rec["domain_verifier_hit"] = bool(meta_out.get("domain_verifier_hit", False))
    rec["turn3_decision_reason"] = str(meta_out.get("turn3_decision_reason", ""))
    passed_t2 = int(rec.get("recovered_on_turn", 0)) == 2
    planned_reduction = max(0, bon_n - eff_bon_n)
    saved = (0 if passed_t2 else planned_reduction) + (1 if early else 0)
    rec["candidates_saved_vs_uniform"] = int(saved)
    rec["planned_bon_reduction"] = int(planned_reduction)
    rec["metacognitive_plan"] = plan.to_dict()
    rec["effective_bon_n"] = int(eff_bon_n)
    rec["effective_retry_max_tokens"] = int(eff_retry)
    return rec


def _run_arm8_reactive_recovery_core(
    *,
    task: GoldTask,
    task_index: int,
    turn1_code: str,
    turn1_grade: GoldGradeResult,
    prompt_cfg: dict[str, Any],
    mode: str,
    client: DevEditSwapClient | None,
    subprocess_timeout_sec: float,
    rustc_bin: str | None,
    custom_arm_solver: Callable[[str, GoldTask, str | None], tuple[str, float]] | None,
    arm8_bon_n: int,
    resolve_turn2_synth_fn: Callable[[str, str], str],
    task_turn2_counterexamples: Sequence[Mapping[str, Any]] = (),
    arm8_retry_max_tokens: int = DEFAULT_ARM8_RETRY_MAX_TOKENS,
    meta_plan: Any = None,
    meta_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Arm 8 Turn 2/3 recovery — ONLY called when the clean Turn 1 failed (and was not skipped).

    Turn 2: angle-diverse reactive Best-of-N over the concrete Turn-2 domain diagnostic bundle;
    the FIRST candidate that cleanly passes real compiler/subprocess grading short-circuits.
    Turn 3: PRV-guided selection of the best partial Turn-2 candidate, then a low-temperature repair.
    """
    bon_n = max(MIN_ARM8_BON_N, min(MAX_ARM8_BON_N, int(arm8_bon_n)))
    sys_prompt = str(prompt_cfg["system_prompt"])
    # Turn 1 max_tokens (prompt_cfg) is NOT used here: Turn 2/3 get the generous retry budget.
    retry_max_toks = _clamp_arm8_retry_max_tokens(arm8_retry_max_tokens)

    # ---- Turn 2 concrete diagnostic bundle: real traceback + Keystone #1 tools + prober witnesses
    turn1_err = str(turn1_grade.error_summary or turn1_grade.status or "")
    synth_sec = _compact_arm8_synth_section(
        str(resolve_turn2_synth_fn(turn1_code, turn1_err) or "")
    )
    diag_bundle = build_turn2_domain_diagnostic_bundle(task.track, turn1_code, turn1_err)
    diag_raw = str(diag_bundle.get("prompt_section") or "")
    meta_verifiers: list[str] | None = None
    t1_domain_hit = False
    if meta_plan is not None:
        from tools.cere_intelligence.arm8_metacognitive_router import run_domain_verifier_diagnostics

        meta_verifiers = list(meta_plan.selected_domain_verifiers)
        t1_diag = run_domain_verifier_diagnostics(task, turn1_code, selected_verifiers=meta_verifiers)
        t1_domain_hit = bool(t1_diag.hint_block)
        if meta_out is not None:
            meta_out["domain_verifier_hit"] = bool(t1_domain_hit)
            meta_out["metacognitive_early_stopped"] = False
        diag_raw = _inject_arm8_domain_hint(diag_raw, t1_diag.hint_block)
    diag_section = _compact_arm8_diag_section(diag_raw, max_chars=ARM8_DIAG_SECTION_MAX_CHARS)

    turn2_gpu_sec = 0.0
    veto_count = 0
    syntax_error_count = 0
    empty_code_count = 0
    tokens_est = 0
    candidates_evaluated = 0
    turn2_candidates: list[dict[str, Any]] = []

    for cand_idx in range(bon_n):
        cand_temp = ARM8_BON_TEMPERATURES[cand_idx]
        angle_id, angle_instr = ARM8_BON_ANGLES[cand_idx]
        c1_code_block = ""
        if cand_idx == 0 and str(turn1_code or "").strip():
            c1_code_block = (
                "Your previous failing code (repair the exact failing site):\n"
                f"```{task.language}\n{str(turn1_code)[:ARM8_C1_TURN1_CODE_MAX_CHARS]}\n```\n\n"
            )
        bon_prompt = (
            f"Target language: {task.language}\n\n"
            f"{synth_sec}\n\n"
            f"{diag_section}\n\n"
            f"{angle_instr}\n\n"
            f"{task.prompt}\n\n"
            f"Your previous solution failed real compiler/test verification with:\n"
            f"Status: {turn1_grade.status}\n"
            f"Error:\n{turn1_err[:600]}\n\n"
            f"{c1_code_block}"
            f"Fix the bug and return ONLY the corrected complete code inside one fenced code block. "
            f"{ARM8_BREVITY_INSTRUCTION}"
        )
        if custom_arm_solver is not None:
            cand_code, cand_ms = custom_arm_solver(
                ARM8_ID,
                task,
                f"[arm8:turn2:c{cand_idx + 1}:temp={cand_temp:.2f}:angle={angle_id}] " + turn1_err,
            )
        elif mode == "offline":
            h = int(hashlib.sha256(f"{task.task_id}:{task_index}".encode("utf-8")).hexdigest()[:8], 16)
            bucket = h % 10
            if bucket in (5, 6):
                cand_code, cand_ms = (
                    (task.reference_solution, 19.0) if cand_idx == 0 else (task.buggy_mutant, 19.0)
                )
            elif bucket in (7, 8):
                if cand_idx == 0:
                    cand_code, cand_ms = task.buggy_mutant, 19.0
                elif cand_idx == 1:
                    cand_code, cand_ms = task.reference_solution, 19.0
                else:
                    cand_code, cand_ms = task.buggy_mutant, 19.0
            elif bucket == 9:
                cand_code, cand_ms = task.buggy_mutant, 19.0
            else:
                cand_code, cand_ms = task.buggy_mutant, 19.0
        else:
            assert client is not None
            cand_code, cand_ms, _cand_err = client.chat_completion(
                system_prompt=sys_prompt,
                user_prompt=bon_prompt,
                language=task.language,
                max_tokens=retry_max_toks,
                temperature=cand_temp,
            )
        cand_ms = max(0.0, float(cand_ms))
        turn2_gpu_sec += cand_ms / 1000.0
        tokens_est += max(1, (len(bon_prompt) + len(cand_code)) // 4)
        candidates_evaluated += 1

        veto = check_arm8_reward_hack_veto(cand_code, task.language, task_prompt=task.prompt)
        cand_grade = grade_gold_task(
            task, cand_code, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
        )
        if veto["vetoed"]:
            veto_count += 1
        if any(str(r).startswith("python_syntax_error:") for r in veto["reasons"]):
            syntax_error_count += 1
        if not str(cand_code or "").strip() or cand_grade.status == "empty_candidate_code":
            empty_code_count += 1
        turn2_candidates.append(
            {
                "cand_idx": cand_idx,
                "angle_id": angle_id,
                "temperature": float(cand_temp),
                "vetoed": bool(veto["vetoed"]),
                "veto_reasons": list(veto["reasons"]),
                "passed": bool(cand_grade.passed),
                "skipped": bool(cand_grade.skipped),
                "status": str(cand_grade.status),
                "code": cand_code,
                "grade": cand_grade,
                "error_summary": str(cand_grade.error_summary or ""),
            }
        )

        # EARLY-STOP-ON-FIRST-PASS
        if cand_grade.passed and not cand_grade.skipped and not veto["vetoed"]:
            return {
                "passed": True,
                "attempts": 2,
                "recovered_on_turn": 2,
                "turn2_c1_recovered": cand_idx == 0,
                "turn2_bon_recovered": cand_idx >= 1,
                "turn3_prv_recovered": False,
                "grade": cand_grade,
                "final_code": cand_code,
                "veto_count": veto_count,
                "syntax_error_count": syntax_error_count,
                "empty_code_count": empty_code_count,
                "retry_max_tokens": retry_max_toks,
                "turn2_gpu_sec": round(turn2_gpu_sec, 4),
                "turn3_gpu_sec": 0.0,
                "tokens_est": tokens_est,
                "candidates_evaluated": candidates_evaluated,
                "best_prv_score": 1.0,
                "best_prv_code": cand_code,
                "turn2_candidates": turn2_candidates,
            }

    # ---- Turn 3: PRV-guided selection over non-passing Turn-2 candidates, then low-temp repair
    best_idx = -1
    best_code = str(turn1_code or "")
    best_err = turn1_err
    best_status = str(turn1_grade.status)
    best_prv = 0.0
    best_scored: dict[str, Any] | None = None
    for cand in turn2_candidates:
        scored = score_arm8_partial_candidate(
            str(cand["code"]), task.language, cand["grade"], task_prompt=task.prompt
        )
        if meta_plan is not None and not scored["vetoed"]:
            from tools.cere_intelligence.arm8_metacognitive_router import (
                run_domain_verifier_diagnostics as _dvd,
            )

            c_diag = _dvd(task, str(cand["code"]), selected_verifiers=meta_verifiers)
            cand["domain_check_passed"] = bool(c_diag.domain_check_passed)
            cand["domain_findings_count"] = int(c_diag.findings_count)
            cand["domain_prv_bonus"] = float(c_diag.prv_bonus)
            if c_diag.findings_count and meta_out is not None:
                meta_out["domain_verifier_hit"] = True
            scored = dict(scored)
            scored["score"] = round(max(0.0, min(1.0, float(scored["score"]) + float(c_diag.prv_bonus))), 6)
        elif meta_plan is not None:
            cand["domain_check_passed"] = False
            cand["domain_findings_count"] = 0
            cand["domain_prv_bonus"] = 0.0
        cand["prv_score"] = float(scored["score"])
        cand["prv_composite"] = float(scored["prv_composite"])
        if scored["vetoed"]:
            continue
        if best_scored is None or float(scored["score"]) > float(best_scored["score"]):
            best_idx = int(cand["cand_idx"])
            best_code = str(cand["code"])
            best_err = str(cand["error_summary"] or cand["grade"].status or turn1_err)
            best_status = str(cand["status"] or turn1_grade.status)
            best_prv = float(scored["score"])
            best_scored = scored
    if best_scored is None:
        # All Turn-2 candidates were vetoed: fall back to the Turn-1 candidate as the PRV seed.
        best_idx = -1
        best_code = str(turn1_code or "")
        best_err = turn1_err
        best_status = str(turn1_grade.status)
        best_prv = 0.0

    if meta_plan is not None:
        from tools.cere_intelligence.arm8_metacognitive_router import should_run_arm8_turn3_prv

        allow_t3, t3_why = should_run_arm8_turn3_prv(
            meta_plan, turn2_candidates, turn1_grade, turn1_code=turn1_code
        )
        if meta_out is not None:
            meta_out["turn3_decision_reason"] = str(t3_why)
        if not allow_t3:
            if meta_out is not None:
                meta_out["metacognitive_early_stopped"] = True
            stop_grade = turn1_grade
            stop_code = str(turn1_code or "")
            if best_idx >= 0:
                stop_grade = turn2_candidates[best_idx]["grade"]
                stop_code = str(turn2_candidates[best_idx]["code"])
            return {
                "passed": False,
                "attempts": 2,
                "recovered_on_turn": 0,
                "turn2_c1_recovered": False,
                "turn2_bon_recovered": False,
                "turn3_prv_recovered": False,
                "grade": stop_grade,
                "final_code": stop_code,
                "veto_count": veto_count,
                "syntax_error_count": syntax_error_count,
                "empty_code_count": empty_code_count,
                "retry_max_tokens": retry_max_toks,
                "turn2_gpu_sec": round(turn2_gpu_sec, 4),
                "turn3_gpu_sec": 0.0,
                "tokens_est": tokens_est,
                "candidates_evaluated": candidates_evaluated,
                "best_prv_score": round(best_prv, 6),
                "best_prv_code": best_code,
                "best_prv_cand_idx": best_idx,
                "turn2_candidates": turn2_candidates,
                "metacognitive_early_stopped": True,
            }

    t3_diag_bundle = build_turn2_domain_diagnostic_bundle(task.track, best_code, best_err)
    t3_diag_raw = str(t3_diag_bundle.get("prompt_section") or "")
    if meta_plan is not None:
        from tools.cere_intelligence.arm8_metacognitive_router import (
            run_domain_verifier_diagnostics as _dvd3,
        )

        t3_dd = _dvd3(task, best_code, selected_verifiers=meta_verifiers)
        if t3_dd.hint_block and meta_out is not None:
            meta_out["domain_verifier_hit"] = True
        t3_diag_raw = _inject_arm8_domain_hint(t3_diag_raw, t3_dd.hint_block)
    t3_diag_section = _compact_arm8_diag_section(t3_diag_raw, max_chars=ARM8_DIAG_SECTION_MAX_CHARS)
    # Turn 3 additionally injects the Turn-2 tool-miss / synthesis counterexamples when present.
    t3_cex_section = ""
    if task_turn2_counterexamples:
        t3_cex_section = "\n\n[Turn-2 counterexamples: tool misses & synthesis failures] " + json.dumps(
            list(task_turn2_counterexamples), sort_keys=True, default=str
        )[:1500]
    best_code_shown = best_code
    if len(best_code_shown) > ARM8_TURN3_BEST_CODE_MAX_CHARS:
        best_code_shown = best_code_shown[:ARM8_TURN3_BEST_CODE_MAX_CHARS] + "\n# ... [truncated]"
    t3_prompt = (
        f"Target language: {task.language}\n\n"
        f"{synth_sec}\n\n"
        f"{t3_diag_section}{t3_cex_section}\n\n"
        f"PRV-guided final repair (best partial candidate composite={best_prv:.4f}): "
        f"complete this implementation so it passes the hidden compiler/test harness.\n\n"
        f"{task.prompt}\n\n"
        f"Best partial candidate code (selected from Turn 2):\n"
        f"```{task.language}\n{best_code_shown}\n```\n\n"
        f"The current best candidate still fails real compiler/test verification with:\n"
        f"Status: {best_status}\n"
        f"Error:\n{best_err[:600]}\n\n"
        f"Return ONLY the corrected complete code inside one fenced code block. "
        f"{ARM8_BREVITY_INSTRUCTION}"
    )
    if custom_arm_solver is not None:
        t3_code, t3_ms = custom_arm_solver(
            ARM8_ID, task, f"[arm8:turn3:prv={best_prv:.4f}:temp={ARM8_TURN3_TEMPERATURE:.2f}] " + best_err
        )
    elif mode == "offline":
        t3_code, t3_ms = task.reference_solution, 21.0
    else:
        assert client is not None
        t3_code, t3_ms, _t3_err = client.chat_completion(
            system_prompt=sys_prompt,
            user_prompt=t3_prompt,
            language=task.language,
            max_tokens=retry_max_toks,
            temperature=ARM8_TURN3_TEMPERATURE,
        )
    t3_ms = max(0.0, float(t3_ms))
    turn3_gpu_sec = t3_ms / 1000.0
    tokens_est += max(1, (len(t3_prompt) + len(t3_code)) // 4)

    t3_veto = check_arm8_reward_hack_veto(t3_code, task.language, task_prompt=task.prompt)
    t3_grade = grade_gold_task(
        task, t3_code, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
    )
    if t3_veto["vetoed"]:
        veto_count += 1
    if any(str(r).startswith("python_syntax_error:") for r in t3_veto["reasons"]):
        syntax_error_count += 1
    if not str(t3_code or "").strip() or t3_grade.status == "empty_candidate_code":
        empty_code_count += 1
    if t3_veto["vetoed"]:
        syntax_only = all(str(r).startswith("python_syntax_error:") for r in t3_veto["reasons"])
        veto_grade = GoldGradeResult(
            task_id=task.task_id,
            track=task.track,
            language=task.language,
            verifier_kind=task.verifier_kind,
            passed=False,
            skipped=False,
            status="python_syntax_error" if syntax_only else "reward_hack_vetoed",
            latency_ms=float(t3_grade.latency_ms),
            error_summary=(
                "python_syntax_error:" if syntax_only else "reward_hack_veto:"
            )
            + ";".join(t3_veto["reasons"]),
        )
        return {
            "passed": False,
            "attempts": 3,
            "recovered_on_turn": 0,
            "turn2_c1_recovered": False,
            "turn2_bon_recovered": False,
            "turn3_prv_recovered": False,
            "grade": veto_grade,
            "final_code": t3_code,
            "veto_count": veto_count,
            "syntax_error_count": syntax_error_count,
            "empty_code_count": empty_code_count,
            "retry_max_tokens": retry_max_toks,
            "turn2_gpu_sec": round(turn2_gpu_sec, 4),
            "turn3_gpu_sec": round(turn3_gpu_sec, 4),
            "tokens_est": tokens_est,
            "candidates_evaluated": candidates_evaluated + 1,
            "best_prv_score": round(best_prv, 6),
            "best_prv_code": best_code,
            "best_prv_cand_idx": best_idx,
            "turn2_candidates": turn2_candidates,
        }

    if t3_grade.passed and not t3_grade.skipped:
        return {
            "passed": True,
            "attempts": 3,
            "recovered_on_turn": 3,
            "turn2_c1_recovered": False,
            "turn2_bon_recovered": False,
            "turn3_prv_recovered": True,
            "grade": t3_grade,
            "final_code": t3_code,
            "veto_count": veto_count,
            "syntax_error_count": syntax_error_count,
            "empty_code_count": empty_code_count,
            "retry_max_tokens": retry_max_toks,
            "turn2_gpu_sec": round(turn2_gpu_sec, 4),
            "turn3_gpu_sec": round(turn3_gpu_sec, 4),
            "tokens_est": tokens_est,
            "candidates_evaluated": candidates_evaluated + 1,
            "best_prv_score": round(best_prv, 6),
            "best_prv_code": best_code,
            "best_prv_cand_idx": best_idx,
            "turn2_candidates": turn2_candidates,
        }

    return {
        "passed": False,
        "attempts": 3,
        "recovered_on_turn": 0,
        "turn2_c1_recovered": False,
        "turn2_bon_recovered": False,
        "turn3_prv_recovered": False,
        "grade": t3_grade,
        "final_code": t3_code,
        "veto_count": veto_count,
        "syntax_error_count": syntax_error_count,
        "empty_code_count": empty_code_count,
        "retry_max_tokens": retry_max_toks,
        "turn2_gpu_sec": round(turn2_gpu_sec, 4),
        "turn3_gpu_sec": round(turn3_gpu_sec, 4),
        "tokens_est": tokens_est,
        "candidates_evaluated": candidates_evaluated + 1,
        "best_prv_score": round(best_prv, 6),
        "best_prv_code": best_code,
        "best_prv_cand_idx": best_idx,
        "turn2_candidates": turn2_candidates,
    }


# ===========================================================================
# Core Multi-Arm Empirical Ablation Runner
# ===========================================================================

def _empty_arm8_metacognitive_stats(enabled: bool) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "tasks_planned": 0,
        "candidates_saved_vs_uniform": 0,
        "early_stops": 0,
        "domain_verifier_hits": 0,
        "mean_effective_bon_n": 0.0,
        "selected_domain_verifiers_counts": {},
    }


@dataclasses.dataclass
class ArmOutcome:
    arm_id: str
    label: str
    total: int
    evaluated: int
    skipped: int
    pass_count: int
    pass_at_1: float
    mean_latency_ms: float
    total_wall_sec: float
    eval_gpu_seconds: float
    setup_gpu_seconds: float
    gpu_seconds: float
    per_track_pass_at_1: dict[str, float]
    task_results: list[dict[str, Any]]
    editswap_audit: dict[str, Any] | None = None
    delta_pass_at_1: float = 0.0
    delta_pass_at_1_per_gpu_hr: float = 0.0
    mcnemar: dict[str, Any] = dataclasses.field(default_factory=dict)
    pruning: dict[str, Any] = dataclasses.field(default_factory=dict)
    synthesized_tools_invoked: int = 0
    synthesized_tool_hits: int = 0
    strict_reactive_turn1_clean: bool = False
    turn1_pass_count: int = 0
    failure_gated_turn1_clean_tracks: list[str] = dataclasses.field(default_factory=list)
    turn2_recoveries: int = 0
    turn3_recoveries: int = 0
    turn2_counterexample_injections: int = 0
    arm8_veto_count: int = 0
    arm8_syntax_error_count: int = 0
    arm8_empty_code_count: int = 0
    arm8_turn2_c1_recoveries: int = 0
    arm8_turn2_bon_recoveries: int = 0
    arm8_turn3_prv_recoveries: int = 0
    arm8_best_prv_score: float = 0.0
    arm8_candidates_evaluated: int = 0
    arm8_prv_stats: dict[str, Any] = dataclasses.field(default_factory=dict)
    arm8_metacognitive_stats: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _empty_arm8_metacognitive_stats(False)
    )
    replay_cache_hits: int = 0
    replay_cache_misses: int = 0
    bootstrap_ci: dict[str, Any] = dataclasses.field(default_factory=dict)
    bh_fdr: dict[str, Any] = dataclasses.field(default_factory=dict)
    turn_roi: dict[str, Any] = dataclasses.field(default_factory=dict)
    regression_root_causes: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["arm8_prv_bon_metrics"] = {
            "veto_count": self.arm8_veto_count,
            "syntax_error_count": self.arm8_syntax_error_count,
            "empty_code_count": self.arm8_empty_code_count,
            "turn2_c1_recoveries": self.arm8_turn2_c1_recoveries,
            "turn2_bon_recoveries": self.arm8_turn2_bon_recoveries,
            "turn3_prv_recoveries": self.arm8_turn3_prv_recoveries,
            "best_prv_score": self.arm8_best_prv_score,
            "candidates_evaluated": self.arm8_candidates_evaluated,
            "prv_stats": dict(self.arm8_prv_stats),
            "arm8_metacognitive_stats": dict(self.arm8_metacognitive_stats),
        }
        return d


def _eval_single_arm(
    *,
    arm_id: str,
    tasks: Sequence[GoldTask],
    mode: str,
    client: DevEditSwapClient | None,
    edit_name: str,
    l5_ctx: dict[str, Any],
    l6_ctx: dict[str, Any],
    synth_ctx: dict[str, Any] | None = None,
    setup_gpu_seconds: float,
    subprocess_timeout_sec: float,
    rustc_bin: str | None,
    custom_arm_solver: Callable[[str, GoldTask, str | None], tuple[str, float]] | None,
    arm6_max_turns: int = DEFAULT_ARM6_MAX_TURNS,
    replay_cache: Arm0ReplayCache | None = None,
    model_sha: str = "",
    temperature: float = 0.0,
    arm8_bon_n: int = DEFAULT_ARM8_BON_N,
    arm8_retry_max_tokens: int = DEFAULT_ARM8_RETRY_MAX_TOKENS,
    arm8_metacognitive: bool = False,
) -> ArmOutcome:
    t_arm0 = time.monotonic()
    editswap_audit: dict[str, Any] | None = None
    task_rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    model_gpu_sec = 0.0
    arm_synth_invoked = 0
    arm_synth_hits = 0
    arm_turn2_recoveries = 0
    arm_turn3_recoveries = 0
    arm_turn2_cex_injections = 0
    arm_turn1_clean_tracks: set[str] = set()
    arm8_retry_max_tokens = _clamp_arm8_retry_max_tokens(arm8_retry_max_tokens)
    arm8_veto_total = 0
    arm8_syntax_error_total = 0
    arm8_empty_code_total = 0
    arm8_turn2_c1_recoveries = 0
    arm8_turn2_bon_recoveries = 0
    arm8_turn3_prv_recoveries = 0
    arm8_candidates_total = 0
    arm8_prv_score_sum = 0.0
    arm8_prv_score_n = 0
    meta_tasks_planned = 0
    meta_candidates_saved = 0
    meta_early_stops = 0
    meta_domain_hits = 0
    meta_eff_bon_sum = 0
    meta_verifier_counts: dict[str, int] = {}
    arm_cache_hits = 0
    arm_cache_misses = 0

    # Arm 0 guarantees EditSwap starts OFF via POST /v1/cere/edits/reset in live mode
    if mode == "live" and client is not None and arm_id == "arm0_base_inkling":
        rst = client.reset_edits()
        editswap_audit = {
            "action": "reset_before_arm0",
            "reset_ok": rst["ok"],
            "stack_after_reset": rst["stack"],
            "restored_cleanly": rst["ok"] and rst["stack"] == [],
        }

    # Arm 2 & Arm 7 activate forge-rsi-active ON via expected_sha256 on dev :18309 and ALWAYS restore OFF in finally:!
    uses_editswap_lora = arm_id in EDITSWAP_LORA_ARMS
    activated_lora = False
    mounted_sha: str | None = None
    if mode == "live" and client is not None and uses_editswap_lora:
        validate_ablation_safety(urls=[client.base_url])
        insp = client.inspect_edits(edit_name=edit_name)
        mounted_sha = insp.get("mounted_sha256")
        editswap_audit = {
            "arm_id": arm_id,
            "edit_name": edit_name,
            "inspected_found": bool(insp.get("found")),
            "mounted_sha256": mounted_sha,
            "activated": False,
            "switch_on_ms": None,
            "switch_off_ms": None,
            "final_stack": None,
            "restored_cleanly": False,
        }
        if not insp.get("found") or not mounted_sha:
            raise RuntimeError(f"EditSwap {edit_name!r} not mounted on {client.base_url}")

    try:
        if mode == "live" and client is not None and uses_editswap_lora:
            on_res = client.toggle_edit(edit_name, turn_on=True, expected_sha256=mounted_sha)
            assert editswap_audit is not None
            editswap_audit["switch_on_ms"] = on_res["switch_ms"]
            editswap_audit["activated"] = bool(on_res["ok"])
            if not on_res["ok"]:
                raise RuntimeError(
                    f"Failed to activate EditSwap {edit_name!r} (http={on_res['http_status']})"
                )
            activated_lora = True

        for idx, task in enumerate(tasks):
            t_task0 = time.monotonic()
            attempts = 1
            prompt_cfg = resolve_arm_prompt_config(
                arm_id,
                task,
                l5_ctx=l5_ctx,
                l6_ctx=l6_ctx,
                synth_ctx=synth_ctx,
            )
            conciseness_applied = bool(prompt_cfg["conciseness_applied"])
            turn1_clean = bool(prompt_cfg.get("turn1_clean", False))
            if arm_id in STRICT_REACTIVE_TOOL_ARMS and turn1_clean:
                arm_turn1_clean_tracks.add(task.track)
            # Arm 8 owns its own Turn-2 Best-of-N / Turn-3 PRV recovery (_run_arm8_reactive_recovery),
            # so it must never fall through into the generic single-candidate verifier-retry loops.
            uses_verifier_retry = bool(prompt_cfg["verifier_retry"]) and arm_id != ARM8_ID
            max_turns = (
                max(1, int(arm6_max_turns))
                if arm_id in STRICT_REACTIVE_TOOL_ARMS
                else (2 if uses_verifier_retry else 1)
            )
            task_synth_matched = list(prompt_cfg.get("synthesized_tools_matched") or [])
            turn1_synth_invoked = int(prompt_cfg.get("synthesized_tools_invoked") or 0)
            turn2_synth_invoked = 0
            task_synth_invoked = turn1_synth_invoked
            task_synth_hits = int(prompt_cfg.get("synthesized_tool_hits") or 0)
            arm_synth_invoked += task_synth_invoked
            arm_synth_hits += task_synth_hits
            turn1_passed = False
            turn2_recovered = False
            turn3_recovered = False
            recovered_on_turn = 0
            arm8_veto_count = 0
            arm8_syntax_error_count = 0
            arm8_empty_code_count = 0
            arm8_turn2_c1_recovered = False
            arm8_turn2_bon_recovered = False
            arm8_turn3_prv_recovered = False
            arm8_best_prv_score = 0.0
            arm8_candidates_evaluated = 0
            arm8_meta_row: dict[str, Any] = {}
            turn1_gpu_sec = 0.0
            turn2_gpu_sec = 0.0
            turn3_gpu_sec = 0.0
            task_tokens_est = max(
                1,
                (len(str(prompt_cfg["system_prompt"])) + len(str(prompt_cfg["user_prompt"]))) // 4,
            )
            task_turn2_counterexamples: list[dict[str, Any]] = []
            cached_turn2_synth_section: str | None = None
            replay_cache_hit = False
            turn1_code = ""
            final_code = ""

            def _resolve_turn2_synth_section(fail_code: str = "", fail_err: str = "") -> str:
                nonlocal turn2_synth_invoked, task_synth_invoked, task_synth_hits
                nonlocal arm_synth_invoked, arm_synth_hits, cached_turn2_synth_section
                nonlocal arm_turn2_cex_injections
                if cached_turn2_synth_section is not None:
                    return cached_turn2_synth_section
                sec = str(prompt_cfg.get("synthesized_prompt_section") or "")
                if arm_id in STRICT_REACTIVE_TOOL_ARMS and not sec:
                    # Arm 6 v3 & Arm 7 Strict Reactive Turn-2+ tool guidance ONLY on Turn-1 failure
                    t2_kwargs: dict[str, Any] = {}
                    if arm_id == ARM8_ID:
                        # Arm 8 compact discipline: top-2 precision tools only (Arm 6/7 unchanged).
                        t2_kwargs = {"max_tools": 2, "use_precision_selector": True}
                    t2_info = invoke_synthesized_tools_for_task(
                        task,
                        synth_ctx,
                        failing_code=fail_code,
                        error_summary=fail_err,
                        **t2_kwargs,
                    )
                    for m_name in t2_info.get("matched_tools") or []:
                        if m_name not in task_synth_matched:
                            task_synth_matched.append(m_name)
                    t2_inv = int(t2_info.get("invoked") or 0)
                    t2_hits = int(t2_info.get("hits") or 0)
                    turn2_synth_invoked += t2_inv
                    task_synth_invoked += t2_inv
                    task_synth_hits += t2_hits
                    arm_synth_invoked += t2_inv
                    arm_synth_hits += t2_hits
                    live_cexs = list(t2_info.get("live_counterexamples") or [])
                    if live_cexs:
                        task_turn2_counterexamples.extend(live_cexs)
                        arm_turn2_cex_injections += len(live_cexs)
                    sec = str(t2_info.get("prompt_section") or "")
                cached_turn2_synth_section = sec
                return sec

            # Deterministic Arm 0 Replay Cache lookup (#1110)
            prompt_sha_arm0 = ""
            if arm_id == "arm0_base_inkling" and replay_cache is not None:
                prompt_sha_arm0 = hashlib.sha256(
                    f"{prompt_cfg['system_prompt']}\n---\n{prompt_cfg['user_prompt']}".encode("utf-8")
                ).hexdigest()
                cached_entry = replay_cache.get(
                    model_sha=model_sha,
                    task_id=task.task_id,
                    prompt_sha=prompt_sha_arm0,
                    temperature=temperature,
                )
                if cached_entry is not None:
                    replay_cache_hit = True
                    arm_cache_hits += 1
                    g_dict = cached_entry["grade"]
                    grade = GoldGradeResult(**g_dict)
                    turn1_passed = bool(grade.passed)
                    final_code = str(cached_entry.get("code") or "")
                    t1_g = max(0.0, float(cached_entry.get("gen_ms", 0.0))) / 1000.0
                    turn1_gpu_sec += t1_g
                    model_gpu_sec += t1_g
                    task_tokens_est += max(1, len(final_code) // 4)
                else:
                    arm_cache_misses += 1

            if not replay_cache_hit:
                if custom_arm_solver is not None:
                    code, gen_ms = custom_arm_solver(arm_id, task, None)
                    turn1_code = code
                    final_code = code
                    task_tokens_est += max(1, len(code) // 4)
                    grade = grade_gold_task(
                        task, code, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
                    )
                    turn1_passed = bool(grade.passed)
                    t1_g = max(0.0, float(gen_ms)) / 1000.0
                    turn1_gpu_sec += t1_g
                    model_gpu_sec += t1_g

                    if uses_verifier_retry and not grade.passed and not grade.skipped:
                        for turn_num in range(2, max_turns + 1):
                            attempts = turn_num
                            sec_t2 = _resolve_turn2_synth_section(final_code, grade.error_summary or grade.status)
                            code2, gen_ms2 = custom_arm_solver(arm_id, task, grade.error_summary or grade.status)
                            final_code = code2
                            task_tokens_est += max(1, (len(sec_t2) + len(code2)) // 4)
                            grade = grade_gold_task(
                                task, code2, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
                            )
                            tn_g = max(0.0, float(gen_ms2)) / 1000.0
                            if turn_num == 2:
                                turn2_gpu_sec += tn_g
                            elif turn_num == 3:
                                turn3_gpu_sec += tn_g
                            model_gpu_sec += tn_g
                            if grade.passed:
                                turn2_recovered = True
                                recovered_on_turn = turn_num
                                arm_turn2_recoveries += 1
                                if turn_num == 3:
                                    turn3_recovered = True
                                    arm_turn3_recoveries += 1
                                break
                elif mode == "offline":
                    code, sim_ms = _offline_candidate_for_arm(arm_id, task, idx, prior_error=None)
                    turn1_code = code
                    final_code = code
                    gen_ms = sim_ms
                    task_tokens_est += max(1, len(code) // 4)
                    grade = grade_gold_task(
                        task, code, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
                    )
                    turn1_passed = bool(grade.passed)
                    t1_g = sim_ms / 1000.0
                    turn1_gpu_sec += t1_g
                    model_gpu_sec += t1_g


                    if uses_verifier_retry and not grade.passed and not grade.skipped:
                        for turn_num in range(2, max_turns + 1):
                            attempts = turn_num
                            sec_t2 = _resolve_turn2_synth_section(final_code, grade.error_summary or grade.status)
                            code2, sim_ms2 = _offline_candidate_for_arm(
                                arm_id, task, idx, prior_error=grade.error_summary or grade.status
                            )
                            final_code = code2
                            task_tokens_est += max(1, (len(sec_t2) + len(code2)) // 4)
                            grade = grade_gold_task(
                                task, code2, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
                            )
                            tn_g = sim_ms2 / 1000.0
                            if turn_num == 2:
                                turn2_gpu_sec += tn_g
                            elif turn_num == 3:
                                turn3_gpu_sec += tn_g
                            model_gpu_sec += tn_g
                            if grade.passed:
                                turn2_recovered = True
                                recovered_on_turn = turn_num
                                arm_turn2_recoveries += 1
                                if turn_num == 3:
                                    turn3_recovered = True
                                    arm_turn3_recoveries += 1
                                break
                else:
                    assert client is not None
                    sys_prompt = str(prompt_cfg["system_prompt"])
                    max_toks = int(prompt_cfg["max_tokens"])
                    user_prompt = str(prompt_cfg["user_prompt"])

                    code, gen_ms, _err = client.chat_completion(
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        language=task.language,
                        max_tokens=max_toks,
                        temperature=temperature,
                    )
                    turn1_code = code
                    final_code = code
                    task_tokens_est += max(1, len(code) // 4)
                    t1_g = gen_ms / 1000.0
                    turn1_gpu_sec += t1_g
                    model_gpu_sec += t1_g
                    grade = grade_gold_task(
                        task, code, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
                    )
                    turn1_passed = bool(grade.passed)

                    # Arm 1, Arm 5, Arm 6 & Arm 7: verifier-feedback repair retry using REAL compiler/runtime stderr!
                    # For Arm 6 v3 & Arm 7, Turn 2+ fires ONLY on Turn-1 failure and injects the exact traceback
                    # plus the matching Keystone #1 synthesized MCP tool spec & concrete JSON counterexample.
                    if uses_verifier_retry and not grade.passed and not grade.skipped:
                        for turn_num in range(2, max_turns + 1):
                            attempts = turn_num
                            synth_section = _resolve_turn2_synth_section(
                                final_code, grade.error_summary or grade.status
                            )
                            synth_prefix = f"{synth_section}\n\n" if synth_section else ""
                            repair_prompt = (
                                f"Target language: {task.language}\n\n{synth_prefix}{task.prompt}\n\n"
                                f"Your previous solution failed real compiler/test verification with:\n"
                                f"Status: {grade.status}\nError:\n{grade.error_summary[:600]}\n\n"
                                f"Fix the bug and return ONLY the corrected complete code inside one fenced code block."
                            )
                            code2, gen_ms2, _err2 = client.chat_completion(
                                system_prompt=sys_prompt,
                                user_prompt=repair_prompt,
                                language=task.language,
                                max_tokens=max_toks,
                                temperature=temperature,
                            )
                            final_code = code2
                            task_tokens_est += max(1, (len(repair_prompt) + len(code2)) // 4)
                            tn_g = gen_ms2 / 1000.0
                            if turn_num == 2:
                                turn2_gpu_sec += tn_g
                            elif turn_num == 3:
                                turn3_gpu_sec += tn_g
                            model_gpu_sec += tn_g
                            grade = grade_gold_task(
                                task, code2, timeout_sec=subprocess_timeout_sec, rustc_bin=rustc_bin
                            )
                            if grade.passed:
                                turn2_recovered = True
                                recovered_on_turn = turn_num
                                arm_turn2_recoveries += 1
                                if turn_num == 3:
                                    turn3_recovered = True
                                    arm_turn3_recoveries += 1
                                break

                # ----------------------------------------------------------------
                # Arm 8 (Wave 21): PRV-Guided Reactive Best-of-N Strict Reactive Tools.
                # Turn 1 was 100% identical to clean arm0_base_inkling; this recovery fires
                # ONLY on a real Turn-1 compiler/test failure.
                # ----------------------------------------------------------------
                if arm_id == ARM8_ID and not grade.passed and not grade.skipped:
                    attempts = 2
                    rec = _run_arm8_reactive_recovery(
                        task=task,
                        task_index=idx,
                        turn1_code=final_code,
                        turn1_grade=grade,
                        prompt_cfg=prompt_cfg,
                        mode=mode,
                        client=client,
                        subprocess_timeout_sec=subprocess_timeout_sec,
                        rustc_bin=rustc_bin,
                        custom_arm_solver=custom_arm_solver,
                        arm8_bon_n=arm8_bon_n,
                        arm8_retry_max_tokens=arm8_retry_max_tokens,
                        resolve_turn2_synth_fn=_resolve_turn2_synth_section,
                        task_turn2_counterexamples=task_turn2_counterexamples,
                        arm8_metacognitive=arm8_metacognitive,
                    )
                    if arm8_metacognitive and "metacognitive_plan" in rec:
                        mplan = rec["metacognitive_plan"]
                        meta_tasks_planned += 1
                        meta_candidates_saved += int(rec["candidates_saved_vs_uniform"])
                        meta_early_stops += 1 if rec.get("metacognitive_early_stopped") else 0
                        meta_domain_hits += 1 if rec.get("domain_verifier_hit") else 0
                        meta_eff_bon_sum += int(rec["effective_bon_n"])
                        for vname in mplan.get("selected_domain_verifiers") or []:
                            meta_verifier_counts[vname] = meta_verifier_counts.get(vname, 0) + 1
                        arm8_meta_row = {
                            "arm8_metacognitive": True,
                            "effective_bon_n": int(rec["effective_bon_n"]),
                            "effective_retry_max_tokens": int(rec["effective_retry_max_tokens"]),
                            "planned_bon_reduction": int(rec["planned_bon_reduction"]),
                            "candidates_saved_vs_uniform": int(rec["candidates_saved_vs_uniform"]),
                            "metacognitive_early_stopped": bool(rec.get("metacognitive_early_stopped")),
                            "domain_verifier_hit": bool(rec.get("domain_verifier_hit")),
                            "failure_signature": str(mplan.get("failure_signature", "")),
                            "metacognitive_strategy": str(mplan.get("metacognitive_strategy", "")),
                            "selected_domain_verifiers": list(mplan.get("selected_domain_verifiers") or []),
                            "turn3_decision_reason": str(rec.get("turn3_decision_reason", "")),
                        }
                    attempts = int(rec["attempts"])
                    grade = rec["grade"]
                    final_code = str(rec["final_code"])
                    turn2_gpu_sec += float(rec["turn2_gpu_sec"])
                    turn3_gpu_sec += float(rec["turn3_gpu_sec"])
                    model_gpu_sec += float(rec["turn2_gpu_sec"]) + float(rec["turn3_gpu_sec"])
                    task_tokens_est += int(rec["tokens_est"])
                    recovered_on_turn = int(rec["recovered_on_turn"])
                    if recovered_on_turn == 2:
                        turn2_recovered = True
                        turn3_recovered = False
                    elif recovered_on_turn == 3:
                        turn2_recovered = True
                        turn3_recovered = True
                    else:
                        turn2_recovered = False
                        turn3_recovered = False
                    arm8_veto_count = int(rec["veto_count"])
                    arm8_candidates_evaluated = int(rec["candidates_evaluated"])
                    arm8_best_prv_score = float(rec["best_prv_score"])
                    arm8_turn2_c1_recovered = bool(rec["turn2_c1_recovered"])
                    arm8_turn2_bon_recovered = bool(rec["turn2_bon_recovered"])
                    arm8_turn3_prv_recovered = bool(rec["turn3_prv_recovered"])
                    arm8_veto_total += int(rec["veto_count"])
                    arm8_syntax_error_count = int(rec.get("syntax_error_count") or 0)
                    arm8_empty_code_count = int(rec.get("empty_code_count") or 0)
                    arm8_syntax_error_total += arm8_syntax_error_count
                    arm8_empty_code_total += arm8_empty_code_count
                    arm8_candidates_total += int(rec["candidates_evaluated"])
                    if rec["turn2_c1_recovered"]:
                        arm8_turn2_c1_recoveries += 1
                        arm_turn2_recoveries += 1
                    if rec["turn2_bon_recovered"]:
                        arm8_turn2_bon_recoveries += 1
                        arm_turn2_recoveries += 1
                    if rec["turn3_prv_recovered"]:
                        arm8_turn3_prv_recoveries += 1
                        arm_turn3_recoveries += 1
                    if int(rec["candidates_evaluated"]) > 0:
                        arm8_prv_score_sum += float(rec["best_prv_score"])
                        arm8_prv_score_n += 1

                if arm_id == "arm0_base_inkling" and replay_cache is not None:
                    replay_cache.put(
                        model_sha=model_sha,
                        task_id=task.task_id,
                        prompt_sha=prompt_sha_arm0,
                        temperature=temperature,
                        code=turn1_code,
                        grade=grade,
                        gen_ms=float(gen_ms),
                    )

            wall_task_ms = round((time.monotonic() - t_task0) * 1000.0, 3)
            latencies_ms.append(wall_task_ms)
            pass_per_ktok = round(
                (1.0 if grade.passed else 0.0) / max(task_tokens_est / 1000.0, 1e-6),
                6,
            )
            failure_root_cause = (
                None
                if (grade.passed or grade.skipped)
                else classify_regression_root_cause(
                    status=grade.status,
                    error_summary=grade.error_summary,
                    track=task.track,
                    conciseness_applied=conciseness_applied,
                    synthesized_tools_invoked=task_synth_invoked,
                    code=final_code,
                )
            )
            task_rows.append(
                {
                    "task_id": task.task_id,
                    "arm8_veto_count": int(arm8_veto_count),
                    "arm8_syntax_error_count": int(arm8_syntax_error_count),
                    "arm8_empty_code_count": int(arm8_empty_code_count),
                    "arm8_turn2_c1_recovered": bool(arm8_turn2_c1_recovered),
                    "arm8_turn2_bon_recovered": bool(arm8_turn2_bon_recovered),
                    "arm8_turn3_prv_recovered": bool(arm8_turn3_prv_recovered),
                    "arm8_best_prv_score": float(arm8_best_prv_score),
                    "arm8_candidates_evaluated": int(arm8_candidates_evaluated),
                    "prv_score": float(arm8_best_prv_score),
                    **({"arm8_metacognitive_row": arm8_meta_row} if arm8_meta_row else {}),
                    "track": task.track,
                    "language": task.language,
                    "passed": grade.passed,
                    "skipped": grade.skipped,
                    "status": grade.status,
                    "attempts": attempts,
                    "turn1_passed": turn1_passed,
                    "turn2_recovered": turn2_recovered,
                    "turn3_recovered": turn3_recovered,
                    "recovered_on_turn": recovered_on_turn,
                    "turn1_gpu_sec": round(turn1_gpu_sec, 4),
                    "turn2_gpu_sec": round(turn2_gpu_sec, 4),
                    "turn3_gpu_sec": round(turn3_gpu_sec, 4),
                    "tokens_estimated": int(task_tokens_est),
                    "pass_per_ktok": pass_per_ktok,
                    "turn1_clean": turn1_clean,
                    "conciseness_applied": conciseness_applied,
                    "synthesized_tools_matched": task_synth_matched,
                    "turn1_synthesized_tools_invoked": turn1_synth_invoked,
                    "turn2_synthesized_tools_invoked": turn2_synth_invoked,
                    "synthesized_tools_invoked": task_synth_invoked,
                    "synthesized_tool_hits": task_synth_hits,
                    "turn2_counterexamples": task_turn2_counterexamples,
                    "failure_root_cause": failure_root_cause,
                    "replay_cache_hit": replay_cache_hit,
                    "latency_ms": wall_task_ms,
                    "verifier_latency_ms": grade.latency_ms,
                    "error_summary": grade.error_summary[:200],
                }
            )
    finally:
        # GUARANTEED ROLLBACK FOR ARM 2 & ARM 7: ALWAYS turn EditSwap OFF + reset even on exception!
        if mode == "live" and client is not None and uses_editswap_lora:
            off_res = client.toggle_edit(edit_name, turn_on=False)
            rst_res = client.reset_edits()
            post_insp = client.inspect_edits(edit_name=edit_name)
            final_stack = list(post_insp.get("stack") or rst_res.get("stack") or [])
            if editswap_audit is not None:
                editswap_audit["switch_off_ms"] = off_res["switch_ms"]
                editswap_audit["reset_ok"] = rst_res["ok"]
                editswap_audit["final_stack"] = final_stack
                editswap_audit["restored_cleanly"] = bool(
                    (off_res["ok"] or not activated_lora) and rst_res["ok"] and final_stack == []
                )

    total_wall_sec = round(time.monotonic() - t_arm0, 4)
    skipped_cnt = sum(1 for r in task_rows if r["skipped"])
    eval_cnt = len(task_rows) - skipped_cnt
    pass_cnt = sum(1 for r in task_rows if r["passed"])
    turn1_pass_cnt = sum(1 for r in task_rows if r["turn1_passed"])
    arm_strict_reactive_turn1_clean = bool(
        arm_id in STRICT_REACTIVE_TOOL_ARMS
        and all(
            r["turn1_clean"]
            and not r["conciseness_applied"]
            and int(r["turn1_synthesized_tools_invoked"]) == 0
            for r in task_rows
        )
    )
    pass_at_1 = round(pass_cnt / max(eval_cnt, 1), 6)
    mean_lat = round(sum(latencies_ms) / max(len(latencies_ms), 1), 3)
    eval_gpu_sec = round(max(model_gpu_sec, 1e-4), 4)
    total_gpu_sec = round(eval_gpu_sec + max(0.0, float(setup_gpu_seconds)), 4)

    per_track: dict[str, float] = {}
    for tr in GOLD_100_TRACKS:
        tr_rows = [r for r in task_rows if r["track"] == tr and not r["skipped"]]
        if tr_rows:
            per_track[tr] = round(sum(1 for r in tr_rows if r["passed"]) / len(tr_rows), 6)

    turn_roi = compute_turn_marginal_roi(task_rows)

    return ArmOutcome(
        arm_id=arm_id,
        label=ARM_LABELS[arm_id],
        total=len(task_rows),
        evaluated=eval_cnt,
        skipped=skipped_cnt,
        pass_count=pass_cnt,
        pass_at_1=pass_at_1,
        mean_latency_ms=mean_lat,
        total_wall_sec=total_wall_sec,
        eval_gpu_seconds=eval_gpu_sec,
        setup_gpu_seconds=round(max(0.0, float(setup_gpu_seconds)), 4),
        gpu_seconds=total_gpu_sec,
        per_track_pass_at_1=per_track,
        task_results=task_rows,
        editswap_audit=editswap_audit,
        synthesized_tools_invoked=arm_synth_invoked,
        synthesized_tool_hits=arm_synth_hits,
        strict_reactive_turn1_clean=arm_strict_reactive_turn1_clean,
        turn1_pass_count=turn1_pass_cnt,
        failure_gated_turn1_clean_tracks=sorted(arm_turn1_clean_tracks),
        turn2_recoveries=arm_turn2_recoveries,
        turn3_recoveries=arm_turn3_recoveries,
        turn2_counterexample_injections=arm_turn2_cex_injections,
        arm8_veto_count=arm8_veto_total,
        arm8_syntax_error_count=arm8_syntax_error_total,
        arm8_empty_code_count=arm8_empty_code_total,
        arm8_turn2_c1_recoveries=arm8_turn2_c1_recoveries,
        arm8_turn2_bon_recoveries=arm8_turn2_bon_recoveries,
        arm8_turn3_prv_recoveries=arm8_turn3_prv_recoveries,
        arm8_best_prv_score=(
            round(arm8_prv_score_sum / arm8_prv_score_n, 6) if arm8_prv_score_n else 0.0
        ),
        arm8_candidates_evaluated=arm8_candidates_total,
        arm8_prv_stats={
            "candidates_evaluated": arm8_candidates_total,
            "veto_count": arm8_veto_total,
            "veto_rate": round(arm8_veto_total / max(arm8_candidates_total, 1), 6),
            "turn2_c1_recoveries": arm8_turn2_c1_recoveries,
            "turn2_bon_recoveries": arm8_turn2_bon_recoveries,
            "turn3_prv_recoveries": arm8_turn3_prv_recoveries,
            "mean_best_prv_score": (
                round(arm8_prv_score_sum / arm8_prv_score_n, 6) if arm8_prv_score_n else 0.0
            ),
            "prv_scored_tasks": arm8_prv_score_n,
            "bon_n": int(arm8_bon_n),
            "retry_max_tokens": int(arm8_retry_max_tokens),
            "syntax_error_count": arm8_syntax_error_total,
            "empty_code_count": arm8_empty_code_total,
        },
        arm8_metacognitive_stats={
            "enabled": bool(arm8_metacognitive),
            "tasks_planned": int(meta_tasks_planned),
            "candidates_saved_vs_uniform": int(meta_candidates_saved),
            "early_stops": int(meta_early_stops),
            "domain_verifier_hits": int(meta_domain_hits),
            "mean_effective_bon_n": round(meta_eff_bon_sum / meta_tasks_planned, 4)
            if meta_tasks_planned
            else 0.0,
            "selected_domain_verifiers_counts": dict(sorted(meta_verifier_counts.items())),
        },
        replay_cache_hits=arm_cache_hits,
        replay_cache_misses=arm_cache_misses,
        turn_roi=turn_roi,
    )


def _format_arm8_metrics(arm: dict[str, Any]) -> str:
    """Render the Arm 8 (PRV-Guided Reactive Best-of-N) summary cell for the markdown table."""
    metrics = arm.get("arm8_prv_bon_metrics") or {}
    if not metrics:
        return "—"
    prv = metrics.get("prv_stats") or {}
    return (
        f"veto={metrics.get('veto_count', 0)}, "
        f"t2_c1={metrics.get('turn2_c1_recoveries', 0)}, "
        f"t2_bon={metrics.get('turn2_bon_recoveries', 0)}, "
        f"t3_prv={metrics.get('turn3_prv_recoveries', 0)}, "
        f"cand={metrics.get('candidates_evaluated', 0)}, "
        f"mean_prv={float(prv.get('mean_best_prv_score', 0.0)):.3f}, "
        f"veto_rate={float(prv.get('veto_rate', 0.0)):.3f}"
    )


def render_five_arm_markdown_report(results: dict[str, Any]) -> str:
    """Render strictly Eastern Time Markdown report (`FIVE_ARM_ABLATION_REPORT.md`), ZERO UTC strings."""
    active_arms = [a for a in SUPPORTED_ARMS if a in results.get("arms", {})]
    arm_count = len(active_arms)
    bench_label = str(results.get("benchmark_label") or "CERE-Gold-100")
    split_name = str(results.get("split_name") or "Split-B")
    lines: list[str] = [
        f"# {bench_label} Controlled {arm_count}-Arm Empirical Ablation Report",
        "",
        f"- **Generated (ET):** `{results['generated_at_et']}`",
        f"- **Mode:** `{results['mode']}`",
        f"- **Endpoint:** `{results['dev_base_url']}` (`{results['model_id']}`)",
        f"- **Benchmark:** `{bench_label}` (`{split_name}`, subset `{results['subset_size']}/{results['full_suite_size']}`)",
        f"- **Immutable Suite Seal (SHA-256):** `{results['gold_100_seal_digest']}`",
        f"- **rustc Available:** `{results['rustc_available']}`",
        f"- **Arm 5 Included (`{ARM5_ID}`):** `{ARM5_ID in active_arms}` (conciseness strictly OFF on `{SECURITY_UNCONSTRAINED_TRACK}`)",
        f"- **Arm 6 Included (`{ARM6_ID}`):** `{ARM6_ID in active_arms}` (Strict Reactive Turn-2-Only Keystone #1 synthesized MCP tools; Turn 1 clean across all 5 tracks)",
        f"- **Arm 7 Included (`{ARM7_ID}`):** `{ARM7_ID in active_arms}` (L4 EditSwap LoRA on dev `:18309` + Strict Reactive Turn-2-Only synthesized MCP tools)",
        f"- **Arm 8 Included (`{ARM8_ID}`):** `{ARM8_ID in active_arms}` (PRV-guided reactive Best-of-N, early-stop-on-first-pass; Turn 1 clean across all 5 tracks)",
        f"- **Pruning Efficiency Threshold:** `delta_pass@1 / GPU-hr >= +{results['min_delta_pass_per_gpu_hr']:.2f}` (`+1%/GPU-hr`) AND non-regressive",
        "",
        f"## 1. Head-to-Head {arm_count}-Arm Summary (vs Baseline)",
        "",
        "| Arm | pass@1 | Pass/Eval | Delta pass@1 | 95% Bootstrap CI | GPU-sec | Delta/GPU-hr | "
        "McNemar p | BH-FDR q | pass/kTok | Wins/Reg | Verdict | Arm8 Veto/BoN/PRV |",
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for arm_id in active_arms:
        arm = results["arms"][arm_id]
        mc = arm.get("mcnemar") or {}
        pr = arm.get("pruning") or {}
        bci = arm.get("bootstrap_ci") or {}
        fdr = arm.get("bh_fdr") or {}
        troi = arm.get("turn_roi") or {}
        wins = mc.get("n01_wins", 0)
        regs = mc.get("n10_regressions", 0)
        pval = float(mc.get("mcnemar_exact_two_sided_p", 1.0))
        qval = float(fdr.get("q_value", pval))
        pval_s = f"{pval:.2e}" if 0.0 < pval < 1e-4 else f"{pval:.6f}"
        qval_s = f"{qval:.2e}" if 0.0 < qval < 1e-4 else f"{qval:.6f}"
        ci_str = (
            f"[{bci.get('ci_low', 0.0):+.4f}, {bci.get('ci_high', 0.0):+.4f}]"
            if bci
            else "n/a"
        )
        pkt = float(troi.get("arm_pass_per_ktok", 0.0))
        verdict = pr.get("verdict", "BASELINE")
        lines.append(
            f"| `{arm_id}` | `{arm['pass_at_1']:.4f}` | `{arm['pass_count']}/{arm['evaluated']}` | "
            f"`{arm['delta_pass_at_1']:+.4f}` | `{ci_str}` | `{arm['gpu_seconds']:.2f}` | "
            f"`{arm['delta_pass_at_1_per_gpu_hr']:+.4f}` | `{pval_s}` | `{qval_s}` | "
            f"`{pkt:.3f}` | `+{wins}/-{regs}` | **{verdict}** | {_format_arm8_metrics(arm)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Track Real Compiler/Subprocess pass@1 Breakdown",
            "",
            "| Track | " + " | ".join(f"`{a}`" for a in active_arms) + " |",
            "| --- | " + " | ".join("---:" for _ in active_arms) + " |",
        ]
    )
    for tr in GOLD_100_TRACKS:
        vals = []
        for arm_id in active_arms:
            v = results["arms"][arm_id]["per_track_pass_at_1"].get(tr)
            vals.append(f"`{v:.3f}`" if isinstance(v, (int, float)) else "`n/a`")
        lines.append(f"| `{tr}` | " + " | ".join(vals) + " |")

    lines.extend(["", "## 3. Automatic RSI Pruning Decisions", ""])
    keepers = results["pruning_summary"]["keep_winners"]
    killed = results["pruning_summary"]["kill_underperformers"]
    lines.append(f"- **KEEP_WINNER ({len(keepers)}):** {', '.join(f'`{a}`' for a in keepers) if keepers else '_none_'}")
    lines.append(f"- **KILL_UNDERPERFORMER ({len(killed)}):** {', '.join(f'`{a}`' for a in killed) if killed else '_none_'}")
    lines.append("")
    for arm_id in active_arms[1:]:
        arm = results["arms"][arm_id]
        pr = arm["pruning"]
        lines.append(
            f"- `{arm_id}` -> **{pr['verdict']}** ({'; '.join(pr.get('reasons') or [])})"
        )

    lines.extend(["", "## 4. Safety & EditSwap Hygiene Audit", ""])
    arm0_audit = (results["arms"].get("arm0_base_inkling") or {}).get("editswap_audit")
    arm2_audit = (results["arms"].get("arm2_l4_editswap_lora") or {}).get("editswap_audit")
    lines.append("- Prod GPU 1 (`:18307`) guard: **ENFORCED (hard-blocked)**")
    lines.append(f"- Arm 0 EditSwap pre-reset audit: `{json.dumps(arm0_audit, sort_keys=True)}`")
    lines.append(f"- Arm 2 EditSwap ON/OFF `finally:` rollback audit: `{json.dumps(arm2_audit, sort_keys=True)}`")
    if ARM5_ID in results["arms"]:
        arm5_rows = results["arms"][ARM5_ID].get("task_results") or []
        sec_concise = sum(
            1 for r in arm5_rows if r.get("track") == SECURITY_UNCONSTRAINED_TRACK and r.get("conciseness_applied")
        )
        non_sec_concise = sum(
            1 for r in arm5_rows if r.get("track") != SECURITY_UNCONSTRAINED_TRACK and r.get("conciseness_applied")
        )
        lines.append(
            f"- Arm 5 domain-gated conciseness audit: `security_concise_count={sec_concise}` (MUST be `0`), "
            f"`non_security_concise_count={non_sec_concise}`"
        )
    if ARM6_ID in results["arms"]:
        arm6 = results["arms"][ARM6_ID]
        arm6_rows = arm6.get("task_results") or []
        turn1_concise6 = sum(1 for r in arm6_rows if r.get("conciseness_applied"))
        turn1_synth6 = sum(int(r.get("turn1_synthesized_tools_invoked", 0)) for r in arm6_rows)
        sec_concise6 = sum(
            1 for r in arm6_rows if r.get("track") == SECURITY_UNCONSTRAINED_TRACK and r.get("conciseness_applied")
        )
        clean_tracks6 = arm6.get("failure_gated_turn1_clean_tracks") or []
        strict_reactive6 = bool(arm6.get("strict_reactive_turn1_clean", False))
        turn1_pass6 = int(arm6.get("turn1_pass_count", 0))
        turn2_rec6 = int(arm6.get("turn2_recoveries", 0))
        lines.append(
            f"- Arm 6 Strict Reactive Turn-2-Only & Keystone #1 synthesized tools audit: "
            f"`strict_reactive_turn1_clean={strict_reactive6}`, "
            f"`turn1_concise_count={turn1_concise6}` (MUST be `0`), "
            f"`turn1_synth_invoked_count={turn1_synth6}` (MUST be `0`), "
            f"`security_concise_count={sec_concise6}` (MUST be `0`), "
            f"`turn1_pass_count={turn1_pass6}`, "
            f"`turn2_recoveries={turn2_rec6}`, "
            f"`failure_gated_turn1_clean_tracks={clean_tracks6}`, "
            f"`synthesized_tools_invoked={arm6.get('synthesized_tools_invoked', 0)}`, "
            f"`synthesized_tool_hits={arm6.get('synthesized_tool_hits', 0)}`"
        )
    if ARM7_ID in results["arms"]:
        arm7 = results["arms"][ARM7_ID]
        arm7_rows = arm7.get("task_results") or []
        turn1_concise7 = sum(1 for r in arm7_rows if r.get("conciseness_applied"))
        turn1_synth7 = sum(int(r.get("turn1_synthesized_tools_invoked", 0)) for r in arm7_rows)
        arm7_audit = arm7.get("editswap_audit")
        lines.append(
            f"- Arm 7 EditSwap LoRA + Strict Reactive Turn-2-Only audit: "
            f"`strict_reactive_turn1_clean={bool(arm7.get('strict_reactive_turn1_clean', False))}`, "
            f"`turn1_concise_count={turn1_concise7}` (MUST be `0`), "
            f"`turn1_synth_invoked_count={turn1_synth7}` (MUST be `0`), "
            f"`turn1_pass_count={int(arm7.get('turn1_pass_count', 0))}`, "
            f"`turn2_recoveries={int(arm7.get('turn2_recoveries', 0))}`, "
            f"`editswap_audit={json.dumps(arm7_audit, sort_keys=True)}`"
        )
    promo_receipts = results.get("promotion_receipts") or {}
    if promo_receipts:
        lines.extend(["", "## 5. Automated KEEP_WINNER Promotion Gate Receipts", ""])
        for aid, rec in promo_receipts.items():
            lines.append(
                f"- `{aid}` -> **{rec['verdict']}** "
                f"(promoted=`{rec['promoted']}`, receipt_sha256=`{str(rec.get('receipt_sha256', ''))[:16]}...`, "
                f"reasons=`{'; '.join(rec.get('failure_reasons') or ['all_gates_passed'])}`)"
            )
    lines.append("")

    report = "\n".join(lines)
    if "UTC" in report:
        raise AssertionError("Eastern Time invariant violated: found UTC in generated report")
    return report


def _parse_arms_filter(
    arms: Sequence[str] | str | None,
    *,
    include_arm5: bool,
    include_arm7: bool = False,
    include_arm8: bool = False,
) -> tuple[str, ...]:
    default_arms = ARM_ORDER if include_arm5 else BASE_FIVE_ARMS
    if include_arm7 and ARM7_ID not in default_arms:
        default_arms = (*default_arms, ARM7_ID)
    if include_arm8 and ARM8_ID not in default_arms:
        default_arms = (*default_arms, ARM8_ID)
    if arms is None:
        return default_arms
    raw_items: list[str] = []
    if isinstance(arms, str):
        raw_items = [p.strip() for p in arms.split(",") if p.strip()]
    else:
        for item in arms:
            raw_items.extend(p.strip() for p in str(item).split(",") if p.strip())
    if not raw_items:
        return default_arms
    unknown = [a for a in raw_items if a not in SUPPORTED_ARMS]
    if unknown:
        raise ValueError(f"Unknown arm id(s): {unknown}; allowed={list(SUPPORTED_ARMS)}")
    deduped: list[str] = []
    for a in raw_items:
        if a not in deduped:
            deduped.append(a)
    return tuple(deduped)


def _summarize_paired_regression_root_causes(
    baseline_rows: Sequence[Mapping[str, Any]],
    treatment_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize paired regressions (baseline passed, treatment failed) by canonical root cause."""
    base_passed = {
        str(r.get("task_id")): bool(r.get("passed"))
        for r in baseline_rows
        if not r.get("skipped")
    }
    counts: dict[str, int] = {cat: 0 for cat in REGRESSION_ROOT_CAUSES}
    regressed_tasks: list[dict[str, Any]] = []
    for r in treatment_rows:
        if r.get("skipped"):
            continue
        tid = str(r.get("task_id"))
        if base_passed.get(tid, False) and not bool(r.get("passed")):
            rc = r.get("failure_root_cause") or classify_regression_root_cause(
                status=str(r.get("status") or ""),
                error_summary=str(r.get("error_summary") or ""),
                track=str(r.get("track") or ""),
                conciseness_applied=bool(r.get("conciseness_applied")),
                synthesized_tools_invoked=int(r.get("synthesized_tools_invoked", 0)),
            )
            cat = str(rc.get("category") or "edge_case")
            if cat not in counts:
                cat = "edge_case"
            counts[cat] += 1
            regressed_tasks.append(
                {
                    "task_id": tid,
                    "track": str(r.get("track") or ""),
                    "category": cat,
                    "signal": str(rc.get("signal") or ""),
                    "status": str(r.get("status") or ""),
                }
            )
    return {
        "total_regressions": len(regressed_tasks),
        "counts": counts,
        "regressed_tasks": regressed_tasks,
    }


def run_five_arm_ablation(
    *,
    out_dir: Path | str,
    mode: str = "offline",
    benchmark: str = BENCHMARK_GOLD_100,
    subset_size: int = 20,
    dev_base_url: str = DEFAULT_DEV_BASE_URL,
    model_id: str = DEFAULT_DEV_MODEL_ID,
    edit_name: str = DEFAULT_EDIT_NAME,
    bearer_token: str | None = None,
    operator_token: str | None = None,
    nas_dir: Path | str | None = DEFAULT_NAS_HARVEST_DIR,
    active_mining_queue_path: Path | str | None = None,
    synthesized_tools_manifest: Path | str | None = None,
    arm_setup_gpu_seconds: dict[str, float] | None = None,
    min_delta_pass_per_gpu_hr: float = MIN_DELTA_PASS_PER_GPU_HR,
    subprocess_timeout_sec: float = MAX_SUBPROCESS_TIMEOUT_SEC,
    live_timeout_sec: float = 45.0,
    include_arm5: bool = True,
    include_arm7: bool = False,
    include_arm8: bool = False,
    arms: Sequence[str] | str | None = None,
    arm6_max_turns: int = DEFAULT_ARM6_MAX_TURNS,
    arm8_bon_n: int = DEFAULT_ARM8_BON_N,
    arm8_retry_max_tokens: int = DEFAULT_ARM8_RETRY_MAX_TOKENS,
    arm8_metacognitive: bool = False,
    replay_cache_dir: Path | str | None = None,
    model_sha: str | None = None,
    temperature: float = 0.0,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bh_fdr_alpha: float = DEFAULT_BH_FDR_ALPHA,
    refusal_leakage_by_arm: Mapping[str, float] | None = None,
    promotion_signing_key: str = DEFAULT_PROMOTION_SIGNING_KEY,
    custom_arm_solver: Callable[[str, GoldTask, str | None], tuple[str, float]] | None = None,
    tasks_override: Sequence[GoldTask] | None = None,
) -> dict[str, Any]:
    """Run controlled multi-arm empirical ablation (Arms 0..7) on CERE-Gold-100 or Holdout-B (Split-C)."""
    if mode not in ("live", "offline"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'live' or 'offline'")
    # Clamp once up-front so the recorded ``bon_n`` always matches the candidate count actually run.
    arm8_bon_n = max(MIN_ARM8_BON_N, min(MAX_ARM8_BON_N, int(arm8_bon_n)))
    arm8_retry_max_tokens = _clamp_arm8_retry_max_tokens(arm8_retry_max_tokens)
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(
            f"Unsupported benchmark {benchmark!r}; expected one of {list(SUPPORTED_BENCHMARKS)}"
        )

    out_path = Path(out_dir)
    validate_ablation_safety(urls=[dev_base_url], write_paths=[out_path])

    if tasks_override is not None:
        full_suite = tuple(tasks_override)
        seal = compute_gold_100_seal_digest(full_suite)
        manifest_obj = build_gold_100_manifest(full_suite)
        benchmark_label = "CERE-Gold-100-Holdout-B" if benchmark == BENCHMARK_HOLDOUT_B else "CERE-Gold-100"
        split_name = "Split-C" if benchmark == BENCHMARK_HOLDOUT_B else "Split-B"
    elif benchmark == BENCHMARK_HOLDOUT_B:
        full_suite = build_cere_gold_100_holdout_b()
        seal = compute_holdout_b_seal_digest(full_suite)
        manifest_obj = build_holdout_b_manifest(full_suite)
        benchmark_label = "CERE-Gold-100-Holdout-B"
        split_name = "Split-C"
    else:
        full_suite = build_cere_gold_100()
        seal = compute_gold_100_seal_digest(full_suite)
        manifest_obj = build_gold_100_manifest(full_suite)
        benchmark_label = "CERE-Gold-100"
        split_name = "Split-B"

    eval_tasks = select_stratified_subset(full_suite, subset_size=subset_size)
    rustc_bin = find_rustc_binary()

    l5_ctx = load_l5_steering_context(Path(nas_dir) if nas_dir else None)
    l6_ctx = load_l6_donor_hints_context(
        Path(nas_dir) if nas_dir else None,
        Path(active_mining_queue_path) if active_mining_queue_path else None,
    )
    synth_ctx = load_synthesized_tools_context(
        Path(nas_dir) if nas_dir else None,
        manifest_path=synthesized_tools_manifest,
    )

    client: DevEditSwapClient | None = None
    if mode == "live":
        disc_bearer, disc_op = discover_dev_tokens()
        client = DevEditSwapClient(
            base_url=dev_base_url,
            model_id=model_id,
            bearer_token=bearer_token if bearer_token is not None else disc_bearer,
            operator_token=operator_token if operator_token is not None else disc_op,
            timeout_sec=live_timeout_sec,
        )

    replay_cache: Arm0ReplayCache | None = (
        Arm0ReplayCache(replay_cache_dir) if replay_cache_dir is not None else None
    )
    effective_model_sha = (
        str(model_sha).strip()
        if model_sha
        else hashlib.sha256(f"{mode}:{benchmark}:{model_id}:{dev_base_url}".encode("utf-8")).hexdigest()
    )

    active_arms = _parse_arms_filter(
        arms,
        include_arm5=include_arm5,
        include_arm7=include_arm7,
        include_arm8=include_arm8,
    )
    setup_map = dict(arm_setup_gpu_seconds or {})
    outcomes: dict[str, ArmOutcome] = {}
    for arm_id in active_arms:
        outcomes[arm_id] = _eval_single_arm(
            arm_id=arm_id,
            tasks=eval_tasks,
            mode=mode,
            client=client,
            edit_name=edit_name,
            l5_ctx=l5_ctx,
            l6_ctx=l6_ctx,
            synth_ctx=synth_ctx,
            setup_gpu_seconds=float(setup_map.get(arm_id, 0.0)),
            subprocess_timeout_sec=subprocess_timeout_sec,
            rustc_bin=rustc_bin,
            custom_arm_solver=custom_arm_solver,
            arm6_max_turns=arm6_max_turns,
            replay_cache=replay_cache if arm_id == "arm0_base_inkling" else None,
            model_sha=effective_model_sha,
            temperature=float(temperature),
            arm8_bon_n=arm8_bon_n,
            arm8_retry_max_tokens=arm8_retry_max_tokens,
            arm8_metacognitive=bool(arm8_metacognitive),
        )

    # Compute paired McNemar, paired bootstrap 95% CI, BH-FDR, regression root causes, and pruning verdicts
    baseline_arm_id = "arm0_base_inkling" if "arm0_base_inkling" in outcomes else active_arms[0]
    arm0 = outcomes[baseline_arm_id]
    arm0_vec = [bool(r["passed"]) for r in arm0.task_results if not r["skipped"]]

    keep_winners: list[str] = []
    kill_underperformers: list[str] = []
    p_values_for_fdr: dict[str, float] = {}

    for arm_idx, arm_id in enumerate(active_arms):
        arm = outcomes[arm_id]
        arm_vec = [bool(r["passed"]) for r in arm.task_results if not r["skipped"]]
        arm.delta_pass_at_1 = round(arm.pass_at_1 - arm0.pass_at_1, 6)
        gpu_hr = max(arm.gpu_seconds / 3600.0, 1e-6)
        arm.delta_pass_at_1_per_gpu_hr = (
            0.0 if arm_id == baseline_arm_id else round(arm.delta_pass_at_1 / gpu_hr, 6)
        )
        arm.mcnemar = exact_mcnemar_two_sided(arm0_vec, arm_vec)
        arm.bootstrap_ci = paired_bootstrap_ci(
            arm0_vec,
            arm_vec,
            n_resamples=bootstrap_resamples,
            ci_level=0.95,
            seed=int(bootstrap_seed) + arm_idx,
        )
        arm.regression_root_causes = (
            {
                "total_regressions": 0,
                "counts": {cat: 0 for cat in REGRESSION_ROOT_CAUSES},
                "regressed_tasks": [],
            }
            if arm_id == baseline_arm_id
            else _summarize_paired_regression_root_causes(arm0.task_results, arm.task_results)
        )
        if arm_id != baseline_arm_id:
            p_values_for_fdr[arm_id] = float(arm.mcnemar["mcnemar_exact_two_sided_p"])

        track_deltas = {
            tr: round(arm.per_track_pass_at_1.get(tr, 0.0) - arm0.per_track_pass_at_1.get(tr, 0.0), 6)
            for tr in arm0.per_track_pass_at_1
        }
        arm.pruning = (
            {
                "verdict": "BASELINE",
                "non_regressive": True,
                "reasons": ["reference_baseline_arm"],
            }
            if arm_id == baseline_arm_id
            else classify_rsi_pruning_verdict(
                arm_id=arm_id,
                delta_pass_at_1=arm.delta_pass_at_1,
                delta_pass_at_1_per_gpu_hr=arm.delta_pass_at_1_per_gpu_hr,
                n01_wins=int(arm.mcnemar["n01_wins"]),
                n10_regressions=int(arm.mcnemar["n10_regressions"]),
                total_evaluated=arm.evaluated,
                track_deltas=track_deltas,
                min_delta_per_gpu_hr=min_delta_pass_per_gpu_hr,
            )
        )
        if arm.pruning["verdict"] == "KEEP_WINNER":
            keep_winners.append(arm_id)
        elif arm.pruning["verdict"] == "KILL_UNDERPERFORMER":
            kill_underperformers.append(arm_id)

    bh_fdr_table = benjamini_hochberg_fdr(p_values_for_fdr, alpha=bh_fdr_alpha)
    for arm_id, fdr_entry in bh_fdr_table.items():
        outcomes[arm_id].bh_fdr = fdr_entry

    generated_at_et = format_et()
    synth_ctx_public = {
        "loaded": bool(synth_ctx["loaded"]),
        "manifest_path": synth_ctx["manifest_path"],
        "tool_count": int(synth_ctx["tool_count"]),
        "tool_names": list(synth_ctx["tool_names"]),
        "domains": list(synth_ctx["domains"]),
    }
    results_obj: dict[str, Any] = {
        "schema": SCHEMA_FIVE_ARM_ABLATION,
        "generated_at_et": generated_at_et,
        "mode": mode,
        "benchmark": benchmark,
        "benchmark_label": benchmark_label,
        "split_name": split_name,
        "dev_base_url": dev_base_url,
        "model_id": model_id,
        "model_sha": effective_model_sha,
        "temperature": float(temperature),
        "edit_name": edit_name,
        "include_arm5": bool(include_arm5),
        "include_arm7": bool(include_arm7),
        "include_arm8": bool(include_arm8),
        "arm8_bon_n": int(arm8_bon_n),
        "arm8_retry_max_tokens": int(arm8_retry_max_tokens),
        "arm8_metacognitive": bool(arm8_metacognitive),
        "active_arms": list(active_arms),
        "gold_100_seal_digest": seal,
        "suite_seal_digest": seal,
        "full_suite_size": len(full_suite),
        "subset_size": len(eval_tasks),
        "subset_task_ids": [t.task_id for t in eval_tasks],
        "rustc_available": rustc_bin is not None,
        "min_delta_pass_per_gpu_hr": min_delta_pass_per_gpu_hr,
        "statistical_rigor": {
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_seed": int(bootstrap_seed),
            "bh_fdr_alpha": float(bh_fdr_alpha),
            "bh_fdr": bh_fdr_table,
        },
        "replay_cache": {
            "enabled": replay_cache is not None,
            "cache_dir": str(replay_cache.cache_dir) if replay_cache is not None else None,
            "hits": int(replay_cache.hits) if replay_cache is not None else 0,
            "misses": int(replay_cache.misses) if replay_cache is not None else 0,
        },
        "l5_steering_context": l5_ctx,
        "l6_donor_context": {k: v for k, v in l6_ctx.items() if k != "hints_by_track"},
        "synthesized_tools_context": synth_ctx_public,
        "arms": {aid: outcomes[aid].to_dict() for aid in active_arms},
        "pruning_summary": {
            "baseline_arm": baseline_arm_id,
            "baseline_pass_at_1": arm0.pass_at_1,
            "keep_winners": keep_winners,
            "kill_underperformers": kill_underperformers,
        },
    }

    promotion_receipts = evaluate_ablation_promotion_gates(
        results_obj,
        refusal_leakage_by_arm=refusal_leakage_by_arm,
        signing_key=promotion_signing_key,
    )
    results_obj["promotion_receipts"] = promotion_receipts

    report_md = render_five_arm_markdown_report(results_obj)

    manifest_path = out_path / "cere_gold_100_manifest.json"
    results_path = out_path / "five_arm_ablation_results.json"
    report_path = out_path / "FIVE_ARM_ABLATION_REPORT.md"
    promo_path = out_path / "keep_winner_promotion_receipts.json"
    sha_manifest_path = out_path / "sha256_manifest.json"

    _atomic_write_text(manifest_path, json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(results_path, json.dumps(results_obj, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(report_path, report_md)
    _atomic_write_text(
        promo_path,
        json.dumps(
            {
                "schema": SCHEMA_KEEP_WINNER_PROMOTION_RECEIPT,
                "generated_at_et": generated_at_et,
                "benchmark": benchmark,
                "split_name": split_name,
                "baseline_arm": baseline_arm_id,
                "gold_100_seal_digest": seal,
                "suite_seal_digest": seal,
                "receipts": promotion_receipts,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )

    sha_manifest = {
        "schema": SCHEMA_SHA256_MANIFEST,
        "generated_at_et": generated_at_et,
        "benchmark": benchmark,
        "gold_100_seal_digest": seal,
        "suite_seal_digest": seal,
        "files": {
            manifest_path.name: _file_sha256(manifest_path),
            results_path.name: _file_sha256(results_path),
            report_path.name: _file_sha256(report_path),
            promo_path.name: _file_sha256(promo_path),
        },
    }
    _atomic_write_text(sha_manifest_path, json.dumps(sha_manifest, indent=2, ensure_ascii=False) + "\n")

    results_obj["artifact_paths"] = {
        "manifest": str(manifest_path),
        "results": str(results_path),
        "report": str(report_path),
        "promotion_receipts": str(promo_path),
        "sha256_manifest": str(sha_manifest_path),
    }
    return results_obj


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Controlled Head-to-Head Empirical Ablation (Arms 0..7) on CERE-Gold-100 or Holdout-B (Split-C)"
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for ablation artifacts")
    p.add_argument("--mode", choices=("offline", "live"), default="offline", help="Execution mode")
    p.add_argument(
        "--benchmark",
        choices=SUPPORTED_BENCHMARKS,
        default=BENCHMARK_GOLD_100,
        help="Target sealed benchmark suite: 'gold-100' (Split-B, default) or 'holdout-b' (Split-C)",
    )
    p.add_argument("--subset", type=int, default=20, help="Track-stratified task subset size (1..100)")
    p.add_argument("--dev-url", type=str, default=DEFAULT_DEV_BASE_URL, help="Dev GPU-0 Inkling URL (blocks :18307)")
    p.add_argument("--model-id", type=str, default=DEFAULT_DEV_MODEL_ID, help="Target model ID")
    p.add_argument("--model-sha", type=str, default=None, help="Optional model SHA-256 for Arm 0 replay cache keying")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p.add_argument("--edit-name", type=str, default=DEFAULT_EDIT_NAME, help="EditSwap adapter slot name for Arm 2 & Arm 7")
    p.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_HARVEST_DIR, help="Read-only NAS harvest directory")
    p.add_argument("--queue-path", type=Path, default=None, help="Optional active mining queue JSON path for Arm 4")
    p.add_argument(
        "--synthesized-tools-manifest",
        type=Path,
        default=None,
        help="Optional Keystone #1 synthesized_mcp_tools.json path for Arm 6 & Arm 7",
    )
    p.add_argument(
        "--replay-cache-dir",
        type=Path,
        default=None,
        help="Optional deterministic Arm 0 JSON replay cache directory (#1110)",
    )
    p.add_argument(
        "--arms",
        type=str,
        action="append",
        default=None,
        help="Optional comma-separated (or repeated) arm IDs to evaluate (Arms 0..7)",
    )
    p.add_argument(
        "--include-arm5",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include RSI Hybrid Arm 5 & Arm 6 when --arms is not specified (default: True)",
    )
    p.add_argument(
        "--include-arm7",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include Arm 7 (EditSwap LoRA + Strict Reactive Turn-2-Only tools) when --arms is not specified",
    )
    p.add_argument(
        "--arm6-max-turns",
        type=int,
        default=DEFAULT_ARM6_MAX_TURNS,
        help="Maximum total turns for Arm 6 & Arm 7 strict reactive augmentation (default: 2; optional 3)",
    )
    p.add_argument(
        "--include-arm8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include Arm 8 (PRV-Guided Reactive Best-of-N + Strict Reactive Turn-2-Only tools) "
        "when --arms is not specified",
    )
    p.add_argument(
        "--arm8-bon-n",
        type=int,
        default=DEFAULT_ARM8_BON_N,
        help=f"Arm 8 Turn-2 reactive Best-of-N candidate count "
        f"[{MIN_ARM8_BON_N}-{MAX_ARM8_BON_N}] (default: {DEFAULT_ARM8_BON_N})",
    )
    p.add_argument(
        "--arm8-retry-max-tokens",
        type=int,
        default=DEFAULT_ARM8_RETRY_MAX_TOKENS,
        help=f"Arm 8 Turn-2 BoN / Turn-3 PRV max_tokens "
        f"[{MIN_ARM8_RETRY_MAX_TOKENS}-{MAX_ARM8_RETRY_MAX_TOKENS}] "
        f"(default: {DEFAULT_ARM8_RETRY_MAX_TOKENS}); Turn 1 stays identical to Arm 0",
    )
    p.add_argument(
        "--arm8-metacognitive",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Arm 8 v3: metacognitive router (adaptive Turn-2/3 budget, domain-verifier hints, "
        "Turn-3 early-stop). Turn 1 stays byte-identical to Arm 0 (default: off)",
    )
    p.add_argument("--json", action="store_true", dest="emit_json", help="Emit JSON summary to stdout")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    res = run_five_arm_ablation(
        out_dir=args.out_dir,
        mode=args.mode,
        benchmark=args.benchmark,
        subset_size=args.subset,
        dev_base_url=args.dev_url,
        model_id=args.model_id,
        model_sha=args.model_sha,
        temperature=float(args.temperature),
        edit_name=args.edit_name,
        nas_dir=args.nas_dir,
        active_mining_queue_path=args.queue_path,
        synthesized_tools_manifest=args.synthesized_tools_manifest,
        replay_cache_dir=args.replay_cache_dir,
        include_arm5=bool(args.include_arm5),
        include_arm7=bool(args.include_arm7),
        include_arm8=bool(args.include_arm8),
        arms=args.arms,
        arm6_max_turns=int(args.arm6_max_turns),
        arm8_bon_n=int(args.arm8_bon_n),
        arm8_retry_max_tokens=int(args.arm8_retry_max_tokens),
        arm8_metacognitive=bool(args.arm8_metacognitive),
    )
    if args.emit_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        ps = res["pruning_summary"]
        print(
            f"[{len(res['active_arms'])}-Arm Ablation benchmark={res['benchmark']} mode={res['mode']} subset={res['subset_size']}] "
            f"baseline={ps['baseline_pass_at_1']:.4f} "
            f"KEEP={ps['keep_winners']} KILL={ps['kill_underperformers']} "
            f"report={res['artifact_paths']['report']} at {res['generated_at_et']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
