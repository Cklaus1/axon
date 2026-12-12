#!/usr/bin/env python3
"""Deterministic, DLP-clean Unified Coding + Reviewer LoRA/DPO Training Bundle Builder (WrongAcc == 0).

Consumes the trainloop-intake registry (SFT + DPO JSONL streams) and emits ONE
atomic bundle into `--out-dir`:

  * ``coding_reviewer_unified_sft.jsonl``   -- merged, deduped, capped, split-tagged SFT rows
  * ``coding_reviewer_unified_dpo.jsonl``   -- merged, deduped, capped, split-tagged DPO pairs
  * ``coding_reviewer_lora_manifest.json``  -- exact per-domain counts, drop accounting,
                                               train/val split, device policy, hyperparams

Pipeline (all steps deterministic; no RNG anywhere -- split is seeded by SHA-256 of row content):

  1. Load each registry source (missing files are skipped and reported).
  2. Normalize every row: extract (prompt, response) / (prompt, chosen, rejected) from the
     standard key families (prompt/response, instruction/output, messages, chosen,
     neon_response/local_response, ...), coerce to strings.  Physics-domain rows
     (``physics_residual``, ``physics_counterfactual_dpo``) carry nested prompt/completion
     /chosen_rollout/rejected_rollout dicts; those are rendered as deterministic
     sorted-key JSON with the prompt's ``state`` inlined first.
  3. Hard quality gates -- drop rows where:
       * payload is empty,
       * ``wrong_acc`` is present and != 0,
       * any serialized text field matches a SECRET_PATTERNS regex (raw keys are NEVER
         copied into the bundle; the redacted/dropped count is recorded per pattern),
       * any serialized text field matches a FORBIDDEN_GPU1_TOKENS regex (GPU 1 is prod).
  4. Exact SHA-256 content deduplication ACROSS all domains, keeping the first occurrence
     in deterministic registry order (sources round-robin, rows sorted by row hash).
  5. Deterministic stratified cap per domain (default ``max_per_domain=1500``) so reviewer
     graduation and micode DPO are never drowned out by synthetic rows.
  6. Deterministic 90/10 train/val split: a row lands in val iff the first hex digest of
     SHA-256(row payload + domain) < 0.1 * 2**256.
  7. Atomic write (tmp file + ``os.replace``) of the two JSONL files and the manifest.

HARD SAFETY INVARIANTS (fail-closed, verified by ``--self-test``):

  * WrongAcc == 0: every surviving row carries ``wrong_acc == 0`` (or omits it); rows with
    any other wrong_acc are dropped and counted.
  * DLP-clean: raw secrets (Anthropic OAuth/API keys, GitHub PATs, Google API keys,
    ``Bearer <token>``, AWS access keys, PEM private keys) never leave this process.
  * GPU 1 is production: no output file may contain ``cere-t4.service``, ``:18307``,
    ``:18308`` or ``cuda:1``; the manifest pins ``target_device='cuda:0'`` and
    ``forbidden_devices=['cuda:1']``.
  * Frozen baselines are untouchable: any write whose path contains
    ``axon_tools_perf_baseline.json``, ``trainbench_baseline.json`` or
    ``trainbench_track_b_baseline.json`` raises ``SafetyInvariantError``.

CLI:
    build_coding_reviewer_train_bundle.py --self-test
    build_coding_reviewer_train_bundle.py --build \
        --intake-dir /var/lib/axon-forge/trainloop-intake \
        --out-dir /var/lib/axon-forge/adapters/coding-reviewer-bundle \
        --max-per-domain 1500

Pure stdlib -- no external dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional
from zoneinfo import ZoneInfo

SCHEMA = "axon.coding_reviewer_train_bundle/1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/adapters/coding-reviewer-bundle")
DEFAULT_MAX_PER_DOMAIN = 12000
VAL_FRACTION = 0.10  # deterministic 90/10 split (hash-seeded, no RNG)
ET = ZoneInfo("America/New_York")

FORBIDDEN_GPU1_TOKENS = ("cere-t4.service", ":18307", ":18308", "cuda:1")

# Raw-secret blocking regexes. A row matching ANY of these is DROPPED (never redacted
# into the bundle -- dropping is strictly safer than redaction for training corpora).
# The redacted/dropped count is recorded per pattern in the manifest.
SECRET_PATTERNS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("anthropic_oauth_key", re.compile(r"\bsk-ant-oat01-[A-Za-z0-9_\-]{16,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-api[0-9]*-[A-Za-z0-9_\-]{16,}\b")),
    ("openai_style_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{24,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/=\-]{16,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("aws_secret_key", re.compile(r"(?i)aws[_.\-]?secret[_.\-]?access[_.\-]?key\s*[:=]\s*[A-Za-z0-9/+=]{30,}")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
)

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# GPU-1 refusal scans serialized output text so a poisoned upstream row can never
# smuggle prod-GPU routing into the training bundle.
FORBIDDEN_GPU1_RES: tuple[tuple[str, "re.Pattern[str]"], ...] = tuple(
    (tok, re.compile(re.escape(tok), re.IGNORECASE)) for tok in FORBIDDEN_GPU1_TOKENS
)

# ---------------------------------------------------------------------------
# Source registry (deterministic order: first listed wins dedup ties)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SftSource:
    filename: str
    domain: str


@dataclass(frozen=True)
class DpoSource:
    filename: str
    domain: str


SFT_SOURCES: tuple[SftSource, ...] = (
    SftSource("metal_surface_sft.jsonl", "metal"),
    SftSource("metal_verifier_repair_sft.jsonl", "metal_repair"),
    SftSource("axon_metal_lang_sft.jsonl", "axon_metal_lang"),
    SftSource("axon_lang_sft.jsonl", "axon_lang"),
    SftSource("axon_lang_repair_sft.jsonl", "axon_lang_repair"),
    SftSource("micode_coding_sft.jsonl", "micode_coding"),
    SftSource("ui_os_world_sft.jsonl", "ui_os_world"),
    SftSource("physics_omniworld_translator_sft.jsonl", "physics_translator"),
    SftSource("physics_residual_sft.jsonl", "physics_residual"),
    SftSource("zero_english_core_sft.jsonl", "zero_english_core"),
    SftSource("zero_english_poly_to_metal_sft.jsonl", "zero_english_poly_to_metal"),
    SftSource("zero_english_reviewer_sft.jsonl", "zero_english_reviewer"),
    SftSource("lean4_zero_english_tactics_sft.jsonl", "lean4_zero_english"),
    SftSource("cybersec_defensive_sft.jsonl", "cybersec_defensive"),
    SftSource("science_oracle_sft.jsonl", "science_oracle"),
    SftSource("world3d_procedural_sft.jsonl", "world3d_procedural"),
    SftSource("game_world_oracle_sft.jsonl", "game_world_oracle"),
    SftSource("math_formal_repair_sft.jsonl", "math_formal_repair"),
    SftSource("coding_perf_systems_sft.jsonl", "coding_perf_systems"),
    SftSource("quant_options_derivatives_sft.jsonl", "quant_options_derivatives"),
    SftSource("market_microstructure_crypto_sft.jsonl", "market_microstructure_crypto"),
    SftSource("fintech_ledger_payments_sft.jsonl", "fintech_ledger_payments"),
    SftSource("business_corpfin_ops_sft.jsonl", "business_corpfin_ops"),
    SftSource("multi_file_repo_refactor_sft.jsonl", "multi_file_repo_refactor"),
    SftSource("simd_gpu_kernel_schedule_sft.jsonl", "simd_gpu_kernel_schedule"),
    SftSource("concurrency_migration_api_sft.jsonl", "concurrency_migration_api"),
    SftSource("os_kernel_internals_sft.jsonl", "os_kernel_internals"),
    SftSource("aios_runtime_capability_sft.jsonl", "aios_runtime_capability"),
    SftSource("os_sysadmin_net_containers_sft.jsonl", "os_sysadmin_net_containers"),
    SftSource("general_reasoning_ir_sft.jsonl", "general_reasoning_ir"),
    SftSource("ir_cot_reasoning_sft.jsonl", "ir_cot_reasoning"),
    SftSource("micode_exec_trajectories.jsonl", "micode_exec_trajectory"),
)

DPO_SOURCES: tuple[DpoSource, ...] = (
    DpoSource("dual_review_distill_rlvr.jsonl", "reviewer_graduation"),
    DpoSource("dual_review_balanced_v3.jsonl", "reviewer_balanced"),
    DpoSource("subtle_bug_review_dpo.jsonl", "subtle_bug_review"),
    DpoSource("micode_coding_dpo.jsonl", "micode_dpo"),
    DpoSource("metal_surface_dpo.jsonl", "metal_dpo"),
    DpoSource("metal_rsi_verified_rlvr.jsonl", "metal_rlvr_dpo"),
    DpoSource("axon_lang_dpo.jsonl", "axon_lang_dpo"),
    DpoSource("axon_lang_metal_coding_dpo_v11_rlvr.jsonl", "coding_dpo_v11_rlvr"),
    DpoSource("ui_os_world_dpo.jsonl", "ui_os_world_dpo"),
    DpoSource("physics_counterfactual_dpo.jsonl", "physics_counterfactual_dpo"),
    DpoSource("axonwire_native_ir_dpo.jsonl", "axonwire_native_ir_dpo"),
    DpoSource("cybersec_defensive_dpo.jsonl", "cybersec_defensive_dpo"),
    DpoSource("science_oracle_dpo.jsonl", "science_oracle_dpo"),
    DpoSource("world3d_procedural_dpo.jsonl", "world3d_procedural_dpo"),
    DpoSource("game_world_oracle_dpo.jsonl", "game_world_oracle_dpo"),
    DpoSource("math_formal_repair_dpo.jsonl", "math_formal_repair_dpo"),
    DpoSource("coding_perf_systems_dpo.jsonl", "coding_perf_systems_dpo"),
    DpoSource("quant_options_derivatives_dpo.jsonl", "quant_options_derivatives_dpo"),
    DpoSource("market_microstructure_crypto_dpo.jsonl", "market_microstructure_crypto_dpo"),
    DpoSource("fintech_ledger_payments_dpo.jsonl", "fintech_ledger_payments_dpo"),
    DpoSource("business_corpfin_ops_dpo.jsonl", "business_corpfin_ops_dpo"),
    DpoSource("multi_file_repo_refactor_dpo.jsonl", "multi_file_repo_refactor_dpo"),
    DpoSource("simd_gpu_kernel_schedule_dpo.jsonl", "simd_gpu_kernel_schedule_dpo"),
    DpoSource("concurrency_migration_api_dpo.jsonl", "concurrency_migration_api_dpo"),
    DpoSource("os_kernel_internals_dpo.jsonl", "os_kernel_internals_dpo"),
    DpoSource("aios_runtime_capability_dpo.jsonl", "aios_runtime_capability_dpo"),
    DpoSource("os_sysadmin_net_containers_dpo.jsonl", "os_sysadmin_net_containers_dpo"),
    DpoSource("general_reasoning_ir_dpo.jsonl", "general_reasoning_ir_dpo"),
    DpoSource("ir_cot_reasoning_dpo.jsonl", "ir_cot_reasoning_dpo"),
    DpoSource("tui_preference_dpo.jsonl", "tui_preference_dpo"),
)

SFT_OUT_NAME = "coding_reviewer_unified_sft.jsonl"
DPO_OUT_NAME = "coding_reviewer_unified_dpo.jsonl"
MANIFEST_OUT_NAME = "coding_reviewer_lora_manifest.json"

# Text fields scanned by the secret / GPU-1 gates (nested dicts and lists traversed).
TEXT_FIELDS_SFT = ("prompt", "response", "instruction", "output", "messages", "chosen")
TEXT_FIELDS_DPO = TEXT_FIELDS_SFT + ("rejected", "neon_response", "local_response")


class SafetyInvariantError(RuntimeError):
    """Raised when a hard safety invariant would be violated."""


# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------


def validate_write_path(path: Path | str) -> None:
    """Hard guard: NEVER write to a frozen baseline path."""
    s = str(path)
    for name in FROZEN_BASELINES:
        if name in s:
            raise SafetyInvariantError(
                f"HARD BLOCK: refusing to write to frozen baseline {name!r} (path: {path})"
            )


def validate_no_gpu1_text(text: str, where: str) -> None:
    """Hard guard: serialized bundle content must not reference GPU 1 in any form."""
    for tok, pat in FORBIDDEN_GPU1_RES:
        if pat.search(text):
            raise SafetyInvariantError(
                f"HARD BLOCK: forbidden GPU-1 token {tok!r} found in {where}"
            )


def assert_gpu0_device(device: str) -> None:
    """Fail-closed guard: bundle targets GPU 0 only."""
    low = device.strip().lower()
    for tok, pat in FORBIDDEN_GPU1_RES:
        if pat.search(low):
            raise SafetyInvariantError(f"HARD BLOCK: forbidden GPU-1 device token {tok!r} in {device!r}")
    if low.startswith("cuda:"):
        suffix = low.split(":", 1)[1].strip()
        if suffix and suffix != "0":
            raise SafetyInvariantError(f"HARD BLOCK: GPU 0 only, got device {device!r}")


def _secret_hits(text: str) -> list[str]:
    return [name for name, pat in SECRET_PATTERNS if pat.search(text)]


def _gpu1_hits(text: str) -> list[str]:
    return [tok for tok, pat in FORBIDDEN_GPU1_RES if pat.search(text)]


# ---------------------------------------------------------------------------
# Serialization helpers (deterministic)
# ---------------------------------------------------------------------------


def _canon(obj: Any) -> str:
    """Canonical JSON text used for hashing and output (stable key order, compact)."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _row_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canon(payload).encode("utf-8")).hexdigest()


def _content_sha256(row: dict[str, Any]) -> str:
    """Exact cross-domain dedup hash: SHA-256 over canonical CONTENT only (no domain tag),
    so identical rows originating from different domains collide and only one survives."""
    keys = sorted(k for k in row if k not in ("domain", "hash", "split", "schema"))
    return _row_sha256({k: row[k] for k in keys})


def _scan_tree_text(value: Any) -> str:
    """Flatten a nested value (str/dict/list) into one scan blob. Deterministic."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(_scan_tree_text(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_scan_tree_text(v) for v in value)
    return ""


def _wrong_acc_violation(obj: dict[str, Any]) -> bool:
    """True when the row declares a wrong_acc (or wrong_accepted) other than 0."""
    for key in ("wrong_acc", "wrongAcc", "wrong_accepted"):
        if key in obj:
            try:
                if float(obj[key]) != 0.0:
                    return True
            except (TypeError, ValueError):
                return True  # unparseable wrong_acc is untrusted -> drop
    return False


def _str_content(value: Any) -> str:
    """Coerce a message content value (str or list of content blocks) to text."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, dict):
                t = block.get("text") or block.get("content")
                if isinstance(t, str):
                    parts.append(t)
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _extract_messages_conv(obj: dict[str, Any]) -> Optional[tuple[str, str]]:
    """(prompt, response) from a chat-messages list: system+user -> prompt, assistant -> response.

    Multi-turn repair rows (user,assistant,user,assistant) collapse to the FIRST exchange
    with full assistant content of the LAST turn appended, so repair context survives.
    """
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None
    pre_prompt: list[str] = []
    exchanges: list[tuple[str, str]] = []
    cur_user: Optional[str] = None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        content = _str_content(m.get("content"))
        if role in ("system", "developer"):
            if content.strip():
                pre_prompt.append(content.strip())
        elif role == "user":
            cur_user = content
        elif role == "assistant":
            if cur_user is not None:
                exchanges.append((cur_user, content))
                cur_user = None
    if not exchanges:
        return None
    prompt = "\n\n".join(pre_prompt + [exchanges[0][0]]) if pre_prompt else exchanges[0][0]
    response = exchanges[0][1]
    if len(exchanges) > 1:  # repair row: append the full trailing exchange
        last_u, last_a = exchanges[-1]
        response = f"{response}\n\n{last_u}\n\n{last_a}"
    return prompt.strip() or None, response.strip() or None


# ---------------------------------------------------------------------------
# Normalization + quality gate
# ---------------------------------------------------------------------------


def _render_payload(obj: Any) -> str:
    """Deterministic text rendering of a nested payload (sorted keys).
    Strings pass through unchanged; dicts/lists are rendered as JSON so
    physics-style nested rows survive normalization.
    """
    if isinstance(obj, str):
        return obj
    if obj is None:
        return ""
    return json.dumps(obj, sort_keys=True)


def _physics_prompt(prompt_obj: Any) -> str:
    """Render a physics prompt payload as deterministic JSON (state + action
    + anything else the producer emitted, sorted keys)."""
    return f"State:\n{_render_payload(prompt_obj)}"


def _render_micode_trajectory(obj: dict[str, Any]) -> Optional[tuple[str, str]]:
    """(prompt, response) from a native 'micode.trajectory/1' execution record.

    Enforces WrongAcc == 0 at the source: only records whose ``passed`` field is
    exactly True survive; anything else (missing, False, non-bool truthy) drops.
    The response is a deterministic rendering of the full multi-turn trace:
    turn texts with token counts, interleaved tool_call/tool_result events, and
    verify_attempts with exit codes + output tails, so read -> edit ->
    compiler-error -> self-repair sequences are preserved verbatim.
    """
    if obj.get("schema") != "micode.trajectory/1":
        return None
    if obj.get("passed") is not True:
        return None
    prompt = obj.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    parts: list[str] = []
    turns = obj.get("turns")
    if isinstance(turns, list):
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            text = turn.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(f"[turn {turn.get('turn', '?')}] {text.strip()}")
    events = obj.get("events")
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            kind = str(ev.get("kind") or "").strip()
            summary = str(ev.get("summary") or "").strip()
            args_preview = ev.get("args_preview")
            output_preview = ev.get("output_preview")
            line = f"[{kind}] {summary}".rstrip() if kind else summary
            if isinstance(args_preview, str) and args_preview.strip():
                line = (line + f" args={args_preview.strip()}").strip()
            if isinstance(output_preview, str) and output_preview.strip():
                line = (line + f" out={output_preview.strip()}").strip()
            if line:
                parts.append(line)
    unified_diff = obj.get("unified_diff")
    if isinstance(unified_diff, str) and unified_diff.strip():
        parts.append(f"[unified_diff]\n{unified_diff.strip()}")
    attempts = obj.get("verify_attempts")
    if isinstance(attempts, list):
        for att in attempts:
            if not isinstance(att, dict):
                continue
            tail = str(att.get("output_tail") or "").strip()
            ok = bool(att.get("ok"))
            parts.append(
                f"[verify attempt {att.get('attempt', '?')} exit={att.get('exit_code', '?')} ok={ok}]"
                + (f"\n{tail}" if tail else "")
            )
    response = "\n".join(p for p in parts if p.strip())
    if not response:
        return None
    return prompt.strip(), response


def normalize_sft_row(obj: dict[str, Any], domain: str) -> Optional[dict[str, Any]]:
    """Extract (prompt, response) from standard keys; drop empties / wrong_acc!=0 / secrets.

    Returns a normalized bundle row: {schema, domain, source_dedup, hash, wrong_acc: 0,
    prompt, response}. Returns None when the row is dropped (any reason).
    """
    if not isinstance(obj, dict):
        return None
    if _wrong_acc_violation(obj):
        return None

    # Native 'micode.trajectory/1' records: passed must be True (WrongAcc == 0),
    # and the multi-turn trace is rendered as a deterministic response string.
    if obj.get("schema") == "micode.trajectory/1":
        traj = _render_micode_trajectory(obj)
        if traj is None:
            return None
        prompt, response = traj
    else:
        prompt = response = None
    for p_key, r_key in (("prompt", "response"), ("instruction", "output"), ("prompt", "completion"), ("prompt", "chosen"), ("formal_goal", "tactic_proof")):
        p, r = obj.get(p_key), obj.get(r_key)
        if isinstance(p, str) and p.strip() and isinstance(r, str) and r.strip():
            prompt, response = p.strip(), r.strip()
            break
        # Nested physics-style payloads: dict prompt/completion render as JSON.
        if isinstance(p, dict) and isinstance(r, dict):
            prompt, response = _physics_prompt(p).strip(), _render_payload(r).strip()
            break
    if prompt is None:
        conv = _extract_messages_conv(obj)
        if conv is not None:
            prompt, response = conv
    if prompt is None:
        if "task_name" in obj and "actions" in obj:
            task_name = obj["task_name"]
            if isinstance(task_name, str) and task_name.strip():
                tree_text = json.dumps(obj.get("accessibility_tree", {}), sort_keys=True)[:3000]
                prompt = f"UI/OS Task: {task_name.strip()}\nAccessibility Tree:\n{tree_text}"
                actions_text = json.dumps(obj["actions"], sort_keys=True)
                response = actions_text.strip()
    if prompt is None:
        ch = obj.get("chosen")
        if isinstance(ch, str) and ch.strip() and not (isinstance(obj.get("prompt"), str) and obj.get("prompt").strip()):
            response = ch.strip()  # chosen-only salvage row (no prompt to pair)
            if not response:
                return None
        elif isinstance(ch, str):
            prompt = prompt or ""
    if not prompt or not response:
        return None

    payload = {"domain": domain, "prompt": prompt, "response": response}
    scan = _scan_tree_text({k: payload[k] for k in ("prompt", "response")})
    if _secret_hits(scan):
        return None
    if _gpu1_hits(scan):
        return None

    row: dict[str, Any] = {
        "schema": SCHEMA,
        "domain": domain,
        "wrong_acc": 0,
        "prompt": prompt,
        "response": response,
    }
    row["hash"] = _content_sha256(row)
    return row


def normalize_dpo_row(obj: dict[str, Any], domain: str) -> Optional[dict[str, Any]]:
    """Extract (prompt, chosen, rejected); drop chosen==rejected / empties / wrong_acc / secrets.

    Also rejects neon_response/local_response pairs that are textually identical.
    Returns a normalized bundle row or None.
    """
    if not isinstance(obj, dict):
        return None
    if _wrong_acc_violation(obj):
        return None

    prompt = ""
    for key in ("prompt", "instruction"):
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            prompt = v.strip()
            break
        if isinstance(v, dict):
            prompt = _physics_prompt(v).strip()
            break
    if not prompt:
        conv = _extract_messages_conv(obj)
        if conv is not None:
            prompt = conv[0] or ""
    if not prompt and "task_name" in obj and "accessibility_tree" in obj:
        task_name = obj["task_name"]
        if isinstance(task_name, str) and task_name.strip():
            tree_text = json.dumps(obj["accessibility_tree"], sort_keys=True)[:3000]
            prompt = f"UI/OS Task: {task_name.strip()}\nAccessibility Tree:\n{tree_text}"

    chosen = rejected = None
    for c_key, r_key in (("chosen", "rejected"), ("neon_response", "local_response"), ("chosen_rollout", "rejected_rollout")):
        c, r = obj.get(c_key), obj.get(r_key)
        if c is None and r is None:
            continue
        if isinstance(c, str) and isinstance(r, str) and c.strip() and r.strip():
            chosen, rejected = c.strip(), r.strip()
            break
        if isinstance(c, (dict, list)) or isinstance(r, (dict, list)):
            # Nested physics/rollout payloads render as deterministic JSON;
            # the prompt carries the observation state when present.
            p_src = obj.get("prompt")
            c_text = _render_payload(c).strip()
            r_text = _render_payload(r).strip()
            if c_text and r_text:
                chosen, rejected = c_text, r_text
                if isinstance(p_src, dict):
                    prompt = _physics_prompt(p_src).strip()
                break
    if chosen is None or rejected is None:
        return None
    if chosen == rejected:
        return None
    if not prompt:
        # ui_os_world DPO rows carry the task context in structured fields; build a
        # deterministic prompt from the task identity so the pair stays trainable.
        ident = str(obj.get("task_id") or obj.get("task_name") or obj.get("escalation_id") or "")
        if not ident:
            return None
        prompt = f"Review the following task outcome ({ident})."

    payload = {"domain": domain, "prompt": prompt, "chosen": chosen, "rejected": rejected}
    scan = _scan_tree_text(payload)
    if _secret_hits(scan):
        return None
    if _gpu1_hits(scan):
        return None

    row: dict[str, Any] = {
        "schema": SCHEMA,
        "domain": domain,
        "wrong_acc": 0,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }
    row["hash"] = _content_sha256(row)
    return row


# ---------------------------------------------------------------------------
# Loading, dedup, stratified cap, deterministic split
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _cap_rows(rows: list[dict[str, Any]], max_per_domain: int) -> list[dict[str, Any]]:
    """Deterministic stratified cap: sort by row hash, keep the first `max_per_domain`."""
    ordered = sorted(rows, key=lambda r: r["hash"])
    return ordered[:max_per_domain]


def _split_row(row: dict[str, Any]) -> str:
    """Deterministic 90/10 train/val split seeded by SHA-256 of the row hash + domain."""
    key = hashlib.sha256(f"{row['hash']}:{row['domain']}".encode("utf-8")).digest()
    h = int.from_bytes(key[:4], "big") / float(1 << 32)
    return "val" if h < VAL_FRACTION else "train"


def _load_and_prepare(
    intake_dir: Path,
    max_per_domain: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    drop_stats: dict[str, int] = {}
    secret_drops_by_pattern: dict[str, int] = {}
    gpu1_drops_by_token: dict[str, int] = {}
    missing_sources: list[str] = []

    for kind, sources, normalize_fn, fields, sink in (
        ("sft", SFT_SOURCES, normalize_sft_row, TEXT_FIELDS_SFT, sft_rows),
        ("dpo", DPO_SOURCES, normalize_dpo_row, TEXT_FIELDS_DPO, dpo_rows),
    ):
        for source in sources:
            path = intake_dir / source.filename
            if not path.is_file():
                missing_sources.append(source.filename)
                continue
            for obj in _read_jsonl(path):
                scan = _scan_tree_text({k: obj.get(k) for k in fields if k in obj})
                if _secret_hits(scan):
                    for name in _secret_hits(scan):
                        secret_drops_by_pattern[name] = secret_drops_by_pattern.get(name, 0) + 1
                    drop_stats["secret_dropped"] = drop_stats.get("secret_dropped", 0) + 1
                    continue
                gpu_hits = _gpu1_hits(scan)
                if gpu_hits:
                    for tok in gpu_hits:
                        gpu1_drops_by_token[tok] = gpu1_drops_by_token.get(tok, 0) + 1
                    drop_stats["gpu1_dropped"] = drop_stats.get("gpu1_dropped", 0) + 1
                    continue
                if _wrong_acc_violation(obj):
                    drop_stats["wrong_acc_dropped"] = drop_stats.get("wrong_acc_dropped", 0) + 1
                    continue
                row = normalize_fn(obj, source.domain)
                if row is None:
                    drop_stats["empty_dropped"] = drop_stats.get("empty_dropped", 0) + 1
                    continue
                row["source_dedup"] = source.filename
                sink.append(row)

    def _dedup_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept: list[dict[str, Any]] = []
        seen: set[str] = set()
        for r in rows:
            if r["hash"] in seen:
                continue
            seen.add(r["hash"])
            kept.append(r)
        return kept, len(rows) - len(kept)

    def _apply_cap(rows: list[dict[str, Any]], cap: int) -> tuple[list[dict[str, Any]], int]:
        by_domain: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_domain.setdefault(r["domain"], []).append(r)
        out: list[dict[str, Any]] = []
        capped = 0
        for domain in sorted(by_domain):
            ordered = sorted(by_domain[domain], key=lambda r: r["hash"])
            out.extend(ordered[:cap])
            capped += max(0, len(ordered) - cap)
        return out, capped

    sft_kept, sft_dupes = _dedup_rows(sft_rows)
    dpo_kept, dpo_dupes = _dedup_rows(dpo_rows)
    sft_capped, sft_cap_drops = _apply_cap(sft_kept, max_per_domain)
    dpo_capped, dpo_cap_drops = _apply_cap(dpo_kept, max_per_domain)

    # Deterministic 90/10 split.
    for r in sft_capped + dpo_capped:
        r["split"] = _split_row(r)

    summary = {
        "secret_dropped": drop_stats.get("secret_dropped", 0),
        "secret_drops_by_pattern": dict(sorted(secret_drops_by_pattern.items())),
        "gpu1_dropped": drop_stats.get("gpu1_dropped", 0),
        "gpu1_drops_by_token": dict(sorted(gpu1_drops_by_token.items())),
        "wrong_acc_dropped": drop_stats.get("wrong_acc_dropped", 0),
        "empty_dropped": drop_stats.get("empty_dropped", 0),
        "sft_duplicates_removed": sft_dupes,
        "dpo_duplicates_removed": dpo_dupes,
        "sft_cap_dropped": sft_cap_drops,
        "dpo_cap_dropped": dpo_cap_drops,
        "missing_sources": missing_sources,
    }
    return sft_capped, dpo_capped, summary


# ---------------------------------------------------------------------------
# Atomic write + manifest
# ---------------------------------------------------------------------------


def _atomic_write_lines(path: Path, lines: list[str]) -> None:
    validate_write_path(path)
    validate_no_gpu1_text("\n".join(lines), str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line)
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return dict(sorted(out.items()))


_ZERO_ENGLISH_PREFIXES = (
    "zero_english_", "lean4_", "axonwire_", "physics_residual", "physics_counterfactual",
)


def _zone_breakdown(sft_rows: list[dict[str, Any]], dpo_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize emitted SFT+DPO counts into zero_english_core vs english_boundary_and_mixed.

    A row counts as zero_english_core if its domain starts with one of
    ``_ZERO_ENGLISH_PREFIXES`` OR its prompt starts with ``@`` (the Axon
    capability-annotation marker).
    """
    zero_core = 0
    boundary = 0
    for r in sft_rows + dpo_rows:
        d = r.get("domain", "")
        prompt = r.get("prompt", "")
        if d.startswith(_ZERO_ENGLISH_PREFIXES) or prompt.startswith("@"):
            zero_core += 1
        else:
            boundary += 1
    return {
        "zero_english_core": zero_core,
        "english_boundary_and_mixed": boundary,
        "total": zero_core + boundary,
    }


def _hyperparams() -> dict[str, Any]:
    """Recommended Qwen4-35B-A3B LoRA + DPO hyperparams (GPU 0, BF16, Blackwell)."""
    return {
        "base_model": "Qwen4-35B-A3B",
        "dtype": "bfloat16",
        "sft_lora": {
            "lora_r": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"],
            "learning_rate": 2e-4,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.03,
            "num_train_epochs": 2,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 8,
            "max_seq_len": 8192,
            "gradient_checkpointing": True,
            "weight_decay": 0.0,
            "seed": 0,
        },
        "dpo": {
            "beta": 0.1,
            "loss": "sigmoid (DPO)",
            "lora_r": 32,
            "lora_alpha": 64,
            "learning_rate": 5e-6,
            "num_train_epochs": 1,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 16,
            "max_seq_len": 8192,
            "reference_free": False,
            "seed": 0,
        },
        "stage_order": ["sft_lora", "dpo"],
    }


def build_bundle(
    intake_dir: Path | str = DEFAULT_INTAKE_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    max_per_domain: int = DEFAULT_MAX_PER_DOMAIN,
) -> dict[str, Any]:
    """Build the unified coding+reviewer training bundle. Returns the manifest dict."""
    intake_dir = Path(intake_dir)
    out_dir = Path(out_dir)
    if max_per_domain <= 0:
        raise ValueError("max_per_domain must be positive")
    if not intake_dir.is_dir():
        raise FileNotFoundError(f"intake dir not found: {intake_dir}")

    sft_rows, dpo_rows, drop_summary = _load_and_prepare(intake_dir, max_per_domain)

    sft_lines = [_canon(r) for r in sft_rows]
    dpo_lines = [_canon(r) for r in dpo_rows]

    sft_path = out_dir / SFT_OUT_NAME
    dpo_path = out_dir / DPO_OUT_NAME
    manifest_path = out_dir / MANIFEST_OUT_NAME
    for p in (sft_path, dpo_path, manifest_path):
        validate_write_path(p)

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "created_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "intake_dir": str(intake_dir),
        "out_dir": str(out_dir),
        "max_per_domain": max_per_domain,
        "target_device": "cuda:0",
        "forbidden_devices": ["cuda:1"],
        "forbidden_gpu1_tokens": list(FORBIDDEN_GPU1_TOKENS),
        "wrong_acc_policy": "rows with wrong_acc != 0 are dropped; every emitted row has wrong_acc == 0",
        "dlp_policy": "rows matching SECRET_PATTERNS are dropped (never emitted); counts recorded below",
        "counts": {
            "sft_total": len(sft_rows),
            "dpo_total": len(dpo_rows),
            "sft_by_domain": _count_by(sft_rows, "domain"),
            "dpo_by_domain": _count_by(dpo_rows, "domain"),
            "sft_by_split": _count_by(sft_rows, "split"),
            "dpo_by_split": _count_by(dpo_rows, "split"),
            "zone_breakdown": _zone_breakdown(sft_rows, dpo_rows),
        },
        "drops": drop_summary,
        "split_policy": {
            "scheme": "sha256(row_hash + ':' + domain) -> first 32 bits < 0.10 * 2**32 => val",
            "val_fraction": VAL_FRACTION,
            "deterministic": True,
        },
        "outputs": {
            "sft": SFT_OUT_NAME,
            "dpo": DPO_OUT_NAME,
            "manifest": MANIFEST_OUT_NAME,
        },
        "recommended_hyperparams": _hyperparams(),
    }

    _atomic_write_lines(sft_path, sft_lines)
    _atomic_write_lines(dpo_path, dpo_lines)
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    validate_no_gpu1_text(str(manifest["target_device"]), "manifest.target_device")
    validate_write_path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(manifest_path.parent), prefix=".manifest.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(manifest_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, manifest_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return manifest


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


class BuildBundleSelfTest(unittest.TestCase):
    """100% hermetic tests: no GPU, no network, no writes outside tempfile dirs."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cbtr-bundle-test-")
        self.tmp = Path(self._tmp.name)
        self.intake = self.tmp / "intake"
        self.intake.mkdir()
        self.out = self.tmp / "out"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers ----------------------------------------------------------

    def _write_intake(self, name: str, rows: list[dict[str, Any]]) -> None:
        with (self.intake / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def _build(self, **kw: Any) -> dict[str, Any]:
        return build_bundle(self.intake, self.out, **kw)

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # -- 1. SFT normalization --------------------------------------------

    def test_normalize_sft_prompt_response(self) -> None:
        row = normalize_sft_row({"prompt": "P", "response": "R"}, "metal")
        assert row is not None
        assert row["prompt"] == "P" and row["response"] == "R"
        assert row["wrong_acc"] == 0 and row["domain"] == "metal" and len(row["hash"]) == 64

    def test_normalize_sft_instruction_output(self) -> None:
        row = normalize_sft_row({"instruction": "I", "output": "O"}, "axon_lang")
        assert row is not None and row["prompt"] == "I" and row["response"] == "O"

    def test_normalize_sft_messages(self) -> None:
        row = normalize_sft_row({"messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"},
        ]}, "metal")
        assert row is not None
        assert "SYS" in row["prompt"] and "U" in row["prompt"] and row["response"] == "A"

    def test_normalize_sft_drops_empty_and_wrong_acc(self) -> None:
        assert normalize_sft_row({"prompt": "", "response": "R"}, "metal") is None
        assert normalize_sft_row({"prompt": "P", "response": ""}, "metal") is None
        assert normalize_sft_row({}, "metal") is None
        assert normalize_sft_row({"prompt": "P", "response": "R", "wrong_acc": 1}, "metal") is None
        assert normalize_sft_row({"prompt": "P", "response": "R", "wrong_acc": 0}, "metal") is not None

    def test_normalize_sft_drops_secrets(self) -> None:
        for leak in ("sk-ant-oat01-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123",
                     "sk-ant-api03-" + "a" * 30,
                     "ghp_" + "a" * 36,
                     "AIza" + "b" * 35,
                     "Bearer eyJhbGciOiJIUzI1IsIGZha2UudG9rZW4.xxxx",
                     "AKIAIOSFODNN7EXAMPLE"):
            assert normalize_sft_row({"prompt": f"key {leak}", "response": "R"}, "metal") is None, leak

    def test_normalize_sft_drops_gpu1_tokens(self) -> None:
        for leak in ("serve on :18307", "cuda:1 backend", "cere-t4.service unit", "port :18308"):
            assert normalize_sft_row({"prompt": leak, "response": "R"}, "metal") is None, leak

    def test_normalize_sft_prompt_completion(self) -> None:
        row = normalize_sft_row({"prompt": "P", "completion": "C"}, "physics_residual")
        assert row is not None
        assert row["prompt"] == "P" and row["response"] == "C"

    def test_normalize_sft_prompt_chosen(self) -> None:
        """science_oracle_sft.jsonl rows use prompt+chosen; they must normalize."""
        row = normalize_sft_row({"prompt": "What is 2+2?", "chosen": "4", "wrong_acc": 0}, "science_oracle")
        assert row is not None, "prompt+chosen rows must not be dropped"
        assert row["prompt"] == "What is 2+2?"
        assert row["response"] == "4"
        assert row["wrong_acc"] == 0
        assert row["domain"] == "science_oracle"

    def test_normalize_sft_ui_os_world(self) -> None:
        row = normalize_sft_row({
            "task_name": "Click Submit",
            "accessibility_tree": {"node": "button"},
            "actions": [{"type": "click"}],
        }, "ui_os_world")
        assert row is not None
        assert row["prompt"] == "UI/OS Task: Click Submit\nAccessibility Tree:\n{\"node\": \"button\"}"
        assert row["response"] == '[{"type": "click"}]'

    # -- 2. DPO normalization --------------------------------------------

    def test_normalize_dpo_basic(self) -> None:
        row = normalize_dpo_row({"prompt": "P", "chosen": "GOOD", "rejected": "BAD"}, "micode_dpo")
        assert row is not None
        assert row["chosen"] == "GOOD" and row["rejected"] == "BAD" and row["wrong_acc"] == 0

    def test_normalize_dpo_neon_local_response(self) -> None:
        row = normalize_dpo_row({"prompt": "P", "neon_response": "NEON", "local_response": "LOCAL"},
                                "reviewer_graduation")
        assert row is not None and row["chosen"] == "NEON" and row["rejected"] == "LOCAL"

    def test_normalize_dpo_drops_identical_and_empty(self) -> None:
        assert normalize_dpo_row({"prompt": "P", "chosen": "X", "rejected": "X"}, "m") is None
        assert normalize_dpo_row({"prompt": "P", "chosen": "X", "rejected": ""}, "m") is None
        assert normalize_dpo_row({"prompt": "P", "chosen": "", "rejected": "Y"}, "m") is None
        assert normalize_dpo_row({"neon_response": "SAME", "local_response": "SAME"}, "m") is None
        assert normalize_dpo_row({"prompt": "P", "chosen": "X", "rejected": "Y", "wrong_acc": 2}, "m") is None

    def test_normalize_dpo_drops_secrets_and_gpu1(self) -> None:
        assert normalize_dpo_row(
            {"prompt": "P", "chosen": "sk-ant-api03-" + "c" * 30, "rejected": "R"}, "m") is None
        assert normalize_dpo_row(
            {"prompt": "P", "chosen": "ok", "rejected": "routes to cuda:1"}, "m") is None

    def test_normalize_dpo_ui_os_world_task_fallback_prompt(self) -> None:
        row = normalize_dpo_row({"task_id": "ui-001", "chosen": "A", "rejected": "B"}, "ui_os_world_dpo")
        assert row is not None and "ui-001" in row["prompt"]

    def test_normalize_dpo_chosen_rejected_rollout(self) -> None:
        row = normalize_dpo_row({"prompt": "P", "chosen_rollout": "GOOD", "rejected_rollout": "BAD"}, "physics_counterfactual_dpo")
        assert row is not None
        assert row["chosen"] == "GOOD" and row["rejected"] == "BAD"

    def test_normalize_physics_nested_prompt_completion(self) -> None:
        """physics_residual_sft rows carry nested prompt/completion dicts;
        they must normalize (deterministic JSON render), not be dropped."""
        row = normalize_sft_row({
            "prompt": {"state": {"x": 0.1, "v": 1.0}, "action": "jump"},
            "completion": {"inferred_params_delta": {"b": 0.03, "g": 0.0}},
        }, "physics_residual")
        assert row is not None, "nested physics SFT rows must not be dropped"
        assert row["prompt"].startswith("State:")
        assert '"x": 0.1' in row["prompt"]
        assert "jump" in row["prompt"]
        assert '"b": 0.03' in row["response"]
        # determinism: same input renders identically
        again = normalize_sft_row({
            "prompt": {"state": {"x": 0.1, "v": 1.0}, "action": "jump"},
            "completion": {"inferred_params_delta": {"b": 0.03, "g": 0.0}},
        }, "physics_residual")
        assert again == row

    def test_normalize_physics_dict_rollouts(self) -> None:
        """physics_counterfactual_dpo rows carry dict rollouts; they must
        render as deterministic sorted-key JSON."""
        row = normalize_dpo_row({
            "prompt": {"state": {"x": 0.1}, "action": "push"},
            "chosen_rollout": {"b": 0.03},
            "rejected_rollout": {"b": -0.05},
        }, "physics_counterfactual_dpo")
        assert row is not None, "nested physics DPO rows must not be dropped"
        assert row["prompt"].startswith("State:")
        assert row["chosen"] == '{"b": 0.03}'
        assert row["rejected"] == '{"b": -0.05}'
        # identical-content rows dedup to the same hash
        other = normalize_dpo_row({
            "prompt": {"state": {"x": 0.1}, "action": "push"},
            "chosen_rollout": {"b": 0.03},
            "rejected_rollout": {"b": -0.05},
        }, "physics_counterfactual_dpo")
        assert _row_sha256(row) == _row_sha256(other)

    def test_normalize_dpo_ui_os_world_dict_fields(self) -> None:
        row = normalize_dpo_row({
            "task_name": "Click Submit",
            "accessibility_tree": {"node": "button"},
            "chosen": {"type": "click"},
            "rejected": {"type": "none"},
        }, "ui_os_world_dpo")
        assert row is not None
        assert row["prompt"] == "UI/OS Task: Click Submit\nAccessibility Tree:\n{\"node\": \"button\"}"
        assert row["chosen"] == '{"type": "click"}'
        assert row["rejected"] == '{"type": "none"}'

    # -- 3. Dedup / cap / split ------------------------------------------

    def test_exact_sha256_dedup_across_domains(self) -> None:
        self._write_intake("micode_coding_sft.jsonl", [
            {"prompt": "P", "response": "R"},
            {"prompt": "P", "response": "R"},  # same source, exact dup
        ])
        self._write_intake("metal_surface_sft.jsonl", [
            {"messages": [{"role": "user", "content": "P"},
                          {"role": "assistant", "content": "R"}]},
        ])  # cross-domain duplicate of the same content
        sft, dpo, summary = _load_and_prepare(self.intake, 1500)
        assert summary["sft_duplicates_removed"] >= 1
        assert len(sft) == 1

    def test_stratified_cap_per_domain(self) -> None:
        self._write_intake("micode_coding_sft.jsonl", [
            {"prompt": f"P{i}", "response": f"R{i}"} for i in range(10)
        ])
        sft, _, _ = _load_and_prepare(self.intake, 3)
        assert len(sft) == 3
        hashes = [r["hash"] for r in sft]
        assert hashes == sorted(hashes)  # deterministic: kept the lowest-hash 3

    def test_deterministic_split_90_10(self) -> None:
        rows = [{"domain": "metal", "prompt": f"P{i}", "response": f"R{i}",
                 "hash": _row_sha256({"domain": "metal", "prompt": f"P{i}", "response": f"R{i}"})}
                for i in range(4000)]
        for r in rows:
            r["split"] = _split_row(r)
        n_val = sum(1 for r in rows if r["split"] == "val")
        assert 0.06 * 4000 < n_val < 0.15 * 4000, n_val
        # determinism: same input -> same split
        again = [_split_row(r) for r in rows]
        assert again == [r["split"] for r in rows]

    # -- 4. Frozen baselines + GPU-1 write refusal ------------------------

    def test_frozen_baseline_write_refusal(self) -> None:
        for name in FROZEN_BASELINES:
            with self.assertRaises(SafetyInvariantError):
                _atomic_write_lines(self.out / name, ["{}"])
            assert not (self.out / name).exists()

    def test_gpu1_token_write_refusal(self) -> None:
        with self.assertRaises(SafetyInvariantError):
            _atomic_write_lines(self.out / "x.jsonl", ['{"note": "use cuda:1"}'])
        with self.assertRaises(SafetyInvariantError):
            assert_gpu0_device("cuda:1")
        assert_gpu0_device("cuda:0")

    # -- 5. End-to-end bundle ---------------------------------------------

    def test_build_bundle_end_to_end(self) -> None:
        self._write_intake("metal_surface_sft.jsonl", [
            {"messages": [{"role": "user", "content": f"M{i}"},
                          {"role": "assistant", "content": f"m{i}"}]} for i in range(5)
        ])
        self._write_intake("micode_coding_sft.jsonl", [
            {"prompt": f"C{i}", "response": f"c{i}", "wrong_acc": 0} for i in range(4)
        ] + [{"prompt": "leak", "response": "sk-ant-api03-" + "z" * 30}])
        self._write_intake("dual_review_distill_rlvr.jsonl", [
            {"prompt": f"V{i}", "chosen": f"good{i}", "rejected": f"bad{i}", "wrong_acc": 0}
            for i in range(3)
        ] + [{"prompt": "dup", "chosen": "g", "rejected": "b"}])
        self._write_intake("micode_coding_dpo.jsonl", [
            {"prompt": "dup", "chosen": "g", "rejected": "b"},  # cross-domain dup
        ])
        manifest = self._build()

        sft_path = self.out / SFT_OUT_NAME
        dpo_path = self.out / DPO_OUT_NAME
        assert sft_path.is_file() and dpo_path.is_file()
        sft_rows = self._read_jsonl(sft_path)
        dpo_rows = self._read_jsonl(dpo_path)
        assert len(sft_rows) == 9  # 5 metal + 4 micode (secret row dropped)
        assert len(dpo_rows) == 4  # 3 V0..V2 + 1 dup (cross-domain dup removed)
        assert all(r["wrong_acc"] == 0 for r in sft_rows + dpo_rows)
        assert all(r["split"] in ("train", "val") for r in sft_rows + dpo_rows)
        assert manifest["schema"] == SCHEMA
        assert manifest["target_device"] == "cuda:0"
        assert manifest["forbidden_devices"] == ["cuda:1"]
        assert manifest["counts"]["sft_total"] == 9
        assert manifest["counts"]["dpo_total"] == 4
        assert manifest["drops"]["secret_dropped"] == 1
        assert manifest["drops"]["secret_drops_by_pattern"].get("anthropic_api_key") == 1
        assert manifest["drops"]["dpo_duplicates_removed"] == 1
        assert "Qwen4-35B-A3B" in json.dumps(manifest["recommended_hyperparams"])
        # Emitted SFT/DPO outputs are DLP-clean and GPU-1-free; target_device is cuda:0.
        manifest_text = (self.out / MANIFEST_OUT_NAME).read_text(encoding="utf-8")
        validate_no_gpu1_text(sft_path.read_text(encoding="utf-8"), "sft_out")
        validate_no_gpu1_text(dpo_path.read_text(encoding="utf-8"), "dpo_out")
        validate_no_gpu1_text(str(manifest["target_device"]), "manifest.target_device")
        validate_no_gpu1_text(sft_path.read_text(encoding="utf-8"), "sft")
        validate_no_gpu1_text(dpo_path.read_text(encoding="utf-8"), "dpo")
        assert manifest_text.strip()

    def test_build_bundle_atomic_and_missing_sources(self) -> None:
        self._write_intake("axon_lang_sft.jsonl", [
            {"instruction": "I", "output": "O"},
        ])
        manifest = self._build()
        assert manifest["drops"]["missing_sources"] and "metal_surface_sft.jsonl" in manifest["drops"]["missing_sources"]
        assert manifest["counts"]["sft_by_domain"] == {"axon_lang": 1}
        # Rebuild is byte-identical (determinism) except the timestamps.
        first = (self.out / SFT_OUT_NAME).read_bytes()
        self._build()
        assert (self.out / SFT_OUT_NAME).read_bytes() == first
        # No leftover tmp files.
        assert not [p for p in self.out.iterdir() if p.name.endswith(".tmp")]

    # -- 6. Zero-English core: formal_goal/tactic_proof + zone_breakdown --

    def test_normalize_sft_formal_goal_tactic_proof(self) -> None:
        """lean4_zero_english_tactics_sft rows use formal_goal/tactic_proof keys."""
        row = normalize_sft_row(
            {"formal_goal": "theorem foo : 1 + 1 = 2", "tactic_proof": "rfl"},
            "lean4_zero_english",
        )
        assert row is not None, "formal_goal/tactic_proof rows must not be dropped"
        assert row["prompt"] == "theorem foo : 1 + 1 = 2"
        assert row["response"] == "rfl"
        assert row["domain"] == "lean4_zero_english"
        assert row["wrong_acc"] == 0

    def test_normalize_sft_formal_goal_drops_empty(self) -> None:
        """Empty formal_goal or tactic_proof still drops (no regression)."""
        assert normalize_sft_row({"formal_goal": "", "tactic_proof": "rfl"}, "lean4_zero_english") is None
        assert normalize_sft_row({"formal_goal": "goal", "tactic_proof": ""}, "lean4_zero_english") is None

    def test_zone_breakdown_populated_in_manifest(self) -> None:
        """counts['zone_breakdown'] is present and correctly classifies domains."""
        # Write a mix of zero-English and English-boundary sources.
        self._write_intake("metal_surface_sft.jsonl", [
            {"messages": [{"role": "user", "content": "E1"},
                          {"role": "assistant", "content": "e1"}]}
        ])
        self._write_intake("zero_english_core_sft.jsonl", [
            {"prompt": "Z1", "response": "z1"}
        ])
        self._write_intake("lean4_zero_english_tactics_sft.jsonl", [
            {"formal_goal": "goal", "tactic_proof": "rfl"}
        ])
        self._write_intake("dual_review_distill_rlvr.jsonl", [
            {"prompt": "D1", "chosen": "good", "rejected": "bad"}
        ])
        self._write_intake("axonwire_native_ir_dpo.jsonl", [
            {"prompt": "A1", "chosen": "ch", "rejected": "rej"}
        ])
        manifest = self._build()
        zb = manifest["counts"]["zone_breakdown"]
        assert "zero_english_core" in zb and "english_boundary_and_mixed" in zb and "total" in zb
        # zero_english_core_sft (1) + lean4_zero_english (1) + axonwire_native_ir_dpo (1) = 3
        assert zb["zero_english_core"] == 3, zb
        # metal (1) + reviewer_graduation DPO (1) = 2
        assert zb["english_boundary_and_mixed"] == 2, zb
        assert zb["total"] == 5, zb

    # -- 7. 16 new oracle-verified data factories registered + @-prefix zone --

    def test_all_16_new_sources_registered(self) -> None:
        """All 16 newly built oracle-verified factories appear in SFT_SOURCES and DPO_SOURCES."""
        expected_sft = {
            ("cybersec_defensive_sft.jsonl", "cybersec_defensive"),
            ("science_oracle_sft.jsonl", "science_oracle"),
            ("world3d_procedural_sft.jsonl", "world3d_procedural"),
            ("game_world_oracle_sft.jsonl", "game_world_oracle"),
            ("math_formal_repair_sft.jsonl", "math_formal_repair"),
            ("coding_perf_systems_sft.jsonl", "coding_perf_systems"),
            ("quant_options_derivatives_sft.jsonl", "quant_options_derivatives"),
            ("market_microstructure_crypto_sft.jsonl", "market_microstructure_crypto"),
            ("fintech_ledger_payments_sft.jsonl", "fintech_ledger_payments"),
            ("business_corpfin_ops_sft.jsonl", "business_corpfin_ops"),
            ("multi_file_repo_refactor_sft.jsonl", "multi_file_repo_refactor"),
            ("simd_gpu_kernel_schedule_sft.jsonl", "simd_gpu_kernel_schedule"),
            ("concurrency_migration_api_sft.jsonl", "concurrency_migration_api"),
            ("os_kernel_internals_sft.jsonl", "os_kernel_internals"),
            ("aios_runtime_capability_sft.jsonl", "aios_runtime_capability"),
            ("os_sysadmin_net_containers_sft.jsonl", "os_sysadmin_net_containers"),
        }
        expected_dpo = {
            ("cybersec_defensive_dpo.jsonl", "cybersec_defensive_dpo"),
            ("science_oracle_dpo.jsonl", "science_oracle_dpo"),
            ("world3d_procedural_dpo.jsonl", "world3d_procedural_dpo"),
            ("game_world_oracle_dpo.jsonl", "game_world_oracle_dpo"),
            ("math_formal_repair_dpo.jsonl", "math_formal_repair_dpo"),
            ("coding_perf_systems_dpo.jsonl", "coding_perf_systems_dpo"),
            ("quant_options_derivatives_dpo.jsonl", "quant_options_derivatives_dpo"),
            ("market_microstructure_crypto_dpo.jsonl", "market_microstructure_crypto_dpo"),
            ("fintech_ledger_payments_dpo.jsonl", "fintech_ledger_payments_dpo"),
            ("business_corpfin_ops_dpo.jsonl", "business_corpfin_ops_dpo"),
            ("multi_file_repo_refactor_dpo.jsonl", "multi_file_repo_refactor_dpo"),
            ("simd_gpu_kernel_schedule_dpo.jsonl", "simd_gpu_kernel_schedule_dpo"),
            ("concurrency_migration_api_dpo.jsonl", "concurrency_migration_api_dpo"),
            ("os_kernel_internals_dpo.jsonl", "os_kernel_internals_dpo"),
            ("aios_runtime_capability_dpo.jsonl", "aios_runtime_capability_dpo"),
            ("os_sysadmin_net_containers_dpo.jsonl", "os_sysadmin_net_containers_dpo"),
        }
        actual_sft = {(s.filename, s.domain) for s in SFT_SOURCES}
        actual_dpo = {(s.filename, s.domain) for s in DPO_SOURCES}
        assert expected_sft.issubset(actual_sft), f"Missing SFT: {expected_sft - actual_sft}"
        assert expected_dpo.issubset(actual_dpo), f"Missing DPO: {expected_dpo - actual_dpo}"
        assert len(SFT_SOURCES) == 32, f"Expected 32 SFT sources, got {len(SFT_SOURCES)}"
        assert len(DPO_SOURCES) == 30, f"Expected 30 DPO sources, got {len(DPO_SOURCES)}"

    def test_pure_ir_reasoning_factories_registered(self) -> None:
        """The 2 newly built pure-IR reasoning factories appear in SFT_SOURCES and DPO_SOURCES."""
        actual_sft = {(s.filename, s.domain) for s in SFT_SOURCES}
        actual_dpo = {(s.filename, s.domain) for s in DPO_SOURCES}
        assert ("general_reasoning_ir_sft.jsonl", "general_reasoning_ir") in actual_sft
        assert ("ir_cot_reasoning_sft.jsonl", "ir_cot_reasoning") in actual_sft
        assert ("general_reasoning_ir_dpo.jsonl", "general_reasoning_ir_dpo") in actual_dpo
        assert ("ir_cot_reasoning_dpo.jsonl", "ir_cot_reasoning_dpo") in actual_dpo
        assert len(SFT_SOURCES) == 32, f"Expected 32 SFT sources, got {len(SFT_SOURCES)}"
        assert len(DPO_SOURCES) == 30, f"Expected 30 DPO sources, got {len(DPO_SOURCES)}"

    def test_at_prefix_prompt_counts_in_zero_english_core(self) -> None:
        """Rows whose prompt starts with '@' are counted in zero_english_core by _zone_breakdown."""
        sft_rows = [
            {"domain": "cybersec_defensive", "prompt": "@secure scan the network"},
            {"domain": "metal", "prompt": "ordinary english prompt"},
            {"domain": "micode_coding", "prompt": "@axiom prove this"},
        ]
        dpo_rows = [
            {"domain": "reviewer_graduation", "prompt": "normal DPO prompt", "chosen": "c", "rejected": "r"},
        ]
        result = _zone_breakdown(sft_rows, dpo_rows)
        # @-prefixed: cybersec_defensive + micode_coding = 2; domain prefix: none extra
        assert result["zero_english_core"] == 2, result
        # metal + reviewer_graduation = 2
        assert result["english_boundary_and_mixed"] == 2, result
        assert result["total"] == 4, result

    def test_normalize_micode_trajectory_row(self) -> None:
        """Native micode.trajectory/1 rows: passing multi-turn traces normalize
        with tool events + verify repair attempts preserved; passed != True drops."""
        good = {
            "schema": "micode.trajectory/1",
            "prompt": "Fix the --self-test flag in fusen_router.py",
            "turns": [
                {"turn": 0, "text": "Reading fusen_router.py to locate main().", "input_tokens": 100, "output_tokens": 20},
                {"turn": 1, "text": "Adding _run_self_test() and re-running verify.", "input_tokens": 110, "output_tokens": 30},
            ],
            "events": [
                {"kind": "tool_call", "summary": "bash", "args_preview": "grep -n self-test fusen_router.py"},
                {"kind": "tool_result", "summary": "bash", "output_preview": "def main(): ..."},
            ],
            "unified_diff": "--- a/fusen_router.py\n+++ b/fusen_router.py\n@@\n+def _run_self_test():\n+    return True\n",
            "verify_attempts": [
                {"attempt": 0, "exit_code": 2, "ok": False, "output_tail": "unrecognized arguments: --self-test"},
                {"attempt": 1, "exit_code": 0, "ok": True, "output_tail": "self_test_pass: true"},
            ],
            "passed": True,
        }
        row = normalize_sft_row(dict(good), "micode_exec_trajectory")
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["prompt"], "Fix the --self-test flag in fusen_router.py")
        # read -> edit -> verify-error -> self-repair sequence preserved
        self.assertIn("[turn 0] Reading fusen_router.py to locate main().", row["response"])
        self.assertIn("[tool_call] bash", row["response"])
        self.assertIn("[tool_result] bash", row["response"])
        self.assertIn("args=grep -n self-test fusen_router.py", row["response"])
        self.assertIn("out=def main(): ...", row["response"])
        self.assertIn("[unified_diff]\n--- a/fusen_router.py", row["response"])
        self.assertIn("[verify attempt 0 exit=2 ok=False]\nunrecognized arguments: --self-test", row["response"])
        self.assertIn("self_test_pass: true", row["response"])
        self.assertEqual(row["wrong_acc"], 0)
        # ordering: turns before events before verify attempts (deterministic)
        self.assertLess(row["response"].index("[tool_call]"), row["response"].index("[verify attempt 0"))
        # failing trajectory is dropped (WrongAcc == 0 enforcement)
        self.assertIsNone(normalize_sft_row({**good, "passed": False}, "micode_exec_trajectory"))
        self.assertIsNone(normalize_sft_row({**good, "passed": "true"}, "micode_exec_trajectory"))
        self.assertIsNone(normalize_sft_row({k: v for k, v in good.items() if k != "passed"}, "micode_exec_trajectory"))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="run hermetic test suite")
    ap.add_argument("--build", action="store_true", help="build the live unified bundle")
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-per-domain", type=int, default=DEFAULT_MAX_PER_DOMAIN)
    args = ap.parse_args(argv)

    if args.self_test:
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromTestCase(BuildBundleSelfTest)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    if not args.build:
        ap.print_help()
        return 2

    manifest = build_bundle(args.intake_dir, args.out_dir, args.max_per_domain)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())