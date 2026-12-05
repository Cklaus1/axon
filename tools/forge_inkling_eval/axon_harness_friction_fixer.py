#!/usr/bin/env python3
"""Axon Harness Friction Fixer (New Loop #5 — Daily 01:30 ET, Pure CPU + optional $0 local micode).

Consumes:
  - `/var/lib/axon-forge/telemetry/tool_harness_friction.jsonl`
  - `/var/lib/axon-forge/telemetry/truncation_anatomy.jsonl`
  - `/var/lib/axon-forge/trainloop-intake/intake_summary.json`

Clusters recurring harness friction patterns:
  1. Tool-name aliasing splits (e.g., `bash` vs `_bash` vs `Bash`, `edit` vs `_edit`,
     `read` vs `_read`, `write` vs `_write`, `eval` vs `_eval`).
  2. Normalized tool error-signature clusters (`edit_miss`, `malformed_args`,
     `schema_err`, `timeout`, `perm_denied`, plus recurring error markers like
     `undo:self_overwrite` and `subprocess.run`).
  3. Truncation hotspots (`over_thinking` with `think_ratio=1.0`, `budget_cap`,
     `repetition_loop`).
  4. High-retry-per-session churn hotspots.

Ranks clusters by composite `frequency * (wasted_tokens_est + wasted_turns * 250)`
and emits:
  - `/var/lib/axon-forge/telemetry/harness_friction_remediations.jsonl`
  - `/var/lib/axon-forge/telemetry/HARNESS_FRICTION_REPORT.md` (with ET timestamps)

Optional `--propose-pr` (off in `--dry-run`, max 1 ticket/day in systemd timer):
  - Checks GPU0 `cere-inkling-dev.service` health (NEVER touches GPU 1!).
  - Creates an isolated git worktree `/tmp/wt-harness-friction-<slug>` off
    `origin/main` in `/home/cklaus/projects/aicoding/micode` (always cleaned up in `finally:`).
  - Spawns `$0` local `micode exec --no-skills --no-mcp --mode build --effort low --model claude-fusen-local`.
  - Gates strictly on:
      * `cargo test -p micode-core --release`
      * `cargo clippy -p micode-core --lib -- -D warnings`
  - Opens a clean PR (`cklaus <cklaus@fusen.world>`, NO co-author trailers) with
    baseline friction rate recorded for next-24h verification.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

SCHEMA_REMEDIATION = "axon.harness_friction.remediation/1"
SCHEMA_STATE = "axon.harness_friction.state/1"
SCHEMA_PR_LEDGER = "axon.harness_friction.pr_ledger/1"

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_FRICTION_PATH = DEFAULT_TELEMETRY_DIR / "tool_harness_friction.jsonl"
DEFAULT_TRUNCATION_PATH = DEFAULT_TELEMETRY_DIR / "truncation_anatomy.jsonl"
DEFAULT_INTAKE_SUMMARY_PATH = DEFAULT_INTAKE_DIR / "intake_summary.json"

DEFAULT_REMEDIATIONS_OUT = DEFAULT_TELEMETRY_DIR / "harness_friction_remediations.jsonl"
DEFAULT_REPORT_MD_OUT = DEFAULT_TELEMETRY_DIR / "HARNESS_FRICTION_REPORT.md"
DEFAULT_STATE_PATH = DEFAULT_TELEMETRY_DIR / "harness_friction_state.json"
DEFAULT_PR_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "harness_friction_pr_ledger.jsonl"
DEFAULT_MICODE_REPO = Path("/home/cklaus/projects/aicoding/micode")
DEFAULT_DEV_EVENTS_PATH = Path("/var/log/cere-inkling-dev/events.jsonl")

GIT_AUTHOR_NAME = "cklaus"
GIT_AUTHOR_EMAIL = "cklaus@fusen.world"

# Map canonical tool / error / truncation categories to concrete `micode-core` source files.
TOOL_TARGET_FILES: dict[str, list[str]] = {
    "alias_normalization": ["crates/micode-core/src/normalizer.rs", "crates/micode-core/src/dispatch.rs"],
    "edit": ["crates/micode-core/src/tools/fs_edit.rs", "crates/micode-core/src/editor_writes.rs"],
    "write": ["crates/micode-core/src/tools/fs_write.rs", "crates/micode-core/src/gate.rs"],
    "bash": ["crates/micode-core/src/tools/shell.rs", "crates/micode-core/src/normalizer.rs"],
    "read": ["crates/micode-core/src/tools/fs_read.rs"],
    "run_code": ["crates/micode-core/src/tools/run_code.rs", "crates/micode-core/src/tools/codemode_worker.rs"],
    "eval": ["crates/micode-core/src/tools/run_code.rs"],
    "apply_patch": ["crates/micode-core/src/tools/fs_edit.rs"],
    "truncation:over_thinking": ["crates/micode-core/src/budget.rs", "crates/micode-core/src/session_loop.rs"],
    "truncation:budget_cap": ["crates/micode-core/src/budget.rs", "crates/micode-core/src/tools/output_compact.rs"],
    "truncation:repetition_loop": ["crates/micode-core/src/convergence.rs", "crates/micode-core/src/convergence_policy.rs"],
}

ERROR_SIGNATURE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("undo_self_overwrite", re.compile(r"undo:self_overwrite", re.IGNORECASE)),
    ("gate_flagged_heredoc_subprocess", re.compile(r"gate flagged|heredoc|subprocess\.run", re.IGNORECASE)),
    ("stale_hash_or_anchor_miss", re.compile(r"stale|hash|anchor|old_string|not found", re.IGNORECASE)),
    ("json_schema_mismatch", re.compile(r"schema|missing field|invalid type|deserialize", re.IGNORECASE)),
    ("timeout_exceeded", re.compile(r"timeout|timed out|deadline", re.IGNORECASE)),
    ("permission_denied", re.compile(r"permission denied|perm_denied|eacces", re.IGNORECASE)),
)

CmdResult = dict[str, Any]
CmdRunner = Callable[..., CmdResult]


def format_timestamps(now_utc: dt.datetime | None = None) -> tuple[str, str]:
    now = now_utc or dt.datetime.now(UTC_TZ)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC_TZ)
    return (
        now.astimezone(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
    )


def ensure_cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    parts = [p for p in env.get("PATH", "").split(":") if p]
    for b in ("/root/.cargo/bin", "/home/cklaus/.cargo/bin", "/usr/local/bin"):
        if b not in parts and Path(b).is_dir():
            parts.insert(0, b)
    env["PATH"] = ":".join(parts)
    return env


def default_runner(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    timeout: int = 240,
) -> CmdResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=ensure_cargo_env(),
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "rc": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "wall_s": round(time.monotonic() - t0, 3),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "rc": 124,
            "stdout": str(exc.stdout or ""),
            "stderr": f"timeout after {timeout}s",
            "wall_s": round(time.monotonic() - t0, 3),
            "timed_out": True,
        }
    except OSError as exc:
        return {
            "ok": False,
            "rc": 127,
            "stdout": "",
            "stderr": str(exc),
            "wall_s": round(time.monotonic() - t0, 3),
            "timed_out": False,
        }


def canonical_tool_name(name: str) -> str:
    """Normalize tool aliases (`_bash`, `Bash`, `bash` -> `bash`; `_edit` -> `edit`)."""
    raw = (name or "").strip()
    if raw.startswith("/"):
        return raw.lower()
    stripped = raw.lstrip("_").lower()
    return stripped or raw.lower()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def deduplicate_friction_snapshots(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep latest/highest snapshot per `(tool_name, error_kind)` so repeated capture runs don't double-count."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    dup_count = 0
    for r in rows:
        key = (str(r.get("tool_name") or ""), str(r.get("error_kind") or ""))
        prev = latest.get(key)
        if prev is not None:
            dup_count += 1
            cur_rank = (str(r.get("ts_utc") or ""), int(r.get("error_count") or 0), int(r.get("wasted_tokens_est") or 0))
            prev_rank = (str(prev.get("ts_utc") or ""), int(prev.get("error_count") or 0), int(prev.get("wasted_tokens_est") or 0))
            if cur_rank >= prev_rank:
                latest[key] = r
        else:
            latest[key] = r
    return list(latest.values()), dup_count


def extract_error_signatures(sample_errors: list[str]) -> list[str]:
    sigs: Counter[str] = Counter()
    for err in sample_errors:
        matched = False
        for sig_name, rx in ERROR_SIGNATURE_PATTERNS:
            if rx.search(err):
                sigs[sig_name] += 1
                matched = True
        if not matched and err.strip():
            sigs["generic_tool_error"] += 1
    return [k for k, _ in sigs.most_common(4)]


def make_ticket_id(category: str, key: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", f"{category}-{key}".lower()).strip("-")
    h = hashlib.sha256(f"{category}:{key}".encode("utf-8")).hexdigest()[:8]
    return f"friction-{slug[:36]}-{h}"


def analyze_friction_and_truncation(
    friction_rows: list[dict[str, Any]],
    truncation_rows: list[dict[str, Any]],
    intake_summary: dict[str, Any],
    *,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Cluster tool aliasing, error signatures, retry churn, and truncation hotspots into ranked remediation tickets."""
    ts_utc, ts_et = format_timestamps(now_utc)
    dedup_friction, snapshot_dups = deduplicate_friction_snapshots(friction_rows)

    top_live_tools: dict[str, int] = {
        str(k): int(v)
        for k, v in (intake_summary.get("top_live_tools") or {}).items()
        if isinstance(v, (int, float))
    }
    total_live_tool_calls = sum(top_live_tools.values())

    tickets: list[dict[str, Any]] = []

    # --- Cluster Family 1: Tool-name aliasing splits (e.g. bash/_bash/Bash, edit/_edit) ---
    alias_groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "variants_live_calls": {},
            "variants_friction_errors": Counter(),
            "variants_friction_retries": Counter(),
            "variants_wasted_tokens": Counter(),
            "unique_sessions_sum": 0,
        }
    )
    for tname, calls in top_live_tools.items():
        canon = canonical_tool_name(tname)
        alias_groups[canon]["variants_live_calls"][tname] = calls

    for r in dedup_friction:
        tname = str(r.get("tool_name") or "")
        canon = canonical_tool_name(tname)
        g = alias_groups[canon]
        g["variants_friction_errors"][tname] += int(r.get("error_count") or 0)
        g["variants_friction_retries"][tname] += int(r.get("retry_count") or 0)
        g["variants_wasted_tokens"][tname] += int(r.get("wasted_tokens_est") or 0)
        g["unique_sessions_sum"] += int(r.get("unique_sessions") or 0)

    alias_splits: list[dict[str, Any]] = []
    for canon, g in sorted(alias_groups.items()):
        all_variants = sorted(
            set(g["variants_live_calls"].keys()) | set(g["variants_friction_errors"].keys())
        )
        if len(all_variants) < 2:
            continue
        total_alias_calls = sum(g["variants_live_calls"].values())
        non_canon_calls = sum(v for k, v in g["variants_live_calls"].items() if k != canon)
        total_errs = sum(g["variants_friction_errors"].values())
        total_retries = sum(g["variants_friction_retries"].values())
        total_tok = sum(g["variants_wasted_tokens"].values())
        alias_info = {
            "canonical_tool": canon,
            "variants": all_variants,
            "live_calls_by_variant": g["variants_live_calls"],
            "total_live_calls": total_alias_calls,
            "non_canonical_calls": non_canon_calls,
            "friction_errors_by_variant": dict(g["variants_friction_errors"]),
            "total_friction_errors": total_errs,
            "total_friction_retries": total_retries,
            "wasted_tokens_est": total_tok,
        }
        alias_splits.append(alias_info)

        # Frequency = non-canonical calls + friction errors across split aliases
        freq = max(1, total_errs + (non_canon_calls // 10))
        wasted_turns = max(total_retries, non_canon_calls // 25)
        impact = round(freq * (total_tok + wasted_turns * 250) / 1000.0, 2)
        rate_per_1k = (
            round((total_errs / max(1, total_alias_calls)) * 1000.0, 2)
            if total_alias_calls > 0
            else 0.0
        )
        tickets.append(
            {
                "schema": SCHEMA_REMEDIATION,
                "ticket_id": make_ticket_id("tool_alias", canon),
                "category": "tool_name_aliasing",
                "cluster_key": f"alias:{canon}",
                "canonical_tool": canon,
                "variants": all_variants,
                "frequency": total_errs + non_canon_calls,
                "error_count": total_errs,
                "wasted_turns": total_retries,
                "wasted_tokens_est": total_tok,
                "unique_sessions": g["unique_sessions_sum"],
                "impact_score": impact,
                "baseline_friction_rate": {
                    "errors": total_errs,
                    "retries": total_retries,
                    "wasted_tokens_est": total_tok,
                    "live_calls_for_tool": total_alias_calls,
                    "non_canonical_calls": non_canon_calls,
                    "errors_per_1k_calls": rate_per_1k,
                    "recorded_at_utc": ts_utc,
                    "recorded_at_et": ts_et,
                },
                "target_repo": "micode",
                "target_files": TOOL_TARGET_FILES["alias_normalization"],
                "recommended_fix": (
                    f"Canonicalize tool aliases {all_variants} -> `{canon}` in micode-core "
                    f"normalizer/dispatcher before schema validation and telemetry attribution "
                    f"(currently {non_canon_calls} non-canonical calls and {total_errs} errors / "
                    f"{total_tok} wasted tokens)."
                ),
                "evidence": alias_info,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
            }
        )

    # --- Cluster Family 2: Normalized tool error-signature & retry clusters ---
    err_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in dedup_friction:
        canon = canonical_tool_name(str(r.get("tool_name") or ""))
        ekind = str(r.get("error_kind") or "unknown")
        err_groups[(canon, ekind)].append(r)

    for (canon, ekind), items in sorted(err_groups.items()):
        err_sum = sum(int(x.get("error_count") or 0) for x in items)
        ret_sum = sum(int(x.get("retry_count") or 0) for x in items)
        tok_sum = sum(int(x.get("wasted_tokens_est") or 0) for x in items)
        sess_sum = sum(int(x.get("unique_sessions") or 0) for x in items)
        raw_tools = sorted({str(x.get("tool_name") or "") for x in items})
        sample_errors: list[str] = []
        fixes: list[str] = []
        for x in items:
            for se in x.get("sample_errors") or []:
                if isinstance(se, str) and se not in sample_errors:
                    sample_errors.append(se[:180])
            fx = str(x.get("recommended_harness_fix") or "").strip()
            if fx and fx not in fixes:
                fixes.append(fx)
        signatures = extract_error_signatures(sample_errors)
        retries_per_session = round(ret_sum / max(1, sess_sum), 2)
        impact = round(err_sum * (tok_sum + ret_sum * 250) / 1000.0, 2)
        tool_calls = sum(v for k, v in top_live_tools.items() if canonical_tool_name(k) == canon)
        rate_per_1k = (
            round((err_sum / max(1, tool_calls)) * 1000.0, 2)
            if tool_calls > 0
            else round((err_sum / max(1, total_live_tool_calls)) * 1000.0, 2)
        )
        # Focus actionable tickets on clusters with meaningful volume (>= 5 errors or >= 1000 wasted tokens).
        if err_sum < 5 and tok_sum < 1000:
            continue

        cat = "repeated_retry_hotspot" if retries_per_session >= 3.0 else "error_signature_cluster"
        target_files = TOOL_TARGET_FILES.get(canon, TOOL_TARGET_FILES["alias_normalization"])
        base_fix = fixes[0] if fixes else f"Harden `{canon}` handling for `{ekind}` errors."
        if "undo_self_overwrite" in signatures:
            base_fix += " Investigate `undo:self_overwrite` gate false-positives on heredoc/edit flows."

        tickets.append(
            {
                "schema": SCHEMA_REMEDIATION,
                "ticket_id": make_ticket_id("tool_error", f"{canon}-{ekind}"),
                "category": cat,
                "cluster_key": f"{canon}:{ekind}",
                "canonical_tool": canon,
                "variants": raw_tools,
                "error_kind": ekind,
                "error_signatures": signatures,
                "frequency": err_sum,
                "error_count": err_sum,
                "wasted_turns": ret_sum,
                "retries_per_session": retries_per_session,
                "wasted_tokens_est": tok_sum,
                "unique_sessions": sess_sum,
                "impact_score": impact,
                "baseline_friction_rate": {
                    "errors": err_sum,
                    "retries": ret_sum,
                    "retries_per_session": retries_per_session,
                    "wasted_tokens_est": tok_sum,
                    "live_calls_for_tool": tool_calls,
                    "errors_per_1k_calls": rate_per_1k,
                    "recorded_at_utc": ts_utc,
                    "recorded_at_et": ts_et,
                },
                "target_repo": "micode",
                "target_files": target_files,
                "recommended_fix": base_fix,
                "evidence": {
                    "raw_tools": raw_tools,
                    "signatures": signatures,
                    "sample_errors": sample_errors[:3],
                },
                "ts_utc": ts_utc,
                "ts_et": ts_et,
            }
        )

    # --- Cluster Family 3: Truncation anatomy hotspots ---
    trunc_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in truncation_rows:
        rc = str(r.get("root_cause") or "unknown")
        model = str(r.get("model") or "unknown")
        eff = str(r.get("reasoning_effort") or "default")
        trunc_groups[(rc, model, eff)].append(r)

    truncation_summary: list[dict[str, Any]] = []
    for (rc, model, eff), items in sorted(trunc_groups.items()):
        cnt = len(items)
        comp_tok = sum(int(x.get("completion_tokens") or 0) for x in items)
        think_tok = sum(int(x.get("think_tokens") or 0) for x in items)
        avg_think_ratio = round(
            sum(float(x.get("think_ratio") or 0.0) for x in items) / max(1, cnt), 3
        )
        rep_hits = sum(1 for x in items if x.get("repetition_detected"))
        max_caps = sorted({int(x.get("max_tokens") or 0) for x in items})
        tinfo = {
            "root_cause": rc,
            "model": model,
            "reasoning_effort": eff,
            "count": cnt,
            "wasted_completion_tokens": comp_tok,
            "think_tokens": think_tok,
            "avg_think_ratio": avg_think_ratio,
            "repetition_hits": rep_hits,
            "max_tokens_seen": max_caps,
        }
        truncation_summary.append(tinfo)

        # Wasted tokens: over_thinking wastes 100% of think_tokens; budget_cap/repetition waste completion_tokens.
        wasted_tok = max(comp_tok, think_tok)
        impact = round(cnt * (wasted_tok + cnt * 250) / 1000.0, 2)
        if rc == "over_thinking":
            fix_msg = (
                f"Enforce thinking-token budget cap / early-stop transition to answer phase for "
                f"`{model}` (effort=`{eff}`): {cnt} truncations burned {think_tok} think tokens "
                f"(avg think_ratio={avg_think_ratio}, 0 code tokens emitted)."
            )
        elif rc == "repetition_loop":
            fix_msg = (
                f"Tighten n-gram repetition loop guard for `{model}` so runaway loops abort earlier "
                f"before burning {comp_tok} completion tokens."
            )
        else:
            fix_msg = (
                f"Adjust default/adaptive `max_tokens` ceiling or continuation handoff for `{model}` "
                f"(effort=`{eff}`, caps seen={max_caps}) to avoid {cnt} hard `budget_cap` truncations."
            )

        tickets.append(
            {
                "schema": SCHEMA_REMEDIATION,
                "ticket_id": make_ticket_id("truncation", f"{rc}-{model}-{eff}"),
                "category": "truncation_hotspot",
                "cluster_key": f"trunc:{rc}:{model}:{eff}",
                "canonical_tool": f"truncation:{rc}",
                "variants": [model],
                "frequency": cnt,
                "error_count": cnt,
                "wasted_turns": cnt,
                "wasted_tokens_est": wasted_tok,
                "unique_sessions": cnt,
                "impact_score": impact,
                "baseline_friction_rate": {
                    "truncations": cnt,
                    "wasted_tokens_est": wasted_tok,
                    "avg_think_ratio": avg_think_ratio,
                    "truncations_total_in_window": len(truncation_rows),
                    "recorded_at_utc": ts_utc,
                    "recorded_at_et": ts_et,
                },
                "target_repo": "micode",
                "target_files": TOOL_TARGET_FILES.get(
                    f"truncation:{rc}", TOOL_TARGET_FILES["truncation:budget_cap"]
                ),
                "recommended_fix": fix_msg,
                "evidence": tinfo,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
            }
        )

    # Rank all remediation tickets strictly by impact_score descending, then wasted_tokens_est, then frequency.
    tickets.sort(
        key=lambda t: (
            -float(t.get("impact_score") or 0.0),
            -int(t.get("wasted_tokens_est") or 0),
            -int(t.get("frequency") or 0),
            str(t.get("ticket_id") or ""),
        )
    )
    for rank, t in enumerate(tickets, 1):
        t["rank"] = rank

    total_errors = sum(int(r.get("error_count") or 0) for r in dedup_friction)
    total_retries = sum(int(r.get("retry_count") or 0) for r in dedup_friction)
    total_wasted_tokens = sum(int(r.get("wasted_tokens_est") or 0) for r in dedup_friction) + sum(
        int(r.get("completion_tokens") or 0) for r in truncation_rows
    )
    overall_errors_per_1k = (
        round((total_errors / max(1, total_live_tool_calls)) * 1000.0, 2)
        if total_live_tool_calls > 0
        else 0.0
    )

    return {
        "schema": SCHEMA_REMEDIATION,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "inputs": {
            "raw_friction_rows": len(friction_rows),
            "deduped_friction_rows": len(dedup_friction),
            "snapshot_duplicates_collapsed": snapshot_dups,
            "truncation_rows": len(truncation_rows),
            "total_live_tool_calls": total_live_tool_calls,
            "hard_outcome_sessions": intake_summary.get("hard_outcome_sessions_indexed"),
            "tool_recovery_chains": intake_summary.get("tool_recovery_chains_harvested"),
        },
        "global_baseline": {
            "total_friction_errors": total_errors,
            "total_friction_retries": total_retries,
            "total_truncations": len(truncation_rows),
            "total_wasted_tokens_est": total_wasted_tokens,
            "overall_errors_per_1k_calls": overall_errors_per_1k,
            "recorded_at_utc": ts_utc,
            "recorded_at_et": ts_et,
        },
        "alias_splits": alias_splits,
        "truncation_summary": truncation_summary,
        "remediations": tickets,
    }


def render_markdown_report(analysis: dict[str, Any]) -> str:
    inp = analysis["inputs"]
    gb = analysis["global_baseline"]
    lines: list[str] = [
        "# Axon Harness Friction & Truncation Remediation Report",
        "",
        f"- **Generated (ET):** `{analysis['ts_et']}` (`{analysis['ts_utc']}`)",
        f"- **Inputs:** `{inp['raw_friction_rows']}` friction rows (`{inp['deduped_friction_rows']}` unique after collapsing `{inp['snapshot_duplicates_collapsed']}` snapshots), `{inp['truncation_rows']}` truncation rows, `{inp['total_live_tool_calls']}` live tool calls",
        f"- **Global 24h Verification Baseline:** `{gb['total_friction_errors']}` errors, `{gb['total_friction_retries']}` retries, `{gb['total_truncations']}` truncations, `{gb['total_wasted_tokens_est']:,}` wasted tokens (`{gb['overall_errors_per_1k_calls']}` errors / 1k live tool calls)",
        "",
        "## Ranked Remediation Backlog (Frequency × Wasted Tokens/Turns)",
        "",
        "| Rank | Ticket ID | Category | Cluster | Freq | Wasted Turns | Wasted Tokens | Impact Score | Target File(s) |",
        "|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for t in analysis["remediations"][:15]:
        tfiles = ", ".join(f"`{Path(p).name}`" for p in t.get("target_files") or [])
        lines.append(
            f"| {t['rank']} | `{t['ticket_id']}` | `{t['category']}` | `{t['cluster_key']}` "
            f"| {t['frequency']} | {t['wasted_turns']} | {t['wasted_tokens_est']:,} "
            f"| {t['impact_score']:,.2f} | {tfiles} |"
        )
    lines.append("")

    lines.append("## Tool-Name Aliasing Splits (`intake_summary.json` + Friction Telemetry)")
    lines.append("")
    if analysis["alias_splits"]:
        lines.append("| Canonical | Variants | Live Calls Split | Non-Canonical Calls | Friction Errors | Wasted Tokens |")
        lines.append("|---|---|---|---:|---:|---:|")
        for a in analysis["alias_splits"]:
            vsplit = ", ".join(f"`{k}`={v}" for k, v in sorted(a["live_calls_by_variant"].items()))
            lines.append(
                f"| `{a['canonical_tool']}` | `{', '.join(a['variants'])}` | {vsplit or '-'} "
                f"| {a['non_canonical_calls']:,} | {a['total_friction_errors']} | {a['wasted_tokens_est']:,} |"
            )
    else:
        lines.append("_No tool-name aliasing splits detected._")
    lines.append("")

    lines.append("## Truncation Anatomy Breakdown")
    lines.append("")
    if analysis["truncation_summary"]:
        lines.append("| Root Cause | Model | Effort | Count | Wasted Completion Tok | Think Tok | Avg Think Ratio | Caps Seen |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|")
        for tr in analysis["truncation_summary"]:
            lines.append(
                f"| `{tr['root_cause']}` | `{tr['model']}` | `{tr['reasoning_effort']}` "
                f"| {tr['count']} | {tr['wasted_completion_tokens']:,} | {tr['think_tokens']:,} "
                f"| {tr['avg_think_ratio']} | `{tr['max_tokens_seen']}` |"
            )
    else:
        lines.append("_No truncation rows found._")
    lines.append("")

    lines.append("## Top 5 Recommended Harness Fixes")
    lines.append("")
    for t in analysis["remediations"][:5]:
        lines.append(f"### #{t['rank']} `{t['ticket_id']}` (`{t['cluster_key']}`)")
        lines.append(f"- **Fix:** {t['recommended_fix']}")
        lines.append(f"- **Target Files:** {', '.join(f'`{p}`' for p in t.get('target_files') or [])}")
        lines.append(f"- **Baseline for +24h check:** `{json.dumps(t['baseline_friction_rate'], sort_keys=True)}`")
        lines.append("")

    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def persist_remediation_artifacts(
    analysis: dict[str, Any],
    *,
    remediations_out: Path = DEFAULT_REMEDIATIONS_OUT,
    report_md_out: Path = DEFAULT_REPORT_MD_OUT,
) -> None:
    jsonl_body = "".join(
        json.dumps(t, sort_keys=True) + "\n" for t in analysis["remediations"]
    )
    atomic_write_text(remediations_out, jsonl_body)
    atomic_write_text(report_md_out, render_markdown_report(analysis))


def check_gpu0_dev_health(
    *,
    runner: CmdRunner = default_runner,
    events_path: Path = DEFAULT_DEV_EVENTS_PATH,
) -> tuple[bool, dict[str, Any]]:
    """Verify GPU0 `cere-inkling-dev.service` is active/healthy (NEVER touches GPU 1!)."""
    res = runner(["systemctl", "is-active", "cere-inkling-dev.service"], timeout=10)
    active_str = str(res.get("stdout") or "").strip()
    is_active = res.get("rc") == 0 and active_str == "active"
    preempted = False
    if events_path.is_file():
        try:
            lines = [ln.strip() for ln in events_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if lines:
                ev = json.loads(lines[-1])
                if isinstance(ev, dict) and (ev.get("event") == "watch_stop" or ev.get("outcome") in ("failed", "crashed")):
                    preempted = True
        except (OSError, json.JSONDecodeError):
            pass
    healthy = is_active and not preempted
    return healthy, {
        "service": "cere-inkling-dev.service",
        "is_active": is_active,
        "active_state": active_str,
        "preempted": preempted,
        "healthy": healthy,
    }


def cleanup_worktree(repo_root: Path, worktree: Path, branch: str, runner: CmdRunner) -> None:
    try:
        runner(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(worktree)], timeout=60)
    except Exception:
        pass
    if worktree.exists():
        shutil.rmtree(worktree, ignore_errors=True)
    try:
        runner(["git", "-C", str(repo_root), "worktree", "prune"], timeout=30)
    except Exception:
        pass
    if branch:
        try:
            runner(["git", "-C", str(repo_root), "branch", "-D", branch], timeout=30)
        except Exception:
            pass


def build_friction_pr_prompt(ticket: dict[str, Any]) -> str:
    targets = ", ".join(ticket.get("target_files") or ["crates/micode-core/src/normalizer.rs"])
    return (
        f"Fix harness friction ticket `{ticket['ticket_id']}` (`{ticket['cluster_key']}`, "
        f"category=`{ticket['category']}`). "
        f"Recommended fix: {ticket['recommended_fix']} "
        f"Edit ONLY within these target file(s) in `micode-core`: {targets}. "
        f"Add a focused unit test in the modified file verifying the fix. "
        f"Keep the diff minimal, idiomatic Rust, passing `cargo test -p micode-core --release` "
        f"and `cargo clippy -p micode-core --lib -- -D warnings`."
    )


def propose_micode_pr_for_ticket(
    ticket: dict[str, Any],
    *,
    micode_repo: Path = DEFAULT_MICODE_REPO,
    micode_timeout: int = 240,
    runner: CmdRunner = default_runner,
    skip_push_pr: bool = False,
) -> dict[str, Any]:
    """Run isolated micode worktree -> $0 local micode -> cargo test/clippy -> clean PR."""
    ts_utc, ts_et = format_timestamps()
    tid = ticket["ticket_id"]
    slug = re.sub(r"[^a-z0-9_-]+", "-", tid.lower()).strip("-")[:48]
    worktree = Path(f"/tmp/wt-harness-friction-{slug}")
    branch = f"fix/{slug}"

    rec: dict[str, Any] = {
        "schema": SCHEMA_PR_LEDGER,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "ticket_id": tid,
        "cluster_key": ticket.get("cluster_key"),
        "branch": branch,
        "worktree": str(worktree),
        "status": "failed_unknown",
        "pr_url": "",
        "baseline_friction_rate": ticket.get("baseline_friction_rate"),
        "error": "",
    }

    try:
        if worktree.exists():
            cleanup_worktree(micode_repo, worktree, branch, runner)

        runner(["git", "-C", str(micode_repo), "fetch", "origin", "main", "--quiet"], timeout=60)
        base_ref = "origin/main"
        chk = runner(["git", "-C", str(micode_repo), "rev-parse", "--verify", base_ref], timeout=15)
        if not chk.get("ok"):
            base_ref = "HEAD"

        wt_res = runner(
            ["git", "-C", str(micode_repo), "worktree", "add", "-B", branch, str(worktree), base_ref],
            timeout=60,
        )
        if not wt_res.get("ok"):
            rec["status"] = "failed_worktree"
            rec["error"] = str(wt_res.get("stderr") or "")[-300:]
            return rec

        prompt = build_friction_pr_prompt(ticket)
        mc_res = runner(
            [
                "micode",
                "exec",
                "--no-skills",
                "--no-mcp",
                "--mode",
                "build",
                "--effort",
                "low",
                "--model",
                "claude-fusen-local",
                "--",
                prompt,
            ],
            cwd=worktree,
            timeout=micode_timeout,
        )
        rec["micode_rc"] = mc_res.get("rc")
        rec["micode_wall_s"] = mc_res.get("wall_s")
        if not mc_res.get("ok"):
            rec["status"] = "failed_micode_timeout" if mc_res.get("timed_out") else "failed_micode"
            rec["error"] = str(mc_res.get("stderr") or mc_res.get("stdout") or "")[-300:]
            return rec

        st_res = runner(["git", "-C", str(worktree), "status", "--porcelain"], timeout=30)
        changed = [ln[3:].strip().split(" -> ")[-1] for ln in str(st_res.get("stdout") or "").splitlines() if ln.strip()]
        if not changed:
            rec["status"] = "failed_empty_diff"
            rec["error"] = "micode produced no file changes"
            return rec
        allowed = set(ticket.get("target_files") or [])
        disallowed = [p for p in changed if allowed and p not in allowed]
        if disallowed:
            rec["status"] = "failed_scope_violation"
            rec["error"] = f"edited files outside allowed targets {sorted(allowed)}: {disallowed}"
            return rec

        test_res = runner(["cargo", "test", "-p", "micode-core", "--release"], cwd=worktree, timeout=600)
        rec["cargo_test_rc"] = test_res.get("rc")
        rec["cargo_test_wall_s"] = test_res.get("wall_s")
        if not test_res.get("ok"):
            rec["status"] = "failed_cargo_test"
            rec["error"] = str(test_res.get("stderr") or "")[-300:]
            return rec

        clippy_res = runner(
            ["cargo", "clippy", "-p", "micode-core", "--lib", "--", "-D", "warnings"],
            cwd=worktree,
            timeout=600,
        )
        rec["cargo_clippy_rc"] = clippy_res.get("rc")
        rec["cargo_clippy_wall_s"] = clippy_res.get("wall_s")
        if not clippy_res.get("ok"):
            rec["status"] = "failed_cargo_clippy"
            rec["error"] = str(clippy_res.get("stderr") or "")[-300:]
            return rec

        runner(["git", "-C", str(worktree), "add", "--"] + changed, timeout=30)
        commit_msg = (
            f"fix(micode-core): remediate harness friction {ticket['cluster_key']} ({tid})\n\n"
            f"Automated harness friction fix from Axon Loop #5.\n"
            f"Gate: cargo test -p micode-core --release + clippy --lib -D warnings PASS."
        )
        commit_res = runner(
            [
                "git",
                "-C",
                str(worktree),
                "-c",
                f"user.name={GIT_AUTHOR_NAME}",
                "-c",
                f"user.email={GIT_AUTHOR_EMAIL}",
                "commit",
                "-m",
                commit_msg,
            ],
            timeout=60,
        )
        if not commit_res.get("ok"):
            rec["status"] = "failed_git_commit"
            rec["error"] = str(commit_res.get("stderr") or "")[-300:]
            return rec

        if skip_push_pr:
            rec["status"] = "committed_no_push"
            return rec

        push_res = runner(["git", "-C", str(worktree), "push", "-u", "origin", branch], timeout=120)
        if not push_res.get("ok"):
            rec["status"] = "failed_git_push"
            rec["error"] = str(push_res.get("stderr") or "")[-300:]
            return rec

        pr_body = "\n".join(
            [
                "## Automated Harness Friction Remediation (Axon Loop #5)",
                "",
                f"- **Ticket ID:** `{tid}`",
                f"- **Cluster:** `{ticket['cluster_key']}` (`{ticket['category']}`)",
                f"- **Impact Score:** `{ticket['impact_score']}` (freq=`{ticket['frequency']}`, "
                f"wasted_turns=`{ticket['wasted_turns']}`, wasted_tokens=`{ticket['wasted_tokens_est']:,}`)",
                f"- **Generated (ET):** `{ts_et}`",
                "",
                "### Verification Gates",
                f"- `cargo test -p micode-core --release`: **PASS** (`{rec['cargo_test_wall_s']}s`)",
                f"- `cargo clippy -p micode-core --lib -- -D warnings`: **PASS** (`{rec['cargo_clippy_wall_s']}s`)",
                "",
                "### Baseline Friction Rate (For Next-24h Post-Merge Verification)",
                "```json",
                json.dumps(ticket["baseline_friction_rate"], indent=2, sort_keys=True),
                "```",
            ]
        )
        pr_res = runner(
            [
                "gh",
                "pr",
                "create",
                "--base",
                "main",
                "--head",
                branch,
                "--title",
                f"fix(micode-core): remediate {ticket['cluster_key']} harness friction",
                "--body",
                pr_body,
            ],
            cwd=worktree,
            timeout=90,
        )
        if not pr_res.get("ok"):
            rec["status"] = "failed_gh_pr_create"
            rec["error"] = str(pr_res.get("stderr") or "")[-300:]
            return rec

        rec["pr_url"] = str(pr_res.get("stdout") or "").strip().splitlines()[-1]
        rec["status"] = "pr_opened"
        return rec
    finally:
        cleanup_worktree(micode_repo, worktree, branch, runner)


def run_friction_fixer(
    *,
    dry_run: bool = False,
    propose_pr: bool = False,
    max_prs: int = 1,
    micode_timeout: int = 240,
    friction_path: Path = DEFAULT_FRICTION_PATH,
    truncation_path: Path = DEFAULT_TRUNCATION_PATH,
    intake_summary_path: Path = DEFAULT_INTAKE_SUMMARY_PATH,
    remediations_out: Path = DEFAULT_REMEDIATIONS_OUT,
    report_md_out: Path = DEFAULT_REPORT_MD_OUT,
    state_path: Path = DEFAULT_STATE_PATH,
    pr_ledger_path: Path = DEFAULT_PR_LEDGER_PATH,
    micode_repo: Path = DEFAULT_MICODE_REPO,
    dev_events_path: Path = DEFAULT_DEV_EVENTS_PATH,
    runner: CmdRunner = default_runner,
    skip_push_pr: bool = False,
) -> dict[str, Any]:
    friction_rows = load_jsonl(friction_path)
    truncation_rows = load_jsonl(truncation_path)
    intake_summary = load_json_dict(intake_summary_path)

    analysis = analyze_friction_and_truncation(friction_rows, truncation_rows, intake_summary)
    pr_attempts: list[dict[str, Any]] = []

    if not dry_run:
        persist_remediation_artifacts(
            analysis,
            remediations_out=remediations_out,
            report_md_out=report_md_out,
        )

    if propose_pr and not dry_run and max_prs > 0:
        gpu0_ok, gpu0_info = check_gpu0_dev_health(runner=runner, events_path=dev_events_path)
        analysis["gpu0_dev_health"] = gpu0_info
        if not gpu0_ok:
            pr_attempts.append(
                {
                    "schema": SCHEMA_PR_LEDGER,
                    "ts_utc": analysis["ts_utc"],
                    "ts_et": analysis["ts_et"],
                    "status": "deferred_gpu0_dev_unhealthy",
                    "gpu0_dev_health": gpu0_info,
                }
            )
        else:
            state = load_json_dict(state_path)
            if not isinstance(state.get("tickets"), dict):
                state = {"schema": SCHEMA_STATE, "tickets": {}}
            tracked = state["tickets"]
            opened = 0
            for t in analysis["remediations"]:
                if opened >= max_prs:
                    break
                tid = t["ticket_id"]
                prev = tracked.get(tid) or {}
                if prev.get("status") in ("pr_opened", "merged", "quarantined"):
                    continue
                # Verify at least one target file exists in micode_repo before spawning micode.
                existing_targets = [p for p in (t.get("target_files") or []) if (micode_repo / p).is_file()]
                if not existing_targets:
                    continue
                t_scoped = dict(t)
                t_scoped["target_files"] = existing_targets
                rec = propose_micode_pr_for_ticket(
                    t_scoped,
                    micode_repo=micode_repo,
                    micode_timeout=micode_timeout,
                    runner=runner,
                    skip_push_pr=skip_push_pr,
                )
                pr_attempts.append(rec)
                pr_ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with pr_ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                attempts_n = int(prev.get("attempts") or 0) + 1
                tracked[tid] = {
                    "status": "pr_opened" if rec["status"] == "pr_opened" else ("quarantined" if attempts_n >= 2 else "attempted"),
                    "attempts": attempts_n,
                    "last_attempt_utc": rec["ts_utc"],
                    "pr_url": rec.get("pr_url", ""),
                    "baseline_friction_rate": rec.get("baseline_friction_rate"),
                }
                state["updated_utc"] = rec["ts_utc"]
                atomic_write_text(state_path, json.dumps(state, indent=2, sort_keys=True) + "\n")
                opened += 1

    analysis["mode"] = "dry_run" if dry_run else ("propose_pr" if propose_pr else "analyze_and_write")
    analysis["pr_attempts"] = pr_attempts
    return analysis


# ---------------------------------------------------------------------------
# Hermetic Self-Test Suite
# ---------------------------------------------------------------------------
class _HarnessFrictionSelfTest(unittest.TestCase):
    def test_clusters_aliases_errors_and_truncations_and_proposes_gated_pr(self) -> None:
        with tempfile.TemporaryDirectory(prefix="harness_friction_test_") as td_str:
            td = Path(td_str)
            # Build fake micode repo
            repo = td / "micode"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
            norm_rs = repo / "crates" / "micode-core" / "src" / "normalizer.rs"
            edit_rs = repo / "crates" / "micode-core" / "src" / "tools" / "fs_edit.rs"
            norm_rs.parent.mkdir(parents=True)
            edit_rs.parent.mkdir(parents=True)
            norm_rs.write_text("pub fn normalize_tool(s: &str) -> &str { s }\n", encoding="utf-8")
            edit_rs.write_text("pub fn apply_edit() -> bool { true }\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "-c",
                    f"user.name={GIT_AUTHOR_NAME}",
                    "-c",
                    f"user.email={GIT_AUTHOR_EMAIL}",
                    "commit",
                    "-m",
                    "init",
                ],
                check=True,
                capture_output=True,
            )

            friction_path = td / "tool_harness_friction.jsonl"
            friction_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "tool_name": "_edit",
                                "error_kind": "edit_miss",
                                "error_count": 100,
                                "retry_count": 120,
                                "unique_sessions": 20,
                                "wasted_tokens_est": 40000,
                                "sample_errors": ["undo:self_overwrite old_string not found"],
                                "recommended_harness_fix": "Fuzzy anchor fallback.",
                                "ts_utc": "2026-12-04T19:00:00Z",
                            }
                        ),
                        json.dumps(
                            {
                                "tool_name": "edit",
                                "error_kind": "edit_miss",
                                "error_count": 80,
                                "retry_count": 100,
                                "unique_sessions": 15,
                                "wasted_tokens_est": 25000,
                                "sample_errors": ["stale hash"],
                                "recommended_harness_fix": "Fuzzy anchor fallback.",
                                "ts_utc": "2026-12-04T19:00:00Z",
                            }
                        ),
                        json.dumps(
                            {
                                "tool_name": "_bash",
                                "error_kind": "malformed_args",
                                "error_count": 50,
                                "retry_count": 50,
                                "unique_sessions": 10,
                                "wasted_tokens_est": 12000,
                                "sample_errors": ["malformed bash args"],
                                "recommended_harness_fix": "Validate args.",
                                "ts_utc": "2026-12-04T19:00:00Z",
                            }
                        ),
                        # Duplicate earlier snapshot for _bash should collapse
                        json.dumps(
                            {
                                "tool_name": "_bash",
                                "error_kind": "malformed_args",
                                "error_count": 40,
                                "retry_count": 40,
                                "unique_sessions": 8,
                                "wasted_tokens_est": 9000,
                                "sample_errors": ["malformed bash args"],
                                "recommended_harness_fix": "Validate args.",
                                "ts_utc": "2026-12-04T18:00:00Z",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            trunc_path = td / "truncation_anatomy.jsonl"
            trunc_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "root_cause": "over_thinking",
                                "model": "Qwen3.8-Flash-Next",
                                "reasoning_effort": "medium",
                                "completion_tokens": 4096,
                                "think_tokens": 4096,
                                "think_ratio": 1.0,
                                "max_tokens": 4096,
                                "repetition_detected": False,
                            }
                        )
                        for _ in range(3)
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            intake_path = td / "intake_summary.json"
            intake_path.write_text(
                json.dumps({"top_live_tools": {"bash": 5000, "_bash": 3000, "edit": 200, "_edit": 800}}),
                encoding="utf-8",
            )
            events_path = td / "events.jsonl"
            events_path.write_text('{"event": "watch_start"}\n', encoding="utf-8")

            pr_bodies: list[str] = []

            def mock_runner(argv: list[str], *, cwd: str | Path | None = None, timeout: int = 240) -> CmdResult:
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": True, "rc": 0, "stdout": "active\n", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git" and ("fetch" in argv or "push" in argv):
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git":
                    return default_runner(argv, cwd=cwd, timeout=timeout)
                if argv[0] == "micode":
                    wt = Path(str(cwd))
                    # Edit whichever target exists in the top ticket
                    target = wt / "crates/micode-core/src/tools/fs_edit.rs"
                    if "normalizer.rs" in argv[-1]:
                        target = wt / "crates/micode-core/src/normalizer.rs"
                    target.write_text(target.read_text(encoding="utf-8") + "// friction fix\n", encoding="utf-8")
                    return {"ok": True, "rc": 0, "stdout": "fixed", "stderr": "", "wall_s": 1.0}
                if argv[:2] in (["cargo", "test"], ["cargo", "clippy"]):
                    return {"ok": True, "rc": 0, "stdout": "ok", "stderr": "", "wall_s": 2.0}
                if argv[:3] == ["gh", "pr", "create"]:
                    pr_bodies.append(argv[argv.index("--body") + 1])
                    return {"ok": True, "rc": 0, "stdout": "https://github.com/fusen/micode/pull/777\n", "stderr": "", "wall_s": 0.5}
                return {"ok": False, "rc": 1, "stdout": "", "stderr": f"unexpected {argv}", "wall_s": 0.01}

            rem_out = td / "remediations.jsonl"
            md_out = td / "REPORT.md"
            state_out = td / "state.json"
            ledger_out = td / "pr_ledger.jsonl"

            res = run_friction_fixer(
                dry_run=False,
                propose_pr=True,
                max_prs=1,
                friction_path=friction_path,
                truncation_path=trunc_path,
                intake_summary_path=intake_path,
                remediations_out=rem_out,
                report_md_out=md_out,
                state_path=state_out,
                pr_ledger_path=ledger_out,
                micode_repo=repo,
                dev_events_path=events_path,
                runner=mock_runner,
            )

            self.assertEqual(res["inputs"]["snapshot_duplicates_collapsed"], 1)
            cats = {t["category"] for t in res["remediations"]}
            self.assertIn("tool_name_aliasing", cats)
            self.assertIn("repeated_retry_hotspot", cats)
            self.assertIn("truncation_hotspot", cats)
            self.assertTrue(rem_out.is_file())
            self.assertTrue(md_out.is_file())
            self.assertIn("EST", md_out.read_text(encoding="utf-8"))
            self.assertEqual(len(res["pr_attempts"]), 1)
            att = res["pr_attempts"][0]
            self.assertEqual(att["status"], "pr_opened")
            self.assertFalse(Path(att["worktree"]).exists())
            self.assertEqual(len(pr_bodies), 1)
            self.assertIn("Baseline Friction Rate", pr_bodies[0])
            self.assertNotIn("Co-Authored-By", pr_bodies[0])


def run_self_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_HarnessFrictionSelfTest)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="axon-harness-friction-fixer",
        description="Cluster tool harness friction + truncation anatomy and emit ranked remediations / gated micode PRs.",
    )
    p.add_argument("--dry-run", action="store_true", help="Analyze real telemetry without writing files or spawning micode.")
    p.add_argument("--propose-pr", action="store_true", help="Spawn $0 local micode in isolated worktree to open a gated PR.")
    p.add_argument("--max-prs", type=int, default=1, help="Max PRs to propose per cycle (default: 1).")
    p.add_argument("--self-test", action="store_true", help="Run hermetic self-test suite and exit.")
    p.add_argument("--micode-timeout", type=int, default=240, help="Hard timeout in seconds for micode exec (default: 240).")
    p.add_argument("--friction-path", type=Path, default=DEFAULT_FRICTION_PATH)
    p.add_argument("--truncation-path", type=Path, default=DEFAULT_TRUNCATION_PATH)
    p.add_argument("--intake-summary-path", type=Path, default=DEFAULT_INTAKE_SUMMARY_PATH)
    p.add_argument("--remediations-out", type=Path, default=DEFAULT_REMEDIATIONS_OUT)
    p.add_argument("--report-md-out", type=Path, default=DEFAULT_REPORT_MD_OUT)
    p.add_argument("--json", action="store_true", help="Print full JSON analysis.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_tests()

    res = run_friction_fixer(
        dry_run=args.dry_run,
        propose_pr=args.propose_pr,
        max_prs=args.max_prs,
        micode_timeout=args.micode_timeout,
        friction_path=args.friction_path,
        truncation_path=args.truncation_path,
        intake_summary_path=args.intake_summary_path,
        remediations_out=args.remediations_out,
        report_md_out=args.report_md_out,
    )
    try:
        import counterfactual_24h_verifier as _cf24  # type: ignore

        res["counterfactual_24h"] = _cf24.run_counterfactual_24h_verification(
            telemetry_dir=args.report_md_out.parent,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        res["counterfactual_24h"] = {"error": str(exc)[:160]}

    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        inp = res["inputs"]
        gb = res["global_baseline"]
        print(
            f"[axon-harness-friction-fixer] {res['ts_et']} | mode={res['mode']} | "
            f"friction={inp['raw_friction_rows']}->{inp['deduped_friction_rows']} "
            f"truncations={inp['truncation_rows']} alias_splits={len(res['alias_splits'])} "
            f"tickets={len(res['remediations'])} | baseline_err_per_1k={gb['overall_errors_per_1k_calls']} "
            f"wasted_tok={gb['total_wasted_tokens_est']:,}"
        )
        for t in res["remediations"][:8]:
            print(
                f"  #{t['rank']:2d} [{t['impact_score']:10,.2f}] ({t['category']:22s}) "
                f"{t['cluster_key']:36s} freq={t['frequency']:4d} turns={t['wasted_turns']:3d} "
                f"tok={t['wasted_tokens_est']:7,d} -> {t['ticket_id']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
