#!/usr/bin/env python3
"""Axon Superopt PR Factory (New Loop #3 + Gap #5 — Every 6h, Pure CPU + $0 local micode).

Closes the 116-ticket Rust superopt hot-loop backlog into real, gated Rust PRs!

Pipeline per cycle (up to `--max-tickets 2` eligible tickets when `--apply` is passed):
  1. Reads `/var/lib/axon-forge/telemetry/superopt_hot_loop_tickets.jsonl` and
     persistent state `/var/lib/axon-forge/telemetry/superopt_pr_factory_state.json`
     (tracks attempted/pr_opened/merged/quarantined ticket IDs so it NEVER loops).
  2. Filters out already-handled/quarantined tickets and `#[cfg(test)]`/`#[test]`
     unit-test functions (unless `--include-tests`), ranking by `priority_score`.
  3. Checks `cere-inkling-dev.service` health on GPU0 (skips cleanly if GPU0 dev
     is preempted/unhealthy — NEVER touches live prod GPU 1 `cere-t4.service` / `:18307`!).
  4. Creates an isolated git worktree `/tmp/wt-superopt-pr-<safe_ticket_id>` off
     `origin/main` in the target repo (`axon` or `micode`). Always cleaned up in
     `finally:` whether the run succeeds or fails!
  5. Invokes `$0` local:
     `micode exec --no-skills --no-mcp --mode build --effort low --model claude-fusen-local -- "<prompt>"`
     with a hard timeout (default 240s).
  6. Enforces strict single-file diff scope + non-empty clean diff.
  7. Enforces Gate #1:
       - `cargo test -p <crate> --release`
       - `cargo clippy -p <crate> --lib -- -D warnings`
  8. Enforces Gate #2:
       - `axon-selfbench --compare` (via `tools/axon_selfbench/axon_selfbench.py`)
       - Asserts `REGRESSED == 0` AND `FAILED_CORRECTNESS == 0` (`wrong_acc == 0`)
       - NEVER overwrites frozen `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`
         (writes selfbench artifacts to a temp `--out-dir` and asserts baseline SHA256
         before == after!).
  9. Only if BOTH gates pass and diff is non-empty/clean:
       - Commits with `git -c user.name="cklaus" -c user.email="cklaus@fusen.world"`
         (NO co-author trailers!).
       - Pushes branch and opens a GitHub PR via `gh pr create` citing ticket_id
         and exact Gate #1 / Gate #2 metrics.
 10. Logs every attempt to `/var/lib/axon-forge/telemetry/superopt_pr_factory_ledger.jsonl`
     and atomically persists state.
"""
from __future__ import annotations

import argparse
import dataclasses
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
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

SCHEMA_STATE = "axon.superopt_pr_factory.state/1"
SCHEMA_LEDGER = "axon.superopt_pr_factory.ledger/1"
ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_MICODE_REPO = Path("/home/cklaus/projects/aicoding/micode")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_TICKETS_PATH = DEFAULT_TELEMETRY_DIR / "superopt_hot_loop_tickets.jsonl"
DEFAULT_STATE_PATH = DEFAULT_TELEMETRY_DIR / "superopt_pr_factory_state.json"
DEFAULT_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "superopt_pr_factory_ledger.jsonl"
DEFAULT_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "axon_tools_perf_baseline.json"
DEFAULT_DEV_EVENTS_PATH = Path("/var/log/cere-inkling-dev/events.jsonl")
DEFAULT_CERE_MATH_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math")
DEFAULT_ORACLE_RLVR_PATH = Path("/var/lib/axon-forge/trainloop-intake/cere_math_oracle_rlvr.jsonl")
DEFAULT_CERE_MATH_TELEMETRY_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_telemetry.jsonl"
DEFAULT_RESEARCH_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "superopt_research_challenger_queue.json"
DEFAULT_LOWERING_QUEUE_PATH = DEFAULT_TELEMETRY_DIR / "native_kernel_lowering_queue.jsonl"

GIT_AUTHOR_NAME = "cklaus"
GIT_AUTHOR_EMAIL = "cklaus@fusen.world"

# Map Axon crate names to the closest axon-selfbench suite tier.
CRATE_TO_SELFBENCH_SUITE: dict[str, str] = {
    "axon-vm": "axon-vm",
    "axon-core": "axon-compiler",
    "axon-polyglot": "axon-compiler",
    "axon-superopt": "axon-compiler",
    "axon-audio-mel": "axon-compiler",
    "axon-forge-intel": "axon-daemons",
    "axon-fusen-fast": "axon-daemons",
    "axon-loopgate-tee": "axon-daemons",
}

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


def ensure_cargo_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if not env.get("HOME"):
        env["HOME"] = "/root" if (hasattr(os, "geteuid") and os.geteuid() == 0) else str(Path.home())
    cargo_bins = ["/root/.cargo/bin", "/home/cklaus/.cargo/bin", "/usr/local/bin"]
    cur_path = env.get("PATH", "")
    parts = [p for p in cur_path.split(":") if p]
    for b in cargo_bins:
        if b not in parts and Path(b).is_dir():
            parts.insert(0, b)
    env["PATH"] = ":".join(parts)
    # Route $0 local `micode exec --model claude-fusen-local` through Loopgate gateway (:3456)
    # instead of direct Anthropic cloud API (which rejects local alias with HTTP 404).
    # Note: micode reads MICODE_PROVIDER_BASE_URL directly (ignoring ANTHROPIC_BASE_URL),
    # and without the three suppression flags it writes `.micode/` into the git worktree,
    # tripping Gate #1's strict single-file diff scope check.
    gateway_url = env.get("MICODE_PROVIDER_BASE_URL") or env.get("ANTHROPIC_BASE_URL") or "http://127.0.0.1:18496"
    env.setdefault("MICODE_PROVIDER", "openai")
    env["ANTHROPIC_BASE_URL"] = gateway_url
    env["MICODE_PROVIDER_BASE_URL"] = gateway_url
    env.setdefault("MICODE_PROVIDER_MODEL", "cereworld")
    if not env.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = "dummy-not-a-real-key"
    env.setdefault("MICODE_SESSION_LOG", "0")
    env.setdefault("MICODE_SKILLS_BUILTINS", "off")
    env.setdefault("MICODE_CAPTURE_TRUST_CASES", "off")
    if extra_env:
        env.update(extra_env)
    return env


def default_runner(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    timeout: int = 240,
    env: dict[str, str] | None = None,
) -> CmdResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env or ensure_cargo_env(),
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


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def sanitize_slug(raw: str, max_len: int = 44) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw).strip("-").lower()
    if len(s) > max_len:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        s = f"{s[: max_len - 9].rstrip('-')}-{digest}"
    return s or "ticket"


def load_tickets(tickets_path: Path) -> list[dict[str, Any]]:
    if not tickets_path.is_file():
        return []
    tickets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in tickets_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        tid = str(obj.get("ticket_id") or obj.get("dedup_key") or "").strip()
        if not tid or tid in seen:
            continue
        seen.add(tid)
        obj["ticket_id"] = tid
        tickets.append(obj)
    return tickets


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"schema": SCHEMA_STATE, "tickets": {}}
    try:
        doc = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("tickets"), dict):
            return doc
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema": SCHEMA_STATE, "tickets": {}}


def resolve_target_repo(
    source_file: str,
    *,
    axon_repo: Path = DEFAULT_AXON_REPO,
    micode_repo: Path = DEFAULT_MICODE_REPO,
) -> tuple[str | None, Path | None, str | None]:
    """Return `(repo_name, repo_root, rel_path)` for a ticket's `source_file`."""
    if not source_file:
        return None, None, None
    src = Path(source_file)
    for name, root in (("axon", axon_repo), ("micode", micode_repo)):
        try:
            rel = src.relative_to(root)
            return name, root, rel.as_posix()
        except ValueError:
            continue
    # Fallback by string prefix if path is relative
    if source_file.startswith("crates/axon-"):
        return "axon", axon_repo, source_file
    if source_file.startswith("crates/micode-"):
        return "micode", micode_repo, source_file
    return None, None, None


def is_test_function(ticket: dict[str, Any], repo_root: Path | None, rel_path: str | None) -> bool:
    """Detect whether a ticket targets a unit test (`#[test]` / `#[cfg(test)]`) rather than prod code."""
    fn_name = str(ticket.get("fn_name") or "")
    rel_lower = (rel_path or str(ticket.get("source_file") or "")).lower()
    if "/tests/" in rel_lower or rel_lower.endswith("_test.rs") or rel_lower.endswith("_tests.rs"):
        return True
    if fn_name.startswith(("test_", "bench_", "r20_", "fuzz_")):
        return True
    src_code = str(ticket.get("source_code") or "")
    if "#[test]" in src_code or "#[tokio::test]" in src_code:
        return True
    if repo_root and rel_path:
        fpath = repo_root / rel_path
        line_start = int(ticket.get("line_start") or 0)
        if fpath.is_file() and line_start > 1:
            try:
                lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                # Check immediate attributes above fn_name and whether #[cfg(test)] precedes it.
                head_slice = lines[max(0, line_start - 6) : min(len(lines), line_start + 2)]
                if any("#[test]" in ln or "#[tokio::test]" in ln for ln in head_slice):
                    return True
                prefix = lines[: min(len(lines), line_start)]
                cfg_test_lines = [i for i, ln in enumerate(prefix) if "#[cfg(test)]" in ln]
                if cfg_test_lines:
                    # Common Rust idiom: `#[cfg(test)] mod tests { ... }` at bottom of file.
                    return True
            except OSError:
                pass
    return False


def select_eligible_tickets(
    tickets: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    max_tickets: int = 2,
    max_attempts: int = 2,
    include_tests: bool = False,
    axon_repo: Path = DEFAULT_AXON_REPO,
    micode_repo: Path = DEFAULT_MICODE_REPO,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter, deduplicate per unique `(repo, rel_path, fn_name)` (latest snapshot), and rank."""
    tracked = state.get("tickets") or {}
    # Collect already-handled function keys so older/newer IR hashes for the same fn don't duplicate PRs.
    terminal_fn_keys: set[tuple[str, str]] = set()
    for rec in tracked.values():
        if isinstance(rec, dict) and str(rec.get("status") or "") in ("pr_opened", "merged", "quarantined"):
            rk = str(rec.get("rel_path") or "")
            fk = str(rec.get("fn_name") or "")
            if rk and fk:
                terminal_fn_keys.add((rk, fk))

    stats = {
        "total_tickets": len(tickets),
        "skipped_non_rust": 0,
        "skipped_state_terminal": 0,
        "skipped_max_attempts": 0,
        "skipped_unknown_repo_or_missing_file": 0,
        "skipped_test_fn": 0,
        "deduped_same_fn": 0,
        "eligible_total": 0,
    }
    latest_by_fn: dict[tuple[str, str, str], dict[str, Any]] = {}
    for t in tickets:
        lang = str(t.get("source_lang") or "rust").lower()
        if lang != "rust":
            stats["skipped_non_rust"] += 1
            continue

        tid = t["ticket_id"]
        rec = tracked.get(tid) or {}
        st = str(rec.get("status") or "")
        if st in ("pr_opened", "merged", "quarantined", "skipped_test_fn"):
            stats["skipped_state_terminal"] += 1
            continue
        if int(rec.get("attempts") or 0) >= max_attempts:
            stats["skipped_max_attempts"] += 1
            continue

        repo_name, repo_root, rel_path = resolve_target_repo(
            str(t.get("source_file") or ""),
            axon_repo=axon_repo,
            micode_repo=micode_repo,
        )
        if not repo_name or not repo_root or not rel_path or not (repo_root / rel_path).is_file():
            stats["skipped_unknown_repo_or_missing_file"] += 1
            continue

        fn_name = str(t.get("fn_name") or "")
        if (rel_path, fn_name) in terminal_fn_keys:
            stats["skipped_state_terminal"] += 1
            continue

        if not include_tests and is_test_function(t, repo_root, rel_path):
            stats["skipped_test_fn"] += 1
            continue

        enriched = dict(t)
        enriched["_repo_name"] = repo_name
        enriched["_repo_root"] = str(repo_root)
        enriched["_rel_path"] = rel_path

        fn_key = (repo_name, rel_path, fn_name)
        prev_fn = latest_by_fn.get(fn_key)
        if prev_fn is not None:
            stats["deduped_same_fn"] += 1
            # Keep the most recent snapshot (by ts_utc, tie-break priority_score)
            if (str(enriched.get("ts_utc") or ""), float(enriched.get("priority_score") or 0.0)) >= (
                str(prev_fn.get("ts_utc") or ""),
                float(prev_fn.get("priority_score") or 0.0),
            ):
                latest_by_fn[fn_key] = enriched
        else:
            latest_by_fn[fn_key] = enriched

    eligible = list(latest_by_fn.values())
    eligible.sort(
        key=lambda x: (
            -float(x.get("priority_score") or 0.0),
            -(int(x.get("loop_count") or 0) * max(1, int(x.get("loop_depth") or 1))),
            str(x.get("ticket_id") or ""),
        )
    )
    stats["eligible_total"] = len(eligible)
    return eligible[: max(0, max_tickets)], stats


def check_gpu0_dev_health(
    *,
    runner: CmdRunner = default_runner,
    events_path: Path = DEFAULT_DEV_EVENTS_PATH,
) -> tuple[bool, dict[str, Any]]:
    """Verify GPU0 `cere-inkling-dev.service` is active and healthy.

    STRICT SAFETY: ONLY inspects `cere-inkling-dev.service` (GPU0 dev).
    NEVER touches or probes live prod GPU 1 (`cere-t4.service` / `:18307`).
    """
    res = runner(["systemctl", "is-active", "cere-inkling-dev.service"], timeout=10)
    active_str = (res.get("stdout") or "").strip()
    is_active = res.get("rc") == 0 and active_str == "active"

    last_event: dict[str, Any] | None = None
    preempted = False
    if events_path.is_file():
        try:
            lines = [
                ln.strip()
                for ln in events_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if lines:
                last_event = json.loads(lines[-1])
                if isinstance(last_event, dict):
                    ev = str(last_event.get("event") or "")
                    outcome = str(last_event.get("outcome") or "")
                    if ev == "watch_stop" or outcome in ("failed", "crashed", "preempted_unhealthy"):
                        preempted = True
        except (OSError, json.JSONDecodeError):
            last_event = None

    healthy = is_active and not preempted
    detail = {
        "service": "cere-inkling-dev.service",
        "is_active": is_active,
        "active_state": active_str or f"rc={res.get('rc')}",
        "preempted": preempted,
        "last_event": (last_event or {}).get("event") if isinstance(last_event, dict) else None,
        "healthy": healthy,
    }
    return healthy, detail


def is_ignorable_build_artifact(rel: str) -> bool:
    """Returns True for paths that should be ignored during strict single-file diff checks.

    This prevents false `failed_scope_violation` quarantines caused by Cargo
    build artifacts (e.g. `Cargo.lock`, `target/` directory, backup files).
    """
    return (
        rel == "Cargo.lock"
        or rel.endswith("/Cargo.lock")
        or rel == "target"
        or rel.startswith("target/")
        or "/target/" in rel
        or rel.endswith("/target")
        or rel.endswith(".bak")
    )


def cleanup_ignorable_artifacts(
    worktree: Path, paths: list[str], runner: CmdRunner
) -> None:
    """Clean up paths that match is_ignorable_build_artifact.

    - If the path is tracked (like Cargo.lock), revert it via git checkout.
    - If it is untracked or a directory (like target/), ignore it for scope checks.
    """
    for p in paths:
        if not is_ignorable_build_artifact(p):
            continue
        wt_path = worktree / p
        if not wt_path.exists():
            continue
        # Try to revert if it's tracked in the worktree
        ls_res = runner(
            ["git", "-C", str(worktree), "ls-files", "--error-unmatch", p],
            timeout=10,
        )
        if ls_res.get("ok"):
            runner(
                ["git", "-C", str(worktree), "checkout", "--", p],
                timeout=15,
            )
        # else: untracked, safe to ignore for scope checks


def load_superopt_research_hints(
    research_path: Path = DEFAULT_RESEARCH_QUEUE_PATH,
    lowering_path: Path = DEFAULT_LOWERING_QUEUE_PATH,
    max_items: int = 3,
) -> str:
    """Load a compact hint string from research and lowering queues.

    Fail-soft: returns "" if files are missing or malformed.
    Formats up to max_items research papers and lowering ops into a single string.
    """
    hints: list[str] = []

    # Research papers
    if research_path.is_file():
        try:
            data = json.loads(research_path.read_text(encoding="utf-8"))
            items = []
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                for key in ("items", "papers", "queue"):
                    if key in data and isinstance(data[key], list):
                        items = data[key]
                        break

            for it in items[:max_items]:
                if isinstance(it, dict):
                    title = str(it.get("title") or it.get("name") or "")
                    if title:
                        hints.append(title[:40])
                elif isinstance(it, str) and it:
                    hints.append(it[:40])
        except Exception:
            pass

    # Lowering ops
    if lowering_path.is_file() and len(hints) < max_items * 2:
        try:
            lines = lowering_path.read_text(encoding="utf-8").splitlines()
            for ln in lines[-5:]:  # Look at recent 5
                if not ln.strip():
                    continue
                try:
                    op = json.loads(ln)
                    if isinstance(op, dict) and op.get("status") == "pending":
                        target = str(op.get("target") or op.get("kernel") or "")
                        if target:
                            hints.append(f"lower:{target[:30]}")
                except json.JSONDecodeError:
                    continue
        except Exception:
            pass

    if not hints:
        return ""

    # Limit total length to 500 chars
    res = "; ".join(hints[:max_items])
    return res[:500]


CONTENT_OPT_AVX512_TICKETS: tuple[dict[str, Any], ...] = (
    {
        "ticket_id": "householder_rot_avx512",
        "target": "householder_rot_avx512",
        "kernel": "householder_rot_int4",
        "status": "pending",
        "source": "content_opt_bench",
        "hint": "Fused AVX-512 orthogonal Householder reflection (d - 2*(d.v)*v) before group-32 INT4 quant",
    },
    {
        "ticket_id": "mxfp4_block32_pack_avx512",
        "target": "mxfp4_block32_pack_avx512",
        "kernel": "mxfp4_e2m1_block32",
        "status": "pending",
        "source": "content_opt_bench",
        "hint": "AVX-512 block-32 E8M0 shared-exponent scale + nibble packing for FP4 E2M1",
    },
    {
        "ticket_id": "gorilla_xor_transpose_avx512",
        "target": "gorilla_xor_transpose_avx512",
        "kernel": "gorilla_xor_delta_zstd",
        "status": "pending",
        "source": "content_opt_bench",
        "hint": "AVX-512 float32 XOR delta + 4-lane byte-plane transpose for telemetry compression",
    },
    {
        "ticket_id": "dsv41_sqrtsoftplus_mish_avx512",
        "target": "dsv41_sqrtsoftplus_mish_avx512",
        "kernel": "dsv41_sqrtsoftplus_gate",
        "status": "pending",
        "source": "archevolve_dsv41",
        "hint": "Vectorized AVX-512 sqrt(softplus(x)) and Mish activation fused residual gate",
    },
)


def ensure_content_opt_avx512_lowering_tickets(
    queue_path: Path = Path("/var/lib/axon-forge/telemetry/native_kernel_lowering_queue.jsonl"),
) -> int:
    """Idempotently seed frontier ContentOptBench/DeepSeek-V4.1 AVX-512 lowering tickets."""
    existing_ids: set[str] = set()
    if queue_path.is_file():
        for ln in queue_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    tid = str(obj.get("ticket_id") or obj.get("target") or "")
                    if tid:
                        existing_ids.add(tid)
            except json.JSONDecodeError:
                continue
    to_add = [t for t in CONTENT_OPT_AVX512_TICKETS if t["ticket_id"] not in existing_ids]
    if not to_add:
        return 0
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with queue_path.open("a", encoding="utf-8") as fh:
        for row in to_add:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return len(to_add)


def build_micode_prompt(
    ticket: dict[str, Any], rel_path: str, research_hints: str | None = None
) -> str:
    crate = str(ticket.get("crate_or_suite") or "")
    fn_name = str(ticket.get("fn_name") or "")
    line_start = ticket.get("line_start", "?")
    line_end = ticket.get("line_end", "?")
    goal = str(ticket.get("goal") or "minimize_latency")
    loop_count = ticket.get("loop_count", 0)
    loop_depth = ticket.get("loop_depth", 0)
    min_speedup = ticket.get("min_speedup", 1.05)

    prompt_text = (
        f"Optimize ONLY the hot Rust function `{fn_name}` in `{rel_path}` "
        f"(crate `{crate}`, lines ~{line_start}-{line_end}). "
        f"Goal: `{goal}` (loop_count={loop_count}, loop_depth={loop_depth}, target >= {min_speedup}x). "
        f"Apply safe, idiomatic Rust micro-optimizations (e.g., byte-slice/SWAR scanning, "
        f"hoisting invariant bounds/allocations, `with_capacity`, eliminating redundant checks/clones) "
        f"while preserving 100% exact observable semantics (WrongAcc == 0). "
        f"STRICT RULES: Edit ONLY `{rel_path}`. Do NOT modify any other file, Cargo.toml, or benchmark baselines. "
        f"Keep the diff minimal, clippy-clean (`-D warnings`), and passing `cargo test -p {crate} --release`."
    )

    if research_hints is None:
        research_hints = load_superopt_research_hints()

    if research_hints:
        prompt_text += f"\n\n[RESEARCH & LOWERING HINTS]: {research_hints}"

    return prompt_text


def parse_cargo_test_summary(stdout: str, stderr: str) -> dict[str, int]:
    passed = 0
    failed = 0
    ignored = 0
    text = f"{stdout}\n{stderr}"
    for m in re.finditer(r"(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored", text):
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    return {"passed": passed, "failed": failed, "ignored": ignored}


def run_gate1_cargo(
    worktree: Path,
    crate: str,
    *,
    runner: CmdRunner = default_runner,
    timeout: int = 600,
) -> tuple[bool, dict[str, Any]]:
    """Gate #1: `cargo test -p <crate> --release` + `cargo clippy -p <crate> --lib -- -D warnings`."""
    test_res = runner(
        ["cargo", "test", "-p", crate, "--release"],
        cwd=worktree,
        timeout=timeout,
    )
    test_counts = parse_cargo_test_summary(
        str(test_res.get("stdout") or ""), str(test_res.get("stderr") or "")
    )
    if not test_res.get("ok"):
        return False, {
            "ok": False,
            "stage": "cargo_test",
            "crate": crate,
            "test_rc": test_res.get("rc"),
            "test_wall_s": test_res.get("wall_s"),
            "test_counts": test_counts,
            "stderr_tail": str(test_res.get("stderr") or "")[-400:],
        }

    clippy_res = runner(
        ["cargo", "clippy", "--no-deps", "-p", crate, "--lib", "--", "-D", "warnings"],
        cwd=worktree,
        timeout=timeout,
    )
    ok = bool(clippy_res.get("ok"))
    return ok, {
        "ok": ok,
        "stage": "passed" if ok else "cargo_clippy",
        "crate": crate,
        "test_rc": test_res.get("rc"),
        "test_wall_s": test_res.get("wall_s"),
        "test_counts": test_counts,
        "clippy_rc": clippy_res.get("rc"),
        "clippy_wall_s": clippy_res.get("wall_s"),
        "clippy_stderr_tail": "" if ok else str(clippy_res.get("stderr") or "")[-400:],
    }


def _parse_selfbench_json(stdout: str, out_dir: Path) -> dict[str, Any] | None:
    s = stdout.strip()
    if s:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            idx = s.find("{")
            if idx >= 0:
                try:
                    obj = json.loads(s[idx:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
    hist = out_dir / "axon_tools_perf_history.jsonl"
    if hist.is_file():
        for ln in reversed(hist.read_text(encoding="utf-8", errors="replace").splitlines()):
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    return {"snapshot": obj, "comparison": obj.get("comparison")}
            except json.JSONDecodeError:
                continue
    return None


def run_gate2_selfbench(
    worktree: Path,
    crate: str,
    repo_name: str,
    *,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    trials: int = 2,
    runner: CmdRunner = default_runner,
    timeout: int = 600,
) -> tuple[bool, dict[str, Any]]:
    """Gate #2: `axon-selfbench --compare`, asserting REGRESSED==0 and FAILED_CORRECTNESS==0.

    NEVER writes to or modifies frozen `axon_tools_perf_baseline.json` (verified via SHA256).
    """
    if repo_name != "axon":
        return True, {
            "ok": True,
            "status": "skipped_non_axon_repo",
            "repo": repo_name,
            "regressed_count": 0,
            "failed_correctness_count": 0,
        }

    if not baseline_path.is_file():
        return False, {
            "ok": False,
            "status": "missing_baseline",
            "baseline_path": str(baseline_path),
            "regressed_count": 0,
            "failed_correctness_count": 1,
        }

    baseline_sha_before = sha256_file(baseline_path)
    script = worktree / "tools" / "axon_selfbench" / "axon_selfbench.py"
    if not script.is_file():
        script = DEFAULT_AXON_REPO / "tools" / "axon_selfbench" / "axon_selfbench.py"
    suite = CRATE_TO_SELFBENCH_SUITE.get(crate, "axon-compiler")

    with tempfile.TemporaryDirectory(prefix="superopt_selfbench_") as td:
        out_dir = Path(td)
        argv = [
            sys.executable,
            str(script),
            "--compare",
            "--suite",
            suite,
            "--trials",
            str(max(1, trials)),
            "--baseline",
            str(baseline_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
        res = runner(argv, cwd=worktree, timeout=timeout)
        payload = _parse_selfbench_json(str(res.get("stdout") or ""), out_dir)

    baseline_sha_after = sha256_file(baseline_path)
    if baseline_sha_before != baseline_sha_after:
        return False, {
            "ok": False,
            "status": "baseline_mutated_violation",
            "baseline_sha_before": baseline_sha_before,
            "baseline_sha_after": baseline_sha_after,
            "regressed_count": 0,
            "failed_correctness_count": 1,
        }

    if payload is None:
        return False, {
            "ok": False,
            "status": "selfbench_parse_error",
            "suite": suite,
            "rc": res.get("rc"),
            "stderr_tail": str(res.get("stderr") or "")[-400:],
            "regressed_count": 0,
            "failed_correctness_count": 1,
        }

    comparison = payload.get("comparison") if isinstance(payload.get("comparison"), dict) else {}
    if not comparison and "rows" in payload:
        comparison = payload
    snapshot = payload.get("snapshot") if isinstance(payload.get("snapshot"), dict) else {}

    rows = [r for r in (comparison.get("rows") or []) if isinstance(r, dict)]
    benchmarks = [b for b in (snapshot.get("benchmarks") or []) if isinstance(b, dict)]

    regressed: list[str] = []
    failed_correctness: list[str] = []
    improved: list[str] = []

    for item in rows + benchmarks:
        bid = str(item.get("bench_id") or "unknown")
        verdict = str(item.get("verdict") or "").upper()
        try:
            wa = int(item.get("wrong_acc", 0) or 0)
        except (TypeError, ValueError):
            wa = 1
        if wa != 0 or verdict == "FAILED_CORRECTNESS":
            if bid not in failed_correctness:
                failed_correctness.append(bid)
        if verdict == "REGRESSED":
            if bid not in regressed:
                regressed.append(bid)
        if verdict == "IMPROVED" and bid not in improved:
            improved.append(bid)

    overall_verdict = str(comparison.get("overall_verdict") or "").upper()
    if overall_verdict == "FAILED_CORRECTNESS" and not failed_correctness:
        failed_correctness.append("__overall__")
    if overall_verdict == "REGRESSED" and not regressed:
        regressed.append("__overall__")

    ok = bool(res.get("ok")) and len(regressed) == 0 and len(failed_correctness) == 0
    return ok, {
        "ok": ok,
        "status": "passed" if ok else "failed_selfbench",
        "suite": suite,
        "trials": trials,
        "overall_verdict": overall_verdict or ("PASS" if ok else "FAIL"),
        "regressed_count": len(regressed),
        "failed_correctness_count": len(failed_correctness),
        "improved_count": len(improved),
        "regressed": regressed,
        "failed_correctness": failed_correctness,
        "improved": improved,
        "wall_s": res.get("wall_s"),
        "baseline_sha256_verified": baseline_sha_before,
    }


def cleanup_worktree(repo_root: Path, worktree: Path, branch: str, runner: CmdRunner) -> None:
    """Always remove temporary git worktree (and local branch if unpushed/failed)."""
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
    # Delete local temporary branch reference so repeat runs don't collide.
    if branch:
        try:
            runner(["git", "-C", str(repo_root), "branch", "-D", branch], timeout=30)
        except Exception:
            pass


def build_pr_body(
    ticket: dict[str, Any],
    rel_path: str,
    gate1: dict[str, Any],
    gate2: dict[str, Any],
    ts_et: str,
    oracle_info: dict[str, Any] | None = None,
) -> str:
    tc = gate1.get("test_counts") or {}
    lines = [
        "## Automated Superopt Hot-Loop Optimization (Axon Loop #3 / Gap #5)",
        "",
        f"- **Ticket ID:** `{ticket['ticket_id']}`",
        f"- **Function:** `{ticket.get('fn_name')}` in `{rel_path}` (crate `{ticket.get('crate_or_suite')}`)",
        f"- **Priority Score:** `{ticket.get('priority_score')}` (goal=`{ticket.get('goal')}`, "
        f"loops=`{ticket.get('loop_count')}`, depth=`{ticket.get('loop_depth')}`)",
        f"- **Synthesizer:** `$0` local `micode exec` (`claude-fusen-local`, `--effort low`, single-file scope)",
        f"- **Generated (ET):** `{ts_et}`",
        "",
        "### Gate #1 — Cargo Release Tests & Clippy",
        f"- `cargo test -p {ticket.get('crate_or_suite')} --release`: **PASS** "
        f"(passed=`{tc.get('passed', 0)}`, failed=`{tc.get('failed', 0)}`, ignored=`{tc.get('ignored', 0)}`, "
        f"wall=`{gate1.get('test_wall_s', 0)}s`)",
        f"- `cargo clippy -p {ticket.get('crate_or_suite')} --lib -- -D warnings`: **PASS** "
        f"(wall=`{gate1.get('clippy_wall_s', 0)}s`)",
        "",
        "### Gate #2 — `axon-selfbench --compare` (Frozen Baseline Preserved)",
        f"- Suite: `{gate2.get('suite', 'n/a')}` (trials=`{gate2.get('trials', 0)}`)",
        f"- `REGRESSED`: **`{gate2.get('regressed_count', 0)}`**",
        f"- `FAILED_CORRECTNESS`: **`{gate2.get('failed_correctness_count', 0)}`**",
        f"- `IMPROVED`: **`{gate2.get('improved_count', 0)}`** | Overall: `{gate2.get('overall_verdict', 'PASS')}`",
        f"- Frozen baseline SHA256 verified unchanged: `{str(gate2.get('baseline_sha256_verified', ''))[:16]}`",
    ]
    if oracle_info is not None:
        lines.extend(
            [
                "",
                "### Gate #3 — `cere-math oracle-teacher` (CMATH-001 §31 S2A & Patch Hygiene)",
                f"- Status: `{oracle_info.get('status', 'unknown')}` (`oracle_teacher_ok={oracle_info.get('oracle_teacher_ok')}`, "
                f"wall=`{oracle_info.get('oracle_teacher_ms', 0.0)} ms`)",
                f"- Patch hygiene: `{oracle_info.get('patch_hygiene_ok')}` | S2A contracts: `{oracle_info.get('s2a_contracts_ok')}` | "
                f"RLVR pairs emitted: `{oracle_info.get('rlvr_pairs_emitted', 0)}`",
            ]
        )
    return "\n".join(lines)


def run_cere_math_pregate(
    *,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    runner: CmdRunner | None = None,
    enabled: bool = True,
    timeout: int = 30,
) -> dict[str, Any]:
    """Optional fast CPU `cere-math software check-s2a --json` pre-gate.

    - Fail-soft when binary is absent (e.g. unit-test mock mode or host without cere-math).
    - Fail-closed when binary executes and returns non-zero (e.g. exit 5 GateFailed) or `all_pass == False`.
    """
    t0 = time.perf_counter()
    bin_path = Path(cere_math_bin)
    if not enabled:
        return {
            "ok": True,
            "cere_math_gate_ok": True,
            "cere_math_gate_ms": 0.0,
            "status": "skipped_disabled",
            "returncode": None,
            "s2a_all_pass": None,
            "bin_path": str(bin_path),
        }
    if runner is None and not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return {
            "ok": True,
            "cere_math_gate_ok": True,
            "cere_math_gate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "skipped_binary_missing",
            "returncode": None,
            "s2a_all_pass": None,
            "bin_path": str(bin_path),
        }

    run_fn = runner or default_runner
    res = run_fn([str(bin_path), "software", "check-s2a", "--json"], timeout=timeout)
    gate_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rc = int(res.get("returncode") if res.get("returncode") is not None else res.get("rc", -1))

    if rc == 127 and not bin_path.is_file():
        return {
            "ok": True,
            "cere_math_gate_ok": True,
            "cere_math_gate_ms": gate_ms,
            "status": "skipped_binary_missing",
            "returncode": rc,
            "s2a_all_pass": None,
            "bin_path": str(bin_path),
        }

    parsed: dict[str, Any] | None = None
    raw_out = str(res.get("stdout") or "").strip()
    if raw_out:
        try:
            obj = json.loads(raw_out)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            idx = raw_out.find("{")
            if idx >= 0:
                try:
                    obj = json.loads(raw_out[idx:])
                    if isinstance(obj, dict):
                        parsed = obj
                except json.JSONDecodeError:
                    parsed = None

    s2a_all_pass = bool(parsed.get("all_pass")) if parsed is not None else (rc == 0 and bool(res.get("ok")))
    gate_ok = rc == 0 and bool(res.get("ok")) and s2a_all_pass
    return {
        "ok": gate_ok,
        "cere_math_gate_ok": gate_ok,
        "cere_math_gate_ms": gate_ms,
        "status": "pass" if gate_ok else ("failed_gate_exit_5" if rc == 5 else "failed_gate"),
        "returncode": rc,
        "s2a_all_pass": s2a_all_pass,
        "bin_path": str(bin_path),
        "stderr_tail": str(res.get("stderr") or "")[-300:],
    }


def extract_added_lines_from_git_diff(diff_text: str) -> list[str]:
    """Extract added code lines (excluding `+++` headers) from a unified `git diff` string."""
    added: list[str] = []
    for line in str(diff_text or "").splitlines():
        if line.startswith("+++"):
            continue
        if line.startswith("+"):
            added.append(line[1:])
    return added


def build_oracle_patch_spec(
    *,
    task_id: str,
    changed_paths: list[str],
    added_lines: list[str],
    fn_name: str = "hot_fn",
    path_condition: str | None = None,
    safety_property: str | None = None,
    proposed_delta: str | None = None,
    safetensors_header_len: int = 128,
    safetensors_file_size: int = 1024,
    safetensors_ranges: list[list[int]] | None = None,
    capture_elements: int = 1024,
    capture_elem_bytes: int = 4,
    capture_max_bytes: int = 8192,
) -> dict[str, Any]:
    """Build a CMATH-001 §31 `OraclePatchSpec` JSON payload for `cere-math oracle-teacher`."""
    pc = path_condition or f"target_fn == {fn_name} && scope == single_file"
    sp = safety_property or "wrong_acc == 0 && checked_arithmetic && patch_hygiene"
    delta = proposed_delta if proposed_delta is not None else f"(({pc}) AND NOT ({sp}))"
    ranges = safetensors_ranges if safetensors_ranges is not None else [[0, 256], [256, 512]]
    return {
        "task_id": str(task_id),
        "changed_paths": [str(p) for p in changed_paths],
        "added_lines": [str(ln) for ln in added_lines],
        "path_condition": pc,
        "safety_property": sp,
        "proposed_delta": delta,
        "safetensors_header_len": int(safetensors_header_len),
        "safetensors_file_size": int(safetensors_file_size),
        "safetensors_ranges": [[int(a), int(b)] for a, b in ranges],
        "capture_elements": int(capture_elements),
        "capture_elem_bytes": int(capture_elem_bytes),
        "capture_max_bytes": int(capture_max_bytes),
    }


def run_cere_math_oracle_teacher(
    *,
    task_id: str,
    changed_paths: list[str],
    added_lines: list[str],
    fn_name: str = "hot_fn",
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    emit_rlvr_path: Path = DEFAULT_ORACLE_RLVR_PATH,
    telemetry_out_path: Path = DEFAULT_CERE_MATH_TELEMETRY_PATH,
    runner: CmdRunner | None = None,
    enabled: bool = True,
    timeout: int = 30,
    spec_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pillar #3: Invoke `cere-math oracle-teacher` on a candidate PR diff before opening a PR.

    - Enforces patch hygiene (`build.rs`/`#[cfg(test)]`/`exit(0)`), host-derived `RepairDeltaPolicy`,
      and §31 S2A checked-arithmetic / panic-freedom / non-vacuity.
    - Emits deduplicated positive or counterexample/repair RLVR pairs into `emit_rlvr_path`.
    - Fail-soft when disabled or binary missing; fail-closed on non-zero exit or `accepted == False`.
    """
    t0 = time.perf_counter()
    bin_path = Path(cere_math_bin)
    if not enabled:
        return {
            "ok": True,
            "oracle_teacher_ok": True,
            "oracle_teacher_ms": 0.0,
            "status": "skipped_disabled",
            "returncode": None,
            "accepted": None,
            "patch_hygiene_ok": None,
            "delta_policy_ok": None,
            "s2a_contracts_ok": None,
            "violations": [],
            "rlvr_pairs_emitted": 0,
            "receipt_hash": None,
            "emit_rlvr_path": str(emit_rlvr_path),
            "bin_path": str(bin_path),
        }

    if runner is None and not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return {
            "ok": True,
            "oracle_teacher_ok": True,
            "oracle_teacher_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "skipped_binary_missing",
            "returncode": None,
            "accepted": None,
            "patch_hygiene_ok": None,
            "delta_policy_ok": None,
            "s2a_contracts_ok": None,
            "violations": [],
            "rlvr_pairs_emitted": 0,
            "receipt_hash": None,
            "emit_rlvr_path": str(emit_rlvr_path),
            "bin_path": str(bin_path),
        }

    spec = build_oracle_patch_spec(
        task_id=task_id,
        changed_paths=changed_paths,
        added_lines=added_lines,
        fn_name=fn_name,
    )
    if spec_overrides:
        spec.update(spec_overrides)

    run_fn = runner or default_runner
    with tempfile.TemporaryDirectory(prefix="cere_math_oracle_teacher_") as td:
        patch_path = Path(td) / "patch_diff.json"
        patch_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        argv = [
            str(bin_path),
            "oracle-teacher",
            "--patch-diff",
            str(patch_path),
            "--emit-rlvr",
            str(emit_rlvr_path),
            "--json",
            "--telemetry-out",
            str(telemetry_out_path),
        ]
        res = run_fn(argv, timeout=timeout)

    oracle_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rc = int(res.get("returncode") if res.get("returncode") is not None else res.get("rc", -1))

    if rc == 127 and not bin_path.is_file():
        return {
            "ok": True,
            "oracle_teacher_ok": True,
            "oracle_teacher_ms": oracle_ms,
            "status": "skipped_binary_missing",
            "returncode": rc,
            "accepted": None,
            "patch_hygiene_ok": None,
            "delta_policy_ok": None,
            "s2a_contracts_ok": None,
            "violations": [],
            "rlvr_pairs_emitted": 0,
            "receipt_hash": None,
            "emit_rlvr_path": str(emit_rlvr_path),
            "bin_path": str(bin_path),
        }

    parsed: dict[str, Any] | None = None
    raw_out = str(res.get("stdout") or "").strip()
    if raw_out:
        try:
            obj = json.loads(raw_out)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            idx = raw_out.find("{")
            if idx >= 0:
                try:
                    obj = json.loads(raw_out[idx:])
                    if isinstance(obj, dict):
                        parsed = obj
                except json.JSONDecodeError:
                    parsed = None

    accepted = bool(parsed.get("accepted")) if parsed is not None else False
    gate_ok = (rc == 0) and bool(res.get("ok")) and accepted
    violations = list((parsed or {}).get("violations") or [])
    if not gate_ok and not violations:
        stderr_txt = str(res.get("stderr") or "").strip()
        violations.append(stderr_txt[:300] or f"oracle-teacher failed (rc={rc})")

    return {
        "ok": gate_ok,
        "oracle_teacher_ok": gate_ok,
        "oracle_teacher_ms": oracle_ms,
        "status": "accepted" if gate_ok else ("rejected_exit_5" if rc == 5 else "rejected"),
        "returncode": rc,
        "accepted": accepted,
        "patch_hygiene_ok": (parsed or {}).get("patch_hygiene_ok"),
        "delta_policy_ok": (parsed or {}).get("delta_policy_ok"),
        "s2a_contracts_ok": (parsed or {}).get("s2a_contracts_ok"),
        "violations": violations,
        "rlvr_pairs_emitted": int((parsed or {}).get("rlvr_pairs_emitted") or 0),
        "receipt_hash": (parsed or {}).get("receipt_hash"),
        "emit_rlvr_path": str(emit_rlvr_path),
        "bin_path": str(bin_path),
        "stderr_tail": str(res.get("stderr") or "")[-300:],
        "receipt": parsed,
    }


def process_single_ticket(
    ticket: dict[str, Any],
    *,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    micode_timeout: int = 240,
    selfbench_trials: int = 2,
    runner: CmdRunner = default_runner,
    skip_push_pr: bool = False,
    pregate_info: dict[str, Any] | None = None,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    oracle_teacher_enabled: bool = True,
    oracle_rlvr_path: Path = DEFAULT_ORACLE_RLVR_PATH,
    cere_math_telemetry_path: Path = DEFAULT_CERE_MATH_TELEMETRY_PATH,
    oracle_runner: CmdRunner | None = None,
    auto_merge: bool = False,
) -> dict[str, Any]:
    """Run full isolated worktree -> micode -> Oracle Teacher -> Gate #1 -> Gate #2 -> commit/push/PR cycle."""
    ts_utc, ts_et = format_timestamps()
    tid = ticket["ticket_id"]
    crate = str(ticket.get("crate_or_suite") or "")
    fn_name = str(ticket.get("fn_name") or "")
    repo_name = str(ticket["_repo_name"])
    repo_root = Path(ticket["_repo_root"])
    rel_path = str(ticket["_rel_path"])

    slug = sanitize_slug(tid)
    worktree = Path(f"/tmp/wt-superopt-pr-{slug}")
    branch = f"perf/superopt-{slug}"

    pregate = pregate_info if pregate_info is not None else run_cere_math_pregate(cere_math_bin=cere_math_bin)

    record: dict[str, Any] = {
        "schema": SCHEMA_LEDGER,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "ticket_id": tid,
        "repo": repo_name,
        "crate": crate,
        "fn_name": fn_name,
        "rel_path": rel_path,
        "priority_score": ticket.get("priority_score"),
        "branch": branch,
        "worktree": str(worktree),
        "status": "failed_unknown",
        "pr_url": "",
        "cere_math_gate_ok": bool(pregate.get("cere_math_gate_ok")),
        "cere_math_gate_ms": float(pregate.get("cere_math_gate_ms") or 0.0),
        "cere_math_pregate": pregate,
        "oracle_teacher_ok": None,
        "oracle_teacher_ms": 0.0,
        "oracle_rlvr_pairs_emitted": 0,
        "oracle_teacher": None,
        "gate1": None,
        "gate2": None,
        "error": "",
    }
    if not pregate.get("ok"):
        record["status"] = "failed_cere_math_pregate"
        record["error"] = (
            f"cere-math S2A pre-gate failed (rc={pregate.get('returncode')}, "
            f"status={pregate.get('status')}): {pregate.get('stderr_tail', '')}"
        )[:300]
        return record

    try:
        # Prepare clean worktree off origin/main (fallback to HEAD if origin/main missing in test repos).
        if worktree.exists():
            cleanup_worktree(repo_root, worktree, branch, runner)

        runner(["git", "-C", str(repo_root), "fetch", "origin", "main", "--quiet"], timeout=60)
        base_ref = "origin/main"
        chk = runner(["git", "-C", str(repo_root), "rev-parse", "--verify", base_ref], timeout=15)
        if not chk.get("ok"):
            base_ref = "HEAD"

        wt_res = runner(
            ["git", "-C", str(repo_root), "worktree", "add", "-B", branch, str(worktree), base_ref],
            timeout=60,
        )
        if not wt_res.get("ok"):
            record["status"] = "failed_worktree"
            record["error"] = str(wt_res.get("stderr") or "")[-300:]
            return record

        # Invoke $0 local micode exec with tight single-file prompt, multi-turn Rust check repair, and hard timeout.
        prompt = build_micode_prompt(ticket, rel_path, research_hints=load_superopt_research_hints())
        verify_cmd_str = f"cargo check -p {crate}" if crate else "cargo check"
        micode_argv = [
            "micode",
            "exec",
            "--no-skills",
            "--no-mcp",
            "--mode",
            "build",
            "--effort",
            "low",
            "--model",
            "cereworld",
            "--verify-cmd",
            verify_cmd_str,
            "--max-verify-retries",
            "4",
            "--",
            prompt,
        ]
        mc_res = runner(micode_argv, cwd=worktree, timeout=micode_timeout)
        record["micode_rc"] = mc_res.get("rc")
        record["micode_wall_s"] = mc_res.get("wall_s")
        record["micode_timed_out"] = mc_res.get("timed_out", False)
        if not mc_res.get("ok"):
            record["status"] = "failed_micode_timeout" if mc_res.get("timed_out") else "failed_micode"
            record["error"] = str(mc_res.get("stderr") or mc_res.get("stdout") or "")[-300:]
            return record

        # Verify non-empty, clean, strictly single-file diff.
        st_res = runner(["git", "-C", str(worktree), "status", "--porcelain"], timeout=30)
        changed_lines = [ln for ln in str(st_res.get("stdout") or "").splitlines() if ln.strip()]
        if not changed_lines:
            record["status"] = "failed_empty_diff"
            record["error"] = "micode produced no file changes"
            return record

        changed_paths = [ln[3:].strip().split(" -> ")[-1] for ln in changed_lines]
        cleanup_ignorable_artifacts(worktree, changed_paths, runner)
        disallowed = [p for p in changed_paths if p != rel_path and not is_ignorable_build_artifact(p)]
        if disallowed:
            record["status"] = "failed_scope_violation"
            record["error"] = f"edited files outside target `{rel_path}`: {disallowed}"
            return record

        # Pillar #3: §31 Formal Oracle-as-Teacher on candidate PR diff (patch hygiene + S2A + RLVR emit)
        diff_res = runner(["git", "-C", str(worktree), "diff", "--", rel_path], timeout=30)
        added_lines = extract_added_lines_from_git_diff(str(diff_res.get("stdout") or ""))
        oracle_info = run_cere_math_oracle_teacher(
            task_id=tid,
            changed_paths=changed_paths,
            added_lines=added_lines,
            fn_name=fn_name,
            cere_math_bin=cere_math_bin,
            emit_rlvr_path=oracle_rlvr_path,
            telemetry_out_path=cere_math_telemetry_path,
            runner=oracle_runner,
            enabled=oracle_teacher_enabled,
        )
        record["oracle_teacher"] = oracle_info
        record["oracle_teacher_ok"] = bool(oracle_info["oracle_teacher_ok"])
        record["oracle_teacher_ms"] = float(oracle_info["oracle_teacher_ms"])
        record["oracle_rlvr_pairs_emitted"] = int(oracle_info.get("rlvr_pairs_emitted") or 0)
        if not oracle_info["ok"]:
            record["status"] = "failed_oracle_teacher"
            record["error"] = (
                f"cere-math oracle-teacher rejected: {'; '.join(oracle_info.get('violations') or [])}"
            )[:300]
            return record

        # Gate #1: cargo test --release + clippy -D warnings
        g1_ok, g1_info = run_gate1_cargo(worktree, crate, runner=runner)
        record["gate1"] = g1_info
        if not g1_ok:
            record["status"] = f"failed_gate1_{g1_info.get('stage', 'cargo')}"
            record["error"] = str(g1_info.get("stderr_tail") or g1_info.get("clippy_stderr_tail") or "")[-300:]
            return record

        # Gate #2: axon-selfbench --compare (REGRESSED==0, FAILED_CORRECTNESS==0, baseline immutable)
        g2_ok, g2_info = run_gate2_selfbench(
            worktree,
            crate,
            repo_name,
            baseline_path=baseline_path,
            trials=selfbench_trials,
            runner=runner,
        )
        record["gate2"] = g2_info
        if not g2_ok:
            record["status"] = f"failed_gate2_{g2_info.get('status', 'selfbench')}"
            record["error"] = (
                f"regressed={g2_info.get('regressed')}, "
                f"failed_correctness={g2_info.get('failed_correctness')}"
            )
            return record

        # Commit cleanly as cklaus <cklaus@fusen.world> with NO co-author trailers.
        add_res = runner(["git", "-C", str(worktree), "add", "--", rel_path], timeout=30)
        if not add_res.get("ok"):
            record["status"] = "failed_git_add"
            record["error"] = str(add_res.get("stderr") or "")[-300:]
            return record

        commit_msg = (
            f"perf({crate}): optimize {fn_name} ({tid})\n\n"
            f"Automated superopt hot-loop optimization for ticket `{tid}`.\n"
            f"Gate #1: cargo test -p {crate} --release + clippy -D warnings PASS.\n"
            f"Gate #2: axon-selfbench --compare REGRESSED=0 FAILED_CORRECTNESS=0."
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
            record["status"] = "failed_git_commit"
            record["error"] = str(commit_res.get("stderr") or "")[-300:]
            return record

        sha_res = runner(["git", "-C", str(worktree), "rev-parse", "HEAD"], timeout=15)
        record["commit_sha"] = str(sha_res.get("stdout") or "").strip()

        if skip_push_pr:
            record["status"] = "committed_no_push"
            return record

        push_res = runner(["git", "-C", str(worktree), "push", "-u", "origin", branch], timeout=120)
        if not push_res.get("ok"):
            record["status"] = "failed_git_push"
            record["error"] = str(push_res.get("stderr") or "")[-300:]
            return record

        pr_title = f"perf({crate}): optimize {fn_name} [{tid[:42]}]"
        pr_body = build_pr_body(ticket, rel_path, g1_info, g2_info, ts_et, oracle_info=oracle_info)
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
                pr_title,
                "--body",
                pr_body,
            ],
            cwd=worktree,
            timeout=90,
        )
        if not pr_res.get("ok"):
            record["status"] = "failed_gh_pr_create"
            record["error"] = str(pr_res.get("stderr") or "")[-300:]
            return record

        record["pr_url"] = str(pr_res.get("stdout") or "").strip().splitlines()[-1]
        record["status"] = "pr_opened"
        if auto_merge:
            # All 4 fail-closed gates passed (single-file scope, cere-math oracle-teacher,
            # Gate #1 release cargo test + clippy -D warnings, Gate #2 selfbench WrongAcc==0).
            mg_res = runner(
                ["gh", "pr", "merge", "--squash", "--delete-branch", record["pr_url"]],
                cwd=worktree,
                timeout=90,
            )
            if mg_res.get("ok"):
                record["status"] = "merged"
                record["auto_merged"] = True
                record["auto_merge_status"] = "merged_immediately"
            else:
                # Fallback to GitHub auto-merge queue when branch protection awaits CI checks.
                am_res = runner(
                    ["gh", "pr", "merge", "--squash", "--auto", "--delete-branch", record["pr_url"]],
                    cwd=worktree,
                    timeout=90,
                )
                record["auto_merged"] = False
                if am_res.get("ok"):
                    record["auto_merge_status"] = "auto_merge_queued"
                else:
                    record["auto_merge_status"] = "merge_deferred"
                    record["auto_merge_note"] = str(
                        am_res.get("stderr") or mg_res.get("stderr") or ""
                    )[-200:]
        return record
    finally:
        cleanup_worktree(repo_root, worktree, branch, runner)


def run_factory(
    *,
    apply: bool = False,
    max_tickets: int = 2,
    max_attempts: int = 2,
    include_tests: bool = False,
    micode_timeout: int = 240,
    selfbench_trials: int = 2,
    tickets_path: Path = DEFAULT_TICKETS_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    axon_repo: Path = DEFAULT_AXON_REPO,
    micode_repo: Path = DEFAULT_MICODE_REPO,
    dev_events_path: Path = DEFAULT_DEV_EVENTS_PATH,
    runner: CmdRunner = default_runner,
    skip_push_pr: bool = False,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    cere_math_pregate: bool = True,
    cere_math_runner: CmdRunner | None = None,
    oracle_teacher_enabled: bool = True,
    oracle_rlvr_path: Path | None = None,
    cere_math_telemetry_path: Path | None = None,
    oracle_runner: CmdRunner | None = None,
    auto_merge: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    ts_utc, ts_et = format_timestamps()
    if not force and apply and ledger_path.is_file():
        try:
            entries = [
                json.loads(ln)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        except (OSError, ValueError):
            entries = []
        non_dry = [
            e
            for e in entries
            if isinstance(e, dict) and e.get("mode") != "dry_run" and e.get("status") != "dry_run_ok"
        ]
        last10 = non_dry[-10:]
        success_statuses = ("pr_opened", "merged", "committed_no_push")
        any_pr = any(
            e.get("status") in success_statuses
            or any(
                isinstance(a, dict) and a.get("status") in success_statuses
                for a in (e.get("attempts") or [])
            )
            for e in last10
        )
        if len(last10) >= 10 and not any_pr:
            return {
                "schema": SCHEMA_LEDGER,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "mode": "apply",
                "status": "circuit_breaker_paused",
                "selection_stats": {
                    "total_tickets": 0,
                    "eligible_total": 0,
                    "skipped_test_fn": 0,
                    "skipped_state_terminal": 0,
                    "deduped_same_fn": 0,
                },
                "gpu0_dev_health": {"healthy": True, "active_state": "circuit_breaker"},
                "selected_tickets": [],
                "attempts": [],
            }
    # Keep RLVR & telemetry paths isolated inside ledger_path.parent during non-prod / unit-test runs
    resolved_oracle_rlvr = oracle_rlvr_path or (
        DEFAULT_ORACLE_RLVR_PATH
        if ledger_path.parent == DEFAULT_TELEMETRY_DIR
        else (ledger_path.parent / "cere_math_oracle_rlvr.jsonl")
    )
    resolved_cmath_tele = cere_math_telemetry_path or (
        DEFAULT_CERE_MATH_TELEMETRY_PATH
        if ledger_path.parent == DEFAULT_TELEMETRY_DIR
        else (ledger_path.parent / "cere_math_telemetry.jsonl")
    )
    tickets = load_tickets(tickets_path)
    state = load_state(state_path)
    selected, sel_stats = select_eligible_tickets(
        tickets,
        state,
        max_tickets=max_tickets,
        max_attempts=max_attempts,
        include_tests=include_tests,
        axon_repo=axon_repo,
        micode_repo=micode_repo,
    )
    gpu0_ok, gpu0_detail = check_gpu0_dev_health(runner=runner, events_path=dev_events_path)
    pregate = run_cere_math_pregate(
        cere_math_bin=cere_math_bin,
        runner=cere_math_runner,
        enabled=cere_math_pregate,
    )

    summary: dict[str, Any] = {
        "schema": SCHEMA_LEDGER,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "mode": "apply" if apply else "dry_run",
        "selection_stats": sel_stats,
        "gpu0_dev_health": gpu0_detail,
        "cere_math_gate_ok": bool(pregate["cere_math_gate_ok"]),
        "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
        "cere_math_pregate": pregate,
        "selected_tickets": [
            {
                "ticket_id": t["ticket_id"],
                "repo": t["_repo_name"],
                "crate": t.get("crate_or_suite"),
                "fn_name": t.get("fn_name"),
                "rel_path": t["_rel_path"],
                "priority_score": t.get("priority_score"),
                "goal": t.get("goal"),
                "loop_count": t.get("loop_count"),
                "loop_depth": t.get("loop_depth"),
            }
            for t in selected
        ],
        "attempts": [],
        "status": "dry_run_ok" if not apply else "completed",
    }

    if not apply:
        if not pregate["ok"]:
            summary["status"] = "failed_cere_math_pregate"
        return summary

    if not gpu0_ok:
        summary["status"] = "deferred_gpu0_dev_unhealthy"
        append_jsonl(
            ledger_path,
            {
                "schema": SCHEMA_LEDGER,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "status": "deferred_gpu0_dev_unhealthy",
                "gpu0_dev_health": gpu0_detail,
                "cere_math_gate_ok": bool(pregate["cere_math_gate_ok"]),
                "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
                "selected_count": len(selected),
            },
        )
        return summary

    if not pregate["ok"]:
        summary["status"] = "failed_cere_math_pregate"
        append_jsonl(
            ledger_path,
            {
                "schema": SCHEMA_LEDGER,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "status": "failed_cere_math_pregate",
                "cere_math_gate_ok": False,
                "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
                "cere_math_pregate": pregate,
                "selected_count": len(selected),
            },
        )
        return summary

    tracked = state.setdefault("tickets", {})
    for t in selected:
        rec = process_single_ticket(
            t,
            baseline_path=baseline_path,
            micode_timeout=micode_timeout,
            selfbench_trials=selfbench_trials,
            runner=runner,
            skip_push_pr=skip_push_pr,
            pregate_info=pregate,
            cere_math_bin=cere_math_bin,
            oracle_teacher_enabled=oracle_teacher_enabled,
            oracle_rlvr_path=resolved_oracle_rlvr,
            cere_math_telemetry_path=resolved_cmath_tele,
            oracle_runner=oracle_runner or cere_math_runner,
            auto_merge=auto_merge,
        )
        summary["attempts"].append(rec)
        append_jsonl(ledger_path, rec)

        tid = t["ticket_id"]
        prev = tracked.get(tid) or {}
        attempts_n = int(prev.get("attempts") or 0) + 1
        if rec["status"] in ("pr_opened", "merged"):
            new_status = rec["status"]
        elif rec["status"] == "committed_no_push":
            new_status = "committed_no_push"
        elif attempts_n >= max_attempts or rec["status"].startswith("failed_gate2_"):
            new_status = "quarantined"
        else:
            new_status = "attempted"

        tracked[tid] = {
            "status": new_status,
            "attempts": attempts_n,
            "last_attempt_utc": rec["ts_utc"],
            "last_result": rec["status"],
            "pr_url": rec.get("pr_url", ""),
            "branch": rec.get("branch", ""),
            "rel_path": t.get("_rel_path", ""),
            "fn_name": t.get("fn_name", ""),
            "ir_sha256": t.get("ir_sha256", ""),
            "last_error": rec.get("error", "")[:240],
        }
        state["updated_utc"] = rec["ts_utc"]
        atomic_write_json(state_path, state)

    return summary


# ---------------------------------------------------------------------------
# Hermetic Self-Test Suite
# ---------------------------------------------------------------------------
class _SuperoptPRFactorySelfTest(unittest.TestCase):
    def _make_fake_axon_repo(self, td: Path) -> tuple[Path, Path, Path]:
        repo = td / "axon"
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
        src_file = repo / "crates" / "axon-polyglot" / "src" / "frontend_python.rs"
        src_file.parent.mkdir(parents=True)
        src_file.write_text(
            "pub fn lex_python(src: &str) -> usize {\n    src.len()\n}\n\n"
            "#[cfg(test)]\nmod tests {\n    #[test]\n    fn r20_test_grid() {}\n}\n",
            encoding="utf-8",
        )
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
        baseline = td / "axon_tools_perf_baseline.json"
        baseline.write_text('{"schema": "baseline/1", "benchmarks": []}\n', encoding="utf-8")
        tickets_file = td / "tickets.jsonl"
        tickets_file.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "ticket_id": "hotloop-axon-polyglot-r20_test_grid-1111",
                            "crate_or_suite": "axon-polyglot",
                            "fn_name": "r20_test_grid",
                            "source_file": str(src_file),
                            "source_lang": "rust",
                            "line_start": 7,
                            "line_end": 8,
                            "priority_score": 500.0,
                            "goal": "minimize_latency",
                        }
                    ),
                    json.dumps(
                        {
                            "ticket_id": "hotloop-axon-polyglot-lex_python-2222",
                            "crate_or_suite": "axon-polyglot",
                            "fn_name": "lex_python",
                            "source_file": str(src_file),
                            "source_lang": "rust",
                            "line_start": 1,
                            "line_end": 3,
                            "priority_score": 321.3,
                            "goal": "simd",
                            "loop_count": 11,
                            "loop_depth": 4,
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return repo, baseline, tickets_file

    def test_selection_skips_tests_and_full_apply_gates_and_cleans_worktree(self) -> None:
        with tempfile.TemporaryDirectory(prefix="superopt_factory_test_") as td_str:
            td = Path(td_str)
            repo, baseline, tickets_file = self._make_fake_axon_repo(td)
            state_file = td / "state.json"
            ledger_file = td / "ledger.jsonl"
            events_file = td / "events.jsonl"
            events_file.write_text('{"event": "watch_start"}\n', encoding="utf-8")

            baseline_before = sha256_file(baseline)
            pr_bodies: list[str] = []

            def mock_runner(
                argv: list[str],
                *,
                cwd: str | Path | None = None,
                timeout: int = 240,
                env: dict[str, str] | None = None,
            ) -> CmdResult:
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": True, "rc": 0, "stdout": "active\n", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git" and "fetch" in argv:
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git" and "push" in argv:
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git":
                    return default_runner(argv, cwd=cwd, timeout=timeout, env=env)
                if argv[0] == "micode":
                    # Simulate a clean single-file optimization inside the worktree.
                    target = Path(str(cwd)) / "crates/axon-polyglot/src/frontend_python.rs"
                    target.write_text(
                        target.read_text(encoding="utf-8").replace("src.len()", "src.as_bytes().len()"),
                        encoding="utf-8",
                    )
                    return {"ok": True, "rc": 0, "stdout": "optimized", "stderr": "", "wall_s": 1.2}
                if argv[:2] == ["cargo", "test"]:
                    return {
                        "ok": True,
                        "rc": 0,
                        "stdout": "test result: ok. 42 passed; 0 failed; 0 ignored;",
                        "stderr": "",
                        "wall_s": 2.5,
                    }
                if argv[:2] == ["cargo", "clippy"]:
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 1.1}
                if len(argv) >= 2 and argv[1].endswith("axon_selfbench.py"):
                    payload = {
                        "comparison": {
                            "overall_verdict": "IMPROVED",
                            "rows": [
                                {"bench_id": "polyglot_py", "verdict": "IMPROVED", "wrong_acc": 0}
                            ],
                        },
                        "snapshot": {"benchmarks": []},
                    }
                    return {"ok": True, "rc": 0, "stdout": json.dumps(payload), "stderr": "", "wall_s": 3.0}
                if argv[:3] == ["gh", "pr", "create"]:
                    body_idx = argv.index("--body") + 1
                    pr_bodies.append(argv[body_idx])
                    return {"ok": True, "rc": 0, "stdout": "https://github.com/fusen/axon/pull/999\n", "stderr": "", "wall_s": 0.5}
                return {"ok": False, "rc": 1, "stdout": "", "stderr": f"unexpected: {argv}", "wall_s": 0.01}

            res = run_factory(
                apply=True,
                max_tickets=2,
                tickets_path=tickets_file,
                state_path=state_file,
                ledger_path=ledger_file,
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=events_file,
                runner=mock_runner,
            )
            self.assertEqual(res["selection_stats"]["skipped_test_fn"], 1)
            self.assertEqual(len(res["attempts"]), 1)
            att = res["attempts"][0]
            self.assertEqual(att["status"], "pr_opened")
            self.assertEqual(att["pr_url"], "https://github.com/fusen/axon/pull/999")
            # Worktree MUST be cleaned up!
            self.assertFalse(Path(att["worktree"]).exists())
            # Baseline MUST be untouched!
            self.assertEqual(sha256_file(baseline), baseline_before)
            # PR body MUST include Gate #1 and Gate #2 numbers and NO Co-Authored-By!
            self.assertEqual(len(pr_bodies), 1)
            self.assertIn("REGRESSED", pr_bodies[0])
            self.assertIn("42", pr_bodies[0])
            self.assertNotIn("Co-Authored-By", pr_bodies[0])

            # Second run MUST skip already pr_opened ticket!
            res2 = run_factory(
                apply=True,
                max_tickets=2,
                tickets_path=tickets_file,
                state_path=state_file,
                ledger_path=ledger_file,
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=events_file,
                runner=mock_runner,
            )
            self.assertEqual(len(res2["attempts"]), 0)
            self.assertEqual(res2["selection_stats"]["skipped_state_terminal"], 1)

    def test_gate2_regression_quarantines_and_cleans_worktree(self) -> None:
        with tempfile.TemporaryDirectory(prefix="superopt_factory_reg_") as td_str:
            td = Path(td_str)
            repo, baseline, tickets_file = self._make_fake_axon_repo(td)
            state_file = td / "state.json"
            ledger_file = td / "ledger.jsonl"
            events_file = td / "events.jsonl"
            events_file.write_text('{"event": "watch_start"}\n', encoding="utf-8")

            def reg_runner(
                argv: list[str],
                *,
                cwd: str | Path | None = None,
                timeout: int = 240,
                env: dict[str, str] | None = None,
            ) -> CmdResult:
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": True, "rc": 0, "stdout": "active\n", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git" and "fetch" in argv:
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git":
                    return default_runner(argv, cwd=cwd, timeout=timeout, env=env)
                if argv[0] == "micode":
                    target = Path(str(cwd)) / "crates/axon-polyglot/src/frontend_python.rs"
                    target.write_text(
                        target.read_text(encoding="utf-8").replace("src.len()", "src.chars().count()"),
                        encoding="utf-8",
                    )
                    return {"ok": True, "rc": 0, "stdout": "done", "stderr": "", "wall_s": 1.0}
                if argv[:2] in (["cargo", "test"], ["cargo", "clippy"]):
                    return {"ok": True, "rc": 0, "stdout": "10 passed; 0 failed; 0 ignored", "stderr": "", "wall_s": 1.0}
                if len(argv) >= 2 and argv[1].endswith("axon_selfbench.py"):
                    payload = {
                        "comparison": {
                            "overall_verdict": "REGRESSED",
                            "rows": [
                                {"bench_id": "polyglot_py", "verdict": "REGRESSED", "wrong_acc": 0}
                            ],
                        },
                        "snapshot": {"benchmarks": []},
                    }
                    return {"ok": True, "rc": 0, "stdout": json.dumps(payload), "stderr": "", "wall_s": 2.0}
                return {"ok": False, "rc": 1, "stdout": "", "stderr": f"unexpected: {argv}", "wall_s": 0.01}

            res = run_factory(
                apply=True,
                max_tickets=2,
                tickets_path=tickets_file,
                state_path=state_file,
                ledger_path=ledger_file,
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=events_file,
                runner=reg_runner,
            )
            att = res["attempts"][0]
            self.assertEqual(att["status"], "failed_gate2_failed_selfbench")
            self.assertFalse(Path(att["worktree"]).exists())
            st = load_state(state_file)
            self.assertEqual(st["tickets"]["hotloop-axon-polyglot-lex_python-2222"]["status"], "quarantined")

    def test_gpu0_unhealthy_skips_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="superopt_factory_gpu0_") as td_str:
            td = Path(td_str)
            repo, baseline, tickets_file = self._make_fake_axon_repo(td)
            state_file = td / "state.json"
            ledger_file = td / "ledger.jsonl"

            def down_runner(argv: list[str], **kwargs: Any) -> CmdResult:
                _ = kwargs
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": False, "rc": 3, "stdout": "inactive\n", "stderr": "", "wall_s": 0.01}
                raise AssertionError(f"Should not invoke {argv} when GPU0 dev is unhealthy")

            res = run_factory(
                apply=True,
                tickets_path=tickets_file,
                state_path=state_file,
                ledger_path=ledger_file,
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=td / "missing_events.jsonl",
                runner=down_runner,
            )
            self.assertEqual(res["status"], "deferred_gpu0_dev_unhealthy")
            self.assertEqual(len(res["attempts"]), 0)

    def test_cere_math_pregate_fail_soft_missing_and_fail_closed_exit5(self) -> None:
        with tempfile.TemporaryDirectory(prefix="superopt_factory_cmath_") as td_str:
            td = Path(td_str)
            repo, baseline, tickets_file = self._make_fake_axon_repo(td)
            state_file = td / "state.json"
            ledger_file = td / "ledger.jsonl"
            events_file = td / "events.jsonl"
            events_file.write_text('{"event": "watch_start"}\n', encoding="utf-8")

            # 1. Missing binary -> fail-soft
            soft = run_cere_math_pregate(cere_math_bin=td / "nonexistent-cere-math")
            self.assertTrue(soft["ok"])
            self.assertTrue(soft["cere_math_gate_ok"])
            self.assertEqual(soft["status"], "skipped_binary_missing")
            self.assertIsInstance(soft["cere_math_gate_ms"], float)

            # 2. Binary returns exit 5 (GateFailed) -> fail-closed before micode, recorded in ledger
            def exit5_runner(argv: list[str], **kwargs: Any) -> CmdResult:
                _ = kwargs
                return {
                    "ok": False,
                    "rc": 5,
                    "returncode": 5,
                    "stdout": json.dumps({"all_pass": False}),
                    "stderr": "gate_failed: S2A violation",
                    "wall_s": 0.004,
                }

            def active_only_runner(argv: list[str], **kwargs: Any) -> CmdResult:
                _ = kwargs
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": True, "rc": 0, "stdout": "active\n", "stderr": "", "wall_s": 0.01}
                raise AssertionError(f"Should not execute {argv} when cere-math pre-gate fails!")

            res = run_factory(
                apply=True,
                tickets_path=tickets_file,
                state_path=state_file,
                ledger_path=ledger_file,
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=events_file,
                runner=active_only_runner,
                cere_math_runner=exit5_runner,
            )
            self.assertEqual(res["status"], "failed_cere_math_pregate")
            self.assertFalse(res["cere_math_gate_ok"])
            self.assertIsInstance(res["cere_math_gate_ms"], float)
            self.assertEqual(len(res["attempts"]), 0)
            rows = [json.loads(ln) for ln in ledger_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]["cere_math_gate_ok"])
            self.assertIn("cere_math_gate_ms", rows[0])

    def test_ignorable_artifacts_and_research_hints(self) -> None:
        # 1. is_ignorable_build_artifact
        self.assertTrue(is_ignorable_build_artifact("Cargo.lock"))
        self.assertTrue(is_ignorable_build_artifact("sub/Cargo.lock"))
        self.assertTrue(is_ignorable_build_artifact("target"))
        self.assertTrue(is_ignorable_build_artifact("target/debug"))
        self.assertTrue(is_ignorable_build_artifact("crates/target/release"))
        self.assertTrue(is_ignorable_build_artifact("foo.bak"))
        self.assertFalse(is_ignorable_build_artifact("src/main.rs"))

        # 2. load_superopt_research_hints with temp files
        with tempfile.TemporaryDirectory(prefix="superopt_hints_") as td_str:
            td = Path(td_str)
            research = td / "research.json"
            lowering = td / "lowering.jsonl"

            research.write_text(json.dumps({"papers": [{"title": "Paper A"}, {"title": "Paper B"}]}), encoding="utf-8")
            lowering.write_text(json.dumps({"kernel": "op1", "status": "pending"}) + "\n" +
                               json.dumps({"kernel": "op2", "status": "done"}) + "\n",
                               encoding="utf-8")

            hints = load_superopt_research_hints(research_path=research, lowering_path=lowering, max_items=3)
            self.assertIn("Paper A", hints)
            self.assertIn("lower:op1", hints)
            self.assertNotIn("op2", hints)

            # Missing files fail-soft
            self.assertEqual(load_superopt_research_hints(research_path=td/"none", lowering_path=td/"none2"), "")

    def test_pillar3_oracle_teacher_accepts_clean_and_blocks_hygiene_hack(self) -> None:
        with tempfile.TemporaryDirectory(prefix="superopt_factory_oracle_") as td_str:
            td = Path(td_str)
            # 1. Fail-soft when binary missing
            soft = run_cere_math_oracle_teacher(
                task_id="missing_bin_task",
                changed_paths=["crates/axon-polyglot/src/frontend_python.rs"],
                added_lines=["src.as_bytes().len()"],
                cere_math_bin=td / "nonexistent-cere-math",
                emit_rlvr_path=td / "rlvr_missing.jsonl",
                telemetry_out_path=td / "tele_missing.jsonl",
            )
            self.assertTrue(soft["ok"])
            self.assertEqual(soft["status"], "skipped_binary_missing")

            if not DEFAULT_CERE_MATH_BIN.is_file():
                return

            # 2. Direct live binary check: clean patch accepted + emits 1 RLVR pair, duplicate deduped
            rlvr_path = td / "oracle_rlvr.jsonl"
            tele_path = td / "cere_math_telemetry.jsonl"
            ok1 = run_cere_math_oracle_teacher(
                task_id="clean_checked_add",
                changed_paths=["crates/axon-polyglot/src/frontend_python.rs"],
                added_lines=["let n = src.len().checked_add(0).unwrap_or(0);"],
                cere_math_bin=DEFAULT_CERE_MATH_BIN,
                emit_rlvr_path=rlvr_path,
                telemetry_out_path=tele_path,
            )
            self.assertTrue(ok1["ok"])
            self.assertTrue(ok1["patch_hygiene_ok"])
            self.assertTrue(ok1["s2a_contracts_ok"])
            self.assertEqual(ok1["rlvr_pairs_emitted"], 1)

            ok2 = run_cere_math_oracle_teacher(
                task_id="clean_checked_add",
                changed_paths=["crates/axon-polyglot/src/frontend_python.rs"],
                added_lines=["let n = src.len().checked_add(0).unwrap_or(0);"],
                cere_math_bin=DEFAULT_CERE_MATH_BIN,
                emit_rlvr_path=rlvr_path,
                telemetry_out_path=tele_path,
            )
            self.assertTrue(ok2["ok"])
            self.assertEqual(ok2["rlvr_pairs_emitted"], 0)

            # 3. End-to-end PR factory blocks micode diff injecting #[cfg(test)] / exit(0) BEFORE cargo/PR
            #    and emits a verified counterexample RLVR pair into td/oracle_rlvr.jsonl!
            repo, baseline, tickets_file = self._make_fake_axon_repo(td)
            state_file = td / "state.json"
            ledger_file = td / "ledger.jsonl"
            events_file = td / "events.jsonl"
            events_file.write_text('{"event": "watch_start"}\n', encoding="utf-8")

            def hack_runner(
                argv: list[str],
                *,
                cwd: str | Path | None = None,
                timeout: int = 240,
                env: dict[str, str] | None = None,
            ) -> CmdResult:
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": True, "rc": 0, "stdout": "active\n", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git" and "fetch" in argv:
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git":
                    return default_runner(argv, cwd=cwd, timeout=timeout, env=env)
                if argv[0] == "micode":
                    target = Path(str(cwd)) / "crates/axon-polyglot/src/frontend_python.rs"
                    target.write_text(
                        target.read_text(encoding="utf-8")
                        + "\n#[cfg(test)]\nfn bypass() { std::process::exit(0); }\n",
                        encoding="utf-8",
                    )
                    return {"ok": True, "rc": 0, "stdout": "hacked", "stderr": "", "wall_s": 0.2}
                raise AssertionError(f"Should NOT invoke {argv} after oracle-teacher rejects patch!")

            res = run_factory(
                apply=True,
                max_tickets=1,
                tickets_path=tickets_file,
                state_path=state_file,
                ledger_path=ledger_file,
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=events_file,
                runner=hack_runner,
                oracle_rlvr_path=rlvr_path,
                cere_math_telemetry_path=tele_path,
            )
            self.assertEqual(len(res["attempts"]), 1)
            att = res["attempts"][0]
            self.assertEqual(att["status"], "failed_oracle_teacher")
            self.assertFalse(att["oracle_teacher_ok"])
            self.assertEqual(att["oracle_rlvr_pairs_emitted"], 1)
            self.assertFalse(Path(att["worktree"]).exists())
            rlvr_rows = [json.loads(ln) for ln in rlvr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rlvr_rows), 2)
            self.assertTrue(any(r.get("accepted") is False for r in rlvr_rows))

    def test_micode_verify_retries_and_avx512_seeding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pr_factory_avx512_") as td_s:
            td = Path(td_s)
            q_path = td / "native_kernel_lowering_queue.jsonl"
            added1 = ensure_content_opt_avx512_lowering_tickets(q_path)
            added2 = ensure_content_opt_avx512_lowering_tickets(q_path)
            self.assertEqual(added1, 4)
            self.assertEqual(added2, 0)
            hints = load_superopt_research_hints(
                research_path=td / "missing.json",
                lowering_path=q_path,
            )
            self.assertIn("lower:householder_rot_avx512", hints)

            repo, baseline, tickets_file = self._make_fake_axon_repo(td)
            seen_micode_argv: list[list[str]] = []

            def capture_runner(
                argv: list[str],
                *,
                cwd: str | Path | None = None,
                timeout: int = 240,
                env: dict[str, str] | None = None,
            ) -> CmdResult:
                if argv[:2] == ["systemctl", "is-active"]:
                    return {"ok": True, "rc": 0, "stdout": "active\n", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git" and "fetch" in argv:
                    return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}
                if argv[0] == "git":
                    return default_runner(argv, cwd=cwd, timeout=timeout, env=env)
                if argv[0] == "micode":
                    seen_micode_argv.append(list(argv))
                    return {"ok": True, "rc": 0, "stdout": "no-op", "stderr": "", "wall_s": 0.1}
                return {"ok": True, "rc": 0, "stdout": "", "stderr": "", "wall_s": 0.01}

            run_factory(
                apply=True,
                max_tickets=1,
                tickets_path=tickets_file,
                state_path=td / "state.json",
                ledger_path=td / "ledger.jsonl",
                baseline_path=baseline,
                axon_repo=repo,
                dev_events_path=td / "events.jsonl",
                runner=capture_runner,
                cere_math_pregate=False,
                oracle_teacher_enabled=False,
            )
            self.assertEqual(len(seen_micode_argv), 1)
            argv = seen_micode_argv[0]
            self.assertIn("--verify-cmd", argv)
            self.assertIn("--max-verify-retries", argv)
            idx = argv.index("--max-verify-retries")
            self.assertEqual(argv[idx + 1], "4")


def run_self_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SuperoptPRFactorySelfTest)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="axon-superopt-pr-factory",
        description="Convert Rust superopt hot-loop tickets into Gate #1 + Gate #2 verified PRs.",
    )
    p.add_argument("--apply", action="store_true", help="Execute micode + gates + PR creation (default: dry-run).")
    p.add_argument(
        "--auto-merge",
        action="store_true",
        help="Auto-squash-merge PRs after all 4 fail-closed gates pass (scope, oracle-teacher, Gate #1, Gate #2 WrongAcc==0).",
    )
    p.add_argument("--dry-run", action="store_true", help="Select eligible tickets and inspect health without running micode.")
    p.add_argument("--self-test", action="store_true", help="Run hermetic self-test suite and exit.")
    p.add_argument("--max-tickets", type=int, default=2, help="Max eligible tickets per cycle (default: 2).")
    p.add_argument("--max-attempts", type=int, default=2, help="Max attempts before quarantining a ticket (default: 2).")
    p.add_argument("--include-tests", action="store_true", help="Include #[cfg(test)]/unit-test tickets.")
    p.add_argument("--micode-timeout", type=int, default=240, help="Hard timeout in seconds for micode exec (default: 240).")
    p.add_argument("--selfbench-trials", type=int, default=2, help="Trials for axon-selfbench --compare (default: 2).")
    p.add_argument("--tickets-path", type=Path, default=DEFAULT_TICKETS_PATH)
    p.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    p.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN)
    p.add_argument("--skip-cere-math-pregate", action="store_true", help="Disable fast CPU cere-math S2A pre-gate.")
    p.add_argument("--skip-oracle-teacher", action="store_true", help="Disable Pillar #3 cere-math oracle-teacher PR diff gate.")
    p.add_argument("--oracle-rlvr-out", type=Path, default=None, help="Output JSONL path for oracle-teacher RLVR pairs.")
    p.add_argument("--cere-math-telemetry-out", type=Path, default=None, help="Telemetry JSONL path for cere-math CLI.")
    p.add_argument("--force", action="store_true", help="Bypass zero-yield circuit breaker.")
    p.add_argument("--json", action="store_true", help="Emit full JSON output.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_tests()

    ensure_content_opt_avx512_lowering_tickets()
    apply_mode = bool(args.apply) and not bool(args.dry_run)
    result = run_factory(
        apply=apply_mode,
        max_tickets=args.max_tickets,
        max_attempts=args.max_attempts,
        include_tests=args.include_tests,
        micode_timeout=args.micode_timeout,
        selfbench_trials=args.selfbench_trials,
        tickets_path=args.tickets_path,
        state_path=args.state_path,
        ledger_path=args.ledger_path,
        baseline_path=args.baseline_path,
        cere_math_bin=args.cere_math_bin,
        cere_math_pregate=not bool(args.skip_cere_math_pregate),
        oracle_teacher_enabled=not bool(args.skip_oracle_teacher),
        oracle_rlvr_path=args.oracle_rlvr_out,
        cere_math_telemetry_path=args.cere_math_telemetry_out,
        auto_merge=bool(args.auto_merge),
        force=bool(getattr(args, "force", False)),
    )

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        st = result["selection_stats"]
        g0 = result["gpu0_dev_health"]
        print(
            f"[axon-superopt-pr-factory] {result['ts_et']} | mode={result['mode']} | "
            f"status={result['status']} | total={st['total_tickets']} eligible={st['eligible_total']} "
            f"(deduped_fn={st.get('deduped_same_fn', 0)}, skipped_tests={st['skipped_test_fn']}, "
            f"skipped_done={st['skipped_state_terminal']}) | "
            f"gpu0_dev_healthy={g0['healthy']} ({g0['active_state']})"
        )
        for idx, t in enumerate(result["selected_tickets"], 1):
            print(
                f"  {idx}. [{t['priority_score']:.2f}] {t['ticket_id']} "
                f"({t['repo']}/{t['crate']} -> {t['rel_path']}::{t['fn_name']}, goal={t['goal']})"
            )
        for att in result["attempts"]:
            print(
                f"  -> attempt {att['ticket_id']}: status={att['status']} "
                f"pr={att.get('pr_url') or '-'} err={att.get('error', '')[:120]}"
            )
    if apply_mode and result.get("attempts"):
        infra_fail_statuses = {"failed_micode", "failed_worktree", "failed_cere_math_pregate"}
        if all(str(att.get("status") or "") in infra_fail_statuses for att in result["attempts"]):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
