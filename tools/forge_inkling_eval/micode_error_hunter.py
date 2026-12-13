#!/usr/bin/env python3
"""MiCode Error-Hunter RSI Loop: continuous hidden-error auditing & guarded self-healing.

Scans recent `micode_exec_trajectories.jsonl` and `micode_first_receipts.jsonl` for silent
tool/session/router failure modes (e.g. `tool call truncated`, absolute-path rejections,
schema friction, blank `session_error`, timeout cliffs), writes:
  - `/var/lib/axon-forge/telemetry/MICODE_ERROR_AUDIT.json`
  - `/var/lib/axon-forge/telemetry/MICODE_ERROR_AUDIT.md`

When invoked with `--auto-fix`, selects the highest-impact recurring fixable signature
above threshold (respecting a per-signature 24h cooldown), runs `micode_first_runner.py`
with `--dual-review` (`APPROVE`, `static_ok: true`, `verify_ok: true`), and only commits /
deploys on verified pass. NEVER touches GPU 1 (`cere-t4.service`) or frozen baselines.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
TRAJECTORIES_PATH = INTAKE_DIR / "micode_exec_trajectories.jsonl"
RECEIPTS_PATH = TELEMETRY_DIR / "micode_first_receipts.jsonl"
AUDIT_JSON_PATH = TELEMETRY_DIR / "MICODE_ERROR_AUDIT.json"
AUDIT_MD_PATH = TELEMETRY_DIR / "MICODE_ERROR_AUDIT.md"
COOLDOWN_PATH = TELEMETRY_DIR / "micode_error_hunter_cooldowns.json"

MICODE_REPO = Path("/home/cklaus/projects/aicoding/micode")
AXON_REPO = Path("/home/cklaus/projects/axon")
MICODE_FIRST_RUNNER = AXON_REPO / "tools/forge_inkling_eval/micode_first_runner.py"
AUTO_UPGRADE = AXON_REPO / "tools/forge_inkling_eval/ecosystem_auto_upgrade.py"

SCHEMA_VERSION = "axon.micode_error_audit/1"
COOLDOWN_SECONDS = 24 * 3600

# Known signature classifiers: (id, repo, verify_cmd, fixable_hint, regex)
SIGNATURE_RULES: list[tuple[str, str, str, str, re.Pattern[str]]] = [
    (
        "tool_call_truncated",
        str(MICODE_REPO),
        'export PATH="/home/cklaus/.cargo/bin:/root/.cargo/bin:$PATH" && cd /home/cklaus/projects/aicoding/micode && cargo test -p micode-providers --lib openai::tests::',
        "Check OpenAiCompatibleAdapter max_tokens and fusen_router CERED_DEFAULT_MAX_TOKENS (should be >= 16384) and prompt guidance for large writes.",
        re.compile(r"tool call truncated|turn_length_truncated", re.I),
    ),
    (
        "absolute_path_rejected",
        str(MICODE_REPO),
        'export PATH="/home/cklaus/.cargo/bin:/root/.cargo/bin:$PATH" && cd /home/cklaus/projects/aicoding/micode && cargo test -p micode-core --lib tools::tests::',
        "Ensure tools::resolve_within normalizes in-workspace absolute paths cleanly while still rejecting out-of-workspace absolute paths.",
        re.compile(r"is absolute; tool paths must be relative", re.I),
    ),
    (
        "edit_schema_friction",
        str(MICODE_REPO),
        'export PATH="/home/cklaus/.cargo/bin:/root/.cargo/bin:$PATH" && cd /home/cklaus/projects/aicoding/micode && cargo test -p micode-core --lib tools::fs_edit::',
        "Ensure fs_edit accepts file_path alias and ignores empty edits/old_string partner fields.",
        re.compile(r'edit takes either "edits"|requires a string "path" argument', re.I),
    ),
    (
        "permission_tier_ceiling_denied",
        str(MICODE_REPO),
        'export PATH="/home/cklaus/.cargo/bin:/root/.cargo/bin:$PATH" && cd /home/cklaus/projects/aicoding/micode && cargo test -p micode-delegate --lib',
        "Inspect false-positive critical tier denials in headless verify/test commands without weakening real security boundaries.",
        re.compile(r"permission gate denied this call: tier ceiling exceeded", re.I),
    ),
    (
        "blank_session_error",
        str(MICODE_REPO),
        'export PATH="/home/cklaus/.cargo/bin:/root/.cargo/bin:$PATH" && cd /home/cklaus/projects/aicoding/micode && cargo test -p micode --lib exec::tests::',
        "Ensure TrajectoryTapRenderer records MiCodeEvent::SessionError.code alongside message.",
        re.compile(r"^__BLANK_SESSION_ERROR__$"),
    ),
    (
        "timeout_budget_exhausted",
        str(AXON_REPO),
        "python3 -m py_compile /home/cklaus/projects/axon/tools/forge_inkling_eval/micode_first_runner.py",
        "Inspect slow turns or retry thrashing exhausting micode_first_runner time budget.",
        re.compile(r"time budget \d+s exhausted|micode timed out after", re.I),
    ),
]


def _normalize_error_text(tool: str, msg: str) -> tuple[str, str]:
    """Return (signature_id, canonical_label)."""
    clean = " ".join((msg or "").split()).strip()
    if tool == "session_error" and not clean:
        return "blank_session_error", "session_error: <blank summary>"
    for sig_id, _repo, _vcmd, _hint, pat in SIGNATURE_RULES:
        if pat.search(clean):
            return sig_id, f"{tool}: {sig_id}"
    # Generic normalized signature for unknown emerging failures
    norm = re.sub(r'"/[^"]+"', '"<path>"', clean)
    norm = re.sub(r"\b[0-9a-f]{7,}\b", "<hex>", norm)
    norm = re.sub(r"\b\d+\b", "<n>", norm)[:90]
    h = hashlib.sha256(f"{tool}:{norm}".encode("utf-8")).hexdigest()[:10]
    return f"other_{h}", f"{tool}: {norm}"


def _parse_iso_ts(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and raw > 1_000_000_000:
        return float(raw) / 1000.0 if raw > 1e12 else float(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip().replace("Z", "+00:00")
    for suffix in (" EST", " EDT", " UTC"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
            break
    try:
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def audit_logs(
    trajectories_path: Path = TRAJECTORIES_PATH,
    receipts_path: Path = RECEIPTS_PATH,
    window_hours: float = 24.0,
    max_trajectories: int = 300,
    max_receipts: int = 300,
    alert_rate_pct: float = 5.0,
    alert_min_hits: int = 5,
    now_ts: float | None = None,
) -> dict[str, Any]:
    now = now_ts if now_ts is not None else time.time()
    cutoff = now - window_hours * 3600.0

    sig_hits: collections.Counter[str] = collections.Counter()
    sig_runs: collections.Counter[str] = collections.Counter()
    sig_labels: dict[str, str] = {}
    sig_samples: dict[str, str] = {}
    total_traj = 0
    trunc_runs = 0

    if trajectories_path.exists():
        lines = trajectories_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-max_trajectories:]
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = _parse_iso_ts(rec.get("ts_utc") or rec.get("ts") or rec.get("ts_ms") or rec.get("ts_et"))
            if ts is not None and ts < cutoff:
                continue
            total_traj += 1
            seen_in_run: set[str] = set()
            for ev in rec.get("events") or []:
                if not isinstance(ev, dict):
                    continue
                kind = str(ev.get("kind") or "")
                if kind == "tool_error":
                    tool = str(ev.get("summary") or ev.get("tool") or "tool")
                    msg = str(ev.get("output_preview") or ev.get("error") or ev.get("message") or "")
                    sig_id, label = _normalize_error_text(tool, msg)
                    sig_hits[sig_id] += 1
                    seen_in_run.add(sig_id)
                    sig_labels.setdefault(sig_id, label)
                    sig_samples.setdefault(sig_id, f"{tool}: {msg[:180]}")
                elif kind == "session_error":
                    msg = str(ev.get("summary") or ev.get("message") or "")
                    sig_id, label = _normalize_error_text("session_error", msg)
                    sig_hits[sig_id] += 1
                    seen_in_run.add(sig_id)
                    sig_labels.setdefault(sig_id, label)
                    sig_samples.setdefault(sig_id, f"session_error: {msg[:180]}")
            for s in seen_in_run:
                sig_runs[s] += 1
            if "tool_call_truncated" in seen_in_run:
                trunc_runs += 1

    total_runs = 0
    local_resolved = 0
    receipt_errors: collections.Counter[str] = collections.Counter()
    if receipts_path.exists():
        lines = receipts_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-max_receipts:]
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") != "micode_run":
                continue
            ts = _parse_iso_ts(rec.get("ts_utc") or rec.get("ts_et"))
            if ts is not None and ts < cutoff:
                continue
            total_runs += 1
            if rec.get("local_resolved"):
                local_resolved += 1
            else:
                et = str(rec.get("error_tail") or "")
                sig_id, label = _normalize_error_text("receipt", et)
                if sig_id in ("tool_call_truncated", "timeout_budget_exhausted"):
                    sig_hits[sig_id] += 1
                    sig_runs[sig_id] += 1
                    sig_labels.setdefault(sig_id, label)
                    sig_samples.setdefault(sig_id, et[:180])
                receipt_errors[sig_id] += 1

    rule_map = {r[0]: r for r in SIGNATURE_RULES}
    denom = max(1, total_traj or total_runs)
    signatures: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    for sig_id, hits in sig_hits.most_common(20):
        runs_affected = sig_runs.get(sig_id, hits)
        rate_pct = round(100.0 * runs_affected / denom, 1)
        rule = rule_map.get(sig_id)
        entry = {
            "signature": sig_id,
            "label": sig_labels.get(sig_id, sig_id),
            "hits": hits,
            "runs_affected": runs_affected,
            "run_rate_pct": rate_pct,
            "sample": sig_samples.get(sig_id, ""),
            "known_rule": rule is not None,
            "repo": rule[1] if rule else str(MICODE_REPO),
            "verify_cmd": rule[2] if rule else "",
            "hint": rule[3] if rule else "Investigate recurring tool/session failure signature and add regression test.",
        }
        signatures.append(entry)
        if hits >= alert_min_hits and rate_pct >= alert_rate_pct:
            alerts.append(entry)

    trunc_rate_pct = round(100.0 * trunc_runs / max(1, total_traj), 1) if total_traj else 0.0
    local_res_pct = round(100.0 * local_resolved / max(1, total_runs), 1) if total_runs else None
    status = "ALERT" if alerts else ("OK" if (total_traj > 0 or total_runs > 0) else "INFO")
    now_dt = dt.datetime.fromtimestamp(now, tz=dt.timezone.utc)
    return {
        "schema": SCHEMA_VERSION,
        "ts_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_hours": window_hours,
        "status": status,
        "trajectories_scanned": total_traj,
        "receipts_scanned": total_runs,
        "local_resolution_pct": local_res_pct,
        "tool_call_truncated_runs": trunc_runs,
        "tool_call_truncated_pct": trunc_rate_pct,
        "alert_count": len(alerts),
        "alerts": alerts[:8],
        "top_signatures": signatures[:12],
        "auto_fix": None,
    }


FLEET_TARGETS: dict[str, list[tuple[str, str]]] = {
    "megapc-wsl": [
        ("MiRooms", "/opt/mirelay"),
        ("MiOp", "/root/projects/op"),
        ("MiNotes", "/root/projects/MiNotes"),
        ("MiPoint", "/root/projects/Cklaus1-mipoint"),
        ("MiHomes", "/root/projects/MiHomes"),
        ("MiBot", "/root/projects/MiBot"),
        ("micode", "/root/micode"),
    ],
    "evo": [],
}


def _audit_local_stack() -> dict[str, Any]:
    """Read-only health & hidden-error audit for gpumaster Axon/LoopGate/CERE/MiRooms services."""
    issues: list[dict[str, Any]] = []
    failed_units: list[str] = []
    try:
        r = subprocess.run(
            ["systemctl", "--failed", "--type=service", "--no-pager", "--no-legend"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for line in r.stdout.splitlines():
            parts = line.split()
            unit = next((p for p in parts if p.endswith(".service")), "")
            if not unit or unit.startswith("apport-coredump") or unit == "plocate-updatedb.service":
                continue
            failed_units.append(unit)
            issues.append({"host": "gpumaster", "subsystem": unit, "kind": "systemd_failed", "detail": line[:140]})
    except Exception:
        pass

    cc_path = TELEMETRY_DIR / "RSI_COMMAND_CENTER.json"
    if cc_path.is_file():
        try:
            cc = json.loads(cc_path.read_text(encoding="utf-8"))
            cb = cc.get("compilebench") or {}
            if cb.get("present") and int(cb.get("records") or 0) > int(cb.get("ok") or 0):
                non_ok = int(cb.get("records") or 0) - int(cb.get("ok") or 0)
                issues.append({
                    "host": "gpumaster",
                    "subsystem": "compilebench",
                    "kind": "non_ok_records",
                    "detail": f"{cb.get('ok')}/{cb.get('records')} OK ({non_ok} non-OK)",
                })
            rt = cc.get("fusen_router") or {}
            if rt and rt.get("tool_canary_ok") is False:
                issues.append({"host": "gpumaster", "subsystem": "fusen_router", "kind": "canary_failed", "detail": "tool_canary_ok=False"})
            lg = cc.get("loopgate_rsi") or {}
            if lg and str(lg.get("status") or "").lower() not in ("ok", "pass", ""):
                issues.append({"host": "gpumaster", "subsystem": "loopgate_rsi", "kind": "non_ok_status", "detail": f"status={lg.get('status')}"})
            mr = cc.get("metal_rsi") or {}
            if mr and int(mr.get("wrong_acc") or 0) != 0:
                issues.append({"host": "gpumaster", "subsystem": "axon_metal_rsi", "kind": "wrong_acc_nonzero", "detail": f"wrong_acc={mr.get('wrong_acc')}"})
        except Exception:
            pass

    gpu1_active = _gpu1_cere_t4_active()
    if not gpu1_active:
        issues.append({"host": "gpumaster", "subsystem": "cere-t4.service", "kind": "gpu1_inactive", "detail": "GPU 1 prod service not active"})

    return {
        "host": "gpumaster",
        "reachable": True,
        "gpu1_cere_t4_active": gpu1_active,
        "failed_services": failed_units,
        "issue_count": len(issues),
        "issues": issues[:12],
    }


def _audit_remote_host(host: str, repos: list[tuple[str, str]]) -> dict[str, Any]:
    """Read-only SSH health & repo drift probe (fail-soft if unreachable)."""
    repo_checks = " ".join(f'"{name}:{path}"' for name, path in repos)
    script = f"""
echo "HOST=$(hostname)"
systemctl --failed --type=service --no-pager --no-legend 2>/dev/null | awk '{{for(i=1;i<=NF;i++) if($i ~ /\\.service$/) {{print "FAILED="$i; break}}}}' || true
for spec in {repo_checks}; do
  name="${{spec%%:*}}"; path="${{spec#*:}}"
  if [ -d "$path/.git" ]; then
    dirty=$(git -C "$path" status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')
    br=$(git -C "$path" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "?")
    echo "REPO=$name|$br|$dirty|$path"
  fi
done
"""
    try:
        r = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=4", "-o", "BatchMode=yes", host, script],
            capture_output=True,
            text=True,
            timeout=12,
        )
    except Exception as exc:
        return {"host": host, "reachable": False, "error": str(exc)[:100], "failed_services": [], "repos": [], "issue_count": 0, "issues": []}

    if r.returncode != 0:
        return {"host": host, "reachable": False, "error": (r.stderr or f"ssh rc={r.returncode}").strip()[:120], "failed_services": [], "repos": [], "issue_count": 0, "issues": []}

    failed_services: list[str] = []
    repo_rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for line in r.stdout.splitlines():
        if line.startswith("FAILED="):
            svc = line.split("=", 1)[1].strip()
            if svc and not svc.startswith("apport-coredump") and svc != "dailyaidecheck.service":
                failed_services.append(svc)
                issues.append({"host": host, "subsystem": svc, "kind": "systemd_failed", "detail": f"{host}:{svc} failed"})
        elif line.startswith("REPO="):
            parts = line.split("=", 1)[1].split("|")
            if len(parts) == 4:
                name, br, dirty_s, path = parts
                dirty = int(dirty_s) if dirty_s.isdigit() else 0
                repo_rows.append({"name": name, "branch": br, "dirty_tracked": dirty, "path": path})
                if dirty > 0:
                    issues.append({"host": host, "subsystem": name, "kind": "dirty_repo", "detail": f"{dirty} modified tracked file(s) in {path}"})
    return {
        "host": host,
        "reachable": True,
        "failed_services": failed_services,
        "repos": repo_rows,
        "issue_count": len(issues),
        "issues": issues[:12],
    }


def audit_fleet(*, include_remote: bool = True) -> dict[str, Any]:
    hosts: list[dict[str, Any]] = [_audit_local_stack()]
    if include_remote:
        for host, repos in FLEET_TARGETS.items():
            hosts.append(_audit_remote_host(host, repos))
    total_failed = sum(len(h.get("failed_services") or []) for h in hosts)
    total_issues = sum(int(h.get("issue_count") or 0) for h in hosts)
    return {
        "hosts": hosts,
        "failed_services_total": total_failed,
        "issues_total": total_issues,
    }


def render_audit_markdown(audit: dict[str, Any]) -> str:
    fleet = audit.get("fleet") or {}
    lines = [
        "# MiCode & Fleet Hidden-Error Audit (Error-Hunter RSI Loop)",
        "",
        f"- **Updated (UTC):** `{audit['ts_utc']}` | **Window:** `{audit['window_hours']}h` | **Status:** `{audit['status']}`",
        f"- **MiCode Scanned:** `trajectories={audit['trajectories_scanned']}` | `micode_runs={audit['receipts_scanned']}` | `local_resolution={audit.get('local_resolution_pct')}%` | `tool_call_truncated={audit['tool_call_truncated_runs']} ({audit['tool_call_truncated_pct']}%)`",
        f"- **Fleet Health:** `failed_services={fleet.get('failed_services_total', 0)}` | `stack_issues={fleet.get('issues_total', 0)}`",
        "",
        "## MiCode Top Error Signatures",
        "",
        "| Signature | Hits | Runs Affected | Rate | Sample |",
        "|---|---:|---:|---:|---|",
    ]
    for s in audit.get("top_signatures") or []:
        sample = str(s.get("sample") or "").replace("|", "/").replace("\n", " ")[:90]
        lines.append(
            f"| `{s['signature']}` | {s['hits']} | {s['runs_affected']} | {s['run_rate_pct']}% | `{sample}` |"
        )
    if not audit.get("top_signatures"):
        lines.append("| *(none)* | 0 | 0 | 0.0% | clean window |")
    if fleet.get("hosts"):
        lines.extend(["", "## Fleet Host & Active-Repo Health (`gpumaster` · `megapc-wsl` · `evo`)", "", "| Host | Reachable | Failed Services | Issues |", "|---|---|---|---:|"])
        for h in fleet["hosts"]:
            svcs = ", ".join(h.get("failed_services") or []) or "none"
            lines.append(f"| `{h['host']}` | `{h.get('reachable')}` | `{svcs}` | {h.get('issue_count', 0)} |")
    af = audit.get("auto_fix")
    if af:
        lines.extend(["", f"- **Auto-Fix Action:** `{json.dumps(af, sort_keys=True)}`"])
    return "\n".join(lines) + "\n"


def _load_cooldowns(path: Path = COOLDOWN_PATH) -> dict[str, float]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def _save_cooldowns(cooldowns: dict[str, float], path: Path = COOLDOWN_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cooldowns, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _gpu1_cere_t4_active() -> bool:
    try:
        r = subprocess.run(["systemctl", "is-active", "cere-t4.service"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() == "active"
    except Exception:
        return False


def _repo_tracked_clean(repo: Path) -> bool:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return r.returncode == 0 and not r.stdout.strip()
    except Exception:
        return False


def _stage_clean_modified(repo: Path) -> list[str]:
    r = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    safe: list[str] = []
    for raw in r.stdout.splitlines():
        rel = raw.strip()
        if not rel or rel.endswith("Cargo.lock") or rel.endswith(".bak") or "/target/" in rel:
            continue
        safe.append(rel)
    if safe:
        subprocess.run(["git", "-C", str(repo), "add", "--", *safe], check=False, timeout=15)
    return safe


def attempt_guarded_autofix(
    audit: dict[str, Any],
    *,
    cooldown_path: Path = COOLDOWN_PATH,
    dry_run: bool = False,
    now_ts: float | None = None,
) -> dict[str, Any]:
    now = now_ts if now_ts is not None else time.time()
    cooldowns = _load_cooldowns(cooldown_path)
    candidates = [a for a in (audit.get("alerts") or []) if a.get("known_rule") and a.get("verify_cmd")]
    target = None
    for c in candidates:
        last = cooldowns.get(c["signature"], 0.0)
        if now - last >= COOLDOWN_SECONDS:
            target = c
            break
    if not target:
        return {"ran": False, "reason": "no_eligible_alert_outside_cooldown"}

    if not dry_run and not _gpu1_cere_t4_active():
        return {"ran": False, "reason": "safety_abort_gpu1_not_active", "signature": target["signature"]}

    prompt = (
        f"MiCode Error-Hunter RSI alert: recurring failure signature `{target['signature']}` "
        f"({target['hits']} hits across {target['runs_affected']} runs, {target['run_rate_pct']}% of recent trajectories). "
        f"Sample error: `{target['sample']}`. "
        f"Guidance: {target['hint']} "
        f"Make the minimal, surgical fix with a regression unit test. Never weaken security boundaries, never touch GPU 1 or frozen baselines."
    )
    if dry_run:
        return {"ran": False, "dry_run": True, "signature": target["signature"], "repo": target["repo"], "prompt": prompt}

    repo_path = Path(target["repo"])
    if not _repo_tracked_clean(repo_path):
        return {"ran": False, "reason": "dirty_working_tree", "signature": target["signature"], "repo": target["repo"]}

    # Record cooldown before invoking so a crash cannot spin-loop.
    cooldowns[target["signature"]] = now
    _save_cooldowns(cooldowns, cooldown_path)

    cmd = [
        sys.executable,
        str(MICODE_FIRST_RUNNER),
        "run",
        "--prompt",
        prompt,
        "--repo",
        target["repo"],
        "--verify-cmd",
        target["verify_cmd"],
        "--domain",
        "rsi_error_hunter",
        "--max-attempts",
        "2",
        "--timeout-s",
        "240",
        "--dual-review",
    ]
    outcome: dict[str, Any] = {
        "ran": True,
        "signature": target["signature"],
        "repo": target["repo"],
        "rc": -1,
        "local_resolved": False,
        "review_verdict": "UNKNOWN",
    }
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        outcome["rc"] = res.returncode
        try:
            parsed = json.loads(res.stdout)
            outcome["local_resolved"] = bool(parsed.get("local_resolved"))
            outcome["review_verdict"] = str(parsed.get("review_verdict") or "UNKNOWN")
            outcome["escalation_id"] = parsed.get("escalation_id")
        except Exception:
            outcome["stdout_tail"] = res.stdout[-300:]
    except subprocess.TimeoutExpired:
        outcome["rc"] = 124
        outcome["error"] = "autofix_runner_timeout_300s"

    # Only leave clean committed state when local_resolved AND APPROVE; otherwise revert cleanly
    # (safe because we verified `_repo_tracked_clean(repo_path)` before invoking the runner).
    if outcome["local_resolved"] and outcome["review_verdict"] == "APPROVE":
        staged = _stage_clean_modified(repo_path)
        outcome["staged_files"] = staged
        if staged:
            subprocess.run(
                ["git", "-C", str(repo_path), "commit", "-m", f"rsi(error-hunter): auto-fix {target['signature']}"],
                check=False,
            )
            if repo_path == MICODE_REPO and AUTO_UPGRADE.exists():
                up = subprocess.run(
                    [sys.executable, str(AUTO_UPGRADE), "--apply", "--component", "micode"],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                outcome["deployed_rc"] = up.returncode
    else:
        subprocess.run(["git", "-C", str(repo_path), "checkout", "--", "."], check=False)
        outcome["reverted_unapproved"] = True
    return outcome


class _SelfTest(unittest.TestCase):
    def test_audit_detects_truncation_absolute_path_and_blank_session_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            traj = root / "traj.jsonl"
            rcpt = root / "rcpt.jsonl"
            now = 1_800_000_000.0
            ts_str = dt.datetime.fromtimestamp(now - 60, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows = []
            for _ in range(6):
                rows.append(
                    json.dumps(
                        {
                            "ts_utc": ts_str,
                            "events": [
                                {"kind": "tool_error", "summary": "edit", "output_preview": "tool call truncated"},
                                {
                                    "kind": "tool_error",
                                    "summary": "read",
                                    "output_preview": 'read rejected "/home/u/repo/a.py": path "/home/u/repo/a.py" is absolute; tool paths must be relative',
                                },
                                {"kind": "session_error", "summary": ""},
                            ],
                        }
                    )
                )
            traj.write_text("\n".join(rows) + "\n", encoding="utf-8")
            rcpt.write_text(
                json.dumps({"event": "micode_run", "ts_utc": ts_str, "local_resolved": False, "error_tail": "total time budget 300s exhausted"}) + "\n",
                encoding="utf-8",
            )
            audit = audit_logs(traj, rcpt, window_hours=24.0, now_ts=now)
            self.assertEqual(audit["status"], "ALERT")
            self.assertEqual(audit["tool_call_truncated_runs"], 6)
            self.assertEqual(audit["tool_call_truncated_pct"], 100.0)
            sigs = {s["signature"]: s["hits"] for s in audit["top_signatures"]}
            self.assertEqual(sigs["tool_call_truncated"], 6)
            self.assertEqual(sigs["absolute_path_rejected"], 6)
            self.assertEqual(sigs["blank_session_error"], 6)
            md = render_audit_markdown(audit)
            self.assertIn("tool_call_truncated", md)
            self.assertIn("absolute_path_rejected", md)

            af = attempt_guarded_autofix(audit, cooldown_path=root / "cd.json", dry_run=True, now_ts=now)
            self.assertTrue(af["dry_run"])
            self.assertIn(af["signature"], ("tool_call_truncated", "absolute_path_rejected", "blank_session_error"))


def main() -> int:
    ap = argparse.ArgumentParser(description="MiCode Hidden-Error Auditor & Guarded RSI Self-Healing Loop")
    ap.add_argument("--window-hours", type=float, default=24.0)
    ap.add_argument("--write", action="store_true", help="Write MICODE_ERROR_AUDIT.{json,md}")
    ap.add_argument("--auto-fix", action="store_true", help="Attempt guarded micode-first auto-fix on top recurring alert")
    ap.add_argument("--dry-run", action="store_true", help="Dry-run auto-fix selection without mutating repos")
    ap.add_argument("--no-remote", action="store_true", help="Skip SSH fleet probes (megapc-wsl, evo)")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic unit tests")
    args = ap.parse_args()

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    audit = audit_logs(window_hours=args.window_hours)
    audit["fleet"] = audit_fleet(include_remote=not args.no_remote)
    if (audit["fleet"].get("failed_services_total") or 0) > 0 and audit["status"] == "OK":
        audit["status"] = "WARN"
    if args.auto_fix:
        audit["auto_fix"] = attempt_guarded_autofix(audit, dry_run=args.dry_run)
    if args.write:
        TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
        tmp_j = AUDIT_JSON_PATH.with_suffix(".json.tmp")
        tmp_j.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_j, AUDIT_JSON_PATH)
        tmp_m = AUDIT_MD_PATH.with_suffix(".md.tmp")
        tmp_m.write_text(render_audit_markdown(audit), encoding="utf-8")
        os.replace(tmp_m, AUDIT_MD_PATH)
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
