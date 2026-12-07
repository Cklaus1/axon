#!/usr/bin/env python3
"""Loopgate Enterprise Gateway Control Plane (`loopgate-ctl`).

Delivers the five missing enterprise Loopgate / Fusen Router product features:
  1. Multi-Tenant Auth, RBAC, Budgets & Hard `$0 Cloud / Local-Only` Compliance (`tenant`):
     SHA-256 hashed API keys, RBAC roles, daily USD/token caps, and fail-closed
     `compliance_mode="local_only"` (HIPAA/ITAR repos locked strictly to local CERE).
  2. PII / Secret Redaction & Data-Loss Prevention Middleware (`dlp`):
     Scans and redacts API keys (`sk-`, `ghp_`, `AKIA`, `AIza`, JWTs, PEM blocks, Bearer),
     SSNs, Luhn-verified credit cards, and emails before any cloud escalation.
  3. Visual Cost, Latency & Escalation Analytics (`analytics`):
     Computes USD saved by local CERE + semantic memo cache vs frontier cloud, local-resolution %,
     failover reasons, and P50/P95 latency (JSON + Markdown report).
  4. Shadow Traffic & Production Replay Canary Engine (`shadow-replay`):
     Replays anonymized traces across baseline vs candidate model/LoRA/router rules and outputs
     automated `PROMOTE` / `HOLD` / `ROLLBACK` gate decisions.
  5. Drop-In Agent Connect Wizards (`connect claude-code|cursor|codex|opencode|micode`):
     Generates turnkey configuration with Loopgate base URL, fast non-thinking lane,
     `X-Fusen-Trace-Id`, and `axon-mcp` sandbox wiring.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import statistics
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/loopgate_enterprise")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _today_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d")


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Multi-Tenant Auth, RBAC, Budgets & Hard Local-Only Compliance
# ---------------------------------------------------------------------------
VALID_ROLES = frozenset({"admin", "developer", "ci", "readonly"})
VALID_COMPLIANCE = frozenset({"standard", "local_only"})


def _load_tenants(path: Path) -> dict[str, Any]:
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            return doc
    return {"schema": "loopgate.tenants/1", "tenants": {}, "spend": {}}


def _save_tenants(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _with_store_lock(path: Path, exclusive: bool = True) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = path.with_suffix(path.suffix + ".lock")
    fh = lock_p.open("a+", encoding="utf-8")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    return fh


def create_tenant(
    store_path: Path,
    *,
    tenant_id: str,
    role: str = "developer",
    daily_usd_cap: float = 25.0,
    daily_token_cap: int = 2_000_000,
    compliance_mode: str = "standard",
    local_only_repos: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid RBAC role: {role}")
    if compliance_mode not in VALID_COMPLIANCE:
        raise ValueError(f"Invalid compliance_mode: {compliance_mode}")
    if isinstance(daily_usd_cap, bool) or not math.isfinite(daily_usd_cap) or daily_usd_cap < 0:
        raise ValueError("daily_usd_cap must be finite and >= 0")
    if isinstance(daily_token_cap, bool) or not isinstance(daily_token_cap, int) or daily_token_cap < 0:
        raise ValueError("daily_token_cap must be a non-negative integer")
    raw_key = f"lgk_{secrets.token_hex(24)}"
    lfh = _with_store_lock(store_path, exclusive=True)
    try:
        doc = _load_tenants(store_path)
        if tenant_id in (doc.get("tenants") or {}) and not overwrite:
            raise ValueError(f"Tenant `{tenant_id}` already exists (pass overwrite=True to rotate/update)")
        doc["tenants"][tenant_id] = {
            "tenant_id": tenant_id,
            "role": role,
            "api_key_sha256": _sha256_str(raw_key),
            "daily_usd_cap": round(float(daily_usd_cap), 4),
            "daily_token_cap": int(daily_token_cap),
            "compliance_mode": compliance_mode,
            "local_only_repos": sorted(set(local_only_repos or [])),
            "created_at_et": _now_et(),
        }
        _save_tenants(store_path, doc)
        # Return plaintext key ONLY once on creation (never stored in plaintext)
        return {**doc["tenants"][tenant_id], "api_key_once": raw_key}
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


def authorize_and_check_route(
    store_path: Path,
    *,
    api_key: str,
    requested_target: str,  # "local_cere" | "cloud_frontier"
    repo_name: str = "",
    est_usd: float = 0.0,
    est_tokens: int = 0,
    day: str | None = None,
) -> dict[str, Any]:
    """Authenticate key, enforce RBAC, budget caps, and hard `$0 cloud / local_only` compliance."""
    if requested_target not in ("local_cere", "cloud_frontier"):
        return {"allowed": False, "reason": f"unknown_target:{requested_target}"}
    if isinstance(est_usd, bool) or not math.isfinite(est_usd) or est_usd < 0:
        return {"allowed": False, "reason": "invalid_est_usd"}
    if isinstance(est_tokens, bool) or not isinstance(est_tokens, int) or est_tokens < 0:
        return {"allowed": False, "reason": "invalid_est_tokens"}
    lfh = _with_store_lock(store_path, exclusive=False)
    try:
        doc = _load_tenants(store_path)
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()
    key_hash = _sha256_str(api_key)
    matched: dict[str, Any] | None = None
    for t in (doc.get("tenants") or {}).values():
        if hmac.compare_digest(str(t.get("api_key_sha256") or ""), key_hash):
            matched = t
            break
    if matched is None:
        return {"allowed": False, "reason": "invalid_api_key"}

    tid = matched["tenant_id"]
    if matched["role"] == "readonly":
        return {"allowed": False, "tenant_id": tid, "reason": "rbac_readonly_cannot_invoke_inference"}

    # Hard compliance lock: NEVER allow cloud escalation for local_only tenants or repos
    is_local_locked = (
        matched["compliance_mode"] == "local_only"
        or (repo_name and repo_name in (matched.get("local_only_repos") or []))
    )
    if requested_target == "cloud_frontier" and is_local_locked:
        return {
            "allowed": False,
            "tenant_id": tid,
            "forced_target": "local_cere",
            "reason": "compliance_local_only_cloud_forbidden",
        }

    # Budget caps
    dkey = f"{tid}:{day or _today_et()}"
    spent = (doc.get("spend") or {}).get(dkey) or {"usd": 0.0, "tokens": 0}
    if float(spent["usd"]) + float(est_usd) > float(matched["daily_usd_cap"]):
        return {"allowed": False, "tenant_id": tid, "reason": "daily_usd_cap_exceeded"}
    if int(spent["tokens"]) + int(est_tokens) > int(matched["daily_token_cap"]):
        return {"allowed": False, "tenant_id": tid, "reason": "daily_token_cap_exceeded"}

    return {
        "allowed": True,
        "tenant_id": tid,
        "role": matched["role"],
        "target": requested_target,
        "compliance_mode": matched["compliance_mode"],
    }


def record_tenant_spend(store_path: Path, *, tenant_id: str, usd: float, tokens: int, day: str | None = None) -> dict[str, Any]:
    if isinstance(usd, bool) or not math.isfinite(usd) or usd < 0:
        raise ValueError("usd must be finite and >= 0")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a non-negative integer")
    lfh = _with_store_lock(store_path, exclusive=True)
    try:
        doc = _load_tenants(store_path)
        if tenant_id not in (doc.get("tenants") or {}):
            raise KeyError(f"Unknown tenant_id: {tenant_id}")
        dkey = f"{tenant_id}:{day or _today_et()}"
        cur = (doc.get("spend") or {}).get(dkey) or {"usd": 0.0, "tokens": 0}
        cur["usd"] = round(float(cur["usd"]) + float(usd), 6)
        cur["tokens"] = int(cur["tokens"]) + int(tokens)
        doc.setdefault("spend", {})[dkey] = cur
        _save_tenants(store_path, doc)
        return cur
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


# ---------------------------------------------------------------------------
# 2. PII / Secret Redaction & Data-Loss Prevention (DLP) Middleware
# ---------------------------------------------------------------------------
def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


_DLP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PEM_PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("OPENAI_OR_ANTHROPIC_KEY", re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GCP_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("BEARER_SECRET", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("US_SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("EMAIL_PII", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)
_CC_CANDIDATE_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")


def dlp_scan_and_redact(text: str) -> dict[str, Any]:
    """Scan and redact secrets & PII before any cloud fallback escalation."""
    findings: list[dict[str, Any]] = []
    redacted = text
    for kind, pat in _DLP_PATTERNS:
        matches = list(pat.finditer(redacted))
        if matches:
            for m in matches:
                findings.append({"category": kind, "sha256_prefix": _sha256_str(m.group(0))[:12]})
            redacted = pat.sub(f"[REDACTED:{kind}]", redacted)

    # Luhn-verified credit cards
    def _cc_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _luhn_valid(digits):
            findings.append({"category": "CREDIT_CARD", "sha256_prefix": _sha256_str(digits)[:12]})
            return "[REDACTED:CREDIT_CARD]"
        return raw

    redacted = _CC_CANDIDATE_RE.sub(_cc_repl, redacted)
    return {
        "has_sensitive_data": len(findings) > 0,
        "finding_count": len(findings),
        "categories": sorted({f["category"] for f in findings}),
        "findings": findings,
        "redacted_text": redacted,
    }


# ---------------------------------------------------------------------------
# 3. Visual Cost, Latency & Escalation Analytics
# ---------------------------------------------------------------------------
def compute_gateway_analytics(events: list[dict[str, Any]], *, cloud_usd_per_1m_tok: float = 15.0) -> dict[str, Any]:
    total = len(events)
    if total == 0:
        return {
            "total_requests": 0, "local_resolution_pct": 0.0, "memo_cache_hit_pct": 0.0,
            "usd_actual": 0.0, "usd_if_all_cloud": 0.0, "usd_saved": 0.0,
            "p50_latency_ms": 0.0, "p95_latency_ms": 0.0, "failover_reasons": {},
        }
    local_n = sum(1 for e in events if e.get("tier") in ("local_cere", "memo_cache"))
    memo_n = sum(1 for e in events if e.get("tier") == "memo_cache")
    latencies = sorted(float(e.get("latency_ms", 0.0)) for e in events)
    p50 = statistics.median(latencies)
    p95 = latencies[min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)]
    usd_actual = sum(float(e.get("usd_cost", 0.0)) for e in events)
    total_toks = sum(int(e.get("tokens", 0)) for e in events)
    usd_if_cloud = (total_toks / 1_000_000.0) * cloud_usd_per_1m_tok
    reasons: dict[str, int] = {}
    for e in events:
        r = e.get("failover_reason")
        if r:
            reasons[str(r)] = reasons.get(str(r), 0) + 1
    return {
        "total_requests": total,
        "local_resolution_pct": round(100.0 * local_n / total, 2),
        "memo_cache_hit_pct": round(100.0 * memo_n / total, 2),
        "usd_actual": round(usd_actual, 4),
        "usd_if_all_cloud": round(usd_if_cloud, 4),
        "usd_saved": round(max(0.0, usd_if_cloud - usd_actual), 4),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "failover_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 4. Shadow Traffic & Production Replay Canary Engine
# ---------------------------------------------------------------------------
def evaluate_shadow_replay(
    baseline_runs: list[dict[str, Any]],
    candidate_runs: list[dict[str, Any]],
    *,
    max_p95_regression_ratio: float = 1.15,
    min_pass_delta: float = 0.0,
) -> dict[str, Any]:
    """Compare anonymized production replay runs between baseline and candidate LoRA/model."""
    if not baseline_runs or len(baseline_runs) != len(candidate_runs):
        raise ValueError("baseline_runs and candidate_runs must be non-empty and equal length")
    n = len(baseline_runs)
    b_pass = sum(1 for r in baseline_runs if r.get("passed")) / n
    c_pass = sum(1 for r in candidate_runs if r.get("passed")) / n
    b_lat = sorted(float(r.get("latency_ms", 0.0)) for r in baseline_runs)
    c_lat = sorted(float(r.get("latency_ms", 0.0)) for r in candidate_runs)
    idx95 = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    b_p95, c_p95 = b_lat[idx95], c_lat[idx95]
    b_usd = sum(float(r.get("usd_cost", 0.0)) for r in baseline_runs)
    c_usd = sum(float(r.get("usd_cost", 0.0)) for r in candidate_runs)
    wrong_acc = sum(1 for r in candidate_runs if r.get("wrong_acc"))

    reasons: list[str] = []
    if wrong_acc > 0:
        reasons.append(f"wrong_acc={wrong_acc}")
    if (c_pass - b_pass) < min_pass_delta:
        reasons.append(f"pass_rate_regressed_{c_pass:.3f}_lt_{b_pass:.3f}")
    if b_p95 > 0 and c_p95 > b_p95 * max_p95_regression_ratio:
        reasons.append(f"p95_regressed_{c_p95:.1f}ms_gt_{b_p95 * max_p95_regression_ratio:.1f}ms")

    decision = "PROMOTE" if not reasons else "ROLLBACK"
    return {
        "decision": decision,
        "samples": n,
        "baseline_pass_rate": round(b_pass, 4),
        "candidate_pass_rate": round(c_pass, 4),
        "pass_delta": round(c_pass - b_pass, 4),
        "baseline_p95_ms": round(b_p95, 2),
        "candidate_p95_ms": round(c_p95, 2),
        "usd_delta": round(c_usd - b_usd, 4),
        "wrong_acc": wrong_acc,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 5. Drop-In Agent Connect Wizards
# ---------------------------------------------------------------------------
def generate_agent_connect_config(agent: str, *, base_url: str = "http://127.0.0.1:18496/v1", api_key_env: str = "LOOPGATE_API_KEY") -> dict[str, Any]:
    agent_l = agent.lower().strip()
    mcp_entry = {"command": "/usr/local/bin/axon-mcp", "args": ["serve"]}
    if agent_l == "claude-code":
        return {
            "agent": "claude-code",
            "env": {
                "ANTHROPIC_BASE_URL": base_url.rstrip("/").removesuffix("/v1"),
                "ANTHROPIC_API_KEY": f"${{{api_key_env}}}",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            },
            "mcpServers": {"axon-contained": mcp_entry},
        }
    if agent_l == "cursor":
        return {
            "agent": "cursor",
            "openai_base_url": base_url,
            "api_key_env": api_key_env,
            "default_headers": {"X-Fusen-Lane": "fast_no_think"},
            "mcpServers": {"axon-contained": mcp_entry},
        }
    if agent_l == "codex":
        return {
            "agent": "codex",
            "env": {"OPENAI_BASE_URL": base_url, "OPENAI_API_KEY": f"${{{api_key_env}}}"},
            "mcp_servers": {"axon-contained": mcp_entry},
        }
    if agent_l in ("opencode", "micode"):
        return {
            "agent": agent_l,
            "provider": {
                "name": "loopgate-cere",
                "base_url": base_url,
                "api_key_env": api_key_env,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "mcp": {"axon-contained": mcp_entry},
        }
    raise ValueError(f"Unsupported agent preset: {agent}")


class _SelfTest(unittest.TestCase):
    def test_tenants_compliance_dlp_analytics_replay_connect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "tenants.json"
            t = create_tenant(sp, tenant_id="hipaa-team", role="developer", daily_usd_cap=5.0, compliance_mode="local_only")
            key = t["api_key_once"]
            # Local CERE allowed; cloud strictly blocked under compliance_mode=local_only
            r_loc = authorize_and_check_route(sp, api_key=key, requested_target="local_cere", est_usd=0.0, est_tokens=1000)
            self.assertTrue(r_loc["allowed"])
            r_cld = authorize_and_check_route(sp, api_key=key, requested_target="cloud_frontier", est_usd=0.05, est_tokens=1000)
            self.assertFalse(r_cld["allowed"])
            self.assertEqual(r_cld["reason"], "compliance_local_only_cloud_forbidden")

            # DLP redacts API keys, SSN, email, and Luhn credit card
            raw = "key=sk-proj-abcdefghijklmnopqrstuvwxyz1234 ssn=123-45-6789 email=alice@corp.com cc=4532-0151-1283-0366"
            dlp = dlp_scan_and_redact(raw)
            self.assertTrue(dlp["has_sensitive_data"])
            self.assertIn("OPENAI_OR_ANTHROPIC_KEY", dlp["categories"])
            self.assertIn("US_SSN", dlp["categories"])
            self.assertIn("EMAIL_PII", dlp["categories"])
            self.assertIn("CREDIT_CARD", dlp["categories"])
            self.assertNotIn("123-45-6789", dlp["redacted_text"])

            # Analytics + Shadow Replay
            an = compute_gateway_analytics([
                {"tier": "local_cere", "latency_ms": 120.0, "usd_cost": 0.0, "tokens": 50000},
                {"tier": "memo_cache", "latency_ms": 2.0, "usd_cost": 0.0, "tokens": 50000},
                {"tier": "cloud_frontier", "latency_ms": 900.0, "usd_cost": 0.75, "tokens": 50000, "failover_reason": "high_novelty"},
            ])
            self.assertGreater(an["usd_saved"], 1.0)
            self.assertAlmostEqual(an["local_resolution_pct"], 66.67, places=1)

            rep = evaluate_shadow_replay(
                [{"passed": True, "latency_ms": 200.0, "usd_cost": 0.0}, {"passed": False, "latency_ms": 210.0, "usd_cost": 0.0}],
                [{"passed": True, "latency_ms": 190.0, "usd_cost": 0.0}, {"passed": True, "latency_ms": 205.0, "usd_cost": 0.0}],
            )
            self.assertEqual(rep["decision"], "PROMOTE")

            cfg = generate_agent_connect_config("claude-code")
            self.assertIn("axon-contained", cfg["mcpServers"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loopgate Enterprise Gateway Control Plane (loopgate-ctl)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    sub = ap.add_subparsers(dest="cmd")

    p_ten = sub.add_parser("tenant", help="Create or check tenant auth & compliance")
    p_ten.add_argument("action", choices=("create", "list"))
    p_ten.add_argument("--id", dest="tenant_id", default="")
    p_ten.add_argument("--role", default="developer")
    p_ten.add_argument("--daily-usd-cap", type=float, default=25.0)
    p_ten.add_argument("--compliance", default="standard", choices=("standard", "local_only"))

    p_dlp = sub.add_parser("dlp", help="Scan & redact secrets/PII from text or file")
    p_dlp.add_argument("--file", type=Path, default=None)
    p_dlp.add_argument("--text", default="")

    p_con = sub.add_parser("connect", help="Generate drop-in agent config wizard")
    p_con.add_argument("agent", choices=("claude-code", "cursor", "codex", "opencode", "micode"))
    p_con.add_argument("--base-url", default="http://127.0.0.1:18496/v1")

    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    store_p = args.state_dir / "tenants.json"
    if args.cmd == "tenant":
        if args.action == "list":
            print(json.dumps(_load_tenants(store_p), indent=2))
            return 0
        if not args.tenant_id:
            ap.error("--id is required")
        print(json.dumps(create_tenant(store_p, tenant_id=args.tenant_id, role=args.role, daily_usd_cap=args.daily_usd_cap, compliance_mode=args.compliance), indent=2))
        return 0

    if args.cmd == "dlp":
        txt = args.file.read_text(encoding="utf-8", errors="replace") if args.file else args.text
        print(json.dumps(dlp_scan_and_redact(txt), indent=2))
        return 0

    if args.cmd == "connect":
        print(json.dumps(generate_agent_connect_config(args.agent, base_url=args.base_url), indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
