#!/usr/bin/env python3
"""CereWorld Scientific Method, Event Nervous System & Multi-Principal Trust (`brain_science_nervous_trust.py`).

Implements 3 orthogonal brain infrastructure engines (stdlib-only, WrongAcc == 0):
  1. Automated Scientific Method / Causal Experimentation Engine (`evaluate_ab_experiment`)
     — Two-proportion z-test two-sided p-value (`math.erfc`), Cohen's h effect size,
       lift %, and deterministic `promote` / `revert` / `keep_collecting` decision.
  2. Event-Driven External Nervous System (`EventNervousRouter`)
     — Registers event triggers (`ci_failed`, `gpu_thermal`, `arxiv_match`, `pr_opened`, etc.)
       and dispatches webhook payloads with priority and cooldown deduplication.
  3. Multi-Principal Cryptographic Trust & Privacy Boundary (`PrincipalTrustGuard`)
     — HMAC-SHA256 signed capability tokens scoping `principal_id`, `allowed_scopes`,
       `allowed_tools`, and `exp_ts` with constant-time signature verification.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import math
import time
from typing import Any


# ---------------------------------------------------------------------------
# 1. Automated Scientific Method / Causal Experimentation Engine
# ---------------------------------------------------------------------------

def evaluate_ab_experiment(
    ctrl_pass: int,
    ctrl_n: int,
    treat_pass: int,
    treat_n: int,
    alpha: float = 0.05,
    min_n_per_arm: int = 10,
) -> dict[str, Any]:
    """Two-proportion z-test + Cohen's h effect size -> promote / revert / keep_collecting."""
    cn = max(0, int(ctrl_n))
    tn = max(0, int(treat_n))
    cp = max(0, min(cn, int(ctrl_pass)))
    tp = max(0, min(tn, int(treat_pass)))
    if cn == 0 or tn == 0:
        return {"ok": True, "decision": "keep_collecting", "reason": "empty_arm", "p_value": 1.0, "cohens_h": 0.0, "wrong_acc": 0}

    p1 = cp / cn
    p2 = tp / tn
    lift_pct = round((p2 - p1) * 100.0, 2)
    cohens_h = round(2.0 * (math.asin(math.sqrt(p2)) - math.asin(math.sqrt(p1))), 4)

    pooled = (cp + tp) / (cn + tn)
    se = math.sqrt(max(0.0, pooled * (1.0 - pooled) * (1.0 / cn + 1.0 / tn)))
    if se <= 1e-12:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = (p2 - p1) / se
        p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))

    if cn < min_n_per_arm or tn < min_n_per_arm:
        decision = "keep_collecting"
        reason = f"underpowered(n={cn},{tn}<{min_n_per_arm})"
    elif p_val < float(alpha) and p2 > p1:
        decision = "promote"
        reason = "statistically_significant_uplift"
    elif p_val < float(alpha) and p2 < p1:
        decision = "revert"
        reason = "statistically_significant_regression"
    else:
        decision = "keep_collecting"
        reason = "not_yet_significant"

    return {
        "ok": True,
        "ctrl_rate_pct": round(p1 * 100.0, 2),
        "treat_rate_pct": round(p2 * 100.0, 2),
        "lift_pct": lift_pct,
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "cohens_h": cohens_h,
        "alpha": float(alpha),
        "decision": decision,
        "reason": reason,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 2. Event-Driven External Nervous System
# ---------------------------------------------------------------------------

class EventNervousRouter:
    """Instant webhook/event dispatcher with priority routing and cooldown deduplication."""

    def __init__(self) -> None:
        self._rules: dict[str, dict[str, Any]] = {}
        self._last_fired: dict[str, float] = {}
        # Register default nervous-system reflexes
        self.register_rule("ci_failed", action="triage_and_fix_ci", priority=1, cooldown_s=60.0)
        self.register_rule("gpu_thermal", action="throttle_background_workers", priority=0, cooldown_s=30.0)
        self.register_rule("arxiv_match", action="ingest_and_compact_paper", priority=2, cooldown_s=10.0)
        self.register_rule("pr_opened", action="run_dual_code_review", priority=1, cooldown_s=15.0)

    def register_rule(self, event_type: str, action: str, priority: int = 2, cooldown_s: float = 30.0) -> None:
        self._rules[str(event_type).strip().lower()] = {
            "event_type": str(event_type).strip().lower(),
            "action": str(action),
            "priority": int(priority),
            "cooldown_s": float(cooldown_s),
        }

    def dispatch(self, event_type: str, payload: dict[str, Any] | None = None, now_ts: float | None = None) -> dict[str, Any]:
        etype = str(event_type or "").strip().lower()
        rule = self._rules.get(etype)
        if rule is None:
            return {"ok": True, "dispatched": False, "reason": f"unknown_event:{etype}", "wrong_acc": 0}

        now = float(now_ts) if now_ts is not None else time.time()
        dedup_key = f"{etype}:{str((payload or {}).get('source_id') or 'default')}"
        last = self._last_fired.get(dedup_key)
        if last is not None and (now - last) < rule["cooldown_s"]:
            return {
                "ok": True,
                "dispatched": False,
                "deduplicated": True,
                "action": rule["action"],
                "retry_after_s": round(rule["cooldown_s"] - (now - last), 2),
                "wrong_acc": 0,
            }

        self._last_fired[dedup_key] = now
        return {
            "ok": True,
            "dispatched": True,
            "deduplicated": False,
            "event_type": etype,
            "action": rule["action"],
            "priority": rule["priority"],
            "payload_keys": sorted((payload or {}).keys()),
            "wrong_acc": 0,
        }


# ---------------------------------------------------------------------------
# 3. Multi-Principal Cryptographic Trust & Privacy Boundary
# ---------------------------------------------------------------------------

class PrincipalTrustGuard:
    """HMAC-SHA256 signed capability tokens isolating memory scopes and tools per principal."""

    def __init__(self, secret_key: str) -> None:
        if not secret_key or len(secret_key) < 16:
            raise ValueError("secret_key must be at least 16 characters")
        self._key = secret_key.encode("utf-8")

    def _sign(self, payload_b64: str) -> str:
        sig = hmac.new(self._key, payload_b64.encode("ascii"), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")

    def mint_token(
        self,
        principal_id: str,
        allowed_scopes: list[str],
        allowed_tools: list[str],
        ttl_s: float = 3600.0,
        now_ts: float | None = None,
    ) -> str:
        now = float(now_ts) if now_ts is not None else time.time()
        body = {
            "sub": str(principal_id),
            "scopes": sorted(set(str(s) for s in allowed_scopes)),
            "tools": sorted(set(str(t) for t in allowed_tools)),
            "iat": int(now),
            "exp": int(now + max(1.0, float(ttl_s))),
        }
        raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        return f"{b64}.{self._sign(b64)}"

    def verify_token(self, token: str, now_ts: float | None = None) -> dict[str, Any]:
        if not token or "." not in token:
            return {"ok": False, "error": "malformed_token", "wrong_acc": 0}
        b64, sig = token.split(".", 1)
        expected = self._sign(b64)
        if not hmac.compare_digest(sig, expected):
            return {"ok": False, "error": "invalid_signature", "wrong_acc": 0}
        try:
            pad = "=" * ((4 - len(b64) % 4) % 4)
            claims = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
        except Exception:
            return {"ok": False, "error": "corrupt_payload", "wrong_acc": 0}
        now = float(now_ts) if now_ts is not None else time.time()
        if int(claims.get("exp", 0)) < int(now):
            return {"ok": False, "error": "token_expired", "wrong_acc": 0}
        return {"ok": True, "claims": claims, "wrong_acc": 0}

    def authorize(
        self,
        token: str,
        *,
        scope: str | None = None,
        tool: str | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        v = self.verify_token(token, now_ts=now_ts)
        if not v["ok"]:
            return {"allowed": False, "reason": v["error"], "wrong_acc": 0}
        claims = v["claims"]
        scopes = set(claims.get("scopes") or [])
        tools = set(claims.get("tools") or [])
        if scope and scope not in scopes and "*" not in scopes:
            return {"allowed": False, "principal": claims["sub"], "reason": f"scope_denied:{scope}", "wrong_acc": 0}
        if tool and tool not in tools and "*" not in tools:
            return {"allowed": False, "principal": claims["sub"], "reason": f"tool_denied:{tool}", "wrong_acc": 0}
        return {"allowed": True, "principal": claims["sub"], "reason": "ok", "wrong_acc": 0}


def run_self_test() -> dict[str, Any]:
    # 1. Scientific Method A/B test
    r_prom = evaluate_ab_experiment(ctrl_pass=15, ctrl_n=30, treat_pass=26, treat_n=30)
    assert r_prom["decision"] == "promote" and r_prom["p_value"] < 0.05 and r_prom["cohens_h"] > 0.5, r_prom
    r_rev = evaluate_ab_experiment(ctrl_pass=25, ctrl_n=30, treat_pass=12, treat_n=30)
    assert r_rev["decision"] == "revert" and r_rev["p_value"] < 0.05, r_rev
    r_keep = evaluate_ab_experiment(ctrl_pass=4, ctrl_n=5, treat_pass=5, treat_n=5)
    assert r_keep["decision"] == "keep_collecting", r_keep

    # 2. Event Nervous System + cooldown dedup
    nr = EventNervousRouter()
    d1 = nr.dispatch("gpu_thermal", {"source_id": "gpu0", "temp_c": 88}, now_ts=1000.0)
    assert d1["dispatched"] and d1["action"] == "throttle_background_workers", d1
    d2 = nr.dispatch("gpu_thermal", {"source_id": "gpu0", "temp_c": 88}, now_ts=1005.0)
    assert not d2["dispatched"] and d2["deduplicated"], d2
    d3 = nr.dispatch("gpu_thermal", {"source_id": "gpu0", "temp_c": 88}, now_ts=1040.0)
    assert d3["dispatched"], d3

    # 3. PrincipalTrustGuard HMAC token + tamper reject + scope/tool isolation
    tg = PrincipalTrustGuard("super-secret-brain-signing-key-32b")
    tok = tg.mint_token("guest_alice", allowed_scopes=["public", "alice"], allowed_tools=["read_file"], ttl_s=60.0, now_ts=2000.0)
    assert tg.authorize(tok, scope="alice", tool="read_file", now_ts=2010.0)["allowed"] is True
    assert tg.authorize(tok, scope="owner_private", now_ts=2010.0)["allowed"] is False
    assert tg.authorize(tok, tool="service_restart", now_ts=2010.0)["allowed"] is False
    assert tg.authorize(tok, scope="alice", now_ts=2100.0)["allowed"] is False  # expired
    tampered = tok[:-2] + ("AA" if not tok.endswith("AA") else "BB")
    assert tg.authorize(tampered, scope="alice", now_ts=2010.0)["allowed"] is False

    return {
        "ok": True,
        "schema": "axon.brain_science_nervous_trust.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "ab_experiment_promote_revert_underpowered",
            "event_nervous_router_and_cooldown_dedup",
            "hmac_capability_token_tamper_and_scope_isolation",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Scientific Method, Nervous System & Trust Layer")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
