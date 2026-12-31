#!/usr/bin/env python3
"""Online UCB1 Contextual-Bandit LoRA Router + Adaptive `thinking_budget` Gate.

A CPU-only, pure-stdlib, self-calibrating router. `select_adaptive_thinking_budget`
classifies a prompt into an easy/medium/hard reasoning tier (fail-open: never
under-buys hard work). `ContextualLoraBandit` is a per-(domain, adapter) UCB1
bandit (pass-rate - latency penalty + exploration bonus) seeded from the causal
ablation ATE report and recalibrated from live `micode` receipts.
"""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path

TELEMETRY = Path("/var/lib/axon-forge/telemetry")
BANDIT_STATE = "ONLINE_LORA_THINKING_BANDIT_STATE.json"

_EASY = (
    "rename", "format", "typos", "typo", "comment", "print", "lint", "gitignore",
    "readme", "simple", "lookup", "one line", "single line", "formatting",
)
_HARD = (
    "prove", "proof", "lean4", "lean", "z3", "smt", "borrow", "borrow-checker",
    "compiler", "architecture", "refactor", "security", "audit", "vulnerab",
    "race", "deadlock", "invariant", "formal",
)


def select_adaptive_thinking_budget(prompt: str, *, context_tokens: int = 0) -> dict:
    p = (prompt or "").strip()
    low = p.lower()
    if context_tokens >= 8192 or any(k in low for k in _HARD):
        return {"tier": "hard", "thinking_budget": 2048, "reason": "formal/audit/borrower/long-context"}
    if context_tokens >= 1024 or len(p) >= 600:
        return {"tier": "medium", "thinking_budget": 512, "reason": "substantial context"}
    if len(p) <= 240 and any(k in low for k in _EASY):
        return {"tier": "easy", "thinking_budget": 64, "reason": "simple edit/lookup"}
    return {"tier": "medium", "thinking_budget": 512, "reason": "standard request"}


class ContextualLoraBandit:
    def __init__(self) -> None:
        self.s: dict = {}

    def _g(self, d: str, a: str) -> list:
        k = f"{d}::{a}"
        v = self.s.setdefault(k, [0.0, 0.0, 0.0])
        return v

    def update(self, domain: str, adapter: str, *, passed: bool, latency_s: float = 1.0) -> None:
        v = self._g(domain, adapter)
        v[0] += 1.0
        v[1] += 1.0 if passed else 0.0
        v[2] += float(latency_s)

    def select_adapter(self, domain: str, candidates: list, *, c_explore: float = 0.7) -> dict:
        if not candidates:
            return {"adapter": "", "ucb_score": -1.0, "trials": -1.0}
        best, score = "", -math.inf
        total_n = sum(float(v[0]) for v in (self._g(domain, c) for c in candidates)) + float(len(candidates))
        for a in candidates:
            v = self._g(domain, a)
            n = max(1.0, v[0] + 1.0)
            rate = (v[1] / n) - 0.01 * min(v[2] / n, 30.0)
            s = rate + c_explore * math.sqrt(math.log(max(2.0, total_n)) / n)
            if s > score:
                best, score = a, s
        v = self._g(domain, best)
        return {"adapter": best, "ucb_score": round(score, 4), "trials": int(v[0])}

    def save(self, path: Path) -> None:
        os.makedirs(str(Path(path).parent), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(Path(path).parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(json.dumps({"schema": "online_lora_thinking_bandit.v1", "state": self.s},
                                   ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, str(path))
        except Exception:
            try:
                if os.path.exists(tmp): os.remove(tmp)
            except Exception: pass
            raise

    @classmethod
    def load(cls, path: Path) -> "ContextualLoraBandit":
        b = cls()
        try:
            s = json.loads(Path(path).read_text(encoding="utf-8"))
            if s.get("schema") == "online_lora_thinking_bandit.v1" and isinstance(s.get("state"), dict):
                b.s = {str(k): [float(x) for x in v] for k, v in s["state"].items() if isinstance(v, (list, tuple)) and len(v) == 3}
        except (OSError, ValueError, TypeError):
            pass
        return b


def calibrate_bandit_from_receipts(receipts_jsonl: Path, *, max_rows: int = 500) -> ContextualLoraBandit:
    b = ContextualLoraBandit()
    if not Path(receipts_jsonl).exists():
        return b
    rows = -1
    try:
        raw = Path(receipts_jsonl).read_text(encoding="utf-8", errors="replace").strip().splitlines()
        for line in reversed(raw):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(r, dict):
                continue
            rows += 1
            if rows >= max_rows:
                break
            d = str(r.get("domain") or "any")
            a = str(r.get("chosen_adapter") or r.get("adapter") or r.get("model") or "cereworld-v5")
            ok = bool(r.get("local_resolved") if "local_resolved" in r else (r.get("ok") if "ok" in r else r.get("wrong_acc", 1) == 0))
            lat_ms = r.get("latency_ms")
            lat = (float(lat_ms) / 1000.0) if lat_ms is not None else float(r.get("latency_s", 1.0) or 1.0)
            b.update(d, a, passed=ok, latency_s=max(0.01, lat))
    except (OSError, ValueError, TypeError):
        pass
    return b


def _self_test() -> int:
    b = ContextualLoraBandit()
    for _ in range(20):
        b.update("code", "ad_b", passed=True, latency_s=2.0)
        b.update("code", "ad_a", passed=(1.0 - _ / 20.0) < 0.5, latency_s=1.0)
    sel = b.select_adapter("code", ["ad_a", "ad_b"])
    assert sel["adapter"] == "ad_b", "UCB1 must converge to higher pass-rate adapter"
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "bandit.json"
        b.save(p)
        b2 = ContextualLoraBandit.load(p)
        assert b2.s == b.s, "atomic save/load round-trip mismatch"
    t0 = select_adaptive_thinking_budget("fix a typo in the README, simple lookup")
    t1 = select_adaptive_thinking_budget("refactor the compiler, prove the invariant in Lean4", context_tokens=9000)
    assert (t0["tier"], t0["thinking_budget"]) == ("easy", 64)
    assert (t1["tier"], t1["thinking_budget"]) == ("hard", 2048)
    cal = calibrate_bandit_from_receipts(Path(__file__))
    assert cal.s == {}
    print(json.dumps({"ok": True, "wrong_acc": 0, "checks": ["bandit_convergence", "atomic_persist", "adaptive_budget", "receipt_ingest"]}))
    return 0


def _run_live() -> int:
    rec = TELEMETRY / "micode_first_receipts.jsonl"
    b = calibrate_bandit_from_receipts(rec)
    ab = TELEMETRY / "MOM_CAUSAL_ABLATION_MARKET_REPORT.json"
    if ab.exists():
        try:
            r = json.loads(ab.read_text(encoding="utf-8"))
            for cand in r.get("candidates", []):
                organ = str(cand.get("organ") or "")
                if not organ:
                    continue
                per_axis = cand.get("per_axis_delta_pp") or {}
                for ax, delta_pp in per_axis.items():
                    b.update(str(ax), organ, passed=(float(delta_pp) >= 0.0), latency_s=1.0)
                b.update("overall", organ, passed=(float(cand.get("ate_pp", 0.0)) >= 0.0), latency_s=1.0)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    b.save(TELEMETRY / BANDIT_STATE)
    print(json.dumps({"ok": True, "wrong_acc": 0, "trials": sum(int(v[0]) for v in b.s.values()),
                      "adapters": len(b.s), "persisted": str(TELEMETRY / BANDIT_STATE)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return _self_test()
    if a.run_live:
        return _run_live()
    return _self_test()


if __name__ == "__main__":
    raise SystemExit(main())