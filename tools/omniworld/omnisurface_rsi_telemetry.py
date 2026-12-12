"""OmniSurface RSI Telemetry — LoopGate/micode OS intent feedback harvester.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines.
Zero external dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_rsi_telemetry/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4",
    ":18307", ":18308", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})
VALID_OUTCOMES: frozenset[str] = frozenset({"applied", "cancelled", "undone"})


class TelemetryPolicyError(PermissionError):
    """Raised when a telemetry intent violates fail-closed OS safety policy."""


def _assert_safe_text(text: Any, ctx: str = "input") -> str:
    low = str(text if text is not None else "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise TelemetryPolicyError(f"Denied forbidden GPU-1 token {tok!r} in {ctx}")
    return str(text if text is not None else "")


def _assert_safe_path(p: Any, ctx: str = "path") -> Path:
    pp = Path(str(p))
    if pp.name in FROZEN_BASELINES:
        raise TelemetryPolicyError(f"Denied frozen baseline file {pp.name!r} in {ctx}")
    low = str(p).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise TelemetryPolicyError(f"Denied forbidden GPU-1 token {tok!r} in {ctx}")
    return pp


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[k])


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")
    try:
        path.chmod(0o644)
    except OSError:
        pass


class OmniSurfaceRSITelemetry:
    """Thread-safe CPU/GPU-0 telemetry ledger + SFT/DPO intent harvester."""

    def __init__(
        self,
        telemetry_dir: Path = Path("/var/lib/axon-forge/telemetry"),
        intake_dir: Path = Path("/var/lib/axon-forge/trainloop-intake"),
    ) -> None:
        self.telemetry_dir = _assert_safe_path(telemetry_dir, "telemetry_dir")
        self.intake_dir = _assert_safe_path(intake_dir, "intake_dir")
        self._lock = threading.RLock()
        self._latencies: list[float] = []
        self._errors: list[bool] = []
        self._undo: list[bool] = []
        self._by_cap: dict[str, dict[str, int]] = {}
        self._ttfi: list[float] = []
        self._long_tasks: int = 0
        self._sft_harvested: int = 0
        self._dpo_harvested: int = 0

    @property
    def ledger_path(self) -> Path:
        return self.telemetry_dir / "omnisurface_telemetry.jsonl"

    @property
    def sft_path(self) -> Path:
        return self.intake_dir / "omnisurface_intent_sft.jsonl"

    @property
    def dpo_path(self) -> Path:
        return self.intake_dir / "omnisurface_intent_dpo.jsonl"

    def record_capability_event(
        self,
        node: Any,
        capability: Any,
        action: Any,
        ok: Any,
        latency_ms: Any,
        route: Any = "local",
        code: Any = "OK",
        undo_used: Any = False,
    ) -> dict[str, Any]:
        _assert_safe_text(node, "node")
        cap = _assert_safe_text(capability, "capability")
        act = _assert_safe_text(action, "action")
        _assert_safe_text(route, "route")
        _assert_safe_text(code, "code")
        if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)) or latency_ms < 0:
            raise TelemetryPolicyError(f"latency_ms must be a non-negative number, got {latency_ms!r}")
        rec = {
            "schema": SCHEMA,
            "kind": "capability_event",
            "ts": time.time(),
            "node": node,
            "capability": cap,
            "action": act,
            "ok": bool(ok),
            "latency_ms": float(latency_ms),
            "route": route,
            "code": code,
            "undo_used": bool(undo_used),
        }
        with self._lock:
            self._latencies.append(float(latency_ms))
            self._errors.append(not bool(ok))
            self._undo.append(bool(undo_used))
            bucket = self._by_cap.setdefault(cap, {"n": 0, "ok": 0, "latency_ms": 0.0})
            bucket["n"] += 1
            bucket["ok"] += 1 if ok else 0
            bucket["latency_ms"] += float(latency_ms)
            self._latencies = self._latencies[-5000:]
            self._errors = self._errors[-5000:]
            self._undo = self._undo[-5000:]
            _append_jsonl(self.ledger_path, rec)
        return rec

    def record_browser_beacon(self, payload: dict) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise TelemetryPolicyError(f"browser beacon payload must be a dict, got {type(payload).__name__}")
        _assert_safe_text(payload.get("active_node"), "active_node")
        _assert_safe_text(payload.get("viewport"), "viewport")
        fields = {
            "ttfi_ms": "ttfi_ms",
            "click_to_paint_ms": "click_to_paint_ms",
            "long_task_count": "long_task_count",
            "sse_jitter_ms": "sse_jitter_ms",
            "dom_node_count": "dom_node_count",
            "console_errors": "console_errors",
        }
        clean: dict[str, Any] = {}
        for src, dst in fields.items():
            v = payload.get(src, 0)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                raise TelemetryPolicyError(f"browser beacon {src} must be a non-negative number, got {v!r}")
            clean[dst] = float(v)
        rec = {
            "schema": SCHEMA,
            "kind": "browser_beacon",
            "ts": time.time(),
            "metrics": clean,
            "viewport": _assert_safe_text(payload.get("viewport", ""), "viewport"),
            "active_node": payload.get("active_node", ""),
        }
        with self._lock:
            self._ttfi.append(clean["ttfi_ms"])
            self._long_tasks += int(clean["long_task_count"])
            self._ttfi = self._ttfi[-5000:]
            _append_jsonl(self.ledger_path, rec)
        return rec

    def harvest_intent_feedback(
        self,
        goal: Any,
        target_node: Any,
        compiler_backend: Any,
        compiled_steps: Any,
        outcome: Any,
        corrected_steps: Any = None,
    ) -> dict[str, Any]:
        goal = _assert_safe_text(goal, "goal")
        target_node = _assert_safe_text(target_node, "target_node")
        compiler_backend = _assert_safe_text(compiler_backend, "compiler_backend")
        if not isinstance(compiled_steps, list):
            raise TelemetryPolicyError("compiled_steps must be a list")
        if outcome not in VALID_OUTCOMES:
            raise TelemetryPolicyError(f"outcome must be one of {sorted(VALID_OUTCOMES)}, got {outcome!r}")
        if outcome == "applied":
            sft = {
                "schema": SCHEMA,
                "kind": "intent_sft",
                "ts": time.time(),
                "goal": goal,
                "target_node": target_node,
                "compiler_backend": compiler_backend,
                "steps": compiled_steps,
                "outcome": outcome,
            }
            with self._lock:
                _append_jsonl(self.sft_path, sft)
                self._sft_harvested += 1
            return {"harvested": "sft", "path": str(self.sft_path)}
        dpo = {
            "schema": SCHEMA,
            "kind": "intent_dpo",
            "ts": time.time(),
            "goal": goal,
            "target_node": target_node,
            "compiler_backend": compiler_backend,
            "chosen": list(corrected_steps) if corrected_steps is not None else [],
            "rejected": compiled_steps,
            "outcome": outcome,
        }
        with self._lock:
            _append_jsonl(self.dpo_path, dpo)
            self._dpo_harvested += 1
        return {"harvested": "dpo", "path": str(self.dpo_path)}

    def summary(self, window: int = 200) -> dict[str, Any]:
        with self._lock:
            lat = self._latencies[-window:]
            errs = self._errors[-window:]
            undo = self._undo[-window:]
            ttfi = self._ttfi[-window:]
            n = len(lat)
            ok = sum(1 for e in errs if not e)
            per_cap: dict[str, dict[str, Any]] = {}
            for cap, b in sorted(self._by_cap.items()):
                per_cap[cap] = {
                    "count": b["n"],
                    "success_rate_pct": round(100.0 * b["ok"] / b["n"], 3) if b["n"] else 0.0,
                    "avg_latency_ms": round(b["latency_ms"] / b["n"], 3) if b["n"] else 0.0,
                }
            return {
                "schema": SCHEMA,
                "window": window,
                "events": n,
                "p50_ms": _pct(lat, 50),
                "p95_ms": _pct(lat, 95),
                "p99_ms": _pct(lat, 99),
                "success_rate_pct": round(100.0 * ok / n, 3) if n else 0.0,
                "undo_rate_pct": round(100.0 * sum(undo) / n, 3) if n else 0.0,
                "browser_ttfi_p50_ms": _pct(ttfi, 50),
                "total_long_tasks": self._long_tasks,
                "sft_harvested": self._sft_harvested,
                "dpo_harvested": self._dpo_harvested,
                "per_capability": per_cap,
            }


_singleton: OmniSurfaceRSITelemetry | None = None
_singleton_lock = threading.Lock()


def get_rsi_telemetry() -> OmniSurfaceRSITelemetry:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = OmniSurfaceRSITelemetry()
        return _singleton


def _run_self_test() -> int:
    WrongAcc = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        t = OmniSurfaceRSITelemetry(telemetry_dir=tmp / "tel", intake_dir=tmp / "int")
        # GPU-1 refusal
        for bad in ("cuda:1", "gpu1", "cere-t4", "prod-t4", ":18307", ":18308"):
            try:
                t.record_capability_event(f"node-{bad}", "cap", "act", True, 10.0)
                WrongAcc += 1
            except TelemetryPolicyError:
                pass
        # Frozen baseline refusal
        try:
            OmniSurfaceRSITelemetry(
                telemetry_dir=tmp / "tel", intake_dir=tmp / "trainbench_baseline.json"
            )
            WrongAcc += 1
        except TelemetryPolicyError:
            pass
        # Capability ledger
        t.record_capability_event("n1", "compile", "build", True, 50.0)
        t.record_capability_event("n2", "compile", "build", False, 80.0, undo_used=True)
        t.record_capability_event("n3", "runtime", "execute", True, 30.0)
        # Browser beacon
        t.record_browser_beacon({"ttfi_ms": 100, "click_to_paint_ms": 50, "active_node": "ax1"})
        # SFT harvest
        t.harvest_intent_feedback("goal", "node1", "cpu", ["s1", "s2"], "applied")
        # DPO harvest
        t.harvest_intent_feedback("goal2", "node2", "cpu", ["s1", "s2"], "cancelled", ["s1", "s3"])
        # Summary
        s = t.summary(window=200)
        if s.get("events") != 3: WrongAcc += 1
        if s.get("sft_harvested") != 1: WrongAcc += 1
        if s.get("dpo_harvested") != 1: WrongAcc += 1
        if "p50_ms" not in s or "p95_ms" not in s or "p99_ms" not in s: WrongAcc += 1
        if "browser_ttfi_p50_ms" not in s: WrongAcc += 1
        if s.get("per_capability", {}).get("compile", {}).get("count") != 2: WrongAcc += 1
    result = {"self_test_pass": WrongAcc == 0, "WrongAcc": WrongAcc}
    print(json.dumps(result))
    return 0 if WrongAcc == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OmniSurface RSI Telemetry")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        sys.exit(_run_self_test())
    elif args.summary:
        print(json.dumps(get_rsi_telemetry().summary()))
    else:
        parser.print_help()
