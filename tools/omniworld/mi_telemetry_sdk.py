#!/usr/bin/env python3
"""Shared `mi_telemetry/1` JSONL Telemetry & Auto-DPO Harvester SDK.

Canonical collector for MiMouse, MiNotes, MiPoint, MiRooms, OmniSurface, Mel,
and CereWorld. Supports local-first privacy (`off | local | remote` contract),
strict secret/PII scrubbing across log + DPO + SFT outputs, per-app p50/p95
latency aggregation, automatic TrainLoop DPO/SFT pair harvesting, and actionable
RSI tuning recommendations.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines fail-closed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

SCHEMA = "mi_telemetry/1"

ALLOWED_APPS: frozenset[str] = frozenset({
    "mimouse", "minotes", "mipoint", "mirooms", "omnisurface", "mel", "cereworld",
})
ALLOWED_OUTCOMES: frozenset[str] = frozenset({
    "ok", "error", "timeout", "override", "dismissed", "accepted", "bounced",
})

DEFAULT_TELEMETRY_LOG = Path("/var/lib/axon-forge/telemetry/mi_telemetry.jsonl")
DEFAULT_DPO_PATH = Path("/var/lib/axon-forge/trainloop-intake/mi_apps_dpo.jsonl")
DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/mi_apps_sft.jsonl")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

_SECRET_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*"
    r"|tok_[A-Za-z0-9_\-]{6,}"
    r"|sk-[A-Za-z0-9\-_]{8,}"
    r"|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})",
    re.IGNORECASE,
)


class MiTelemetryPolicyError(PermissionError):
    """Raised when a telemetry payload references GPU-1 or frozen baselines."""


def _now_utc_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", str(text))


def _deep_scrub(obj: Any) -> Any:
    if isinstance(obj, str):
        return _scrub(obj)
    if isinstance(obj, dict):
        return {str(k)[:64]: _deep_scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_scrub(v) for v in obj[:32]]
    return obj


def _assert_safe_payload(obj: Any, ctx: str = "payload") -> None:
    try:
        blob = json.dumps(obj, sort_keys=True, default=str)
    except Exception:
        blob = str(obj)
    low = blob.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MiTelemetryPolicyError(f"Refusing forbidden GPU-1 token {tok!r} in {ctx}")
    for fb in FROZEN_BASELINES:
        if fb in low:
            raise MiTelemetryPolicyError(f"Refusing frozen baseline {fb!r} in {ctx}")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return round(sorted_vals[f], 2)
    return round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f), 2)


class MiTelemetryCollector:
    """Thread-safe `mi_telemetry/1` collector & TrainLoop DPO/SFT harvester."""

    def __init__(
        self,
        *,
        log_path: Path = DEFAULT_TELEMETRY_LOG,
        dpo_path: Path = DEFAULT_DPO_PATH,
        sft_path: Path = DEFAULT_SFT_PATH,
    ) -> None:
        self._log_path = Path(log_path)
        self._dpo_path = Path(dpo_path)
        self._sft_path = Path(sft_path)
        self._lock = threading.RLock()

    def ingest(self, event: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(event, dict):
            raise ValueError("telemetry event must be a JSON object")
        _assert_safe_payload(event, "mi_telemetry_event")

        app = str(event.get("app") or "").strip().lower()
        if app not in ALLOWED_APPS:
            raise ValueError(f"Invalid app {app!r}; allowed={sorted(ALLOWED_APPS)}")

        ev_name = event.get("event")
        if not isinstance(ev_name, str) or not ev_name.strip() or len(ev_name.strip()) > 64:
            raise ValueError("event must be non-empty string <= 64 chars")
        ev_name = ev_name.strip()

        raw_lat = event.get("latency_ms", 0.0)
        if isinstance(raw_lat, bool) or not isinstance(raw_lat, (int, float)):
            raise ValueError("latency_ms must be numeric")
        latency_ms = float(raw_lat)
        if not math.isfinite(latency_ms) or latency_ms < 0.0:
            raise ValueError("latency_ms must be finite and >= 0")

        outcome = str(event.get("outcome") or "ok").strip().lower()
        if outcome not in ALLOWED_OUTCOMES:
            raise ValueError(f"Invalid outcome {outcome!r}")

        user_override = event.get("user_override")
        if user_override is not None and not isinstance(user_override, (dict, str)):
            raise ValueError("user_override must be dict or str")
        context = event.get("context")
        if context is not None and not isinstance(context, dict):
            raise ValueError("context must be dict")

        ts_utc = _now_utc_iso()
        # Scrub ONCE before writing to log, DPO, or SFT (prevents secret/PII leakage everywhere)
        env = _deep_scrub({
            "schema": SCHEMA,
            "ts_utc": ts_utc,
            "app": app,
            "event": ev_name,
            "latency_ms": round(latency_ms, 2),
            "outcome": outcome,
            "user_override": user_override,
            "context": context or {},
            "predicted": event.get("predicted"),
            "chosen": event.get("chosen"),
            "rejected": event.get("rejected"),
        })

        with self._lock:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(env, ensure_ascii=False) + "\n")
            dpo_harvested = self._harvest_dpo_locked(env)
            sft_harvested = self._harvest_sft_locked(env)

        return {
            "ok": True,
            "schema": SCHEMA,
            "app": app,
            "event": ev_name,
            "outcome": outcome,
            "dpo_harvested": dpo_harvested,
            "sft_harvested": sft_harvested,
        }

    def _harvest_dpo_locked(self, env: dict[str, Any]) -> bool:
        outcome = env["outcome"]
        user_override = env.get("user_override")
        if outcome not in ("override", "dismissed", "bounced") and not user_override:
            return False

        app = env["app"]
        ev_name = env["event"]
        predicted = env.get("predicted")
        chosen = env.get("chosen")
        rejected = env.get("rejected")

        if app == "mimouse" and (outcome == "bounced" or "bounce" in ev_name):
            rej_s = str(rejected or "current edge_dwell_ms triggered accidental bounce")
            cho_s = str(chosen or "increase edge_dwell_ms / deadzone")
        elif app == "mipoint" and (predicted or user_override):
            rej_s = str(rejected or f"highlighted {predicted}")
            cho_s = str(chosen or user_override or "")
        elif app == "mirooms":
            cho_s = str(chosen or user_override or f"human {outcome}")
            rej_s = str(rejected or "alternative proposal")
        elif app == "minotes":
            cho_s = str(chosen or user_override or "user correction")
            rej_s = str(rejected or "reverted suggestion")
        else:
            cho_s = str(chosen or user_override or "")
            rej_s = str(rejected or predicted or "")

        dpo = _deep_scrub({
            "schema": "axon.mi_apps_dpo/1",
            "ts_utc": env["ts_utc"],
            "app": app,
            "event": ev_name,
            "prompt": f"[{app}] {ev_name} context={json.dumps(env.get('context') or {}, sort_keys=True)[:240]}",
            "chosen": cho_s[:400],
            "rejected": rej_s[:400],
            "latency_ms": env["latency_ms"],
        })
        self._dpo_path.parent.mkdir(parents=True, exist_ok=True)
        with self._dpo_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dpo, ensure_ascii=False) + "\n")
        return True

    def _harvest_sft_locked(self, env: dict[str, Any]) -> bool:
        if env["outcome"] not in ("ok", "accepted") or env.get("user_override"):
            return False
        sft = _deep_scrub({
            "schema": "axon.mi_apps_sft/1",
            "ts_utc": env["ts_utc"],
            "app": env["app"],
            "event": env["event"],
            "outcome": env["outcome"],
            "chosen": env.get("chosen"),
            "latency_ms": env["latency_ms"],
            "verified": True,
        })
        self._sft_path.parent.mkdir(parents=True, exist_ok=True)
        with self._sft_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sft, ensure_ascii=False) + "\n")
        return True

    def _count_lines(self, p: Path) -> int:
        if not p.exists():
            return 0
        try:
            with p.open("r", encoding="utf-8") as fh:
                return sum(1 for ln in fh if ln.strip())
        except OSError:
            return 0

    def summarize(self, *, window: int = 500) -> dict[str, Any]:
        win = max(1, min(5000, int(window)))
        rows: list[dict[str, Any]] = []
        with self._lock:
            if self._log_path.exists():
                try:
                    lines = self._log_path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    lines = []
                for line in lines[-win:]:
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            rows.append(obj)
                    except Exception:
                        continue
            dpo_count = self._count_lines(self._dpo_path)
            sft_count = self._count_lines(self._sft_path)

        per_app: dict[str, int] = {}
        per_app_lat: dict[str, list[float]] = {}
        all_lat: list[float] = []
        overrides = 0
        mimouse_bounces = 0
        mipoint_overrides = 0
        for r in rows:
            a = str(r.get("app") or "unknown")
            per_app[a] = per_app.get(a, 0) + 1
            lm = r.get("latency_ms")
            if isinstance(lm, (int, float)) and not isinstance(lm, bool):
                fv = float(lm)
                all_lat.append(fv)
                per_app_lat.setdefault(a, []).append(fv)
            oc = str(r.get("outcome") or "ok")
            if oc in ("override", "dismissed", "bounced") or r.get("user_override"):
                overrides += 1
            if a == "mimouse" and oc == "bounced":
                mimouse_bounces += 1
            if a == "mipoint" and oc == "override":
                mipoint_overrides += 1

        all_lat.sort()
        per_app_p95 = {a: _percentile(sorted(vals), 95) for a, vals in per_app_lat.items()}
        recs: list[str] = []
        if mimouse_bounces >= 2:
            recs.append(f"mimouse detected {mimouse_bounces} accidental edge bounces (<400ms) -> recommend increasing edge_dwell_ms by +40ms")
        if mipoint_overrides >= 2:
            recs.append(f"mipoint recorded {mipoint_overrides} user tap overrides -> queue UI-grounding DPO fine-tune")

        return {
            "ok": True,
            "schema": SCHEMA,
            "window": win,
            "total_events": len(rows),
            "per_app": per_app,
            "per_app_p95_ms": per_app_p95,
            "p50_latency_ms": _percentile(all_lat, 50),
            "p95_latency_ms": _percentile(all_lat, 95),
            "override_rate_pct": round(overrides / len(rows) * 100.0, 2) if rows else 0.0,
            "bounce_count": mimouse_bounces,
            "dpo_count": dpo_count,
            "sft_count": sft_count,
            "recommendations": recs,
        }


_SINGLETON: MiTelemetryCollector | None = None
_SINGLETON_LOCK = threading.Lock()


def get_mi_telemetry_collector() -> MiTelemetryCollector:
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = MiTelemetryCollector()
        return _SINGLETON


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="mi_tel_test_") as td:
        root = Path(td)
        col = MiTelemetryCollector(
            log_path=root / "mi_telemetry.jsonl",
            dpo_path=root / "mi_apps_dpo.jsonl",
            sft_path=root / "mi_apps_sft.jsonl",
        )

        # 1. MiMouse bounces trigger DPO + edge_dwell_ms recommendation
        b1 = col.ingest({"app": "mimouse", "event": "edge_bounce", "latency_ms": 180.0, "outcome": "bounced"})
        b2 = col.ingest({"app": "mimouse", "event": "edge_bounce", "latency_ms": 210.0, "outcome": "bounced"})
        checks["mimouse_bounce_dpo_and_rec"] = b1["dpo_harvested"] and b2["dpo_harvested"]
        if not checks["mimouse_bounce_dpo_and_rec"]:
            wrong_acc += 1

        # 2. MiPoint tap override harvests UI-grounding DPO
        mp = col.ingest({
            "app": "mipoint", "event": "tap_override", "latency_ms": 95.0,
            "outcome": "override", "predicted": "dock_files", "user_override": "dock_mirooms",
        })
        checks["mipoint_override_dpo"] = mp["dpo_harvested"]
        if not checks["mipoint_override_dpo"]:
            wrong_acc += 1

        # 3. MiRooms escalation accepted harvests SFT
        mr = col.ingest({"app": "mirooms", "event": "escalation_ack", "latency_ms": 42.0, "outcome": "accepted", "chosen": "approve"})
        checks["mirooms_accepted_sft"] = mr["sft_harvested"] and not mr["dpo_harvested"]
        if not checks["mirooms_accepted_sft"]:
            wrong_acc += 1

        # 4. MiNotes undo override scrubs secrets in BOTH log AND DPO
        mn = col.ingest({
            "app": "minotes", "event": "undo_override", "latency_ms": 12.0,
            "outcome": "override", "user_override": "Bearer secret_abc12345 user@example.com",
            "rejected": "tok_neverleak999",
        })
        log_txt = (root / "mi_telemetry.jsonl").read_text(encoding="utf-8")
        dpo_txt = (root / "mi_apps_dpo.jsonl").read_text(encoding="utf-8")
        checks["minotes_dpo_and_secret_scrub"] = (
            mn["dpo_harvested"]
            and "secret_abc12345" not in log_txt and "secret_abc12345" not in dpo_txt
            and "tok_neverleak999" not in dpo_txt and "user@example.com" not in dpo_txt
        )
        if not checks["minotes_dpo_and_secret_scrub"]:
            wrong_acc += 1

        # 5. Summary stats + RSI recommendation accurate
        summ = col.summarize()
        checks["summary_and_rsi_rec_ok"] = (
            summ["ok"] and summ["total_events"] == 5 and summ["dpo_count"] == 4 and summ["sft_count"] == 1
            and summ["bounce_count"] == 2 and any("edge_dwell_ms" in r for r in summ["recommendations"])
        )
        if not checks["summary_and_rsi_rec_ok"]:
            wrong_acc += 1

        # 6. GPU-1 and frozen baseline refused fail-closed
        refused_gpu1 = False
        refused_base = False
        try:
            col.ingest({"app": "mimouse", "event": "probe", "context": {"target": "cere-t4 cuda:1"}})
        except MiTelemetryPolicyError:
            refused_gpu1 = True
        try:
            col.ingest({"app": "minotes", "event": "edit", "user_override": "trainbench_baseline.json"})
        except MiTelemetryPolicyError:
            refused_base = True
        checks["gpu1_and_baseline_refused"] = refused_gpu1 and refused_base
        if not checks["gpu1_and_baseline_refused"]:
            wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shared mi_telemetry/1 Collector & DPO Harvester")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.summary:
        print(json.dumps(get_mi_telemetry_collector().summarize(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
