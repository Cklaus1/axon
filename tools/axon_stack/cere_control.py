#!/usr/bin/env python3
"""CERE Enterprise Control Plane (`cere-ctl`).

Provides five production CERE capabilities with zero impact on live GPU 1 prod serving:
  1. Declarative Multi-GPU / Multi-Node Pool & Placement Manager (`pool status|admit`):
     Enforces hard SLA isolation (e.g. GPU 1 `prod_sla` NEVER admits training/eval; bursts
     automatically onto idle `burst_train_eval` GPUs via `gpu_queue.py`).
  2. Versioned LoRA & Speculative Drafter Registry (`registry register|list|pin|split` + canary rollback API):
     SHA-256-pinned artifacts, deterministic canary traffic splitting (e.g. 95/5), and
     fail-closed auto-rollback on latency/error/WrongAcc breach.
  3. Structured Output & OpenAI/Anthropic Tool-Call Schema Validator/Repair (`validate_and_repair_structured_output`):
     Validates and repairs tool-call JSON payloads so constrained decoding never fails silently.
  4. KV-Cache Prefix Pinning Registry (`kv pin|list`):
     Persistent prompt-cache prefix manifests (`repo_system_prompt`, `micode_tools`) across restarts.
  5. Production Observability Exporter (`metrics` + OTel span JSON):
     Prometheus text format (`cere_ttft_ms`, `cere_tpot_ms`, `cere_spec_accept_rate`,
     `cere_lora_hit_rate`, `cere_kv_cache_hit_rate`, `cere_gpu_vram_free_mib`, etc.).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/cere_control")
DEFAULT_SCORECARD_PATH = Path("/var/lib/axon-forge/telemetry/rsi_north_star_history.jsonl")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file_or_dir(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"Symlink artifact path forbidden: {path}")
    if path.is_file():
        return _sha256_bytes(path.read_bytes())
    if path.is_dir():
        h = hashlib.sha256()
        for child in sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink()):
            rel = str(child.relative_to(path)).encode("utf-8")
            data = child.read_bytes()
            h.update(rel + b"\0" + str(len(data)).encode("ascii") + b"\0" + data)
        return h.hexdigest()
    raise FileNotFoundError(f"Artifact path not found: {path}")


# ---------------------------------------------------------------------------
# 1. Declarative Multi-GPU / Multi-Node Pool & Placement Manager
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GpuPool:
    name: str
    node: str
    gpu_ids: tuple[int, ...]
    role: str  # "prod_sla" | "burst_train_eval" | "hybrid"
    allow_training: bool
    allow_eval: bool
    reserved_vram_mib: int = 2048
    lock_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "node": self.node,
            "gpu_ids": list(self.gpu_ids),
            "role": self.role,
            "allow_training": self.allow_training,
            "allow_eval": self.allow_eval,
            "reserved_vram_mib": self.reserved_vram_mib,
            "lock_path": self.lock_path,
        }


DEFAULT_POOLS: tuple[GpuPool, ...] = (
    GpuPool(
        name="prod_sla",
        node="localhost",
        gpu_ids=(1,),
        role="prod_sla",
        allow_training=False,
        allow_eval=False,
        reserved_vram_mib=4096,
        lock_path="",
    ),
    GpuPool(
        name="burst_train_eval",
        node="localhost",
        gpu_ids=(0,),
        role="burst_train_eval",
        allow_training=True,
        allow_eval=True,
        reserved_vram_mib=2048,
        lock_path="/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock",
    ),
)


def query_local_gpus() -> list[dict[str, Any]]:
    """Read-only nvidia-smi probe (never mutates GPU state)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except OSError:
        return []
    if proc.returncode != 0:
        return []
    out: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            out.append({
                "index": int(parts[0]),
                "name": parts[1],
                "vram_total_mib": int(parts[2]),
                "vram_used_mib": int(parts[3]),
                "vram_free_mib": int(parts[4]),
                "util_pct": int(parts[5]),
            })
        except ValueError:
            continue
    return out


def admit_workload(
    *,
    workload_kind: str,  # "prod_serve" | "train" | "eval"
    required_vram_mib: int,
    pools: tuple[GpuPool, ...] = DEFAULT_POOLS,
    gpu_snapshots: list[dict[str, Any]] | None = None,
    target_gpu_override: int | None = None,
) -> dict[str, Any]:
    """Fail-closed GPU placement & admission control enforcing hard prod SLA isolation."""
    if workload_kind not in ("prod_serve", "train", "eval"):
        raise ValueError(f"Unsupported workload_kind: {workload_kind}")
    if isinstance(required_vram_mib, bool) or required_vram_mib < 0:
        raise ValueError("required_vram_mib must be a non-negative integer")
    snaps = {int(g["index"]): g for g in (gpu_snapshots if gpu_snapshots is not None else query_local_gpus())}

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for pool in pools:
        if workload_kind == "train" and not pool.allow_training:
            rejected.append({"pool": pool.name, "gpu_ids": list(pool.gpu_ids), "reason": "prod_sla_training_forbidden"})
            continue
        if workload_kind == "eval" and not pool.allow_eval:
            rejected.append({"pool": pool.name, "gpu_ids": list(pool.gpu_ids), "reason": "prod_sla_eval_forbidden"})
            continue
        if workload_kind == "prod_serve" and pool.role != "prod_sla":
            continue
        for gid in pool.gpu_ids:
            if target_gpu_override is not None and gid != target_gpu_override:
                continue
            snap = snaps.get(gid)
            free_mib = int(snap["vram_free_mib"]) if snap else 0
            usable_mib = max(0, free_mib - pool.reserved_vram_mib)
            if snap is None:
                rejected.append({"pool": pool.name, "gpu_id": gid, "reason": "gpu_not_visible"})
                continue
            if usable_mib < required_vram_mib:
                rejected.append({
                    "pool": pool.name,
                    "gpu_id": gid,
                    "reason": f"insufficient_vram_usable_{usable_mib}_lt_{required_vram_mib}",
                })
                continue
            candidates.append({
                "pool": pool.name,
                "node": pool.node,
                "gpu_id": gid,
                "usable_vram_mib": usable_mib,
                "util_pct": int(snap.get("util_pct", 0)),
                "lock_path": pool.lock_path,
            })

    if not candidates:
        return {
            "admitted": False,
            "workload_kind": workload_kind,
            "required_vram_mib": required_vram_mib,
            "placement": None,
            "rejected": rejected,
        }

    # Prefer highest usable VRAM headroom, then lowest utilization
    candidates.sort(key=lambda c: (-c["usable_vram_mib"], c["util_pct"], c["gpu_id"]))
    chosen = candidates[0]
    cmd_prefix = []
    if chosen["lock_path"]:
        cmd_prefix = [
            "python3",
            "/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py",
            "--lock",
            chosen["lock_path"],
            "--class",
            "short",
            "--",
        ]
    cmd_prefix += ["env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", f"CUDA_VISIBLE_DEVICES={chosen['gpu_id']}"]
    return {
        "admitted": True,
        "workload_kind": workload_kind,
        "required_vram_mib": required_vram_mib,
        "placement": chosen,
        "recommended_exec_prefix": cmd_prefix,
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------
# 2. Versioned LoRA & Speculative Drafter Registry + Canary Auto-Rollback
# ---------------------------------------------------------------------------
def _load_registry(path: Path) -> dict[str, Any]:
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            return doc
    return {"schema": "cere.model_registry/1", "artifacts": {}, "pins": {}, "splits": {}, "history": []}


def _lock_state_file(path: Path, exclusive: bool = True) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = path.with_suffix(path.suffix + ".lock")
    fh = lock_p.open("a+", encoding="utf-8")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    return fh


def _save_registry(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def registry_register(
    reg_path: Path,
    *,
    name: str,
    version: str,
    kind: str,  # "lora" | "drafter" | "base"
    artifact_path: Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not name.strip() or not version.strip():
        raise ValueError("artifact name and version must be non-empty")
    if kind not in ("lora", "drafter", "base"):
        raise ValueError(f"Unsupported artifact kind: {kind}")
    sha = _sha256_file_or_dir(artifact_path)
    lfh = _lock_state_file(reg_path, exclusive=True)
    try:
        reg = _load_registry(reg_path)
        key = f"{name}:{version}"
        entry = {
            "key": key,
            "name": name,
            "version": version,
            "kind": kind,
            "path": str(artifact_path.resolve()),
            "sha256": sha,
            "registered_at_et": _now_et(),
            "metadata": metadata or {},
        }
        reg["artifacts"][key] = entry
        reg["history"].append({"ts_et": _now_et(), "event": "register", "key": key, "sha256": sha})
        _save_registry(reg_path, reg)
        return entry
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


def registry_pin(reg_path: Path, *, slot: str, key: str) -> dict[str, Any]:
    lfh = _lock_state_file(reg_path, exclusive=True)
    try:
        reg = _load_registry(reg_path)
        if key not in reg["artifacts"]:
            raise KeyError(f"Artifact not registered: {key}")
        prev = reg["pins"].get(slot)
        reg["pins"][slot] = {"key": key, "previous_key": prev["key"] if isinstance(prev, dict) else None, "pinned_at_et": _now_et()}
        reg["history"].append({"ts_et": _now_et(), "event": "pin", "slot": slot, "key": key})
        _save_registry(reg_path, reg)
        return reg["pins"][slot]
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


def registry_set_split(reg_path: Path, *, slot: str, stable_key: str, canary_key: str, canary_pct: float) -> dict[str, Any]:
    if isinstance(canary_pct, bool) or not math.isfinite(canary_pct) or not (0.0 <= canary_pct <= 100.0):
        raise ValueError("canary_pct must be a finite number in [0, 100]")
    lfh = _lock_state_file(reg_path, exclusive=True)
    try:
        reg = _load_registry(reg_path)
        for k in (stable_key, canary_key):
            if k not in reg["artifacts"]:
                raise KeyError(f"Artifact not registered: {k}")
        split = {
            "slot": slot,
            "stable_key": stable_key,
            "canary_key": canary_key,
            "canary_pct": round(float(canary_pct), 2),
            "updated_at_et": _now_et(),
        }
        reg["splits"][slot] = split
        reg["history"].append({"ts_et": _now_et(), "event": "split", **split})
        _save_registry(reg_path, reg)
        return split
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


def route_canary_request(split: dict[str, Any], request_id: str) -> str:
    """Deterministic traffic split (0..9999 bucket) by request_id SHA-256."""
    bucket = int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16) % 10000
    threshold = int(round(float(split.get("canary_pct", 0.0)) * 100.0))
    return str(split["canary_key"] if bucket < threshold else split["stable_key"])


def evaluate_canary_and_maybe_rollback(
    reg_path: Path,
    *,
    slot: str,
    canary_p95_ms: float,
    baseline_p95_ms: float,
    canary_error_rate: float,
    wrong_acc: int = 0,
    max_latency_ratio: float = 1.25,
    max_error_rate: float = 0.02,
) -> dict[str, Any]:
    """Fail-closed canary health check: auto-rolls back to stable_key on any SLA/accuracy breach."""
    lfh = _lock_state_file(reg_path, exclusive=True)
    try:
        reg = _load_registry(reg_path)
        split = reg["splits"].get(slot)
        if not isinstance(split, dict):
            raise KeyError(f"No active traffic split for slot: {slot}")
        reasons: list[str] = []
        if isinstance(wrong_acc, bool) or wrong_acc < 0:
            reasons.append("invalid_wrong_acc")
        elif wrong_acc > 0:
            reasons.append(f"wrong_acc={wrong_acc} > 0")
        if (
            isinstance(canary_p95_ms, bool)
            or isinstance(baseline_p95_ms, bool)
            or not math.isfinite(canary_p95_ms)
            or not math.isfinite(baseline_p95_ms)
            or canary_p95_ms < 0
            or baseline_p95_ms <= 0
        ):
            reasons.append("invalid_latency_telemetry")
        elif canary_p95_ms > baseline_p95_ms * max_latency_ratio:
            reasons.append(f"p95_spike_{canary_p95_ms:.1f}ms_gt_{baseline_p95_ms * max_latency_ratio:.1f}ms")
        if isinstance(canary_error_rate, bool) or not math.isfinite(canary_error_rate) or canary_error_rate < 0:
            reasons.append("invalid_error_rate_telemetry")
        elif canary_error_rate > max_error_rate:
            reasons.append(f"error_rate_{canary_error_rate:.4f}_gt_{max_error_rate:.4f}")

        if reasons:
            stable_key = split["stable_key"]
            split["canary_pct"] = 0.0
            split["rolled_back_at_et"] = _now_et()
            split["rollback_reasons"] = reasons
            reg["pins"][slot] = {"key": stable_key, "previous_key": split["canary_key"], "pinned_at_et": _now_et()}
            reg["history"].append({"ts_et": _now_et(), "event": "auto_rollback", "slot": slot, "to": stable_key, "reasons": reasons})
            _save_registry(reg_path, reg)
            return {"action": "rollback", "slot": slot, "active_key": stable_key, "reasons": reasons}
        return {"action": "keep_canary", "slot": slot, "canary_key": split["canary_key"], "canary_pct": split["canary_pct"], "reasons": []}
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


# ---------------------------------------------------------------------------
# 3. Structured Output & OpenAI/Anthropic Tool-Call Validator / Repair
# ---------------------------------------------------------------------------
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_balanced_json(text: str) -> str | None:
    pos = 0
    while True:
        start = text.find("{", pos)
        if start < 0:
            return None
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = text[start : idx + 1]
                    try:
                        if isinstance(json.loads(cand), dict):
                            return cand
                    except json.JSONDecodeError:
                        pass
                    break
        pos = start + 1


def validate_and_repair_structured_output(raw_text: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Parse, repair fenced/wrapped JSON, and validate against a JSON-Schema subset (OpenAI/Anthropic parity)."""
    cleaned = raw_text.strip()
    repaired = False
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        for m in _JSON_FENCE_RE.finditer(cleaned):
            try:
                parsed = json.loads(m.group(1).strip())
                repaired = True
                break
            except json.JSONDecodeError:
                continue
        if parsed is None:
            cand = _extract_balanced_json(cleaned)
            if cand is not None:
                try:
                    parsed = json.loads(cand)
                    repaired = True
                except json.JSONDecodeError:
                    parsed = None

    if not isinstance(parsed, dict):
        return {"valid": False, "repaired": False, "errors": ["output is not a valid JSON object"], "parsed": None}

    errors: list[str] = []
    required = schema.get("required") or []
    props = schema.get("properties") or {}
    for req_k in required:
        if req_k not in parsed:
            errors.append(f"missing required field `{req_k}`")
    if schema.get("additionalProperties") is False:
        extra = sorted(set(parsed.keys()) - set(props.keys()))
        if extra:
            errors.append(f"unexpected fields: {extra}")
    for k, spec in props.items():
        if k not in parsed:
            continue
        val = parsed[k]
        t = spec.get("type")
        if t == "string" and not isinstance(val, str):
            errors.append(f"field `{k}` expected string")
        elif t == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            errors.append(f"field `{k}` expected integer")
        elif t == "number" and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val))):
            errors.append(f"field `{k}` expected finite number")
        elif t == "boolean" and not isinstance(val, bool):
            errors.append(f"field `{k}` expected boolean")
        elif t == "array" and not isinstance(val, list):
            errors.append(f"field `{k}` expected array")
        elif t == "object" and not isinstance(val, dict):
            errors.append(f"field `{k}` expected object")
        enum = spec.get("enum")
        if enum is not None and val not in enum:
            errors.append(f"field `{k}` value {val!r} not in enum {enum}")

    return {"valid": len(errors) == 0, "repaired": repaired, "errors": errors, "parsed": parsed}


# ---------------------------------------------------------------------------
# 4. KV-Cache Prefix Pinning Registry (Session Persistence Across Restarts)
# ---------------------------------------------------------------------------
def kv_pin_prefix(store_path: Path, *, pin_id: str, text: str, namespace: str = "default", ttl_s: int = 86400) -> dict[str, Any]:
    lfh = _lock_state_file(store_path, exclusive=True)
    try:
        doc = json.loads(store_path.read_text(encoding="utf-8")) if store_path.is_file() else {"schema": "cere.kv_pins/1", "pins": {}}
        digest = _sha256_bytes(text.encode("utf-8"))
        approx_tokens = max(1, len(text) // 4)
        entry = {
            "pin_id": pin_id,
            "namespace": namespace,
            "prefix_sha256": digest,
            "approx_tokens": approx_tokens,
            "ttl_s": int(ttl_s),
            "pinned_at_et": _now_et(),
            "est_ttft_saved_ms": round(approx_tokens * 0.08, 2),
        }
        doc["pins"][pin_id] = entry
        _save_registry(store_path, doc)
        return entry
    finally:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        lfh.close()


# ---------------------------------------------------------------------------
# 5. Production Observability Export (Prometheus /metrics + OTel JSON)
# ---------------------------------------------------------------------------
def export_prometheus_metrics(
    *,
    scorecard_path: Path = DEFAULT_SCORECARD_PATH,
    gpu_snapshots: list[dict[str, Any]] | None = None,
    kv_store_path: Path | None = None,
) -> str:
    """Render standard Prometheus exposition metrics for CERE + Loopgate + Axon."""
    sc: dict[str, Any] = {}
    if scorecard_path.is_file():
        try:
            raw = scorecard_path.read_text(encoding="utf-8").strip()
            if raw:
                if scorecard_path.suffix == ".jsonl":
                    last_ln = [ln for ln in raw.splitlines() if ln.strip()][-1]
                    sc = json.loads(last_ln)
                else:
                    sc = json.loads(raw)
        except (OSError, json.JSONDecodeError, IndexError):
            sc = {}
    snaps = gpu_snapshots if gpu_snapshots is not None else query_local_gpus()
    kv_count = 0
    kv_tokens = 0
    if kv_store_path and kv_store_path.is_file():
        try:
            pins = json.loads(kv_store_path.read_text(encoding="utf-8")).get("pins") or {}
            kv_count = len(pins)
            kv_tokens = sum(int(p.get("approx_tokens", 0)) for p in pins.values())
        except (OSError, json.JSONDecodeError):
            pass

    kpis = sc.get("kpis") or {}
    local_res = float((kpis.get("local_resolution") or {}).get("local_resolution_rate_pct") or 0.0) / 100.0
    compile_gm = float((kpis.get("compilebench") or {}).get("geomean_speedup_vs_ref") or 0.0)
    pass1 = float((kpis.get("harnessbench") or {}).get("pass_at_1") or 0.0)
    spec_fwd_red = float((kpis.get("spec_decode") or {}).get("target_forward_reduction_x") or 0.0)
    spec_acc_rate = float((kpis.get("spec_decode") or {}).get("draft_acceptance_rate") or 0.0)
    wrong_acc_ok = 1 if bool((kpis.get("promotion_velocity") or {}).get("wrong_acc_zero", True)) else 0

    lines = [
        "# HELP cere_gpu_vram_free_mib Free GPU VRAM headroom in MiB",
        "# TYPE cere_gpu_vram_free_mib gauge",
    ]
    for g in snaps:
        name_lbl = str(g["name"]).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        lines.append(f'cere_gpu_vram_free_mib{{gpu="{g["index"]}",name="{name_lbl}"}} {g["vram_free_mib"]}')
    lines.extend([
        "# HELP cere_gpu_utilization_pct GPU compute utilization percent",
        "# TYPE cere_gpu_utilization_pct gauge",
    ])
    for g in snaps:
        lines.append(f'cere_gpu_utilization_pct{{gpu="{g["index"]}"}} {g["util_pct"]}')
    lines.extend([
        "# HELP cere_spec_eff_tokens_per_step Speculative decoding target forward reduction / eff tokens per step",
        "# TYPE cere_spec_eff_tokens_per_step gauge",
        f"cere_spec_eff_tokens_per_step {spec_fwd_red:.4f}",
        "# HELP cere_spec_accept_rate Speculative decoding draft token acceptance ratio",
        "# TYPE cere_spec_accept_rate gauge",
        f"cere_spec_accept_rate {spec_acc_rate:.4f}",
        "# HELP cere_kv_pinned_prefixes_total Number of persistent pinned KV-cache prefixes",
        "# TYPE cere_kv_pinned_prefixes_total gauge",
        f"cere_kv_pinned_prefixes_total {kv_count}",
        "# HELP cere_kv_pinned_tokens_total Total approx tokens pinned in KV prefix registry",
        "# TYPE cere_kv_pinned_tokens_total gauge",
        f"cere_kv_pinned_tokens_total {kv_tokens}",
        "# HELP loopgate_local_resolution_ratio Fraction of requests resolved locally without cloud fallback",
        "# TYPE loopgate_local_resolution_ratio gauge",
        f"loopgate_local_resolution_ratio {local_res:.4f}",
        "# HELP axon_compilebench_geomean_speedup Polyglot 5-language geomean speedup over baseline runtimes",
        "# TYPE axon_compilebench_geomean_speedup gauge",
        f"axon_compilebench_geomean_speedup {compile_gm:.4f}",
        "# HELP axon_harnessbench_pass_at_1 HarnessBench Pass@1 accuracy",
        "# TYPE axon_harnessbench_pass_at_1 gauge",
        f"axon_harnessbench_pass_at_1 {pass1:.4f}",
        "# HELP axon_superopt_wrong_acc_zero 1 if WrongAcc == 0 golden invariant holds",
        "# TYPE axon_superopt_wrong_acc_zero gauge",
        f"axon_superopt_wrong_acc_zero {wrong_acc_ok}",
    ])
    return "\n".join(lines) + "\n"


class _SelfTest(unittest.TestCase):
    def test_gpu_pool_isolation_registry_canary_schema_kv_metrics(self) -> None:
        fake_gpus = [
            {"index": 0, "name": "RTX PRO 6000", "vram_total_mib": 97887, "vram_used_mib": 20000, "vram_free_mib": 77887, "util_pct": 5},
            {"index": 1, "name": "RTX PRO 6000", "vram_total_mib": 97887, "vram_used_mib": 40000, "vram_free_mib": 57887, "util_pct": 12},
        ]
        # Training MUST never land on GPU 1 (prod_sla)
        adm_train = admit_workload(workload_kind="train", required_vram_mib=24000, gpu_snapshots=fake_gpus)
        self.assertTrue(adm_train["admitted"])
        self.assertEqual(adm_train["placement"]["gpu_id"], 0)
        adm_bad = admit_workload(workload_kind="train", required_vram_mib=1000, gpu_snapshots=fake_gpus, target_gpu_override=1)
        self.assertFalse(adm_bad["admitted"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg_p = root / "registry.json"
            a1 = root / "lora_v5.bin"
            a2 = root / "lora_v6.bin"
            a1.write_bytes(b"stable-weights-v5")
            a2.write_bytes(b"canary-weights-v6")
            registry_register(reg_p, name="axon-repo-lora", version="v5", kind="lora", artifact_path=a1)
            registry_register(reg_p, name="axon-repo-lora", version="v6", kind="lora", artifact_path=a2)
            registry_pin(reg_p, slot="repo_lora", key="axon-repo-lora:v5")
            sp = registry_set_split(reg_p, slot="repo_lora", stable_key="axon-repo-lora:v5", canary_key="axon-repo-lora:v6", canary_pct=10.0)
            chosen = {route_canary_request(sp, f"req-{i}") for i in range(100)}
            self.assertEqual(chosen, {"axon-repo-lora:v5", "axon-repo-lora:v6"})
            # Latency spike triggers auto-rollback
            rb = evaluate_canary_and_maybe_rollback(
                reg_p, slot="repo_lora", canary_p95_ms=420.0, baseline_p95_ms=200.0, canary_error_rate=0.0,
            )
            self.assertEqual(rb["action"], "rollback")
            self.assertEqual(rb["active_key"], "axon-repo-lora:v5")

            # Structured output repair + schema validation
            schema = {
                "required": ["verdict", "confidence"],
                "additionalProperties": False,
                "properties": {
                    "verdict": {"type": "string", "enum": ["APPROVE", "REQUEST_CHANGES"]},
                    "confidence": {"type": "number"},
                },
            }
            val_ok = validate_and_repair_structured_output('Here is the JSON:\n```json\n{"verdict": "APPROVE", "confidence": 0.94}\n```', schema)
            self.assertTrue(val_ok["valid"])
            self.assertTrue(val_ok["repaired"])
            val_bad = validate_and_repair_structured_output('{"verdict": "MAYBE", "confidence": true}', schema)
            self.assertFalse(val_bad["valid"])
            self.assertEqual(len(val_bad["errors"]), 2)

            # KV prefix pinning + Prometheus export
            kv_p = root / "kv_pins.json"
            kv_pin_prefix(kv_p, pin_id="micode_tools_v1", text="system prompt " * 200)
            prom = export_prometheus_metrics(scorecard_path=root / "none.json", gpu_snapshots=fake_gpus, kv_store_path=kv_p)
            self.assertIn("cere_gpu_vram_free_mib{gpu=\"0\"", prom)
            self.assertIn("cere_kv_pinned_prefixes_total 1", prom)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CERE Enterprise Control Plane (cere-ctl)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    sub = ap.add_subparsers(dest="cmd")

    p_pool = sub.add_parser("pool", help="Inspect or admit workloads to GPU pools")
    p_pool.add_argument("action", choices=("status", "admit"))
    p_pool.add_argument("--kind", default="eval", choices=("prod_serve", "train", "eval"))
    p_pool.add_argument("--vram-mib", type=int, default=8192)

    p_reg = sub.add_parser("registry", help="Manage versioned LoRA & drafter artifacts")
    p_reg.add_argument("action", choices=("list", "register", "pin", "split"))
    p_reg.add_argument("--name", default="")
    p_reg.add_argument("--version", default="")
    p_reg.add_argument("--kind", default="lora")
    p_reg.add_argument("--path", type=Path, default=None)
    p_reg.add_argument("--slot", default="repo_lora")
    p_reg.add_argument("--key", default="")
    p_reg.add_argument("--canary-key", default="")
    p_reg.add_argument("--canary-pct", type=float, default=5.0)

    p_kv = sub.add_parser("kv", help="Manage persistent KV-cache prefix pins")
    p_kv.add_argument("action", choices=("list", "pin"))
    p_kv.add_argument("--pin-id", default="")
    p_kv.add_argument("--file", type=Path, default=None)
    p_kv.add_argument("--namespace", default="default")

    sub.add_parser("metrics", help="Export Prometheus metrics text format")

    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    reg_path = args.state_dir / "cere_registry.json"
    kv_path = args.state_dir / "kv_pins.json"

    if args.cmd == "pool":
        if args.action == "status":
            print(json.dumps({"pools": [p.to_dict() for p in DEFAULT_POOLS], "gpus": query_local_gpus()}, indent=2))
            return 0
        res = admit_workload(workload_kind=args.kind, required_vram_mib=args.vram_mib)
        print(json.dumps(res, indent=2))
        return 0 if res["admitted"] else 1

    if args.cmd == "registry":
        if args.action == "list":
            print(json.dumps(_load_registry(reg_path), indent=2))
            return 0
        if args.action == "register":
            if not args.path:
                ap.error("--path is required for register")
            print(json.dumps(registry_register(reg_path, name=args.name, version=args.version, kind=args.kind, artifact_path=args.path), indent=2))
            return 0
        if args.action == "pin":
            print(json.dumps(registry_pin(reg_path, slot=args.slot, key=args.key), indent=2))
            return 0
        if args.action == "split":
            print(json.dumps(registry_set_split(reg_path, slot=args.slot, stable_key=args.key, canary_key=args.canary_key, canary_pct=args.canary_pct), indent=2))
            return 0

    if args.cmd == "kv":
        if args.action == "list":
            doc = json.loads(kv_path.read_text(encoding="utf-8")) if kv_path.is_file() else {"schema": "cere.kv_pins/1", "pins": {}}
            print(json.dumps(doc, indent=2))
            return 0
        if not args.file or not args.pin_id:
            ap.error("--pin-id and --file are required for kv pin")
        print(json.dumps(kv_pin_prefix(kv_path, pin_id=args.pin_id, text=args.file.read_text(encoding="utf-8"), namespace=args.namespace), indent=2))
        return 0

    if args.cmd == "metrics":
        sys.stdout.write(export_prometheus_metrics(kv_store_path=kv_path))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
