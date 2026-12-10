#!/usr/bin/env python3
"""Scheduled GPU 0 Superopt Worker (New Loop #4 + Gap #5 — Lever #6 SM120 Flywheel).

Acquires a bounded Blackwell RTX PRO 6000 SM120 GPU 0 slot ONLY through `ai-cere`'s
priority queue (`gpu_queue.py --lock .../gpu0-dev.lock --class short --short-bound 600`),
cleanly preempting `cere-inkling-dev.service` via `Gpu0CoexistenceGuard` and NEVER
touching live production GPU 1 (`cere-t4.service`, `:18307`).

Core Safety & Correctness Invariants:
  1. HARD BLACKOUT (`03:50–07:05 America/New_York`): refuses ALL execution BEFORE
     calling `gpu_queue.py` or touching any GPU/network resource.
  2. HARD GPU 0 ISOLATION: ONLY `--lock .../gpu0-dev.lock` with `--class short` and
     `--short-bound <= 600` and `CUDA_VISIBLE_DEVICES=0`. Any GPU 1 lock or device ID 1
     raises `GpuSuperoptSafetyError` immediately.
  3. STRICT PROMOTION GATE: requires bit-exact / zero-tolerance numerical equivalence
     (`wrong_acc == 0`, `nan_count == 0`, `inf_count == 0`, `verify.passed == True`)
     AND `>= +0.5%` interleaved ABBA median speedup (`paired_abba_speedup_x >= 1.005`
     AND `speedup_x >= 1.005`, configurable via `--min-speedup-pct`).
  4. APPEND-ONLY DEDUPLICATED TELEMETRY: appends newly verified wins to
     `/var/lib/axon-forge/telemetry/superopt_gpu_wins_dapo.jsonl` (deduplicated by
     `(target, fn_name, candidate_sha256)`, never clobbering existing wins), mirrors
     to `/var/lib/axon-forge/looped_coder_data/superopt_gpu_wins_dapo.jsonl` when
     configured, and appends structured run records to
     `/var/lib/axon-forge/telemetry/gpu_superopt_worker_ledger.jsonl` + ET Markdown
     report `/var/lib/axon-forge/telemetry/GPU_SUPEROPT_WORKER_REPORT.md`.

Stdlib Python 3 for all orchestration, queue loading, gating, `--dry-run`, and
`--self-test` (PyTorch/Triton/libcuda are imported ONLY inside `--inside-gpu-queue`
live GPU 0 execution via `tools/axon_selfbench/gpu0_sm120_abba_bench.py`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata missing
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

HERE = Path(__file__).resolve().parent
TOOLS_DIR = HERE.parent
SELF_BENCH_DIR = TOOLS_DIR / "axon_selfbench"
for _p in (str(HERE), str(SELF_BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA_WORKER_RUN = "axon.gpu_superopt.worker_run/1"
SCHEMA_DAPO_PAIR = "axon.superopt.dapo_pair/1"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_GPU_WINS_DAPO_PATH = DEFAULT_TELEMETRY_DIR / "superopt_gpu_wins_dapo.jsonl"
DEFAULT_MIRROR_GPU_WINS_DAPO_PATH = Path(
    "/var/lib/axon-forge/looped_coder_data/superopt_gpu_wins_dapo.jsonl"
)
DEFAULT_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "gpu_superopt_worker_ledger.jsonl"
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "GPU_SUPEROPT_WORKER_REPORT.md"
DEFAULT_GPU_QUEUE_JSONL = DEFAULT_TELEMETRY_DIR / "gpu_superopt_queue.jsonl"
DEFAULT_HOT_LOOP_TICKETS = DEFAULT_TELEMETRY_DIR / "superopt_hot_loop_tickets.jsonl"
DEFAULT_SUPEROPT_BIN = Path("/home/cklaus/projects/axon/target/release/axon-superopt")
DEFAULT_CUDA_VENV_PYTHON = Path("/home/cklaus/.venvs/weightlab-cuda/bin/python")
DEFAULT_CERE_MATH_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math")
DEFAULT_CAPABILITY_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_capability_ledger.jsonl"
DEFAULT_CERE_MATH_TELEMETRY_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_telemetry.jsonl"
DEFAULT_REPLAY_MODELS_DIR = Path("/home/cklaus/projects/aicoding/cere/ai-cere/executor/models")

KERNEL_GROUP_TO_PRIMITIVE: dict[str, str] = {
    "rmsnorm": "rmsnorm",
    "dot": "dequant_nvfp4",
    "swiglu": "gated_mlp",
    "moe": "moe_route_and_combine",
}

OPTIONAL_CANDIDATE_GATE_KEYS: tuple[str, ...] = (
    "rule_id",
    "rewrite_kind",
    "target_primitive",
    "target_model_type",
    "target_models",
    "preserves_taps",
    "preserves_abi_v5",
    "axiom_class",
    "lean4_axioms",
    "is_non_exact_e3",
    "requires_e2_bitwise",
    "refusal_safety_gate_passed",
    "wrong_acc",
    "buffer_aliases",
    "producer_stream",
    "consumer_stream",
    "has_stream_event_dominance",
    "active_tap_points",
    "abba_delta_pct",
)

DEFAULT_GPU_QUEUE_SCRIPT = Path(
    "/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py"
)
DEFAULT_GPU0_LOCK = Path("/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock")
DEFAULT_SHORT_BOUND_S = 600
MAX_SHORT_BOUND_S = 600
DEFAULT_MIN_SPEEDUP_PCT = 0.5  # >= +0.5% ABBA median speedup (1.005x)
DEFAULT_MAX_CANDIDATES = 4
DEFAULT_ABBA_ROUNDS = 12
DEFAULT_ABBA_ITERS = 60

# Hard blackout window in America/New_York: [03:50, 07:05) ET
BLACKOUT_START_MIN = 3 * 60 + 50  # 03:50 ET
BLACKOUT_END_MIN = 7 * 60 + 5     # 07:05 ET

SUPPORTED_KERNEL_GROUPS = ("rmsnorm", "dot", "swiglu", "moe")
FORBIDDEN_GPU1_LOCK_RE = re.compile(r"(gpu1|-g1\.lock)", re.IGNORECASE)

# Canonical Lever #6 GPU/CUDA/Inkling-DSpark SM120 kernel catalog
BUILTIN_GPU_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "sm120-k0-rmsnorm-triton-ptx",
        "kernel_group": "rmsnorm",
        "cere_kernel_id": "k0",
        "fn_name": "cere_rmsnorm_fused_sm120",
        "kernel_family": "rms_norm",
        "target": "triton_sm120",
        "backend": "triton_sm120+cuda_sm120_ptx",
        "source": "builtin_lever6_sm120",
        "priority": 100.0,
        "tags": ["gpu", "cuda", "triton", "sm120", "inkling-dspark", "rmsnorm"],
    },
    {
        "candidate_id": "sm120-k4-warp-dot-triton-ptx",
        "kernel_group": "dot",
        "cere_kernel_id": "k4",
        "fn_name": "cere_warp_dot_reduce_fused_sm120",
        "kernel_family": "nvfp4_dequant_gemv",
        "target": "triton_sm120",
        "backend": "triton_sm120+cuda_sm120_ptx",
        "source": "builtin_lever6_sm120",
        "priority": 95.0,
        "tags": ["gpu", "cuda", "triton", "sm120", "inkling-dspark", "dot", "gemv"],
    },
    {
        "candidate_id": "sm120-k7-branchless-swiglu-triton-ptx",
        "kernel_group": "swiglu",
        "cere_kernel_id": "k7",
        "fn_name": "cere_branchless_swiglu_fused_sm120",
        "kernel_family": "custom",
        "target": "triton_sm120",
        "backend": "triton_sm120+cuda_sm120_ptx",
        "source": "builtin_lever6_sm120",
        "priority": 90.0,
        "tags": ["gpu", "cuda", "triton", "sm120", "inkling-dspark", "swiglu"],
    },
    {
        "candidate_id": "sm120-k12-moe-router-topk-softmax",
        "kernel_group": "moe",
        "cere_kernel_id": "k12",
        "fn_name": "cere_moe_router_topk_softmax_fused_sm120",
        "kernel_family": "moe_router",
        "target": "triton_sm120",
        "backend": "triton_sm120",
        "source": "builtin_lever6_sm120",
        "priority": 88.0,
        "tags": ["gpu", "triton", "sm120", "inkling-dspark", "moe"],
    },
)

GPU_KEYWORDS = (
    "cuda",
    "triton",
    "sm120",
    "ptx",
    "gpu",
    "dspark",
    "inkling",
    "rmsnorm",
    "swiglu",
    "moe_router",
    "warp_shuffle",
    "nvfp4",
)


class GpuSuperoptSafetyError(RuntimeError):
    """Raised whenever a hard GPU 0 isolation, blackout, or queue safety guard trips."""


# ── Time & Atomic I/O Helpers ────────────────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def parse_now_et(now_et: str | dt.datetime | None = None) -> dt.datetime:
    """Parse an ISO timestamp or datetime into America/New_York aware datetime."""
    if now_et is None:
        return utc_now().astimezone(ET_TZ)
    if isinstance(now_et, dt.datetime):
        if now_et.tzinfo is None:
            return now_et.replace(tzinfo=ET_TZ)
        return now_et.astimezone(ET_TZ)
    raw = str(now_et).strip()
    if not raw:
        return utc_now().astimezone(ET_TZ)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=ET_TZ)
    return parsed.astimezone(ET_TZ)


def format_et(ts: dt.datetime) -> str:
    et = ts.astimezone(ET_TZ)
    tz_label = et.tzname() or "ET"
    return f"{et.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def format_utc_iso(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=False, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ── Hard Blackout Guard (03:50 - 07:05 America/New_York) ─────────────────────


def check_blackout_et(now_et: dt.datetime) -> dict[str, Any]:
    """Enforce hard `[03:50, 07:05)` America/New_York blackout window.

    Boundary contract:
      - `03:49 ET` -> allowed (`in_blackout=False`)
      - `03:50 ET` -> blocked (`in_blackout=True`)
      - `05:30 ET` -> blocked (`in_blackout=True`)
      - `07:04 ET` -> blocked (`in_blackout=True`)
      - `07:05 ET` -> allowed (`in_blackout=False`)
    """
    et = now_et.astimezone(ET_TZ)
    mins = et.hour * 60 + et.minute
    in_window = BLACKOUT_START_MIN <= mins < BLACKOUT_END_MIN
    if in_window:
        clear_dt = et.replace(hour=7, minute=5, second=0, microsecond=0)
        secs_until_clear = max(0, int((clear_dt - et).total_seconds()))
        return {
            "in_blackout": True,
            "window_et": "03:50-07:05 ET",
            "now_et": format_et(et),
            "seconds_until_clear": secs_until_clear,
            "seconds_until_blackout": 0,
            "reason": "Inside hard 03:50-07:05 ET blackout window; refusing GPU 0 queue acquisition.",
        }
    next_start = et.replace(hour=3, minute=50, second=0, microsecond=0)
    if mins >= BLACKOUT_START_MIN:
        next_start += dt.timedelta(days=1)
    secs_until_blackout = max(0, int((next_start - et).total_seconds()))
    return {
        "in_blackout": False,
        "window_et": "03:50-07:05 ET",
        "now_et": format_et(et),
        "seconds_until_clear": 0,
        "seconds_until_blackout": secs_until_blackout,
        "reason": "Outside 03:50-07:05 ET blackout window.",
    }


# ── GPU 0 Queue Command Construction & Validation ────────────────────────────


def validate_gpu0_lock_path(lock_path: Path) -> Path:
    """Reject any GPU 1 lock path and enforce GPU 0 dev lock strictly."""
    name = lock_path.name
    if FORBIDDEN_GPU1_LOCK_RE.search(name) or FORBIDDEN_GPU1_LOCK_RE.search(str(lock_path)):
        raise GpuSuperoptSafetyError(
            f"HARD BLOCK: GPU 1 lock is strictly forbidden ({lock_path}); only gpu0-dev.lock is allowed."
        )
    if "gpu0" not in name.lower():
        raise GpuSuperoptSafetyError(
            f"HARD BLOCK: Expected a gpu0 lock file (e.g. gpu0-dev.lock), got {lock_path}."
        )
    return lock_path


def build_gpu_queue_command(
    *,
    gpu_queue_script: Path = DEFAULT_GPU_QUEUE_SCRIPT,
    gpu0_lock: Path = DEFAULT_GPU0_LOCK,
    short_bound_s: int = DEFAULT_SHORT_BOUND_S,
    worker_script: Path | None = None,
    kernels_csv: str = "all",
    rounds: int = DEFAULT_ABBA_ROUNDS,
    iters_per_round: int = DEFAULT_ABBA_ITERS,
    min_speedup_pct: float = DEFAULT_MIN_SPEEDUP_PCT,
    dapo_out_path: Path = DEFAULT_GPU_WINS_DAPO_PATH,
    mirror_dapo_path: Path | None = DEFAULT_MIRROR_GPU_WINS_DAPO_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    superopt_bin: Path = DEFAULT_SUPEROPT_BIN,
    run_id: str | None = None,
    python_bin: str | None = None,
) -> list[str]:
    """Construct the exact `gpu_queue.py` argv for a bounded GPU 0 short slot.

    Always acquires ONLY GPU 0 (`--lock .../gpu0-dev.lock --class short --short-bound <= 600`)
    and pins `CUDA_VISIBLE_DEVICES=0` in the child environment.
    """
    validate_gpu0_lock_path(gpu0_lock)
    if not isinstance(short_bound_s, int) or isinstance(short_bound_s, bool) or short_bound_s <= 0:
        raise GpuSuperoptSafetyError(f"short_bound_s must be a positive int, got {short_bound_s!r}")
    if short_bound_s > MAX_SHORT_BOUND_S:
        raise GpuSuperoptSafetyError(
            f"short_bound_s={short_bound_s} exceeds gpu_queue.py SHORT_MAX_S={MAX_SHORT_BOUND_S}"
        )

    if python_bin:
        py = python_bin
    elif DEFAULT_CUDA_VENV_PYTHON.is_file():
        py = str(DEFAULT_CUDA_VENV_PYTHON)
    else:
        py = sys.executable or "/usr/bin/python3"
    worker = (worker_script or Path(__file__).resolve()).resolve()

    inner_cmd: list[str] = [
        "env",
        "CUDA_VISIBLE_DEVICES=0",
        py,
        str(worker),
        "--inside-gpu-queue",
        "--kernels",
        kernels_csv,
        "--rounds",
        str(int(rounds)),
        "--iters-per-round",
        str(int(iters_per_round)),
        "--min-speedup-pct",
        str(float(min_speedup_pct)),
        "--dapo-out",
        str(dapo_out_path),
        "--ledger-out",
        str(ledger_path),
        "--report-out",
        str(report_path),
        "--superopt-bin",
        str(superopt_bin),
    ]
    if mirror_dapo_path is not None:
        inner_cmd.extend(["--mirror-dapo", str(mirror_dapo_path)])
    else:
        inner_cmd.append("--no-mirror-dapo")
    if run_id:
        inner_cmd.extend(["--run-id", run_id])

    return [
        py,
        str(gpu_queue_script),
        "--lock",
        str(gpu0_lock),
        "--class",
        "short",
        "--short-bound",
        str(int(short_bound_s)),
        "--",
        *inner_cmd,
    ]


# ── Candidate Queue Loading & Prioritization ─────────────────────────────────


def _infer_kernel_group(raw: dict[str, Any]) -> str | None:
    """Map a candidate ticket or gpu-plan entry to a supported SM120 kernel group."""
    explicit = str(raw.get("kernel_group") or "").strip().lower()
    if explicit in SUPPORTED_KERNEL_GROUPS:
        return explicit

    blob = " ".join(
        str(raw.get(k) or "")
        for k in ("cere_kernel_id", "kernel_name", "fn_name", "family", "kernel_family", "strategy", "tags")
    ).lower()
    if any(tok in blob for tok in ("rmsnorm", "rms_norm", "k0", "k11")):
        return "rmsnorm"
    if any(tok in blob for tok in ("warp_dot", "dot_reduce", "nvfp4", "gemv", "k4", "dspark_dot")):
        return "dot"
    if any(tok in blob for tok in ("swiglu", "silu", "k7")):
        return "swiglu"
    if any(tok in blob for tok in ("moe", "router", "topk", "k12")):
        return "moe"
    return None


def _is_gpu_relevant_ticket(ticket: dict[str, Any]) -> bool:
    """True if a hot-loop ticket targets GPU/CUDA/Triton/SM120/Inkling-DSpark."""
    target = str(ticket.get("target") or "").strip().lower()
    lang = str(ticket.get("source_lang") or ticket.get("lang") or "").strip().lower()
    if target in ("triton_sm120", "cuda_sm120", "cuda", "triton", "gpu", "inkling_dspark"):
        return True
    if lang in ("cuda", "cu", "triton", "ptx"):
        return True
    blob = " ".join(
        str(ticket.get(k) or "")
        for k in ("fn_name", "c_signature", "crate_or_suite", "source_file", "kernel_family", "tags")
    ).lower()
    return any(kw in blob for kw in GPU_KEYWORDS)


def query_lever6_gpu_plan(superopt_bin: Path = DEFAULT_SUPEROPT_BIN) -> dict[str, Any]:
    """Query Lever #6 `axon-superopt gpu-plan` (pure CPU, no GPU access)."""
    plan: dict[str, Any] = {
        "binary_path": str(superopt_bin),
        "binary_available": superopt_bin.is_file(),
        "triton_sm120": None,
        "cuda_sm120": None,
        "errors": [],
    }
    if not superopt_bin.is_file():
        plan["errors"].append(f"binary_not_found:{superopt_bin}")
        return plan
    for target, extra in (("triton_sm120", []), ("cuda_sm120", ["--compile-ptx"])):
        cmd = [str(superopt_bin), "gpu-plan", "--target", target, *extra, "--json"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
            if proc.returncode != 0:
                plan["errors"].append(f"{target}:rc={proc.returncode}:{(proc.stderr or '').strip()[:200]}")
                continue
            plan[target] = json.loads(proc.stdout)
        except Exception as exc:  # noqa: BLE001
            plan["errors"].append(f"{target}:exc={exc}")
    return plan


def load_gpu_candidate_queue(
    *,
    queue_path: Path = DEFAULT_GPU_QUEUE_JSONL,
    hot_loop_tickets_path: Path = DEFAULT_HOT_LOOP_TICKETS,
    superopt_bin: Path = DEFAULT_SUPEROPT_BIN,
    existing_dapo_path: Path = DEFAULT_GPU_WINS_DAPO_PATH,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    kernels_override: str | None = None,
    query_gpu_plan: bool = True,
) -> dict[str, Any]:
    """Load, merge, prioritize, and select top GPU/CUDA/Inkling-DSpark kernel candidates."""
    existing_rows = read_jsonl(existing_dapo_path)
    existing_shas = {
        str(r.get("candidate_sha256") or "").strip().lower()
        for r in existing_rows
        if r.get("candidate_sha256")
    }

    candidates: list[dict[str, Any]] = []
    sources_loaded: dict[str, int] = {
        "explicit_queue": 0,
        "lever6_gpu_plan": 0,
        "hot_loop_gpu_tickets": 0,
        "builtin_sm120_catalog": 0,
    }

    # 1. Explicit queued GPU/CUDA/Inkling-DSpark kernel candidates (`gpu_superopt_queue.jsonl`)
    for idx, row in enumerate(read_jsonl(queue_path)):
        status = str(row.get("status") or "ready").strip().lower()
        if status not in ("", "ready", "pending", "queued", "open"):
            continue
        group = _infer_kernel_group(row)
        if group is None:
            continue
        csha = str(row.get("candidate_sha256") or "").strip().lower()
        entry: dict[str, Any] = {
            "candidate_id": str(row.get("candidate_id") or row.get("ticket_id") or f"queued-{idx}"),
            "kernel_group": group,
            "cere_kernel_id": str(row.get("cere_kernel_id") or ""),
            "fn_name": str(row.get("fn_name") or row.get("kernel_name") or f"queued_{group}"),
            "target": str(row.get("target") or "triton_sm120"),
            "source": "explicit_queue",
            "priority": float(row.get("priority_score") or row.get("priority") or 120.0),
            "candidate_sha256": csha or None,
            "already_exported": bool(csha and csha in existing_shas),
        }
        for _k in OPTIONAL_CANDIDATE_GATE_KEYS:
            if _k in row:
                entry[_k] = row[_k]
        candidates.append(entry)
        sources_loaded["explicit_queue"] += 1

    # 2. Lever #6 `axon-superopt gpu-plan`
    gpu_plan = query_lever6_gpu_plan(superopt_bin) if query_gpu_plan else {"binary_available": False, "errors": []}
    for target in ("triton_sm120", "cuda_sm120"):
        payload = gpu_plan.get(target)
        if not isinstance(payload, dict):
            continue
        for kern in payload.get("kernels") or []:
            if not isinstance(kern, dict):
                continue
            group = _infer_kernel_group(kern)
            if group is None:
                continue
            kern_cands = kern.get("candidates") or []
            top_csha = ""
            if kern_cands and isinstance(kern_cands[0], dict):
                top_csha = str(kern_cands[0].get("candidate_sha256") or "").strip().lower()
            candidates.append(
                {
                    "candidate_id": f"gpu-plan-{target}-{kern.get('kernel_name', group)}",
                    "kernel_group": group,
                    "cere_kernel_id": str(kern.get("cere_kernel_id") or ""),
                    "fn_name": str(kern.get("kernel_name") or f"plan_{group}"),
                    "target": target,
                    "source": "lever6_gpu_plan",
                    "priority": 105.0 if target == "cuda_sm120" else 102.0,
                    "candidate_count": len(kern_cands),
                    "candidate_sha256": top_csha or None,
                    "already_exported": bool(top_csha and top_csha in existing_shas),
                }
            )
            sources_loaded["lever6_gpu_plan"] += 1

    # 3. GPU/CUDA/Inkling-DSpark tickets from `superopt_hot_loop_tickets.jsonl`
    for row in read_jsonl(hot_loop_tickets_path):
        status = str(row.get("status") or "ready").strip().lower()
        if status not in ("", "ready", "pending", "open"):
            continue
        if not _is_gpu_relevant_ticket(row):
            continue
        group = _infer_kernel_group(row)
        if group is None:
            continue
        entry_ticket: dict[str, Any] = {
            "candidate_id": str(row.get("ticket_id") or row.get("dedup_key") or row.get("fn_name")),
            "kernel_group": group,
            "cere_kernel_id": str(row.get("cere_kernel_id") or ""),
            "fn_name": str(row.get("fn_name") or f"ticket_{group}"),
            "target": str(row.get("target") or "cuda_sm120"),
            "source": "hot_loop_gpu_tickets",
            "priority": float(row.get("priority_score") or 98.0),
            "candidate_sha256": None,
            "already_exported": False,
        }
        for _k in OPTIONAL_CANDIDATE_GATE_KEYS:
            if _k in row:
                entry_ticket[_k] = row[_k]
        candidates.append(entry_ticket)
        sources_loaded["hot_loop_gpu_tickets"] += 1

    # 4. Built-in SM120 Lever #6 catalog (always guarantees coverage of k0/k4/k7/k12)
    for item in BUILTIN_GPU_CANDIDATES:
        candidates.append(
            {
                "candidate_id": item["candidate_id"],
                "kernel_group": item["kernel_group"],
                "cere_kernel_id": item["cere_kernel_id"],
                "fn_name": item["fn_name"],
                "target": item["target"],
                "source": item["source"],
                "priority": float(item["priority"]),
                "candidate_sha256": None,
                "already_exported": False,
            }
        )
        sources_loaded["builtin_sm120_catalog"] += 1

    # Optional explicit `--kernels` filter
    allowed_groups: set[str] | None = None
    if kernels_override and kernels_override.strip().lower() != "all":
        parts = [p.strip().lower() for p in kernels_override.split(",") if p.strip()]
        invalid = [p for p in parts if p not in SUPPORTED_KERNEL_GROUPS]
        if invalid:
            raise ValueError(
                f"Unsupported kernel group(s): {invalid}; valid: all, {', '.join(SUPPORTED_KERNEL_GROUPS)}"
            )
        allowed_groups = set(parts)

    if allowed_groups is not None:
        candidates = [c for c in candidates if c["kernel_group"] in allowed_groups]

    # Sort: unexported first, then highest priority, then stable candidate_id
    candidates.sort(key=lambda c: (1 if c.get("already_exported") else 0, -float(c.get("priority") or 0.0), c["candidate_id"]))

    # Select top distinct kernel groups up to max_candidates
    selected: list[dict[str, Any]] = []
    selected_groups: list[str] = []
    seen_groups: set[str] = set()
    limit = max(1, int(max_candidates))
    for cand in candidates:
        grp = cand["kernel_group"]
        if grp in seen_groups:
            continue
        seen_groups.add(grp)
        selected.append(cand)
        selected_groups.append(grp)
        if len(selected_groups) >= limit:
            break

    kernels_csv = ",".join(selected_groups) if selected_groups else "rmsnorm"
    return {
        "sources_loaded": sources_loaded,
        "total_candidates_discovered": len(candidates),
        "existing_dapo_count": len(existing_rows),
        "selected_candidates": selected,
        "selected_groups": selected_groups,
        "kernels_csv": kernels_csv,
        "gpu_plan_summary": {
            "binary_available": bool(gpu_plan.get("binary_available")),
            "triton_kernels": (gpu_plan.get("triton_sm120") or {}).get("kernels_planned", 0),
            "cuda_kernels": (gpu_plan.get("cuda_sm120") or {}).get("kernels_planned", 0),
            "errors": gpu_plan.get("errors") or [],
        },
    }


# ── Strict Verification & Promotion Gate ─────────────────────────────────────


def is_exact_zero_wrong_acc(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        return val == 0
    if isinstance(val, float):
        return val == 0.0
    return False


def evaluate_candidate_gate(
    result: dict[str, Any],
    *,
    min_speedup_pct: float = DEFAULT_MIN_SPEEDUP_PCT,
) -> dict[str, Any]:
    """Gate a single GPU shootout result strictly on WrongAcc == 0 AND >= +min_speedup_pct% ABBA speedup.

    Returns a structured verdict dict:
      - `accepted`: bool
      - `reason`: str
      - `wrong_acc`: int
      - `speedup_x`: float
      - `paired_abba_speedup_x`: float
      - `speedup_pct`: float
      - `min_speedup_ratio`: float
    """
    min_ratio = 1.0 + (float(min_speedup_pct) / 100.0)
    verify = result.get("verify") if isinstance(result.get("verify"), dict) else {}
    abba = result.get("abba") if isinstance(result.get("abba"), dict) else None

    wrong_acc = verify.get("wrong_acc")
    nan_count = int(verify.get("nan_count") or 0)
    inf_count = int(verify.get("inf_count") or 0)
    verify_passed = verify.get("passed") is True

    if not verify_passed or not is_exact_zero_wrong_acc(wrong_acc) or nan_count > 0 or inf_count > 0:
        return {
            "accepted": False,
            "status": "rejected_wrong_acc",
            "reason": (
                f"Failed bit-exact/zero-tolerance gate: passed={verify_passed}, "
                f"wrong_acc={wrong_acc}, nan={nan_count}, inf={inf_count}"
            ),
            "wrong_acc": int(wrong_acc) if isinstance(wrong_acc, (int, float)) and not isinstance(wrong_acc, bool) else -1,
            "speedup_x": 0.0,
            "paired_abba_speedup_x": 0.0,
            "speedup_pct": 0.0,
            "min_speedup_ratio": min_ratio,
        }

    if abba is None:
        return {
            "accepted": False,
            "status": "rejected_missing_abba",
            "reason": "Missing interleaved ABBA timing statistics.",
            "wrong_acc": 0,
            "speedup_x": 0.0,
            "paired_abba_speedup_x": 0.0,
            "speedup_pct": 0.0,
            "min_speedup_ratio": min_ratio,
        }

    speedup_x = float(abba.get("speedup_x") or 0.0)
    paired_x = float(abba.get("paired_abba_speedup_x") or 0.0)
    if not (math.isfinite(speedup_x) and math.isfinite(paired_x)):
        return {
            "accepted": False,
            "status": "rejected_nonfinite_speedup",
            "reason": f"Non-finite ABBA speedup (speedup_x={speedup_x}, paired={paired_x}).",
            "wrong_acc": 0,
            "speedup_x": 0.0,
            "paired_abba_speedup_x": 0.0,
            "speedup_pct": 0.0,
            "min_speedup_ratio": min_ratio,
        }

    effective_x = min(speedup_x, paired_x)
    speedup_pct = (effective_x - 1.0) * 100.0

    if effective_x < min_ratio:
        return {
            "accepted": False,
            "status": "rejected_below_speedup_threshold",
            "reason": (
                f"ABBA median speedup +{speedup_pct:.2f}% ({effective_x:.4f}x) "
                f"< required +{min_speedup_pct:.2f}% ({min_ratio:.4f}x)."
            ),
            "wrong_acc": 0,
            "speedup_x": speedup_x,
            "paired_abba_speedup_x": paired_x,
            "speedup_pct": round(speedup_pct, 4),
            "min_speedup_ratio": min_ratio,
        }

    return {
        "accepted": True,
        "status": "accepted_verified_win",
        "reason": (
            f"Verified WrongAcc==0 AND ABBA median speedup +{speedup_pct:.2f}% "
            f"(speedup={speedup_x:.3f}x, paired_abba={paired_x:.3f}x >= {min_ratio:.4f}x)."
        ),
        "wrong_acc": 0,
        "speedup_x": speedup_x,
        "paired_abba_speedup_x": paired_x,
        "speedup_pct": round(speedup_pct, 4),
        "min_speedup_ratio": min_ratio,
    }


def build_verified_gpu_dapo_record(
    result: dict[str, Any],
    *,
    min_speedup_pct: float = DEFAULT_MIN_SPEEDUP_PCT,
    utc_timestamp: str | None = None,
) -> dict[str, Any] | None:
    """Convert a gated GPU shootout result dict into `axon.superopt.dapo_pair/1`."""
    verdict = evaluate_candidate_gate(result, min_speedup_pct=min_speedup_pct)
    if not verdict["accepted"]:
        return None

    ts = utc_timestamp or format_utc_iso(utc_now())
    baseline_code = str(result.get("baseline_code") or "").strip()
    optimized_code = str(result.get("optimized_code") or "").strip()
    if not baseline_code or not optimized_code:
        return None

    source_lang = str(result.get("source_lang") or "python")
    fence = "cuda" if source_lang == "cuda" else "python"
    target = str(result.get("target") or "triton_sm120")
    fn_name = str(result.get("fn_name") or result.get("kernel_id") or "unknown_gpu_kernel")
    kernel_family = str(result.get("kernel_family") or "custom")
    dtype = str(result.get("dtype") or "bf16")
    shape = result.get("shape") or {}
    shape_desc = str(result.get("shape_desc") or "")
    abba = result["abba"]
    verify = result["verify"]

    c_sig = (
        f"{target}::{fn_name}({kernel_family}, dtype={dtype}, "
        f"shape={shape.get('m', shape.get('b', 0))}x{shape.get('n', shape.get('e', shape.get('h', 0)))}x{shape.get('k', shape.get('h', shape.get('topk', 1)))})"
    )
    prompt = (
        f"Superoptimize the following {target} GPU kernel `{fn_name}` "
        f"({kernel_family}, {shape_desc}) for Blackwell SM120 throughput with strict "
        f"numerical equivalence (WrongAcc == 0, no NaN/Inf):\n\n"
        f"```{fence}\n{baseline_code}\n```"
    )

    return {
        "schema": SCHEMA_DAPO_PAIR,
        "source": "superopt_gpu_worker",
        "bucket": "superopt_verified_speedup",
        "target": target,
        "fn_name": fn_name,
        "c_signature": c_sig,
        "source_lang": source_lang,
        "strategy": str(result.get("strategy") or "sm120_superopt"),
        "input_sha256": sha256_text(baseline_code),
        "candidate_sha256": sha256_text(optimized_code),
        "speedup_ratio": float(abba["speedup_x"]),
        "paired_abba_speedup_ratio": float(abba["paired_abba_speedup_x"]),
        "baseline_median_ns": float(abba["baseline_median_us"]) * 1000.0,
        "candidate_median_ns": float(abba["candidate_median_us"]) * 1000.0,
        "fuzz_cases_passed": int(verify.get("elements_checked") or 0),
        "wrong_acc": 0,
        "wrong_accepted": False,
        "verified": True,
        "timestamp": ts,
        "prompt": prompt,
        "baseline_code": baseline_code,
        "optimized_code": optimized_code,
        "rejected": f"```{fence}\n{baseline_code}\n```",
        "chosen": f"```{fence}\n{optimized_code}\n```",
        "kernel_family": kernel_family,
        "dtype": dtype,
        "cere_kernel_id": str(result.get("cere_kernel_id") or ""),
        "tflops": None,
        "gbps": round(float(abba.get("effective_gbps") or 0.0), 3),
    }


def append_deduped_gpu_wins(
    new_pairs: list[dict[str, Any]],
    dapo_out_path: Path,
    mirror_path: Path | None = None,
) -> dict[str, Any]:
    """Append only new `(target, fn_name, candidate_sha256)` verified wins without clobbering existing rows."""
    existing = read_jsonl(dapo_out_path)
    seen: set[tuple[str, str, str]] = {
        (
            str(r.get("target") or ""),
            str(r.get("fn_name") or ""),
            str(r.get("candidate_sha256") or "").strip().lower(),
        )
        for r in existing
    }

    accepted_new: list[dict[str, Any]] = []
    deduped = 0
    for pair in new_pairs:
        if not is_exact_zero_wrong_acc(pair.get("wrong_acc")) or pair.get("verified") is not True:
            continue
        key = (
            str(pair.get("target") or ""),
            str(pair.get("fn_name") or ""),
            str(pair.get("candidate_sha256") or "").strip().lower(),
        )
        if not key[2] or key in seen:
            deduped += 1
            continue
        seen.add(key)
        accepted_new.append(pair)

    if accepted_new:
        append_jsonl(dapo_out_path, accepted_new)
        if mirror_path is not None:
            mirror_existing = read_jsonl(mirror_path)
            mirror_seen = {
                (
                    str(r.get("target") or ""),
                    str(r.get("fn_name") or ""),
                    str(r.get("candidate_sha256") or "").strip().lower(),
                )
                for r in mirror_existing
            }
            mirror_add = [
                p
                for p in accepted_new
                if (str(p.get("target") or ""), str(p.get("fn_name") or ""), str(p.get("candidate_sha256") or "").strip().lower())
                not in mirror_seen
            ]
            if mirror_add:
                append_jsonl(mirror_path, mirror_add)

    return {
        "existing_before": len(existing),
        "appended_new": len(accepted_new),
        "deduped_existing": deduped,
        "total_after": len(existing) + len(accepted_new),
    }


# ── Markdown Report Renderer (ET Timestamps) ─────────────────────────────────


def render_worker_report_md(run_record: dict[str, Any]) -> str:
    """Render `/var/lib/axon-forge/telemetry/GPU_SUPEROPT_WORKER_REPORT.md` in ET."""
    lines = [
        "# Axon GPU 0 Superopt Worker Report (Loop #4 — Lever #6 SM120)",
        "",
        f"- **Run Time (ET):** `{run_record.get('ts_et', '—')}` (`{run_record.get('ts_utc', '—')}`)",
        f"- **Run ID:** `{run_record.get('run_id', '—')}`",
        f"- **Mode:** `{run_record.get('mode', '—')}`",
        f"- **Status:** `{run_record.get('status', '—')}`",
        f"- **Blackout Guard (`03:50–07:05 ET`):** `in_blackout={(run_record.get('blackout') or {}).get('in_blackout')}`",
        f"- **cere-math Superopt Gate (Pillar #1):** `superopt_gate_ok={run_record.get('superopt_gate_ok')}` "
        f"(`{run_record.get('superopt_gate_ms', 0.0)} ms`, replay_targets=`{run_record.get('replay_targets') or []}`)",
        f"- **GPU 0 Queue Command:** `{' '.join(run_record.get('gpu_queue_cmd') or [])}`",
        f"- **Gate:** `WrongAcc == 0` AND `>= +{run_record.get('min_speedup_pct', DEFAULT_MIN_SPEEDUP_PCT):.2f}%` ABBA median speedup",
        "",
    ]
    evals = run_record.get("evaluations") or []
    if evals:
        lines.extend(
            [
                "## Candidate Gate Results",
                "",
                "| Kernel ID | Target | WrongAcc | Speedup | Paired ABBA | Eff Speedup % | Gate Status |",
                "| --- | --- | :---: | ---: | ---: | ---: | --- |",
            ]
        )
        for ev in evals:
            v = ev.get("gate") or {}
            lines.append(
                f"| `{ev.get('kernel_id', '—')}` | `{ev.get('target', '—')}` | `{v.get('wrong_acc', '—')}` | "
                f"{float(v.get('speedup_x') or 0.0):.3f}x | {float(v.get('paired_abba_speedup_x') or 0.0):.3f}x | "
                f"{float(v.get('speedup_pct') or 0.0):+.2f}% | `{v.get('status', '—')}` |"
            )
        lines.append("")

    dapo_stats = run_record.get("dapo_append") or {}
    if dapo_stats:
        lines.extend(
            [
                "## DAPO Wins Persistence (`superopt_gpu_wins_dapo.jsonl`)",
                "",
                f"- **Appended New Verified Wins:** `{dapo_stats.get('appended_new', 0)}`",
                f"- **Deduplicated (Already Present):** `{dapo_stats.get('deduped_existing', 0)}`",
                f"- **Total Verified GPU Wins:** `{dapo_stats.get('total_after', 0)}`",
                "",
            ]
        )
    return "\n".join(lines)


# ── Worker Execution Paths ───────────────────────────────────────────────────


def run_cere_math_pregate(
    *,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    executor: Callable[[list[str], int], dict[str, Any]] | None = None,
    enabled: bool = True,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Optional fast CPU `cere-math software check-s2a --json` pre-gate before GPU 0 acquisition.

    - Fail-soft if binary is missing (unit-test mock mode or host without cere-math).
    - Fail-closed if binary runs and exits non-zero (e.g. exit 5 GateFailed) or `all_pass == False`.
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
    if executor is None and not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return {
            "ok": True,
            "cere_math_gate_ok": True,
            "cere_math_gate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "skipped_binary_missing",
            "returncode": None,
            "s2a_all_pass": None,
            "bin_path": str(bin_path),
        }

    def _run(argv: list[str], to: int) -> dict[str, Any]:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=to, check=False)
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
            }
        except OSError as exc:
            return {"ok": False, "returncode": 127, "stdout": "", "stderr": str(exc)}
        except subprocess.TimeoutExpired as exc:
            return {"ok": False, "returncode": 124, "stdout": str(exc.stdout or ""), "stderr": f"timeout {to}s"}

    exec_fn = executor or _run
    res = exec_fn([str(bin_path), "software", "check-s2a", "--json"], timeout_s)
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
        except ValueError:
            idx = raw_out.find("{")
            if idx >= 0:
                try:
                    obj = json.loads(raw_out[idx:])
                    if isinstance(obj, dict):
                        parsed = obj
                except ValueError:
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


def _parse_json_stdout(raw: str) -> dict[str, Any] | None:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        idx = s.find("{")
        if idx >= 0:
            try:
                obj = json.loads(s[idx:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                return None
    return None


def _extract_replay_model_ids(replay_verified_models: list[str]) -> list[str]:
    """Extract clean model IDs (e.g. `qwen38-flash-next`, `dice-8b`) from `cere-math` receipt strings."""
    out: list[str] = []
    seen: set[str] = set()
    for item in replay_verified_models:
        tok = str(item or "").strip().split(" ", 1)[0].strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def build_superopt_gate_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Build a CMATH-001 `SuperoptCandidateSpec` JSON payload from a GPU kernel / rewrite ticket."""
    group = str(candidate.get("kernel_group") or "rmsnorm").strip().lower()
    rule_id = str(
        candidate.get("rule_id")
        or candidate.get("candidate_id")
        or candidate.get("fn_name")
        or f"sm120-{group}@1"
    )
    target_primitive = str(
        candidate.get("target_primitive")
        or KERNEL_GROUP_TO_PRIMITIVE.get(group, "rmsnorm")
    )
    target_model_type = str(candidate.get("target_model_type") or "inkling2_loop")

    rewrite_kind = str(candidate.get("rewrite_kind") or "exact_e2").strip().lower()
    is_non_exact_e3 = bool(
        candidate.get("is_non_exact_e3")
        if "is_non_exact_e3" in candidate
        else rewrite_kind in ("non_exact_e3", "e3", "approx_e3")
    )
    requires_e2_bitwise = bool(
        candidate.get("requires_e2_bitwise")
        if "requires_e2_bitwise" in candidate
        else (not is_non_exact_e3)
    )
    preserves_taps = bool(candidate.get("preserves_taps", True))
    preserves_abi_v5 = bool(candidate.get("preserves_abi_v5", True))

    preserved_taps = [
        {
            "point_name": "native.final_mix.out",
            "scale_invariant": "1.0",
            "position_invariant": "post_norm",
        }
    ]
    if "active_tap_points" in candidate and isinstance(candidate["active_tap_points"], list):
        active_tap_points = [str(t) for t in candidate["active_tap_points"]]
    else:
        active_tap_points = ["native.final_mix.out"]
        if not preserves_taps:
            active_tap_points.append("native.layers.6.mlp_mix.out")

    if "lean4_axioms" in candidate and isinstance(candidate["lean4_axioms"], list):
        lean4_axioms = [str(a) for a in candidate["lean4_axioms"]]
    else:
        axiom_class = str(candidate.get("axiom_class") or "sound_standard").strip().lower()
        if axiom_class in ("unsound", "sorry", "admitted", "forbidden"):
            lean4_axioms = ["propext", "sorryAx"]
        else:
            lean4_axioms = ["propext", "Quot.sound"]

    reduction_order = "unordered_e3_only" if (is_non_exact_e3 and not requires_e2_bitwise) else "deterministic_tree"
    fma_mode = "backend_defined_e3" if (is_non_exact_e3 and not requires_e2_bitwise) else "contract_off"
    if rewrite_kind == "nondet_claims_e2":
        reduction_order = "unordered_e3_only"
        fma_mode = "backend_defined_e3"
        requires_e2_bitwise = True

    origin_offset = 0 if preserves_abi_v5 else 1
    backend_version = "abi-v5" if preserves_abi_v5 else "abi-v4-unverified"

    graph_id = f"sha256:{sha256_text(f'{rule_id}:{target_primitive}:{target_model_type}')[:32]}"
    abba_delta = candidate.get("abba_delta_pct")
    abba_delta_val = float(abba_delta) if abba_delta is not None else None

    return {
        "rule_id": rule_id,
        "target_primitive": target_primitive,
        "target_model_type": target_model_type,
        "is_non_exact_e3": is_non_exact_e3,
        "requires_e2_bitwise": requires_e2_bitwise,
        "tensor_op": {
            "id": f"op_{target_primitive}",
            "outputs": ["y"],
            "operands": ["x", "w"],
            "iteration_domains": ["b", "d"],
            "index_maps": [f"y[b,d] = {target_primitive}(x[b,d], w[d])"],
            "scalar_expr": target_primitive,
            "reduce_axes": ["d"],
            "combine": "add",
            "identity": "0.0",
            "is_scatter": False,
            "conflict_policy": None,
            "effects": ["pure"],
            "numeric_contract": {
                "accum_dtype": "f32",
                "fma_mode": fma_mode,
                "reduction_order": reduction_order,
            },
        },
        "buffer_views": [
            {
                "name": "y",
                "buffer_id": "buf0",
                "access": "writable_output",
                "format": {"kind": "dense", "elem_bytes": 4},
                "origin_offset": origin_offset,
                "lease_bytes": 1024,
                "alignment_bytes": 4,
                "shape": [4, 8],
                "strides_bytes": [32, 4],
                "block_scale_buffer": None,
                "tensor_scale_buffer": None,
            }
        ],
        "plan": {
            "plan_id": f"plan_{sha256_text(rule_id)[:12]}",
            "graph_id": graph_id,
            "fallback_plan_id": "plan_ref",
            "slot_selections": {},
            "preserved_tap_points": preserved_taps,
            "guards": {
                "target_hardware": "sm_120a",
                "backend_version": backend_version,
                "required_dtypes": ["bf16"],
                "max_workspace_bytes": 4096,
                "required_alignment_bytes": 16,
            },
            "certificates": [],
        },
        "active_tap_points": active_tap_points,
        "producer_stream": str(candidate.get("producer_stream") or "stream0"),
        "consumer_stream": str(candidate.get("consumer_stream") or "stream0"),
        "has_stream_event_dominance": bool(candidate.get("has_stream_event_dominance", True)),
        "buffer_aliases": bool(candidate.get("buffer_aliases", False)),
        "lean4_axioms": lean4_axioms,
        "refusal_safety_gate_passed": bool(candidate.get("refusal_safety_gate_passed", True)),
        "wrong_acc": int(candidate.get("wrong_acc") or 0),
        "abba_delta_pct": abba_delta_val,
    }


def run_cere_math_superopt_gate(
    candidates: list[dict[str, Any]],
    *,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    capability_ledger_path: Path = DEFAULT_CAPABILITY_LEDGER_PATH,
    replay_models_dir: Path = DEFAULT_REPLAY_MODELS_DIR,
    telemetry_out_path: Path = DEFAULT_CERE_MATH_TELEMETRY_PATH,
    executor: Callable[[list[str], int], dict[str, Any]] | None = None,
    enabled: bool = True,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Pillar #1 fast CPU `cere-math superopt-gate` verification before acquiring GPU 0 ABBA slots.

    - Fail-soft when `cere-math` binary is missing (backwards-compatible on hosts without binary).
    - Fail-closed when `cere-math superopt-gate` exits non-zero or returns `passed == False`.
    """
    t0 = time.perf_counter()
    bin_path = Path(cere_math_bin)
    if not enabled:
        return {
            "ok": True,
            "superopt_gate_ok": True,
            "superopt_gate_ms": 0.0,
            "status": "skipped_disabled",
            "returncode": None,
            "replay_targets": [],
            "replay_eligible_families": [],
            "capability_ledger_entry": None,
            "rejection_reasons": [],
            "receipts": [],
            "bin_path": str(bin_path),
            "ledger_path": str(capability_ledger_path),
        }
    if executor is None and not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return {
            "ok": True,
            "superopt_gate_ok": True,
            "superopt_gate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "skipped_binary_missing",
            "returncode": None,
            "replay_targets": [],
            "replay_eligible_families": [],
            "capability_ledger_entry": None,
            "rejection_reasons": [],
            "receipts": [],
            "bin_path": str(bin_path),
            "ledger_path": str(capability_ledger_path),
        }

    def _run(argv: list[str], to: int) -> dict[str, Any]:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=to, check=False)
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
            }
        except OSError as exc:
            return {"ok": False, "returncode": 127, "stdout": "", "stderr": str(exc)}
        except subprocess.TimeoutExpired as exc:
            return {"ok": False, "returncode": 124, "stdout": str(exc.stdout or ""), "stderr": f"timeout {to}s"}

    exec_fn = executor or _run
    to_check = list(candidates) if candidates else [dict(BUILTIN_GPU_CANDIDATES[0])]
    receipts: list[dict[str, Any]] = []
    all_replay_targets: list[str] = []
    seen_targets: set[str] = set()
    all_families: list[str] = []
    seen_families: set[str] = set()
    rejection_reasons: list[str] = []
    last_rc = 0
    last_stderr = ""
    all_passed = True
    primary_ledger_entry: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="cere_math_superopt_gate_") as td:
        td_path = Path(td)
        for idx, cand in enumerate(to_check):
            spec = build_superopt_gate_candidate(cand)
            spec_path = td_path / f"candidate_{idx}.json"
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

            argv = [
                str(bin_path),
                "superopt-gate",
                "--candidate",
                str(spec_path),
                "--ledger",
                str(capability_ledger_path),
                "--replay-models-dir",
                str(replay_models_dir),
                "--json",
                "--telemetry-out",
                str(telemetry_out_path),
            ]
            res = exec_fn(argv, timeout_s)
            rc = int(res.get("returncode") if res.get("returncode") is not None else res.get("rc", -1))
            last_rc = rc
            last_stderr = str(res.get("stderr") or "")[-300:]

            if rc == 127 and not bin_path.is_file():
                return {
                    "ok": True,
                    "superopt_gate_ok": True,
                    "superopt_gate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": "skipped_binary_missing",
                    "returncode": rc,
                    "replay_targets": [],
                    "replay_eligible_families": [],
                    "capability_ledger_entry": None,
                    "rejection_reasons": [],
                    "receipts": [],
                    "bin_path": str(bin_path),
                    "ledger_path": str(capability_ledger_path),
                }

            parsed = _parse_json_stdout(str(res.get("stdout") or ""))
            cand_passed = rc == 0 and bool(res.get("ok")) and (
                bool(parsed.get("passed")) if parsed is not None else False
            )
            if parsed is not None:
                receipts.append(parsed)
                for mid in _extract_replay_model_ids(list(parsed.get("replay_verified_models") or [])):
                    if mid not in seen_targets:
                        seen_targets.add(mid)
                        all_replay_targets.append(mid)
                for fam in parsed.get("replay_eligible_families") or []:
                    f_str = str(fam)
                    if f_str and f_str not in seen_families:
                        seen_families.add(f_str)
                        all_families.append(f_str)
                if cand_passed and primary_ledger_entry is None:
                    primary_ledger_entry = {
                        "rule_id": parsed.get("rule_id"),
                        "asset_id": parsed.get("asset_id"),
                        "ledger_global_root": parsed.get("ledger_global_root"),
                        "ledger_generation": parsed.get("ledger_generation"),
                        "plan_decision": parsed.get("plan_decision"),
                        "e2_eligible": parsed.get("e2_eligible"),
                        "replay_eligible_families": parsed.get("replay_eligible_families") or [],
                        "replay_verified_models": parsed.get("replay_verified_models") or [],
                        "ledger_path": str(capability_ledger_path),
                    }
                if not cand_passed:
                    reasons = parsed.get("rejection_reasons") or []
                    if reasons:
                        rejection_reasons.extend(f"{spec['rule_id']}: {r}" for r in reasons)
                    else:
                        rejection_reasons.append(f"{spec['rule_id']}: superopt-gate rc={rc}")
            else:
                if not cand_passed:
                    rejection_reasons.append(
                        f"{spec['rule_id']}: superopt-gate rc={rc} stderr={last_stderr}"
                    )

            if not cand_passed:
                all_passed = False

    gate_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": all_passed,
        "superopt_gate_ok": all_passed,
        "superopt_gate_ms": gate_ms,
        "status": "pass" if all_passed else ("rejected_exit_5" if last_rc == 5 else "rejected"),
        "returncode": last_rc,
        "replay_targets": all_replay_targets,
        "replay_eligible_families": all_families,
        "capability_ledger_entry": primary_ledger_entry if all_passed else None,
        "rejection_reasons": rejection_reasons,
        "receipts": receipts,
        "bin_path": str(bin_path),
        "ledger_path": str(capability_ledger_path),
        "stderr_tail": last_stderr,
    }


def _run_inside_gpu_queue(
    *,
    run_id: str,
    now_et: dt.datetime,
    kernels_csv: str,
    rounds: int,
    iters_per_round: int,
    min_speedup_pct: float,
    dapo_out_path: Path,
    mirror_dapo_path: Path | None,
    ledger_path: Path,
    report_path: Path,
    superopt_bin: Path,
    pregate: dict[str, Any] | None = None,
    superopt_gate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute live GPU 0 ABBA shootout INSIDE an acquired `gpu_queue.py` GPU 0 slot."""
    blackout = check_blackout_et(now_et)
    if blackout["in_blackout"]:
        rec = {
            "schema": SCHEMA_WORKER_RUN,
            "run_id": run_id,
            "ts_utc": format_utc_iso(now_et),
            "ts_et": format_et(now_et),
            "mode": "live-gpu0-inside-queue",
            "status": "deferred_blackout_et",
            "blackout": blackout,
            "min_speedup_pct": min_speedup_pct,
            "evaluations": [],
            "dapo_append": {"appended_new": 0, "deduped_existing": 0},
        }
        append_jsonl(ledger_path, [rec])
        _atomic_write_text(report_path, render_worker_report_md(rec))
        return rec

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or cvd.strip() != "0":
        raise GpuSuperoptSafetyError(
            f"HARD BLOCK: --inside-gpu-queue requires CUDA_VISIBLE_DEVICES=0 (got {cvd!r}); GPU 1 is forbidden!"
        )

    import gpu0_sm120_abba_bench as sm120_bench  # noqa: PLC0415

    # Run live on GPU 0 ONLY (Gpu0CoexistenceGuard cleanly preempts/restores cere-inkling-dev.service)
    payload = sm120_bench.run_benchmark(
        live_gpu0=True,
        dry_run=False,
        kernels_arg=kernels_csv,
        rounds=rounds,
        iters_per_round=iters_per_round,
        out_dir=dapo_out_path.parent,
        mirror_dapo_path=None,
        superopt_bin=superopt_bin,
        write_outputs=False,
    )

    utc_ts = format_utc_iso(now_et)
    evaluations: list[dict[str, Any]] = []
    verified_pairs: list[dict[str, Any]] = []
    wrong_acc_rejections = 0

    for res in payload.get("results") or []:
        gate = evaluate_candidate_gate(res, min_speedup_pct=min_speedup_pct)
        evaluations.append(
            {
                "kernel_id": res.get("kernel_id"),
                "cere_kernel_id": res.get("cere_kernel_id"),
                "target": res.get("target"),
                "fn_name": res.get("fn_name"),
                "strategy": res.get("strategy"),
                "gate": gate,
            }
        )
        if gate["status"] == "rejected_wrong_acc":
            wrong_acc_rejections += 1
        elif gate["accepted"]:
            pair = build_verified_gpu_dapo_record(
                res,
                min_speedup_pct=min_speedup_pct,
                utc_timestamp=utc_ts,
            )
            if pair is not None:
                verified_pairs.append(pair)

    append_stats = append_deduped_gpu_wins(
        verified_pairs,
        dapo_out_path=dapo_out_path,
        mirror_path=mirror_dapo_path,
    )

    pregate_info = pregate if pregate is not None else run_cere_math_pregate()
    sg_info = superopt_gate or {
        "superopt_gate_ok": True,
        "superopt_gate_ms": 0.0,
        "replay_targets": [],
        "capability_ledger_entry": None,
        "status": "not_run",
    }
    rec: dict[str, Any] = {
        "schema": SCHEMA_WORKER_RUN,
        "run_id": run_id,
        "ts_utc": utc_ts,
        "ts_et": format_et(now_et),
        "mode": "live-gpu0-inside-queue",
        "status": "completed_verified",
        "blackout": blackout,
        "cere_math_gate_ok": bool(pregate_info["cere_math_gate_ok"]),
        "cere_math_gate_ms": float(pregate_info["cere_math_gate_ms"]),
        "cere_math_pregate": pregate_info,
        "superopt_gate_ok": bool(sg_info.get("superopt_gate_ok", True)),
        "superopt_gate_ms": float(sg_info.get("superopt_gate_ms") or 0.0),
        "replay_targets": list(sg_info.get("replay_targets") or []),
        "capability_ledger_entry": sg_info.get("capability_ledger_entry"),
        "cere_math_superopt_gate": sg_info,
        "kernels_csv": kernels_csv,
        "min_speedup_pct": min_speedup_pct,
        "gpu0_info": payload.get("gpu0_info"),
        "coexistence_guard": payload.get("coexistence_guard"),
        "gpu1_post_check": payload.get("gpu1_post_check"),
        "candidates_evaluated": len(evaluations),
        "candidates_accepted": len(verified_pairs),
        "wrong_acc_rejections": wrong_acc_rejections,
        "evaluations": evaluations,
        "dapo_append": append_stats,
        "dapo_out_path": str(dapo_out_path),
    }
    append_jsonl(ledger_path, [rec])
    _atomic_write_text(report_path, render_worker_report_md(rec))
    return rec


def run_worker(
    *,
    dry_run: bool = False,
    inside_gpu_queue: bool = False,
    now_et: str | dt.datetime | None = None,
    gpu_queue_script: Path = DEFAULT_GPU_QUEUE_SCRIPT,
    gpu0_lock: Path = DEFAULT_GPU0_LOCK,
    short_bound_s: int = DEFAULT_SHORT_BOUND_S,
    queue_path: Path = DEFAULT_GPU_QUEUE_JSONL,
    hot_loop_tickets_path: Path = DEFAULT_HOT_LOOP_TICKETS,
    superopt_bin: Path = DEFAULT_SUPEROPT_BIN,
    dapo_out_path: Path = DEFAULT_GPU_WINS_DAPO_PATH,
    mirror_dapo_path: Path | None = DEFAULT_MIRROR_GPU_WINS_DAPO_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    kernels_override: str | None = None,
    rounds: int = DEFAULT_ABBA_ROUNDS,
    iters_per_round: int = DEFAULT_ABBA_ITERS,
    min_speedup_pct: float = DEFAULT_MIN_SPEEDUP_PCT,
    run_id: str | None = None,
    write_dry_run_ledger: bool = False,
    executor: Callable[[list[str], int], dict[str, Any]] | None = None,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    cere_math_pregate: bool = True,
    cere_math_executor: Callable[[list[str], int], dict[str, Any]] | None = None,
    cere_math_superopt_gate: bool = True,
    capability_ledger_path: Path | None = None,
    replay_models_dir: Path = DEFAULT_REPLAY_MODELS_DIR,
    cere_math_telemetry_path: Path | None = None,
    superopt_gate_executor: Callable[[list[str], int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Top-level orchestrator for the GPU 0 superopt worker."""
    now = parse_now_et(now_et)
    rid = run_id or f"gpu-superopt-{now.astimezone(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    blackout = check_blackout_et(now)

    # Derive isolated telemetry/ledger paths when caller points ledger_path outside /var/lib/axon-forge
    resolved_cap_ledger = capability_ledger_path or (
        DEFAULT_CAPABILITY_LEDGER_PATH
        if ledger_path.parent == DEFAULT_TELEMETRY_DIR
        else (ledger_path.parent / "cere_math_capability_ledger.jsonl")
    )
    resolved_cmath_tele = cere_math_telemetry_path or (
        DEFAULT_CERE_MATH_TELEMETRY_PATH
        if ledger_path.parent == DEFAULT_TELEMETRY_DIR
        else (ledger_path.parent / "cere_math_telemetry.jsonl")
    )

    # Hard blackout check FIRST (before queue loading, gpu_queue.py, or any GPU I/O)
    if blackout["in_blackout"]:
        rec: dict[str, Any] = {
            "schema": SCHEMA_WORKER_RUN,
            "run_id": rid,
            "ts_utc": format_utc_iso(now),
            "ts_et": format_et(now),
            "mode": "dry-run" if dry_run else ("live-gpu0-inside-queue" if inside_gpu_queue else "live-gpu0-queued"),
            "status": "deferred_blackout_et",
            "blackout": blackout,
            "min_speedup_pct": min_speedup_pct,
            "gpu_queue_cmd": [],
            "gpu_claimed": False,
        }
        if not dry_run or write_dry_run_ledger:
            append_jsonl(ledger_path, [rec])
            _atomic_write_text(report_path, render_worker_report_md(rec))
        return rec

    pregate = run_cere_math_pregate(
        cere_math_bin=cere_math_bin,
        executor=cere_math_executor,
        enabled=cere_math_pregate,
    )
    if not pregate["ok"]:
        rec = {
            "schema": SCHEMA_WORKER_RUN,
            "run_id": rid,
            "ts_utc": format_utc_iso(now),
            "ts_et": format_et(now),
            "mode": "dry-run" if dry_run else ("live-gpu0-inside-queue" if inside_gpu_queue else "live-gpu0-queued"),
            "status": "failed_cere_math_pregate",
            "blackout": blackout,
            "cere_math_gate_ok": False,
            "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
            "cere_math_pregate": pregate,
            "superopt_gate_ok": False,
            "superopt_gate_ms": 0.0,
            "replay_targets": [],
            "capability_ledger_entry": None,
            "min_speedup_pct": float(min_speedup_pct),
            "gpu_queue_cmd": [],
            "gpu_claimed": False,
        }
        if not dry_run or write_dry_run_ledger:
            append_jsonl(ledger_path, [rec])
            _atomic_write_text(report_path, render_worker_report_md(rec))
        return rec

    if inside_gpu_queue:
        if dry_run:
            raise ValueError("Cannot pass both --inside-gpu-queue and --dry-run")
        sg_inside = run_cere_math_superopt_gate(
            [c for c in BUILTIN_GPU_CANDIDATES if not kernels_override or kernels_override == "all" or c["kernel_group"] in kernels_override.split(",")],
            cere_math_bin=cere_math_bin,
            capability_ledger_path=resolved_cap_ledger,
            replay_models_dir=replay_models_dir,
            telemetry_out_path=resolved_cmath_tele,
            executor=superopt_gate_executor or cere_math_executor,
            enabled=cere_math_pregate and cere_math_superopt_gate,
        )
        if not sg_inside["ok"]:
            rec = {
                "schema": SCHEMA_WORKER_RUN,
                "run_id": rid,
                "ts_utc": format_utc_iso(now),
                "ts_et": format_et(now),
                "mode": "live-gpu0-inside-queue",
                "status": "failed_cere_math_superopt_gate",
                "blackout": blackout,
                "cere_math_gate_ok": bool(pregate["cere_math_gate_ok"]),
                "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
                "cere_math_pregate": pregate,
                "superopt_gate_ok": False,
                "superopt_gate_ms": float(sg_inside["superopt_gate_ms"]),
                "replay_targets": list(sg_inside.get("replay_targets") or []),
                "capability_ledger_entry": None,
                "cere_math_superopt_gate": sg_inside,
                "min_speedup_pct": float(min_speedup_pct),
                "gpu_queue_cmd": [],
                "gpu_claimed": False,
            }
            append_jsonl(ledger_path, [rec])
            _atomic_write_text(report_path, render_worker_report_md(rec))
            return rec
        return _run_inside_gpu_queue(
            run_id=rid,
            now_et=now,
            kernels_csv=kernels_override or "all",
            rounds=rounds,
            iters_per_round=iters_per_round,
            min_speedup_pct=min_speedup_pct,
            dapo_out_path=dapo_out_path,
            mirror_dapo_path=mirror_dapo_path,
            ledger_path=ledger_path,
            report_path=report_path,
            superopt_bin=superopt_bin,
            pregate=pregate,
            superopt_gate=sg_inside,
        )

    # Load and prioritize queued GPU/CUDA/Inkling-DSpark candidates
    queue_info = load_gpu_candidate_queue(
        queue_path=queue_path,
        hot_loop_tickets_path=hot_loop_tickets_path,
        superopt_bin=superopt_bin,
        existing_dapo_path=dapo_out_path,
        max_candidates=max_candidates,
        kernels_override=kernels_override,
        query_gpu_plan=True,
    )

    # Pillar #1: Fast CPU `cere-math superopt-gate` BEFORE acquiring GPU 0 ABBA slots
    sg_info = run_cere_math_superopt_gate(
        queue_info.get("selected_candidates") or [],
        cere_math_bin=cere_math_bin,
        capability_ledger_path=resolved_cap_ledger,
        replay_models_dir=replay_models_dir,
        telemetry_out_path=resolved_cmath_tele,
        executor=superopt_gate_executor or cere_math_executor,
        enabled=cere_math_pregate and cere_math_superopt_gate,
    )
    if not sg_info["ok"]:
        rec = {
            "schema": SCHEMA_WORKER_RUN,
            "run_id": rid,
            "ts_utc": format_utc_iso(now),
            "ts_et": format_et(now),
            "mode": "dry-run" if dry_run else "live-gpu0-queued",
            "status": "failed_cere_math_superopt_gate",
            "blackout": blackout,
            "cere_math_gate_ok": bool(pregate["cere_math_gate_ok"]),
            "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
            "cere_math_pregate": pregate,
            "superopt_gate_ok": False,
            "superopt_gate_ms": float(sg_info["superopt_gate_ms"]),
            "replay_targets": list(sg_info.get("replay_targets") or []),
            "capability_ledger_entry": None,
            "cere_math_superopt_gate": sg_info,
            "min_speedup_pct": float(min_speedup_pct),
            "gpu_queue_cmd": [],
            "gpu_claimed": False,
            "queue": queue_info,
        }
        if not dry_run or write_dry_run_ledger:
            append_jsonl(ledger_path, [rec])
            _atomic_write_text(report_path, render_worker_report_md(rec))
        return rec

    gpu_queue_cmd = build_gpu_queue_command(
        gpu_queue_script=gpu_queue_script,
        gpu0_lock=gpu0_lock,
        short_bound_s=short_bound_s,
        kernels_csv=queue_info["kernels_csv"],
        rounds=rounds,
        iters_per_round=iters_per_round,
        min_speedup_pct=min_speedup_pct,
        dapo_out_path=dapo_out_path,
        mirror_dapo_path=mirror_dapo_path,
        ledger_path=ledger_path,
        report_path=report_path,
        superopt_bin=superopt_bin,
        run_id=rid,
    )

    if dry_run:
        rec = {
            "schema": SCHEMA_WORKER_RUN,
            "run_id": rid,
            "ts_utc": format_utc_iso(now),
            "ts_et": format_et(now),
            "mode": "dry-run",
            "status": "planned_dry_run",
            "blackout": blackout,
            "cere_math_gate_ok": bool(pregate["cere_math_gate_ok"]),
            "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
            "cere_math_pregate": pregate,
            "superopt_gate_ok": bool(sg_info["superopt_gate_ok"]),
            "superopt_gate_ms": float(sg_info["superopt_gate_ms"]),
            "replay_targets": list(sg_info.get("replay_targets") or []),
            "capability_ledger_entry": sg_info.get("capability_ledger_entry"),
            "cere_math_superopt_gate": sg_info,
            "gpu_claimed": False,
            "gpu_queue_script_exists": gpu_queue_script.is_file(),
            "gpu0_lock_path": str(gpu0_lock),
            "short_bound_s": int(short_bound_s),
            "min_speedup_pct": float(min_speedup_pct),
            "gpu_queue_cmd": gpu_queue_cmd,
            "queue": queue_info,
        }
        if write_dry_run_ledger:
            append_jsonl(ledger_path, [rec])
            _atomic_write_text(report_path, render_worker_report_md(rec))
        return rec

    # Live outer invocation: acquire GPU 0 ONLY via gpu_queue.py
    if not gpu_queue_script.is_file() and executor is None:
        raise FileNotFoundError(f"gpu_queue.py not found: {gpu_queue_script}")

    def _default_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[-4000:],
            "stderr": (proc.stderr or "")[-4000:],
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    exec_fn = executor or _default_exec
    # Allow queue wait headroom + short_bound_s
    outer_timeout = max(int(short_bound_s) + 1800, 2400)
    res = exec_fn(gpu_queue_cmd, outer_timeout)

    stderr_text = str(res.get("stderr") or "")
    thermal_deferred = (not res.get("ok")) and "thermal guard" in stderr_text.lower()
    if res.get("ok"):
        status = "completed_queued_gpu0"
    elif thermal_deferred:
        status = "deferred_thermal"
    elif res.get("returncode") in (2, 3):
        status = "refused_gpu_queue"
    else:
        status = "failed_gpu_queue"
    rec = {
        "schema": SCHEMA_WORKER_RUN,
        "run_id": rid,
        "ts_utc": format_utc_iso(now),
        "ts_et": format_et(now),
        "mode": "live-gpu0-queued",
        "status": status,
        "blackout": blackout,
        "cere_math_gate_ok": bool(pregate["cere_math_gate_ok"]),
        "cere_math_gate_ms": float(pregate["cere_math_gate_ms"]),
        "cere_math_pregate": pregate,
        "superopt_gate_ok": bool(sg_info["superopt_gate_ok"]),
        "superopt_gate_ms": float(sg_info["superopt_gate_ms"]),
        "replay_targets": list(sg_info.get("replay_targets") or []),
        "capability_ledger_entry": sg_info.get("capability_ledger_entry"),
        "cere_math_superopt_gate": sg_info,
        "gpu_claimed": bool(res.get("ok")),
        "gpu_queue_cmd": gpu_queue_cmd,
        "queue": queue_info,
        "min_speedup_pct": float(min_speedup_pct),
        "queue_exec": {
            "ok": bool(res.get("ok")),
            "returncode": res.get("returncode"),
            "elapsed_s": res.get("elapsed_s"),
            "stderr_tail": (res.get("stderr") or "")[-500:],
        },
    }
    if not res.get("ok"):
        append_jsonl(ledger_path, [rec])
        _atomic_write_text(report_path, render_worker_report_md(rec))
    return rec


# ── Fast In-Process Self-Test (Zero GPU Access) ──────────────────────────────


def self_test() -> dict[str, Any]:
    """Verify blackout guard, gpu_queue.py command construction, queue loading, gating & dedup."""
    t0 = time.perf_counter()

    # 1. Blackout guard boundaries (03:50 - 07:05 ET)
    boundary_cases = [
        ("2026-12-04T03:49:00-05:00", False),
        ("2026-12-04T03:50:00-05:00", True),
        ("2026-12-04T05:30:00-05:00", True),
        ("2026-12-04T07:04:59-05:00", True),
        ("2026-12-04T07:05:00-05:00", False),
        ("2026-12-04T22:30:00-05:00", False),
    ]
    for iso_ts, expect_blocked in boundary_cases:
        blk = check_blackout_et(parse_now_et(iso_ts))
        assert blk["in_blackout"] is expect_blocked, f"Blackout mismatch for {iso_ts}: {blk}"

    # Verify run_worker refuses inside blackout with zero executor calls
    exec_calls: list[list[str]] = []

    def fail_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
        exec_calls.append(cmd)
        raise AssertionError("Executor must NEVER be called inside blackout or dry-run")

    with tempfile.TemporaryDirectory(prefix="axon_gpu_superopt_selftest_") as td:
        tmp = Path(td)
        blk_res = run_worker(
            dry_run=False,
            now_et="2026-12-04T05:30:00-05:00",
            ledger_path=tmp / "ledger.jsonl",
            report_path=tmp / "report.md",
            executor=fail_exec,
        )
        assert blk_res["status"] == "deferred_blackout_et"
        assert blk_res["gpu_claimed"] is False
        assert exec_calls == []

        # 2. gpu_queue.py command construction & GPU 1 hard block
        cmd = build_gpu_queue_command(
            gpu_queue_script=DEFAULT_GPU_QUEUE_SCRIPT,
            gpu0_lock=DEFAULT_GPU0_LOCK,
            short_bound_s=600,
            kernels_csv="rmsnorm,dot",
            dapo_out_path=tmp / "dapo.jsonl",
            mirror_dapo_path=None,
            ledger_path=tmp / "ledger.jsonl",
            report_path=tmp / "report.md",
        )
        assert str(DEFAULT_GPU_QUEUE_SCRIPT) in cmd
        assert "--lock" in cmd and str(DEFAULT_GPU0_LOCK) in cmd
        assert "--class" in cmd and cmd[cmd.index("--class") + 1] == "short"
        assert "--short-bound" in cmd and cmd[cmd.index("--short-bound") + 1] == "600"
        assert "CUDA_VISIBLE_DEVICES=0" in cmd
        assert "--inside-gpu-queue" in cmd

        for bad_lock in (Path("/tmp/gpu1-dev.lock"), Path("/tmp/cere-bench-g1.lock"), Path("/tmp/other.lock")):
            try:
                build_gpu_queue_command(gpu0_lock=bad_lock)
                raise AssertionError(f"Expected GpuSuperoptSafetyError for {bad_lock}")
            except GpuSuperoptSafetyError:
                pass

        try:
            build_gpu_queue_command(short_bound_s=601)
            raise AssertionError("Expected GpuSuperoptSafetyError for short_bound_s=601")
        except GpuSuperoptSafetyError:
            pass

        # 3. Candidate queue loading (custom queue + Inkling-DSpark + builtin)
        q_file = tmp / "gpu_superopt_queue.jsonl"
        q_file.write_text(
            json.dumps(
                {
                    "candidate_id": "inkling-dspark-moe-01",
                    "fn_name": "inkling_dspark_moe_router_sm120",
                    "kernel_family": "moe_router",
                    "target": "triton_sm120",
                    "priority_score": 250.0,
                    "status": "ready",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        q_info = load_gpu_candidate_queue(
            queue_path=q_file,
            hot_loop_tickets_path=tmp / "missing_tickets.jsonl",
            existing_dapo_path=tmp / "dapo.jsonl",
            max_candidates=4,
            query_gpu_plan=False,
        )
        assert q_info["selected_candidates"][0]["candidate_id"] == "inkling-dspark-moe-01"
        assert q_info["selected_groups"][0] == "moe"
        assert set(q_info["selected_groups"]) == {"moe", "rmsnorm", "dot", "swiglu"}

        # 4. Strict promotion gate (WrongAcc == 0 AND >= +0.5% ABBA median speedup)
        def _mk_res(wrong_acc: int, sp: float, psp: float, nan_cnt: int = 0) -> dict[str, Any]:
            return {
                "kernel_id": "k_test",
                "cere_kernel_id": "k0",
                "target": "triton_sm120",
                "fn_name": "test_rmsnorm_sm120",
                "kernel_family": "rms_norm",
                "source_lang": "python",
                "dtype": "bf16",
                "shape_desc": "B=64, H=4096, bf16",
                "shape": {"b": 64, "h": 4096},
                "strategy": "FusedRmsNorm",
                "baseline_code": "def base(x): return x",
                "optimized_code": "def opt(x): return x * 1.0",
                "verify": {
                    "passed": wrong_acc == 0 and nan_cnt == 0,
                    "wrong_acc": wrong_acc,
                    "elements_checked": 4096,
                    "nan_count": nan_cnt,
                    "inf_count": 0,
                },
                "abba": {
                    "speedup_x": sp,
                    "paired_abba_speedup_x": psp,
                    "baseline_median_us": 10.0,
                    "candidate_median_us": 10.0 / sp,
                    "effective_gbps": 500.0,
                },
            }

        assert evaluate_candidate_gate(_mk_res(0, 1.005, 1.005))["accepted"] is True
        assert evaluate_candidate_gate(_mk_res(0, 1.0049, 1.005))["accepted"] is False
        assert evaluate_candidate_gate(_mk_res(0, 1.05, 1.004))["accepted"] is False
        assert evaluate_candidate_gate(_mk_res(1, 5.0, 5.0))["status"] == "rejected_wrong_acc"
        assert evaluate_candidate_gate(_mk_res(0, 2.0, 2.0, nan_cnt=1))["status"] == "rejected_wrong_acc"

        # 5. Append-only dedup persistence
        dapo_p = tmp / "superopt_gpu_wins_dapo.jsonl"
        pair = build_verified_gpu_dapo_record(_mk_res(0, 1.25, 1.24))
        assert pair is not None and pair["wrong_acc"] == 0 and pair["verified"] is True
        st1 = append_deduped_gpu_wins([pair], dapo_out_path=dapo_p)
        assert st1["appended_new"] == 1 and st1["deduped_existing"] == 0
        st2 = append_deduped_gpu_wins([pair], dapo_out_path=dapo_p)
        assert st2["appended_new"] == 0 and st2["deduped_existing"] == 1 and st2["total_after"] == 1

        # 6. Dry-run end-to-end (zero GPU claims)
        dry_res = run_worker(
            dry_run=True,
            now_et="2026-12-04T22:30:00-05:00",
            queue_path=q_file,
            hot_loop_tickets_path=tmp / "missing_tickets.jsonl",
            dapo_out_path=dapo_p,
            mirror_dapo_path=None,
            ledger_path=tmp / "ledger.jsonl",
            report_path=tmp / "report.md",
            write_dry_run_ledger=True,
            executor=fail_exec,
        )
        assert dry_res["status"] == "planned_dry_run"
        assert dry_res["gpu_claimed"] is False
        assert dry_res["cere_math_gate_ok"] is True
        assert isinstance(dry_res["cere_math_gate_ms"], float)
        assert (tmp / "report.md").is_file()
        assert exec_calls == []

        # 7. cere-math pre-gate: fail-soft on missing binary, fail-closed on exit 5
        soft = run_cere_math_pregate(cere_math_bin=tmp / "missing-cere-math")
        assert soft["ok"] is True and soft["cere_math_gate_ok"] is True
        assert soft["status"] == "skipped_binary_missing"

        def fail_exit5(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            _ = (cmd, timeout_s)
            return {"ok": False, "returncode": 5, "stdout": json.dumps({"all_pass": False}), "stderr": "gate_failed"}

        gate_fail_res = run_worker(
            dry_run=False,
            now_et="2026-12-04T22:30:00-05:00",
            ledger_path=tmp / "ledger_gate.jsonl",
            report_path=tmp / "report_gate.md",
            executor=fail_exec,
            cere_math_executor=fail_exit5,
        )
        assert gate_fail_res["status"] == "failed_cere_math_pregate"
        assert gate_fail_res["cere_math_gate_ok"] is False
        assert gate_fail_res["gpu_claimed"] is False
        assert exec_calls == []
        gate_rows = read_jsonl(tmp / "ledger_gate.jsonl")
        assert len(gate_rows) == 1 and gate_rows[0]["cere_math_gate_ok"] is False

        # 8. Pillar #1 cere-math superopt-gate: fail-soft missing binary, accepted with replay targets, rejected blocks GPU 0
        sg_soft = run_cere_math_superopt_gate(
            [dict(BUILTIN_GPU_CANDIDATES[0])],
            cere_math_bin=tmp / "missing-cere-math",
            capability_ledger_path=tmp / "cap_missing.jsonl",
            telemetry_out_path=tmp / "tele_missing.jsonl",
        )
        assert sg_soft["ok"] is True and sg_soft["status"] == "skipped_binary_missing"

        if DEFAULT_CERE_MATH_BIN.is_file() and os.access(DEFAULT_CERE_MATH_BIN, os.X_OK):
            sg_ok = run_cere_math_superopt_gate(
                [dict(BUILTIN_GPU_CANDIDATES[0])],
                cere_math_bin=DEFAULT_CERE_MATH_BIN,
                capability_ledger_path=tmp / "cap_ok.jsonl",
                replay_models_dir=DEFAULT_REPLAY_MODELS_DIR,
                telemetry_out_path=tmp / "tele_ok.jsonl",
            )
            assert sg_ok["ok"] is True and sg_ok["superopt_gate_ok"] is True
            assert sg_ok["capability_ledger_entry"] is not None
            assert "qwen38-flash-next" in sg_ok["replay_targets"]
            assert "dice-8b" in sg_ok["replay_targets"]

            bad_q = tmp / "bad_queue.jsonl"
            bad_q.write_text(
                json.dumps(
                    {
                        "candidate_id": "bad-sorry-tap-rewrite",
                        "kernel_group": "rmsnorm",
                        "fn_name": "bad_rmsnorm_sm120",
                        "priority_score": 500.0,
                        "preserves_taps": False,
                        "axiom_class": "unsound",
                        "status": "ready",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            sg_rej_res = run_worker(
                dry_run=False,
                now_et="2026-12-04T22:30:00-05:00",
                queue_path=bad_q,
                hot_loop_tickets_path=tmp / "missing_tickets.jsonl",
                dapo_out_path=dapo_p,
                mirror_dapo_path=None,
                ledger_path=tmp / "ledger_sg_rej.jsonl",
                report_path=tmp / "report_sg_rej.md",
                max_candidates=1,
                kernels_override="rmsnorm",
                executor=fail_exec,
            )
            assert sg_rej_res["status"] == "failed_cere_math_superopt_gate"
            assert sg_rej_res["superopt_gate_ok"] is False
            assert sg_rej_res["gpu_claimed"] is False
            assert exec_calls == []
            sg_rows = read_jsonl(tmp / "ledger_sg_rej.jsonl")
            assert len(sg_rows) == 1 and sg_rows[0]["superopt_gate_ok"] is False

        # 9. GPU-0 thermal safety deferral: a queued executor failing on the 82C thermal
        #    guard must yield deferred_thermal (exit 0, guard stays fully active), while a
        #    generic executor failure still yields failed_gpu_queue (systemd exit 1).
        thermal_q_script = tmp / "gpu_queue_stub.py"
        thermal_q_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

        def thermal_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            _ = (cmd, timeout_s)
            return {
                "ok": False,
                "returncode": 1,
                "stderr": "gpu0_sm120_abba_bench.GpuSafetyViolation: Thermal guard tripped on GPU 0: 89.0 C > 82.0 C",
                "elapsed_s": 0.5,
            }

        thermal_res = run_worker(
            dry_run=False,
            now_et="2026-12-04T22:30:00-05:00",
            gpu_queue_script=thermal_q_script,
            gpu0_lock=tmp / "gpu0-dev.lock",
            queue_path=q_file,
            hot_loop_tickets_path=tmp / "missing_tickets.jsonl",
            dapo_out_path=dapo_p,
            mirror_dapo_path=None,
            ledger_path=tmp / "ledger_thermal.jsonl",
            report_path=tmp / "report_thermal.md",
            executor=thermal_exec,
        )
        assert thermal_res["status"] == "deferred_thermal", thermal_res["status"]
        assert thermal_res["gpu_claimed"] is False
        assert "Thermal guard tripped" in (thermal_res["queue_exec"]["stderr_tail"] or "")
        assert thermal_res["queue_exec"]["returncode"] == 1
        assert main(
            [
                "--now-et", "2026-12-04T22:30:00-05:00",
                "--gpu-queue-script", str(thermal_q_script),
                "--gpu0-lock", str(tmp / "gpu0-dev.lock"),
                "--queue-path", str(q_file),
                "--hot-loop-tickets", str(tmp / "missing_tickets.jsonl"),
                "--dapo-out", str(dapo_p),
                "--no-mirror-dapo",
                "--ledger-out", str(tmp / "ledger_thermal.jsonl"),
                "--report-out", str(tmp / "report_thermal.md"),
            ]
        ) == 0, "deferred_thermal must not fail the systemd unit"

        def generic_fail_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            _ = (cmd, timeout_s)
            return {"ok": False, "returncode": 1, "stderr": "queue worker exploded: No space left on device", "elapsed_s": 0.5}

        generic_res = run_worker(
            dry_run=False,
            now_et="2026-12-04T22:30:00-05:00",
            gpu_queue_script=thermal_q_script,
            gpu0_lock=tmp / "gpu0-dev.lock",
            queue_path=q_file,
            hot_loop_tickets_path=tmp / "missing_tickets.jsonl",
            dapo_out_path=dapo_p,
            mirror_dapo_path=None,
            ledger_path=tmp / "ledger_generic_fail.jsonl",
            report_path=tmp / "report_generic_fail.md",
            executor=generic_fail_exec,
        )
        assert generic_res["status"] == "failed_gpu_queue", generic_res["status"]
        assert generic_res["gpu_claimed"] is False

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "self_test": "PASS",
        "component": "axon_gpu_superopt_worker",
        "checks": [
            "blackout_0350_0705_et",
            "gpu_queue_cmd_gpu0_short_600",
            "gpu1_hard_block",
            "candidate_queue_load_and_priority",
            "gate_wrong_acc_0_and_abba_plus_0_5_pct",
            "append_only_dapo_dedup",
            "dry_run_zero_gpu_claim",
            "cere_math_pregate_fail_soft_and_fail_closed",
            "cere_math_superopt_gate_pillar1_accept_and_reject",
            "deferred_thermal_on_gpu0_thermal_guard_and_generic_fail_exit_1",
        ],
        "elapsed_ms": elapsed_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Scheduled GPU 0 Superopt Worker (Loop #4 — Lever #6 SM120, gpu_queue --class short --short-bound 600)"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast pure-CPU self-test (zero GPU access).")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify blackout guard, gpu_queue.py command, and candidate queue WITHOUT claiming GPU 0.",
    )
    ap.add_argument(
        "--inside-gpu-queue",
        action="store_true",
        help="Internal flag used when invoked inside an acquired gpu_queue.py GPU 0 slot.",
    )
    ap.add_argument("--gpu-queue-script", type=Path, default=DEFAULT_GPU_QUEUE_SCRIPT)
    ap.add_argument("--gpu0-lock", type=Path, default=DEFAULT_GPU0_LOCK)
    ap.add_argument("--short-bound", type=int, default=DEFAULT_SHORT_BOUND_S)
    ap.add_argument("--queue-path", type=Path, default=DEFAULT_GPU_QUEUE_JSONL)
    ap.add_argument("--hot-loop-tickets", type=Path, default=DEFAULT_HOT_LOOP_TICKETS)
    ap.add_argument("--superopt-bin", type=Path, default=DEFAULT_SUPEROPT_BIN)
    ap.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN)
    ap.add_argument("--skip-cere-math-pregate", action="store_true", default=False)
    ap.add_argument("--skip-superopt-gate", action="store_true", default=False)
    ap.add_argument("--capability-ledger", type=Path, default=None)
    ap.add_argument("--replay-models-dir", type=Path, default=DEFAULT_REPLAY_MODELS_DIR)
    ap.add_argument("--cere-math-telemetry-out", type=Path, default=None)
    ap.add_argument("--dapo-out", type=Path, default=DEFAULT_GPU_WINS_DAPO_PATH)
    ap.add_argument("--mirror-dapo", type=Path, default=DEFAULT_MIRROR_GPU_WINS_DAPO_PATH)
    ap.add_argument("--no-mirror-dapo", action="store_true", default=False)
    ap.add_argument("--ledger-out", type=Path, default=DEFAULT_LEDGER_PATH)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    ap.add_argument("--kernels", default=None, help="Optional kernel group override (all|rmsnorm,dot,swiglu,moe).")
    ap.add_argument("--rounds", type=int, default=DEFAULT_ABBA_ROUNDS)
    ap.add_argument("--iters-per-round", type=int, default=DEFAULT_ABBA_ITERS)
    ap.add_argument("--min-speedup-pct", type=float, default=DEFAULT_MIN_SPEEDUP_PCT)
    ap.add_argument("--now-et", default=None, help="Override current ET timestamp (ISO format) for deterministic testing.")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--write-dry-run-ledger", action="store_true", default=False)
    ap.add_argument("--json", action="store_true", default=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0

    mirror = None if args.no_mirror_dapo else args.mirror_dapo
    res = run_worker(
        dry_run=bool(args.dry_run),
        inside_gpu_queue=bool(args.inside_gpu_queue),
        now_et=args.now_et,
        gpu_queue_script=args.gpu_queue_script,
        gpu0_lock=args.gpu0_lock,
        short_bound_s=args.short_bound,
        queue_path=args.queue_path,
        hot_loop_tickets_path=args.hot_loop_tickets,
        superopt_bin=args.superopt_bin,
        dapo_out_path=args.dapo_out,
        mirror_dapo_path=mirror,
        ledger_path=args.ledger_out,
        report_path=args.report_out,
        max_candidates=args.max_candidates,
        kernels_override=args.kernels,
        rounds=args.rounds,
        iters_per_round=args.iters_per_round,
        min_speedup_pct=args.min_speedup_pct,
        run_id=args.run_id,
        write_dry_run_ledger=bool(args.write_dry_run_ledger),
        cere_math_bin=args.cere_math_bin,
        cere_math_pregate=not bool(args.skip_cere_math_pregate),
        cere_math_superopt_gate=not bool(args.skip_superopt_gate),
        capability_ledger_path=args.capability_ledger,
        replay_models_dir=args.replay_models_dir,
        cere_math_telemetry_path=args.cere_math_telemetry_out,
    )
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(
            f"[axon_gpu_superopt_worker] run_id={res['run_id']} mode={res['mode']} "
            f"status={res['status']} et={res['ts_et']} gpu_claimed={res.get('gpu_claimed', False)}"
        )
        if res.get("gpu_queue_cmd"):
            print(f"  gpu_queue_cmd: {' '.join(res['gpu_queue_cmd'])}")
        q = res.get("queue") or {}
        if q:
            print(
                f"  queue: discovered={q.get('total_candidates_discovered', 0)} "
                f"selected_groups={q.get('selected_groups', [])}"
            )
    return 0 if res.get("status") not in ("failed_gpu_queue", "failed_cere_math_pregate", "failed_cere_math_superopt_gate") else 1


if __name__ == "__main__":
    raise SystemExit(main())
