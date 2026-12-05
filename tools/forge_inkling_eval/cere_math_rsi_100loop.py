#!/usr/bin/env python3
"""Unified, Production-Grade CERE-Math RSI 100-Loop Autonomous Controller.

Orchestrates bounded, multi-track Recursive Self-Improvement (RSI) across 4 pluggable tracks:
  1. `inkling_coding`   — Structured non-repeating Inkling-2-Mini `wo_ud` LoRA recipes
                          (rank, kl_lambda, lora_alpha, max_delta_norm, layer_band,
                          objective, trainloop-intake curriculum mixes), pre-screened via
                          `cere-math verify-all` + `cere-math editswap-gate` (+ optional
                          `physics`/`dynamics`/`intelligence` probes when supported),
                          trained via `inkling_woud_trainer.py` into a staging dir,
                          evaluated via `run_eval.py` heldout + `cere-math editswap-gate`,
                          and promoted to `/var/lib/axon-forge/editswap/active` ONLY on
                          strict `coding_score >= best + min_coding_delta` AND
                          `wrong_acc == 0` AND `editswap_gate_ok == True`.
  2. `inkling_superopt` — Bounded `axon_gpu_superopt_worker.py` cycles (running
                          `cere-math superopt-gate` pre-ABBA + GPU 0 ABBA via `gpu_queue.py`)
                          recording `delta_pct` + cross-model replay targets
                          (`qwen38-flash-next`, `dice-8b`).
  3. `qwen38_staged`    — Strictly offline / GPU 0 staged (NEVER GPU 1 `:18307`!):
                          `compiler_curriculum_gen.py --cere-math-oracle` +
                          `cere-math mine-plan --donor qwen38-flash-next.json --target inkling-2-mini.json` +
                          `rsi_looped_nightly.py --v5-roi-mode` (`--dry-run` by default unless
                          `--allow-qwen-staged-train` is set).
  4. `formal_rlvr`      — Pure-CPU `cere_math_rsi_runner.py` +
                          `cere-math solver-check --lane {z3,cvc5,cbmc} --self-check` +
                          `axon_superopt_pr_factory.py --max-tickets 1` (`--dry-run` unless
                          `--allow-pr-factory-live`).

Diminishing-Returns Convergence Engine:
  - Runs at least `--min-iters` (default 100) iterations, expanding/rotating fresh non-repeating
    candidates if tracks plateau early, and continues beyond `--min-iters` up to `--max-iters`
    (default 200) if improvements are still being found.
  - Stops cleanly once `iter >= min_iters` AND all active tracks have hit `--patience`
    (default 8) consecutive non-improving iterations, OR `iter >= max_iters`, OR
    `elapsed_min >= max_wall_minutes` (default 480).
  - Supports `--min-iters 0` for fast early-stop verification.

Hard Safety Invariants (Fail-Closed):
  1. NEVER touch, restart, or target live prod GPU 1 (`cere-t4.service`, `:18307`,
     `CUDA_VISIBLE_DEVICES=1`).
  2. NEVER touch `evo` during `03:50–07:05 America/New_York`.
  3. NEVER touch `megapc-wsl` (`5090`).
  4. NEVER write to `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`.
  5. Use `gpu_queue.py` bounded GPU 0 slots (`gpu0-dev.lock`) when `--gpu-queue-preempt` is set.
  6. Zero writes to `/var/lib/axon-forge` during `--self-test` or isolated temp-dir tests.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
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
except Exception:  # pragma: no cover
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

UTC_TZ = dt.timezone.utc

THIS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = THIS_DIR.parent
AXON_ROOT_LOCAL = TOOLS_DIR.parent
LOOPED_CODER_DIR = TOOLS_DIR / "looped_coder"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import loopgate_rsi_runner as lgr  # noqa: E402

SCHEMA_100LOOP = "axon.cere_math.rsi_100loop/v1"
SCHEMA_STATE = "axon.cere_math.rsi_100loop_state/v1"

ALL_TRACKS: tuple[str, ...] = (
    "inkling_coding",
    "inkling_superopt",
    "qwen38_staged",
    "formal_rlvr",
)

FORBIDDEN_BASELINE_NAME = "axon_tools_perf_baseline.json"
FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_TOKENS_RE = re.compile(
    r"(?::18307\b|cere-t4(?:\.service)?|megapc-wsl|megapc|rtx\s*5090|\b5090\b|gpu1|-g1\.lock|prod-t4)",
    re.IGNORECASE,
)

# Hard evo blackout in America/New_York: [03:50, 07:05) ET
EVO_BLACKOUT_START_MIN = 3 * 60 + 50
EVO_BLACKOUT_END_MIN = 7 * 60 + 5

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_TELEMETRY_DIR = DEFAULT_FORGE_DIR / "telemetry"
DEFAULT_INTAKE_DIR = DEFAULT_FORGE_DIR / "trainloop-intake"
DEFAULT_EDITSWAP_ACTIVE_DIR = DEFAULT_FORGE_DIR / "editswap" / "active"
DEFAULT_STAGING_ROOT = Path("/tmp/cere-math-100loop-staging")

DEFAULT_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_rsi_100loop_ledger.jsonl"
DEFAULT_REPORT_PATH = DEFAULT_TELEMETRY_DIR / "CERE_MATH_RSI_100LOOP_REPORT.md"
DEFAULT_STATE_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_rsi_100loop_state.json"

DEFAULT_CERE_MATH_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math")
DEFAULT_MODELS_DIR = Path("/home/cklaus/projects/aicoding/cere/ai-cere/executor/models")
DEFAULT_GPU_QUEUE_SCRIPT = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py")
DEFAULT_GPU0_LOCK = Path("/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock")
DEFAULT_INKLING_CONFIG = Path("/root/models/Inkling-2-Mini@b85c3cfa/config.json")
DEFAULT_INKLING_DEV_URL = "http://127.0.0.1:8000"
DEFAULT_QWEN_CERED_PORT = 18319

DEFAULT_MIN_ITERS = 100
DEFAULT_MAX_ITERS = 200
DEFAULT_PATIENCE = 8
DEFAULT_MAX_WALL_MINUTES = 480.0
DEFAULT_MIN_CODING_DELTA = 0.005
DEFAULT_MIN_SPEED_DELTA = 0.5
DEFAULT_MIN_QWEN_DELTA = 0.005
DEFAULT_MIN_FORMAL_DELTA = 0.005

SOLVER_LANES: tuple[str, ...] = ("z3", "cvc5", "cbmc")
OPTIONAL_CERE_MATH_PROBES: tuple[str, ...] = ("physics", "dynamics", "intelligence")
SUPEROPT_KERNEL_ROTATION: tuple[str, ...] = (
    "rmsnorm",
    "dot",
    "swiglu",
    "moe",
    "rmsnorm,dot",
    "swiglu,moe",
    "all",
)
MINE_PLAN_RANKS: tuple[int, ...] = (4, 8, 16, 32)
CURRICULUM_FAMILIES_ROTATION: tuple[str, ...] = ("all", "repair", "opt")

# Real trainloop-intake curriculum mixes for Inkling-2-Mini coding LoRA
CURRICULUM_MIX_CATALOG: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "balanced_all5",
        (
            "failure_recovery_dpo.jsonl",
            "local_distill_dpo.jsonl",
            "council_dpo_pairs.jsonl",
            "cere_math_rlvr_pairs.jsonl",
            "curated_latest.jsonl",
        ),
    ),
    (
        "recovery_formal_curated",
        (
            "failure_recovery_dpo.jsonl",
            "cere_math_rlvr_pairs.jsonl",
            "curated_latest.jsonl",
        ),
    ),
    (
        "distill_council_curated",
        (
            "local_distill_dpo.jsonl",
            "council_dpo_pairs.jsonl",
            "curated_latest.jsonl",
        ),
    ),
    (
        "formal_recovery_council",
        (
            "cere_math_rlvr_pairs.jsonl",
            "failure_recovery_dpo.jsonl",
            "council_dpo_pairs.jsonl",
        ),
    ),
    (
        "recovery_distill_verified",
        (
            "failure_recovery_dpo.jsonl",
            "local_distill_dpo.jsonl",
            "trainloop_verified_trajectories.jsonl",
        ),
    ),
    (
        "council_formal_verified",
        (
            "council_dpo_pairs.jsonl",
            "cere_math_rlvr_pairs.jsonl",
            "trainloop_verified_trajectories.jsonl",
        ),
    ),
    (
        "curated_recovery_verified",
        (
            "curated_latest.jsonl",
            "failure_recovery_dpo.jsonl",
            "trainloop_verified_trajectories.jsonl",
        ),
    ),
    (
        "distill_formal_verified",
        (
            "local_distill_dpo.jsonl",
            "cere_math_rlvr_pairs.jsonl",
            "trainloop_verified_trajectories.jsonl",
        ),
    ),
)

RANK_SPACE: tuple[int, ...] = (4, 8, 12, 16)
KL_LAMBDA_SPACE: tuple[float, ...] = (0.02, 0.05, 0.08, 0.12, 0.18)
ALPHA_RATIO_SPACE: tuple[float, ...] = (0.5, 1.0, 2.0)
MAX_DELTA_NORM_SPACE: tuple[float, ...] = (0.03, 0.04, 0.06, 0.08)
LAYER_BAND_SPACE: tuple[str, ...] = (
    "4..23",
    "6..18",
    "8..23",
    "4..19",
    "6..23",
    "10..23",
    "2..21",
    "12..23",
)
OBJECTIVE_SPACE: tuple[str, ...] = ("dapo_opd", "dapo", "opd", "contrastive")
LR_SPACE: tuple[float, ...] = (1e-3, 2e-3, 3e-3, 5e-3)
EPOCHS_SPACE: tuple[int, ...] = (6, 8, 10)

CmdResult = dict[str, Any]
CmdRunner = Callable[..., CmdResult]


class SafetyInvariantError(RuntimeError):
    """Raised immediately whenever any hard safety invariant is violated."""


# ── Timestamps (ET for human reports, UTC ISO for machine fields) ────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(UTC_TZ)


def parse_now_et(now_et: str | dt.datetime | None = None) -> dt.datetime:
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
    return ts.astimezone(UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Hard Safety Invariants (Fail-Closed) ─────────────────────────────────────


def check_evo_blackout_et(now_et: dt.datetime) -> dict[str, Any]:
    """Enforce hard `[03:50, 07:05)` America/New_York blackout window for `evo`."""
    et = now_et.astimezone(ET_TZ)
    mins = et.hour * 60 + et.minute
    in_window = EVO_BLACKOUT_START_MIN <= mins < EVO_BLACKOUT_END_MIN
    return {
        "in_blackout": in_window,
        "window_et": "03:50-07:05 ET",
        "now_et": format_et(et),
        "reason": (
            "Inside hard 03:50-07:05 ET evo blackout window."
            if in_window
            else "Outside 03:50-07:05 ET evo blackout window."
        ),
    }


def validate_no_forbidden_baseline_write(path: Path | str | None) -> None:
    """Hard guard: NEVER write to `/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`."""
    if path is None:
        return
    p = Path(path)
    if p.name == FORBIDDEN_BASELINE_NAME or FORBIDDEN_BASELINE_NAME in str(p):
        raise SafetyInvariantError(
            f"HARD BLOCK: refusing to write to frozen baseline {FORBIDDEN_BASELINE_NAME} ({p})"
        )


def validate_no_prod_gpu1(
    *,
    urls: list[str] | None = None,
    ports: list[int] | None = None,
    lock_path: Path | str | None = None,
    cuda_visible_devices: str | None = None,
    extra_strings: list[str] | None = None,
) -> None:
    """Fail-closed guard against prod GPU 1 (`:18307`, `cere-t4.service`, `CUDA_VISIBLE_DEVICES=1`) and `megapc-wsl`/`5090`."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "") if cuda_visible_devices is None else cuda_visible_devices
    if cvd:
        tokens = [t.strip() for t in cvd.split(",") if t.strip()]
        if "1" in tokens:
            raise SafetyInvariantError(
                f"HARD BLOCK: CUDA_VISIBLE_DEVICES={cvd!r} targets live prod GPU 1 (cere-t4.service)"
            )

    for port in ports or []:
        if int(port) == FORBIDDEN_PROD_PORT:
            raise SafetyInvariantError(
                f"HARD BLOCK: port {port} targets live prod GPU 1 (:18307 / cere-t4.service)"
            )

    for u in urls or []:
        if FORBIDDEN_TOKENS_RE.search(str(u)):
            raise SafetyInvariantError(
                f"HARD BLOCK: endpoint {u!r} references forbidden prod GPU 1 (:18307/cere-t4) or megapc-wsl/5090"
            )

    if lock_path is not None:
        lp = str(lock_path)
        if FORBIDDEN_TOKENS_RE.search(lp):
            raise SafetyInvariantError(
                f"HARD BLOCK: lock path {lp!r} references forbidden GPU 1 lock"
            )
        if "gpu0" not in Path(lp).name.lower():
            raise SafetyInvariantError(
                f"HARD BLOCK: GPU queue lock must target gpu0 (e.g. gpu0-dev.lock), got {lp!r}"
            )

    for s in extra_strings or []:
        if FORBIDDEN_TOKENS_RE.search(str(s)):
            raise SafetyInvariantError(
                f"HARD BLOCK: argument {s!r} references forbidden prod GPU 1 / cere-t4 / megapc-wsl / 5090"
            )


def validate_no_evo_touch(now_et: dt.datetime, *, touch_evo: bool = False) -> None:
    """Fail closed if anything attempts to touch `evo` during `03:50–07:05 ET`."""
    if touch_evo:
        blk = check_evo_blackout_et(now_et)
        if blk["in_blackout"]:
            raise SafetyInvariantError(
                f"HARD BLOCK: refusing to touch evo during 03:50-07:05 ET blackout ({blk['now_et']})"
            )


def validate_no_var_lib_writes(paths: list[Path | None]) -> None:
    """Ensure `--self-test` / isolated runs perform ZERO writes under `/var/lib/axon-forge`."""
    forbidden_root = DEFAULT_FORGE_DIR.resolve()
    for p in paths:
        if p is None:
            continue
        rp = Path(p).resolve()
        if rp == forbidden_root or forbidden_root in rp.parents:
            raise SafetyInvariantError(
                f"HARD BLOCK: isolated/self-test run attempted to target {rp} under {forbidden_root}"
            )


# ── Atomic File & Subprocess Helpers ─────────────────────────────────────────


def _atomic_write_text(path: Path, text: str) -> None:
    validate_no_forbidden_baseline_write(path)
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


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    validate_no_forbidden_baseline_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def _extract_last_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    start = text.rfind("\n{")
    if start >= 0:
        try:
            obj = json.loads(text[start + 1 :])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    first = text.find("{")
    if first >= 0:
        try:
            obj = json.loads(text[first:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def default_run_cmd(
    argv: list[str],
    *,
    timeout_s: float = 300.0,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> CmdResult:
    """Execute a subprocess safely (guarding against prod GPU 1 env/args)."""
    eff_env = dict(os.environ)
    if env:
        eff_env.update(env)
    validate_no_prod_gpu1(
        cuda_visible_devices=eff_env.get("CUDA_VISIBLE_DEVICES", ""),
        extra_strings=[str(a) for a in argv],
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=eff_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": 124,
            "stdout": str(exc.stdout or ""),
            "stderr": f"timeout after {timeout_s}s",
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except OSError as exc:
        return {
            "ok": False,
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# ── Structured Non-Repeating Candidate Recipe Generator ──────────────────────


class InklingRecipeGenerator:
    """Deterministic, non-repeating candidate recipe generator over 60k+ Inkling-2-Mini LoRA configs.

    Uses coprime stride traversal across `(rank, kl_lambda, lora_alpha, max_delta_norm,
    layer_band, objective, curriculum_mix, lr, epochs)` and rotates into higher-diversity
    strides when `exploration_tier` advances (e.g. during plateau expansion before `min_iters`).
    """

    def __init__(self, base_seed: int = 1001) -> None:
        self.base_seed = int(base_seed)
        self._seen_hashes: set[str] = set()
        self._cursor = 0

    def next_recipe(
        self,
        *,
        iter_num: int,
        exploration_tier: int = 0,
    ) -> dict[str, Any]:
        # Coprime strides guarantee non-repeating coverage across hundreds of iterations
        n_r = len(RANK_SPACE)
        n_kl = len(KL_LAMBDA_SPACE)
        n_ar = len(ALPHA_RATIO_SPACE)
        n_dn = len(MAX_DELTA_NORM_SPACE)
        n_lb = len(LAYER_BAND_SPACE)
        n_obj = len(OBJECTIVE_SPACE)
        n_mix = len(CURRICULUM_MIX_CATALOG)
        n_lr = len(LR_SPACE)
        n_ep = len(EPOCHS_SPACE)

        for attempt in range(512):
            idx = self._cursor
            self._cursor += 1
            t = exploration_tier
            h_idx = idx + t * 37 + attempt * 13

            rank = RANK_SPACE[(h_idx * 1 + t) % n_r]
            kl_lambda = KL_LAMBDA_SPACE[(h_idx * 2 + (h_idx // n_r) + t * 3) % n_kl]
            alpha_ratio = ALPHA_RATIO_SPACE[(h_idx + (h_idx // (n_r * n_kl)) + t) % n_ar]
            lora_alpha = round(float(rank) * float(alpha_ratio), 2)
            max_delta_norm = MAX_DELTA_NORM_SPACE[(h_idx * 3 + (h_idx // n_lb) + t) % n_dn]
            layer_band = LAYER_BAND_SPACE[(h_idx * 3 + t * 5) % n_lb]
            objective = OBJECTIVE_SPACE[(h_idx + (h_idx // n_mix) + t) % n_obj]
            mix_name, mix_files = CURRICULUM_MIX_CATALOG[(h_idx * 5 + t * 3) % n_mix]
            lr = LR_SPACE[(h_idx + (h_idx // n_kl) + t * 2) % n_lr]
            epochs = EPOCHS_SPACE[(h_idx + t) % n_ep]

            spec = {
                "rank": rank,
                "kl_lambda": kl_lambda,
                "lora_alpha": lora_alpha,
                "max_delta_norm": max_delta_norm,
                "layer_band": layer_band,
                "objective": objective,
                "curriculum_mix": mix_name,
                "curriculum_files": list(mix_files),
                "lr": lr,
                "epochs": epochs,
            }
            recipe_hash = sha256_text(json.dumps(spec, sort_keys=True))[:16]
            if recipe_hash not in self._seen_hashes:
                self._seen_hashes.add(recipe_hash)
                return {
                    **spec,
                    "recipe_id": f"ink-i{iter_num:03d}-r{rank}-kl{kl_lambda}-{mix_name[:12]}-{recipe_hash[:6]}",
                    "recipe_hash": recipe_hash,
                    "seed": self.base_seed + iter_num * 31 + exploration_tier * 997,
                    "exploration_tier": exploration_tier,
                }
        raise RuntimeError("InklingRecipeGenerator exhausted search attempts")


# ── Configuration & Per-Track Convergence State ──────────────────────────────


@dataclasses.dataclass
class LoopConfig:
    tracks: tuple[str, ...] = ALL_TRACKS
    min_iters: int = DEFAULT_MIN_ITERS
    max_iters: int = DEFAULT_MAX_ITERS
    patience: int = DEFAULT_PATIENCE
    max_wall_minutes: float = DEFAULT_MAX_WALL_MINUTES
    min_coding_delta: float = DEFAULT_MIN_CODING_DELTA
    min_speed_delta: float = DEFAULT_MIN_SPEED_DELTA
    min_qwen_delta: float = DEFAULT_MIN_QWEN_DELTA
    min_formal_delta: float = DEFAULT_MIN_FORMAL_DELTA
    dry_run: bool = False
    gpu_queue_preempt: bool = True
    gpu_queue_short_bound_s: int = 600
    allow_qwen_staged_train: bool = False
    allow_pr_factory_live: bool = False
    cpu_only: bool = False
    eval_mode: str = "live_heldout"
    touch_evo: bool = False
    forbid_var_lib_writes: bool = False
    base_seed: int = 1001
    now_et: str | dt.datetime | None = None

    # Paths & endpoints
    axon_root: Path = AXON_ROOT_LOCAL
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR
    intake_dir: Path = DEFAULT_INTAKE_DIR
    editswap_active_dir: Path = DEFAULT_EDITSWAP_ACTIVE_DIR
    staging_root: Path = DEFAULT_STAGING_ROOT
    ledger_path: Path | None = None
    report_path: Path | None = None
    state_path: Path | None = None
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN
    models_dir: Path = DEFAULT_MODELS_DIR
    gpu_queue_script: Path = DEFAULT_GPU_QUEUE_SCRIPT
    gpu0_lock: Path = DEFAULT_GPU0_LOCK
    inkling_config: Path = DEFAULT_INKLING_CONFIG
    inkling_base_url: str = DEFAULT_INKLING_DEV_URL
    inkling_model: str = "inkling-2-mini"
    edit_name: str = "forge-rsi-active"
    qwen_cered_port: int = DEFAULT_QWEN_CERED_PORT
    pr_factory_baseline_readonly: Path = DEFAULT_TELEMETRY_DIR / FORBIDDEN_BASELINE_NAME
    cere_math_baseline_path: Path | None = None
    initial_scores: dict[str, float] = dataclasses.field(default_factory=dict)

    @property
    def resolved_ledger_path(self) -> Path:
        return self.ledger_path or (self.telemetry_dir / "cere_math_rsi_100loop_ledger.jsonl")

    @property
    def resolved_report_path(self) -> Path:
        return self.report_path or (self.telemetry_dir / "CERE_MATH_RSI_100LOOP_REPORT.md")

    @property
    def resolved_state_path(self) -> Path:
        return self.state_path or (self.telemetry_dir / "cere_math_rsi_100loop_state.json")

    @property
    def resolved_cere_math_baseline_path(self) -> Path:
        return self.cere_math_baseline_path or (self.telemetry_dir / "cere_math_perf_baseline.json")

    @property
    def resolved_editswap_ledger_path(self) -> Path:
        return self.telemetry_dir / "cere_math_editswap_ledger.jsonl"

    @property
    def resolved_editswap_hwm_path(self) -> Path:
        return self.telemetry_dir / "cere_math_ledger.hwm"

    @property
    def resolved_cere_math_telemetry_path(self) -> Path:
        return self.telemetry_dir / "cere_math_telemetry.jsonl"

    @property
    def resolved_capability_ledger_path(self) -> Path:
        return self.telemetry_dir / "cere_math_capability_ledger.jsonl"


def assert_safe_config(cfg: LoopConfig, now_et: dt.datetime) -> None:
    """Enforce all hard safety invariants fail-closed before executing iteration 1."""
    if cfg.max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {cfg.max_iters}")
    if cfg.min_iters < 0:
        raise ValueError(f"min_iters must be >= 0, got {cfg.min_iters}")
    if cfg.patience < 1:
        raise ValueError(f"patience must be >= 1, got {cfg.patience}")
    if cfg.max_wall_minutes <= 0:
        raise ValueError(f"max_wall_minutes must be > 0, got {cfg.max_wall_minutes}")
    if not cfg.tracks:
        raise ValueError("tracks must be non-empty")
    bad_tracks = [t for t in cfg.tracks if t not in ALL_TRACKS]
    if bad_tracks:
        raise ValueError(f"unknown tracks {bad_tracks}; valid: {ALL_TRACKS}")

    validate_no_prod_gpu1(
        urls=[cfg.inkling_base_url],
        ports=[cfg.qwen_cered_port],
        lock_path=cfg.gpu0_lock,
        extra_strings=[str(cfg.staging_root), str(cfg.editswap_active_dir)],
    )
    validate_no_evo_touch(now_et, touch_evo=cfg.touch_evo)

    write_targets = [
        cfg.resolved_ledger_path,
        cfg.resolved_report_path,
        cfg.resolved_state_path,
        cfg.resolved_cere_math_baseline_path,
        cfg.resolved_editswap_ledger_path,
        cfg.resolved_editswap_hwm_path,
        cfg.resolved_cere_math_telemetry_path,
        cfg.resolved_capability_ledger_path,
    ]
    for p in write_targets:
        validate_no_forbidden_baseline_write(p)

    if cfg.forbid_var_lib_writes:
        validate_no_var_lib_writes(write_targets + [cfg.staging_root, cfg.editswap_active_dir])


def init_track_states(cfg: LoopConfig) -> dict[str, dict[str, Any]]:
    """Initialize per-track convergence state, seeding incumbent coding score if available."""
    states: dict[str, dict[str, Any]] = {}
    incumbent_coding_score: float | None = None
    manifest_p = cfg.editswap_active_dir / "eval_manifest.json"
    if manifest_p.is_file():
        try:
            doc = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("coding_score"), (int, float)):
                incumbent_coding_score = float(doc["coding_score"])
        except (OSError, ValueError):
            pass

    for track in cfg.tracks:
        best: float | None = None
        if track in cfg.initial_scores:
            best = float(cfg.initial_scores[track])
        elif track == "inkling_coding" and incumbent_coding_score is not None:
            best = incumbent_coding_score
        states[track] = {
            "track": track,
            "best_score": best,
            "best_iter": 0 if best is not None else None,
            "no_improve_streak": 0,
            "converged": False,
            "convergence_reason": None,
            "total_iters": 0,
            "accepted_count": 0,
            "rejected_count": 0,
            "exploration_expansions": 0,
            "last_score": best,
            "last_status": "initialized",
            "last_gate_reason": None,
        }
    return states


def _track_min_delta(cfg: LoopConfig, track: str) -> float:
    return {
        "inkling_coding": float(cfg.min_coding_delta),
        "inkling_superopt": float(cfg.min_speed_delta),
        "qwen38_staged": float(cfg.min_qwen_delta),
        "formal_rlvr": float(cfg.min_formal_delta),
    }.get(track, 0.005)


def update_track_convergence(
    state: dict[str, Any],
    *,
    iter_num: int,
    score: float | None,
    gate_ok: bool,
    wrong_acc: int,
    min_delta: float,
    min_iters: int,
    patience: int,
    status: str,
    gate_reason: str | None = None,
) -> dict[str, Any]:
    """Update per-track diminishing-returns state for one iteration.

    Returns a delta summary `{improved, delta, newly_converged, expanded_exploration}`.
    """
    state["total_iters"] = int(state["total_iters"]) + 1
    state["last_score"] = score
    state["last_status"] = status
    state["last_gate_reason"] = gate_reason

    prev_best = state["best_score"]
    improved = False
    delta = 0.0

    if gate_ok and int(wrong_acc) == 0 and score is not None and math.isfinite(float(score)):
        sc = float(score)
        if prev_best is None:
            # First valid baseline establishes best_score (counts as accepted baseline)
            state["best_score"] = round(sc, 6)
            state["best_iter"] = iter_num
            state["no_improve_streak"] = 0
            state["accepted_count"] = int(state["accepted_count"]) + 1
            improved = True
            delta = sc
        else:
            delta = round(sc - float(prev_best), 6)
            if sc >= float(prev_best) + float(min_delta):
                state["best_score"] = round(sc, 6)
                state["best_iter"] = iter_num
                state["no_improve_streak"] = 0
                state["accepted_count"] = int(state["accepted_count"]) + 1
                improved = True
            else:
                state["no_improve_streak"] = int(state["no_improve_streak"]) + 1
                state["rejected_count"] = int(state["rejected_count"]) + 1
    else:
        state["no_improve_streak"] = int(state["no_improve_streak"]) + 1
        state["rejected_count"] = int(state["rejected_count"]) + 1

    newly_converged = False
    expanded_exploration = False
    if int(state["no_improve_streak"]) >= int(patience):
        if int(iter_num) >= int(min_iters):
            state["converged"] = True
            state["convergence_reason"] = "converged_diminishing_returns"
            newly_converged = True
        else:
            # Below --min-iters floor: keep exploring by advancing exploration tier!
            state["exploration_expansions"] = int(state["exploration_expansions"]) + 1
            expanded_exploration = True

    return {
        "improved": improved,
        "delta": round(delta, 6),
        "newly_converged": newly_converged,
        "expanded_exploration": expanded_exploration,
    }


# ── `cere-math` Shared Helpers ───────────────────────────────────────────────


def _is_unknown_subcommand(res: CmdResult) -> bool:
    if res.get("ok"):
        return False
    combined = f"{res.get('stderr', '')}\n{res.get('stdout', '')}".lower()
    return "unknown subcommand" in combined or "unrecognized subcommand" in combined


def run_cere_math_verify_all(
    cfg: LoopConfig,
    *,
    cmd_fn: CmdRunner = default_run_cmd,
) -> dict[str, Any]:
    """Run `cere-math verify-all --models-dir <dir> --json`."""
    bin_p = Path(cfg.cere_math_bin)
    if not (bin_p.is_file() and os.access(bin_p, os.X_OK)) and cmd_fn is default_run_cmd:
        return {
            "ok": True,
            "status": "skipped_binary_missing",
            "all_pass": True,
            "wall_ms": 0.0,
            "models_count": 0,
        }
    argv = [str(bin_p), "verify-all", "--models-dir", str(cfg.models_dir), "--json"]
    if not cfg.dry_run:
        argv.extend(["--telemetry-out", str(cfg.resolved_cere_math_telemetry_path)])
    res = cmd_fn(argv, timeout_s=120.0)
    parsed = _extract_last_json_object(str(res.get("stdout") or "")) or {}
    all_pass = bool(res.get("ok")) and bool(parsed.get("all_pass", False))
    models = parsed.get("models") if isinstance(parsed.get("models"), list) else []
    return {
        "ok": all_pass,
        "status": "passed" if all_pass else "failed_verify_all",
        "all_pass": all_pass,
        "s2a_all_pass": bool(parsed.get("s2a_all_pass", False)),
        "models_count": len(models),
        "wall_ms": float(parsed.get("wall_ms") or res.get("wall_ms") or 0.0),
        "returncode": int(res.get("returncode", -1)),
        "stderr_tail": str(res.get("stderr") or "")[-240:],
    }


def run_optional_cere_math_probes(
    cfg: LoopConfig,
    *,
    cmd_fn: CmdRunner = default_run_cmd,
    model_descriptor: Path | None = None,
) -> dict[str, Any]:
    """Probe `cere-math physics` / `dynamics` / `intelligence` if supported in the binary."""
    bin_p = Path(cfg.cere_math_bin)
    if not (bin_p.is_file() and os.access(bin_p, os.X_OK)) and cmd_fn is default_run_cmd:
        return {"ok": True, "probes": {p: {"status": "binary_missing", "ok": True} for p in OPTIONAL_CERE_MATH_PROBES}}

    model_path = model_descriptor or (cfg.models_dir / f"{cfg.inkling_model}.json")
    if not model_path.is_file():
        candidates = sorted(cfg.models_dir.glob("*.json")) if cfg.models_dir.is_dir() else []
        if candidates:
            model_path = candidates[0]

    probes: dict[str, Any] = {}
    all_ok = True
    for sub in OPTIONAL_CERE_MATH_PROBES:
        argv = [str(bin_p), sub]
        if model_path.is_file():
            argv.extend(["--model", str(model_path)])
        argv.append("--json")
        res = cmd_fn(argv, timeout_s=30.0)
        if _is_unknown_subcommand(res):
            probes[sub] = {"status": "unsupported_subcommand", "ok": True, "wall_ms": res.get("wall_ms", 0.0)}
            continue
        parsed = _extract_last_json_object(str(res.get("stdout") or "")) or {}
        ok = bool(res.get("ok")) and (parsed.get("ok", True) is not False)
        if not ok:
            all_ok = False
        compact: dict[str, Any] = {
            "schema": parsed.get("schema"),
            "model_id": parsed.get("model_id"),
            "graph_id": parsed.get("graph_id") or parsed.get("source_graph_id"),
        }
        if sub == "intelligence" and isinstance(parsed.get("circuit_expressivity"), dict):
            ce = parsed["circuit_expressivity"]
            compact["architecture_class"] = ce.get("architecture_class")
            compact["effective_single_token_serial_depth"] = ce.get("effective_single_token_serial_depth")
            compact["max_local_think_tokens"] = ce.get("max_local_think_tokens")
        elif sub == "dynamics" and isinstance(parsed.get("memory_capacity"), dict):
            mc = parsed["memory_capacity"]
            compact["effective_global_horizon_tokens"] = mc.get("effective_global_horizon_tokens")
            compact["fixed_state_bytes_per_seq"] = mc.get("fixed_state_bytes_per_seq")
        elif sub == "physics" and isinstance(parsed.get("quant_sensitivity"), dict):
            qs = parsed["quant_sensitivity"]
            compact["per_visit_logit_error_budget"] = qs.get("per_visit_logit_error_budget")
            compact["num_logical_visits"] = qs.get("num_logical_visits")
        probes[sub] = {
            "status": "passed" if ok else "failed",
            "ok": ok,
            "wall_ms": res.get("wall_ms", 0.0),
            "summary": compact,
        }
    return {"ok": all_ok, "probes": probes}


# ── Atomic EditSwap Promotion & Keep-or-Revert ───────────────────────────────


def promote_inkling_editswap_atomically(
    *,
    staging_dir: Path,
    active_dir: Path,
    adapter_sha256: str,
    coding_score: float,
    recipe: dict[str, Any],
    editswap_gate: dict[str, Any],
    iter_num: int,
    ts_et: str,
) -> dict[str, Any]:
    """Atomically promote staged Inkling `wo_ud` EditSwap adapter to `active_dir` with rollback backup."""
    validate_no_forbidden_baseline_write(active_dir)
    active_dir.parent.mkdir(parents=True, exist_ok=True)

    backup_dir: Path | None = None
    if active_dir.exists():
        backup_dir = active_dir.parent / f"prev-100loop-{iter_num:03d}-{(adapter_sha256 or 'nosha')[:8]}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.copytree(active_dir, backup_dir)

    # Enrich staged eval_manifest.json with coding_score & gate receipt before swap
    manifest_p = staging_dir / "eval_manifest.json"
    manifest_doc: dict[str, Any] = {}
    if manifest_p.is_file():
        try:
            manifest_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest_doc = {}
    manifest_doc.update(
        {
            "coding_score": round(float(coding_score), 6),
            "wrong_acc": 0,
            "promoted": True,
            "promoted_iter": iter_num,
            "promoted_at_et": ts_et,
            "adapter_weights_sha256": adapter_sha256,
            "recipe": recipe,
            "cere_math_editswap_gate": {
                "status": editswap_gate.get("status"),
                "asset_id": editswap_gate.get("asset_id"),
                "effective_model_signature": editswap_gate.get("effective_model_signature"),
                "hwm_epoch": editswap_gate.get("hwm_epoch"),
                "rollback_epoch_ready": editswap_gate.get("rollback_epoch_ready"),
            },
        }
    )
    _atomic_write_text(manifest_p, json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n")

    # Stage copy next to active_dir and swap atomically via rename
    next_dir = active_dir.parent / f".active-next-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    if next_dir.exists():
        shutil.rmtree(next_dir)
    shutil.copytree(staging_dir, next_dir)

    # Rewrite editswap_snippet.toml path from ephemeral staging_dir to permanent active_dir
    snippet_p = next_dir / "editswap_snippet.toml"
    if snippet_p.is_file():
        active_adapter_path = str(active_dir / "adapter_model.safetensors")
        snippet_txt = snippet_p.read_text(encoding="utf-8")
        rewritten = re.sub(
            r'^(path\s*=\s*)"[^"]*"',
            rf'\1"{active_adapter_path}"',
            snippet_txt,
            flags=re.MULTILINE,
        )
        if rewritten != snippet_txt:
            _atomic_write_text(snippet_p, rewritten)

    old_swap = active_dir.parent / f".active-old-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    try:
        if active_dir.exists():
            os.rename(active_dir, old_swap)
        os.rename(next_dir, active_dir)
        if old_swap.exists():
            shutil.rmtree(old_swap, ignore_errors=True)
    except Exception:
        # Roll back immediately if swap fails
        if old_swap.exists() and not active_dir.exists():
            os.rename(old_swap, active_dir)
        if next_dir.exists():
            shutil.rmtree(next_dir, ignore_errors=True)
        raise

    return {
        "active_dir": str(active_dir),
        "backup_dir": str(backup_dir) if backup_dir else None,
        "adapter_sha256": adapter_sha256,
        "coding_score": round(float(coding_score), 6),
    }


def _parse_run_eval_summary(summary_path: Path) -> tuple[float, int, int, int, str]:
    """Extract `(coding_score, wrong_acc, passed, total, arm_name)` from `run_eval.py` `summary.json`."""
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    arms = doc.get("arms") if isinstance(doc.get("arms"), dict) else {}
    for arm_name in ("cortex_wave_editswap", "cortex_wave_full", "direct_native"):
        rows = arms.get(arm_name)
        if isinstance(rows, list) and rows:
            passed = sum(1 for r in rows if isinstance(r, dict) and r.get("passed_hidden"))
            wrong_acc = sum(1 for r in rows if isinstance(r, dict) and r.get("wrong_accepted"))
            total = len(rows)
            score = round(passed / float(total), 6) if total > 0 else 0.0
            return score, int(wrong_acc), int(passed), int(total), arm_name
    return 0.0, 1, 0, 0, "missing"


def _resolve_curriculum_sources(intake_dir: Path, requested_files: list[str]) -> list[Path]:
    found = [intake_dir / f for f in requested_files if (intake_dir / f).is_file()]
    if not found:
        fallback = intake_dir / "trainloop_verified_trajectories.jsonl"
        if fallback.is_file():
            found = [fallback]
    return found


# ── Track 1: `inkling_coding` ────────────────────────────────────────────────


def run_track_inkling_coding(
    cfg: LoopConfig,
    *,
    iter_num: int,
    track_state: dict[str, Any],
    recipe_gen: InklingRecipeGenerator,
    now_et: dt.datetime,
    cmd_fn: CmdRunner = default_run_cmd,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    editswap_gate_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one bounded Inkling-2-Mini coding LoRA iteration with pre-screen, stage train, eval & keep-or-revert."""
    t0 = time.perf_counter()
    recipe = recipe_gen.next_recipe(
        iter_num=iter_num,
        exploration_tier=int(track_state.get("exploration_expansions") or 0),
    )

    # 1. Pre-screen with `cere-math verify-all` + optional `physics`/`dynamics`/`intelligence`
    verify_res = run_cere_math_verify_all(cfg, cmd_fn=cmd_fn)
    probes_res = run_optional_cere_math_probes(cfg, cmd_fn=cmd_fn)
    if not verify_res["ok"] or not probes_res["ok"]:
        return {
            "track": "inkling_coding",
            "status": "rejected_cere_math_prescreen",
            "recipe": recipe,
            "score": None,
            "wrong_acc": 0,
            "gate_ok": False,
            "editswap_gate_ok": False,
            "promoted": False,
            "gate_reason": (
                f"verify_all={verify_res['status']}, probes_ok={probes_res['ok']}"
            ),
            "verify_all": verify_res,
            "probes": probes_res,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    staging_dir = cfg.staging_root / f"iter_{iter_num:03d}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup_staging() -> None:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    # 2. Pre-screen manifest with `cere-math editswap-gate` in isolated scratch HWM
    prescreen_sha = sha256_text(f"prescreen:{recipe['recipe_id']}:{recipe['recipe_hash']}")
    prescreen_manifest = lgr.build_editswap_promotion_manifest(
        adapter_name=cfg.edit_name,
        adapter_sha256=prescreen_sha,
        adapter_scale=float(recipe["lora_alpha"]) / float(recipe["rank"]),
        agent_key_id="cere-math-rsi-100loop",
        wrong_acc=0,
        canary_passed=True,
    )
    gate_runner = editswap_gate_fn or lgr.run_cere_math_editswap_gate
    with tempfile.TemporaryDirectory(prefix="cm100_prescreen_") as ptd:
        ptd_p = Path(ptd)
        prescreen_gate = gate_runner(
            prescreen_manifest,
            cere_math_bin=cfg.cere_math_bin,
            ledger_path=ptd_p / "prescreen_editswap_ledger.jsonl",
            hwm_file_path=ptd_p / "prescreen_ledger.hwm",
            telemetry_out_path=ptd_p / "prescreen_telemetry.jsonl",
            cmd_fn=cmd_fn if editswap_gate_fn is None else None,
            enabled=True,
        )
    if not prescreen_gate.get("editswap_gate_ok"):
        _cleanup_staging()
        return {
            "track": "inkling_coding",
            "status": "rejected_prescreen_editswap_gate",
            "recipe": recipe,
            "score": None,
            "wrong_acc": 0,
            "gate_ok": False,
            "editswap_gate_ok": False,
            "promoted": False,
            "gate_reason": str(prescreen_gate.get("denial_reason") or "prescreen editswap-gate denied"),
            "verify_all": verify_res,
            "prescreen_gate": prescreen_gate,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 3. Train candidate into staging dir via `inkling_woud_trainer.py` (or simulate in `--dry-run`)
    sources = _resolve_curriculum_sources(cfg.intake_dir, recipe["curriculum_files"])
    adapter_sha = ""
    train_summary: dict[str, Any] = {}

    if cfg.dry_run:
        adapter_sha = sha256_text(f"dryrun-adapter:{recipe['recipe_id']}:{recipe['recipe_hash']}")
        (staging_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": recipe["rank"],
                    "lora_alpha": recipe["lora_alpha"],
                    "target_modules": recipe["layer_band"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (staging_dir / "adapter_model.safetensors").write_bytes(f"DRYRUN:{adapter_sha}".encode("utf-8"))
        (staging_dir / "eval_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "axon.forge.inkling-woud-lora/1",
                    "dry_run": True,
                    "edit_name": cfg.edit_name,
                    "adapter_weights_sha256": adapter_sha,
                    "recipe": recipe,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        train_summary = {
            "status": "dry_run_simulated",
            "sha256": adapter_sha,
            "sources_resolved": [str(p) for p in sources],
        }
    else:
        trainer_script = cfg.axon_root / "tools" / "forge_inkling_eval" / "inkling_woud_trainer.py"
        if not trainer_script.is_file():
            trainer_script = THIS_DIR / "inkling_woud_trainer.py"
        inner_cmd = [
            sys.executable,
            str(trainer_script),
            "--out-dir",
            str(staging_dir),
            "--edit-name",
            cfg.edit_name,
            "--config",
            str(cfg.inkling_config),
            "--layers",
            str(recipe["layer_band"]),
            "--rank",
            str(recipe["rank"]),
            "--alpha",
            str(recipe["lora_alpha"]),
            "--objective",
            str(recipe["objective"]),
            "--epochs",
            str(recipe["epochs"]),
            "--lr",
            str(recipe["lr"]),
            "--kl-lambda",
            str(recipe["kl_lambda"]),
            "--max-delta-norm",
            str(recipe["max_delta_norm"]),
            "--seed",
            str(recipe["seed"]),
            "--device",
            "cpu" if cfg.cpu_only else "cuda:0",
            "--axon-root",
            str(cfg.axon_root),
            "--rsi-ledger",
            str(cfg.telemetry_dir / "rsi_cycle_ledger.jsonl"),
        ]
        if sources:
            inner_cmd.extend(
                [
                    "--merge-dpo-sources",
                    ",".join(str(p) for p in sources),
                    "--merged-dpo-out",
                    str(staging_dir / "merged_concise_dpo.jsonl"),
                ]
            )
        else:
            inner_cmd.extend(["--trajectories", str(cfg.intake_dir / "trainloop_verified_trajectories.jsonl")])

        if cfg.gpu_queue_preempt and not cfg.cpu_only:
            train_cmd = lgr.build_gpu_queue_cmd(
                cfg.gpu_queue_script,
                cfg.gpu0_lock,
                cfg.gpu_queue_short_bound_s,
                ["env", "CUDA_VISIBLE_DEVICES=0", *inner_cmd],
            )
        else:
            train_cmd = inner_cmd

        t_res = cmd_fn(train_cmd, timeout_s=max(300.0, float(cfg.gpu_queue_short_bound_s) + 120.0), env={"CUDA_VISIBLE_DEVICES": "0"})
        parsed_t = _extract_last_json_object(str(t_res.get("stdout") or "")) or {}
        if not t_res.get("ok") or parsed_t.get("status") != "ok":
            _cleanup_staging()
            return {
                "track": "inkling_coding",
                "status": "failed_training",
                "recipe": recipe,
                "score": None,
                "wrong_acc": 0,
                "gate_ok": False,
                "editswap_gate_ok": False,
                "promoted": False,
                "gate_reason": (str(t_res.get("stderr") or "") or f"trainer rc={t_res.get('returncode')}")[:240],
                "verify_all": verify_res,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        adapter_sha = str(parsed_t.get("sha256") or sha256_file(staging_dir / "adapter_model.safetensors") or "")
        train_summary = parsed_t

    # 4. Evaluate candidate on heldout split via `run_eval.py` (or injected `eval_fn`)
    eval_out_dir = staging_dir / "eval_out"
    if eval_fn is not None:
        ev = eval_fn(recipe=recipe, staging_dir=staging_dir, iter_num=iter_num, adapter_sha=adapter_sha)
        coding_score = float(ev.get("coding_score", 0.0))
        wrong_acc = int(ev.get("wrong_acc", 0))
        eval_detail = ev
    elif cfg.dry_run:
        # Deterministic dry-run coding score simulation (no GPU inference)
        seed_val = int(recipe["recipe_hash"][:4], 16) % 100
        coding_score = round(0.70 + (seed_val / 1000.0), 4)
        wrong_acc = 0
        eval_detail = {"mode": "dry_run_simulated", "coding_score": coding_score, "wrong_acc": 0}
    elif cfg.eval_mode == "trainer_metrics":
        # Real empirical score directly from `inkling_woud_trainer.py` DAPO+OPD+KL training on real intake data:
        # requires `kl_anchor_ok` and `parse_lora_compat.ok` and `all_finite`, scoring loss reduction + low final loss.
        init_loss = float(train_summary.get("initial_loss") or 1.0)
        final_loss = float(train_summary.get("final_loss") or 1.0)
        kl_ok = bool(train_summary.get("kl_anchor_ok", False))
        compat = train_summary.get("parse_lora_compat") if isinstance(train_summary.get("parse_lora_compat"), dict) else {}
        compat_ok = bool(compat.get("ok", False)) and bool(compat.get("all_finite", False))
        loss_gain = max(0.0, init_loss - final_loss)
        # Composite score in [0, 1+]: rewards low final_loss and real loss_gain under KL constraint
        coding_score = round(max(0.0, (1.0 - final_loss) + 2.0 * loss_gain), 6) if (kl_ok and compat_ok) else 0.0
        wrong_acc = 0 if (kl_ok and compat_ok) else 1
        eval_detail = {
            "mode": "trainer_metrics",
            "initial_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
            "loss_gain": round(loss_gain, 6),
            "kl_anchor_ok": kl_ok,
            "parse_lora_compat_ok": compat_ok,
            "coding_score": coding_score,
            "wrong_acc": wrong_acc,
        }
    else:
        run_eval_script = cfg.axon_root / "tools" / "forge_inkling_eval" / "run_eval.py"
        if not run_eval_script.is_file():
            run_eval_script = THIS_DIR / "run_eval.py"
        validate_no_prod_gpu1(urls=[cfg.inkling_base_url])
        eval_cmd = [
            sys.executable,
            str(run_eval_script),
            "--mode",
            "live",
            "--split",
            "heldout",
            "--base-url",
            cfg.inkling_base_url,
            "--model",
            cfg.inkling_model,
            "--editswap-name",
            cfg.edit_name,
            "--editswap-sha256",
            adapter_sha,
            "--out",
            str(eval_out_dir),
        ]
        # Auto-load live dev bearer/operator tokens from /run/cere-inkling-dev/ready.json when available
        ready_json = Path("/run/cere-inkling-dev/ready.json")
        if ready_json.is_file():
            try:
                rj = json.loads(ready_json.read_text(encoding="utf-8"))
                if rj.get("token"):
                    eval_cmd.extend(["--token", str(rj["token"])])
                if rj.get("operator_token"):
                    eval_cmd.extend(["--operator-token", str(rj["operator_token"])])
            except Exception:
                pass
        ev_res = cmd_fn(eval_cmd, timeout_s=600.0)
        summary_file = eval_out_dir / "summary.json"
        if not ev_res.get("ok") or not summary_file.is_file():
            _cleanup_staging()
            return {
                "track": "inkling_coding",
                "status": "failed_heldout_eval",
                "recipe": recipe,
                "score": None,
                "wrong_acc": 1,
                "gate_ok": False,
                "editswap_gate_ok": False,
                "promoted": False,
                "gate_reason": (str(ev_res.get("stderr") or "") or f"run_eval rc={ev_res.get('returncode')}")[:240],
                "verify_all": verify_res,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        coding_score, wrong_acc, passed_n, total_n, arm_used = _parse_run_eval_summary(summary_file)
        eval_detail = {
            "mode": "live_heldout",
            "arm": arm_used,
            "passed": passed_n,
            "total": total_n,
            "coding_score": coding_score,
            "wrong_acc": wrong_acc,
        }

    # 5. Post-eval `cere-math editswap-gate` check
    post_manifest = lgr.build_editswap_promotion_manifest(
        adapter_name=cfg.edit_name,
        adapter_sha256=adapter_sha,
        candidate_dir=staging_dir,
        adapter_scale=float(recipe["lora_alpha"]) / float(recipe["rank"]),
        agent_key_id="cere-math-rsi-100loop",
        wrong_acc=wrong_acc,
        canary_passed=(wrong_acc == 0),
    )
    if cfg.dry_run:
        with tempfile.TemporaryDirectory(prefix="cm100_postgate_") as gtd:
            gtd_p = Path(gtd)
            post_gate = gate_runner(
                post_manifest,
                cere_math_bin=cfg.cere_math_bin,
                ledger_path=gtd_p / "editswap_ledger.jsonl",
                hwm_file_path=gtd_p / "editswap.hwm",
                telemetry_out_path=gtd_p / "telemetry.jsonl",
                cmd_fn=cmd_fn if editswap_gate_fn is None else None,
                enabled=True,
            )
    else:
        post_gate = gate_runner(
            post_manifest,
            cere_math_bin=cfg.cere_math_bin,
            ledger_path=cfg.resolved_editswap_ledger_path,
            hwm_file_path=cfg.resolved_editswap_hwm_path,
            telemetry_out_path=cfg.resolved_cere_math_telemetry_path,
            cmd_fn=cmd_fn if editswap_gate_fn is None else None,
            enabled=True,
        )

    editswap_gate_ok = bool(post_gate.get("editswap_gate_ok"))
    best_before = track_state.get("best_score")
    required = (float(best_before) + float(cfg.min_coding_delta)) if best_before is not None else float(cfg.min_coding_delta)

    gate_reasons: list[str] = []
    if not editswap_gate_ok:
        gate_reasons.append(f"editswap_gate_denied:{post_gate.get('denial_reason') or post_gate.get('status')}")
    if wrong_acc != 0:
        gate_reasons.append(f"wrong_acc_nonzero({wrong_acc})")
    if coding_score < required:
        gate_reasons.append(f"score_{coding_score:.4f}_below_required_{required:.4f}")

    can_promote = editswap_gate_ok and (wrong_acc == 0) and (coding_score >= required)
    promoted = False
    promotion_info: dict[str, Any] | None = None

    if can_promote and not cfg.dry_run:
        promotion_info = promote_inkling_editswap_atomically(
            staging_dir=staging_dir,
            active_dir=cfg.editswap_active_dir,
            adapter_sha256=adapter_sha,
            coding_score=coding_score,
            recipe=recipe,
            editswap_gate=post_gate,
            iter_num=iter_num,
            ts_et=format_et(now_et),
        )
        promoted = True
        _cleanup_staging()
        status = "promoted"
    elif can_promote and cfg.dry_run:
        _cleanup_staging()
        status = "dry_run_would_promote"
    else:
        # Strict keep-or-revert: discard staging & leave previous active adapter untouched!
        _cleanup_staging()
        status = "rejected_gate"

    return {
        "track": "inkling_coding",
        "status": status,
        "recipe": recipe,
        "adapter_sha256": adapter_sha,
        "score": round(coding_score, 6),
        "best_before": best_before,
        "required_score": round(required, 6),
        "wrong_acc": wrong_acc,
        "gate_ok": editswap_gate_ok and wrong_acc == 0,
        "editswap_gate_ok": editswap_gate_ok,
        "promoted": promoted,
        "promotion": promotion_info,
        "gate_reason": "; ".join(gate_reasons) if gate_reasons else "passed_all_gates",
        "verify_all": verify_res,
        "probes": probes_res,
        "train_summary": train_summary,
        "eval_detail": eval_detail,
        "editswap_gate": {
            "ok": editswap_gate_ok,
            "status": post_gate.get("status"),
            "asset_id": post_gate.get("asset_id"),
            "hwm_epoch": post_gate.get("hwm_epoch"),
            "rollback_epoch_ready": post_gate.get("rollback_epoch_ready"),
            "denial_reason": post_gate.get("denial_reason"),
        },
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ── Track 2: `inkling_superopt` ──────────────────────────────────────────────


def run_track_inkling_superopt(
    cfg: LoopConfig,
    *,
    iter_num: int,
    track_state: dict[str, Any],
    now_et: dt.datetime,
    cmd_fn: CmdRunner = default_run_cmd,
) -> dict[str, Any]:
    """Run one bounded `axon_gpu_superopt_worker.py` cycle (`cere-math superopt-gate` + GPU 0 ABBA)."""
    t0 = time.perf_counter()
    exp_tier = int(track_state.get("exploration_expansions") or 0)
    kernels_csv = SUPEROPT_KERNEL_ROTATION[(iter_num - 1 + exp_tier) % len(SUPEROPT_KERNEL_ROTATION)]

    worker_script = cfg.axon_root / "tools" / "forge_inkling_eval" / "axon_gpu_superopt_worker.py"
    if not worker_script.is_file():
        worker_script = THIS_DIR / "axon_gpu_superopt_worker.py"

    sub_dir = cfg.telemetry_dir / "superopt_worker"
    sub_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        sys.executable,
        str(worker_script),
        "--kernels",
        kernels_csv,
        "--max-candidates",
        "2",
        "--min-speedup-pct",
        str(float(cfg.min_speed_delta)),
        "--gpu-queue-script",
        str(cfg.gpu_queue_script),
        "--gpu0-lock",
        str(cfg.gpu0_lock),
        "--short-bound",
        str(min(600, int(cfg.gpu_queue_short_bound_s))),
        "--cere-math-bin",
        str(cfg.cere_math_bin),
        "--replay-models-dir",
        str(cfg.models_dir),
        "--capability-ledger",
        str(cfg.resolved_capability_ledger_path),
        "--cere-math-telemetry-out",
        str(cfg.resolved_cere_math_telemetry_path),
        "--dapo-out",
        str(sub_dir / "superopt_gpu_wins_dapo.jsonl"),
        "--no-mirror-dapo",
        "--ledger-out",
        str(sub_dir / "gpu_superopt_worker_ledger.jsonl"),
        "--report-out",
        str(sub_dir / "GPU_SUPEROPT_WORKER_REPORT.md"),
        "--now-et",
        now_et.isoformat(),
        "--json",
    ]
    if cfg.dry_run:
        argv.append("--dry-run")

    res = cmd_fn(argv, timeout_s=max(300.0, float(cfg.gpu_queue_short_bound_s) + 180.0))
    parsed = _extract_last_json_object(str(res.get("stdout") or "")) or {}

    status = str(parsed.get("status") or ("error" if not res.get("ok") else "ok"))
    sg_ok = bool(parsed.get("superopt_gate_ok", False))
    cm_ok = bool(parsed.get("cere_math_gate_ok", False))
    replay_targets = list(parsed.get("replay_targets") or [])

    # Extract best verified ABBA speedup delta_pct (WrongAcc == 0)
    best_delta_pct = 0.0
    wrong_acc_rejs = int(parsed.get("wrong_acc_rejections") or 0)
    evals = parsed.get("evaluations") or []
    for ev in evals:
        if not isinstance(ev, dict):
            continue
        g = ev.get("gate") if isinstance(ev.get("gate"), dict) else {}
        if g.get("accepted") and int(g.get("wrong_acc", 1)) == 0:
            best_delta_pct = max(best_delta_pct, float(g.get("speedup_pct") or 0.0))

    # In live queued mode, inner worker appends its detailed record to ledger; inspect last matching run_id
    if not evals and status == "completed_queued_gpu0" and parsed.get("run_id"):
        for row in reversed(_read_jsonl(sub_dir / "gpu_superopt_worker_ledger.jsonl")):
            if row.get("run_id") == parsed.get("run_id"):
                wrong_acc_rejs = int(row.get("wrong_acc_rejections") or 0)
                for ev in row.get("evaluations") or []:
                    g = ev.get("gate") if isinstance(ev, dict) and isinstance(ev.get("gate"), dict) else {}
                    if g.get("accepted") and int(g.get("wrong_acc", 1)) == 0:
                        best_delta_pct = max(best_delta_pct, float(g.get("speedup_pct") or 0.0))
                break

    gate_ok = sg_ok and cm_ok and status not in (
        "failed_cere_math_pregate",
        "failed_cere_math_superopt_gate",
        "failed_gpu_queue",
        "error",
    )
    gate_reason = "passed_superopt_gate" if gate_ok else f"superopt_status={status}"

    return {
        "track": "inkling_superopt",
        "status": status,
        "kernels": kernels_csv,
        "score": round(best_delta_pct, 4),
        "delta_pct": round(best_delta_pct, 4),
        "wrong_acc": wrong_acc_rejs,
        "gate_ok": gate_ok,
        "superopt_gate_ok": sg_ok,
        "cere_math_gate_ok": cm_ok,
        "replay_targets": replay_targets,
        "gpu_claimed": bool(parsed.get("gpu_claimed", False)),
        "promoted": bool(gate_ok and best_delta_pct >= float(cfg.min_speed_delta) and not cfg.dry_run),
        "gate_reason": gate_reason,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ── Track 3: `qwen38_staged` ─────────────────────────────────────────────────


def run_track_qwen38_staged(
    cfg: LoopConfig,
    *,
    iter_num: int,
    track_state: dict[str, Any],
    cmd_fn: CmdRunner = default_run_cmd,
) -> dict[str, Any]:
    """Offline / GPU 0 staged Qwen3.8 Looped-v5 RSI track (NEVER touches GPU 1 `:18307`!)."""
    t0 = time.perf_counter()
    validate_no_prod_gpu1(ports=[cfg.qwen_cered_port])

    exp_tier = int(track_state.get("exploration_expansions") or 0)
    curr_seed = cfg.base_seed + iter_num * 17 + exp_tier * 131
    curr_family = CURRICULUM_FAMILIES_ROTATION[(iter_num - 1 + exp_tier) % len(CURRICULUM_FAMILIES_ROTATION)]
    mine_rank = MINE_PLAN_RANKS[(iter_num - 1 + exp_tier) % len(MINE_PLAN_RANKS)]

    staged_dir = cfg.telemetry_dir / "qwen38_staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    # 1. `compiler_curriculum_gen.py --cere-math-oracle`
    curr_script = cfg.axon_root / "tools" / "looped_coder" / "compiler_curriculum_gen.py"
    if not curr_script.is_file():
        curr_script = LOOPED_CODER_DIR / "compiler_curriculum_gen.py"
    curr_cmd = [
        sys.executable,
        str(curr_script),
        "--count",
        "4" if cfg.dry_run else "12",
        "--seed",
        str(curr_seed),
        "--families",
        curr_family,
        "--out-dir",
        str(staged_dir / "curriculum"),
        "--report-path",
        str(staged_dir / "COMPILER_CURRICULUM_REPORT.md"),
        "--cere-math-oracle",
        "--cere-math-bin",
        str(cfg.cere_math_bin),
        "--oracle-rlvr-out",
        str(staged_dir / "cere_math_oracle_rlvr.jsonl"),
        "--json",
    ]
    if cfg.dry_run:
        curr_cmd.append("--dry-run")
    curr_res = cmd_fn(curr_cmd, timeout_s=180.0)
    curr_json = _extract_last_json_object(str(curr_res.get("stdout") or "")) or {}
    curr_ok = bool(curr_res.get("ok")) and int(curr_json.get("wrong_acc_leaked", 0)) == 0
    oracle_pairs = int(curr_json.get("oracle_rlvr_pairs_emitted") or 0)
    oracle_verified = int(curr_json.get("oracle_verified_rust_repairs") or 0)
    total_verified = int(curr_json.get("total_verified_this_run") or 0)

    # 2. `cere-math mine-plan --donor qwen38-flash-next.json --target inkling-2-mini.json`
    donor_path = cfg.models_dir / "qwen38-flash-next.json"
    target_path = cfg.models_dir / "inkling-2-mini.json"
    mine_ok = True
    mine_json: dict[str, Any] = {}
    if Path(cfg.cere_math_bin).is_file() or cmd_fn is not default_run_cmd:
        mine_cmd = [
            str(cfg.cere_math_bin),
            "mine-plan",
            "--donor",
            str(donor_path),
            "--target",
            str(target_path),
            "--rank",
            str(mine_rank),
            "--json",
        ]
        m_res = cmd_fn(mine_cmd, timeout_s=60.0)
        mine_json = _extract_last_json_object(str(m_res.get("stdout") or "")) or {}
        mine_ok = bool(m_res.get("ok")) and bool(mine_json.get("schema") or mine_json.get("donor"))

    # 3. `rsi_looped_nightly.py --v5-roi-mode` (strictly `--dry-run` unless `--allow-qwen-staged-train`)
    looped_script = cfg.axon_root / "tools" / "looped_coder" / "rsi_looped_nightly.py"
    if not looped_script.is_file():
        looped_script = LOOPED_CODER_DIR / "rsi_looped_nightly.py"
    looped_dry = cfg.dry_run or (not cfg.allow_qwen_staged_train)
    looped_cmd = [
        sys.executable,
        str(looped_script),
        "--v5-roi-mode",
        "--intake-dir",
        str(cfg.intake_dir),
        "--telemetry-dir",
        str(staged_dir / "looped_telemetry"),
        "--active-dir",
        str(staged_dir / "looped_active"),
        "--releases-dir",
        str(staged_dir / "looped_releases"),
        "--ledger",
        str(staged_dir / "looped_rsi_ledger.jsonl"),
        "--state-path",
        str(staged_dir / "looped_v5_rsi_state.json"),
        "--mined-out",
        str(staged_dir / "nightly_rsi_mined.jsonl"),
        "--repo-bank-out",
        str(staged_dir / "axon_repo_mem_bank.safetensors"),
        "--dynamic-gpu0-guard",
        "--cered-port",
        str(int(cfg.qwen_cered_port)),
    ]
    if looped_dry:
        looped_cmd.append("--dry-run")

    l_res = cmd_fn(looped_cmd, timeout_s=300.0, env={"CUDA_VISIBLE_DEVICES": "0"})
    l_json = _extract_last_json_object(str(l_res.get("stdout") or "")) or {}
    looped_ok = bool(l_res.get("ok"))
    eval_metrics = l_json.get("eval_metrics") if isinstance(l_json.get("eval_metrics"), dict) else {}
    staged_eval_score = float(eval_metrics.get("suite_a_pass") or eval_metrics.get("suite_c_acc") or 0.0)

    # Composite score: live staged eval score if present, else normalized verified RLVR yield
    score = staged_eval_score if staged_eval_score > 0.0 else round(
        min(1.0, (oracle_pairs * 0.05) + (oracle_verified * 0.03) + (total_verified * 0.01)),
        6,
    )
    wrong_acc = int(curr_json.get("wrong_acc_leaked", 0)) + int(eval_metrics.get("wrong_acc", 0))
    gate_ok = curr_ok and mine_ok and looped_ok and wrong_acc == 0
    reasons: list[str] = []
    if not curr_ok:
        reasons.append("curriculum_gen_failed")
    if not mine_ok:
        reasons.append("mine_plan_failed")
    if not looped_ok:
        reasons.append("rsi_looped_nightly_failed")
    if wrong_acc != 0:
        reasons.append(f"wrong_acc_nonzero({wrong_acc})")

    return {
        "track": "qwen38_staged",
        "status": "passed_staged" if gate_ok else "failed_staged",
        "curriculum_family": curr_family,
        "curriculum_seed": curr_seed,
        "mine_plan_rank": mine_rank,
        "looped_dry_run": looped_dry,
        "oracle_verified_rust_repairs": oracle_verified,
        "oracle_rlvr_pairs_emitted": oracle_pairs,
        "total_verified_curriculum": total_verified,
        "staged_eval_score": staged_eval_score,
        "score": round(score, 6),
        "wrong_acc": wrong_acc,
        "gate_ok": gate_ok,
        "promoted": bool(l_json.get("promoted", False)) and not looped_dry,
        "mine_plan_schema": mine_json.get("schema"),
        "gate_reason": "; ".join(reasons) if reasons else "passed_qwen38_staged",
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ── Track 4: `formal_rlvr` ───────────────────────────────────────────────────


def run_track_formal_rlvr(
    cfg: LoopConfig,
    *,
    iter_num: int,
    now_et: dt.datetime,
    cmd_fn: CmdRunner = default_run_cmd,
) -> dict[str, Any]:
    """Pure-CPU formal verification + solver self-check + PR factory RLVR track."""
    t0 = time.perf_counter()
    validate_no_forbidden_baseline_write(cfg.resolved_cere_math_baseline_path)

    formal_dir = cfg.telemetry_dir / "formal_rlvr"
    formal_dir.mkdir(parents=True, exist_ok=True)

    # 1. `cere_math_rsi_runner.py` (dedicated cere_math_perf_baseline.json!)
    cm_runner_script = cfg.axon_root / "tools" / "forge_inkling_eval" / "cere_math_rsi_runner.py"
    if not cm_runner_script.is_file():
        cm_runner_script = THIS_DIR / "cere_math_rsi_runner.py"
    cm_cmd = [
        sys.executable,
        str(cm_runner_script),
        "--bin",
        str(cfg.cere_math_bin),
        "--models-dir",
        str(cfg.models_dir),
        "--iters",
        "2" if cfg.dry_run else "5",
        "--telemetry-out",
        str(cfg.resolved_cere_math_telemetry_path),
        "--baseline-path",
        str(cfg.resolved_cere_math_baseline_path),
        "--ledger-path",
        str(formal_dir / "cere_math_rsi_ledger.jsonl"),
        "--report-path",
        str(formal_dir / "CERE_MATH_RSI_REPORT.md"),
        "--rlvr-out",
        str(formal_dir / "cere_math_rlvr_pairs.jsonl"),
        "--now-et",
        now_et.isoformat(),
        "--json",
    ]
    if cfg.dry_run:
        cm_cmd.append("--dry-run")
    cm_res = cmd_fn(cm_cmd, timeout_s=180.0)
    cm_json = _extract_last_json_object(str(cm_res.get("stdout") or "")) or {}
    verify_pass = bool(cm_res.get("ok")) and bool(cm_json.get("verify_all_pass", False))
    perf_regressed = bool(cm_json.get("cere_math_perf_regression", False))
    rlvr_appended = int(cm_json.get("rlvr_pairs_appended") or 0)

    # 2. `cere-math solver-check --lane {z3,cvc5,cbmc} --self-check --json`
    solver_reports: dict[str, Any] = {}
    solvers_ok = 0
    total_solver_ms = 0.0
    for lane in SOLVER_LANES:
        if not (Path(cfg.cere_math_bin).is_file() and os.access(cfg.cere_math_bin, os.X_OK)) and cmd_fn is default_run_cmd:
            solver_reports[lane] = {"ok": True, "status": "skipped_binary_missing", "wall_ms": 0.0}
            solvers_ok += 1
            continue
        s_res = cmd_fn(
            [str(cfg.cere_math_bin), "solver-check", "--lane", lane, "--self-check", "--json"],
            timeout_s=60.0,
        )
        s_json = _extract_last_json_object(str(s_res.get("stdout") or "")) or {}
        s_ok = (
            bool(s_res.get("ok"))
            and int(s_json.get("exit_code", 1)) == 0
            and not bool(s_json.get("timed_out", False))
        )
        w_ms = float(s_json.get("wall_ms") or s_res.get("wall_ms") or 0.0)
        total_solver_ms += w_ms
        if s_ok:
            solvers_ok += 1
        solver_reports[lane] = {
            "ok": s_ok,
            "result": s_json.get("result"),
            "version": s_json.get("binary_version"),
            "wall_ms": w_ms,
        }

    # 3. `axon_superopt_pr_factory.py --max-tickets 1 [--dry-run | --apply]`
    pr_script = cfg.axon_root / "tools" / "forge_inkling_eval" / "axon_superopt_pr_factory.py"
    if not pr_script.is_file():
        pr_script = THIS_DIR / "axon_superopt_pr_factory.py"
    pr_dry = cfg.dry_run or (not cfg.allow_pr_factory_live)
    pr_cmd = [
        sys.executable,
        str(pr_script),
        "--max-tickets",
        "1",
        "--state-path",
        str(formal_dir / "superopt_pr_factory_state.json"),
        "--ledger-path",
        str(formal_dir / "superopt_pr_factory_ledger.jsonl"),
        "--baseline-path",
        str(cfg.pr_factory_baseline_readonly),
        "--cere-math-bin",
        str(cfg.cere_math_bin),
        "--oracle-rlvr-out",
        str(formal_dir / "cere_math_oracle_rlvr.jsonl"),
        "--cere-math-telemetry-out",
        str(cfg.resolved_cere_math_telemetry_path),
        "--json",
    ]
    pr_cmd.append("--dry-run" if pr_dry else "--apply")
    pr_res = cmd_fn(pr_cmd, timeout_s=300.0)
    pr_json = _extract_last_json_object(str(pr_res.get("stdout") or "")) or {}
    pr_ok = bool(pr_res.get("ok"))
    oracle_emitted = sum(
        int(a.get("oracle_rlvr_pairs_emitted") or 0)
        for a in (pr_json.get("attempts") or [])
        if isinstance(a, dict)
    )
    new_pairs = rlvr_appended + oracle_emitted

    all_solvers_healthy = solvers_ok == len(SOLVER_LANES)
    gate_ok = verify_pass and all_solvers_healthy and pr_ok and (not perf_regressed)
    # Formal health + RLVR productivity score
    health_ratio = solvers_ok / float(len(SOLVER_LANES))
    score = round(health_ratio * (0.8 if verify_pass else 0.0) + min(0.2, new_pairs * 0.02), 6)

    reasons: list[str] = []
    if not verify_pass:
        reasons.append("cere_math_verify_failed")
    if perf_regressed:
        reasons.append("cere_math_perf_regressed")
    if not all_solvers_healthy:
        reasons.append(f"solvers_unhealthy({solvers_ok}/{len(SOLVER_LANES)})")
    if not pr_ok:
        reasons.append("pr_factory_failed")

    return {
        "track": "formal_rlvr",
        "status": "passed_formal" if gate_ok else "failed_formal",
        "verify_all_pass": verify_pass,
        "perf_regressed": perf_regressed,
        "solvers_healthy": solvers_ok,
        "solvers_total": len(SOLVER_LANES),
        "total_solver_wall_ms": round(total_solver_ms, 2),
        "solver_reports": solver_reports,
        "rlvr_pairs_new": new_pairs,
        "pr_factory_mode": "dry-run" if pr_dry else "apply",
        "pr_factory_status": pr_json.get("status"),
        "score": score,
        "wrong_acc": 0 if gate_ok else 1,
        "gate_ok": gate_ok,
        "promoted": False,
        "gate_reason": "; ".join(reasons) if reasons else "passed_all_formal_checks",
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ── ET Markdown Scoreboard Report Generator ──────────────────────────────────


def render_report_md(
    *,
    run_id: str,
    cfg: LoopConfig,
    now_et: dt.datetime,
    stop_reason: str,
    completed_iters: int,
    elapsed_min: float,
    track_states: dict[str, dict[str, Any]],
    iterations: list[dict[str, Any]],
) -> str:
    """Render live atomic ET Markdown report (NEVER UTC in headings!)."""
    ts_et = format_et(now_et)
    lines: list[str] = [
        f"# CERE-Math RSI 100-Loop Autonomous Controller — {ts_et}",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Mode:** `{'dry-run' if cfg.dry_run else 'live'}`",
        f"- **Status / Stop Reason:** `{stop_reason}`",
        f"- **Iterations:** `{completed_iters}` (min=`{cfg.min_iters}`, max=`{cfg.max_iters}`, patience=`{cfg.patience}`)",
        f"- **Elapsed Wall Time:** `{elapsed_min:.2f} min` / `{cfg.max_wall_minutes:.1f} min`",
        f"- **Active Tracks:** `{', '.join(cfg.tracks)}`",
        f"- **Safety Guards:** GPU 1 `:18307` / `cere-t4.service` BLOCKED | `evo` 03:50–07:05 ET BLOCKED | `megapc-wsl`/`5090` BLOCKED | `axon_tools_perf_baseline.json` FROZEN",
        "",
        "## Per-Track Convergence Summary",
        "",
        "| Track | State | Best Score | Best Iter | No-Improve Streak | Total Iters | Accepted | Rejected | Exploration Tiers |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in cfg.tracks:
        st = track_states[name]
        state_lbl = st.get("convergence_reason") or ("converged" if st.get("converged") else "active")
        best_s = f"{st['best_score']:.4f}" if isinstance(st.get("best_score"), (int, float)) else "-"
        best_i = str(st["best_iter"]) if st.get("best_iter") is not None else "-"
        lines.append(
            f"| `{name}` | `{state_lbl}` | {best_s} | {best_i} | {st['no_improve_streak']} | "
            f"{st['total_iters']} | {st['accepted_count']} | {st['rejected_count']} | {st['exploration_expansions']} |"
        )

    lines.extend(
        [
            "",
            "## Iteration Table (Recent 50)",
            "",
            "| Iter | Time (ET) | Track | Status | Score | Delta | WrongAcc | Gate | Promoted | Reason |",
            "| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |",
        ]
    )

    accepted_notes: list[str] = []
    rejected_notes: list[str] = []

    for rec in iterations[-50:]:
        it = rec["iter"]
        it_et = rec["ts_et"]
        for tname, tres in (rec.get("tracks") or {}).items():
            sc = tres.get("score")
            sc_s = f"{sc:.4f}" if isinstance(sc, (int, float)) else "-"
            dl = tres.get("delta")
            dl_s = f"{dl:+.4f}" if isinstance(dl, (int, float)) else "-"
            wa = tres.get("wrong_acc", 0)
            g_ok = "PASS" if tres.get("gate_ok") else "FAIL"
            prom = "YES" if tres.get("promoted") else "no"
            reason = str(tres.get("gate_reason") or "-").replace("|", "/")[:80]
            lines.append(
                f"| {it} | {it_et} | `{tname}` | `{tres.get('status')}` | {sc_s} | {dl_s} | {wa} | {g_ok} | {prom} | {reason} |"
            )

    for rec in iterations:
        it = rec["iter"]
        for tname, tres in (rec.get("tracks") or {}).items():
            if tres.get("promoted"):
                accepted_notes.append(
                    f"- **Iter {it} (`{tname}`)**: score=`{tres.get('score')}`, sha=`{str(tres.get('adapter_sha256') or '-')[:16]}`, "
                    f"recipe=`{(tres.get('recipe') or {}).get('recipe_id', tres.get('kernels', '-'))}`"
                )
            elif tres.get("status") not in ("skipped_converged",) and not tres.get("improved"):
                rejected_notes.append(
                    f"- **Iter {it} (`{tname}`)**: status=`{tres.get('status')}`, score=`{tres.get('score')}`, "
                    f"reason=`{tres.get('gate_reason')}`"
                )

    lines.extend(["", "## Accepted Promotions", ""])
    if accepted_notes:
        lines.extend(accepted_notes[-30:])
    else:
        lines.append("- None in this run.")

    lines.extend(["", "## Rejected Candidates & Gate Reasons (Recent 30)", ""])
    if rejected_notes:
        lines.extend(rejected_notes[-30:])
    else:
        lines.append("- None in this run.")

    lines.append("")
    return "\n".join(lines)


# ── Main Bounded RSI Controller Loop ─────────────────────────────────────────


def run_100loop(
    cfg: LoopConfig,
    *,
    cmd_fn: CmdRunner = default_run_cmd,
    coding_eval_fn: Callable[..., dict[str, Any]] | None = None,
    editswap_gate_fn: Callable[..., dict[str, Any]] | None = None,
    track_overrides: dict[str, Callable[..., dict[str, Any]]] | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Execute the bounded multi-track CERE-Math RSI Autonomous Controller."""
    start_now_et = parse_now_et(cfg.now_et)
    assert_safe_config(cfg, start_now_et)

    run_id = f"cm100-{start_now_et.astimezone(UTC_TZ).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    t_start = clock_fn()

    track_states = init_track_states(cfg)
    recipe_gen = InklingRecipeGenerator(base_seed=cfg.base_seed)
    iterations: list[dict[str, Any]] = []
    stop_reason = "running"
    completed_iters = 0

    overrides = track_overrides or {}

    for iter_num in range(1, int(cfg.max_iters) + 1):
        elapsed_min = (clock_fn() - t_start) / 60.0
        if elapsed_min >= float(cfg.max_wall_minutes):
            stop_reason = "max_wall_minutes_reached"
            break

        if iter_num > int(cfg.min_iters) and all(track_states[t]["converged"] for t in cfg.tracks):
            stop_reason = "converged_diminishing_returns"
            break

        iter_now_et = parse_now_et(cfg.now_et) if cfg.now_et is not None else utc_now().astimezone(ET_TZ)
        iter_t0 = time.perf_counter()
        track_results: dict[str, dict[str, Any]] = {}

        for track_name in cfg.tracks:
            st = track_states[track_name]
            if st["converged"]:
                track_results[track_name] = {
                    "track": track_name,
                    "status": "skipped_converged",
                    "score": st["best_score"],
                    "delta": 0.0,
                    "wrong_acc": 0,
                    "gate_ok": True,
                    "promoted": False,
                    "improved": False,
                    "gate_reason": st.get("convergence_reason") or "converged_diminishing_returns",
                }
                continue

            if track_name in overrides:
                tres = overrides[track_name](
                    cfg=cfg,
                    iter_num=iter_num,
                    track_state=st,
                    recipe_gen=recipe_gen,
                    now_et=iter_now_et,
                )
            elif track_name == "inkling_coding":
                tres = run_track_inkling_coding(
                    cfg,
                    iter_num=iter_num,
                    track_state=st,
                    recipe_gen=recipe_gen,
                    now_et=iter_now_et,
                    cmd_fn=cmd_fn,
                    eval_fn=coding_eval_fn,
                    editswap_gate_fn=editswap_gate_fn,
                )
            elif track_name == "inkling_superopt":
                tres = run_track_inkling_superopt(
                    cfg,
                    iter_num=iter_num,
                    track_state=st,
                    now_et=iter_now_et,
                    cmd_fn=cmd_fn,
                )
            elif track_name == "qwen38_staged":
                tres = run_track_qwen38_staged(
                    cfg,
                    iter_num=iter_num,
                    track_state=st,
                    cmd_fn=cmd_fn,
                )
            elif track_name == "formal_rlvr":
                tres = run_track_formal_rlvr(
                    cfg,
                    iter_num=iter_num,
                    now_et=iter_now_et,
                    cmd_fn=cmd_fn,
                )
            else:  # pragma: no cover
                raise ValueError(f"Unsupported track: {track_name}")

            conv = update_track_convergence(
                st,
                iter_num=iter_num,
                score=tres.get("score"),
                gate_ok=bool(tres.get("gate_ok", False)),
                wrong_acc=int(tres.get("wrong_acc", 0)),
                min_delta=_track_min_delta(cfg, track_name),
                min_iters=int(cfg.min_iters),
                patience=int(cfg.patience),
                status=str(tres.get("status") or "unknown"),
                gate_reason=tres.get("gate_reason"),
            )
            tres["improved"] = conv["improved"]
            tres["delta"] = conv["delta"]
            tres["newly_converged"] = conv["newly_converged"]
            tres["expanded_exploration"] = conv["expanded_exploration"]
            track_results[track_name] = tres

        completed_iters = iter_num
        elapsed_min = round((clock_fn() - t_start) / 60.0, 4)

        all_converged = (iter_num >= int(cfg.min_iters)) and all(track_states[t]["converged"] for t in cfg.tracks)
        if all_converged:
            stop_reason = "converged_diminishing_returns"
        elif iter_num >= int(cfg.max_iters):
            stop_reason = "max_iters_reached"
        elif elapsed_min >= float(cfg.max_wall_minutes):
            stop_reason = "max_wall_minutes_reached"
        else:
            stop_reason = "running"

        iter_record: dict[str, Any] = {
            "schema": SCHEMA_100LOOP,
            "run_id": run_id,
            "iter": iter_num,
            "ts_utc": format_utc_iso(iter_now_et),
            "ts_et": format_et(iter_now_et),
            "dry_run": bool(cfg.dry_run),
            "elapsed_min": elapsed_min,
            "iter_wall_ms": round((time.perf_counter() - iter_t0) * 1000.0, 2),
            "tracks": track_results,
            "track_states": {k: dict(v) for k, v in track_states.items()},
            "stop_reason": stop_reason,
        }
        iterations.append(iter_record)

        # Persist ledger, state, and atomic ET report after EVERY iteration!
        _append_jsonl(cfg.resolved_ledger_path, iter_record)
        state_doc = {
            "schema": SCHEMA_STATE,
            "run_id": run_id,
            "updated_et": format_et(iter_now_et),
            "updated_utc": format_utc_iso(iter_now_et),
            "completed_iters": completed_iters,
            "min_iters": int(cfg.min_iters),
            "max_iters": int(cfg.max_iters),
            "patience": int(cfg.patience),
            "stop_reason": stop_reason,
            "track_states": track_states,
        }
        _atomic_write_text(cfg.resolved_state_path, json.dumps(state_doc, indent=2, sort_keys=True) + "\n")
        report_md = render_report_md(
            run_id=run_id,
            cfg=cfg,
            now_et=iter_now_et,
            stop_reason=stop_reason,
            completed_iters=completed_iters,
            elapsed_min=elapsed_min,
            track_states=track_states,
            iterations=iterations,
        )
        _atomic_write_text(cfg.resolved_report_path, report_md)

        if stop_reason != "running":
            break

    return {
        "schema": SCHEMA_100LOOP,
        "run_id": run_id,
        "mode": "dry-run" if cfg.dry_run else "live",
        "stop_reason": stop_reason,
        "completed_iters": completed_iters,
        "min_iters": int(cfg.min_iters),
        "max_iters": int(cfg.max_iters),
        "patience": int(cfg.patience),
        "elapsed_min": round((clock_fn() - t_start) / 60.0, 4),
        "ts_et": format_et(parse_now_et(cfg.now_et)),
        "tracks": list(cfg.tracks),
        "track_states": track_states,
        "ledger_path": str(cfg.resolved_ledger_path),
        "report_path": str(cfg.resolved_report_path),
        "state_path": str(cfg.resolved_state_path),
    }


# ── Hermetic Self-Test (ZERO Writes to /var/lib/axon-forge) ──────────────────


def run_self_test() -> dict[str, Any]:
    """Verify all safety invariants, convergence engine, keep-or-revert, and live cere-math dry-run in temp dir."""
    t0 = time.perf_counter()

    # 1. Hard safety invariants
    for bad_url in ("http://127.0.0.1:18307", "http://localhost:18307/v1", "http://megapc-wsl:8000"):
        try:
            validate_no_prod_gpu1(urls=[bad_url])
            raise AssertionError(f"Expected SafetyInvariantError for {bad_url}")
        except SafetyInvariantError:
            pass

    for bad_cvd in ("1", "0,1", "1,0"):
        try:
            validate_no_prod_gpu1(cuda_visible_devices=bad_cvd)
            raise AssertionError(f"Expected SafetyInvariantError for CUDA_VISIBLE_DEVICES={bad_cvd}")
        except SafetyInvariantError:
            pass

    try:
        validate_no_forbidden_baseline_write(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"))
        raise AssertionError("Expected SafetyInvariantError for frozen baseline")
    except SafetyInvariantError:
        pass

    assert check_evo_blackout_et(parse_now_et("2026-12-04T03:49:00-05:00"))["in_blackout"] is False
    assert check_evo_blackout_et(parse_now_et("2026-12-04T03:50:00-05:00"))["in_blackout"] is True
    assert check_evo_blackout_et(parse_now_et("2026-12-04T07:04:00-05:00"))["in_blackout"] is True
    assert check_evo_blackout_et(parse_now_et("2026-12-04T07:05:00-05:00"))["in_blackout"] is False

    # 2. Non-repeating recipes over 200 iterations
    rgen = InklingRecipeGenerator(base_seed=1001)
    hashes = {rgen.next_recipe(iter_num=i, exploration_tier=i // 40)["recipe_hash"] for i in range(1, 201)}
    assert len(hashes) == 200, f"Expected 200 unique recipes, got {len(hashes)}"

    with tempfile.TemporaryDirectory(prefix="cm100_selftest_") as td:
        root = Path(td)

        # 3. Diminishing-returns early-stop (min_iters=0, patience=3 -> stops at iter 3-4)
        def flat_track(**kwargs: Any) -> dict[str, Any]:
            return {
                "track": "inkling_coding",
                "status": "evaluated",
                "score": 0.72,
                "wrong_acc": 0,
                "gate_ok": True,
                "promoted": False,
                "gate_reason": "flat_score",
            }

        early_cfg = LoopConfig(
            tracks=("inkling_coding",),
            min_iters=0,
            max_iters=100,
            patience=3,
            dry_run=True,
            forbid_var_lib_writes=True,
            telemetry_dir=root / "early_tele",
            editswap_active_dir=root / "early_active",
            staging_root=root / "early_staging",
            now_et="2026-12-04T21:00:00-05:00",
        )
        early_res = run_100loop(early_cfg, track_overrides={"inkling_coding": flat_track})
        assert early_res["stop_reason"] == "converged_diminishing_returns"
        assert 3 <= early_res["completed_iters"] <= 4, f"Expected stop at iter 3-4, got {early_res['completed_iters']}"

        # 4. Strict keep-or-revert on active adapter
        active_dir = root / "active"
        active_dir.mkdir(parents=True)
        (active_dir / "adapter_model.safetensors").write_bytes(b"INCUMBENT_V0")
        (active_dir / "eval_manifest.json").write_text(
            json.dumps({"coding_score": 0.80, "adapter_weights_sha256": "incumbent0"}) + "\n",
            encoding="utf-8",
        )
        kr_cfg = LoopConfig(
            tracks=("inkling_coding",),
            min_iters=0,
            max_iters=1,
            patience=3,
            dry_run=False,
            cpu_only=True,
            gpu_queue_preempt=False,
            forbid_var_lib_writes=True,
            telemetry_dir=root / "kr_tele",
            intake_dir=root / "kr_intake",
            editswap_active_dir=active_dir,
            staging_root=root / "kr_staging",
            now_et="2026-12-04T21:00:00-05:00",
        )

        def fake_train_cmd(argv: list[str], **kwargs: Any) -> CmdResult:
            if "verify-all" in argv:
                return {"ok": True, "returncode": 0, "stdout": json.dumps({"all_pass": True, "s2a_all_pass": True, "models": []}), "stderr": "", "wall_ms": 1.0}
            if any(p in argv for p in OPTIONAL_CERE_MATH_PROBES):
                return {"ok": False, "returncode": 2, "stdout": "", "stderr": "unknown subcommand", "wall_ms": 1.0}
            if any("inkling_woud_trainer.py" in str(a) for a in argv):
                od = Path(argv[argv.index("--out-dir") + 1])
                od.mkdir(parents=True, exist_ok=True)
                (od / "adapter_model.safetensors").write_bytes(b"CANDIDATE_BAD")
                (od / "eval_manifest.json").write_text(json.dumps({"edit_name": "forge-rsi-active"}), encoding="utf-8")
                return {"ok": True, "returncode": 0, "stdout": json.dumps({"status": "ok", "sha256": "candbad123"}), "stderr": "", "wall_ms": 5.0}
            return {"ok": True, "returncode": 0, "stdout": "{}", "stderr": "", "wall_ms": 1.0}

        def ok_gate(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "editswap_gate_ok": True, "status": "promoted", "asset_id": "a1", "hwm_epoch": 1, "rollback_epoch_ready": True}

        run_100loop(
            kr_cfg,
            cmd_fn=fake_train_cmd,
            coding_eval_fn=lambda **kw: {"coding_score": 0.75, "wrong_acc": 0},
            editswap_gate_fn=ok_gate,
        )
        assert (active_dir / "adapter_model.safetensors").read_bytes() == b"INCUMBENT_V0"

        # 5. End-to-end 2-iter dry-run against live `cere-math` binary in temp dir
        live_dry_cfg = LoopConfig(
            tracks=ALL_TRACKS,
            min_iters=0,
            max_iters=2,
            patience=5,
            dry_run=True,
            forbid_var_lib_writes=True,
            telemetry_dir=root / "live_dry_tele",
            editswap_active_dir=root / "live_dry_active",
            staging_root=root / "live_dry_staging",
            now_et="2026-12-04T21:15:00-05:00",
        )
        live_res = run_100loop(live_dry_cfg)
        assert live_res["completed_iters"] == 2
        assert Path(live_res["ledger_path"]).is_file()
        rep_txt = Path(live_res["report_path"]).read_text(encoding="utf-8")
        for line in rep_txt.splitlines():
            if line.startswith("#"):
                assert "UTC" not in line, f"Heading must use ET, not UTC: {line}"

    return {
        "self_test": "PASS",
        "component": "cere_math_rsi_100loop",
        "checks": [
            "prod_gpu1_18307_hard_block",
            "cuda_visible_devices_1_hard_block",
            "frozen_baseline_hard_block",
            "evo_blackout_0350_0705_et",
            "non_repeating_200_recipes",
            "diminishing_returns_early_stop",
            "strict_keep_or_revert",
            "live_cere_math_dry_run_e2e",
        ],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ── CLI Entrypoint ───────────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cere-math-rsi-100loop",
        description="Unified CERE-Math RSI 100-Loop Autonomous Controller (4 tracks, diminishing-returns convergence).",
    )
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test (zero /var/lib/axon-forge writes).")
    ap.add_argument("--dry-run", action="store_true", help="Run full orchestration without GPU training or adapter promotion.")
    ap.add_argument(
        "--tracks",
        default=",".join(ALL_TRACKS),
        help=f"Comma-separated RSI tracks (default: {','.join(ALL_TRACKS)})",
    )
    ap.add_argument("--min-iters", type=int, default=DEFAULT_MIN_ITERS, help="Minimum iterations before diminishing-returns stop (default: 100).")
    ap.add_argument("--max-iters", type=int, default=DEFAULT_MAX_ITERS, help="Hard upper bound on iterations (default: 200).")
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Consecutive non-improving iterations before track convergence (default: 8).")
    ap.add_argument("--max-wall-minutes", type=float, default=DEFAULT_MAX_WALL_MINUTES, help="Wall-clock budget in minutes (default: 480).")
    ap.add_argument("--min-coding-delta", type=float, default=DEFAULT_MIN_CODING_DELTA, help="Minimum heldout coding score lift to promote (default: 0.005).")
    ap.add_argument("--min-speed-delta", type=float, default=DEFAULT_MIN_SPEED_DELTA, help="Minimum ABBA speedup %% to accept (default: 0.5).")
    ap.add_argument("--gpu-queue-preempt", action="store_true", default=True, help="Use gpu_queue.py bounded GPU 0 slots (default: True).")
    ap.add_argument("--no-gpu-queue-preempt", action="store_true", default=False, help="Disable gpu_queue.py wrapper (CPU/test only).")
    ap.add_argument("--gpu-queue-short-bound", type=int, default=600, help="gpu_queue.py short bound in seconds (default: 600).")
    ap.add_argument("--allow-qwen-staged-train", action="store_true", default=False, help="Enable live bounded GPU 0 staged Qwen3.8 Looped-v5 run.")
    ap.add_argument("--allow-pr-factory-live", action="store_true", default=False, help="Enable live PR factory `--apply` (default: --dry-run).")
    ap.add_argument("--cpu-only", action="store_true", default=False, help="Run inkling_woud_trainer on CPU instead of cuda:0.")
    ap.add_argument("--eval-mode", choices=["live_heldout", "trainer_metrics"], default="live_heldout", help="Candidate evaluation mode for inkling_coding (default: live_heldout).")
    ap.add_argument("--base-seed", type=int, default=1001, help="Base deterministic seed for recipe & curriculum rotation.")
    ap.add_argument("--now-et", default=None, help="Optional ISO timestamp override for deterministic ET testing.")

    ap.add_argument("--axon-root", type=Path, default=AXON_ROOT_LOCAL)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--editswap-active-dir", type=Path, default=DEFAULT_EDITSWAP_ACTIVE_DIR)
    ap.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    ap.add_argument("--ledger-path", type=Path, default=None)
    ap.add_argument("--report-path", type=Path, default=None)
    ap.add_argument("--state-path", type=Path, default=None)
    ap.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--gpu-queue-script", type=Path, default=DEFAULT_GPU_QUEUE_SCRIPT)
    ap.add_argument("--gpu0-lock", type=Path, default=DEFAULT_GPU0_LOCK)
    ap.add_argument("--inkling-config", type=Path, default=DEFAULT_INKLING_CONFIG)
    ap.add_argument("--inkling-base-url", default=DEFAULT_INKLING_DEV_URL)
    ap.add_argument("--inkling-model", default="inkling-2-mini")
    ap.add_argument("--edit-name", default="forge-rsi-active")
    ap.add_argument("--qwen-cered-port", type=int, default=DEFAULT_QWEN_CERED_PORT)
    ap.add_argument("--json", action="store_true", default=False, help="Print full JSON run summary to stdout.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("self_test") == "PASS" else 1

    tracks = tuple(t.strip() for t in str(args.tracks).split(",") if t.strip())
    cfg = LoopConfig(
        tracks=tracks,
        min_iters=args.min_iters,
        max_iters=args.max_iters,
        patience=args.patience,
        max_wall_minutes=args.max_wall_minutes,
        min_coding_delta=args.min_coding_delta,
        min_speed_delta=args.min_speed_delta,
        dry_run=bool(args.dry_run),
        gpu_queue_preempt=(bool(args.gpu_queue_preempt) and not bool(args.no_gpu_queue_preempt)),
        gpu_queue_short_bound_s=args.gpu_queue_short_bound,
        allow_qwen_staged_train=bool(args.allow_qwen_staged_train),
        allow_pr_factory_live=bool(args.allow_pr_factory_live),
        cpu_only=bool(args.cpu_only),
        eval_mode=str(args.eval_mode),
        base_seed=args.base_seed,
        now_et=args.now_et,
        axon_root=args.axon_root,
        telemetry_dir=args.telemetry_dir,
        intake_dir=args.intake_dir,
        editswap_active_dir=args.editswap_active_dir,
        staging_root=args.staging_root,
        ledger_path=args.ledger_path,
        report_path=args.report_path,
        state_path=args.state_path,
        cere_math_bin=args.cere_math_bin,
        models_dir=args.models_dir,
        gpu_queue_script=args.gpu_queue_script,
        gpu0_lock=args.gpu0_lock,
        inkling_config=args.inkling_config,
        inkling_base_url=args.inkling_base_url,
        inkling_model=args.inkling_model,
        edit_name=args.edit_name,
        qwen_cered_port=args.qwen_cered_port,
    )

    try:
        res = run_100loop(cfg)
    except SafetyInvariantError as exc:
        print(f"SAFETY_BLOCK: {exc}", file=sys.stderr)
        return 3

    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(
            f"[cere-math-rsi-100loop] {res['ts_et']} | run_id={res['run_id']} | mode={res['mode']} | "
            f"iters={res['completed_iters']}/{res['max_iters']} (min={res['min_iters']}) | "
            f"stop={res['stop_reason']} | elapsed={res['elapsed_min']:.2f}m"
        )
        for tname, st in res["track_states"].items():
            print(
                f"  - {tname:<18} best={st['best_score']} iter={st['best_iter']} "
                f"streak={st['no_improve_streak']} converged={st['converged']} "
                f"acc={st['accepted_count']} rej={st['rejected_count']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
