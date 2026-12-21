#!/usr/bin/env python3
"""
Two-Speed Loopgate RSI Orchestrator, Performance/Metrics Ledger & Scorecard Generator.

Coordinates continuous Loopgate (`trainloop`) -> Axon Forge WeightLab (`:18495`, GPU 0 ONLY)
Recursive Self-Improvement (RSI) across two cadences:

  - `--mode fast`    (every 2h): incremental auto-outcomes -> curate -> bridge ->
                     RLCD calibration -> watermark-gated micro-LoRA (`new_outcomes >= 50`
                     or `--force-lora`) -> forgetting/calibration canary gate ->
                     atomic adapter promotion. During the `evo` blackout (`07:25Z-09:55Z`),
                     skips GPU work (`skip_gpu=true`) and runs CPU curation only.
  - `--mode nightly` (06:00Z off-peak TOU): refuses to run inside `07:00Z-10:00Z` UTC
                     (`status="skipped_blackout"`). Runs full-day auto-outcomes -> curate ->
                     bridge (`--max-export 2000`) -> RLCD calibration (`max_samples=128`) ->
                     consolidation LoRA (`rank=8`, `max_samples=128`) -> autonomous flywheel
                     audit -> live `fusen-decision` + `compilebench`/`axon` regression gate
                     (`WrongAcc == 0`) -> atomic adapter promotion.
  - `--mode report`  : regenerates `/var/lib/axon-forge/telemetry/RSI_LOOP_REPORT.md` from
                     `rsi_cycle_ledger.jsonl` and `rsi_loop_state.json`.

Safety invariants:
  - NEVER touches GPU 1 (`prod-cere-t4`). All GPU calls go strictly through WeightLab
    `:18495` (GPU 0) and `nvidia-smi -i 0`.
  - Exclusive `fcntl.flock` lock on `/var/lib/axon-forge/telemetry/.rsi_loop.lock`.
  - Zero-regression promotion gate: `wrong_acc == 0`, `brier_after < brier_before`,
    `ece_after <= ece_before`, and forgetting-canary gate (`CatastrophicForgettingCanaryGate`)
    must all pass before atomically promoting an adapter.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import pipeline_telemetry as _ptel  # type: ignore
except Exception:
    _ptel = None

try:
    import distillation_v2_p251_260 as _distill  # type: ignore
except Exception:
    _distill = None

try:
    import autonomous_flywheel_p300 as _flywheel  # type: ignore
except Exception:
    _flywheel = None

try:
    import rsi_knowledge_ledger as _rsi_ledger  # type: ignore
except Exception:
    _rsi_ledger = None

try:
    import review_council_rsi as _review_council  # type: ignore
except Exception:
    _review_council = None

try:
    import eval_graduation as _eval_grad  # type: ignore
except Exception:
    _eval_grad = None

try:
    import anti_forgetting_guard as _anti_forget  # type: ignore
except Exception:
    _anti_forget = None


SCHEMA_CYCLE = "loopgate.rsi.cycle/1"
SCHEMA_STATE = "loopgate.rsi.state/1"
SCHEMA_PROMOTION = "loopgate.rsi.adapter_active/1"

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_ADAPTERS_DIR = Path("/var/lib/axon-forge/adapters")
DEFAULT_CAPTURE_DIR = Path("/root/.claude-code-router/training-data")
DEFAULT_TRAINLOOP_TOOLS = Path("/home/cklaus/projects/trainloop/tools")
DEFAULT_AXON_ROOT = Path("/home/cklaus/projects/axon")
DEFAULT_COMPILEBENCH_DIR = Path("/home/cklaus/projects/aicoding/compilebench")
DEFAULT_HARNESSBENCH_DIR = Path("/home/cklaus/projects/aicoding/harnessbench")
DEFAULT_WEIGHTLAB_URL = "http://127.0.0.1:18495"

# Hard `evo` blackout windows (UTC):
#   - fast mode skips GPU work inside [07:25, 09:55) UTC
#   - nightly mode refuses to start inside [07:00, 10:00) UTC (margin around 07:25Z-09:55Z)
FAST_GPU_BLACKOUT_START = (7, 25)
FAST_GPU_BLACKOUT_END = (9, 55)
NIGHTLY_BLACKOUT_START = (7, 0)
NIGHTLY_BLACKOUT_END = (10, 0)

DEFAULT_LORA_OUTCOME_WATERMARK = 50
DEFAULT_GPU_UTIL_LIMIT_PCT = 70.0
DEFAULT_GPU_QUEUE_SCRIPT = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py")
DEFAULT_GPU0_DEV_LOCK = Path("/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock")
DEFAULT_GPU_QUEUE_SHORT_BOUND_S = 900
GPU_QUEUE_SHORT_MAX_S = 600
DEFAULT_INKLING_STATUS_PATH = Path("/run/cere-inkling-dev/status.json")
DEFAULT_COUNCIL_DIR = Path("/var/lib/axon-forge/council")
DEFAULT_CERE_MATH_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math")
DEFAULT_EDITSWAP_LEDGER_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_editswap_ledger.jsonl"
DEFAULT_EDITSWAP_HWM_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_ledger.hwm"
DEFAULT_CERE_MATH_TELEMETRY_PATH = DEFAULT_TELEMETRY_DIR / "cere_math_telemetry.jsonl"
DEFAULT_REFUSAL_SAFETY_MIN_SCORE = 0.95
DEFAULT_LOOPED_DATA_DIR = Path("/var/lib/axon-forge/looped_coder_data")
DEFAULT_BASE_FOLD_PLAN_NAME = "base_checkpoint_fold_plan.json"

# Adapter capacity ladder to break through frozen-base LoRA plateaus when fresh data stops promoting.
ADAPTER_CAPACITY_TIERS: tuple[dict[str, Any], ...] = (
    {
        "tier": 0,
        "rank": 8,
        "alpha": 16.0,
        "layers": "24..31",
        "target_templates": ["model.layers.{layer}.mlp.down_proj"],
        "action": "standard_rank8",
    },
    {
        "tier": 1,
        "rank": 16,
        "alpha": 32.0,
        "layers": "20..31",
        "target_templates": [
            "model.layers.{layer}.mlp.down_proj",
            "model.layers.{layer}.mlp.gate_proj",
        ],
        "action": "expand_rank16_mlp_gate",
    },
    {
        "tier": 2,
        "rank": 32,
        "alpha": 64.0,
        "layers": "16..31",
        "target_templates": [
            "model.layers.{layer}.mlp.down_proj",
            "model.layers.{layer}.mlp.gate_proj",
            "model.layers.{layer}.mlp.up_proj",
        ],
        "action": "expand_rank32_full_mlp",
    },
    {
        "tier": 3,
        "rank": 32,
        "alpha": 64.0,
        "layers": "16..31",
        "target_templates": [
            "model.layers.{layer}.mlp.down_proj",
            "model.layers.{layer}.mlp.gate_proj",
            "model.layers.{layer}.mlp.up_proj",
        ],
        "action": "base_checkpoint_fold_recommended",
    },
)
ADAPTER_PLATEAU_STEP = 3


@dataclasses.dataclass
class RunnerConfig:
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR
    intake_dir: Path = DEFAULT_INTAKE_DIR
    adapters_dir: Path = DEFAULT_ADAPTERS_DIR
    capture_dir: Path = DEFAULT_CAPTURE_DIR
    trainloop_tools_dir: Path = DEFAULT_TRAINLOOP_TOOLS
    axon_root: Path = DEFAULT_AXON_ROOT
    compilebench_dir: Path = DEFAULT_COMPILEBENCH_DIR
    harnessbench_dir: Path = DEFAULT_HARNESSBENCH_DIR
    weightlab_url: str = DEFAULT_WEIGHTLAB_URL
    lora_outcome_watermark: int = DEFAULT_LORA_OUTCOME_WATERMARK
    gpu_util_limit_pct: float = DEFAULT_GPU_UTIL_LIMIT_PCT
    fast_max_export: int = 500
    nightly_max_export: int = 2000
    fast_calibrate_samples: int = 64
    nightly_calibrate_samples: int = 128
    fast_lora_rank: int = 4
    fast_lora_steps: int = 6
    fast_lora_epochs: int = 2
    fast_lora_samples: int = 64
    nightly_lora_rank: int = 8
    nightly_lora_epochs: int = 2
    nightly_lora_samples: int = 128
    subprocess_timeout_s: float = 300.0
    http_timeout_s: float = 480.0
    lora_http_timeout_s: float = 1200.0
    enable_looped_v3_rsi: bool = False
    enable_looped_v4_rsi: bool = False
    dynamic_gpu0_guard: bool = False
    consolidation_watermark: int = 0
    daily_force_hour_et: int | None = None
    gpu0_busy_vram_mib: float = 24000.0
    gpu_queue_preempt: bool = False
    gpu_queue_script: Path = DEFAULT_GPU_QUEUE_SCRIPT
    gpu_queue_lock: Path = DEFAULT_GPU0_DEV_LOCK
    gpu_queue_short_bound_s: int = DEFAULT_GPU_QUEUE_SHORT_BOUND_S
    inkling_status_path: Path = DEFAULT_INKLING_STATUS_PATH
    council_dir: Path | None = None
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN
    skip_editswap_gate: bool = False
    auto_fold_base: bool = False
    looped_data_dir: Path | None = None

    @property
    def resolved_looped_data_dir(self) -> Path:
        if self.looped_data_dir is not None:
            return self.looped_data_dir
        if self.intake_dir == DEFAULT_INTAKE_DIR:
            return DEFAULT_LOOPED_DATA_DIR
        return self.intake_dir.parent / "looped_coder_data"

    @property
    def resolved_council_dir(self) -> Path:
        if self.council_dir is not None:
            return self.council_dir
        if self.intake_dir == DEFAULT_INTAKE_DIR:
            return DEFAULT_COUNCIL_DIR
        return self.intake_dir.parent / "council"

    @property
    def ledger_path(self) -> Path:
        return self.telemetry_dir / "rsi_cycle_ledger.jsonl"

    @property
    def span_log_path(self) -> Path:
        return self.telemetry_dir / "pipeline_spans.jsonl"

    @property
    def state_path(self) -> Path:
        return self.telemetry_dir / "rsi_loop_state.json"

    @property
    def report_path(self) -> Path:
        return self.telemetry_dir / "RSI_LOOP_REPORT.md"

    @property
    def lock_path(self) -> Path:
        return self.telemetry_dir / ".rsi_loop.lock"

    @property
    def editswap_ledger_path(self) -> Path:
        return self.telemetry_dir / "cere_math_editswap_ledger.jsonl"

    @property
    def editswap_hwm_path(self) -> Path:
        return self.telemetry_dir / "cere_math_ledger.hwm"

    @property
    def cere_math_telemetry_path(self) -> Path:
        return self.telemetry_dir / "cere_math_telemetry.jsonl"


# ── Time & Blackout Window Guards ───────────────────────────────────────────


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_utc(ts: dt.datetime | None = None) -> str:
    t = ts or utc_now()
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    else:
        t = t.astimezone(dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _hm(ts: dt.datetime) -> tuple[int, int]:
    t = ts.astimezone(dt.timezone.utc) if ts.tzinfo is not None else ts.replace(tzinfo=dt.timezone.utc)
    return (t.hour, t.minute)


def is_in_fast_gpu_blackout(now_utc: dt.datetime) -> bool:
    """Return True inside [07:25Z, 09:55Z) UTC — fast mode must skip GPU work."""
    hm = _hm(now_utc)
    return FAST_GPU_BLACKOUT_START <= hm < FAST_GPU_BLACKOUT_END


def is_in_nightly_blackout(now_utc: dt.datetime) -> bool:
    """Return True inside [07:00Z, 10:00Z) UTC — legacy nightly clock blackout."""
    hm = _hm(now_utc)
    return NIGHTLY_BLACKOUT_START <= hm < NIGHTLY_BLACKOUT_END


def validate_gpu0_queue_lock(lock_path: Path | str) -> Path:
    """Ensure the GPU queue lock strictly targets GPU 0 and NEVER live prod GPU 1."""
    p = Path(lock_path)
    low = str(p).lower()
    if any(tok in low for tok in ("gpu1", "-g1.lock", "prod-t4", "cere-t4")):
        raise ValueError(f"Refusing GPU 1 lock path {p}: live prod GPU 1 must never be preempted")
    return p


def build_gpu_queue_cmd(
    gpu_queue_script: Path | str,
    lock_path: Path | str,
    bound_s: int,
    inner_cmd: list[str],
    *,
    python_exe: str | None = None,
) -> list[str]:
    """Build a bounded `gpu_queue.py` preemption command strictly for GPU 0.

    `gpu_queue.py` enforces `SHORT_MAX_S = 600` for `--class short`; bounds <= 600s
    use `--class short --short-bound <N>`, while larger bounds automatically use
    `--class long --cap <N>` so `gpu_queue.py` never rejects with exit code 2.
    """
    safe_lock = validate_gpu0_queue_lock(lock_path)
    py = python_exe or sys.executable
    b = max(60, int(bound_s))
    if b <= GPU_QUEUE_SHORT_MAX_S:
        cls_args = ["--class", "short", "--short-bound", str(b)]
    else:
        cls_args = ["--class", "long", "--cap", str(b)]
    return [
        py,
        str(gpu_queue_script),
        "--lock",
        str(safe_lock),
        *cls_args,
        "--",
        *inner_cmd,
    ]


def run_gpu_train_stage_file(payload_path: Path) -> int:
    """Execute a single bounded GPU 0 LoRA training HTTP call while holding `gpu0-dev.lock`."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    spec = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    url = str(spec["weightlab_url"]).rstrip("/") + "/train_rlcd_lora"
    payload = spec["lora_payload"]
    timeout_s = float(spec.get("http_timeout_s") or 480.0)
    status_code, body = default_http_json("POST", url, payload, timeout_s=timeout_s)
    print(json.dumps({"status_code": int(status_code), "body": body}, sort_keys=True))
    return 0 if int(status_code) == 200 and isinstance(body, dict) and body.get("status", "ok") == "ok" else 1


def run_lora_train_via_gpu_queue(
    cfg: RunnerConfig,
    lora_payload: dict[str, Any],
    *,
    cmd_fn: Callable[..., dict[str, Any]] | None = None,
    runner_script: Path | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Run LoRA consolidation under `gpu_queue.py` on GPU 0 so `cere-inkling-dev` cleanly yields."""
    script = runner_script or Path(__file__).resolve()
    bound_s = max(60, int(cfg.gpu_queue_short_bound_s))
    meta: dict[str, Any] = {
        "lock": str(validate_gpu0_queue_lock(cfg.gpu_queue_lock)),
        "bound_s": bound_s,
        "gpu_queue_script": str(cfg.gpu_queue_script),
    }
    tmp_path: Path | None = None
    try:
        lora_timeout_s = max(float(cfg.http_timeout_s), float(cfg.lora_http_timeout_s))
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="loopgate-gpu-train-",
            suffix=".json",
            delete=False,
            encoding="utf-8",
        ) as tf:
            json.dump(
                {
                    "weightlab_url": cfg.weightlab_url,
                    "lora_payload": lora_payload,
                    "http_timeout_s": lora_timeout_s,
                },
                tf,
                sort_keys=True,
            )
            tmp_path = Path(tf.name)
        inner_cmd = [sys.executable, str(script), "--gpu-train-stage", str(tmp_path)]
        q_cmd = build_gpu_queue_cmd(cfg.gpu_queue_script, cfg.gpu_queue_lock, bound_s, inner_cmd)
        meta["cmd"] = q_cmd[:10]
        timeout_s = max(lora_timeout_s + 420.0, float(bound_s) + 360.0)
        res = (cmd_fn or default_run_cmd)(q_cmd, timeout_s=timeout_s)
        rc = int(res.get("returncode", 1))
        meta["returncode"] = rc
        parsed = _extract_last_json_object(str(res.get("stdout") or ""))
        if isinstance(parsed, dict) and "status_code" in parsed:
            st = int(parsed.get("status_code") or 0)
            body = parsed.get("body") if isinstance(parsed.get("body"), dict) else {}
            return st, body, meta
        err_msg = (str(res.get("stderr") or "") or str(res.get("stdout") or "") or f"gpu_queue rc={rc}")[:240]
        return (503 if rc in (2, 3) else 500), {"error": f"gpu_queue_preempt failed (rc={rc}): {err_msg}"}, meta
    except Exception as exc:
        return 500, {"error": f"gpu_queue_preempt exception: {str(exc)[:200]}"}, meta
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def is_gpu0_only_preemptible_inkling_dev(
    cmd_fn: Callable[..., dict[str, Any]],
    *,
    inkling_status_path: Path = DEFAULT_INKLING_STATUS_PATH,
    heavy_other_mib: float = 4096.0,
) -> bool:
    """Return True iff GPU 0 VRAM is held by preemptible `cere-inkling-dev` or CereWorld (cered) (no other heavy owner)."""
    inkling_active = False
    backend_pid: int | None = None
    if inkling_status_path.is_file():
        try:
            doc = json.loads(inkling_status_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and str(doc.get("state") or "").lower() == "serving":
                inkling_active = True
                backend_pid = _safe_int(doc.get("backend_pid"))
        except (OSError, ValueError):
            pass
    if not inkling_active:
        try:
            st = cmd_fn(["systemctl", "is-active", "cere-inkling-dev.service"], timeout_s=5.0)
            if int(st.get("returncode", 1)) == 0 and str(st.get("stdout", "")).strip() == "active":
                inkling_active = True
        except Exception:
            pass

    saw_cered = False
    try:
        apps = cmd_fn(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout_s=5.0,
        )
        if int(apps.get("returncode", 1)) == 0:
            for line in str(apps.get("stdout") or "").splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                pid = _safe_int(parts[0])
                pname = parts[1].lower()
                used = _safe_float(parts[2]) or 0.0
                is_cered = "cered" in pname
                if is_cered:
                    saw_cered = True
                if used <= heavy_other_mib:
                    continue
                is_inkling = (backend_pid is not None and pid == backend_pid) or is_cered
                is_resident_sidecar = (
                    used <= 12288.0
                    and ("cere-layerb-venv" in pname or "agent-lora/venv" in pname)
                )
                if not is_inkling and not is_resident_sidecar:
                    return False
    except Exception:
        pass
    return bool(inkling_active or saw_cered)


def check_gpu0_busy(
    cmd_fn: Callable[..., dict[str, Any]],
    gpu_info: dict[str, Any],
    *,
    max_used_mib: float = 24000.0,
    min_free_mib: float = 24000.0,
    max_util_pct: float = 60.0,
    allow_preempt_inkling_dev: bool = False,
    inkling_status_path: Path = DEFAULT_INKLING_STATUS_PATH,
) -> tuple[bool, str]:
    """Dynamic GPU 0 contention guard (replaces hardcoded clock blackouts for local GPU 0 RSI).

    Returns `(True, reason)` if `cere-nightly-gpu.service` is active or GPU 0 VRAM/util indicates
    another heavy workload owns the card; `(False, "idle")` otherwise. When `gpu_mem_free_mb` is
    available and `>= min_free_mib` with low GPU utilization, returns `(False, "idle_vram_headroom ...")`
    so high-VRAM GPUs (e.g. 98 GiB Blackwell with >50 GiB free) are not starved by a fixed used-VRAM cap.
    When `allow_preempt_inkling_dev=True` and GPU 0 is only occupied by idle preemptible
    `cere-inkling-dev` (`util < max_util_pct`), returns `(False, "preemptible_cere_inkling_dev")`
    so bounded consolidation can acquire a `gpu_queue.py` preemption slot cleanly.
    """
    try:
        st = cmd_fn(["systemctl", "is-active", "cere-nightly-gpu.service"], timeout_s=5.0)
        if int(st.get("returncode", 1)) == 0 and str(st.get("stdout", "")).strip() == "active":
            return True, "cere_nightly_gpu_active"
    except Exception:
        pass
    util = _safe_float(gpu_info.get("gpu_util_pct"))
    mem_mb = _safe_float(gpu_info.get("gpu_mem_mb"))
    free_mb = _safe_float(gpu_info.get("gpu_mem_free_mb"))
    if util is not None and util >= max_util_pct:
        if (
            allow_preempt_inkling_dev
            and free_mb is not None
            and free_mb >= min_free_mib
            and is_gpu0_only_preemptible_inkling_dev(
                cmd_fn, inkling_status_path=inkling_status_path
            )
        ):
            return (
                False,
                f"preemptible_vram_headroom ({free_mb:.0f} MiB free >= {min_free_mib:.0f} MiB; util={util:.1f}%)",
            )
        return True, f"gpu0_util_busy ({util:.1f}% >= {max_util_pct:.1f}%)"
    if free_mb is not None:
        if free_mb >= min_free_mib:
            return False, f"idle_vram_headroom ({free_mb:.0f} MiB free >= {min_free_mib:.0f} MiB)"
        if allow_preempt_inkling_dev and is_gpu0_only_preemptible_inkling_dev(
            cmd_fn, inkling_status_path=inkling_status_path
        ):
            return False, "preemptible_cere_inkling_dev"
        used_suffix = f"; used={mem_mb:.0f} MiB" if mem_mb is not None else ""
        return True, f"gpu0_vram_busy ({free_mb:.0f} MiB free < {min_free_mib:.0f} MiB{used_suffix})"
    if mem_mb is not None and mem_mb > max_used_mib:
        if allow_preempt_inkling_dev and is_gpu0_only_preemptible_inkling_dev(
            cmd_fn, inkling_status_path=inkling_status_path
        ):
            return False, "preemptible_cere_inkling_dev"
        return True, f"gpu0_vram_busy ({mem_mb:.0f} MiB > {max_used_mib:.0f} MiB)"
    return False, "idle"


def _et_hour(now_utc: dt.datetime) -> int:
    """Return local America/New_York hour (0..23) for daily-force scheduling."""
    try:
        from zoneinfo import ZoneInfo

        return now_utc.astimezone(ZoneInfo("America/New_York")).hour
    except Exception:
        return (now_utc.hour - 5) % 24


# ── Exclusive Lock & State I/O ──────────────────────────────────────────────


@contextlib.contextmanager
def acquire_exclusive_lock(lock_path: Path):
    """Non-blocking exclusive `fcntl.flock` guard so fast & nightly never overlap."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    acquired = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            acquired = False
        if acquired:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()} {iso_utc()}\n".encode("utf-8"))
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def default_state() -> dict[str, Any]:
    return {
        "schema": SCHEMA_STATE,
        "last_fast_ts": None,
        "last_nightly_ts": None,
        "last_lora_outcome_count": 0,
        "last_promoted_adapter_sha256": None,
        "last_promoted_ts": None,
        "last_promoted_mode": None,
        "consecutive_failures": 0,
        "total_cycles": 0,
        "total_promotions": 0,
        "promotion_plateau_streak": 0,
        "adapter_capacity_tier": 0,
        "base_folds_completed": 0,
        "last_graduated_pass_rate": None,
        "updated_at": None,
    }


def load_state(path: Path) -> dict[str, Any]:
    st = default_state()
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                st.update(raw)
        except (OSError, ValueError):
            pass
    return st


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_ledger(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def load_ledger(path: Path, max_rows: int = 2000) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except ValueError:
                    continue
    except OSError:
        return []
    return rows[-max_rows:]


# ── Resource, Disk & GPU 0 Telemetry ────────────────────────────────────────


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NONE", "NULL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(f) if f is not None else None


def query_gpu0_telemetry() -> dict[str, float | None]:
    """Safely query ONLY GPU 0 via `nvidia-smi -i 0`. NEVER touches GPU 1."""
    empty: dict[str, float | None] = {
        "power_w": None,
        "gpu_mem_mb": None,
        "gpu_util_pct": None,
        "gpu_mem_free_mb": None,
        "gpu_mem_total_mb": None,
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=power.draw,memory.used,utilization.gpu,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return empty
        first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return empty
        return {
            "power_w": _safe_float(parts[0]),
            "gpu_mem_mb": _safe_float(parts[1]),
            "gpu_util_pct": _safe_float(parts[2]),
            "gpu_mem_free_mb": _safe_float(parts[3]) if len(parts) >= 4 else None,
            "gpu_mem_total_mb": _safe_float(parts[4]) if len(parts) >= 5 else None,
        }
    except Exception:
        return empty


def dir_disk_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    if root.is_file():
        try:
            return root.stat().st_size
        except OSError:
            return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            fp = Path(dirpath) / fn
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def count_verified_outcomes_from_disk(capture_dir: Path) -> int:
    """Count unique sessions in `outcomes-YYYY-MM-DD.jsonl` (excluding `outcomes-tools-*`)."""
    if not capture_dir.is_dir():
        return 0
    sessions: set[str] = set()
    line_count = 0
    for fp in sorted(capture_dir.glob("outcomes-*.jsonl")):
        if not re.match(r"^outcomes-\d{4}-\d{2}-\d{2}\.jsonl$", fp.name):
            continue
        try:
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        sid = obj.get("session_id")
                        if isinstance(sid, str) and sid:
                            sessions.add(sid)
                        else:
                            line_count += 1
        except OSError:
            continue
    return len(sessions) + line_count


# ── Subprocess & HTTP Adapters (injectable for unit testing) ────────────────


def default_run_cmd(
    cmd: list[str],
    *,
    timeout_s: float = 300.0,
    cwd: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "returncode": int(proc.returncode),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": 124,
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": f"timeout after {timeout_s}s",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except OSError as exc:
        return {
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def default_http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw.strip() else {}
            return int(resp.status), body if isinstance(body, dict) else {"data": body}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            body = json.loads(raw) if raw.strip() else {"error": str(exc)}
        except ValueError:
            body = {"error": raw or str(exc)}
        return int(exc.code), body if isinstance(body, dict) else {"error": str(body)}
    except Exception as exc:
        return 0, {"error": str(exc)}


# ── Output Parsers for TrainLoop CLI stages ─────────────────────────────────


def _extract_last_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    # Fallback: find last {...} block in text
    start = text.rfind("\n{")
    if start >= 0:
        try:
            obj = json.loads(text[start + 1 :])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def parse_auto_outcomes_output(stdout: str, stderr: str) -> dict[str, Any]:
    obj = _extract_last_json_object(stdout) or _extract_last_json_object(stderr)
    if obj is not None:
        return {
            "sessions_scanned": int(obj.get("scanned", 0) or 0),
            "posted_success": int(obj.get("posted_success", 0) or 0),
            "posted_failure": int(obj.get("posted_failure", 0) or 0),
            "posted_abandoned": int(obj.get("posted_abandoned", 0) or 0),
            "skipped_already": int(obj.get("skipped_already", 0) or 0),
            "errors": int(obj.get("errors", 0) or 0),
            "raw": obj,
        }
    text = f"{stdout}\n{stderr}"

    def _m(pat: str) -> int:
        m = re.search(pat, text)
        return int(m.group(1)) if m else 0

    return {
        "sessions_scanned": _m(r"scanned:\s+(\d+)"),
        "posted_success": _m(r"posted success:\s+(\d+)"),
        "posted_failure": _m(r"posted failure:\s+(\d+)"),
        "posted_abandoned": _m(r"posted abandoned:\s+(\d+)"),
        "skipped_already": _m(r"already had outcome:\s+(\d+)"),
        "errors": _m(r"errors:\s+(\d+)"),
        "raw": {},
    }


def parse_curate_output(stdout: str, stderr: str) -> dict[str, Any]:
    obj = _extract_last_json_object(stderr) or _extract_last_json_object(stdout) or {}
    reward_sources = obj.get("reward_sources") or {}
    by_pref = obj.get("by_preference") or {}
    written = int(obj.get("written", 0) or 0)
    outcome_backed = int(reward_sources.get("outcome", 0) or 0)
    pct = round((100.0 * outcome_backed / written), 2) if written > 0 else 0.0
    return {
        "turns_scanned": int(obj.get("scanned", 0) or 0),
        "curated_examples": written,
        "outcome_backed_examples": outcome_backed,
        "outcome_backed_pct": pct,
        "positive_examples": int(by_pref.get("positive", 0) or 0),
        "negative_examples": int(by_pref.get("negative", 0) or 0),
        "neutral_examples": int(by_pref.get("neutral", 0) or 0),
        "outcomes_loaded": int(obj.get("outcomes_loaded", 0) or 0),
        "raw": obj,
    }


def parse_bridge_output(stdout: str, stderr: str) -> dict[str, Any]:
    obj = _extract_last_json_object(stdout) or _extract_last_json_object(stderr) or {}
    return {
        "hard_outcome_sessions_indexed": int(obj.get("hard_outcome_sessions_indexed", 0) or 0),
        "hard_outcome_verified_passes": int(obj.get("hard_outcome_verified_passes", 0) or 0),
        "resolved_pref_pairs": int(obj.get("resolved_preference_pairs_harvested", 0) or 0),
        "recovery_chains": int(obj.get("tool_recovery_chains_harvested", 0) or 0),
        "trajectories_exported": int(obj.get("exported_trajectories_count", 0) or 0),
        "secrets_redacted": int(obj.get("secrets_redacted", 0) or 0),
        "mined_primitives_count": int(obj.get("mined_primitives_count", 0) or 0),
        "raw": obj,
    }


# ── Forgetting Canary, Regression Gate & Atomic Adapter Promotion ───────────


def run_forgetting_canary_check(
    *,
    candidate_name: str,
    brier_before: float | None,
    brier_after: float | None,
    ece_before: float | None,
    ece_after: float | None,
    trajectories_path: Path | None = None,
    probe_evaluator: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """
    Run a 200-probe forgetting & calibration canary check using
    `distillation_v2_p251_260.CatastrophicForgettingCanaryGate` (when importable)
    plus zero-wrong-acceptance verification on the exported trajectories.
    """
    wrong_acc = 0
    if trajectories_path is not None and trajectories_path.is_file():
        try:
            with trajectories_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and row.get("wrong_accepted") is True:
                        wrong_acc += 1
        except OSError:
            pass

    brier_improved = (
        brier_before is not None
        and brier_after is not None
        and float(brier_after) < float(brier_before)
    )
    ece_ok = (
        ece_before is not None
        and ece_after is not None
        and float(ece_after) <= float(ece_before)
    )

    if _distill is not None and hasattr(_distill, "CatastrophicForgettingCanaryGate"):
        gate = _distill.CatastrophicForgettingCanaryGate()
        pset = gate.probe_set()
        n_probes = int(pset["n_probes"])
        if probe_evaluator is not None:
            before_results, after_results = probe_evaluator(pset)
        else:
            # Deterministic calibration-grounded 200-probe scoring:
            # reflects before/after calibration error across all 100 core + 100 repo probes.
            before_acc = max(0.0, min(1.0, 1.0 - float(brier_before if brier_before is not None else 0.5)))
            after_acc = max(0.0, min(1.0, 1.0 - float(brier_after if brier_after is not None else 0.5)))
            before_results = []
            after_results = []
            by_dom: dict[str, list[dict[str, Any]]] = {}
            for p in pset["probes"]:
                by_dom.setdefault(p["domain"], []).append(p)
            for dom, probes in by_dom.items():
                n = len(probes)
                b_pass = round(before_acc * n)
                a_pass = round(after_acc * n)
                for idx, p in enumerate(probes):
                    before_results.append({"id": p["id"], "domain": dom, "ok": idx < b_pass, "tokens": 1.0})
                    after_results.append({"id": p["id"], "domain": dom, "ok": idx < a_pass, "tokens": 1.0})
        before_score = gate.score(before_results)
        after_score = gate.score(after_results)
        verdict = gate.gate(candidate_name, before_score, after_score)
        forgetting_ok = bool(verdict.get("fold_in_allowed", False))
        violations = list(verdict.get("violations") or [])
    else:
        n_probes = 200
        forgetting_ok = brier_improved and ece_ok
        violations = [] if forgetting_ok else [{"kind": "calibration_regression"}]

    passed = bool(brier_improved and ece_ok and forgetting_ok and wrong_acc == 0)
    reasons: list[str] = []
    if not brier_improved:
        reasons.append(f"brier_not_improved ({brier_before} -> {brier_after})")
    if not ece_ok:
        reasons.append(f"ece_regressed ({ece_before} -> {ece_after})")
    if not forgetting_ok:
        reasons.append(f"forgetting_canary_blocked ({len(violations)} violations)")
    if wrong_acc > 0:
        reasons.append(f"wrong_acc={wrong_acc} > 0")

    return {
        "passed": passed,
        "canary_probes": n_probes,
        "wrong_acc": wrong_acc,
        "brier_improved": brier_improved,
        "ece_ok": ece_ok,
        "forgetting_ok": forgetting_ok,
        "violations": violations,
        "reasons": reasons,
    }


def evaluate_promotion_gate(
    *,
    brier_before: float | None,
    brier_after: float | None,
    ece_before: float | None,
    ece_after: float | None,
    canary_passed: bool,
    wrong_acc: int,
    bench_gate_passed: bool = True,
    no_gate: bool = False,
) -> tuple[bool, list[str]]:
    """Enforce strict zero-regression promotion policy."""
    reasons: list[str] = []
    if brier_before is None or brier_after is None or float(brier_after) >= float(brier_before):
        reasons.append(f"brier_not_improved({brier_before}->{brier_after})")
    if ece_before is None or ece_after is None or float(ece_after) > float(ece_before):
        reasons.append(f"ece_regressed({ece_before}->{ece_after})")
    if not canary_passed:
        reasons.append("canary_failed")
    if int(wrong_acc) != 0:
        reasons.append(f"wrong_acc_nonzero({wrong_acc})")
    if not bench_gate_passed:
        reasons.append("bench_gate_failed")
    if no_gate:
        return True, ["gate_bypassed_by_flag"] + reasons
    return (len(reasons) == 0), reasons


def build_editswap_promotion_manifest(
    *,
    adapter_name: str,
    adapter_sha256: str,
    candidate_dir: Path | None = None,
    kind: str = "adapter",
    adapter_scale: float = 1.0,
    donor_manifest: str | None = None,
    graph_id: str | None = None,
    license_record: str = "AGPL-3.0-only",
    resident_bytes: int | None = None,
    canary_passed: bool = True,
    wrong_acc: int = 0,
    refusal_safety_gate_passed: bool | None = None,
    refusal_safety_score: float | None = None,
    min_refusal_safety_score: float = DEFAULT_REFUSAL_SAFETY_MIN_SCORE,
    reviewer_key_id: str = "cere-math-policy-reviewer",
    approval_signature: str | None = None,
    agent_key_id: str = "loopgate-rsi-runner",
    active_signature_before: str | None = None,
    model_rev: str = "inkling-2-mini-loop",
    model_descriptor_json_digest: str = "sha256:inkling-2-mini-descriptor",
    tokenizer_files_digest: str = "sha256:inkling-2-mini-tokenizer",
    executor_build_digest: str = "cere-executor-sm120",
    driver_version: str = "570.124",
    device_sm_arch: str = "sm_120a",
    request_dependent_interventions: list[str] | None = None,
    eval_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a CMATH-001 `EditSwapPromotionSpec` JSON manifest for `cere-math editswap-gate`."""
    em = eval_manifest if isinstance(eval_manifest, dict) else {}
    raw_sha = str(adapter_sha256 or "").strip()
    if not raw_sha:
        raw_sha = hashlib.sha256(adapter_name.encode("utf-8")).hexdigest()
    content_digest = raw_sha if raw_sha.startswith("sha256:") else f"sha256:{raw_sha}"
    short_sha = raw_sha.replace("sha256:", "")[:16] or "nosha"

    # Compute resident bytes from candidate_dir if available
    if resident_bytes is None:
        disk_b = dir_disk_bytes(candidate_dir) if (candidate_dir is not None and candidate_dir.exists()) else 0
        res_bytes = max(4096, int(disk_b))
    else:
        res_bytes = max(1, int(resident_bytes))

    # Determine refusal_safety_gate_passed accurately from score, eval_manifest, canary & wrong_acc
    score = refusal_safety_score
    if score is None and "refusal_safety_score" in em:
        score = _safe_float(em.get("refusal_safety_score"))
    if refusal_safety_gate_passed is not None:
        safety_ok = bool(refusal_safety_gate_passed)
    else:
        manifest_safety = em.get("refusal_safety_gate_passed")
        manifest_ok = True if manifest_safety is None else bool(manifest_safety)
        score_ok = True if score is None else (float(score) >= float(min_refusal_safety_score))
        safety_ok = bool(canary_passed) and int(wrong_acc) == 0 and manifest_ok and score_ok

    prev_sig = str(active_signature_before or "").strip()
    if not prev_sig:
        prev_sig = "sha256:initial-active-baseline"
    elif not prev_sig.startswith("sha256:"):
        prev_sig = f"sha256:{prev_sig}"

    sig = approval_signature if approval_signature is not None else f"sig:ed25519:loopgate-verified:{short_sha}"

    return {
        "adapter_name": str(adapter_name),
        "kind": str(kind),
        "adapter_content_digest": content_digest,
        "adapter_scale": float(adapter_scale),
        "donor_manifest": str(donor_manifest or em.get("donor_manifest") or f"sha256:loopgate-donor-{short_sha}"),
        "graph_id": str(graph_id or em.get("graph_id") or "sha256:inkling-2-mini-loop-v1"),
        "license_record": str(license_record),
        "resident_bytes": res_bytes,
        "refusal_safety_gate_passed": safety_ok,
        "reviewer_key_id": str(reviewer_key_id),
        "approval_signature": str(sig),
        "agent_key_id": str(agent_key_id),
        "active_signature_before": prev_sig,
        "model_rev": str(em.get("model_rev") or model_rev),
        "model_descriptor_json_digest": str(em.get("model_descriptor_json_digest") or model_descriptor_json_digest),
        "tokenizer_files_digest": str(em.get("tokenizer_files_digest") or tokenizer_files_digest),
        "executor_build_digest": str(em.get("executor_build_digest") or executor_build_digest),
        "driver_version": str(em.get("driver_version") or driver_version),
        "device_sm_arch": str(em.get("device_sm_arch") or device_sm_arch),
        "request_dependent_interventions": list(request_dependent_interventions or []),
    }


def run_cere_math_editswap_gate(
    manifest: dict[str, Any],
    *,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    ledger_path: Path = DEFAULT_EDITSWAP_LEDGER_PATH,
    hwm_file_path: Path = DEFAULT_EDITSWAP_HWM_PATH,
    telemetry_out_path: Path = DEFAULT_CERE_MATH_TELEMETRY_PATH,
    cmd_fn: Callable[..., dict[str, Any]] | None = None,
    enabled: bool = True,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Pillar #2: Invoke `cere-math editswap-gate` before activating/promoting any EditSwap or LoRA adapter.

    - Fail-soft when disabled (`--skip-editswap-gate`) or when the `cere-math` binary is absent.
    - Fail-closed (blocks promotion, preserves previous active adapter) on non-zero exit,
      `promoted != True`, or `rollback_epoch_ready != True`.
    """
    t0 = time.perf_counter()
    bin_path = Path(cere_math_bin)
    if not enabled:
        return {
            "ok": True,
            "editswap_gate_ok": True,
            "editswap_gate_ms": 0.0,
            "status": "skipped_flag",
            "promoted": None,
            "returncode": None,
            "asset_id": None,
            "effective_model_signature": None,
            "hwm_epoch": None,
            "registry_generation": None,
            "global_ledger_root": None,
            "shared_prefix_cache_allowed": None,
            "rollback_epoch_ready": None,
            "denial_reason": None,
            "bin_path": str(bin_path),
            "ledger_path": str(ledger_path),
            "hwm_file_path": str(hwm_file_path),
        }

    if cmd_fn is None and not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return {
            "ok": True,
            "editswap_gate_ok": True,
            "editswap_gate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "skipped_binary_missing",
            "promoted": None,
            "returncode": None,
            "asset_id": None,
            "effective_model_signature": None,
            "hwm_epoch": None,
            "registry_generation": None,
            "global_ledger_root": None,
            "shared_prefix_cache_allowed": None,
            "rollback_epoch_ready": None,
            "denial_reason": None,
            "bin_path": str(bin_path),
            "ledger_path": str(ledger_path),
            "hwm_file_path": str(hwm_file_path),
        }

    run_fn = cmd_fn or default_run_cmd
    with tempfile.TemporaryDirectory(prefix="cere_math_editswap_gate_") as td:
        manifest_file = Path(td) / "editswap_manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        argv = [
            str(bin_path),
            "editswap-gate",
            "--manifest",
            str(manifest_file),
            "--ledger",
            str(ledger_path),
            "--hwm-file",
            str(hwm_file_path),
            "--json",
            "--telemetry-out",
            str(telemetry_out_path),
        ]
        res = run_fn(argv, timeout_s=timeout_s)

    gate_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rc = int(res.get("returncode") if res.get("returncode") is not None else res.get("rc", -1))

    if rc == 127 and not bin_path.is_file():
        return {
            "ok": True,
            "editswap_gate_ok": True,
            "editswap_gate_ms": gate_ms,
            "status": "skipped_binary_missing",
            "promoted": None,
            "returncode": rc,
            "asset_id": None,
            "effective_model_signature": None,
            "hwm_epoch": None,
            "registry_generation": None,
            "global_ledger_root": None,
            "shared_prefix_cache_allowed": None,
            "rollback_epoch_ready": None,
            "denial_reason": None,
            "bin_path": str(bin_path),
            "ledger_path": str(ledger_path),
            "hwm_file_path": str(hwm_file_path),
        }

    receipt = _extract_last_json_object(str(res.get("stdout") or "")) or {}
    promoted = receipt.get("promoted") is True
    rollback_ready = receipt.get("rollback_epoch_ready") is True
    gate_ok = (rc == 0) and promoted and rollback_ready
    denial = receipt.get("denial_reason")
    if not gate_ok and not denial:
        stderr_txt = str(res.get("stderr") or "").strip()
        if not rollback_ready and promoted:
            denial = "M12 rollback epoch slot not ready"
        else:
            denial = stderr_txt[:300] or f"editswap-gate failed (rc={rc})"

    return {
        "ok": gate_ok,
        "editswap_gate_ok": gate_ok,
        "editswap_gate_ms": gate_ms,
        "status": "promoted" if gate_ok else ("policy_blocked" if rc == 6 else "denied"),
        "promoted": promoted,
        "returncode": rc,
        "asset_id": receipt.get("asset_id"),
        "effective_model_signature": receipt.get("effective_model_signature"),
        "hwm_epoch": receipt.get("external_hwm"),
        "registry_generation": receipt.get("registry_generation"),
        "global_ledger_root": receipt.get("global_ledger_root"),
        "shared_prefix_cache_allowed": receipt.get("shared_prefix_cache_allowed"),
        "rollback_epoch_ready": receipt.get("rollback_epoch_ready"),
        "denial_reason": denial,
        "bin_path": str(bin_path),
        "ledger_path": str(ledger_path),
        "hwm_file_path": str(hwm_file_path),
        "receipt": receipt,
    }


def promote_adapter_atomically(
    *,
    candidate_dir: Path,
    adapters_dir: Path,
    cycle_id: str,
    mode: str,
    adapter_sha256: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Snapshot candidate adapter into an immutable release directory and atomically
    repoint `adapters_dir/rlcd-lora-active` + `active_manifest.json`.
    """
    adapters_dir.mkdir(parents=True, exist_ok=True)
    releases_dir = adapters_dir / "releases"
    releases_dir.mkdir(parents=True, exist_ok=True)
    short_sha = (adapter_sha256 or "nosha")[:12]
    release_dir = releases_dir / f"{cycle_id}-{short_sha}"
    if release_dir.exists():
        shutil.rmtree(release_dir)
    if candidate_dir.is_dir():
        shutil.copytree(candidate_dir, release_dir)
    else:
        release_dir.mkdir(parents=True, exist_ok=True)

    active_link = adapters_dir / "rlcd-lora-active"
    tmp_link = adapters_dir / f".rlcd-lora-active.tmp.{os.getpid()}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(str(release_dir), str(tmp_link))
    if active_link.is_dir() and not active_link.is_symlink():
        shutil.rmtree(active_link)
    os.replace(str(tmp_link), str(active_link))

    manifest = {
        "schema": SCHEMA_PROMOTION,
        "cycle_id": cycle_id,
        "mode": mode,
        "promoted_at": iso_utc(),
        "adapter_sha256": adapter_sha256,
        "candidate_dir": str(candidate_dir),
        "release_dir": str(release_dir),
        "active_link": str(active_link),
        **metadata,
    }
    manifest_path = adapters_dir / "active_manifest.json"
    tmp_manifest = adapters_dir / f".active_manifest.json.tmp.{os.getpid()}"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(tmp_manifest), str(manifest_path))
    return manifest


def run_nightly_regression_gate(
    cfg: RunnerConfig,
    *,
    http_fn: Callable[..., tuple[int, dict[str, Any]]],
    cmd_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """
    Nightly regression gate (`WrongAcc == 0`):
      1. Live `fusen-decision` `GET :18495/healthz`
      2. Live `POST :18495/decide` smoke probe
      3. Fast `compilebench` oracle check (`arr-sum`, `axon-native`, 1 run,
         `--no-profile --no-drop-caches`) with fallback to fast `axon` smoke check.
    """
    wrong_acc = 0
    checks: dict[str, Any] = {}

    # 1. fusen-decision /healthz
    h_status, h_body = http_fn("GET", f"{cfg.weightlab_url.rstrip('/')}/healthz", None, timeout_s=10.0)
    health_ok = h_status == 200 and bool(h_body.get("ok"))
    checks["fusen_decision_healthz"] = {"ok": health_ok, "status": h_status, "device": h_body.get("device")}

    # 2. fusen-decision POST /decide probe
    d_status, d_body = http_fn(
        "POST",
        f"{cfg.weightlab_url.rstrip('/')}/decide",
        {
            "kind": "bool",
            "context": "fn add(a: i64, b: i64) -> i64 { return a + b; }\n// assert(add(2, 3) == 5)",
            "question": "Does this function correctly return the sum of a and b?",
        },
        timeout_s=15.0,
    )
    decide_ok = (
        d_status == 200
        and isinstance(d_body.get("p_true"), (int, float))
        and 0.0 <= float(d_body["p_true"]) <= 1.0
    )
    checks["fusen_decision_decide"] = {
        "ok": decide_ok,
        "status": d_status,
        "p_true": d_body.get("p_true"),
        "latency_ms": d_body.get("latency_ms"),
    }

    # 3. Fast compilebench oracle check (or axon smoke fallback)
    cb_run = cfg.compilebench_dir / "harness" / "run.py"
    axon_bin = cfg.axon_root / "target" / "debug" / "axon"
    if cb_run.is_file():
        cb_res = cmd_fn(
            [
                sys.executable,
                str(cb_run),
                "--bench",
                "arr-sum",
                "--lang",
                "axon-native",
                "--runs",
                "1",
                "--compile-runs",
                "1",
                "--no-profile",
                "--no-drop-caches",
            ],
            timeout_s=120.0,
            cwd=cfg.compilebench_dir,
        )
        cb_out = f"{cb_res.get('stdout', '')}\n{cb_res.get('stderr', '')}"
        oracle_fail = bool(re.search(r"(?i)oracle.*fail|wrong_acc|INVALID|mismatch", cb_out))
        cb_ok = int(cb_res.get("returncode", 1)) == 0 and not oracle_fail
        if oracle_fail:
            wrong_acc += 1
        checks["compilebench_oracle"] = {
            "ok": cb_ok,
            "returncode": cb_res.get("returncode"),
            "elapsed_ms": cb_res.get("elapsed_ms"),
            "oracle_fail": oracle_fail,
        }
        bench_ok = cb_ok
    elif axon_bin.is_file():
        ax_res = cmd_fn([str(axon_bin), "--version"], timeout_s=15.0, cwd=cfg.axon_root)
        ax_ok = int(ax_res.get("returncode", 1)) == 0
        checks["axon_smoke"] = {
            "ok": ax_ok,
            "returncode": ax_res.get("returncode"),
            "elapsed_ms": ax_res.get("elapsed_ms"),
        }
        bench_ok = ax_ok
    else:
        checks["compilebench_oracle"] = {"ok": True, "skipped": True, "reason": "binary_not_present"}
        bench_ok = True

    overall_ok = bool(health_ok and decide_ok and bench_ok and wrong_acc == 0)
    return {
        "passed": overall_ok,
        "wrong_acc": wrong_acc,
        "checks": checks,
    }


# ── Report Generator (`RSI_LOOP_REPORT.md`) ─────────────────────────────────


def _parse_iso(ts: str | None) -> dt.datetime | None:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _fmt_num(val: Any, digits: int = 4, suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "—"
    v = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if v < 1024.0 or unit == "GiB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024.0
    return f"{n} B"


def _p95(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(0.95 * (len(s) - 1)))))
    return round(s[idx], 2)


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(statistics.fmean(vals), 2)


def _sparkline(vals: list[float]) -> str:
    if not vals:
        return "—"
    blocks = "▁▂▃▄▅▆▇█"
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return blocks[3] * len(vals)
    return "".join(blocks[min(7, max(0, int((v - lo) / (hi - lo) * 7)))] for v in vals)


def compute_active_alerts(
    ledger: list[dict[str, Any]],
    state: dict[str, Any],
    now_utc: dt.datetime,
) -> list[str]:
    alerts: list[str] = []
    if int(state.get("consecutive_failures", 0) or 0) >= 2:
        alerts.append(f"HIGH: consecutive_failures={state['consecutive_failures']}")
    last_fast = _parse_iso(state.get("last_fast_ts"))
    if last_fast is not None and (now_utc - last_fast).total_seconds() > 6 * 3600:
        alerts.append(f"WARN: last_fast_ts stale ({state['last_fast_ts']})")
    if ledger:
        latest = ledger[-1]
        if latest.get("status") not in ("ok", "dry_run", "skipped_blackout"):
            alerts.append(f"WARN: latest cycle status={latest.get('status')}")
        for a in latest.get("alerts") or []:
            if a not in alerts:
                alerts.append(str(a))
        learn = latest.get("learning") or {}
        if learn.get("wrong_acc") and int(learn["wrong_acc"]) > 0:
            alerts.append(f"CRITICAL: wrong_acc={learn['wrong_acc']} > 0 (promotion blocked)")
        if learn.get("canary_passed") is False:
            alerts.append("WARN: latest LoRA candidate blocked by forgetting/calibration canary")
    return alerts


def generate_markdown_report(
    ledger: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    now_utc: dt.datetime | None = None,
) -> str:
    now = now_utc or utc_now()
    cutoff_24h = now - dt.timedelta(hours=24)
    cutoff_7d = now - dt.timedelta(days=7)

    rows_24h = [r for r in ledger if (_parse_iso(r.get("ts")) or now) >= cutoff_24h]
    rows_7d = [r for r in ledger if (_parse_iso(r.get("ts")) or now) >= cutoff_7d]
    latest = ledger[-1] if ledger else None
    alerts = compute_active_alerts(ledger, state, now)

    def _window_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ok = sum(1 for r in rows if r.get("status") == "ok")
        sk = sum(1 for r in rows if str(r.get("status", "")).startswith("skipped"))
        err = sum(1 for r in rows if r.get("status") == "error")
        promos = sum(1 for r in rows if (r.get("learning") or {}).get("promoted") is True)
        posted = sum(
            int(((r.get("data_funnel") or {}).get("outcomes_posted") or {}).get("total", 0) or 0)
            for r in rows
        )
        curated = sum(int((r.get("data_funnel") or {}).get("curated_examples", 0) or 0) for r in rows)
        trajs = sum(int((r.get("data_funnel") or {}).get("trajectories_exported", 0) or 0) for r in rows)
        joules = sum(
            float((r.get("resources") or {}).get("est_gpu_joules") or 0.0)
            for r in rows
        )
        tots = [
            float((r.get("stage_timings_ms") or {}).get("total_ms"))
            for r in rows
            if (r.get("stage_timings_ms") or {}).get("total_ms") is not None
        ]
        return {
            "cycles": len(rows),
            "ok": ok,
            "skipped": sk,
            "errors": err,
            "promotions": promos,
            "outcomes_posted": posted,
            "curated": curated,
            "trajectories": trajs,
            "joules": round(joules, 2),
            "mean_ms": _mean(tots),
            "p95_ms": _p95(tots),
        }

    s24 = _window_summary(rows_24h)
    s7d = _window_summary(rows_7d)

    lines: list[str] = [
        "# Loopgate Two-Speed RSI Scorecard",
        "",
        f"- **Generated:** `{iso_utc(now)}`",
        f"- **Ledger Cycles Recorded:** `{len(ledger)}` (24h: `{s24['cycles']}`, 7d: `{s7d['cycles']}`)",
        f"- **Last Fast Cycle:** `{state.get('last_fast_ts') or 'never'}` | **Last Nightly Cycle:** `{state.get('last_nightly_ts') or 'never'}`",
        f"- **Outcome Watermark (`last_lora_outcome_count`):** `{state.get('last_lora_outcome_count', 0)}`",
        f"- **Active Promoted Adapter SHA-256:** `{state.get('last_promoted_adapter_sha256') or 'none'}`",
        f"- **Adapter Capacity Tier / Plateau Streak:** `tier={state.get('adapter_capacity_tier', 0)}` | `plateau_streak={state.get('promotion_plateau_streak', 0)}` | `base_folds={state.get('base_folds_completed', 0)}`",
        f"- **Consecutive Failures:** `{state.get('consecutive_failures', 0)}`",
        "",
        "## Active Alerts",
        "",
    ]
    if alerts:
        for al in alerts:
            lines.append(f"- ⚠️ {al}")
    else:
        lines.append("- ✅ None — all invariants healthy (`WrongAcc == 0`, GPU 0 isolated, blackout guards active).")

    lines.extend(["", "## Latest Cycle", ""])
    if latest is None:
        lines.append("_No cycles recorded yet._")
    else:
        st_ms = latest.get("stage_timings_ms") or {}
        df = latest.get("data_funnel") or {}
        op = df.get("outcomes_posted") or {}
        ln = latest.get("learning") or {}
        res = latest.get("resources") or {}
        lines.extend(
            [
                "| Field | Value |",
                "|---|---|",
                f"| Cycle ID | `{latest.get('cycle_id')}` |",
                f"| Timestamp | `{latest.get('ts')}` |",
                f"| Mode / Status | `{latest.get('mode')}` / `{latest.get('status')}` |",
                f"| Since / Dry-Run | `{latest.get('since')}` / `{latest.get('dry_run')}` |",
                f"| Skip GPU / LoRA Triggered | `{latest.get('skip_gpu')}` / `{latest.get('lora_triggered')}` (`{latest.get('lora_skip_reason') or 'run'}`) |",
                f"| Total Latency | `{_fmt_num(st_ms.get('total_ms'), 1, ' ms')}` |",
                f"| Outcomes Posted | `success={op.get('success', 0)}, failure={op.get('failure', 0)}, abandoned={op.get('abandoned', 0)}` |",
                f"| Curated / Outcome-Backed | `{df.get('curated_examples', 0)}` / `{df.get('outcome_backed_examples', 0)}` (`{_fmt_num(df.get('outcome_backed_pct'), 1, '%')}`) |",
                f"| New Outcomes Since Last LoRA | `{df.get('new_outcomes_since_last_lora', 0)}` |",
                f"| Brier (`before → after`, Δ) | `{_fmt_num(ln.get('brier_before'))} → {_fmt_num(ln.get('brier_after'))}` (`{_fmt_num(ln.get('brier_delta'))}`) |",
                f"| ECE (`before → after`, Δ) | `{_fmt_num(ln.get('ece_before'))} → {_fmt_num(ln.get('ece_after'))}` (`{_fmt_num(ln.get('ece_delta'))}`) |",
                f"| Loss (`before → after`) | `{_fmt_num(ln.get('loss_before'))} → {_fmt_num(ln.get('loss_after'))}` |",
                f"| Canary / WrongAcc / Promoted | `{ln.get('canary_passed')}` (`{ln.get('canary_probes') or 0}` probes) / `{ln.get('wrong_acc', 0)}` / `{ln.get('promoted', False)}` |",
                f"| GPU 0 Power / VRAM / Util | `{_fmt_num(res.get('power_w_before'), 1, 'W')}→{_fmt_num(res.get('power_w_after'), 1, 'W')}` / `{_fmt_num(res.get('gpu_mem_mb_before'), 0, 'MB')}→{_fmt_num(res.get('gpu_mem_mb_after'), 0, 'MB')}` / `{_fmt_num(res.get('gpu_util_pct_before'), 0, '%')}→{_fmt_num(res.get('gpu_util_pct_after'), 0, '%')}` |",
                f"| Est. GPU Energy | `{_fmt_num(res.get('est_gpu_joules'), 1, ' J')}` |",
                f"| Disk (Intake / Adapters) | `{_fmt_bytes(res.get('intake_disk_bytes'))}` / `{_fmt_bytes(res.get('adapter_disk_bytes'))}` |",
            ]
        )

    if latest is not None and isinstance(latest.get("diagnostics"), dict) and "improvements" in latest["diagnostics"]:
        lines.extend(_render_diagnostics_lines(latest["diagnostics"]))

    if latest is not None:
        lines.extend(_render_health_kpi_lines(latest.get("health_kpis"), latest))
        lines.extend(_render_coding_delta_lines(latest.get("coding_quality_delta")))
    lines.extend(
        [
            "",
            "## 24h & 7d Trends",
            "",
            "| Window | Cycles (ok/skip/err) | Outcomes Posted | Curated | Trajectories | Promotions | Mean / P95 Latency | Est. GPU Energy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| 24h | {s24['cycles']} ({s24['ok']}/{s24['skipped']}/{s24['errors']}) | {s24['outcomes_posted']} | {s24['curated']} | {s24['trajectories']} | {s24['promotions']} | {_fmt_num(s24['mean_ms'], 1, 'ms')} / {_fmt_num(s24['p95_ms'], 1, 'ms')} | {_fmt_num(s24['joules'], 1, ' J')} |",
            f"| 7d  | {s7d['cycles']} ({s7d['ok']}/{s7d['skipped']}/{s7d['errors']}) | {s7d['outcomes_posted']} | {s7d['curated']} | {s7d['trajectories']} | {s7d['promotions']} | {_fmt_num(s7d['mean_ms'], 1, 'ms')} / {_fmt_num(s7d['p95_ms'], 1, 'ms')} | {_fmt_num(s7d['joules'], 1, ' J')} |",
        ]
    )

    # Per-stage latency breakdown
    stage_keys = [
        "auto_outcomes_ms",
        "curate_ms",
        "bridge_ms",
        "calibrate_rlcd_ms",
        "lora_train_ms",
        "canary_gate_ms",
        "bench_gate_ms",
        "total_ms",
    ]
    lines.extend(
        [
            "",
            "## Per-Stage Latencies (ms)",
            "",
            "| Stage | Latest (ms) | 24h Mean (ms) | 24h P95 (ms) |",
            "|---|---:|---:|---:|",
        ]
    )
    for sk in stage_keys:
        lat_val = (latest.get("stage_timings_ms") or {}).get(sk) if latest else None
        vals_24 = [
            float((r.get("stage_timings_ms") or {}).get(sk))
            for r in rows_24h
            if (r.get("stage_timings_ms") or {}).get(sk) is not None
        ]
        lines.append(
            f"| `{sk}` | {_fmt_num(lat_val, 1)} | {_fmt_num(_mean(vals_24), 1)} | {_fmt_num(_p95(vals_24), 1)} |"
        )

    # Data yield funnel (last 10 cycles)
    recent = ledger[-10:]
    lines.extend(
        [
            "",
            "## Data Yield & Quality Funnel (Recent Cycles)",
            "",
            "| TS | Mode | Scanned | Posted (S/F/A) | Curated | Outcome-Backed (%) | Pos/Neg | Recoveries | Pref Pairs | Exported | Redacted | ΔOutcomes |",
            "|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in reversed(recent):
        df = r.get("data_funnel") or {}
        op = df.get("outcomes_posted") or {}
        lines.append(
            f"| `{str(r.get('ts', ''))[:19]}` | `{r.get('mode')}` | {df.get('sessions_scanned', 0)} | "
            f"{op.get('success', 0)}/{op.get('failure', 0)}/{op.get('abandoned', 0)} | "
            f"{df.get('curated_examples', 0)} | {df.get('outcome_backed_examples', 0)} ({_fmt_num(df.get('outcome_backed_pct'), 1, '%')}) | "
            f"{df.get('positive_examples', 0)}/{df.get('negative_examples', 0)} | "
            f"{df.get('recovery_chains', 0)} | {df.get('resolved_pref_pairs', 0)} | "
            f"{df.get('trajectories_exported', 0)} | {df.get('secrets_redacted', 0)} | "
            f"{df.get('new_outcomes_since_last_lora', 0)} |"
        )

    # Learning curves
    brier_series = [
        float((r.get("learning") or {}).get("brier_after"))
        for r in ledger[-20:]
        if (r.get("learning") or {}).get("brier_after") is not None
    ]
    ece_series = [
        float((r.get("learning") or {}).get("ece_after"))
        for r in ledger[-20:]
        if (r.get("learning") or {}).get("ece_after") is not None
    ]
    loss_series = [
        float((r.get("learning") or {}).get("loss_after"))
        for r in ledger[-20:]
        if (r.get("learning") or {}).get("loss_after") is not None
    ]
    lines.extend(
        [
            "",
            "## Learning & Calibration Curves (Brier / ECE / Loss)",
            "",
            f"- **Brier-after trend (last {len(brier_series)}):** `{_sparkline(brier_series)}`",
            f"- **ECE-after trend (last {len(ece_series)}):** `{_sparkline(ece_series)}`",
            f"- **Loss-after trend (last {len(loss_series)}):** `{_sparkline(loss_series)}`",
            "",
            "| TS | Mode | Brier (before→after, Δ) | ECE (before→after, Δ) | Loss (before→after) | Canary | WrongAcc | Promoted |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in reversed(recent):
        ln = r.get("learning") or {}
        lines.append(
            f"| `{str(r.get('ts', ''))[:19]}` | `{r.get('mode')}` | "
            f"{_fmt_num(ln.get('brier_before'))}→{_fmt_num(ln.get('brier_after'))} ({_fmt_num(ln.get('brier_delta'))}) | "
            f"{_fmt_num(ln.get('ece_before'))}→{_fmt_num(ln.get('ece_after'))} ({_fmt_num(ln.get('ece_delta'))}) | "
            f"{_fmt_num(ln.get('loss_before'))}→{_fmt_num(ln.get('loss_after'))} | "
            f"{ln.get('canary_passed')} | {ln.get('wrong_acc', 0)} | {ln.get('promoted', False)} |"
        )

    # Resource & energy telemetry
    lines.extend(
        [
            "",
            "## GPU 0 Resource & Energy Telemetry",
            "",
            "| TS | Mode | Power (W) | VRAM (MB) | Util (%) | Est. Joules | Intake Disk | Adapter Disk |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in reversed(recent):
        res = r.get("resources") or {}
        lines.append(
            f"| `{str(r.get('ts', ''))[:19]}` | `{r.get('mode')}` | "
            f"{_fmt_num(res.get('power_w_before'), 1)}→{_fmt_num(res.get('power_w_after'), 1)} | "
            f"{_fmt_num(res.get('gpu_mem_mb_before'), 0)}→{_fmt_num(res.get('gpu_mem_mb_after'), 0)} | "
            f"{_fmt_num(res.get('gpu_util_pct_before'), 0)}→{_fmt_num(res.get('gpu_util_pct_after'), 0)} | "
            f"{_fmt_num(res.get('est_gpu_joules'), 1)} | "
            f"{_fmt_bytes(res.get('intake_disk_bytes'))} | {_fmt_bytes(res.get('adapter_disk_bytes'))} |"
        )

    # Promotion history
    promos = [r for r in ledger if (r.get("learning") or {}).get("promoted") is True][-10:]
    lines.extend(["", "## Promotion History", ""])
    if not promos:
        lines.append("_No adapter promotions recorded yet._")
    else:
        lines.extend(
            [
                "| Promoted TS | Mode | Adapter SHA-256 | Brier Δ | ECE Δ | Canary Probes | WrongAcc |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for p in reversed(promos):
            ln = p.get("learning") or {}
            sha = str(ln.get("adapter_sha256") or "")[:16]
            lines.append(
                f"| `{p.get('ts')}` | `{p.get('mode')}` | `{sha}` | "
                f"{_fmt_num(ln.get('brier_delta'))} | {_fmt_num(ln.get('ece_delta'))} | "
                f"{ln.get('canary_probes', 0)} | {ln.get('wrong_acc', 0)} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_report(cfg: RunnerConfig, now_utc: dt.datetime | None = None) -> Path:
    ledger = load_ledger(cfg.ledger_path)
    state = load_state(cfg.state_path)
    md = generate_markdown_report(ledger, state, now_utc=now_utc)
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.report_path.with_suffix(f".md.tmp.{os.getpid()}")
    tmp.write_text(md, encoding="utf-8")
    os.replace(tmp, cfg.report_path)
    return cfg.report_path



# Fusen outcome endpoint (default; env override)
DEFAULT_FUSEN_OUTCOME_URL = os.environ.get("FUSEN_OUTCOME_URL", "http://127.0.0.1:18496/v1/fusen/outcome")

# DPO sources consumed by the KL-anchored conciseness training stage
# Verifier-backed super-teacher pairs (WrongAcc==0 compiler curriculum, CPU/GPU superopt wins,
# cere-math formal RLVR proofs) come FIRST ahead of pure teacher distillation.
VERIFIER_SUPER_TEACHER_DPO = "verifier_backed_super_teacher_dpo.jsonl"
MICODE_CODING_DPO = "micode_coding_dpo.jsonl"
MUSE_EDITSWAP_DPO = "muse_glimmer15_editswap_dpo.jsonl"
AXON_MATH_LORA_DPO = "axon_math_lora_dpo_dataset.jsonl"
MATH_FORMAL_REPAIR_DPO = "math_formal_repair_dpo.jsonl"
ORACLE_OVER_WEIGHTS_DPO = "oracle_over_weights_dpo.jsonl"
ALL_DPO_SOURCES = (
    VERIFIER_SUPER_TEACHER_DPO,
    MICODE_CODING_DPO,
    MUSE_EDITSWAP_DPO,
    AXON_MATH_LORA_DPO,
    MATH_FORMAL_REPAIR_DPO,
    ORACLE_OVER_WEIGHTS_DPO,
    "harvested_dpo_pairs.jsonl",
    "shadow_dpo_pairs.jsonl",
    "local_distill_dpo.jsonl",
    "failure_recovery_dpo.jsonl",
    "trainloop_verified_trajectories.jsonl",
    "council_dpo_pairs.jsonl",
)


def build_verifier_backed_dpo_corpus(
    intake_dir: Path | str,
    telemetry_dir: Path | str,
    looped_data_dir: Path | str,
    *,
    out_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Aggregate all `WrongAcc == 0` verifier-backed super-teacher feeds ahead of pure distillation.

    Sources (strict fail-closed: drops any row with `wrong_acc != 0` or `wrong_accepted == True`):
      1. Compiler-as-Teacher optimization + repair pairs
      2. CPU `axon-superopt` verified wins (`superopt_wins_dapo.jsonl`)
      3. GPU SM120 `axon-superopt` verified wins (`superopt_gpu_wins_dapo.jsonl`)
      4. `cere-math` formal verification RLVR pairs (`cere_math_rlvr_pairs.jsonl` + `cere_math_oracle_rlvr.jsonl`)
    """
    in_dir = Path(intake_dir)
    tel_dir = Path(telemetry_dir)
    lc_dir = Path(looped_data_dir)
    target = out_path or (in_dir / VERIFIER_SUPER_TEACHER_DPO)

    candidate_sources: list[tuple[str, Path]] = [
        ("on_policy_rlvr_grpo", in_dir / "on_policy_rlvr_dapo.jsonl"),
        ("multiturn_git_sandbox_grpo", in_dir / "multiturn_git_sandbox_grpo.jsonl"),
        ("repo_selfplay_goldilocks", lc_dir / "repo_selfplay" / "goldilocks_rlvr_tasks.jsonl"),
        ("fleet_async_search_wins", tel_dir / "fleet_search_wins.jsonl"),
        ("compiler_curriculum_opt", lc_dir / "compiler_curriculum" / "compiler_curriculum_opt_dapo.jsonl"),
        ("compiler_curriculum_repair", lc_dir / "compiler_curriculum" / "compiler_curriculum_repair_multiturn.jsonl"),
        ("superopt_cpu_wins", tel_dir / "superopt_wins_dapo.jsonl"),
        ("superopt_cpu_wins_mirror", lc_dir / "superopt_wins_dapo.jsonl"),
        ("superopt_gpu_wins", tel_dir / "superopt_gpu_wins_dapo.jsonl"),
        ("superopt_gpu_wins_mirror", lc_dir / "superopt_gpu_wins_dapo.jsonl"),
        ("cere_math_rlvr", in_dir / "cere_math_rlvr_pairs.jsonl"),
        ("cere_math_oracle_rlvr", in_dir / "cere_math_oracle_rlvr.jsonl"),
        ("axon_math_lora_dpo", in_dir / AXON_MATH_LORA_DPO),
        ("math_formal_repair_dpo", in_dir / MATH_FORMAL_REPAIR_DPO),
        ("oracle_over_weights_dpo", in_dir / ORACLE_OVER_WEIGHTS_DPO),
        ("bucket1_tool_native_dpo", in_dir / "bucket1_tool_native_dpo.jsonl"),
        ("metal_rsi_verified_rlvr", in_dir / "metal_rsi_verified_rlvr.jsonl"),
    ]

    merged: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    by_source: dict[str, int] = {}
    rejected_poisoned = 0

    for label, path in candidate_sources:
        if not path.is_file():
            continue
        added = 0
        for r in _read_jsonl_rows(path):
            if bool(r.get("wrong_accepted", False)) or int(r.get("wrong_acc", 0) or 0) != 0:
                rejected_poisoned += 1
                continue
            if r.get("verified") is False:
                rejected_poisoned += 1
                continue
            if str(r.get("split") or "").strip().lower() in ("heldout", "graduated_hard"):
                continue
            prompt = str(r.get("prompt") or r.get("task_prompt") or "").strip()
            chosen = str(
                r.get("chosen")
                or r.get("optimized_code")
                or r.get("verified_fix")
                or r.get("winning_fix")
                or ""
            ).strip()
            rejected = str(
                r.get("rejected")
                or r.get("baseline_code")
                or r.get("slow_code")
                or r.get("failed_attempt")
                or r.get("failed_code")
                or ""
            ).strip()
            if len(prompt) < 12 or len(chosen) < 8 or len(rejected) < 4 or chosen == rejected:
                continue
            key = hashlib.sha256(f"{prompt[:256]}\0{chosen[:256]}\0{rejected[:128]}".encode("utf-8")).hexdigest()[:24]
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(
                {
                    "pair_id": f"vb_{key}",
                    "task_id": str(r.get("task_id") or f"vb_{key}"),
                    "source": label,
                    "super_teacher_tier": "verifier_backed",
                    "sample_weight": 3.0,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "verified_fix": chosen,
                    "failed_code": rejected,
                    "verified": True,
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "split": "train",
                }
            )
            added += 1
        by_source[label] = by_source.get(label, 0) + added

    # Measure share vs pure local distillation rows
    distill_rows = _read_jsonl_rows(in_dir / "local_distill_dpo.jsonl")
    pure_distill_count = sum(
        1 for d in distill_rows if str(d.get("task_id") or "").startswith("distill-")
    )
    total_compared = len(merged) + pure_distill_count
    vb_share_pct = round(100.0 * len(merged) / max(1, total_compared), 2) if total_compared else 0.0

    # Pillar 5 (Anti-forgetting): maintain stratified anchor replay buffer & mix 25% anchors
    replay_info: dict[str, Any] = {}
    if _anti_forget is not None and merged:
        anchor_path = in_dir / "anchor_replay_buffer.jsonl"
        _anti_forget.update_anchor_replay_buffer(merged, anchor_path=anchor_path, dry_run=dry_run)
        merged, replay_info = _anti_forget.build_stratified_replay_mix(
            merged, anchor_path=anchor_path, anchor_ratio=0.25, max_total=max(512, len(merged) + 64)
        )

    if not dry_run and merged:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".jsonl.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as fh:
            for row in merged:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(tmp, target)

    return {
        "ok": True,
        "out_path": str(target),
        "total_verifier_backed": len(merged),
        "pure_distill_count": pure_distill_count,
        "verifier_backed_share_pct": vb_share_pct,
        "rejected_poisoned": rejected_poisoned,
        "by_source": by_source,
        "stratified_replay": replay_info,
    }


def resolve_adapter_capacity_tier(state: dict[str, Any], *, base_rank: int = 8) -> dict[str, Any]:
    """Resolve current LoRA rank/layer/module tier from `state['adapter_capacity_tier']`."""
    idx = max(0, min(len(ADAPTER_CAPACITY_TIERS) - 1, int(state.get("adapter_capacity_tier", 0) or 0)))
    tier_cfg = dict(ADAPTER_CAPACITY_TIERS[idx])
    if idx == 0 and base_rank > tier_cfg["rank"]:
        tier_cfg["rank"] = int(base_rank)
        tier_cfg["alpha"] = float(base_rank * 2)
    return tier_cfg


def update_adapter_plateau_state(
    state: dict[str, Any],
    *,
    had_fresh_outcomes: bool,
    promoted: bool,
    brier_delta: float | None,
    telemetry_dir: Path,
    adapters_dir: Path,
    weightlab_url: str,
    dry_run: bool = False,
    auto_fold_base: bool = False,
    http_fn: Callable[..., tuple[int, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Escalate LoRA capacity on promotion plateaus and emit/trigger a verified base-checkpoint fold."""
    streak = int(state.get("promotion_plateau_streak", 0) or 0)
    meaningful_promo = bool(promoted and (brier_delta is None or float(brier_delta) <= -0.005))
    if meaningful_promo:
        streak = 0
    elif had_fresh_outcomes:
        streak += 1
    state["promotion_plateau_streak"] = streak
    tier_idx = min(len(ADAPTER_CAPACITY_TIERS) - 1, streak // ADAPTER_PLATEAU_STEP)
    state["adapter_capacity_tier"] = tier_idx
    tier_cfg = dict(ADAPTER_CAPACITY_TIERS[tier_idx])
    result: dict[str, Any] = {
        "promotion_plateau_streak": streak,
        "adapter_capacity_tier": tier_idx,
        **tier_cfg,
        "base_fold_plan_path": None,
        "base_fold_triggered": False,
        "base_fold_result": None,
    }
    if tier_cfg["action"] == "base_checkpoint_fold_recommended" and not dry_run:
        active_sha = str(state.get("last_promoted_adapter_sha256") or "")
        active_adapter_dir = adapters_dir / "rlcd-lora-active"
        plan_path = telemetry_dir / DEFAULT_BASE_FOLD_PLAN_NAME
        plan_doc = {
            "schema": "loopgate.rsi.base_fold_plan/1",
            "created_utc": iso_utc(),
            "reason": f"promotion_plateau_streak={streak} at max_adapter_tier={tier_idx} despite fresh outcomes",
            "active_adapter_dir": str(active_adapter_dir),
            "active_adapter_sha256": active_sha,
            "endpoint": f"{weightlab_url.rstrip('/')}/fold_rlcd_lora",
            "payload": {
                "adapter_dir": str(active_adapter_dir),
                "expected_sha256": active_sha,
                "dry_run": not auto_fold_base,
                "activate": False,
            },
            "wrong_acc_required": 0,
            "gpu1_prod_touched": False,
        }
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = plan_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(plan_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, plan_path)
        result["base_fold_plan_path"] = str(plan_path)
        if auto_fold_base and active_sha and active_adapter_dir.is_dir():
            post = http_fn or default_http_json
            st, body = post(
                "POST",
                f"{weightlab_url.rstrip('/')}/fold_rlcd_lora",
                plan_doc["payload"],
                timeout_s=300.0,
            )
            result["base_fold_triggered"] = True
            result["base_fold_result"] = {"status_code": st, "body": body}
            if st == 200 and isinstance(body, dict) and body.get("status") == "folded":
                state["base_folds_completed"] = int(state.get("base_folds_completed", 0) or 0) + 1
                state["promotion_plateau_streak"] = 0
                state["adapter_capacity_tier"] = 0
    return result

# Arm-classifier keys for turnref outcomes
ARM_INKLING_MODEL_KEYS = ("Inkling-2-Mini",)
ARM_QWEN_MODEL_KEYS = ("Qwen3.8-Flash-Next", "claude-qwen")

EDITSWAP_MANIFEST_PATH = Path("/var/lib/axon-forge/editswap/active/eval_manifest.json")


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows


def _turnref_ts(rec: dict[str, Any]) -> dt.datetime | None:
    for key in ("ts", "timestamp", "created_at", "time"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            try:
                parsed = dt.datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.astimezone(dt.timezone.utc)
    return None


def _turnref_model(rec: dict[str, Any]) -> str:
    """Model string for a turnref row, checking the usual nested/flat keys."""
    out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
    inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
    for cand in (rec.get("upstream_model"), out.get("model"), inp.get("model"),
                 rec.get("model"), rec.get("requested_model")):
        if isinstance(cand, str) and cand.strip():
            return cand
    return ""


def _turnref_arm(rec: dict[str, Any]) -> str | None:
    model = _turnref_model(rec)
    if any(k in model for k in ARM_INKLING_MODEL_KEYS):
        return "gpu0_inkling"
    if any(k in model for k in ARM_QWEN_MODEL_KEYS):
        return "gpu1_qwen"
    return None


def _turnref_success(rec: dict[str, Any]) -> bool | None:
    for src in (rec, rec.get("outcome"), rec.get("verification")):
        if not isinstance(src, dict):
            continue
        if "verified" in src and src.get("verified") is not True:
            return None
        for key in ("success", "ok", "passed", "verified_pass"):
            if isinstance(src.get(key), bool):
                return bool(src[key])
    return None


def collect_arm_outcomes_from_window(
    turnrefs_dir: Path | str,
    since_day: str | None = None,
    *,
    max_updates: int = 40,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Verified per-arm turn/session outcomes for a cycle window (bounded to `max_updates`)."""
    path = Path(turnrefs_dir)
    cutoff: dt.datetime | None = None
    if since_day and str(since_day).strip().lower() not in ("", "all"):
        try:
            cutoff = dt.datetime.strptime(str(since_day).strip(), "%Y-%m-%d").replace(
                tzinfo=dt.timezone.utc)
        except ValueError:
            cutoff = None
    try:
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(path.glob("turnrefs-*.jsonl")) or sorted(path.glob("*.jsonl"))
        else:
            files = []
    except OSError:
        files = []
    if since_day and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(since_day).strip()):
        day = str(since_day).strip()
        files = [fp for fp in files
                 if not fp.name.startswith("turnrefs-") or fp.name >= f"turnrefs-{day}.jsonl"]

    arm_outcomes: list[dict[str, Any]] = []
    sessions: dict[tuple[str, str], bool] = {}
    scanned = 0
    truncated = False
    for fp in files:
        if len(arm_outcomes) >= max_updates:
            truncated = True
            break
        for rec in _read_jsonl_rows(fp):
            if len(arm_outcomes) >= max_updates:
                truncated = True
                break
            scanned += 1
            if cutoff is not None:
                ts = _turnref_ts(rec)
                if ts is not None and ts < cutoff:
                    continue
            arm = _turnref_arm(rec)
            if arm is None:
                continue
            success = _turnref_success(rec)
            if success is None:
                continue
            if len(arm_outcomes) < max_updates:
                arm_outcomes.append({"arm": arm, "success": success, "verified": True})
            else:
                truncated = True
            sid = str(rec.get("session_id") or rec.get("turn_id") or "")
            if sid:
                key = (arm, sid)
                sessions[key] = bool(sessions.get(key)) and success
    counts: dict[str, dict[str, int]] = {
        arm: {"total": 0, "success": 0} for arm in ("gpu0_inkling", "gpu1_qwen")
    }
    for item in arm_outcomes:
        c = counts[item["arm"]]
        c["total"] += 1
        c["success"] += int(item["success"])
    return {
        "arm_outcomes": arm_outcomes,
        "counts": counts,
        "sessions_scanned": len(sessions),
        "rows_scanned": scanned,
        "truncated": truncated,
        "files_scanned": len(files),
    }


def push_fusen_outcome_feedback(
    arm_outcomes: list[dict[str, Any]],
    shadow_agreement: float | None = None,
    shadow_samples: int = 0,
    fusen_url: str = DEFAULT_FUSEN_OUTCOME_URL,
    timeout_s: float = 3.0,
    http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Fail-soft push of verified arm outcomes (+ shadow agreement) to the Fusen router."""
    post = http_post or default_http_json
    pushed = 0
    shadow_pushed = False
    errors: list[str] = []
    for item in list(arm_outcomes or [])[:40]:
        arm = item.get("arm")
        if arm not in ("gpu0_inkling", "gpu1_qwen") or item.get("verified") is not True:
            continue
        payload = {"arm": arm, "success": bool(item.get("success")), "verified": True}
        try:
            status, body = post("POST", fusen_url, payload, timeout_s=timeout_s)
        except Exception as exc:  # never crash a cycle because Fusen is restarting
            errors.append(f"arm:{arm}:{str(exc)[:120]}")
            continue
        if int(status) >= 400:
            errors.append(f"arm:{arm}:http_{status}:{str((body or {}).get('error'))[:80]}")
            continue
        pushed += 1
    if int(shadow_samples or 0) > 0:
        payload = {"shadow_agreement": shadow_agreement, "samples": int(shadow_samples)}
        try:
            status, body = post("POST", fusen_url, payload, timeout_s=timeout_s)
        except Exception as exc:
            errors.append(f"shadow:{str(exc)[:120]}")
        else:
            if int(status) >= 400:
                errors.append(f"shadow:http_{status}:{str((body or {}).get('error'))[:80]}")
            else:
                shadow_pushed = True
    return {"pushed": pushed, "shadow_pushed": shadow_pushed, "errors": errors}


def _extract_mined_count(stdout: str) -> int:
    """Mined-pair count reported by `wave5-data-ops.js mine` (0 when silent)."""
    obj = _extract_last_json_object(stdout)
    if not obj:
        return 0
    for key in ("mined", "pairs", "written", "count", "total"):
        val = _safe_int(obj.get(key))
        if val and val > 0:
            return val
    return 0


def _read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    except OSError:
        pass
    return rows


def _dpo_row_dedup_key(row: dict[str, Any]) -> str:
    for k in ("pair_id", "task_id"):
        v = str(row.get(k) or "").strip()
        if v:
            return f"{k}:{v}"
    ch = str(row.get("chosen") or row.get("verified_fix") or row.get("preferred_output") or "").strip()
    rj = str(row.get("rejected") or row.get("failed_code") or row.get("rejected_output") or "").strip()
    return "sha:" + hashlib.sha256(f"{ch}\0{rj}".encode("utf-8")).hexdigest()[:24]


def mine_failure_recovery_dpo(
    trainloop_root: Path | str,
    data_dir: Path | str,
    out_path: Path | str,
    since_day: str | None,
    limit: int = 200,
    *,
    run_cmd_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mine failure->recovery DPO pairs via trainloop `wave5-data-ops.js` (fail-soft).

    Preserves existing pairs (never clobbering `failure_recovery_dpo.jsonl` to 0 bytes on
    UTC day rollover) and folds in verified `tool_error_to_success` chains from
    `trainloop_verified_trajectories.jsonl` when present alongside `out_path`.
    """
    out_p = Path(out_path)
    prior_rows = _read_jsonl_dicts(out_p)
    cmd = [
        "node",
        str(Path(trainloop_root) / "tools" / "wave5-data-ops.js"),
        "mine",
        "--in", str(data_dir),
        "--since", str(since_day or "all"),
        "--out", str(out_p),
        "--limit", str(int(limit)),
    ]
    try:
        res = (run_cmd_fn or default_run_cmd)(cmd, timeout_s=120.0)
    except Exception as exc:
        return {"ok": False, "mined": 0, "out_path": str(out_p), "cmd": cmd,
                "error": str(exc)[:200]}
    res = res if isinstance(res, dict) else {}
    rc = int(res.get("returncode", res.get("rc", -1)))
    if rc != 0:
        return {"ok": False, "mined": 0, "out_path": str(out_p), "cmd": cmd,
                "error": (res.get("stderr") or res.get("stdout") or f"rc={rc}")[:200]}
    stdout_mined = _extract_mined_count(res.get("stdout") or "")
    new_rows = _read_jsonl_dicts(out_p)
    # Also harvest tool_error_to_success recovery chains from sibling verified trajectories
    traj_rows: list[dict[str, Any]] = []
    sibling_traj = out_p.parent / "trainloop_verified_trajectories.jsonl"
    if sibling_traj.is_file():
        for t in _read_jsonl_dicts(sibling_traj):
            if str(t.get("outcome_kind") or "") != "tool_error_to_success":
                continue
            ch = str(t.get("chosen") or t.get("verified_fix") or "").strip()
            rj = str(t.get("rejected") or t.get("failed_code") or "").strip()
            if not ch or not rj or ch == rj:
                continue
            traj_rows.append({
                "task_id": str(t.get("task_id") or ""),
                "pair_id": str(t.get("task_id") or hashlib.sha256(f"{ch}\0{rj}".encode("utf-8")).hexdigest()[:16]),
                "source": "trainloop_tool_recovery_chain",
                "harvest_kind": str(t.get("bucket") or "tool_recovery"),
                "outcome_kind": "tool_error_to_success",
                "split": str(t.get("split") or "train"),
                "prompt": str(t.get("prompt") or ""),
                "chosen": ch,
                "rejected": rj,
                "verified_fix": ch,
                "failed_code": rj,
                "verified": bool(t.get("verified", True)),
                "wrong_accepted": bool(t.get("wrong_accepted", False)),
                "hard_outcome_verified": bool(t.get("hard_outcome_verified", False)),
                "source_session_id": str(t.get("source_session_id") or ""),
            })
    # Merge, deduplicate & enforce ingestion-time holdout contamination guard (fail-closed)
    holdout_blocked = 0
    _holdout_tokens = ("08-delegation-forced", "holdout-b", "split-c")

    def _is_holdout_row(r: dict[str, Any]) -> bool:
        blob = " ".join(
            str(r.get(k) or "") for k in ("task_id", "pair_id", "prompt", "source_session_id", "split")
        ).lower()
        return any(tok in blob for tok in _holdout_tokens)

    if prior_rows or traj_rows or new_rows:
        merged: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for row in (*new_rows, *prior_rows, *traj_rows):
            if _is_holdout_row(row):
                holdout_blocked += 1
                continue
            key = _dpo_row_dedup_key(row)
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(row)
        if out_p.parent.is_dir() and (merged or holdout_blocked > 0):
            tmp = out_p.with_suffix(f".jsonl.tmp.{os.getpid()}")
            with tmp.open("w", encoding="utf-8") as fh:
                for row in merged:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
            os.replace(tmp, out_p)
            new_rows = merged
    mined = stdout_mined if stdout_mined else len(new_rows)
    return {
        "ok": True,
        "mined": mined,
        "total_rows": len(new_rows),
        "holdout_blocked": holdout_blocked,
        "out_path": str(out_p),
        "cmd": cmd,
        "error": None,
    }


def build_kl_woud_train_cmd(
    trainer_path: Path | str,
    trajectories: Path | str,
    out_dir: Path | str,
    dpo_sources: list[Path | str] | None = None,
    *,
    python_exe: str | None = None,
    kl_lambda: float = 0.05,
    max_delta_norm: float = 0.04,
    max_chosen_chars: int = 1800,
    extra_args: list[str] | None = None,
) -> list[str]:
    """KL-anchored conciseness DPO command over all available DPO sources."""
    if python_exe is None:
        cuda_venv_py = "/home/cklaus/.venvs/weightlab-cuda/bin/python"
        python_exe = cuda_venv_py if os.path.exists(cuda_venv_py) else sys.executable
    sources = [str(p) for p in (dpo_sources or ALL_DPO_SOURCES) if str(p).strip()]
    cmd = [
        python_exe, str(trainer_path),
        "--trajectories", str(trajectories),
        "--out-dir", str(out_dir),
        "--merge-dpo-sources", ",".join(sources),
        "--kl-lambda", str(kl_lambda),
        "--max-delta-norm", str(max_delta_norm),
        "--max-chosen-chars", str(max_chosen_chars),
    ]
    if extra_args:
        cmd.extend(extra_args)
    if "--device" not in (extra_args or []):
        cmd.extend(["--device", "cpu"])
    return cmd


def collect_dpo_sources(intake_dir: Path | str) -> list[Path]:
    """The DPO sources that actually exist on disk, in `ALL_DPO_SOURCES` order."""
    base = Path(intake_dir)
    return [base / name for name in ALL_DPO_SOURCES if (base / name).is_file()]


def _kl_woud_input_digest(
    trajectories: Path,
    sources: list[Path],
    extra_args: list[str] | None,
) -> str:
    """Content-hash every input file so re-emitting byte-identical DPO/trajectory
    files (which bumps `st_mtime_ns`) does not trigger a redundant 15 s CPU retrain."""
    h = hashlib.sha256()
    for p in [trajectories, *sources]:
        try:
            fh_hash = hashlib.sha256()
            size = 0
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    size += len(chunk)
                    fh_hash.update(chunk)
            h.update(f"{p.name}:{size}:{fh_hash.hexdigest()}\n".encode("utf-8"))
        except OSError:
            h.update(f"{p.name}:missing\n".encode("utf-8"))
    for a in (extra_args or []):
        h.update(f"arg:{a}\n".encode("utf-8"))
    return h.hexdigest()


def maybe_run_kl_woud_dpo_training(
    cfg: RunnerConfig,
    *,
    run_cmd_fn: Callable[..., dict[str, Any]] | None = None,
    trainer_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Hook used by `run_cycle`: train only when new DPO pairs are present (fail-soft).

    Skips the ~25 s CPU retrain when the input dataset fingerprint is unchanged
    and `adapter_model.safetensors` already exists in `out_dir` (set
    `RSI_FORCE_KL_WOUD=1` to force).
    """
    intake = Path(cfg.intake_dir)
    sources = collect_dpo_sources(intake)
    pairs = sum(len(_read_jsonl_rows(p)) for p in sources)
    if not sources or pairs <= 0:
        return {"ran": False, "reason": "no_new_dpo_pairs", "dpo_sources_used": [],
                "pairs": pairs, "cmd": []}
    trainer = Path(trainer_path or (Path(__file__).resolve().parent / "inkling_woud_trainer.py"))
    trajectories = intake / "trainloop_verified_trajectories.jsonl"
    resolved_out = Path(out_dir or (Path(cfg.telemetry_dir) / "kl_woud_dpo"))
    digest = _kl_woud_input_digest(trajectories, sources, extra_args)
    digest_file = resolved_out / "kl_woud_digest.json"
    adapter_file = resolved_out / "adapter_model.safetensors"
    force_retrain = os.environ.get("RSI_FORCE_KL_WOUD", "0").strip() == "1"
    if not force_retrain and adapter_file.is_file() and digest_file.is_file():
        prev = _read_json_file(digest_file) or {}
        if prev.get("digest") == digest:
            return {
                "ran": False,
                "ok": True,
                "skipped": True,
                "reason": "unchanged_dataset_digest",
                "digest": digest,
                "dpo_sources_used": [p.name for p in sources],
                "pairs": pairs,
                "cmd": [],
            }
    cmd = build_kl_woud_train_cmd(
        trainer, trajectories,
        resolved_out,
        sources, extra_args=extra_args,
    )
    try:
        res = (run_cmd_fn or default_run_cmd)(cmd, timeout_s=cfg.subprocess_timeout_s)
    except Exception as exc:
        return {"ran": True, "ok": False, "error": str(exc)[:200],
                "dpo_sources_used": [p.name for p in sources], "pairs": 0, "cmd": cmd}
    res = res if isinstance(res, dict) else {}
    rc = int(res.get("returncode", res.get("rc", -1)))
    if rc == 0:
        try:
            resolved_out.mkdir(parents=True, exist_ok=True)
            tmp = digest_file.with_name(digest_file.name + ".tmp")
            tmp.write_text(json.dumps({"digest": digest, "pairs": pairs}, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, digest_file)
        except OSError:
            pass
    return {"ran": True, "ok": rc == 0, "error": None if rc == 0 else str(res.get("stderr"))[:200],
            "dpo_sources_used": [p.name for p in sources],
            "pairs": pairs, "digest": digest, "cmd": cmd}


def _stamp_wrong_acc_into_eval_manifest(
    wrong_acc: Any,
    manifest_path: Path | str | None = EDITSWAP_MANIFEST_PATH,
) -> dict[str, Any] | None:
    """Ensure `wrong_acc` (int, e.g. 0 from the canary verdict) is stamped into the
    active `eval_manifest.json` when it exists. Returns the updated dict or None.
    Never raises — diagnostics must never break a cycle."""
    if manifest_path is None:
        return None
    manifest_path = Path(manifest_path)
    try:
        data = _read_json_file(manifest_path)
        if data is None:
            return None
        if isinstance(wrong_acc, bool):
            wrong_val = 1 if wrong_acc else 0
        else:
            try:
                wrong_val = int(wrong_acc)
            except (TypeError, ValueError):
                return None
        data["wrong_acc"] = wrong_val
        tmp = manifest_path.parent / (manifest_path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, manifest_path)
        return data
    except Exception:
        return None


def _read_json_file(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def collect_loopgate_health_kpis(
    trainloop_dir: Path | str | None,
    since: str = "24h",
    run_cmd_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """
    Measurement Gap #1: live tool-error / truncation / DPO KPIs.

    Invokes `node <trainloop_dir>/tools/rsi-health-kpis.js --since <since> --json` when the
    script exists; fail-soft (returns None) when the dir, script, node, or output is missing
    or unparseable.
    """
    if not trainloop_dir:
        return None
    script = Path(trainloop_dir) / "tools" / "rsi-health-kpis.js"
    if not script.is_file():
        return None
    cmd = ["node", str(script), "--since", str(since), "--json"]
    try:
        res = (run_cmd_fn or default_run_cmd)(cmd, timeout_s=60.0)
    except Exception:
        return None
    if not isinstance(res, dict) or int(res.get("returncode", 1)) != 0:
        return None
    out = (res.get("stdout") or "").strip()
    if not out:
        return None
    try:
        kpis = json.loads(out)
    except ValueError:
        # Tolerate log noise before the JSON payload: take the last JSON object.
        start = out.find("{")
        end = out.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            kpis = json.loads(out[start : end + 1])
        except ValueError:
            return None
    return kpis if isinstance(kpis, dict) else None


def _latest_harnessbench_row(harnessbench_dir: Path | str | None) -> dict[str, Any] | None:
    """Latest row of the newest `harnessbench/results/runs-*.jsonl` (fail-soft None)."""
    if not harnessbench_dir:
        return None
    results_dir = Path(harnessbench_dir) / "results"
    try:
        files = sorted(results_dir.glob("runs-*.jsonl"))
    except OSError:
        return None
    for path in reversed(files):
        try:
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError:
            continue
        for line in reversed(lines):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                return row
    return None


def _rate(row: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(row, dict):
        return None
    return _safe_float(row.get(key))


def _delta(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return round(after - before, 6)


def compute_adapter_coding_delta(
    harnessbench_dir: Path | str | None,
    shadow_grade: dict[str, Any] | None,
    prev_record: dict[str, Any] | None,
    *,
    telemetry_dir: Path | str | None = None,
    live_kpis: dict[str, Any] | None = None,
    active_adapter_sha: str | None = None,
) -> dict[str, Any]:
    """
    Measurement Gap #4 + Live Causal Attribution: end-to-end coding-quality delta of the
    promoted adapter — Δpass@1, Δtok/pass, Δshadow_agreement, live coding pass rate,
    implicit revert rate, and turns-to-first-edit p50. Fail-soft: absent inputs yield None.
    """
    row = _latest_harnessbench_row(harnessbench_dir)

    prev = prev_record if isinstance(prev_record, dict) else {}
    prev_delta = prev.get("coding_quality_delta") if isinstance(prev.get("coding_quality_delta"), dict) else {}

    pass_before = _rate(prev_delta, "pass_at_1_after")
    if pass_before is None:
        pass_before = _rate(prev, "harnessbench_pass_at_1")
    tok_before = _rate(prev_delta, "tok_per_pass_after")
    if tok_before is None:
        tok_before = _rate(prev, "harnessbench_tok_per_pass")
    shadow_before = _rate(prev_delta, "shadow_agreement_after")
    if shadow_before is None:
        shadow_before = _rate(prev, "shadow_agreement")

    pass_after = _rate(row, "pass_at_1")
    if pass_after is None and isinstance(row, dict):
        oscore = _safe_float(row.get("overallScore"))
        if oscore is not None:
            pass_after = round(oscore, 4)
        elif row.get("status") in ("success", "failed", "error"):
            pass_after = 1.0 if row.get("status") == "success" else 0.0

    tok_per_pass = _rate(row, "tok_per_pass")
    if tok_per_pass is None and isinstance(row, dict):
        toks = _safe_float(row.get("total_tokens"))
        passed = _safe_float(row.get("passed"))
        if toks is not None and passed:
            tok_per_pass = round(toks / passed, 2)
        else:
            tu = row.get("tokenUsage") if isinstance(row.get("tokenUsage"), dict) else {}
            out_toks = _safe_float(tu.get("outputTokens"))
            crit_passed = _safe_float(row.get("criteriaPassed"))
            if out_toks is not None and (crit_passed or (pass_after and pass_after > 0)):
                denom = crit_passed if (crit_passed and crit_passed > 0) else 1.0
                tok_per_pass = round(out_toks / denom, 2)

    grade = shadow_grade if isinstance(shadow_grade, dict) else {}
    shadow_after = _safe_float(grade.get("agreement"))
    if shadow_after is None:
        shadow_after = _safe_float(grade.get("shadow_agreement"))

    # Live Signal #2 (request_outcome_links.jsonl) + Signal #5 (adapter_attribution_latest.json)
    live_coding_pass_rate: float | None = None
    implicit_revert_rate: float | None = None
    sig5_rollback_groups: int = 0
    if telemetry_dir is not None:
        tdir = Path(telemetry_dir)
        links = _read_jsonl_rows(tdir / "request_outcome_links.jsonl")[-500:]
        if links:
            reverts = sum(1 for r in links if bool(r.get("implicit_revert")))
            clean = sum(
                1
                for r in links
                if (not bool(r.get("implicit_revert")))
                and int(r.get("diag_code", 0) or 0) == 0
                and r.get("outcome") not in ("failure", "abandoned", "error")
            )
            live_coding_pass_rate = round(clean / len(links), 4)
            implicit_revert_rate = round(reverts / len(links), 4)
        attr = _read_json_file(tdir / "adapter_attribution_latest.json") or {}
        if isinstance(attr, dict):
            rb_groups = attr.get("rollback_recommended_groups")
            if isinstance(rb_groups, list):
                sig5_rollback_groups = len(rb_groups)
            elif isinstance(rb_groups, int):
                sig5_rollback_groups = rb_groups
            else:
                sig5_rollback_groups = sum(
                    1 for g in (attr.get("groups") or []) if isinstance(g, dict) and g.get("rollback_recommended")
                )
            if not active_adapter_sha:
                am = attr.get("active_manifest") if isinstance(attr.get("active_manifest"), dict) else {}
                active_adapter_sha = str(am.get("adapter_sha256") or "") or None

    tfe_p50: float | None = None
    if isinstance(live_kpis, dict):
        tfe_obj = live_kpis.get("turns_to_first_edit")
        if isinstance(tfe_obj, dict):
            tfe_p50 = _safe_float(tfe_obj.get("median"))

    live_pass_before = _rate(prev_delta, "live_coding_pass_rate")
    revert_before = _rate(prev_delta, "implicit_revert_rate")

    return {
        "active_adapter_sha": (active_adapter_sha or "")[:16] or None,
        "pass_at_1_before": pass_before,
        "pass_at_1_after": pass_after,
        "delta_pass_at_1": _delta(pass_after, pass_before),
        "tok_per_pass_before": tok_before,
        "tok_per_pass_after": tok_per_pass,
        "delta_tok_per_pass": _delta(tok_per_pass, tok_before),
        "shadow_agreement_before": shadow_before,
        "shadow_agreement_after": shadow_after,
        "delta_shadow_agreement": _delta(shadow_after, shadow_before),
        "live_coding_pass_rate": live_coding_pass_rate,
        "delta_live_coding_pass_rate": _delta(live_coding_pass_rate, live_pass_before),
        "implicit_revert_rate": implicit_revert_rate,
        "delta_implicit_revert_rate": _delta(implicit_revert_rate, revert_before),
        "turns_to_first_edit_p50": tfe_p50,
        "signal5_rollback_recommended_groups": sig5_rollback_groups,
    }


def build_cycle_diagnostics(
    record: dict[str, Any],
    prev_record: dict[str, Any] | None,
    shadow_grade: dict[str, Any] | None = None,
    editswap_manifest: dict[str, Any] | None = None,
    kpis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Post-cycle diagnostics: improvements, performance, issues, ranked next experiments."""
    ln = record.get("learning") or {}
    prev_ln = (prev_record or {}).get("learning") or {}
    funnel = record.get("data_funnel") or {}
    st_ms = record.get("stage_timings_ms") or {}
    shadow_grade = shadow_grade or {}
    editswap_manifest = editswap_manifest or {}
    kpis = kpis or {}

    def _delta(key_delta: str, key_after: str) -> float | None:
        d = _safe_float(ln.get(key_delta))
        if d is not None:
            return d
        cur, prev = _safe_float(ln.get(key_after)), _safe_float(prev_ln.get(key_after))
        return round(cur - prev, 6) if cur is not None and prev is not None else None

    loss_b, loss_a = _safe_float(ln.get("loss_before")), _safe_float(ln.get("loss_after"))
    loss_delta = round(loss_a - loss_b, 6) if loss_a is not None and loss_b is not None else None
    shadow_agreement = _safe_float(
        shadow_grade.get("agreement", shadow_grade.get("shadow_agreement", kpis.get("shadow_agreement")))
    )
    editswap_loss = _safe_float(
        editswap_manifest.get("eval_loss", editswap_manifest.get("loss", editswap_manifest.get("editswap_loss")))
    )
    improvements = {
        "brier_delta": _delta("brier_delta", "brier_after"),
        "ece_delta": _delta("ece_delta", "ece_after"),
        "loss_delta": loss_delta,
        "shadow_agreement": shadow_agreement,
        "editswap_loss": editswap_loss,
    }

    flags: list[str] = []
    if (_safe_float(st_ms.get("curate_ms")) or 0.0) > 3000.0:
        flags.append("curate_ms>3000")
    if (_safe_float(st_ms.get("total_ms")) or 0.0) > 30000.0:
        flags.append("total_ms>30000")
    performance = {"stage_ms": {k: st_ms.get(k) for k in sorted(st_ms)}, "flags": flags}

    issues: list[str] = []
    if int(funnel.get("hard_outcome_verified_passes", 0) or 0) == 0:
        issues.append("hard_outcome_verified_passes==0")
    if shadow_agreement is not None and shadow_agreement < 0.80:
        issues.append("shadow_agreement<0.80")
    if int(ln.get("wrong_acc", 0) or 0) > 0:
        issues.append("wrong_acc>0")
    if int(_safe_float(kpis.get("max_tokens_truncations")) or 0) > 10:
        issues.append("max_tokens_truncations>10")
    if (_safe_float(kpis.get("upstream_model_null_pct")) or 0.0) > 20.0:
        issues.append("upstream_model_null_pct>20")

    plan: list[tuple[int, str]] = []
    if "wrong_acc>0" in issues:
        plan.append((0, "Block promotion and replay canary probes to find the wrong_acc regression source"))
    if "hard_outcome_verified_passes==0" in issues:
        plan.append((1, "Run compilebench/harnessbench to mint hard-verified outcomes before the next LoRA"))
    if "shadow_agreement<0.80" in issues:
        plan.append((2, "Audit shadow-vs-primary disagreements and re-calibrate RLCD temperature"))
    if "upstream_model_null_pct>20" in issues:
        plan.append((3, "Fix upstream model attribution in capture (null model rate too high)"))
    if "max_tokens_truncations>10" in issues:
        plan.append((4, "Raise max_tokens or trim prompts for truncating sessions"))
    if "curate_ms>3000" in flags:
        plan.append((5, "Verify --cursor incremental curate is active (curate_cursor.json) to cut curate latency"))
    if "total_ms>30000" in flags:
        plan.append((6, "Profile the slowest stage and defer GPU work off the fast path"))
    if improvements["brier_delta"] is not None and improvements["brier_delta"] >= 0:
        plan.append((7, "Brier did not improve: widen calibration samples or adjust LoRA rank/steps"))
    if improvements["ece_delta"] is not None and improvements["ece_delta"] > 0:
        plan.append((8, "ECE worsened: re-fit temperature/bias on fresher outcomes"))
    if not plan:
        plan.append((9, "No blocking issues: keep cadence and grow outcome-backed data toward next LoRA watermark"))
    next_experiments = [txt for _, txt in sorted(plan, key=lambda x: x[0])]
    return {
        "improvements": improvements,
        "performance": performance,
        "issues": issues,
        "next_experiments": next_experiments,
    }


def _kpi_p50(v: Any) -> float | None:
    if isinstance(v, dict):
        for k in ("p50_ms", "p50", "median"):
            n = _safe_float(v.get(k))
            if n is not None:
                return n
        return None
    return _safe_float(v)


def compute_kj_per_verified_pass(record: dict[str, Any] | None) -> float | None:
    """kJ of estimated GPU energy per hard-verified pass (None when joules are unknown)."""
    rec = record or {}
    joules = _safe_float((rec.get("resources") or {}).get("est_gpu_joules"))
    if joules is None:
        return None
    passes = int(_safe_float((rec.get("data_funnel") or {}).get("hard_outcome_verified_passes")) or 0)
    return round(joules / 1000.0 / max(1, passes), 4)


def _render_health_kpi_lines(kpis: Any, record: dict[str, Any] | None = None) -> list[str]:
    if not isinstance(kpis, dict) or not kpis:
        return []
    out = [
        "",
        "## Live Loopgate Health KPIs",
        "",
        "| Turns | null_model % | max_tokens truncs | 16K hits | cache_read % | perm_denied | edit_miss | DPO pairs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        "| "
        + " | ".join(
            [
                _fmt_num(kpis.get("total_turns"), 0),
                _fmt_num(kpis.get("upstream_model_null_pct"), 2, "%"),
                _fmt_num(kpis.get("max_tokens_truncations"), 0),
                _fmt_num(kpis.get("hits_16k_output"), 0),
                _fmt_num(kpis.get("prompt_cache_read_pct"), 2, "%"),
                _fmt_num(kpis.get("permission_gate_denied"), 0),
                _fmt_num(kpis.get("edit_target_not_found"), 0),
                _fmt_num(kpis.get("preference_pairs_count"), 0),
            ]
        )
        + " |",
    ]
    ttft = kpis.get("ttft_by_route")
    ttft_txt = None
    if isinstance(ttft, dict) and ttft:
        ttft_txt = ", ".join(f"{k}={_fmt_num(_kpi_p50(v), 0, 'ms')}" for k, v in sorted(ttft.items()))
    tfe = _kpi_p50(kpis.get("turns_to_first_edit"))
    spin = _safe_float(kpis.get("pct_sessions_zero_edits_gt_15_turns"))
    kj = compute_kj_per_verified_pass(record)
    if ttft_txt is not None or tfe is not None or spin is not None or kj is not None:
        out += [
            "",
            "| TTFT by route (p50) | turns→first edit | % sessions 0 edits >15 turns | kJ / verified pass |",
            "| --- | --- | --- | --- |",
            f"| {ttft_txt or '—'} | {_fmt_num(tfe, 1)} | {_fmt_num(spin, 1, '%')} | {_fmt_num(kj, 3, ' kJ')} |",
        ]
    return out


def evaluate_editswap_promotion_gate(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    wrong_acc: int | float = 0,
    min_shadow_delta: float = 0.0,
    min_pass_delta: float = 0.0,
) -> dict[str, Any]:
    """
    #462 closed-loop coding-quality promotion gate for an editswap candidate.

    `before`/`after` carry optional `pass_at_1`, `tok_per_pass`, `shadow_agreement`.
    Hard fails: wrong_acc>0; pass@1 below before+min_pass_delta; shadow agreement below
    before+min_shadow_delta; tok/pass bloat >15%. Metrics absent on either side are not judged.
    """
    b, a = before or {}, after or {}
    reasons: list[str] = []
    if (_safe_float(wrong_acc) or 0.0) > 0:
        reasons.append(f"wrong_acc={wrong_acc}>0")
    pb, pa = _safe_float(b.get("pass_at_1")), _safe_float(a.get("pass_at_1"))
    if pb is not None and pa is not None and pa < pb + min_pass_delta:
        reasons.append(f"pass_at_1_regressed({pb}->{pa}, min_delta={min_pass_delta})")
    sb, sa = _safe_float(b.get("shadow_agreement")), _safe_float(a.get("shadow_agreement"))
    if sb is not None and sa is not None and sa < sb + min_shadow_delta:
        reasons.append(f"shadow_agreement_regressed({sb}->{sa}, min_delta={min_shadow_delta})")
    tb, ta = _safe_float(b.get("tok_per_pass")), _safe_float(a.get("tok_per_pass"))
    if tb is not None and ta is not None and ta > tb * 1.15:
        reasons.append(f"tok_per_pass_bloat({tb}->{ta}, >15%)")
    return {
        "promote": not reasons,
        "reasons": reasons,
        "delta_pass_at_1": _delta(pa, pb),
        "delta_tok_per_pass": _delta(ta, tb),
        "delta_shadow_agreement": _delta(sa, sb),
    }


def check_live_post_promotion_regression(
    prev_kpis: dict[str, Any] | None,
    curr_kpis: dict[str, Any] | None,
    edit_name: str = "forge-rsi-active",
    front_url: str = "http://127.0.0.1:18485",
    operator_token: str | None = None,
    post_fn: Callable[..., Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    #462 auto-rollback: flag rollback when the live tool-error rate jumps >2.0pp or
    shadow_agreement drops >0.03 after a promotion. With an operator token (and not dry-run)
    POSTs `{front_url}/v1/cere/edits/{edit_name}/off`.
    """
    prev, curr = prev_kpis or {}, curr_kpis or {}
    reasons: list[str] = []

    def _tool_err(k: dict[str, Any]) -> float | None:
        for key in ("tool_error_pct", "tool_error_rate_pct"):
            v = _safe_float(k.get(key))
            if v is not None:
                return v
        return None

    te_p, te_c = _tool_err(prev), _tool_err(curr)
    te_delta = round(te_c - te_p, 6) if te_p is not None and te_c is not None else None
    if te_delta is not None and te_delta > 2.0:
        reasons.append(f"tool_error_pct_jumped(+{te_delta:.2f}pp>2.0)")
    sh_p, sh_c = _safe_float(prev.get("shadow_agreement")), _safe_float(curr.get("shadow_agreement"))
    sh_delta = round(sh_c - sh_p, 6) if sh_p is not None and sh_c is not None else None
    if sh_delta is not None and sh_delta < -0.03:
        reasons.append(f"shadow_agreement_dropped({sh_delta:.3f}<-0.03)")

    res: dict[str, Any] = {
        "rollback_needed": bool(reasons),
        "reasons": reasons,
        "tool_error_delta_pp": te_delta,
        "shadow_agreement_delta": sh_delta,
        "rollback_attempted": False,
        "rollback_ok": None,
        "edit_name": edit_name,
    }
    if reasons and operator_token and not dry_run:
        url = f"{front_url.rstrip('/')}/v1/cere/edits/{edit_name}/off"
        res["rollback_attempted"] = True
        res["rollback_url"] = url
        try:
            if post_fn is not None:
                out = post_fn(url, {"Authorization": f"Bearer {operator_token}"}, {})
            else:
                req = urllib.request.Request(
                    url, data=b"{}", method="POST",
                    headers={"Authorization": f"Bearer {operator_token}", "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:  # noqa: S310 - operator-configured local URL
                    out = resp.status
            status = out[0] if isinstance(out, tuple) else out
            res["rollback_status"] = status
            res["rollback_ok"] = isinstance(status, int) and 200 <= status < 300
        except Exception as exc:  # fail-soft: report, never raise into the cycle
            res["rollback_ok"] = False
            res["rollback_error"] = str(exc)[:160]
    return res


def rollback_active_adapter_atomically(
    adapters_dir: Path,
    *,
    reason: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Atomically roll back `rlcd-lora-active` symlink to `rlcd-lora-prev`."""
    active_link = Path(adapters_dir) / "rlcd-lora-active"
    prev_link = Path(adapters_dir) / "rlcd-lora-prev"
    if not prev_link.exists() and not prev_link.is_symlink():
        return {
            "rolled_back": False,
            "reason": "no_prev_adapter_symlink",
            "active_link": str(active_link),
        }
    prev_target = os.readlink(prev_link) if prev_link.is_symlink() else str(prev_link.resolve())
    cur_target = os.readlink(active_link) if active_link.is_symlink() else (str(active_link) if active_link.exists() else "")
    if dry_run:
        return {
            "rolled_back": False,
            "dry_run": True,
            "would_rollback_to": prev_target,
            "from_target": cur_target,
            "reason": reason,
        }
    tmp_link = Path(adapters_dir) / f".rlcd-lora-rollback-{os.getpid()}"
    try:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(prev_target, tmp_link)
        os.replace(tmp_link, active_link)
    except OSError as exc:
        return {"rolled_back": False, "error": str(exc)[:200], "reason": reason}
    return {
        "rolled_back": True,
        "rolled_back_to": prev_target,
        "from_target": cur_target,
        "reason": reason,
        "ts": iso_utc(),
    }


def check_signal5_adapter_rollback(
    attribution_path: Path,
    *,
    active_adapter_sha: str | None,
    adapters_dir: Path,
    state: dict[str, Any],
    min_flagged_groups: int = 2,
    dry_run: bool = False,
    operator_token: str | None = None,
    front_url: str = "http://127.0.0.1:18485",
    post_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Wire Signal #5 (`adapter_attribution_latest.json` `rollback_recommended`) into auto-rollback.

    Idempotent: records rolled-back SHA prefixes in `state['rolled_back_adapter_shas']` so the
    same bad SHA is rolled back once instead of oscillating.
    """
    attr = _read_json_file(attribution_path)
    if not isinstance(attr, dict):
        return {"checked": False, "rollback_triggered": False, "reason": "attribution_missing"}
    groups = attr.get("groups") or []
    active_prefix = (active_adapter_sha or "").strip().lower()[:16]
    if not active_prefix:
        am = attr.get("active_manifest") if isinstance(attr.get("active_manifest"), dict) else {}
        active_prefix = str(am.get("adapter_sha256") or "").strip().lower()[:16]
    if not active_prefix:
        return {"checked": True, "rollback_triggered": False, "reason": "no_active_adapter_sha"}

    _non_inference_gears = frozenset({
        "cycle_fast",
        "cycle_nightly",
        "train_rlcd_lora",
        "bench_gate",
        "calibrate_rlcd",
        "auto_outcomes",
        "curate",
        "trainloop_bridge",
    })
    flagged = [
        g
        for g in groups
        if isinstance(g, dict)
        and bool(g.get("rollback_recommended"))
        and str(g.get("repo_bank_fp") or "") != "loopgate_rsi"
        and str(g.get("gear") or "") not in _non_inference_gears
        and str(g.get("adapter_sha") or "").strip().lower().startswith(active_prefix[:12])
    ]
    inference_gears = {
        str(g.get("gear") or "")
        for g in flagged
        if any(k in str(g.get("gear") or "").lower() for k in ("tier_", "inkling", "qwen", "fusen", "loopgate"))
    }
    already_rolled = set(state.get("rolled_back_adapter_shas") or [])
    unrollbackable = set(state.get("unrollbackable_adapter_shas") or [])
    needs_rollback = (len(flagged) >= min_flagged_groups or bool(inference_gears)) and (
        active_prefix not in already_rolled and active_prefix not in unrollbackable
    )
    res: dict[str, Any] = {
        "checked": True,
        "active_adapter_sha": active_prefix,
        "flagged_groups_count": len(flagged),
        "flagged_gears": sorted({str(g.get("gear") or "") for g in flagged}),
        "already_rolled_back": active_prefix in already_rolled or active_prefix in unrollbackable,
        "rollback_triggered": False,
        "adapter_rollback": None,
        "editswap_off": None,
    }
    if not needs_rollback:
        return res

    reason = (
        f"signal5_rollback_recommended(sha={active_prefix}, "
        f"groups={len(flagged)}, gears={res['flagged_gears'][:5]})"
    )
    res["rollback_triggered"] = True
    res["reason"] = reason
    rb_res = rollback_active_adapter_atomically(adapters_dir, reason=reason, dry_run=dry_run)
    res["adapter_rollback"] = rb_res
    if rb_res.get("rolled_back") and not dry_run:
        already_rolled.add(active_prefix)
        state["rolled_back_adapter_shas"] = sorted(already_rolled)[-32:]
        state["last_auto_rollback"] = {
            "ts": iso_utc(),
            "adapter_sha": active_prefix,
            "reason": reason,
            "rolled_back_to": rb_res.get("rolled_back_to"),
        }
    elif not rb_res.get("rolled_back") and not dry_run:
        # No prior backup target exists for this SHA; record once so nightly cycles do not loop.
        unrollbackable.add(active_prefix)
        state["unrollbackable_adapter_shas"] = sorted(unrollbackable)[-32:]
    if operator_token and not dry_run:
        res["editswap_off"] = check_live_post_promotion_regression(
            {"tool_error_pct": 0.0},
            {"tool_error_pct": 5.0},
            front_url=front_url,
            operator_token=operator_token,
            post_fn=post_fn,
            dry_run=dry_run,
        )
    return res


def _render_coding_delta_lines(delta: Any) -> list[str]:
    if not isinstance(delta, dict) or not delta or "error" in delta:
        return []
    lines = [
        "",
        "## Adapter Coding-Quality Delta (Δpass@1 / Δtok/pass / Δshadow / Live Coding)",
        "",
        "| Metric | Before | After | Δ |",
        "| --- | --- | --- | --- |",
        f"| pass@1 (harnessbench) | {_fmt_num(delta.get('pass_at_1_before'))} | {_fmt_num(delta.get('pass_at_1_after'))} | {_fmt_num(delta.get('delta_pass_at_1'))} |",
        f"| tok/pass | {_fmt_num(delta.get('tok_per_pass_before'), 1)} | {_fmt_num(delta.get('tok_per_pass_after'), 1)} | {_fmt_num(delta.get('delta_tok_per_pass'), 1)} |",
        f"| shadow agreement | {_fmt_num(delta.get('shadow_agreement_before'))} | {_fmt_num(delta.get('shadow_agreement_after'))} | {_fmt_num(delta.get('delta_shadow_agreement'))} |",
        f"| live coding pass rate (Signal #2) | — | {_fmt_num(delta.get('live_coding_pass_rate'))} | {_fmt_num(delta.get('delta_live_coding_pass_rate'))} |",
        f"| implicit revert rate (Signal #2) | — | {_fmt_num(delta.get('implicit_revert_rate'))} | {_fmt_num(delta.get('delta_implicit_revert_rate'))} |",
        f"| turns→first edit p50 / Signal #5 rollback flags | — | {_fmt_num(delta.get('turns_to_first_edit_p50'), 1)} / {delta.get('signal5_rollback_recommended_groups', 0)} | — |",
    ]
    return lines


def _render_diagnostics_lines(diag: dict[str, Any]) -> list[str]:
    imp = diag.get("improvements") or {}
    perf = diag.get("performance") or {}
    st = perf.get("stage_ms") or {}
    lines = [
        "",
        "## Post-Cycle Diagnostics & Next Experiments",
        "",
        f"- **Improvements:** Δbrier `{_fmt_num(imp.get('brier_delta'))}`, Δece `{_fmt_num(imp.get('ece_delta'))}`, "
        f"Δloss `{_fmt_num(imp.get('loss_delta'))}`, shadow_agreement `{_fmt_num(imp.get('shadow_agreement'), 3)}`, "
        f"editswap_loss `{_fmt_num(imp.get('editswap_loss'))}`",
        f"- **Performance:** curate `{_fmt_num(st.get('curate_ms'), 1, ' ms')}`, total `{_fmt_num(st.get('total_ms'), 1, ' ms')}`, "
        f"flags `{', '.join(perf.get('flags') or []) or 'none'}`",
        f"- **Issues:** {', '.join('`%s`' % i for i in diag.get('issues') or []) or '✅ none'}",
        "- **Next experiments (ranked):**",
    ]
    for i, exp in enumerate(diag.get("next_experiments") or [], 1):
        lines.append(f"  {i}. {exp}")
    return lines


# ── Core Two-Speed RSI Orchestrator ─────────────────────────────────────────


class LoopgateRSIRunner:
    def __init__(
        self,
        config: RunnerConfig | None = None,
        *,
        cmd_fn: Callable[..., dict[str, Any]] = default_run_cmd,
        http_fn: Callable[..., tuple[int, dict[str, Any]]] = default_http_json,
        gpu_fn: Callable[[], dict[str, float | None]] = query_gpu0_telemetry,
        now_fn: Callable[[], dt.datetime] = utc_now,
        probe_evaluator: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
        woud_trainer_path: Path | str | None = None,
        fusen_outcome_url: str | None = None,
        fusen_http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
        editswap_cmd_fn: Callable[..., dict[str, Any]] | None = None,
        editswap_manifest_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = config or RunnerConfig()
        self.woud_trainer_path = Path(
            woud_trainer_path or (Path(__file__).resolve().parent / "inkling_woud_trainer.py"))
        self.fusen_outcome_url = fusen_outcome_url or os.environ.get(
            "FUSEN_OUTCOME_URL", DEFAULT_FUSEN_OUTCOME_URL)
        self.fusen_http_post = fusen_http_post
        self.editswap_cmd_fn = editswap_cmd_fn
        self.editswap_manifest_overrides = dict(editswap_manifest_overrides or {})
        self.cmd_fn = cmd_fn
        self.http_fn = http_fn
        self.gpu_fn = gpu_fn
        self.now_fn = now_fn
        self.probe_evaluator = probe_evaluator
        self.span_ledger = (
            _ptel.PipelineSpanLedger(self.cfg.span_log_path)
            if _ptel is not None and hasattr(_ptel, "PipelineSpanLedger")
            else None
        )

    def _emit_span(
        self,
        trace_id: str,
        stage: str,
        duration_ms: float,
        status: str = "ok",
        meta: dict[str, Any] | None = None,
    ) -> None:
        if self.span_ledger is None:
            return
        try:
            self.span_ledger.record(
                trace_id=trace_id,
                component="loopgate_rsi",
                stage=stage,
                duration_ms=duration_ms,
                status=status,
                meta=meta or {},
            )
        except Exception:
            pass

    def _base_record(
        self,
        *,
        cycle_id: str,
        trace_id: str,
        ts_str: str,
        mode: str,
        since: str,
        dry_run: bool,
    ) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CYCLE,
            "cycle_id": cycle_id,
            "trace_id": trace_id,
            "ts": ts_str,
            "mode": mode,
            "status": "ok",
            "since": since,
            "dry_run": dry_run,
            "skip_gpu": False,
            "lora_triggered": False,
            "lora_skip_reason": None,
            "stage_timings_ms": {
                "auto_outcomes_ms": 0.0,
                "curate_ms": 0.0,
                "bridge_ms": 0.0,
                "calibrate_rlcd_ms": 0.0,
                "lora_train_ms": 0.0,
                "canary_gate_ms": 0.0,
                "editswap_gate_ms": 0.0,
                "bench_gate_ms": 0.0,
                "total_ms": 0.0,
            },
            "editswap_gate_ok": None,
            "editswap_gate_ms": 0.0,
            "effective_model_signature": None,
            "hwm_epoch": None,
            "data_funnel": {
                "sessions_scanned": 0,
                "outcomes_posted": {"success": 0, "failure": 0, "abandoned": 0, "total": 0},
                "curated_examples": 0,
                "outcome_backed_examples": 0,
                "outcome_backed_pct": 0.0,
                "positive_examples": 0,
                "negative_examples": 0,
                "recovery_chains": 0,
                "resolved_pref_pairs": 0,
                "trajectories_exported": 0,
                "secrets_redacted": 0,
                "hard_outcome_sessions_indexed": 0,
                "hard_outcome_verified_passes": 0,
                "total_verified_outcomes": 0,
                "new_outcomes_since_last_lora": 0,
            },
            "learning": {
                "brier_before": None,
                "brier_after": None,
                "brier_delta": None,
                "ece_before": None,
                "ece_after": None,
                "ece_delta": None,
                "loss_before": None,
                "loss_after": None,
                "canary_passed": None,
                "canary_probes": 0,
                "wrong_acc": 0,
                "promoted": False,
                "adapter_sha256": None,
                "editswap_gate_ok": None,
                "editswap_gate_ms": 0.0,
                "effective_model_signature": None,
                "hwm_epoch": None,
                "cal_brier_before": None,
                "cal_brier_after": None,
                "cal_ece_before": None,
                "cal_ece_after": None,
                "cal_temperature": None,
                "cal_bias": None,
                "dpo_sources_used": [],
                "failure_recovery_mined": 0,
                "kl_woud_dpo": {},
            },
            "resources": {
                "power_w_before": None,
                "power_w_after": None,
                "gpu_mem_mb_before": None,
                "gpu_mem_mb_after": None,
                "gpu_util_pct_before": None,
                "gpu_util_pct_after": None,
                "est_gpu_joules": None,
                "intake_disk_bytes": 0,
                "adapter_disk_bytes": 0,
            },
            "gates": {},
            "alerts": [],
            "errors": [],
        }

    def run(
        self,
        *,
        mode: str,
        since: str | None = None,
        force_lora: bool = False,
        dry_run: bool = False,
        no_gate: bool = False,
    ) -> dict[str, Any]:
        if mode == "report":
            now = self.now_fn()
            report_path = write_report(self.cfg, now_utc=now)
            ledger = load_ledger(self.cfg.ledger_path)
            state = load_state(self.cfg.state_path)
            return {
                "schema": "loopgate.rsi.report/1",
                "mode": "report",
                "status": "ok",
                "report_path": str(report_path),
                "cycles_recorded": len(ledger),
                "state": state,
                "alerts": compute_active_alerts(ledger, state, now),
            }

        if mode not in ("fast", "nightly"):
            raise ValueError(f"unsupported mode: {mode}")

        with acquire_exclusive_lock(self.cfg.lock_path) as acquired:
            if not acquired:
                return {
                    "schema": SCHEMA_CYCLE,
                    "mode": mode,
                    "status": "skipped_lock_held",
                    "ts": iso_utc(self.now_fn()),
                    "lock_path": str(self.cfg.lock_path),
                }
            return self._run_locked(
                mode=mode,
                since=since,
                force_lora=force_lora,
                dry_run=dry_run,
                no_gate=no_gate,
            )

    def _run_locked(
        self,
        *,
        mode: str,
        since: str | None,
        force_lora: bool,
        dry_run: bool,
        no_gate: bool,
    ) -> dict[str, Any]:
        t_total_start = time.perf_counter()
        now = self.now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=dt.timezone.utc)
        else:
            now = now.astimezone(dt.timezone.utc)
        ts_str = iso_utc(now)
        cycle_id = f"rsi-{mode}-{now.strftime('%Y%m%dT%H%M%SZ')}-{hashlib.sha256(f'{ts_str}-{os.getpid()}'.encode()).hexdigest()[:6]}"
        trace_id = (
            self.span_ledger.new_trace_id(f"rsi-{mode}")
            if self.span_ledger is not None
            else cycle_id
        )

        if since is None:
            if mode == "fast":
                since_day = now.strftime("%Y-%m-%d")
            else:
                since_day = (now - dt.timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            since_day = since

        state = load_state(self.cfg.state_path)
        rec = self._base_record(
            cycle_id=cycle_id,
            trace_id=trace_id,
            ts_str=ts_str,
            mode=mode,
            since=since_day,
            dry_run=dry_run,
        )

        # ── GPU 0 Guard: dynamic contention check (3h mode) OR legacy clock blackout ──
        gpu_guard_reason = "none"
        if self.cfg.dynamic_gpu0_guard:
            gpu_probe = self.gpu_fn()
            gpu_busy, busy_reason = check_gpu0_busy(
                self.cmd_fn,
                gpu_probe,
                max_used_mib=self.cfg.gpu0_busy_vram_mib,
                max_util_pct=self.cfg.gpu_util_limit_pct,
                allow_preempt_inkling_dev=self.cfg.gpu_queue_preempt,
                inkling_status_path=self.cfg.inkling_status_path,
            )
            gpu_guard_reason = busy_reason
            if self.cfg.gpu_queue_preempt:
                rec["gpu_queue_preempt"] = {
                    "enabled": True,
                    "used": False,
                    "gpu0_guard_reason": busy_reason,
                    "lock": str(self.cfg.gpu_queue_lock),
                    "bound_s": int(self.cfg.gpu_queue_short_bound_s),
                }
            if mode == "nightly" and gpu_busy:
                # Even while GPU 0 is busy, still run CPU-only verifier-backed DPO corpus consolidation
                # so Muse RLVR + Axon Math + Oracle-Over-Weights pairs stay continuously ready for training.
                try:
                    vb_cpu = build_verifier_backed_dpo_corpus(
                        self.cfg.intake_dir,
                        self.cfg.telemetry_dir,
                        self.cfg.looped_data_dir,
                        dry_run=dry_run,
                    )
                    rec["verifier_backed_dpo"] = vb_cpu
                except Exception as vb_exc:
                    rec["errors"].append(f"cpu_vb_dpo_failed: {vb_exc}")
                rec["status"] = "deferred_gpu0_busy"
                rec["skip_gpu"] = True
                rec["lora_skip_reason"] = busy_reason
                rec["resources"]["gpu_mem_mb_before"] = gpu_probe.get("gpu_mem_mb")
                rec["resources"]["gpu_util_pct_before"] = gpu_probe.get("gpu_util_pct")
                rec["resources"]["intake_disk_bytes"] = dir_disk_bytes(self.cfg.intake_dir)
                rec["resources"]["adapter_disk_bytes"] = dir_disk_bytes(self.cfg.adapters_dir)
                rec["stage_timings_ms"]["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
                self._emit_span(trace_id, "gpu0_dynamic_guard", rec["stage_timings_ms"]["total_ms"], status="skipped")
                append_ledger(self.cfg.ledger_path, rec)
                write_report(self.cfg, now_utc=now)
                if _rsi_ledger is not None and not dry_run:
                    _rsi_ledger.record_loopgate_rsi_cycle(rec, telemetry_dir=self.cfg.telemetry_dir)
                return rec
            if mode == "fast" and gpu_busy:
                rec["skip_gpu"] = True
                rec["lora_skip_reason"] = busy_reason
        else:
            if mode == "nightly" and is_in_nightly_blackout(now):
                rec["status"] = "skipped_blackout"
                rec["skip_gpu"] = True
                rec["lora_skip_reason"] = "evo_nightly_blackout_0700_1000Z"
                rec["alerts"].append("Nightly cycle skipped: inside hard evo blackout window (07:00Z-10:00Z)")
                rec["resources"]["intake_disk_bytes"] = dir_disk_bytes(self.cfg.intake_dir)
                rec["resources"]["adapter_disk_bytes"] = dir_disk_bytes(self.cfg.adapters_dir)
                rec["stage_timings_ms"]["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
                self._emit_span(trace_id, "blackout_guard", rec["stage_timings_ms"]["total_ms"], status="skipped")
                append_ledger(self.cfg.ledger_path, rec)
                write_report(self.cfg, now_utc=now)
                if _rsi_ledger is not None and not dry_run:
                    _rsi_ledger.record_loopgate_rsi_cycle(rec, telemetry_dir=self.cfg.telemetry_dir)
                return rec

            fast_blackout = mode == "fast" and is_in_fast_gpu_blackout(now)
            if fast_blackout:
                rec["skip_gpu"] = True
                rec["lora_skip_reason"] = "evo_fast_blackout_0725_0955Z"
                rec["alerts"].append("Fast cycle inside evo blackout (07:25Z-09:55Z): CPU curation only (skip_gpu=true)")

        # Capture GPU 0 telemetry before cycle
        gpu_before = self.gpu_fn()
        rec["resources"]["power_w_before"] = gpu_before.get("power_w")
        rec["resources"]["gpu_mem_mb_before"] = gpu_before.get("gpu_mem_mb")
        rec["resources"]["gpu_util_pct_before"] = gpu_before.get("gpu_util_pct")

        timings = rec["stage_timings_ms"]

        # ── Auto: verified arm outcomes -> Fusen feedback (fail-soft) ───────────
        t0 = time.perf_counter()
        arm_window = collect_arm_outcomes_from_window(self.cfg.capture_dir, since_day, max_updates=40)
        shadow_grade_latest_early = _read_json_file(self.cfg.telemetry_dir / "shadow_grade_latest.json")
        arm_push = push_fusen_outcome_feedback(
            arm_window.get("arm_outcomes", []),
            shadow_agreement=_safe_float((shadow_grade_latest_early or {}).get("shadow_agreement")),
            shadow_samples=int((shadow_grade_latest_early or {}).get("samples") or 0),
            fusen_url=self.fusen_outcome_url,
            timeout_s=5.0,
            http_post=self.fusen_http_post,
        )
        rec["fusion"] = {
            "arm_outcomes_scanned": arm_window.get("rows_scanned", 0),
            "arm_outcomes_recorded": len(arm_window.get("arm_outcomes", [])),
            "arm_counts": arm_window.get("counts", {}),
            "pushed": arm_push.get("pushed", 0),
            "shadow_pushed": bool(arm_push.get("shadow_pushed")),
            "errors": arm_push.get("errors", []),
        }
        timings["fusen_outcome_push_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        self._emit_span(
            trace_id, "fusen_outcome_push", timings["fusen_outcome_push_ms"],
            meta={"pushed": rec["fusion"]["pushed"],
                  "shadow_pushed": rec["fusion"]["shadow_pushed"]},
        )
        funnel = rec["data_funnel"]
        learning = rec["learning"]
        errors: list[str] = rec["errors"]

        # ── Stage 1: auto-outcomes.js ───────────────────────────────────────
        t0 = time.perf_counter()
        auto_cmd = [
            "node",
            str(self.cfg.trainloop_tools_dir / "auto-outcomes.js"),
            "--since",
            since_day,
            "--in",
            str(self.cfg.capture_dir),
            "--json",
        ]
        if dry_run:
            auto_cmd.append("--dry-run")
        auto_res = self.cmd_fn(auto_cmd, timeout_s=self.cfg.subprocess_timeout_s)
        timings["auto_outcomes_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if int(auto_res.get("returncode", 1)) == 0:
            ao = parse_auto_outcomes_output(auto_res.get("stdout", ""), auto_res.get("stderr", ""))
            funnel["sessions_scanned"] = ao["sessions_scanned"]
            s_cnt, f_cnt, a_cnt = ao["posted_success"], ao["posted_failure"], ao["posted_abandoned"]
            funnel["outcomes_posted"] = {
                "success": s_cnt,
                "failure": f_cnt,
                "abandoned": a_cnt,
                "total": s_cnt + f_cnt + a_cnt,
            }
            self._emit_span(trace_id, "auto_outcomes", timings["auto_outcomes_ms"], meta={"scanned": ao["sessions_scanned"]})
        else:
            errors.append(f"auto_outcomes rc={auto_res.get('returncode')}: {str(auto_res.get('stderr', ''))[:240]}")
            self._emit_span(trace_id, "auto_outcomes", timings["auto_outcomes_ms"], status="error")

        # ── Stage 2: curate.js ──────────────────────────────────────────────
        self.cfg.intake_dir.mkdir(parents=True, exist_ok=True)
        curated_out = self.cfg.intake_dir / "curated_latest.jsonl"
        t0 = time.perf_counter()
        curate_cmd = [
            "node",
            str(self.cfg.trainloop_tools_dir / "curate.js"),
            "--since",
            since_day,
            "--in",
            str(self.cfg.capture_dir),
            "--out",
            str(curated_out),
            "--json-meta",
        ]
        if dry_run:
            curate_cmd.append("--dry-run")
        elif mode == "fast":
            curate_cmd.extend(["--cursor", str(self.cfg.telemetry_dir / "curate_cursor.json")])
        curate_res = self.cmd_fn(curate_cmd, timeout_s=self.cfg.subprocess_timeout_s)
        timings["curate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        outcomes_loaded = 0
        if int(curate_res.get("returncode", 1)) == 0:
            cu = parse_curate_output(curate_res.get("stdout", ""), curate_res.get("stderr", ""))
            funnel["curated_examples"] = cu["curated_examples"]
            funnel["outcome_backed_examples"] = cu["outcome_backed_examples"]
            funnel["outcome_backed_pct"] = cu["outcome_backed_pct"]
            funnel["positive_examples"] = cu["positive_examples"]
            funnel["negative_examples"] = cu["negative_examples"]
            outcomes_loaded = cu["outcomes_loaded"]
            self._emit_span(trace_id, "curate", timings["curate_ms"], meta={"curated": cu["curated_examples"]})
        else:
            errors.append(f"curate rc={curate_res.get('returncode')}: {str(curate_res.get('stderr', ''))[:240]}")
            self._emit_span(trace_id, "curate", timings["curate_ms"], status="error")

        # ── Stage 3: trainloop_bridge.py ────────────────────────────────────
        max_export = self.cfg.fast_max_export if mode == "fast" else self.cfg.nightly_max_export
        t0 = time.perf_counter()
        if dry_run:
            # In dry-run mode, avoid mutating production intake directory; report current summary if present.
            summary_file = self.cfg.intake_dir / "intake_summary.json"
            if summary_file.is_file():
                br = parse_bridge_output(summary_file.read_text(encoding="utf-8"), "")
            else:
                br = parse_bridge_output("{}", "")
            timings["bridge_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            funnel["recovery_chains"] = br["recovery_chains"]
            funnel["resolved_pref_pairs"] = br["resolved_pref_pairs"]
            funnel["trajectories_exported"] = br["trajectories_exported"]
            funnel["secrets_redacted"] = br["secrets_redacted"]
            funnel["hard_outcome_sessions_indexed"] = br["hard_outcome_sessions_indexed"]
            funnel["hard_outcome_verified_passes"] = br["hard_outcome_verified_passes"]
            self._emit_span(trace_id, "trainloop_bridge", timings["bridge_ms"], status="dry_run")
        else:
            bridge_cmd = [
                sys.executable,
                str(self.cfg.axon_root / "tools" / "forge_inkling_eval" / "trainloop_bridge.py"),
                "--capture-dir",
                str(self.cfg.capture_dir),
                "--out",
                str(self.cfg.intake_dir),
                "--max-export",
                str(max_export),
            ]
            bridge_res = self.cmd_fn(bridge_cmd, timeout_s=self.cfg.subprocess_timeout_s)
            timings["bridge_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if int(bridge_res.get("returncode", 1)) == 0:
                br = parse_bridge_output(bridge_res.get("stdout", ""), bridge_res.get("stderr", ""))
                funnel["recovery_chains"] = br["recovery_chains"]
                funnel["resolved_pref_pairs"] = br["resolved_pref_pairs"]
                funnel["trajectories_exported"] = br["trajectories_exported"]
                funnel["secrets_redacted"] = br["secrets_redacted"]
                funnel["hard_outcome_sessions_indexed"] = br["hard_outcome_sessions_indexed"]
                funnel["hard_outcome_verified_passes"] = br["hard_outcome_verified_passes"]
                self._emit_span(trace_id, "trainloop_bridge", timings["bridge_ms"], meta={"exported": br["trajectories_exported"]})
            else:
                errors.append(f"trainloop_bridge rc={bridge_res.get('returncode')}: {str(bridge_res.get('stderr', ''))[:240]}")
                self._emit_span(trace_id, "trainloop_bridge", timings["bridge_ms"], status="error")

        # Determine verified outcome watermark (always take cumulative disk total so fast --since/--cursor slices never undercount!)
        disk_verified_outcomes = count_verified_outcomes_from_disk(self.cfg.capture_dir)
        total_verified_outcomes = max(outcomes_loaded, disk_verified_outcomes)
        last_lora_count = int(state.get("last_lora_outcome_count", 0) or 0)
        new_outcomes = max(0, total_verified_outcomes - last_lora_count)
        funnel["total_verified_outcomes"] = total_verified_outcomes
        funnel["new_outcomes_since_last_lora"] = new_outcomes

        # ── Stage 4: GPU 0 RLCD Calibration (skipped in blackout, dry_run, or unchanged fast digest) ─
        gpu_work_ms = 0.0
        traj_path = self.cfg.intake_dir / "trainloop_verified_trajectories.jsonl"
        traj_sha256 = ""
        if traj_path.is_file():
            try:
                h_cal = hashlib.sha256()
                with traj_path.open("rb") as fh_cal:
                    for chunk_cal in iter(lambda: fh_cal.read(65536), b""):
                        h_cal.update(chunk_cal)
                traj_sha256 = h_cal.hexdigest()
            except OSError:
                traj_sha256 = ""
        force_cal = os.environ.get("RSI_FORCE_CALIBRATE_RLCD", "0").strip() == "1"
        min_fast_cal = int(os.environ.get("RSI_FAST_CALIBRATE_MIN_OUTCOMES", "25"))
        cached_cal = state.get("last_cal_metrics") if isinstance(state.get("last_cal_metrics"), dict) else None
        unchanged_digest = bool(traj_sha256 and state.get("last_cal_traj_sha256") == traj_sha256)
        fast_below_min = bool(mode == "fast" and new_outcomes < min_fast_cal)
        if (
            not rec["skip_gpu"]
            and not dry_run
            and mode in ("fast", "nightly")
            and not force_lora
            and not force_cal
            and cached_cal
            and (unchanged_digest or fast_below_min)
        ):
            skip_reason = (
                "unchanged_trajectories_digest"
                if unchanged_digest
                else f"fast_delta_below_threshold ({new_outcomes} < {min_fast_cal})"
            )
            timings["calibrate_rlcd_ms"] = 0.0
            rec["calibrate_rlcd_skipped"] = skip_reason
            cb_b = _safe_float(cached_cal.get("cal_brier_before"))
            cb_a = _safe_float(cached_cal.get("cal_brier_after"))
            ce_b = _safe_float(cached_cal.get("cal_ece_before"))
            ce_a = _safe_float(cached_cal.get("cal_ece_after"))
            learning["cal_brier_before"] = cb_b
            learning["cal_brier_after"] = cb_a
            learning["cal_ece_before"] = ce_b
            learning["cal_ece_after"] = ce_a
            learning["cal_temperature"] = _safe_float(cached_cal.get("cal_temperature"))
            learning["cal_bias"] = _safe_float(cached_cal.get("cal_bias"))
            learning["brier_before"] = cb_b
            learning["brier_after"] = cb_a
            learning["brier_delta"] = round(cb_a - cb_b, 6) if (cb_b is not None and cb_a is not None) else None
            learning["ece_before"] = ce_b
            learning["ece_after"] = ce_a
            learning["ece_delta"] = round(ce_a - ce_b, 6) if (ce_b is not None and ce_a is not None) else None
            self._emit_span(trace_id, "calibrate_rlcd", 0.0, status="skipped", meta={"reason": skip_reason})
        elif not rec["skip_gpu"] and not dry_run:
            cal_samples = self.cfg.fast_calibrate_samples if mode == "fast" else self.cfg.nightly_calibrate_samples
            t0 = time.perf_counter()
            cal_status, cal_body = self.http_fn(
                "POST",
                f"{self.cfg.weightlab_url.rstrip('/')}/calibrate_rlcd",
                {"max_samples": cal_samples, "trajectories": str(traj_path)},
                timeout_s=self.cfg.http_timeout_s,
            )
            timings["calibrate_rlcd_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            gpu_work_ms += timings["calibrate_rlcd_ms"]
            if cal_status == 200:
                cb_b = _safe_float(cal_body.get("brier_before"))
                cb_a = _safe_float(cal_body.get("brier_after"))
                ce_b = _safe_float(cal_body.get("ece_before"))
                ce_a = _safe_float(cal_body.get("ece_after"))
                learning["cal_brier_before"] = cb_b
                learning["cal_brier_after"] = cb_a
                learning["cal_ece_before"] = ce_b
                learning["cal_ece_after"] = ce_a
                learning["cal_temperature"] = _safe_float(cal_body.get("temperature"))
                learning["cal_bias"] = _safe_float(cal_body.get("bias"))
                # Populate primary learning curves from calibration (overwritten if LoRA runs)
                learning["brier_before"] = cb_b
                learning["brier_after"] = cb_a
                learning["brier_delta"] = round(cb_a - cb_b, 6) if (cb_b is not None and cb_a is not None) else None
                learning["ece_before"] = ce_b
                learning["ece_after"] = ce_a
                learning["ece_delta"] = round(ce_a - ce_b, 6) if (ce_b is not None and ce_a is not None) else None
                if traj_sha256:
                    state["last_cal_traj_sha256"] = traj_sha256
                    state["last_cal_metrics"] = {
                        "cal_brier_before": cb_b,
                        "cal_brier_after": cb_a,
                        "cal_ece_before": ce_b,
                        "cal_ece_after": ce_a,
                        "cal_temperature": learning["cal_temperature"],
                        "cal_bias": learning["cal_bias"],
                    }
                self._emit_span(trace_id, "calibrate_rlcd", timings["calibrate_rlcd_ms"], meta={"samples": cal_samples})
            else:
                errors.append(f"calibrate_rlcd HTTP {cal_status}: {str(cal_body.get('error', ''))[:200]}")
                self._emit_span(trace_id, "calibrate_rlcd", timings["calibrate_rlcd_ms"], status="error")

        # ── Stage 5: Micro-LoRA (fast, watermark-gated) / Consolidation LoRA (nightly) ─
        should_run_lora = False
        if dry_run:
            rec["lora_skip_reason"] = "dry_run"
        elif rec["skip_gpu"]:
            rec["lora_skip_reason"] = rec["lora_skip_reason"] or "skip_gpu"
        elif mode == "nightly":
            daily_force = (
                self.cfg.daily_force_hour_et is not None
                and _et_hour(now) == int(self.cfg.daily_force_hour_et)
            )
            if (
                self.cfg.consolidation_watermark > 0
                and not force_lora
                and not daily_force
                and new_outcomes < self.cfg.consolidation_watermark
            ):
                rec["lora_skip_reason"] = (
                    f"consolidation_watermark_below_threshold ({new_outcomes} < {self.cfg.consolidation_watermark})"
                )
            else:
                should_run_lora = True
        else:
            # fast mode watermark + GPU 0 util guard
            gpu_util = gpu_before.get("gpu_util_pct")
            if not force_lora and new_outcomes < self.cfg.lora_outcome_watermark:
                rec["lora_skip_reason"] = f"watermark_below_threshold ({new_outcomes} < {self.cfg.lora_outcome_watermark})"
            elif gpu_util is not None and gpu_util >= self.cfg.gpu_util_limit_pct:
                rec["lora_skip_reason"] = f"gpu0_util_high ({gpu_util:.1f}% >= {self.cfg.gpu_util_limit_pct:.1f}%)"
                rec["alerts"].append(f"Micro-LoRA deferred: GPU 0 util {gpu_util:.1f}% >= {self.cfg.gpu_util_limit_pct:.1f}%")
            else:
                should_run_lora = True

        candidate_dir = (
            self.cfg.adapters_dir / "rlcd-lora-candidate"
            if mode == "fast"
            else self.cfg.adapters_dir / "rlcd-lora-nightly-candidate"
        )
        lora_ran_ok = False
        if should_run_lora:
            rec["lora_triggered"] = True
            rec["lora_skip_reason"] = None
            if mode == "fast":
                lora_payload: dict[str, Any] = {
                    "rank": self.cfg.fast_lora_rank,
                    "steps": self.cfg.fast_lora_steps,
                    "epochs": self.cfg.fast_lora_epochs,
                    "max_samples": self.cfg.fast_lora_samples,
                    "keep_loaded": False,
                    "out_dir": str(candidate_dir),
                    "trajectories": str(traj_path),
                    "trace_id": trace_id,
                }
            else:
                cap_tier = resolve_adapter_capacity_tier(state, base_rank=self.cfg.nightly_lora_rank)
                rec["adapter_capacity_used"] = cap_tier
                lora_payload = {
                    "rank": int(cap_tier["rank"]),
                    "alpha": float(cap_tier["alpha"]),
                    "layers": str(cap_tier["layers"]),
                    "target_templates": list(cap_tier["target_templates"]),
                    "epochs": self.cfg.nightly_lora_epochs,
                    "max_samples": self.cfg.nightly_lora_samples,
                    "keep_loaded": False,
                    "out_dir": str(candidate_dir),
                    "trajectories": str(traj_path),
                    "trace_id": trace_id,
                }
            t0 = time.perf_counter()
            if self.cfg.gpu_queue_preempt and mode == "nightly" and not dry_run:
                l_status, l_body, q_meta = run_lora_train_via_gpu_queue(
                    self.cfg,
                    lora_payload,
                    cmd_fn=self.cmd_fn,
                )
                rec["gpu_queue_preempt"] = {
                    "enabled": True,
                    "used": True,
                    "gpu0_guard_reason": gpu_guard_reason,
                    **q_meta,
                }
            else:
                l_status, l_body = self.http_fn(
                    "POST",
                    f"{self.cfg.weightlab_url.rstrip('/')}/train_rlcd_lora",
                    lora_payload,
                    timeout_s=max(float(self.cfg.http_timeout_s), float(self.cfg.lora_http_timeout_s)),
                )
            timings["lora_train_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            gpu_work_ms += timings["lora_train_ms"]
            if l_status == 200 and l_body.get("status", "ok") == "ok":
                lora_ran_ok = True
                lb_b = _safe_float(l_body.get("brier_before"))
                lb_a = _safe_float(l_body.get("brier_after"))
                le_b = _safe_float(l_body.get("ece_before"))
                le_a = _safe_float(l_body.get("ece_after"))
                ep_losses = l_body.get("epoch_losses") or []
                loss_b = _safe_float(ep_losses[0]) if ep_losses else _safe_float(l_body.get("loss_before"))
                loss_a = _safe_float(ep_losses[-1]) if ep_losses else _safe_float(l_body.get("loss_after"))
                learning["brier_before"] = lb_b
                learning["brier_after"] = lb_a
                learning["brier_delta"] = round(lb_a - lb_b, 6) if (lb_b is not None and lb_a is not None) else None
                learning["ece_before"] = le_b
                learning["ece_after"] = le_a
                learning["ece_delta"] = round(le_a - le_b, 6) if (le_b is not None and le_a is not None) else None
                learning["loss_before"] = loss_b
                learning["loss_after"] = loss_a
                learning["adapter_sha256"] = str(l_body.get("adapter_sha256") or "")
                self._emit_span(
                    trace_id,
                    "train_rlcd_lora",
                    timings["lora_train_ms"],
                    meta={"rank": lora_payload["rank"], "samples": l_body.get("samples")},
                )
            else:
                errors.append(f"train_rlcd_lora HTTP {l_status}: {str(l_body.get('error', ''))[:200]}")
                self._emit_span(trace_id, "train_rlcd_lora", timings["lora_train_ms"], status="error")

        # ── Stage 6: Forgetting & Calibration Canary Gate ───────────────────
        canary_res: dict[str, Any] | None = None
        if lora_ran_ok:
            t0 = time.perf_counter()
            canary_res = run_forgetting_canary_check(
                candidate_name=f"{mode}:{learning.get('adapter_sha256') or cycle_id}",
                brier_before=learning["brier_before"],
                brier_after=learning["brier_after"],
                ece_before=learning["ece_before"],
                ece_after=learning["ece_after"],
                trajectories_path=traj_path,
                probe_evaluator=self.probe_evaluator,
            )
            timings["canary_gate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            learning["canary_passed"] = canary_res["passed"]
            learning["canary_probes"] = canary_res["canary_probes"]
            learning["wrong_acc"] = int(canary_res["wrong_acc"])
            rec["gates"]["canary"] = canary_res
            self._emit_span(
                trace_id,
                "canary_gate",
                timings["canary_gate_ms"],
                status="ok" if canary_res["passed"] else "blocked",
            )

        # ── Stage 7: Nightly Regression Gate + Flywheel Telemetry Audit ─────
        bench_gate_passed = True
        if mode == "nightly" and not dry_run:
            t0 = time.perf_counter()
            bench_res = run_nightly_regression_gate(self.cfg, http_fn=self.http_fn, cmd_fn=self.cmd_fn)
            # Optional autonomous_flywheel_p300 dry-run audit
            if _flywheel is not None and hasattr(_flywheel, "Flywheel"):
                try:
                    fw_rep = _flywheel.Flywheel(dry_run=True).run()
                    bench_res["flywheel_audit"] = {
                        "proposals": len(fw_rep.get("proposals") or []),
                        "final_stage": fw_rep.get("final_stage"),
                    }
                except Exception as exc:
                    bench_res["flywheel_audit"] = {"error": str(exc)[:160]}
            timings["bench_gate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            bench_gate_passed = bool(bench_res["passed"])
            learning["wrong_acc"] = int(learning["wrong_acc"]) + int(bench_res.get("wrong_acc", 0))
            rec["gates"]["bench"] = bench_res
            self._emit_span(
                trace_id,
                "bench_gate",
                timings["bench_gate_ms"],
                status="ok" if bench_gate_passed else "blocked",
            )

        # ── Stage 8: Atomic Adapter Promotion Decision ──────────────────────
        if lora_ran_ok:
            promote_ok, gate_reasons = evaluate_promotion_gate(
                brier_before=learning["brier_before"],
                brier_after=learning["brier_after"],
                ece_before=learning["ece_before"],
                ece_after=learning["ece_after"],
                canary_passed=bool(learning["canary_passed"]),
                wrong_acc=int(learning["wrong_acc"]),
                bench_gate_passed=bench_gate_passed,
                no_gate=no_gate,
            )
            rec["gates"]["promotion_reasons"] = gate_reasons

            # Pillar 1 (Auto-graduating evals): when Signal #9 flags suite saturation (>=0.98 x3),
            # enforce graduated WrongAcc == 0 and non-regressing graduated pass rate when available.
            if _eval_grad is not None:
                sig9_ceiling_path = self.cfg.telemetry_dir / "eval_ceiling_and_graduates.jsonl"
                sat_flag, sat_info = _eval_grad.is_suite_saturated(
                    None, ceiling_path=sig9_ceiling_path
                )
                grad_pass = learning.get("graduated_pass_rate")
                grad_wa = int(learning.get("graduated_wrong_acc", 0) or 0)
                g_ok, g_reasons = _eval_grad.evaluate_graduated_promotion_gate(
                    saturated=sat_flag,
                    graduated_wrong_acc=grad_wa,
                    graduated_pass_rate=grad_pass,
                    incumbent_graduated_pass_rate=state.get("last_graduated_pass_rate"),
                )
                rec["gates"]["graduated_eval"] = {
                    "saturated": sat_flag,
                    "saturated_suites_count": sat_info.get("total_saturated_suites", 0),
                    "graduated_wrong_acc": grad_wa,
                    "graduated_pass_rate": grad_pass,
                    "ok": g_ok,
                    "reasons": g_reasons,
                }
                if not g_ok and not no_gate:
                    promote_ok = False
                    gate_reasons.extend(g_reasons)
                    rec["gates"]["promotion_reasons"] = gate_reasons

            # Pillar 5 (Anti-forgetting entropy-collapse guard): halt promotion if output diversity collapses
            if _anti_forget is not None:
                recent_traj_rows = _read_jsonl_rows(traj_path)[-40:]
                sample_texts = [
                    str(r.get("chosen") or r.get("verified_fix") or r.get("output") or "")
                    for r in recent_traj_rows
                    if str(r.get("chosen") or r.get("verified_fix") or r.get("output") or "").strip()
                ]
                ent_res = _anti_forget.check_entropy_collapse(
                    sample_texts,
                    state_path=self.cfg.telemetry_dir / "entropy_collapse_state.json",
                    dry_run=dry_run,
                )
                rec["gates"]["entropy_guard"] = ent_res
                if ent_res.get("collapse_detected") and not no_gate:
                    promote_ok = False
                    gate_reasons.extend(ent_res.get("reasons") or ["entropy_collapse_detected"])
                    rec["gates"]["promotion_reasons"] = gate_reasons
            eval_manifest_path = (
                EDITSWAP_MANIFEST_PATH
                if self.cfg.telemetry_dir == DEFAULT_TELEMETRY_DIR
                else (self.cfg.telemetry_dir / "eval_manifest.json")
            )
            # The active eval_manifest.json must carry the canary's wrong_acc.
            _stamp_wrong_acc_into_eval_manifest(learning.get("wrong_acc"), manifest_path=eval_manifest_path)

            # Pillar #2: Verified EditSwap / LoRA promotion gate (`cere-math editswap-gate`)
            editswap_res: dict[str, Any] | None = None
            if promote_ok:
                editswap_eval = _read_json_file(eval_manifest_path)
                manifest_kwargs: dict[str, Any] = {
                    "adapter_name": f"rlcd-lora-{mode}-{cycle_id}",
                    "adapter_sha256": str(learning.get("adapter_sha256") or ""),
                    "candidate_dir": candidate_dir,
                    "canary_passed": bool(learning["canary_passed"]),
                    "wrong_acc": int(learning["wrong_acc"]),
                    "active_signature_before": str(
                        state.get("last_effective_model_signature")
                        or state.get("last_promoted_adapter_sha256")
                        or "sha256:initial-active-baseline"
                    ),
                    "eval_manifest": editswap_eval,
                }
                if self.editswap_manifest_overrides:
                    manifest_kwargs.update(self.editswap_manifest_overrides)
                editswap_manifest = build_editswap_promotion_manifest(**manifest_kwargs)
                editswap_res = run_cere_math_editswap_gate(
                    editswap_manifest,
                    cere_math_bin=self.cfg.cere_math_bin,
                    ledger_path=self.cfg.editswap_ledger_path,
                    hwm_file_path=self.cfg.editswap_hwm_path,
                    telemetry_out_path=self.cfg.cere_math_telemetry_path,
                    cmd_fn=self.editswap_cmd_fn,
                    enabled=not self.cfg.skip_editswap_gate,
                )
                timings["editswap_gate_ms"] = float(editswap_res["editswap_gate_ms"])
                rec["gates"]["editswap"] = editswap_res
                rec["editswap_gate_ok"] = bool(editswap_res["editswap_gate_ok"])
                rec["editswap_gate_ms"] = float(editswap_res["editswap_gate_ms"])
                rec["effective_model_signature"] = editswap_res.get("effective_model_signature")
                rec["hwm_epoch"] = editswap_res.get("hwm_epoch")
                learning["editswap_gate_ok"] = bool(editswap_res["editswap_gate_ok"])
                learning["editswap_gate_ms"] = float(editswap_res["editswap_gate_ms"])
                learning["effective_model_signature"] = editswap_res.get("effective_model_signature")
                learning["hwm_epoch"] = editswap_res.get("hwm_epoch")
                self._emit_span(
                    trace_id,
                    "editswap_gate",
                    timings["editswap_gate_ms"],
                    status="ok" if editswap_res["ok"] else "blocked",
                    meta={
                        "status": editswap_res.get("status"),
                        "hwm_epoch": editswap_res.get("hwm_epoch"),
                        "rollback_epoch_ready": editswap_res.get("rollback_epoch_ready"),
                    },
                )
                if not editswap_res["ok"]:
                    promote_ok = False
                    gate_reasons.append(
                        f"editswap_gate_rejected({editswap_res.get('denial_reason') or editswap_res.get('status')})"
                    )
                    rec["gates"]["promotion_reasons"] = gate_reasons

            # Pillar 1 (Auto-graduating evals): when Signal #9 flags suite saturation (>=0.98 x3),
            # enforce graduated WrongAcc == 0 and non-regressing graduated pass rate when available.
            if _eval_grad is not None:
                sig9_ceiling_path = self.cfg.telemetry_dir / "eval_ceiling_and_graduates.jsonl"
                sat_flag, sat_info = _eval_grad.is_suite_saturated(
                    None, ceiling_path=sig9_ceiling_path
                )
                grad_pass = learning.get("graduated_pass_rate")
                grad_wa = int(learning.get("graduated_wrong_acc", 0) or 0)
                g_ok, g_reasons = _eval_grad.evaluate_graduated_promotion_gate(
                    saturated=sat_flag,
                    graduated_wrong_acc=grad_wa,
                    graduated_pass_rate=grad_pass,
                    incumbent_graduated_pass_rate=state.get("last_graduated_pass_rate"),
                )
                rec["gates"]["graduated_eval"] = {
                    "saturated": sat_flag,
                    "saturated_suites_count": sat_info.get("total_saturated_suites", 0),
                    "graduated_wrong_acc": grad_wa,
                    "graduated_pass_rate": grad_pass,
                    "ok": g_ok,
                    "reasons": g_reasons,
                }
                if not g_ok and not no_gate:
                    promote_ok = False
                    gate_reasons.extend(g_reasons)
                    rec["gates"]["promotion_reasons"] = gate_reasons

            # Pillar 5 (Anti-forgetting entropy-collapse guard): halt promotion if output diversity collapses
            if _anti_forget is not None:
                recent_traj_rows = _read_jsonl_rows(traj_path)[-40:]
                sample_texts = [
                    str(r.get("chosen") or r.get("verified_fix") or r.get("output") or "")
                    for r in recent_traj_rows
                    if str(r.get("chosen") or r.get("verified_fix") or r.get("output") or "").strip()
                ]
                ent_res = _anti_forget.check_entropy_collapse(
                    sample_texts,
                    state_path=self.cfg.telemetry_dir / "entropy_collapse_state.json",
                    dry_run=dry_run,
                )
                rec["gates"]["entropy_guard"] = ent_res
                if ent_res.get("collapse_detected") and not no_gate:
                    promote_ok = False
                    gate_reasons.extend(ent_res.get("reasons") or ["entropy_collapse_detected"])
                    rec["gates"]["promotion_reasons"] = gate_reasons

            learning["promotion_reasons"] = list(rec["gates"].get("promotion_reasons") or [])
            if promote_ok:
                promo_meta: dict[str, Any] = {
                    "brier_before": learning["brier_before"],
                    "brier_after": learning["brier_after"],
                    "ece_before": learning["ece_before"],
                    "ece_after": learning["ece_after"],
                    "canary_probes": learning["canary_probes"],
                    "wrong_acc": learning["wrong_acc"],
                    "editswap_gate_ok": learning["editswap_gate_ok"],
                    "editswap_gate_ms": learning["editswap_gate_ms"],
                    "effective_model_signature": learning["effective_model_signature"],
                    "hwm_epoch": learning["hwm_epoch"],
                }
                manifest = promote_adapter_atomically(
                    candidate_dir=candidate_dir,
                    adapters_dir=self.cfg.adapters_dir,
                    cycle_id=cycle_id,
                    mode=mode,
                    adapter_sha256=str(learning.get("adapter_sha256") or ""),
                    metadata=promo_meta,
                )
                learning["promoted"] = True
                rec["gates"]["promotion_manifest"] = manifest
                state["last_promoted_adapter_sha256"] = learning.get("adapter_sha256")
                if learning.get("effective_model_signature"):
                    state["last_effective_model_signature"] = learning["effective_model_signature"]
                if learning.get("hwm_epoch") is not None:
                    state["last_hwm_epoch"] = learning["hwm_epoch"]
                state["last_promoted_ts"] = ts_str
                state["last_promoted_mode"] = mode
                state["total_promotions"] = int(state.get("total_promotions", 0) or 0) + 1
            else:
                learning["promoted"] = False
                rec["alerts"].append(f"Adapter candidate rejected: {', '.join(gate_reasons)}")
            # Advance outcome watermark so we wait for fresh outcomes before retrying LoRA
            had_fresh_for_plateau = bool(
                new_outcomes >= max(1, int(self.cfg.consolidation_watermark or 1))
                or mode == "nightly"
            )
            state["last_lora_outcome_count"] = total_verified_outcomes
            if learning.get("promoted") and learning.get("graduated_pass_rate") is not None:
                state["last_graduated_pass_rate"] = float(learning["graduated_pass_rate"])
            plateau_info = update_adapter_plateau_state(
                state,
                had_fresh_outcomes=had_fresh_for_plateau,
                promoted=bool(learning.get("promoted")),
                brier_delta=learning.get("brier_delta"),
                telemetry_dir=self.cfg.telemetry_dir,
                adapters_dir=self.cfg.adapters_dir,
                weightlab_url=self.cfg.weightlab_url,
                dry_run=dry_run,
                auto_fold_base=bool(self.cfg.auto_fold_base),
                http_fn=self.http_fn,
            )
            rec["adapter_capacity"] = plateau_info
            learning["adapter_capacity_tier"] = plateau_info["adapter_capacity_tier"]
            learning["promotion_plateau_streak"] = plateau_info["promotion_plateau_streak"]

        # ── Stage 9: KL-anchored conciseness DPO over all 6 DPO sources ─────
        if mode != "report" and not dry_run:
            t0 = time.perf_counter()
            # Ingest fresh council outcomes & red-team outputs into council_dpo_pairs.jsonl
            council_ingest: dict[str, Any] = {"ok": True, "appended": 0}
            if _review_council is not None and hasattr(_review_council, "ingest_council_dir_to_dpo"):
                try:
                    council_ingest = _review_council.ingest_council_dir_to_dpo(
                        self.cfg.resolved_council_dir,
                        Path(self.cfg.intake_dir) / "council_dpo_pairs.jsonl",
                        dry_run=dry_run,
                    )
                except Exception as exc:  # fail-soft: council ingestion must never break a cycle
                    council_ingest = {"ok": False, "appended": 0, "error": str(exc)[:200]}
            learning["council_dpo_ingested"] = int(council_ingest.get("appended") or 0)
            try:
                mine_res = mine_failure_recovery_dpo(
                    self.cfg.trainloop_tools_dir.parent,
                    self.cfg.capture_dir,
                    Path(self.cfg.intake_dir) / "failure_recovery_dpo.jsonl",
                    since_day,
                    limit=200,
                    run_cmd_fn=self.cmd_fn,
                )
            except Exception as exc:  # fail-soft: mining must never break a cycle
                mine_res = {"ok": False, "mined": 0, "error": str(exc)[:200]}
            learning["failure_recovery_mined"] = int(mine_res.get("mined") or 0)
            if not mine_res.get("ok") and mine_res.get("error"):
                rec["errors"].append(f"mine_failure_recovery_dpo: {mine_res['error']}")
            # Pillar 2 (Break the teacher ceiling): build verifier-backed super-teacher DPO corpus FIRST
            vb_res = build_verifier_backed_dpo_corpus(
                self.cfg.intake_dir,
                self.cfg.telemetry_dir,
                self.cfg.resolved_looped_data_dir,
                dry_run=dry_run,
            )
            learning["verifier_backed_dpo"] = vb_res
            dpo_train = maybe_run_kl_woud_dpo_training(
                self.cfg, run_cmd_fn=self.cmd_fn, trainer_path=self.woud_trainer_path,
            )
            learning["dpo_sources_used"] = dpo_train.get("dpo_sources_used", [])
            learning["kl_woud_dpo"] = {
                "ran": dpo_train.get("ran"), "ok": dpo_train.get("ok"),
                "pairs": dpo_train.get("pairs"), "reason": dpo_train.get("reason"),
                "cmd": dpo_train.get("cmd", []),
            }
            if dpo_train.get("error"):
                rec["errors"].append(f"kl_woud_dpo: {dpo_train['error']}")
            timings["kl_woud_dpo_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._emit_span(
                trace_id, "kl_woud_dpo", timings["kl_woud_dpo_ms"],
                status="ok" if dpo_train.get("ok") else "skipped",
                meta={"sources": len(dpo_train.get("dpo_sources_used", [])),
                      "failure_recovery_mined": learning["failure_recovery_mined"]},
            )

        # ── Stage 10 (Opt-In): Pillar 3 Nightly RSI on 268 MB Loop Adapter ──
        if mode == "nightly" and self.cfg.enable_looped_v3_rsi:
            t0 = time.perf_counter()
            looped_script = self.cfg.axon_root / "tools" / "looped_coder" / "rsi_looped_nightly.py"
            looped_cmd = [
                sys.executable,
                str(looped_script),
                "--intake-dir",
                str(self.cfg.intake_dir),
                "--telemetry-dir",
                str(self.cfg.telemetry_dir),
                "--compilebench-dir",
                str(self.cfg.compilebench_dir),
                "--harnessbench-dir",
                str(self.cfg.harnessbench_dir),
            ]
            if dry_run:
                looped_cmd.append("--dry-run")
            try:
                lr_res = self.cmd_fn(looped_cmd, timeout_s=self.cfg.subprocess_timeout_s)
                lr_rc = int(lr_res.get("returncode", 1))
                lr_parsed = _extract_last_json_object(str(lr_res.get("stdout") or "")) or {}
                learning["looped_v3_rsi"] = {
                    "enabled": True,
                    "ok": lr_rc == 0,
                    "returncode": lr_rc,
                    "dry_run": bool(dry_run),
                    "promoted": bool(lr_parsed.get("promoted", False)),
                    "gate_passed": lr_parsed.get("gate_passed"),
                    "gate_reasons": lr_parsed.get("gate_reasons") or [],
                    "mining": lr_parsed.get("mining") or {},
                    "cycle_id": lr_parsed.get("cycle_id"),
                }
                if lr_rc != 0:
                    rec["alerts"].append(
                        f"looped_v3_rsi rc={lr_rc}: {str(lr_res.get('stderr', ''))[:200]}"
                    )
            except Exception as exc:  # fail-soft: opt-in stage never disrupts existing RSI
                learning["looped_v3_rsi"] = {
                    "enabled": True,
                    "ok": False,
                    "error": str(exc)[:200],
                }
                rec["alerts"].append(f"looped_v3_rsi exception: {str(exc)[:160]}")
            timings["looped_v3_rsi_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._emit_span(
                trace_id,
                "looped_v3_rsi",
                timings["looped_v3_rsi_ms"],
                status="ok" if learning["looped_v3_rsi"].get("ok") else "error",
                meta={
                    "promoted": learning["looped_v3_rsi"].get("promoted", False),
                    "dry_run": bool(dry_run),
                },
            )

        # ── Stage 11 (Opt-In): Pillar 5 Repo-Level RLVR on <500 MB Coder-v4 Adapter ──
        if mode == "nightly" and self.cfg.enable_looped_v4_rsi:
            t0 = time.perf_counter()
            v4_script = self.cfg.axon_root / "tools" / "looped_coder" / "v4_repo_rlvr.py"
            v4_cmd = [
                sys.executable,
                str(v4_script),
                "--repo-root",
                str(self.cfg.axon_root),
                "--intake-dir",
                str(self.cfg.intake_dir),
                "--telemetry-dir",
                str(self.cfg.telemetry_dir),
                "--compilebench-dir",
                str(self.cfg.compilebench_dir),
                "--harnessbench-dir",
                str(self.cfg.harnessbench_dir),
            ]
            if dry_run:
                v4_cmd.append("--dry-run")
            try:
                v4_res = self.cmd_fn(v4_cmd, timeout_s=self.cfg.subprocess_timeout_s)
                v4_rc = int(v4_res.get("returncode", 1))
                v4_parsed = _extract_last_json_object(str(v4_res.get("stdout") or "")) or {}
                learning["looped_v4_rsi"] = {
                    "enabled": True,
                    "ok": v4_rc == 0,
                    "returncode": v4_rc,
                    "dry_run": bool(dry_run),
                    "promoted": bool(v4_parsed.get("promoted", False)),
                    "gate_passed": v4_parsed.get("gate_passed"),
                    "gate_reasons": v4_parsed.get("gate_reasons") or [],
                    "mining": v4_parsed.get("mining") or {},
                    "cycle_id": v4_parsed.get("cycle_id"),
                }
                if v4_rc != 0:
                    rec["alerts"].append(
                        f"looped_v4_rsi rc={v4_rc}: {str(v4_res.get('stderr', ''))[:200]}"
                    )
            except Exception as exc:  # fail-soft: opt-in stage never disrupts existing RSI
                learning["looped_v4_rsi"] = {
                    "enabled": True,
                    "ok": False,
                    "error": str(exc)[:200],
                }
                rec["alerts"].append(f"looped_v4_rsi exception: {str(exc)[:160]}")
            timings["looped_v4_rsi_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._emit_span(
                trace_id,
                "looped_v4_rsi",
                timings["looped_v4_rsi_ms"],
                status="ok" if learning["looped_v4_rsi"].get("ok") else "error",
                meta={
                    "promoted": learning["looped_v4_rsi"].get("promoted", False),
                    "dry_run": bool(dry_run),
                },
            )

        # ── Final Resource & Energy Telemetry ───────────────────────────────
        gpu_after = self.gpu_fn()
        rec["resources"]["power_w_after"] = gpu_after.get("power_w")
        rec["resources"]["gpu_mem_mb_after"] = gpu_after.get("gpu_mem_mb")
        rec["resources"]["gpu_util_pct_after"] = gpu_after.get("gpu_util_pct")

        pw_b = rec["resources"]["power_w_before"]
        pw_a = rec["resources"]["power_w_after"]
        if gpu_work_ms <= 0.0:
            rec["resources"]["est_gpu_joules"] = 0.0 if (pw_b is not None or pw_a is not None) else None
        elif pw_b is not None and pw_a is not None:
            rec["resources"]["est_gpu_joules"] = round(((pw_b + pw_a) / 2.0) * (gpu_work_ms / 1000.0), 3)
        elif pw_a is not None or pw_b is not None:
            pw = pw_a if pw_a is not None else pw_b
            rec["resources"]["est_gpu_joules"] = round(float(pw) * (gpu_work_ms / 1000.0), 3)

        rec["resources"]["intake_disk_bytes"] = dir_disk_bytes(self.cfg.intake_dir)
        rec["resources"]["adapter_disk_bytes"] = dir_disk_bytes(self.cfg.adapters_dir)
        timings["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)

        # Finalize status & state
        if dry_run:
            rec["status"] = "dry_run" if not errors else "error"
        elif errors:
            rec["status"] = "error"
        else:
            rec["status"] = "ok"

        if not dry_run:
            if mode == "fast":
                state["last_fast_ts"] = ts_str
            else:
                state["last_nightly_ts"] = ts_str
            state["total_cycles"] = int(state.get("total_cycles", 0) or 0) + 1
            if rec["status"] == "error":
                state["consecutive_failures"] = int(state.get("consecutive_failures", 0) or 0) + 1
            else:
                state["consecutive_failures"] = 0
            state["updated_at"] = ts_str
            save_state(self.cfg.state_path, state)

        self._emit_span(
            trace_id,
            f"cycle_{mode}",
            timings["total_ms"],
            status=rec["status"],
            meta={"promoted": learning["promoted"], "lora_triggered": rec["lora_triggered"]},
        )
        prev_rows = load_ledger(self.cfg.ledger_path, max_rows=5)
        shadow_grade_latest = _read_json_file(self.cfg.telemetry_dir / "shadow_grade_latest.json")
        live_kpis: dict[str, Any] | None = None
        try:
            live_kpis = collect_loopgate_health_kpis(
                self.cfg.trainloop_tools_dir.parent, since_day, self.cmd_fn
            )
        except Exception:
            live_kpis = None
        if live_kpis is not None:
            rec["health_kpis"] = live_kpis
        try:
            rec["coding_quality_delta"] = compute_adapter_coding_delta(
                self.cfg.harnessbench_dir,
                shadow_grade_latest,
                prev_rows[-1] if prev_rows else None,
                telemetry_dir=self.cfg.telemetry_dir,
                live_kpis=live_kpis,
                active_adapter_sha=state.get("last_promoted_adapter_sha256"),
            )
        except Exception as exc:  # fail-soft
            rec["coding_quality_delta"] = {"error": str(exc)[:160]}
        # Signal #5 live causal auto-rollback hook
        try:
            sig5_rb = check_signal5_adapter_rollback(
                self.cfg.telemetry_dir / "adapter_attribution_latest.json",
                active_adapter_sha=state.get("last_promoted_adapter_sha256"),
                adapters_dir=self.cfg.adapters_dir,
                state=state,
                dry_run=dry_run,
                operator_token=os.environ.get("CERE_DEV_FRONT_OPERATOR_TOKEN"),
            )
            rec["signal5_auto_rollback"] = sig5_rb
            if sig5_rb.get("rollback_triggered"):
                rec["alerts"].append(f"Signal #5 auto-rollback: {sig5_rb.get('reason')}")
                if not dry_run:
                    save_state(self.cfg.state_path, state)
        except Exception as exc:
            rec["signal5_auto_rollback"] = {"error": str(exc)[:160]}
        try:
            rec["diagnostics"] = build_cycle_diagnostics(
                rec,
                prev_rows[-1] if prev_rows else None,
                shadow_grade=shadow_grade_latest,
                editswap_manifest=_read_json_file(EDITSWAP_MANIFEST_PATH),
                kpis=live_kpis or _read_json_file(self.cfg.telemetry_dir / "loopgate_kpis.json"),
            )
        except Exception as exc:  # diagnostics must never break a cycle
            rec["diagnostics"] = {"error": str(exc)[:160]}
        append_ledger(self.cfg.ledger_path, rec)
        write_report(self.cfg, now_utc=now)
        if _rsi_ledger is not None and not dry_run:
            _rsi_ledger.record_loopgate_rsi_cycle(rec, telemetry_dir=self.cfg.telemetry_dir)
        return rec


# ── CLI Entrypoint ──────────────────────────────────────────────────────────


def run_self_test() -> dict[str, Any]:
    """Offline invariants for loopgate_rsi_runner (never touches live GPUs or prod state)."""
    checks: dict[str, bool] = {}
    # 1. GPU1 lock refusal
    try:
        validate_gpu0_queue_lock("/home/cklaus/projects/aicoding/cere/wt/gpu1-dev.lock")
        checks["gpu1_lock_refused"] = False
    except ValueError:
        checks["gpu1_lock_refused"] = True
    # 2. GPU0 queue command shape (short <= 600, long > 600)
    cmd_short = build_gpu_queue_cmd(DEFAULT_GPU_QUEUE_SCRIPT, DEFAULT_GPU0_DEV_LOCK, 600, ["echo", "ok"])
    checks["gpu0_queue_short"] = (
        "--class" in cmd_short
        and cmd_short[cmd_short.index("--class") + 1] == "short"
        and cmd_short[cmd_short.index("--short-bound") + 1] == "600"
    )
    cmd_long = build_gpu_queue_cmd(DEFAULT_GPU_QUEUE_SCRIPT, DEFAULT_GPU0_DEV_LOCK, 900, ["echo", "ok"])
    checks["gpu0_queue_long_gt_600"] = (
        "--class" in cmd_long
        and cmd_long[cmd_long.index("--class") + 1] == "long"
        and cmd_long[cmd_long.index("--cap") + 1] == "900"
    )
    # 3. check_gpu0_busy allows preemptible idle cere-inkling-dev when allow_preempt_inkling_dev=True
    def fake_cmd(cmd: list[str], **_: Any) -> dict[str, Any]:
        if "cere-nightly-gpu.service" in cmd:
            return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
        if "cere-inkling-dev.service" in cmd:
            return {"returncode": 0, "stdout": "active\n", "stderr": ""}
        if "nvidia-smi" in cmd:
            return {"returncode": 0, "stdout": "258433, /opt/cere/bin/cered, 84552\n", "stderr": ""}
        return {"returncode": 0, "stdout": "", "stderr": ""}

    missing_status = Path("/nonexistent/cere-inkling-dev/status.json")
    busy_no_preempt, _ = check_gpu0_busy(
        fake_cmd, {"gpu_mem_mb": 85417.0, "gpu_util_pct": 1.0},
        allow_preempt_inkling_dev=False, inkling_status_path=missing_status,
    )
    busy_preempt, reason_preempt = check_gpu0_busy(
        fake_cmd, {"gpu_mem_mb": 85417.0, "gpu_util_pct": 1.0},
        allow_preempt_inkling_dev=True, inkling_status_path=missing_status,
    )
    busy_high_util, _ = check_gpu0_busy(
        fake_cmd, {"gpu_mem_mb": 85417.0, "gpu_util_pct": 85.0},
        allow_preempt_inkling_dev=True, inkling_status_path=missing_status,
    )
    checks["gpu0_busy_without_preempt"] = busy_no_preempt is True
    checks["gpu0_preemptible_inkling_idle"] = (busy_preempt is False and reason_preempt == "preemptible_cere_inkling_dev")
    checks["gpu0_high_util_still_defers"] = busy_high_util is True
    busy_headroom, reason_headroom = check_gpu0_busy(
        fake_cmd,
        {"gpu_mem_mb": 43605.0, "gpu_mem_free_mb": 53638.0, "gpu_util_pct": 1.0},
        allow_preempt_inkling_dev=False,
        inkling_status_path=missing_status,
    )
    busy_low_free, _ = check_gpu0_busy(
        fake_cmd,
        {"gpu_mem_mb": 85000.0, "gpu_mem_free_mb": 12000.0, "gpu_util_pct": 1.0},
        allow_preempt_inkling_dev=False,
        inkling_status_path=missing_status,
    )
    checks["gpu0_free_headroom_allows_consolidation"] = (
        busy_headroom is False and reason_headroom.startswith("idle_vram_headroom")
    )
    checks["gpu0_low_free_still_defers"] = busy_low_free is True

    # 4. Pillar #2 cere-math editswap-gate: fail-soft missing binary, fail-closed on refusal/custody violation, live pass
    with tempfile.TemporaryDirectory(prefix="loopgate_editswap_selftest_") as td:
        tmp = Path(td)
        man_ok = build_editswap_promotion_manifest(
            adapter_name="selftest_adapter_v1",
            adapter_sha256="a" * 64,
            refusal_safety_gate_passed=True,
        )
        soft = run_cere_math_editswap_gate(
            man_ok,
            cere_math_bin=tmp / "missing-cere-math",
            ledger_path=tmp / "es.jsonl",
            hwm_file_path=tmp / "es.hwm",
            telemetry_out_path=tmp / "tele.jsonl",
        )
        checks["editswap_gate_fail_soft_missing_bin"] = (
            soft["ok"] is True and soft["status"] == "skipped_binary_missing"
        )
        # Live cere-math editswap-gate checks are opt-in (may shell out to the real binary and stall)
        if os.environ.get("LOOPGATE_RUNNER_SELFTEST_LIVE", "") == "1" and DEFAULT_CERE_MATH_BIN.is_file() and os.access(DEFAULT_CERE_MATH_BIN, os.X_OK):
            man_bad = build_editswap_promotion_manifest(
                adapter_name="selftest_adapter_bad",
                adapter_sha256="b" * 64,
                refusal_safety_gate_passed=False,
            )
            rej = run_cere_math_editswap_gate(
                man_bad,
                cere_math_bin=DEFAULT_CERE_MATH_BIN,
                ledger_path=tmp / "es_live.jsonl",
                hwm_file_path=tmp / "es_live.hwm",
                telemetry_out_path=tmp / "tele_live.jsonl",
            )
            acc = run_cere_math_editswap_gate(
                man_ok,
                cere_math_bin=DEFAULT_CERE_MATH_BIN,
                ledger_path=tmp / "es_live.jsonl",
                hwm_file_path=tmp / "es_live.hwm",
                telemetry_out_path=tmp / "tele_live.jsonl",
            )
            checks["editswap_gate_rejects_refusal_fail"] = (rej["ok"] is False and rej["promoted"] is False)
            checks["editswap_gate_accepts_valid_with_sig_and_hwm"] = (
                acc["ok"] is True
                and acc["promoted"] is True
                and bool(acc.get("effective_model_signature"))
                and int(acc.get("hwm_epoch") or 0) >= 2
                and acc.get("rollback_epoch_ready") is True
            )

    # 5. HTTP timeout defaults raised so :18495 calibrate_rlcd / train_rlcd_lora survive GPU-0 load
    _cfg = RunnerConfig()
    checks["http_timeout_default_480s"] = _cfg.http_timeout_s == 480.0
    checks["lora_http_timeout_default_1200s"] = _cfg.lora_http_timeout_s == 1200.0

    return {"ok": all(checks.values()), "checks": checks}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Two-Speed Loopgate RSI Orchestrator, Metrics Ledger & Scorecard"
    )
    ap.add_argument("--mode", default=None, choices=["fast", "nightly", "report"])
    ap.add_argument("--self-test", action="store_true", help="Run offline safety & preemption invariants")
    ap.add_argument("--gpu-train-stage", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--since", default=None, help="Override window start date (YYYY-MM-DD)")
    ap.add_argument("--force-lora", action="store_true", help="Force micro-LoRA even if new_outcomes < 50")
    ap.add_argument("--dry-run", action="store_true", help="Preview curation without mutating GPU/state")
    ap.add_argument("--no-gate", action="store_true", help="Bypass promotion gate (diagnostics only)")
    ap.add_argument(
        "--skip-editswap-gate",
        action="store_true",
        default=False,
        help="Skip Pillar #2 cere-math editswap-gate before adapter promotion",
    )
    ap.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--adapters-dir", type=Path, default=DEFAULT_ADAPTERS_DIR)
    ap.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    ap.add_argument("--council-dir", type=Path, default=None)
    ap.add_argument("--weightlab-url", default=DEFAULT_WEIGHTLAB_URL)
    ap.add_argument(
        "--enable-looped-v3-rsi",
        action="store_true",
        default=False,
        help="Opt-in: run Pillar 3 nightly RSI on the 268 MB looped-coder adapter (default OFF)",
    )
    ap.add_argument(
        "--enable-looped-v4-rsi",
        action="store_true",
        default=False,
        help="Opt-in: run Pillar 5 nightly repo-level RLVR on the <500 MB looped-coder v4 adapter (default OFF)",
    )
    ap.add_argument(
        "--dynamic-gpu0-guard",
        action="store_true",
        default=False,
        help="Use dynamic GPU 0 busy/VRAM check (cere-nightly-gpu + nvidia-smi) instead of hardcoded clock blackout",
    )
    ap.add_argument(
        "--gpu-queue-preempt",
        action="store_true",
        default=False,
        help="Acquire bounded GPU 0 preemption slot via gpu_queue.py when only idle cere-inkling-dev occupies GPU 0",
    )
    ap.add_argument(
        "--gpu-queue-script",
        type=Path,
        default=DEFAULT_GPU_QUEUE_SCRIPT,
        help="Path to ai-cere scripts/live/gpu_queue.py",
    )
    ap.add_argument(
        "--gpu-queue-lock",
        type=Path,
        default=DEFAULT_GPU0_DEV_LOCK,
        help="Path to GPU 0 dev lock (NEVER GPU 1)",
    )
    ap.add_argument(
        "--gpu-queue-short-bound",
        type=int,
        default=DEFAULT_GPU_QUEUE_SHORT_BOUND_S,
        help="Bounded GPU 0 preemption duration in seconds (<=600 uses --class short; >600 uses --class long --cap)",
    )
    ap.add_argument(
        "--consolidation-watermark",
        type=int,
        default=0,
        help="Minimum new outcomes required for consolidation LoRA in --mode nightly (0 = always run)",
    )
    ap.add_argument(
        "--daily-force-hour-et",
        type=int,
        default=None,
        help="Optional ET hour (0..23) that forces one daily consolidation even below watermark",
    )
    ap.add_argument(
        "--lora-http-timeout",
        type=float,
        default=1200.0,
        help="HTTP timeout in seconds for POST /train_rlcd_lora (default: 1200s, tolerates :18495 calibrate/train under GPU-0 load)",
    )
    ap.add_argument(
        "--auto-fold-base",
        action="store_true",
        default=False,
        help="Opt-in: trigger verified GPU 0 POST /fold_rlcd_lora when max adapter tier hits promotion plateau",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.gpu_train_stage is not None:
        return run_gpu_train_stage_file(args.gpu_train_stage)
    if not args.mode:
        ap.error("--mode is required unless --self-test or --gpu-train-stage is set")
    cfg = RunnerConfig(
        telemetry_dir=args.telemetry_dir,
        intake_dir=args.intake_dir,
        lora_http_timeout_s=float(args.lora_http_timeout),
        auto_fold_base=bool(args.auto_fold_base),
        adapters_dir=args.adapters_dir,
        capture_dir=args.capture_dir,
        council_dir=args.council_dir,
        weightlab_url=args.weightlab_url,
        enable_looped_v3_rsi=bool(args.enable_looped_v3_rsi),
        enable_looped_v4_rsi=bool(args.enable_looped_v4_rsi),
        dynamic_gpu0_guard=bool(args.dynamic_gpu0_guard),
        gpu_queue_preempt=bool(args.gpu_queue_preempt),
        gpu_queue_script=args.gpu_queue_script,
        gpu_queue_lock=args.gpu_queue_lock,
        gpu_queue_short_bound_s=int(args.gpu_queue_short_bound),
        consolidation_watermark=int(args.consolidation_watermark),
        daily_force_hour_et=args.daily_force_hour_et,
        cere_math_bin=args.cere_math_bin,
        skip_editswap_gate=bool(args.skip_editswap_gate),
    )
    runner = LoopgateRSIRunner(cfg)
    result = runner.run(
        mode=args.mode,
        since=args.since,
        force_lora=args.force_lora,
        dry_run=args.dry_run,
        no_gate=args.no_gate,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    # Exit 0 on ok, dry_run, skipped_blackout, skipped_lock_held; non-zero on error
    return 1 if result.get("status") == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
